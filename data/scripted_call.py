"""Scripted full-duplex call: PersonaPlex speaks as a character; the user is a list of pre-recorded synthetic turns
whose start times react to the agent, so barge-ins and backchannels happen as they would on a live call.

Turn triggers (one per turn, in order):
  {"at": s}                start at s seconds
  {"after_silence": s}     start once the agent has spoken since the previous user turn and then been silent s seconds
  {"interrupt_after": s}   start once the agent has been talking continuously for s seconds (a barge-in)
  every trigger also fires after "max_wait" seconds (default 6) so the script never stalls.
The user's audio is fed to PersonaPlex frame by frame (80 ms), exactly as the live server feeds the microphone.

Out: DIR/<name>.wav (agent), DIR/<name>_partner.wav (user, as placed), DIR/<name>.json (turn starts, agent text with
times, agent speaking flag per frame).

  CUDA_VISIBLE_DEVICES=1 .venv-pplex/bin/python data/scripted_call.py --script eval_out/duplex/rusty.json --out eval_out/duplex
"""
import argparse, json, sys, wave
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backbone.pplex import PPlex  # noqa: E402

FRAME, SR, STEP = 1920, 24000, 0.08


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def write_wav(p, x):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", default=str(ROOT / "eval_out/duplex"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    S = json.load(open(a.script)); name = S["name"] + a.tag
    src = (ROOT / "demo/server.py").read_text(); i = src.index("BASE = "); j = src.index("\n\n\nclass Engine")
    ns = {}; exec(src[i:j], ns); CHARS = ns["CHARS"]
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    A = PPlex(1, *CHARS[S["char"]])
    dec = loaders.get_mimi(hf_hub_download("nvidia/personaplex-7b-v1", loaders.MIMI_NAME), "cuda"); dec.streaming_forever(1)
    A.start()
    turns = [dict(t, audio=read_wav(Path(a.script).parent / t["wav"])) for t in S["turns"]]
    n = int(S.get("seconds", 40) / STEP)
    user = np.zeros(n * FRAME + SR * 30, np.float32)
    agent, text, spk, starts = [], [], np.zeros(n, bool), []
    k, wait, since, run, spoke = 0, 0, 100, 0, False   # next turn, steps waited, steps since agent text, talk run
    busy_until = 0                                      # user frame index until which the current turn plays
    with torch.no_grad():
        for t in range(n):
            if t == busy_until: spoke = False   # the agent must answer after the user's turn has ended
            if k < len(turns) and t >= busy_until:
                tr = turns[k]; wait += 1; go = wait * STEP >= tr.get("max_wait", 6)
                if "at" in tr: go = t * STEP >= tr["at"]
                elif "after_silence" in tr: go = go or (spoke and since * STEP >= tr["after_silence"])
                elif "interrupt_after" in tr: go = go or run * STEP >= tr["interrupt_after"]
                if go:
                    s0 = t * FRAME; user[s0:s0 + len(tr["audio"])] += tr["audio"]
                    busy_until = t + int(np.ceil(len(tr["audio"]) / FRAME)); starts.append(dict(turn=k, t=round(t * STEP, 2), kind=
                                 next(x for x in ("at", "after_silence", "interrupt_after") if x in tr), text=tr["text"]))
                    k += 1; wait = 0
            fr = torch.from_numpy(user[t * FRAME:(t + 1) * FRAME]).cuda()[None, None]
            codes = A.mimi.encode(fr)
            tk, _ = A.step(codes)
            sc = tk[:, 1:9] if tk is not None else None
            agent.append(dec.decode(sc)[0, 0].float().cpu().numpy() if sc is not None else np.zeros(FRAME, np.float32))
            txt = int(tk[0, 0, 0]) if tk is not None else 0
            if txt not in (0, 3):
                text.append((round(t * STEP, 2), A.sp.id_to_piece(txt).replace("▁", " "))); since = 0; spoke = True
            else:
                since += 1
            spk[t] = since <= 12; run = run + 1 if spk[t] else 0
    write_wav(out / f"{name}.wav", np.concatenate(agent))
    write_wav(out / f"{name}_partner.wav", user[:n * FRAME])
    json.dump(dict(char=S["char"], starts=starts, text=text, speaking=spk.astype(int).tolist()), open(out / f"{name}.json", "w"))
    print("DONE", name, "turns", [(s["t"], s["kind"]) for s in starts], "text:", "".join(p for _, p in text)[:500], flush=True)


if __name__ == "__main__":
    main()
