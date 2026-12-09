"""PersonaPlex self-play: the character talks with a second PersonaPlex instance, both with synthetic voice prompts.

Gives a publishable speech-driven demo (no dataset participant's voice): the character's hidden states, Mimi codes
and audio, in the conventions of the training data, so eval/flow_lat_drive.py and eval/face_motion.py run unchanged:
  hid[p]      = layers 15/19/23 after LMGen step p-1 (data/pplex_feats.py), hid[0] = 0
  codes[:, f] = the character's audio tokens emitted at step f (data/pplex_codes.py: frame f)
  wav         = the character's audio; frame f covers [0.08 f, 0.08 (f+1)) s (step f's output), the partner in partner.wav
  speaking    = the character emits text within the last 12 steps (approximation of the transcript flag)
The partner hears the character's frame t at step t+1 and vice versa (one-frame turnaround like a live call).

Out: DIR/<name>.npz (hid, speaking), DIR/<name>_codes.npy, DIR/<name>.wav, DIR/<name>_partner.wav, DIR/<name>.txt

  CUDA_VISIBLE_DEVICES=0 .venv-pplex/bin/python data/selfplay.py --out eval_out/selfplay --name mina0 --seconds 40
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backbone.pplex import PPlex  # noqa: E402

FRAME, SR = 1920, 24000
PARTNER = ("NATM1.pt", "You enjoy having a good conversation. You are Alex, a friendly podcast host. You just met the "
           "person you are talking to; greet them, ask about their life and hobbies, and react to what they say.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval_out/selfplay"))
    ap.add_argument("--name", default="mina0")
    ap.add_argument("--char", default="grace")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--floor", type=int, default=0,
                    help="turn-taking gate: an agent that is silent may not start while the other emitted text within "
                         "the last FLOOR steps (80 ms each); its text and audio are forced to pad/silence so its own "
                         "state stays consistent. 0 = off")
    ap.add_argument("--plain", type=int, default=0, help="1 = the training system prompt (backbone/pplex.py PERSONA, NATF2)")
    a = ap.parse_args()
    import ast
    src = (ROOT / "demo/server.py").read_text()  # CHARS literal, without importing the server's web stack
    i = src.index("BASE = "); j = src.index("\n\n\nclass Engine")
    ns = {}; exec(src[i:j], ns); CHARS = ns["CHARS"]
    from huggingface_hub import hf_hub_download
    from moshi.models import loaders
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    A = PPlex(1) if a.plain else PPlex(1, *CHARS[a.char])
    B = PPlex(1, *PARTNER)
    decs = []
    for _ in range(2):
        d = loaders.get_mimi(hf_hub_download("nvidia/personaplex-7b-v1", loaders.MIMI_NAME), "cuda")
        d.streaming_forever(1)
        decs.append(d)
    A.start(); B.start()
    silence = A.mimi.encode(torch.zeros(1, 1, FRAME, device="cuda"))
    n = int(a.seconds * 12.5)
    last_a, last_b = silence, silence
    hid = np.zeros((n + 1, 3, A.lm.dim), np.float16)
    codes = np.zeros((8, n), np.int16)
    wa, wb, text, spk = [], [], [], np.zeros(n + 1, np.uint8)
    since, since_b, n_forced = 100, 100, 0
    pad = torch.full((1,), 3, dtype=torch.long, device="cuda")
    with torch.no_grad():
        for t in range(n):
            ga = a.floor and since > 12 and since_b < a.floor
            gb = a.floor and since_b > 12 and since < a.floor
            n_forced += bool(ga)
            tka, h = A.step(last_b, silence, pad) if ga else A.step(last_b)
            hid[t + 1] = h[:, 0].float().cpu().numpy()
            tkb, _ = B.step(last_a, silence, pad) if gb else B.step(last_a)
            txtb = int(tkb[0, 0, 0]) if tkb is not None else 0
            since_b = 0 if txtb not in (0, 3) else since_b + 1
            for tk, dec, w, who in ((tka, decs[0], wa, "A"), (tkb, decs[1], wb, "B")):
                sc = tk[:, 1:9] if tk is not None else None
                w.append(dec.decode(sc)[0, 0].float().cpu().numpy() if sc is not None else np.zeros(FRAME, np.float32))
                if who == "A":
                    if sc is not None:
                        codes[:, t] = sc[0, :, 0].cpu().numpy()
                    last_a = sc if sc is not None else silence
                    txt = int(tk[0, 0, 0]) if tk is not None else 0
                    if txt not in (0, 3):
                        text.append((t, A.sp.id_to_piece(txt).replace("▁", " "))); since = 0
                    else:
                        since += 1
                    spk[t + 1] = since <= 12
                else:
                    last_b = sc if sc is not None else silence
    import wave

    class sf:  # stdlib writer (.venv-pplex has no soundfile)
        @staticmethod
        def write(path, x, sr):
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
                w.writeframes((x * 32767).astype(np.int16).tobytes())
    np.savez(out / f"{a.name}.npz", hid=hid, speaking=spk)
    np.save(out / f"{a.name}_codes.npy", codes)
    sf.write(out / f"{a.name}.wav", np.clip(np.concatenate(wa), -1, 1), SR)
    sf.write(out / f"{a.name}_partner.wav", np.clip(np.concatenate(wb), -1, 1), SR)
    (out / f"{a.name}.txt").write_text("".join(p for _, p in text))
    print("DONE", a.name, "forced", n_forced, "speaking frac", spk.mean(), "text:", "".join(p for _, p in text)[:400], flush=True)


if __name__ == "__main__":
    main()
