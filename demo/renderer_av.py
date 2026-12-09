"""Live listening renderer: SoulX-FlashTalk 4-step + the router student (eval/live_bench.py install_student), xDiT
context parallel over N GPUs. Agent audio drives the mouth, the user's microphone audio drives listening.
Copy of demo/renderer_ft.py; the server sends each 80 ms frame with both streams (op audio, fields audio + user).

Original notes (renderer_ft): Live renderer on SoulX-FlashTalk (4-step, xDiT context parallel over N GPUs): system audio in, upper-body video out.

Same ZeroMQ protocol as demo/renderer.py (in PULL :5601, out PUSH :5602); motion messages are ignored, FlashTalk
drives face, head, body and hands from the audio alone. FlashTalk's own streaming mode: every 28 new frames
(1.12 s = 14 system frames of 80 ms) it encodes the last 8 s of audio and denoises a 33-frame chunk whose first 5
frames are the previous chunk's tail. Audio frame u is released once the video covering it exists, so the browser's
audio clock never runs ahead of the picture; end-to-end latency is one chunk (1.12 s) plus one chunk's compute.

  cd third_party/SoulX-FlashTalk   (its configs load from relative paths)
  CUDA_VISIBLE_DEVICES=0,1,2,3,4 ../../.venv-flash/bin/torchrun --nproc_per_node=5 ../../demo/renderer_ft.py
"""
import argparse
import os
import pickle
import sys
import time
from collections import deque
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_rank{os.environ.get('RANK', '0')}")
import torch
import torch.distributed as dist
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "third_party/SoulX-FlashTalk"
os.chdir(FT)
sys.path.insert(0, str(FT))
from flash_talk.inference import get_pipeline, get_base_data, get_audio_embedding, run_pipeline, infer_params  # noqa
sys.path.insert(0, str(ROOT))
from eval.live_bench import install_student, CALM  # noqa

SR_IN, FRAME = 24000, 1920                     # server: 80 ms frames at 24 kHz
SR, FPS = infer_params["sample_rate"], infer_params["tgt_fps"]   # 16 kHz, 25 fps
NF, NM = infer_params["frame_num"], infer_params["motion_frames_num"]
SLICE = NF - NM                                # 28 new frames per chunk
U_PER_CHUNK = SLICE * SR_IN // FPS // FRAME    # 14 system frames
CACHE = infer_params["cached_audio_duration"]
PROMPT = CALM
IMAGES = {**{n: ROOT / f"assets/ids/v4_{n}.png" for n in ["marcus", "priya", "walter", "iris"]},
          **{n: ROOT / f"assets/ids/v3_{n}.png" for n in ["diego", "margaret", "linh", "poppy", "kenji", "rusty", "milo"]},
          "grace": ROOT / "assets/ids/v5_grace.png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="marcus")
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--seed", type=int, default=9999)
    ap.add_argument("--ckpt", default=str(ROOT / "eval_out/distill/M2/ckpt_00800.pt"))
    ap.add_argument("--rscale", type=float, default=2.5)
    a = ap.parse_args()
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    pipe = get_pipeline(world_size=world, ckpt_dir="models/SoulX-FlashTalk-14B", wav2vec_dir="models/chinese-wav2vec2-base")
    install_student(pipe.model, a.ckpt, a.rscale)
    # the prompt never changes: encode it once and move T5-XXL (~11 GB) off the GPU, so the renderer fits beside
    # other jobs on a shared card
    te = pipe.text_encoder
    with torch.no_grad():
        ctx_cache = te([PROMPT], pipe.device)
    te.model.cpu()
    pipe.text_encoder = lambda texts, device: ctx_cache
    torch.cuda.empty_cache()
    # control messages go over gloo with no practical timeout: the ranks idle while nobody is connected
    ctl = dist.new_group(backend="gloo", timeout=timedelta(days=30)) if world > 1 else None

    def bcast(obj):
        if world == 1:
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src=0, group=ctl)
        return box[0]

    char = a.char

    def start(c):
        get_base_data(pipe, input_prompt=PROMPT, cond_image=str(IMAGES[c]), base_seed=a.seed)
        return deque([0.0] * (SR * CACHE), maxlen=SR * CACHE), deque([0.0] * (SR * CACHE), maxlen=SR * CACHE)

    def embed(adq, udq):
        return torch.cat([get_audio_embedding(pipe, np.array(adq), end_idx - NF, end_idx),
                          get_audio_embedding(pipe, np.array(udq), end_idx - NF, end_idx)], 0)

    adq, udq = start(char)
    end_idx = CACHE * FPS
    # warm-up: one silent chunk compiles every kernel
    run_pipeline(pipe, embed(adq, udq))
    adq, udq = start(char)

    if rank == 0:
        import zmq
        zc = zmq.Context()
        rx = zc.socket(zmq.PULL); rx.bind("tcp://127.0.0.1:5601")
        tx = zc.socket(zmq.PUSH); tx.bind("tcp://127.0.0.1:5602")
        print(f"renderer ready (FlashTalk + listening router, {world} GPUs)", flush=True)
        gen, pend, upend, nxt, k, tgen, cost = -1, {}, {}, 0, 0, {}, []

    while True:
        cmd = None
        if rank == 0:  # wait for a full chunk of system audio, or a control message
            while cmd is None:
                msg = pickle.loads(rx.recv())
                if msg["op"] == "reset":
                    gen, pend, upend, nxt, k, tgen = msg["gen"], {}, {}, 0, 0, {}
                    cmd = ("reset", char)
                elif msg["op"] == "char":
                    if msg["name"] in IMAGES and msg["name"] != char:
                        char = msg["name"]
                elif msg["op"] == "audio" and msg.get("gen") == gen:
                    pend[msg["u"]] = np.asarray(msg["audio"], np.int16)
                    upend[msg["u"]] = np.asarray(msg.get("user", np.zeros(FRAME, np.int16)), np.int16)
                    tgen[msg["u"]] = msg.get("tgen", 0.0)
                    if all(u in pend for u in range(nxt, nxt + U_PER_CHUNK)):
                        us = list(range(nxt, nxt + U_PER_CHUNK))
                        pcm = np.concatenate([pend[u] for u in us]).astype(np.float32) / 32768
                        upcm = np.concatenate([upend.pop(u) for u in us]).astype(np.float32) / 32768
                        cmd = ("chunk", resample_poly(pcm, SR, SR_IN).astype(np.float32), resample_poly(upcm, SR, SR_IN).astype(np.float32))
        cmd = bcast(cmd)
        if cmd[0] == "reset":
            adq, udq = start(cmd[1])
            continue
        adq.extend(cmd[1].tolist()); udq.extend(cmd[2].tolist())
        t0 = time.perf_counter()
        emb = embed(adq, udq)
        video = run_pipeline(pipe, emb)[NM:]          # (28, H, W, 3) uint8-range float
        if rank != 0:
            continue
        frames = video.to(torch.uint8).cpu().numpy()
        cost.append(time.perf_counter() - t0)
        for img in frames:
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.putText(bgr, "AI-generated", (10, bgr.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, "AI-generated", (10, bgr.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            ts = k / FPS
            tx.send(pickle.dumps(dict(op="video", gen=gen, k=k, ts=ts, jpeg=jpg.tobytes(), tgen=tgen.get(int(ts / 0.08), 0.0))))
            k += 1
        for u in us:  # this chunk's audio, now that its video exists
            tx.send(pickle.dumps(dict(op="audio", gen=gen, u=u, audio=pend.pop(u).tobytes())))
            tgen.pop(u, None)
        nxt += U_PER_CHUNK
        if len(cost) >= 10:
            behind = max(pend) - nxt + 1 if pend else 0
            print(f"chunk s p50 {np.median(cost):.2f} max {np.max(cost):.2f} (real time {SLICE / FPS:.2f}); "
                  f"queued audio frames {behind}", flush=True)
            cost = []


if __name__ == "__main__":
    main()
