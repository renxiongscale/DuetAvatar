"""Streaming speed of the live renderer on N GPUs (FlashTalk pipeline, xDiT sequence parallel), base or router student.

The student's LoRA (self-attention + audio cross-attention, alpha = r) is merged into the base weights, which is exact
because it acts on both audio streams (M2 has no plora). The router runs per local token inside each rank's audio
cross-attention: out = own + r(x) * (partner - own), r = rscale * (w . LN(x) + b). Streams one test conversation chunk
by chunk exactly as the live renderer does (8 s audio caches, 28 new frames per chunk) and logs compute per chunk.

  cd third_party/SoulX-FlashTalk
  CUDA_VISIBLE_DEVICES=0,...,7 ../../.venv-flash/bin/torchrun --nproc_per_node=8 ../../eval/live_bench.py \
      --sp ../../eval_out/realconv50/<stem> --start_sec 40 --chunks 18 --ckpt ../../eval_out/distill/M2/ckpt_00800.pt
"""
import argparse
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/torchinductor_rank{os.environ.get('RANK', '0')}")  # one compile cache per rank: shared locks timed out on 8 ranks
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "third_party/SoulX-FlashTalk"
os.chdir(FT)
sys.path.insert(0, str(FT))
from flash_talk.inference import get_pipeline, get_base_data, get_audio_embedding, run_pipeline, infer_params  # noqa

SR, FPS = infer_params["sample_rate"], infer_params["tgt_fps"]
NF, NM = infer_params["frame_num"], infer_params["motion_frames_num"]
SLICE = NF - NM
CACHE = infer_params["cached_audio_duration"]
CALM = ("A person is having a calm conversation with a relaxed, neutral expression, mouth closed while listening, "
        "talking naturally with small gestures. Only the foreground character is moving, the background remains static.")
BASE_PROMPT = "A person is talking. Only the foreground characters are moving, the background remains static."


def load_wav(p):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return resample_poly(x, SR, sr).astype(np.float32) if sr != SR else x


def install_student(model, ck_path, rscale):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    lo = ck["lora"]; s = ck["args"]["lora_r"] / ck["args"]["lora_r"]  # alpha / r = 1
    n = 0
    with torch.no_grad():
        for k in lo:
            if not k.endswith(".A.weight"):
                continue
            base = k[: -len(".A.weight")]
            mod = model.get_submodule(base)
            A, B = lo[k].float().to(mod.weight.device), lo[base + ".B.weight"].float().to(mod.weight.device)
            mod.weight.add_((B @ A * s).to(mod.weight.dtype)); n += 1
    rw = (lo["route_w"].float() * rscale).to(model.blocks[0].audio_cross_attn.q_linear.weight.device)
    rb = (lo["route_b"].float() * rscale).to(rw.device)
    model._rmaps = []
    for i, blk in enumerate(model.blocks):
        ca = blk.audio_cross_attn
        inner = ca.forward  # the USP (sequence-parallel) cross-attention

        def fwd(self, x, encoder_hidden_states, shape=None, x_ref_attn_map=None, human_num=None, _inner=inner, _i=i):
            if human_num != 2:
                return _inner(x, encoder_hidden_states, shape, x_ref_attn_map, human_num)
            e = encoder_hidden_states
            T = e.shape[2] // 2
            own = _inner(x, e[:, :, :T].contiguous(), shape, None, 1)
            drv = _inner(x, e[:, :, T:].contiguous(), shape, None, 1)
            xn = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],))
            r = (xn @ rw[_i] + rb[_i]).to(own.dtype)[..., None]
            return own + r * (drv - own)
        ca.forward = types.MethodType(fwd, ca)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", required=True)
    ap.add_argument("--start_sec", type=float, default=0)
    ap.add_argument("--chunks", type=int, default=18)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--rscale", type=float, default=2.5)
    ap.add_argument("--image", default=str(ROOT / "assets/ids/kpop_ub_1.jpeg"))
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    t_load = time.time()
    pipe = get_pipeline(world_size=world, ckpt_dir="models/SoulX-FlashTalk-14B", wav2vec_dir="models/chinese-wav2vec2-base")
    two = bool(a.ckpt)
    if two:
        n = install_student(pipe.model, a.ckpt, a.rscale)
        if rank == 0:
            print("merged LoRA layers", n, flush=True)
    get_base_data(pipe, input_prompt=CALM if two else BASE_PROMPT, cond_image=a.image, base_seed=a.seed)
    if rank == 0:
        print(f"loaded in {time.time() - t_load:.0f}s on {world} GPUs", flush=True)
    own, par = load_wav(f"{a.sp}.wav"), load_wav(f"{a.sp}_partner.wav")
    sl = SLICE * SR // FPS
    k0 = int(a.start_sec * FPS) // SLICE
    end_idx = CACHE * FPS

    def cache_at(x, k):
        p = x[max(0, k * sl - CACHE * SR):k * sl]
        return np.concatenate([np.zeros(CACHE * SR - len(p), np.float32), p])

    frames, cost = [], []
    for j in range(a.chunks + 1):  # chunk 0 = warm-up, not timed
        k = k0 + j
        torch.cuda.synchronize(); t0 = time.perf_counter()
        emb = get_audio_embedding(pipe, cache_at(own, k + 1), end_idx - NF, end_idx)
        if two:
            emb = torch.cat([emb, get_audio_embedding(pipe, cache_at(par, k + 1), end_idx - NF, end_idx)], 0)
        video = run_pipeline(pipe, emb)[NM:]
        out = video.to(torch.uint8).cpu().numpy()
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        if j > 0:
            cost.append(dt)
        if rank == 0:
            frames.append(out)
    if rank == 0:
        c = np.array(cost)
        res = dict(gpus=world, model="student" if two else "base", chunk_s_p50=float(np.median(c)),
                   chunk_s_max=float(c.max()), realtime_chunk_s=SLICE / FPS, fps=float(SLICE / np.median(c)),
                   router_mean_blk20=None)
        print(json.dumps(res), flush=True)
        if a.out:
            fr = np.concatenate(frames[1:])
            H, W = fr.shape[1:3]
            ss = str((k0 + 1) * sl / SR)
            ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(FPS), "-i", "-", "-ss", ss, "-i", f"{a.sp}.wav", "-ss", ss, "-i", f"{a.sp}_partner.wav",
                                   "-filter_complex", f"[1:a][2:a]amix=inputs=2:normalize=0,atrim=0:{len(fr) / FPS}[a]",
                                   "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-c:v", "libx264", "-crf", "18",
                                   "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
            ff.stdin.write(fr.tobytes()); ff.stdin.close(); ff.wait()
            print("WROTE", a.out, flush=True)
    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
