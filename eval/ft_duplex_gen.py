"""Generate a duplex FlashTalk video: one character image + the agent's audio + the agent's PersonaPlex hidden states.

Streams exactly like third_party/SoulX-FlashTalk/generate_video.py --audio_encode_mode stream (28 new frames per
chunk, 5 motion frames, 8 s audio cache, 4 steps, colour correction to the image), with the adapter + LoRA of
train/ft_duplex.py. Video frame f (25 fps) <-> PersonaPlex step f//2 + lag, the same window as in training.
The output carries both voices (agent + partner) so listening behaviour can be judged.

  CUDA_VISIBLE_DEVICES=7 .venv-flash/bin/python eval/ft_duplex_gen.py --ckpt eval_out/ft_duplex/r0/ckpt_00500.pt \
      --image assets/ids/kpop_ub_1.jpeg --sp eval_out/selfplay/mina2 --out eval_out/ft_duplex/gen/r0_500.mp4
  --ckpt none = plain FlashTalk; --no_duplex = LoRA only, duplex tokens off
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.ft_duplex import (CFG, CKPT, FPS, H, NF, NM, PROMPT, SR, STEPS, Cond, Wd, energy_window, make_adapter,  # noqa: E402
                             T5EncoderModel, hid_window, install, load_model, shift_t)
from flash_talk.infinite_talk.utils.multitalk_utils import match_and_blend_colors_torch, resize_and_centercrop  # noqa: E402


def load_audio(p):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--sp", required=True, help="self-play prefix: <sp>.wav, <sp>_partner.wav, <sp>.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--start_sec", type=float, default=0, help="start here (rounded down to a chunk boundary)")
    ap.add_argument("--no_duplex", action="store_true")
    ap.add_argument("--partner_off", action="store_true")
    ap.add_argument("--listen_prompt", default="", help="text prompt for chunks where the partner talks and the agent does not")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher", type=int, default=0, help="InfiniteTalk teacher: multi-step Euler + text/audio CFG")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--shift", type=float, default=7.0)
    ap.add_argument("--cfg_text", type=float, default=5.0)
    ap.add_argument("--cfg_audio", type=float, default=4.0)
    ap.add_argument("--motion", default="none", choices=["none", "retrieve", "oracle"],
                    help="retrieve: in listening chunks (causal rule as --listen_prompt) feed the adapter body motion from "
                         "real listening runs of validation clips, consecutive runs in order; other chunks: no motion")
    ap.add_argument("--oracle_stem", default=None, help="--motion oracle: this real clip's own body motion on every chunk")
    ap.add_argument("--motion_seed", type=int, default=0)
    ap.add_argument("--dup_uncond", type=int, default=0,
                    help="1 = duplex tokens also in the uncond pass, so the audio CFG (x cfg_audio) does not amplify "
                         "the adapter's offset; the adapter was trained in a single conditional pass")
    a = ap.parse_args()
    dev = torch.device("cuda")
    t5 = T5EncoderModel(text_len=CFG.text_len, dtype=CFG.t5_dtype, device=dev,
                        checkpoint_path=str(CKPT / CFG.t5_checkpoint), tokenizer_path=str(CKPT / CFG.t5_tokenizer))
    with torch.no_grad():
        ctx = t5([PROMPT], dev)[0]
        ctx_listen = t5([a.listen_prompt], dev)[0] if a.listen_prompt else None
        neg = t5([CFG.sample_neg_prompt], dev)[0]
    del t5
    torch.cuda.empty_cache()
    cond = Cond(dev)
    model = load_model(a.teacher).to(dev).eval()
    lag, use_dup = 2, False
    if a.ckpt != "none":
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        args = ck["args"]
        lag = args["lag"]
        adapter = make_adapter(args, len(model.blocks))
        install(model, adapter, args["lora_r"], args["lora_r"], grad_ckpt=False, lora_sa=bool(args.get("lora_sa", 1)) and args["lora_r"] > 0, lora_ca=bool(args.get("lora_ca", 1)))
        missing = model.load_state_dict(ck["lora"], strict=False)
        assert not missing.unexpected_keys and len(ck["lora"]) == sum(".A." in k or ".B." in k for k in ck["lora"])
        r = adapter.load_state_dict(ck["adapter"], strict=False)
        assert not r.unexpected_keys and all(k.startswith("aux.") for k in r.missing_keys), r
        model.to(dev); adapter.to(dev).eval()
        use_dup = not a.no_duplex
        print("gates", adapter.gate.detach().abs().mean().item(), flush=True)

    from PIL import Image
    img = resize_and_centercrop(Image.open(a.image).convert("RGB"), (H, Wd)).to(dev, CFG.param_dtype)  # (1,3,1,H,W)
    ref = img / 127.5 - 1
    with torch.no_grad():
        clip_fea = cond.clip.visual(ref.clone()).to(CFG.param_dtype)
        pad = torch.cat([ref, torch.zeros(1, 3, NF - 1, H, Wd, device=dev, dtype=ref.dtype)], 2)
        cy = cond.vae.encode(pad)
        msk = torch.zeros(1, NF + 3, H // 8, Wd // 8, device=dev)
        msk[:, :4] = 1
        msk = msk.view(1, (NF + 3) // 4, 4, H // 8, Wd // 8).transpose(1, 2)[0].to(CFG.param_dtype)
        y = torch.cat([msk, cy], 0)
        mot = cond.vae.encode(ref)
    color_ref = ref.clone()

    wav = load_audio(f"{a.sp}.wav")
    z = np.load(f"{a.sp}.npz")
    hid = z["hid"]
    energy = a.ckpt != "none" and args.get("cond") == "energy"
    if energy:  # same signal as data/ft_energy.py, from the agent's and the partner's tracks
        from data.ft_energy import energy as en_feats
        hid = en_feats(load_audio(f"{a.sp}.wav"), load_audio(f"{a.sp}_partner.wav"))
        if a.partner_off:  # control: the adapter is told the partner is silent
            hid[:, 1] = -8.0
    elif a.ckpt != "none" and args.get("clipnorm"):
        from train.ft_duplex import clipnorm
        hid = clipnorm(hid)  # whole self-play session (a live run would use running statistics)
    sl = (NF - NM) * SR // FPS
    k0 = int(a.start_sec * FPS) // (NF - NM)
    n_chunks = len(wav) // sl - k0 if not a.seconds else int(a.seconds * FPS) // (NF - NM)
    wav = np.concatenate([wav, np.zeros(max(0, (k0 + n_chunks) * sl - len(wav)), np.float32)])
    pre = wav[max(0, k0 * sl - 8 * SR):k0 * sl]
    cache = np.concatenate([np.zeros(8 * SR - len(pre), np.float32), pre])
    ts = [shift_t(t) / 1000 for t in STEPS] + [0.0]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    lat_shape = (16, (NF - 1) // 4 + 1, H // 8, Wd // 8)
    seq_len = lat_shape[1] * lat_shape[2] * lat_shape[3] // 4
    frames = []
    t0 = time.time()
    mpool, mptr = None, None
    if a.motion == "retrieve":
        from train.ft_duplex import ENERGY, Clips, motion_cond
        cl = Clips(val=True, lag=lag)
        mpool = []
        for st in cl.stems:
            e = np.load(ENERGY / f"{st}.npy")
            lis = (e[:, 1] > -2) & (e[:, 0] <= -2)
            lis = np.convolve(lis.astype(float), np.ones(5) / 5, "same") > 0.6  # 12.5 Hz, bridge short gaps
            t = 0
            while t < len(lis):
                if lis[t]:
                    u = t
                    while u < len(lis) and lis[u]:
                        u += 1
                    if u - t >= 50:  # >= 4 s
                        mpool.append((st, 2 * t, 2 * u))  # 25 fps frame range
                    t = u
                else:
                    t += 1
        np.random.default_rng(a.motion_seed).shuffle(mpool)
        print("motion pool", len(mpool), "listening runs", flush=True)
        mptr = [0, None]  # run index, frame position in it
    if a.listen_prompt or mpool is not None:
        from data.ft_energy import energy as en_feats
        E = en_feats(load_audio(f"{a.sp}.wav"), load_audio(f"{a.sp}_partner.wav"))
    talk_ctx = ctx
    for k in range(k0, k0 + n_chunks):
        mc = None
        if a.motion == "oracle":
            from train.ft_duplex import Clips, motion_cond
            ocl = ocl if "ocl" in dir() else Clips(val=True, lag=lag)
            mc = torch.from_numpy(motion_cond(ocl.motion(a.oracle_stem), max(0, k * (NF - NM) - NM))).to(dev)[None]
        if mpool is not None:
            w = E[max(0, (k - 1) * (NF - NM) // 2):max(1, k * (NF - NM) // 2)]
            if (w[:, 1] > -2).mean() > 0.5 and (w[:, 0] > -2).mean() < 0.2:
                st, f0, f1 = mpool[mptr[0] % len(mpool)]
                if mptr[1] is None or mptr[1] + NF > f1:
                    if mptr[1] is not None:
                        mptr[0] += 1
                        st, f0, f1 = mpool[mptr[0] % len(mpool)]
                    mptr[1] = f0
                mo = cl.motion(st)
                mc = torch.from_numpy(motion_cond(mo, mptr[1])).to(dev)[None]
                print(f"chunk {k} LISTEN motion {st} frame {mptr[1]}", flush=True)
                mptr[1] += NF - NM
            else:
                mptr[1] = None if mptr[1] is None else mptr[1]
                print(f"chunk {k} talk", flush=True)
        if a.listen_prompt:  # causal: who talked over the previous chunk (what a live system knows at chunk start)
            w = E[max(0, (k - 1) * (NF - NM) // 2):max(1, k * (NF - NM) // 2)]
            listening = (w[:, 1] > -2).mean() > 0.5 and (w[:, 0] > -2).mean() < 0.2
            ctx = ctx_listen if listening else talk_ctx
            print(f"chunk {k} {'LISTEN' if listening else 'talk'}", flush=True)
        cache = np.concatenate([cache, wav[k * sl:(k + 1) * sl]])[-8 * SR:]
        with torch.no_grad():
            audio = cond.audio(cache)
            if use_dup:
                start = k * (NF - NM) - NM  # global video frame of window position 0
                if energy:
                    win = energy_window(hid, start)  # negative start -> silence padding
                else:
                    win = hid_window(hid, start, lag) if start >= 0 else shifted(hid, start, lag)
                dup = adapter(torch.from_numpy(win).to(dev)[None], mc) if getattr(adapter, "mot", None) is not None \
                    else adapter(torch.from_numpy(win).to(dev)[None])
                model._duplex_tokens = dup
            lat = torch.randn(lat_shape, generator=g, device=dev, dtype=torch.float32).to(CFG.param_dtype)
            lat[:, :mot.shape[1]] = mot
            if a.teacher:
                lat = teacher_sample(model, lat, mot, ctx, neg, clip_fea, y, audio, seq_len, a,
                                     dup if use_dup else None)
            for i in range(0 if a.teacher else 4):
                out = model([lat], t=torch.tensor([ts[i] * 1000], device=dev), context=[ctx], seq_len=seq_len,
                            clip_fea=clip_fea, y=[y], audio=audio)[0]
                x0 = lat - out * ts[i]
                lat = (1 - ts[i + 1]) * x0 + ts[i + 1] * torch.randn(x0.shape, generator=g, device=dev,
                                                                       dtype=torch.float32).to(x0.dtype)
                lat[:, :mot.shape[1]] = mot
            model._duplex_tokens = None
            vid = cond.vae.decode(lat.to(CFG.param_dtype))
            vid = match_and_blend_colors_torch(vid, color_ref, 1.0)
            mot = cond.vae.encode(vid[:, :, -NM:].to(CFG.param_dtype))
        v = ((vid[0, :, NM:].float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).mul(255).byte().cpu().numpy()
        frames.append(v)
        if k % 5 == 0:
            print(f"chunk {k - k0}/{n_chunks} {time.time() - t0:.0f}s", flush=True)
    frames = np.concatenate(frames)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = len(frames) / FPS
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{H}",
                           "-r", str(FPS), "-i", "-", "-ss", str(k0 * sl / SR), "-i", f"{a.sp}.wav", "-ss", str(k0 * sl / SR),
                           "-i", f"{a.sp}_partner.wav",
                           "-filter_complex", f"[1:a][2:a]amix=inputs=2:normalize=0,atrim=0:{dur}[a]", "-map", "0:v",
                           "-map", "[a]", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    ff.stdin.write(frames.tobytes()); ff.stdin.close(); ff.wait()
    print("WROTE", out, len(frames), f"{time.time() - t0:.0f}s", flush=True)


def teacher_sample(model, lat, mot, ctx, neg, clip_fea, y, audio, seq_len, a, dup):
    """InfiniteTalk sampling: Euler on the flow ODE, guidance = uncond + s_t (cond - no_text) + s_a (no_text - uncond).
    The duplex tokens ride with the audio (on in cond / no_text, off in uncond)."""
    sig = np.linspace(1.0, 0.0, a.steps + 1)
    sig = a.shift * sig / (1 + (a.shift - 1) * sig)
    za = torch.zeros_like(audio)
    lat = lat.float()
    for i in range(a.steps):
        t = torch.tensor([sig[i] * 1000], device=lat.device)
        x = [lat.to(CFG.param_dtype)]
        kw = dict(t=t, seq_len=seq_len, clip_fea=clip_fea, y=[y])
        model._duplex_tokens = dup
        vc = model(x, context=[ctx], audio=audio, **kw)[0]
        vt = model(x, context=[neg], audio=audio, **kw)[0]
        model._duplex_tokens = dup if a.dup_uncond else None
        vu = model(x, context=[neg], audio=za, **kw)[0]
        v = vu + a.cfg_text * (vc - vt) + a.cfg_audio * (vt - vu)
        lat = lat + (sig[i + 1] - sig[i]) * v
        lat[:, :mot.shape[1]] = mot.float()
    return lat.to(CFG.param_dtype)


def shifted(hid, start, lag):
    """First chunk: window position 0 is at video frame -5 (the motion context is the image); clamp to >= 0."""
    pad = np.concatenate([np.zeros((8, *hid.shape[1:]), hid.dtype), hid])
    w = hid_window(pad, start + 16, lag)  # 8 zero steps = 16 frames prepended
    return w


if __name__ == "__main__":
    main()
