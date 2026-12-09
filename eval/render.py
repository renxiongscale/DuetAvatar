"""Region-routed audio conditioning for listening (training-free): the face keeps the agent's own audio (silent while
listening, so the mouth stays closed), the rest of the frame (shoulders, torso, hands) is driven by a second audio
stream, by default the partner's speech, so the body moves the way it moves when someone talks.

FlashTalk's audio cross-attention is per visual token; each block computes it twice (own / drive) and blends by a
token mask: out = own + s * mask * (drive - own). Same streaming loop as eval/ft_duplex_gen.py (28 new frames per
chunk, 8 s audio caches, colour matching to the image).

  CUDA_VISIBLE_DEVICES=0 .venv-flash/bin/python eval/route_gen.py --image assets/ids/kpop_ub_1.jpeg \
      --sp eval_out/selfplay/mina3_f3 --start_sec 8 --seconds 30 --out eval_out/route/r_face.mp4 --mask face --s 1
"""
import argparse
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.ft_duplex import CFG, CKPT, FPS, H, NF, NM, PROMPT, SR, STEPS, Cond, T5EncoderModel, Wd, load_model, shift_t  # noqa
from flash_talk.infinite_talk.modules.multitalk_attention import SingleStreamAttention  # noqa: E402
from flash_talk.infinite_talk.utils.multitalk_utils import match_and_blend_colors_torch, resize_and_centercrop  # noqa: E402
from eval.ft_duplex_gen import load_audio  # noqa: E402

# own-audio regions in pixels of the 720x416 frame (y0, y1, x0, x1); everything else gets the drive audio
MASKS = {"face": (30, 300, 90, 330),       # whole head box: head pose from own audio too
         "mouth": (150, 300, 120, 300),    # lower face only: head may nod with the drive audio
         "none": None,                     # control: the whole frame gets the drive audio
         "mouth_arms": [(150, 300, 120, 300), (340, 560, 40, 390)]}  # listeners keep their hands still


def token_mask(name, dev):
    m = torch.ones(H // 16, Wd // 16, device=dev)
    boxes = MASKS[name]
    for y0, y1, x0, x1 in ([boxes] if isinstance(boxes, tuple) else boxes or []):
        m[y0 // 16:(y1 + 15) // 16, x0 // 16:(x1 + 15) // 16] = 0
    return m.reshape(-1)  # (S,) per latent frame


def install_route(model):
    for blk in model.blocks:
        ca = blk.audio_cross_attn

        def fwd(self, x, encoder_hidden_states, shape=None, x_ref_attn_map=None, human_num=None):
            e = encoder_hidden_states.squeeze(0)  # (N_t, T * human_num, C)
            r = getattr(model, "_route", None)
            if r is None or human_num != 2:
                return SingleStreamAttention.forward(self, x, e, shape)
            T = e.shape[1] // 2
            own = SingleStreamAttention.forward(self, x, e[:, :T].contiguous(), shape)
            drv = SingleStreamAttention.forward(self, x, e[:, T:].contiguous(), shape)
            mask, s, kind = r
            m = mask.repeat(shape[0]).to(own.dtype)[None, :, None]  # (1, N_t * S, 1)
            if kind == "amp":  # drv = silence: push the region further along own-audio direction
                return own + (s - 1) * m * (own - drv)
            return own + s * m * (drv - own)
        ca.forward = types.MethodType(fwd, ca)


def it_sample(model, lat, mot, ctx, neg, clip_fea, y, audio, seq_len, a, two):
    """InfiniteTalk sampling (eval/ft_duplex_gen.py teacher_sample): guidance = uncond + s_t (cond - no_text) +
    s_a (no_text - uncond). two = audio is (own, partner): the uncond pass zeroes only the own stream."""
    sig = np.linspace(1.0, 0.0, a.steps + 1)
    sig = a.shift * sig / (1 + (a.shift - 1) * sig)
    za = torch.cat([torch.zeros_like(audio[:1]), audio[1:]], 0) if two else torch.zeros_like(audio)
    lat = lat.float()
    for i in range(a.steps):
        t = torch.tensor([sig[i] * 1000], device=lat.device)
        x = [lat.to(CFG.param_dtype)]
        kw = dict(t=t, seq_len=seq_len, clip_fea=clip_fea, y=[y])
        vc = model(x, context=[ctx], audio=audio, **kw)[0].float()
        vt = model(x, context=[neg], audio=audio, **kw)[0].float()
        vu = model(x, context=[neg], audio=za, **kw)[0].float()
        v = vu + a.cfg_text * (vc - vt) + a.cfg_audio * (vt - vu)
        lat = lat + (sig[i + 1] - sig[i]) * v
        lat[:, :mot.shape[1]] = mot.float()
    return lat.to(CFG.param_dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="")
    ap.add_argument("--image", required=True)
    ap.add_argument("--sp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--start_sec", type=float, default=0)
    ap.add_argument("--mask", default="face", choices=list(MASKS))
    ap.add_argument("--s", type=float, default=1.0, help="routing strength; 0 = plain FlashTalk")
    ap.add_argument("--drive", default="partner", help="partner = <sp>_partner.wav, or a wav path")
    ap.add_argument("--always", type=int, default=0, help="1 = route on every chunk, 0 = only while listening")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_audio", type=int, default=1)
    ap.add_argument("--teacher", type=int, default=0, help="1: multi-step InfiniteTalk sampler (Euler + text/audio CFG); "
                    "with a router ckpt the partner stream stays on in every CFG pass, so the audio CFG does not amplify it")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--shift", type=float, default=7.0)
    ap.add_argument("--cfg_text", type=float, default=5.0)
    ap.add_argument("--cfg_audio", type=float, default=4.0)
    ap.add_argument("--gate_scale", type=float, default=1.0, help="student: multiply the partner-path gates")
    ap.add_argument("--amp", type=float, default=1.0, help="speaking chunks: body-region own-audio amplification")
    ap.add_argument("--amp_mask", default="mouth")
    ap.add_argument("--plora", type=int, default=-1, help="1: own-audio path through the frozen cross-attention (LoRA only on the partner stream)")
    ap.add_argument("--rmask", default="", help="router zeroed in this MASKS box (e.g. mouth): own audio only there")
    ap.add_argument("--rscale", type=float, default=1.0, help="multiply the learned router (route_w, route_b) at inference")
    ap.add_argument("--ckpt", default=None, help="train/distill_route.py --student partner checkpoint: the partner's "
                                                 "audio goes in on every chunk through the learned gated path, no mask")
    a = ap.parse_args()
    dev = torch.device("cuda")
    t5 = T5EncoderModel(text_len=CFG.text_len, dtype=CFG.t5_dtype, device=dev,
                        checkpoint_path=str(CKPT / CFG.t5_checkpoint), tokenizer_path=str(CKPT / CFG.t5_tokenizer))
    with torch.no_grad():
        ctx = t5([a.prompt or PROMPT], dev)[0]
        neg = t5([CFG.sample_neg_prompt], dev)[0]
    del t5
    torch.cuda.empty_cache()
    cond = Cond(dev)
    model = load_model(bool(a.teacher)).to(dev).eval()
    student = None
    if a.ckpt:
        from train.ft_duplex import install, make_adapter
        from train.distill_route_mouth import add_route
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        args = ck["args"]
        student = make_adapter(args, len(model.blocks))
        nuis = bool(args.get("nuisance_sa", 0))  # the self-attention LoRA only absorbed the dataset look: drop it
        install(model, student, args["lora_r"], args["lora_r"], grad_ckpt=False,
                lora_sa=args.get("lora_sa", -1) == 1 and not nuis, lora_ca=args["lora_r"] > 0)
        model._plora = bool(args.get("plora", 0)) if a.plora < 0 else bool(a.plora)
        if nuis:
            ck["lora"] = {k: v for k, v in ck["lora"].items() if ".self_attn." not in k}
        if "route_w" in ck["lora"]:  # router student (train/distill_route.py --router 1)
            model.route_w = torch.nn.Parameter(torch.zeros_like(ck["lora"]["route_w"]))
            model.route_b = torch.nn.Parameter(torch.zeros_like(ck["lora"]["route_b"]))
        model._route_stats = []
        if a.rmask:
            model._rmask = token_mask(a.rmask, dev)  # 0 inside the box
        # "_partner_gate" is the adapter gate registered on the model too (same tensor): load it via the adapter
        r = model.load_state_dict({k: v for k, v in ck["lora"].items() if k != "_partner_gate"}, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys
        student.load_state_dict(ck["adapter"])
        if a.rscale != 1 and getattr(model, "route_w", None) is not None:
            with torch.no_grad():
                model.route_w.mul_(a.rscale); model.route_b.mul_(a.rscale)
        model.to(dev); student.to(dev)
        add_route(model)
        model._partner_gate = student.gate * a.gate_scale
        print("gates", student.gate.detach().cpu().numpy().round(3), flush=True)
    else:
        install_route(model)
    mask = token_mask(a.mask, dev)
    amask = token_mask(a.amp_mask, dev)
    sil = None

    from PIL import Image
    img = resize_and_centercrop(Image.open(a.image).convert("RGB"), (H, Wd)).to(dev, CFG.param_dtype)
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
    dwav = load_audio(f"{a.sp}_partner.wav" if a.drive == "partner" else a.drive)
    sl = (NF - NM) * SR // FPS
    k0 = int(a.start_sec * FPS) // (NF - NM)
    n_chunks = int(a.seconds * FPS) // (NF - NM)
    need = (k0 + n_chunks) * sl
    wav = np.concatenate([wav, np.zeros(max(0, need - len(wav)), np.float32)])[:max(need, len(wav))]
    dwav = np.concatenate([dwav, np.zeros(max(0, need - len(dwav)), np.float32)])

    def pre(x):
        p = x[max(0, k0 * sl - 8 * SR):k0 * sl]
        return np.concatenate([np.zeros(8 * SR - len(p), np.float32), p])
    cache, dcache = pre(wav), pre(dwav)

    def rms(x):
        return float(np.sqrt(np.mean(x ** 2) + 1e-12))
    thr_o, thr_d = 0.12 * np.percentile([rms(wav[i:i + 1280]) for i in range(0, len(wav) - 1280, 1280)], 95), \
        0.12 * np.percentile([rms(dwav[i:i + 1280]) for i in range(0, len(dwav) - 1280, 1280)], 95)
    ts = [shift_t(t) / 1000 for t in STEPS] + [0.0]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    lat_shape = (16, (NF - 1) // 4 + 1, H // 8, Wd // 8)
    seq_len = lat_shape[1] * lat_shape[2] * lat_shape[3] // 4
    frames, log, rmaps = [], [], []
    t0 = time.time()
    for k in range(k0, k0 + n_chunks):
        # causal rule: who talked over the previous chunk (what a live system knows when the chunk starts)
        po = wav[max(0, (k - 1) * sl):max(1, k * sl)]
        pd = dwav[max(0, (k - 1) * sl):max(1, k * sl)]
        fo = np.mean([rms(po[i:i + 1280]) > thr_o for i in range(0, len(po) - 1279, 1280)] or [0])
        fd = np.mean([rms(pd[i:i + 1280]) > thr_d for i in range(0, len(pd) - 1279, 1280)] or [0])
        listening = fd > 0.5 and fo < 0.2
        speaking = fo > 0.5
        route = a.s > 0 and (a.always or listening)
        amp = a.amp != 1 and speaking and not route
        log.append(int(route) + 2 * int(amp))
        cache = np.concatenate([cache, wav[k * sl:(k + 1) * sl]])[-8 * SR:]
        dcache = np.concatenate([dcache, dwav[k * sl:(k + 1) * sl]])[-8 * SR:]
        with torch.no_grad():
            audio = cond.audio(cache)
            if student is not None:
                audio = torch.cat([audio, cond.audio(dcache)], 0)
            elif route:
                audio = torch.cat([audio, cond.audio(dcache)], 0)  # 2 "humans": own, drive
                model._route = (mask, a.s, "route")
            elif amp:
                if sil is None:
                    sil = cond.audio(np.zeros(8 * SR, np.float32))
                audio = torch.cat([audio, sil], 0)
                model._route = (amask, a.amp, "amp")
            lat = torch.randn(lat_shape, generator=g, device=dev, dtype=torch.float32).to(CFG.param_dtype)
            lat[:, :mot.shape[1]] = mot
            if a.teacher:
                lat = it_sample(model, lat, mot, ctx, neg, clip_fea, y, audio, seq_len, a, student is not None)
            for i in range(0 if a.teacher else 4):
                out = model([lat], t=torch.tensor([ts[i] * 1000], device=dev), context=[ctx], seq_len=seq_len,
                            clip_fea=clip_fea, y=[y], audio=audio)[0]
                x0 = lat - out * ts[i]
                lat = (1 - ts[i + 1]) * x0 + ts[i + 1] * torch.randn(x0.shape, generator=g, device=dev,
                                                                       dtype=torch.float32).to(x0.dtype)
                lat[:, :mot.shape[1]] = mot
            model._route = None
            if getattr(model, "_route_stats", None):  # router student: mean blend weight per token (blocks, steps, time)
                st = torch.stack([x.reshape(-1) for x in model._route_stats]).mean(0)
                rmaps.append(st.reshape(-1, H // 16, Wd // 16).mean(0).cpu().numpy())
                model._route_stats = []
            vid = cond.vae.decode(lat.to(CFG.param_dtype))
            vid = match_and_blend_colors_torch(vid, color_ref, 1.0)
            mot = cond.vae.encode(vid[:, :, -NM:].to(CFG.param_dtype))
        frames.append(((vid[0, :, NM:].float() + 1) / 2).clamp(0, 1).permute(1, 2, 3, 0).mul(255).byte().cpu().numpy())
    print("routed chunks", "".join(map(str, log)), f"{time.time() - t0:.0f}s", flush=True)
    frames = np.concatenate(frames)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = len(frames) / FPS
    ss = str(k0 * sl / SR)
    aud = ["-ss", ss, "-i", f"{a.sp}.wav", "-ss", ss, "-i", f"{a.sp}_partner.wav",
           "-filter_complex", f"[1:a][2:a]amix=inputs=2:normalize=0,atrim=0:{dur}[a]", "-map", "0:v", "-map", "[a]",
           "-c:a", "aac"] if a.save_audio else []
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{H}",
                           "-r", str(FPS), "-i", "-"] + aud + ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                                                              "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    ff.stdin.write(frames.tobytes()); ff.stdin.close(); ff.wait()
    np.save(str(out.with_suffix(".route.npy")), np.array(log))
    if rmaps:
        np.save(str(out.with_suffix(".rmap.npy")), np.stack(rmaps))
    print("WROTE", out, len(frames), flush=True)


if __name__ == "__main__":
    main()
