"""Distil region-routed listening (eval/route_gen.py) into the duplex adapter.

Teacher: frozen FlashTalk whose audio cross-attention takes the agent's own audio in the mouth box and the partner's
speech elsewhere, amplified by s, on chunks where the partner talks and the agent does not (plain FlashTalk on all
other chunks). Body moves like a talker's, mouth stays closed.
Student: FlashTalk + DuplexAdapter tokens from the agent's PersonaPlex hidden states (no partner audio input), the
deployed duplex model. Loss: MSE between student and teacher velocity at the same noised latent (real training
chunk noised at a student timestep, real context frames pinned). The target is a deterministic function of the
input, not a real frame, so there is no average over unobserved motion to regress to.

  torchrun --nproc_per_node=8 train/distill_route.py --out eval_out/distill/d1
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train.ft_duplex as M  # noqa: E402
from train.ft_duplex import (CFG, CKPT, DATA, ENERGY, FPS, NF, PROMPT, SR, STEPS, Clips, Cond, LoRA,  # noqa: E402
                             T5EncoderModel, install, load_model, make_adapter, read_wav, shift_t, trainable)
from flash_talk.infinite_talk.modules.multitalk_attention import SingleStreamAttention  # noqa: E402
from eval.route_gen_v3 import token_mask  # noqa: E402


def partner_stem(s):
    """the other participant of the same session (data/ft_prep.py writes both, time-aligned); None if not there"""
    pre = "_".join(s.split("_")[:3])
    o = [p.stem for p in DATA.glob(f"{pre}_*.wav") if p.stem != s and "." not in p.stem]
    return o[0] if len(o) == 1 else None


def listening(s, start):
    e = np.load(ENERGY / f"{s}.npy")
    w = e[start // 2:(start + NF) // 2]
    return bool(len(w) and (w[:, 1] > -2).mean() > 0.5 and (w[:, 0] > -2).mean() < 0.2)


def speaking(s, start):
    e = np.load(ENERGY / f"{s}.npy")
    w = e[start // 2:(start + NF) // 2]
    return bool(len(w) and (w[:, 0] > -2).mean() > 0.5)


def add_route(model):
    """on top of install(): when model._route = (mask, s) and the audio has 2 streams (own, drive), blend per token"""
    for i, blk in enumerate(model.blocks):
        ca = blk.audio_cross_attn
        ca._blk_i = i
        inner = ca.forward

        def fwd(self, x, encoder_hidden_states, shape=None, x_ref_attn_map=None, human_num=None, _inner=inner):
            r = getattr(model, "_route", None)
            gate = getattr(model, "_partner_gate", None)
            rw = getattr(model, "route_w", None)
            if human_num == 2 and r is None and rw is not None:
                # student "router": the teacher's blend own + r * (partner - own), with r a learned linear function
                # of each visual token's hidden state (zero-init -> FlashTalk), so the student finds the regions itself
                e = encoder_hidden_states.squeeze(0)
                T = e.shape[1] // 2
                prev = LoRA.on
                if getattr(model, "_plora", False):  # LoRA only on the partner stream: own-audio path = frozen model
                    LoRA.on = False
                own = SingleStreamAttention.forward(self, x, e[:, :T].contiguous(), shape)
                LoRA.on = prev
                drv = SingleStreamAttention.forward(self, x, e[:, T:].contiguous(), shape)
                xn = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],))
                rr = (xn @ rw[self._blk_i].float() + model.route_b[self._blk_i].float()).to(own.dtype)[..., None]
                m0 = getattr(model, "_rmask", None)  # inference: tokens in the mask box follow the own audio only
                if m0 is not None:
                    rr = rr * m0.repeat(shape[0]).to(rr.dtype)[None, :, None]
                model._route_stats.append(rr.detach().float())
                return own + rr * (drv - own)
            if human_num == 2 and r is None and gate is not None:
                # student "partner": own audio as in FlashTalk, plus a gated path over the partner's audio tokens and
                # one null token (zero k/v input -> output c0 -> contribution 0), so a query can opt out of it
                e = encoder_hidden_states.squeeze(0)
                T = e.shape[1] // 2
                own = SingleStreamAttention.forward(self, x, e[:, :T].contiguous(), shape)
                p = torch.cat([e[:, T:], torch.zeros_like(e[:, :1])], 1).contiguous()
                kv0 = self.kv_linear(torch.zeros(1, 1, e.shape[-1], device=e.device, dtype=e.dtype))
                c0 = self.proj(kv0[..., kv0.shape[-1] // 2:])
                return own + gate[self._blk_i].to(own.dtype) * (SingleStreamAttention.forward(self, x, p, shape) - c0)
            if r is None or human_num != 2:
                return _inner(x, encoder_hidden_states, shape, x_ref_attn_map, human_num)
            e = encoder_hidden_states.squeeze(0)
            T = e.shape[1] // 2
            own = SingleStreamAttention.forward(self, x, e[:, :T].contiguous(), shape)
            drv = SingleStreamAttention.forward(self, x, e[:, T:].contiguous(), shape)
            mask, s, kind = r
            m = mask.repeat(shape[0]).to(own.dtype)[None, :, None]
            if kind == "amp":  # drv = silence: push the region further along the own-audio direction
                return own + (s - 1) * m * (own - drv)
            return own + s * m * (drv - own)
        ca.forward = types.MethodType(fwd, ca)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate_lr", type=float, default=1e-3)
    ap.add_argument("--lora_r", type=int, default=0)
    ap.add_argument("--lora_sa", type=int, default=-1, help="LoRA on self-attention too; -1 = only for --student hid")
    ap.add_argument("--router", type=int, default=0, help="1: partner path = learned per-token blend (see add_route)")
    ap.add_argument("--router_lr", type=float, default=1e-4)
    ap.add_argument("--real", type=int, default=0, help="1: target = the real clip's velocity (flow matching on "
                    "Seamless video, real listener reactions) instead of the routed teacher")
    ap.add_argument("--it", type=int, default=0, help="1: train on multi-step InfiniteTalk (t ~ U) instead of FlashTalk")
    ap.add_argument("--head_w", type=float, default=1.0, help="loss weight in the head box (rows 30-300, cols 90-330 px)")
    ap.add_argument("--init", default=None, help="checkpoint to continue from (weights only; fresh optimizer + warmup)")
    ap.add_argument("--step0", type=int, default=0, help="step the --init checkpoint was saved at")
    ap.add_argument("--dump_delta", type=int, default=0, help="N > 0: no training; with --it 1 --init <L-teacher ckpt> "
                    "write N records of (teacher - plain InfiniteTalk) velocity on the new frames at 4-step student "
                    "timesteps to --out (the nuisance self-attention LoRA is dropped, router x --rscale)")
    ap.add_argument("--rscale", type=float, default=1.0)
    ap.add_argument("--dscale", type=float, default=1.0, help="multiply the dumped teacher delta in the target")
    ap.add_argument("--delta_dir", default=None, help="train the 4-step student towards FlashTalk + recorded delta")
    ap.add_argument("--nuisance_sa", type=int, default=0, help="1: the self-attention LoRA only absorbs the dataset's "
                    "look during training and is dropped at inference (eval/route_gen_v3.py)")
    ap.add_argument("--plora", type=int, default=0, help="1: the audio cross-attention LoRA acts on the partner stream only")
    ap.add_argument("--tdata", default=None, help="output-level distillation: dir of teacher renders <stem>.mp4 "
                    "(eval_out/tdata/render.sh, 20 s windows listed in <tdata>/../src/list.txt); with --real 1 the "
                    "student is flow-matched to the teacher's frames instead of the real clip; last --n_tval held out")
    ap.add_argument("--n_tval", type=int, default=8)
    ap.add_argument("--couple", type=int, default=0, help="1 (with --tdata): chunks aligned to the teacher's own chunks, "
                    "noise = the teacher's initial noise for that chunk (seed-42 CUDA generator, one draw per chunk), "
                    "reference = the teacher's reference image: the target is the teacher's deterministic noise->video "
                    "map, so the 4-step student has nothing to average over")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--lag", type=int, default=2)
    ap.add_argument("--mask", default="mouth")
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--amp", type=float, default=1.0, help="teacher on speaking chunks: body own-audio amplification")
    ap.add_argument("--amp_mask", default="mouth")
    ap.add_argument("--listen_frac", type=float, default=0.7)
    ap.add_argument("--n_val", type=int, default=32)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--student", default="hid", choices=["hid", "partner"],
                    help="hid: DuplexAdapter tokens from PersonaPlex states; partner: the partner's audio through a "
                         "gated cross-attention path (gates start at 0) + LoRA on the audio cross-attention")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(dev)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    log = (lambda **k: print(json.dumps(k), flush=True)) if rank == 0 else (lambda **k: None)
    rng = np.random.default_rng(a.seed + 1000 * rank + 7919 * a.step0)
    torch.manual_seed(a.seed + rank)

    t5 = T5EncoderModel(text_len=CFG.text_len, dtype=CFG.t5_dtype, device=dev,
                        checkpoint_path=str(CKPT / CFG.t5_checkpoint), tokenizer_path=str(CKPT / CFG.t5_tokenizer))
    with torch.no_grad():
        ctx = t5([PROMPT], dev)[0]
    del t5
    torch.cuda.empty_cache()
    cond = Cond(dev)
    model = load_model(bool(a.it)).to(dev).eval()
    args = dict(vars(a), cond="hid", motion_cond=0, ad_d=1024, in_drop=0.0, lora_sa=1, lora_ca=1)
    adapter = make_adapter(args, len(model.blocks)).to(dev)
    if a.dump_delta:
        a.lora_sa = 0
    install(model, adapter, a.lora_r, a.lora_r, lora_sa=a.lora_r > 0 and (a.student == "hid" if a.lora_sa < 0 else bool(a.lora_sa)), lora_ca=a.lora_r > 0)
    if a.student == "partner":
        adapter.gate.data.zero_()  # student == FlashTalk at init
        model._partner_gate = adapter.gate  # used only when the audio has 2 streams and no teacher route is set
    add_route(model)
    model.to(dev)
    model._route_stats = []
    model._plora = bool(a.plora)
    if a.router:
        model.route_w = torch.nn.Parameter(torch.zeros(len(model.blocks), model.dim, device=dev))
        model.route_b = torch.nn.Parameter(torch.zeros(len(model.blocks), device=dev))
    if a.init:
        ck = torch.load(a.init, map_location="cpu")
        if a.dump_delta:
            ck["lora"] = {k: v for k, v in ck["lora"].items() if ".self_attn." not in k}
            ck["lora"]["route_w"] = ck["lora"]["route_w"] * a.rscale
            ck["lora"]["route_b"] = ck["lora"]["route_b"] * a.rscale
        r = model.load_state_dict({k: v for k, v in ck["lora"].items() if k != "_partner_gate"}, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys
        adapter.load_state_dict(ck["adapter"]); model.to(dev); adapter.to(dev)
        if rank == 0:
            print("init from", a.init, "loaded", len(ck["lora"]), "tensors", flush=True)
    lora_ps, ad_ps = trainable(model, adapter)
    gate = [adapter.gate]
    rest = [p for p in ad_ps if p is not adapter.gate] if a.student == "hid" else []
    groups = [dict(params=rest, lr=a.lr), dict(params=gate, lr=a.gate_lr, weight_decay=0.0)]
    if lora_ps:
        groups.append(dict(params=lora_ps, lr=a.lr))
    rps = [model.route_w, model.route_b] if a.router else []
    if a.router:
        groups += [dict(params=[model.route_w], lr=a.router_lr, weight_decay=0.0),
                   dict(params=[model.route_b], lr=a.gate_lr, weight_decay=0.0)]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    allp = rest + gate + lora_ps + rps
    for p in allp:
        dist.broadcast(p.data, 0)
    wmap = torch.ones(1, 1, 90, 52, device=dev)
    wmap[..., 30 // 8:300 // 8, 90 // 8:330 // 8] = a.head_w
    wmap = wmap / wmap.mean()

    def wl(x, y):
        return (wmap * (x - y) ** 2).mean()
    mask = token_mask(a.mask, dev)
    amask = token_mask(a.amp_mask, dev)
    sil = None
    tr = Clips(False, a.lag, listen_frac=a.listen_frac)
    va = Clips(True, a.lag, listen_frac=1.0)
    for cl in (tr, va):
        cl.stems = [x for x in cl.stems if partner_stem(x) is not None]
    if a.tdata:
        import cv2
        TD = {}
        for l in open(Path(a.tdata).parent / "src/list.txt"):
            s_, st_ = l.split()
            f_ = Path(a.tdata) / f"{s_}.mp4"
            if f_.exists() and "WROTE" in (f_.with_suffix(".log").read_text() if f_.with_suffix(".log").exists() else ""):
                cp_ = cv2.VideoCapture(str(f_)); n_ = int(cp_.get(cv2.CAP_PROP_FRAME_COUNT)); cp_.release()
                TD[s_] = ((int(st_) // (NF - 5)) * (NF - 5), n_)  # renderer: output frame i = clip frame k0 * 28 + i
        ts_ = sorted(TD)
        rs_ = np.random.default_rng(7)
        rs_.shuffle(ts_)
        va.stems, tr.stems = ts_[:a.n_tval], ts_[a.n_tval:]

        def tsample(cl, rng, s=None, start=None, ref_at=None):
            s = s or cl.stems[rng.integers(len(cl.stems))]
            off, n = TD[s]
            if a.couple:
                js = list(range(1, n // (NF - 5)))
                cand = [j for j in js if listening(s, off + j * (NF - 5) - 5)]
                j = int(rng.choice(cand if cand and rng.random() < cl.listen_frac else js))
                start = off + j * (NF - 5) - 5
                smp = Clips.sample(cl, rng, s=s, start=start, ref_at=start)
                cap = cv2.VideoCapture(str(Path(a.tdata) / f"{s}.mp4"))
                cap.set(cv2.CAP_PROP_POS_FRAMES, start - off)
                fr = [cap.read()[1][:, :, ::-1].copy() for _ in range(NF)]
                cap.release()
                ref = cv2.imread(str(Path(a.tdata).parent / f"src/{s}.png"))[:, :, ::-1].copy()
                smp.update(ref=np.stack([ref]), frames=np.stack(fr), tj=j)
                return smp
            if start is None:
                start = int(rng.integers(off, off + n - NF))
                if rng.random() < cl.listen_frac:
                    for _ in range(30):
                        st = int(rng.integers(off, off + n - NF))
                        if listening(s, st):
                            start = st
                            break
            smp = Clips.sample(cl, rng, s=s, start=start, ref_at=start)
            if ref_at is None:
                far = [f for f in range(0, n, 5) if abs(f - (start - off + NF // 2)) > 3 * FPS]
                ref_at = int(far[rng.integers(len(far))]) + off
            cap = cv2.VideoCapture(str(Path(a.tdata) / f"{s}.mp4"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, ref_at - off)
            ref = cap.read()[1][:, :, ::-1].copy()
            cap.set(cv2.CAP_PROP_POS_FRAMES, start - off)
            fr = [cap.read()[1][:, :, ::-1].copy() for _ in range(NF)]
            cap.release()
            smp.update(ref=np.stack([ref]), frames=np.stack(fr), ref_at=ref_at)
            return smp
        for cl in (tr, va):
            cl.sample = types.MethodType(tsample, cl)
    log(event="setup", n_train=len(tr.stems), n_adapter=sum(p.numel() for p in ad_ps), n_lora=sum(p.numel() for p in lora_ps),
        world=world, **vars(a))

    def pseg_of(smp):
        pw = read_wav(DATA / f"{partner_stem(smp['stem'])}.wav")
        end = (smp["start"] + NF) * SR // FPS
        seg = pw[max(0, end - 8 * SR):end]
        return np.concatenate([np.zeros(8 * SR - len(seg), np.float32), seg])

    def step_pair(smp, sig, noise, hid=None, pseg=None, delta=None):
        """(student out, teacher out, base out-or-None) on the new frames; teacher / base without grad"""
        c = cond.build(smp)
        x0, mot = c["x0"], c["mot"]
        nm = mot.shape[1]
        xt = (1 - sig) * x0 + sig * noise
        xt[:, :nm] = mot
        seq_len = x0.shape[1] * x0.shape[2] * x0.shape[3] // 4
        t = torch.tensor([sig * 1000.0], device=dev)
        kw = dict(t=t, context=[ctx], seq_len=seq_len, clip_fea=c["clip_fea"], y=[c["y"]])
        lis = listening(smp["stem"], smp["start"])
        with torch.no_grad():
            LoRA.on = False
            model._duplex_tokens = None
            base = model([xt.to(CFG.param_dtype)], audio=c["audio"], **kw)[0][:, nm:].float()
            pa = cond.audio(pseg_of(smp))
            if delta is not None:
                teach = base + a.dscale * delta.to(dev).float()
            elif a.real:
                teach = (noise.float() - x0.float())[:, nm:]  # flow-matching velocity of the real clip
            elif lis:
                model._route = (mask, a.strength, "route")
                teach = model([xt.to(CFG.param_dtype)], audio=torch.cat([c["audio"], pa], 0), **kw)[0][:, nm:].float()
                model._route = None
            elif a.amp != 1 and speaking(smp["stem"], smp["start"]):
                nonlocal sil
                if sil is None:
                    sil = cond.audio(np.zeros(8 * SR, np.float32))
                model._route = (amask, a.amp, "amp")
                teach = model([xt.to(CFG.param_dtype)], audio=torch.cat([c["audio"], sil], 0), **kw)[0][:, nm:].float()
                model._route = None
            else:
                teach = base
            LoRA.on = True
        if a.student == "hid":
            model._duplex_tokens = adapter(c["hid"] if hid is None else hid)
            stu = model([xt.to(CFG.param_dtype)], audio=c["audio"], **kw)[0][:, nm:].float()
            model._duplex_tokens = None
            return stu, teach, base, lis, c["hid"]
        if pseg is not None:
            with torch.no_grad():
                pa = cond.audio(pseg)
        # model._partner_gate stays set (see setup): checkpointed blocks re-run this path during backward
        stu = model([xt.to(CFG.param_dtype)], audio=torch.cat([c["audio"], pa], 0), **kw)[0][:, nm:].float()
        return stu, teach, base, lis, pseg_of(smp)

    DREC = sorted(Path(a.delta_dir).glob("d_*.pt")) if a.delta_dir else []
    if DREC:
        log(event="delta_records", n=len(DREC))

    def drec(path):
        r = torch.load(path, map_location="cpu")
        smp = tr.sample(None, s=r["stem"], start=r["start"], ref_at=r["ref_at"])
        g = torch.Generator(device=dev).manual_seed(int(r["j"]))
        noise = torch.randn((16, 9, 90, 52), generator=g, device=dev, dtype=torch.float32).to(CFG.param_dtype)
        return smp, float(r["sig"]), noise, r["delta"]

    @torch.no_grad()
    def dump(n):
        for j in range(rank, n, world):
            f = out / f"d_{j:05d}.pt"
            if f.exists():
                continue
            rj = np.random.default_rng(10_000 + j)
            smp = tr.sample(rj)
            sig = shift_t(STEPS[j % 4]) / 1000
            g = torch.Generator(device=dev).manual_seed(j)
            noise = torch.randn((16, 9, 90, 52), generator=g, device=dev, dtype=torch.float32).to(CFG.param_dtype)
            model._route_stats = []
            stu, _, base, lis, _ = step_pair(smp, sig, noise)  # stu = L-teacher (router + partner LoRA), base = plain
            torch.save(dict(stem=smp["stem"], start=smp["start"], ref_at=smp["ref_at"], sig=sig, j=j, lis=lis,
                            delta=(stu - base).to(torch.bfloat16).cpu()), f)
            if rank == 0 and j % 40 == 0:
                print(json.dumps(dict(dump=j, lis=lis, d_rms=round((stu - base).pow(2).mean().sqrt().item(), 5))), flush=True)

    def tnoise(j):  # the renderer's j-th chunk noise (eval/route_gen_v3: torch.Generator(cuda).manual_seed(42), no other draws)
        g = torch.Generator(device=dev).manual_seed(42)
        for _ in range(j + 1):
            z = torch.randn((16, 9, 90, 52), generator=g, device=dev, dtype=torch.float32)
        return z.to(CFG.param_dtype)

    vrng = np.random.default_rng(1234)
    vitems = [(va.stems[vrng.integers(len(va.stems))], STEPS[i % 4]) for i in range(a.n_val)]

    @torch.no_grad()
    def validate():
        rows, prev = [], None
        for i in range(rank, a.n_val, world):
            if DREC:
                smp, sig, noise, dl = drec(DREC[-1 - i])
                stu, teach, base, lis, own = step_pair(smp, sig, noise, delta=dl)
            else:
                s, ts = vitems[i]
                smp = va.sample(np.random.default_rng(i), s=s)
                g = torch.Generator(device=dev).manual_seed(i)
                noise = torch.randn((16, 9, 90, 52), generator=g, device=dev, dtype=torch.float32).to(CFG.param_dtype)
                sig = shift_t(ts) / 1000
                if "tj" in smp:
                    noise = tnoise(smp["tj"])
                stu, teach, base, lis, own = step_pair(smp, sig, noise)
            r = [wl(stu, teach).item(), wl(base, teach).item(), float(lis)]
            if prev is not None:  # another clip's conversation signal (hid) / partner audio (partner)
                stu2, *_ = step_pair(smp, sig, noise, hid=prev) if a.student == "hid" else step_pair(smp, sig, noise, pseg=prev)
                r.append(wl(stu2, teach).item())
            else:
                r.append(float("nan"))
            prev = own
            rows.append(r)
        allr = [None] * world
        dist.all_gather_object(allr, rows)
        R = np.array([x for rr in allr for x in rr])
        L = R[:, 2] > 0
        ok = ~np.isnan(R[:, 3])
        return dict(val=round(R[:, 0].mean(), 5), val_base=round(R[:, 1].mean(), 5),
                    val_listen=round(R[L, 0].mean(), 5) if L.any() else None,
                    val_listen_base=round(R[L, 1].mean(), 5) if L.any() else None,
                    val_shuf=round(R[ok, 3].mean(), 5), val_p=round(R[ok, 0].mean(), 5), n_listen=int(L.sum()))

    if a.dump_delta:
        dump(a.dump_delta)
        dist.barrier(); log(event="DONE"); dist.destroy_process_group(); return
    log(step=0, **validate())
    tl, run, nl = time.time(), [], 0
    for step in range(a.step0 + 1, a.steps + 1):
        model._route_stats = []
        if DREC:
            smp, sig, noise, dl = drec(DREC[int(rng.integers(len(DREC) - a.n_val))])
            stu, teach, base, lis, _ = step_pair(smp, sig, noise, delta=dl)
        else:
            smp = tr.sample(rng)
            sig = shift_t(float(rng.uniform(1, 1000)) if a.it else STEPS[rng.integers(4)]) / 1000
            noise = torch.randn((16, 9, 90, 52), device=dev, dtype=torch.float32).to(CFG.param_dtype)
            if "tj" in smp:
                noise = tnoise(smp["tj"])
            stu, teach, base, lis, _ = step_pair(smp, sig, noise)
        loss = wl(stu, teach)
        loss.backward()
        run.append([loss.item(), wl(base, teach).item()])
        nl += lis
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in allp]
        flat = torch.cat([g.reshape(-1).float() for g in grads])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in allp:
            p.grad = flat[o:o + p.numel()].view_as(p).to(p.dtype)
            o += p.numel()
        gn = torch.nn.utils.clip_grad_norm_(allp, 1.0)
        sc = min(1.0, (step - a.step0) / 100)
        for gq in opt.param_groups:
            gq["lr"] = gq.setdefault("base_lr", gq["lr"]) * sc
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            R = np.array(run)
            log(step=step, loss=float(f"{R[:, 0].mean():.4g}"), base_gap=float(f"{R[:, 1].mean():.4g}"), listen=nl,
                gn=round(gn.item(), 3), gate=round(adapter.gate.abs().mean().item(), 4),
                **(dict(r_mean=round(torch.cat([x.flatten() for x in model._route_stats]).mean().item(), 3),
                        r_std=round(torch.cat([x.flatten() for x in model._route_stats]).std().item(), 3))
                   if model._route_stats else {}),
                s_per_step=round((time.time() - tl) / 10, 2))
            run, tl, nl = [], time.time(), 0
        if step % a.val_every == 0:
            log(step=step, **validate())
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(dict(lora=sd, adapter=adapter.state_dict(), args=args), out / f"ckpt_{step:05d}.pt")
    dist.barrier()
    log(event="DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
