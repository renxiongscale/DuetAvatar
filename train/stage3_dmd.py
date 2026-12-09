"""Distribution-matching distillation (DMD) of the multi-step listener L2 into the 4-step FlashTalk router student.

Earlier output-level attempts (D1, D2, T1-T3) regressed the 4-step student onto L2's velocities or frames; a 4-step
model regressed onto a multi-modal target averages the motion and comes out stiff. DMD instead matches
distributions: the generator G samples x0 with its own 4-step chain, and is pushed along
    grad = x0_fake(x_t) - x0_real(x_t),  x_t = noised G sample,
where x0_real is L2 (InfiniteTalk + router x rscale + partner LoRA, text/audio CFG as in its renderer) and x0_fake is
a copy of L2 kept fitted (flow matching) to G's current samples. Its fixed point is p_G = p_L2.

Models: G = FlashTalk + router/LoRA (init d10), T = one InfiniteTalk whose LoRA/router tensors are swapped between
the frozen "real" set and the trainable "fake" set (two 14B DiTs on one GPU instead of three).

  torchrun --nproc_per_node=6 train/dmd.py --out eval_out/distill/M1
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.ft_duplex import (CFG, CKPT, DATA, FPS, NF, PROMPT, SR, STEPS, Clips, Cond, LoRA,  # noqa: E402
                             T5EncoderModel, install, load_model, make_adapter, read_wav, shift_t)
from train.stage2_router_init import add_route, listening, partner_stem  # noqa: E402


def build(it, ck_path, rscale, dev, sa=False):
    model = load_model(it).to(dev).eval()
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    args = ck["args"]
    adapter = make_adapter(args, len(model.blocks)).to(dev)
    install(model, adapter, args["lora_r"], args["lora_r"], grad_ckpt=True, lora_sa=sa, lora_ca=True)
    model._plora = bool(args.get("plora") or 0)
    sd = {k: v for k, v in ck["lora"].items() if ".self_attn." not in k and k != "_partner_gate"}
    sd["route_w"] = sd["route_w"] * rscale
    sd["route_b"] = sd["route_b"] * rscale
    model.route_w = torch.nn.Parameter(torch.zeros_like(sd["route_w"]))
    model.route_b = torch.nn.Parameter(torch.zeros_like(sd["route_b"]))
    r = model.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys
    adapter.load_state_dict(ck["adapter"])
    model.to(dev); adapter.to(dev)
    add_route(model)
    model._route_stats = []
    model._partner_gate = adapter.gate
    names = [n for n, p in model.named_parameters() if ".A." in n or ".B." in n or n in ("route_w", "route_b")]
    assert len(names) == len(sd) + (len(model.blocks) * 8 if sa else 0), (len(names), len(sd))
    ps = dict(model.named_parameters())
    plist = [ps[n] for n in names]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in plist:
        p.requires_grad_(True)
    return model, plist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--g_init", default="eval_out/distill/d10/ckpt_03000.pt")
    ap.add_argument("--g_rscale", type=float, default=1.0)
    ap.add_argument("--t_ckpt", default="eval_out/distill/L2/ckpt_01500.pt")
    ap.add_argument("--t_rscale", type=float, default=1.5)
    ap.add_argument("--lr_g", type=float, default=2e-6)
    ap.add_argument("--lr_f", type=float, default=2e-6)
    ap.add_argument("--router_lr", type=float, default=1e-5)
    ap.add_argument("--fake_ratio", type=int, default=2, help="fake-score updates per generator update")
    ap.add_argument("--cfg_text", type=float, default=5.0)
    ap.add_argument("--cfg_audio", type=float, default=4.0)
    ap.add_argument("--shift", type=float, default=7.0)
    ap.add_argument("--tmin", type=float, default=0.02)
    ap.add_argument("--tmax", type=float, default=0.98)
    ap.add_argument("--listen_frac", type=float, default=0.6)
    ap.add_argument("--save_every", type=int, default=100)
    ap.add_argument("--g_sa", type=int, default=0, help="1: G also gets self-attention LoRA (B=0 init): the audio "
                    "cross-attention LoRA alone cannot change posture / gesture repertoire")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    lr_ = int(os.environ.get("LOCAL_RANK", 0))
    dev, dev_t = torch.device("cuda", 2 * lr_), torch.device("cuda", 2 * lr_ + 1)  # G + conditioning | L2 real/fake
    torch.cuda.set_device(dev)
    out = Path(a.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    log = (lambda **k: print(json.dumps(k), flush=True)) if rank == 0 else (lambda **k: None)
    rng = np.random.default_rng(a.seed + 1000 * rank)
    torch.manual_seed(a.seed + rank)

    t5 = T5EncoderModel(text_len=CFG.text_len, dtype=CFG.t5_dtype, device=dev,
                        checkpoint_path=str(CKPT / CFG.t5_checkpoint), tokenizer_path=str(CKPT / CFG.t5_tokenizer))
    with torch.no_grad():
        ctx = t5([PROMPT], dev)[0]
        neg = t5([CFG.sample_neg_prompt], dev)[0]
    del t5
    torch.cuda.empty_cache()
    cond = Cond(dev)
    G, gp = build(False, a.g_init, a.g_rscale, dev, sa=bool(a.g_sa))
    T, fp = build(True, a.t_ckpt, a.t_rscale, dev_t)
    ctx_t, neg_t = ctx.to(dev_t), neg.to(dev_t)
    real = [p.detach().clone() for p in fp]  # frozen L2 tensors; fp (the module's own tensors) = the fake score
    fake = [p.data for p in fp]

    def use(ts):
        for p, t in zip(fp, ts):
            p.data = t
    log(event="setup", n_g=sum(p.numel() for p in gp), n_f=sum(p.numel() for p in fp), world=world,
        mem=round(torch.cuda.memory_allocated() / 2 ** 30, 1), **vars(a))

    def groups(ps, lr):
        r = [p for p in ps if p.dim() == 2 and p.shape[0] == len(G.blocks)]
        return [dict(params=[p for p in ps if all(p is not q for q in r)], lr=lr),
                dict(params=r, lr=a.router_lr, weight_decay=0.0)]
    opt_g = torch.optim.AdamW(groups(gp, a.lr_g), weight_decay=0.0, betas=(0.0, 0.999))
    opt_f = torch.optim.AdamW(groups(fp, a.lr_f), weight_decay=0.0, betas=(0.0, 0.999))
    for p in gp + fp:  # NCCL works on this rank's current device: stage dev_t tensors through dev
        b = p.data.to(dev)
        dist.broadcast(b, 0)
        p.data.copy_(b)

    tr = Clips(False, 2, listen_frac=a.listen_frac)
    tr.stems = [x for x in tr.stems if partner_stem(x) is not None]

    def pseg_of(smp):
        pw = read_wav(DATA / f"{partner_stem(smp['stem'])}.wav")
        end = (smp["start"] + NF) * SR // FPS
        seg = pw[max(0, end - 8 * SR):end]
        return np.concatenate([np.zeros(8 * SR - len(seg), np.float32), seg])

    ts4 = [shift_t(t) / 1000 for t in STEPS] + [0.0]

    def fwd(m, x, sig, c, audio, context):
        d = m.route_w.device
        t = torch.tensor([sig * 1000.0], device=d)
        return m([x.to(d, CFG.param_dtype)], t=t, context=[context.to(d)], seq_len=c["seq_len"],
                 clip_fea=c["clip_fea"].to(d), y=[c["y"].to(d)], audio=audio.to(d))[0].float()

    def gen(c, audio, k):
        """G's 4-step chain (eval/route_gen_v3.py) up to step k without grad, step k with grad -> x0 (float)"""
        mot, nm = c["mot"], c["mot"].shape[1]
        lat = torch.randn(c["x0"].shape, device=dev)
        lat[:, :nm] = mot.float()
        with torch.no_grad():
            for i in range(k):
                x0 = lat - ts4[i] * fwd(G, lat, ts4[i], c, audio, ctx)
                lat = (1 - ts4[i + 1]) * x0 + ts4[i + 1] * torch.randn_like(x0)
                lat[:, :nm] = mot.float()
        x0 = lat - ts4[k] * fwd(G, lat, ts4[k], c, audio, ctx)
        return torch.cat([mot.float(), x0[:, nm:]], 1)

    def noised(x0, nm):
        u = float(rng.uniform(a.tmin, a.tmax))
        sig = a.shift * u / (1 + (a.shift - 1) * u)
        eps = torch.randn_like(x0)
        xt = (1 - sig) * x0 + sig * eps
        xt[:, :nm] = x0[:, :nm]
        return xt, sig, eps

    def sample():
        smp = tr.sample(rng)
        c = cond.build(smp)
        c["seq_len"] = c["x0"].shape[1] * c["x0"].shape[2] * c["x0"].shape[3] // 4
        audio = torch.cat([c["audio"], cond.audio(pseg_of(smp))], 0)
        return smp, c, audio

    def allreduce(ps):
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
        flat = torch.cat([g.reshape(-1).float().to(dev) for g in grads])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in ps:
            p.grad = flat[o:o + p.numel()].view_as(p).to(p.device, p.dtype)
            o += p.numel()
        return torch.nn.utils.clip_grad_norm_(ps, 1.0)

    tl, run = time.time(), []
    for step in range(1, a.steps + 1):
        sc = min(1.0, step / 50)
        # ---- fake score: flow matching on G's current samples
        lf = []
        for _ in range(a.fake_ratio):
            smp, c, audio = sample()
            nm = c["mot"].shape[1]
            with torch.no_grad():
                x0g = gen(c, audio, int(rng.integers(4)))
            xt, sig, eps = noised(x0g, nm)
            use(fake)
            v = fwd(T, xt, sig, c, audio, ctx_t)
            loss_f = ((v[:, nm:] - (eps - x0g).to(dev_t)[:, nm:]) ** 2).mean()
            loss_f.backward()
            allreduce(fp)
            for gq in opt_f.param_groups:
                gq["lr"] = gq.setdefault("base_lr", gq["lr"]) * sc
            opt_f.step(); opt_f.zero_grad(set_to_none=True)
            lf.append(loss_f.item())
        # ---- generator: DMD
        smp, c, audio = sample()
        nm = c["mot"].shape[1]
        lis = listening(smp["stem"], smp["start"])
        x0g = gen(c, audio, int(rng.integers(4)))
        with torch.no_grad():
            xt, sig, _ = noised(x0g.detach(), nm)
            use(real)
            za = torch.cat([torch.zeros_like(audio[:1]), audio[1:]], 0)
            vc = fwd(T, xt, sig, c, audio, ctx_t)
            vt = fwd(T, xt, sig, c, audio, neg_t)
            vu = fwd(T, xt, sig, c, za, neg_t)
            vr = (vu + a.cfg_text * (vc - vt) + a.cfg_audio * (vt - vu)).to(dev)
            use(fake)
            vf = fwd(T, xt, sig, c, audio, ctx_t).to(dev)
            x0r, x0f = xt - sig * vr, xt - sig * vf
            w = (x0g.detach() - x0r)[:, nm:].abs().mean().clamp_min(1e-4)
            grad = (x0f - x0r)[:, nm:] / w
            gap = (x0g.detach() - x0r)[:, nm:].pow(2).mean().item()
        loss_g = 0.5 * ((x0g[:, nm:] - (x0g[:, nm:] - grad).detach()) ** 2).mean()
        loss_g.backward()
        for p in fp:
            p.grad = None
        gn = allreduce(gp)
        for gq in opt_g.param_groups:
            gq["lr"] = gq.setdefault("base_lr", gq["lr"]) * sc
        opt_g.step(); opt_g.zero_grad(set_to_none=True)
        run.append([np.mean(lf), loss_g.item(), gap, grad.pow(2).mean().item(), float(lis)])
        if step % 5 == 0:
            R = np.array(run)
            log(step=step, loss_f=float(f"{R[:, 0].mean():.4g}"), loss_g=float(f"{R[:, 1].mean():.4g}"),
                gap_real=float(f"{R[:, 2].mean():.4g}"), dmd=float(f"{R[:, 3].mean():.4g}"), listen=int(R[:, 4].sum()),
                gn=round(gn.item(), 3), r_g=round(G.route_w.abs().mean().item(), 5),
                s_per_step=round((time.time() - tl) / 5, 1), mem=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
            run, tl = [], time.time()
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            gpn = dict(G.named_parameters())
            sd = {n: p.detach().cpu() for n, p in gpn.items() if p.requires_grad}
            sd["_partner_gate"] = G._partner_gate.detach().cpu()
            ck0 = torch.load(a.g_init, map_location="cpu", weights_only=False)
            torch.save(dict(lora=sd, adapter=ck0["adapter"], args=ck0["args"]), out / f"ckpt_{step:05d}.pt")
    dist.barrier()
    log(event="DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
