"""Duplex FlashTalk: condition the SoulX-FlashTalk-14B video generator on PersonaPlex's conversation state.

FlashTalk (Wan2.1-I2V-14B + InfiniteTalk audio cross-attention, distilled to 4 steps) animates one image from the
person's own speech (wav2vec). It has no notion of the other speaker, so the character freezes while listening. Here
the frozen full-duplex backbone's hidden states (PersonaPlex 7B, layers 15/19/23, eval_out/feats_pplex: the agent
has heard both channels) are turned into K extra tokens per latent frame by a small adapter. Every block reads them
through its own audio cross-attention weights in a second attention call whose output is added with a per-block
gate that starts at zero (Flamingo-style), so step 0 is exactly FlashTalk. LoRA on self-attention and the audio
cross-attention lets the generator learn listening behaviour (nods, smiles, gaze, back-channels) from the
Seamless Interaction participants' video.

Training sample = one streaming chunk exactly as generate_video.py --audio_encode_mode stream builds it:
  33 frames (25 fps, 416x720, data/ft_prep.py), first 5 = motion context (encoded alone -> 2 clean latent frames),
  y = mask + VAE([reference frame of the same clip >= 3 s away, 32 zero frames]), CLIP of the reference,
  audio = wav2vec over the 8 s of own-mic audio ending at the chunk end (index window +-2, clamped at the end),
  duplex = hid[p_end - W + 1 .. p_end] for each latent frame, p_end = (last video frame of the latent frame)//2 + lag.
Loss: flow-matching velocity MSE (x_t = (1-s) x0 + s eps, target eps - x0) on the 7 generated latent frames, at the
4 timesteps the distilled sampler uses (1000/750/500/250, shift 5).

  torchrun --nproc_per_node=8 train/ft_duplex.py --out eval_out/ft_duplex/r0   (run with .venv-flash)
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
FT = ROOT / "third_party/SoulX-FlashTalk"
sys.path.insert(0, str(FT))
from flash_talk.infinite_talk.audio_analysis.wav2vec2 import Wav2Vec2Model  # noqa: E402
from flash_talk.infinite_talk.configs import multitalk_14B as CFG  # noqa: E402
from flash_talk.infinite_talk.modules.multitalk_attention import SingleStreamAttention  # noqa: E402
from flash_talk.infinite_talk.modules.multitalk_model import WanModel  # noqa: E402
from flash_talk.infinite_talk.utils.multitalk_utils import loudness_norm  # noqa: E402
from flash_talk.wan.modules import CLIPModel, T5EncoderModel, WanVAE  # noqa: E402

CKPT = FT / "models/SoulX-FlashTalk-14B"
W2V = FT / "models/chinese-wav2vec2-base"
DATA = ROOT / "eval_out/ft_data"
FEATS = ROOT / "eval_out/feats_pplex"
MOT = ROOT / "eval_out/fuha_lat"
ENERGY = ROOT / "eval_out/ft_energy"  # data/ft_energy.py: (n_steps, 2) own / partner log RMS at 12.5 Hz
H, Wd, NF, NM, SR, FPS = 720, 416, 33, 5, 16000, 25
PROMPT = ("A person is having a friendly conversation, talking and listening naturally. "
          "Only the foreground character is moving, the background remains static.")
STEPS = [1000.0, 750.0, 500.0, 250.0]


def shift_t(t, shift=5.0):
    t = t / 1000
    return 1000 * shift * t / (1 + (shift - 1) * t)


def is_val(clip):
    return int(hashlib.md5(clip.split("_")[3].encode()).hexdigest(), 16) % 1000 < 150


# ---------------------------------------------------------------- trainable parts
class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.s = alpha / r

    on = True  # class-wide switch: False = the frozen base model (face-anchor pass)

    def forward(self, x):
        if not LoRA.on:
            return self.base(x)
        return self.base(x) + (self.B(self.A(x.float())) * self.s).to(x.dtype)


class DuplexAdapter(nn.Module):
    """hid window (B, N_lat, W, 3, 4096) -> K tokens (B, N_lat, K, 768) + one zero-init gate per DiT block."""

    def __init__(self, n_blocks, W=8, L=3, din=4096, d=1024, K=16, dout=768, n_aux=32, in_drop=0.0):
        super().__init__()
        self.in_drop = nn.Dropout(in_drop)
        self.aux = nn.Linear(d, n_aux)  # motion-intent head (aux loss: the participant's body-motion PCA)
        self.last_aux = None
        self.W, self.K = W, K
        self.inp = nn.Linear(L * din, d)
        self.pos = nn.Parameter(torch.randn(W, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.q = nn.Parameter(torch.randn(K, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.out = nn.Linear(d, dout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)  # zero tokens at init (see install)
        self.gate = nn.Parameter(torch.ones(n_blocks))
        self.mot = None  # set by enable_motion: explicit body-motion condition (n_aux PCA deltas + present flag)

    def enable_motion(self, n_aux=32, p_drop=0.3):
        d = self.inp.out_features
        self.mot = nn.Sequential(nn.Linear(n_aux + 1, d), nn.GELU(), nn.Linear(d, d))
        self.mot_drop = p_drop

    def forward(self, h, m=None):
        B, N, W, L, D = h.shape
        x = self.in_drop(F.layer_norm(h.float(), (D,))).reshape(B * N, W, L * D)
        x = self.enc(self.inp(x) + self.pos)
        t, _ = self.attn(self.q.expand(B * N, -1, -1), x, x)
        self.last_aux = self.aux(t.mean(1)).view(B, N, -1)
        if self.mot is not None:
            if m is None:
                m = torch.zeros(B, N, self.mot[0].in_features, device=h.device)
            m = m.float()
            if self.training and torch.rand(()) < self.mot_drop:
                m = torch.zeros_like(m)
            t = t + self.mot(m).reshape(B * N, 1, -1)
        return self.out(t).view(B, N, self.K, -1)


class EnergyAdapter(nn.Module):
    """Low-dimensional turn-taking input: (B, N_lat, W, 2) own / partner log RMS (2 s at 12.5 Hz, causal) -> K tokens.
    Same interface as DuplexAdapter; carries who talks and when, not who the speaker is."""

    def __init__(self, n_blocks, W=25, F_in=2, d=256, K=16, dout=768, n_aux=32):
        super().__init__()
        self.aux = nn.Linear(d, n_aux)
        self.last_aux = None
        self.W, self.K = W, K
        self.inp = nn.Sequential(nn.Linear(F_in, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(W, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.q = nn.Parameter(torch.randn(K, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Linear(d, dout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.gate = nn.Parameter(torch.ones(n_blocks))

    def forward(self, h):
        B, N, W, Fi = h.shape
        x = self.enc(self.inp(h.float().reshape(B * N, W, Fi) / 4) + self.pos)
        t, _ = self.attn(self.q.expand(B * N, -1, -1), x, x)
        self.last_aux = self.aux(t.mean(1)).view(B, N, -1)
        return self.out(t).view(B, N, self.K, -1)


def make_adapter(args, n_blocks):
    if args.get("cond", "hid") == "energy":
        return EnergyAdapter(n_blocks, K=args["K"], d=args.get("ad_d", 256))
    ad = DuplexAdapter(n_blocks, K=args["K"], d=args.get("ad_d", 1024), in_drop=args.get("in_drop", 0.0))
    if args.get("motion_cond", 0):
        ad.enable_motion()
    return ad


def install(model, adapter, lora_r, lora_alpha, grad_ckpt=True, lora_sa=True, lora_ca=True):
    """Wrap LoRA, route the duplex tokens through each block's audio cross-attention, checkpoint the blocks."""
    for p in model.parameters():
        p.requires_grad_(False)
    n_audio = model.audio_proj.context_tokens
    for i, blk in enumerate(model.blocks):
        sa, ca = blk.self_attn, blk.audio_cross_attn
        for name in ("q", "k", "v", "o") if lora_sa else ():
            setattr(sa, name, LoRA(getattr(sa, name), lora_r, lora_alpha))
        for name in ("q_linear", "kv_linear", "proj") if lora_r > 0 and lora_ca else ():  # lora_r 0: generator fully frozen
            setattr(ca, name, LoRA(getattr(ca, name), lora_r, lora_alpha))

        def ca_forward(self, x, encoder_hidden_states, shape=None, x_ref_attn_map=None, human_num=None, _i=i):
            e = encoder_hidden_states.squeeze(0)  # (N_t, n_audio + K, C)
            out = SingleStreamAttention.forward(self, x, e[:, :n_audio], shape)
            if e.shape[1] > n_audio:
                # all-zero tokens -> identical keys -> the attention returns the value bias, so subtracting
                # proj(v-bias) makes the duplex path exactly zero at init while its gradient is not
                kv0 = self.kv_linear(torch.zeros(1, 1, e.shape[-1], device=e.device, dtype=e.dtype))
                c0 = self.proj(kv0[..., kv0.shape[-1] // 2:])
                g = adapter.gate[_i].to(out.dtype)
                out = out + g * (SingleStreamAttention.forward(self, x, e[:, n_audio:].contiguous(), shape) - c0)
            return out
        ca.forward = types.MethodType(ca_forward, ca)
        if grad_ckpt:
            f = blk.forward
            blk.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(f)
    proj_fwd = model.audio_proj.forward

    def audio_proj_forward(a, b):
        tok = proj_fwd(a, b)
        dup = getattr(model, "_duplex_tokens", None)
        return tok if dup is None else torch.cat([tok, dup.to(tok.dtype)], 2)
    model.audio_proj.forward = audio_proj_forward


TEACHER_DIT = FT / "models/Wan2.1-I2V-14B-480P"
TEACHER_AUDIO = FT / "models/InfiniteTalk/single/infinitetalk.safetensors"


def load_model(teacher):
    """FlashTalk (4-step student) or its teacher InfiniteTalk = Wan2.1-I2V-14B-480P DiT + InfiniteTalk audio modules
    (same WanModel class and config: the student's weights are fully overwritten, every key is checked)."""
    model = WanModel.from_pretrained(str(CKPT), torch_dtype=CFG.param_dtype)
    if teacher:
        from safetensors.torch import load_file
        keys = set(model.state_dict())
        seen = set()
        for f in sorted(TEACHER_DIT.glob("diffusion_pytorch_model-*.safetensors")) + [TEACHER_AUDIO]:
            sd = load_file(str(f))
            bad = set(sd) - keys
            assert not bad, (f, list(bad)[:5])
            model.load_state_dict({k: v.to(CFG.param_dtype) for k, v in sd.items()}, strict=False)
            seen |= set(sd)
            del sd
        assert seen == keys, list(keys - seen)[:10]
    return model


def trainable(model, adapter):
    ps = [p for n, p in model.named_parameters() if ".A." in n or ".B." in n]
    for p in ps:
        p.requires_grad_(True)
    return ps, list(adapter.parameters())


# ---------------------------------------------------------------- data
class Clips:
    def __init__(self, val, lag, n_aux=32, norm=False, cond="hid", listen_frac=0.0):
        self.val, self.lag, self.n_aux, self.norm, self.cond = val, lag, n_aux, norm, cond
        self.listen_frac = listen_frac
        self._hid, self._mot = {}, {}
        ck = torch.load(ROOT / "eval_out/flow_lat/l3n/model.pt", map_location="cpu", weights_only=False)
        self.Wp, self.sd = ck["Wp"].numpy()[:, :n_aux], ck["sd"].numpy()[:n_aux]
        self.refresh()

    def refresh(self):  # data/ft_prep.py may still be writing clips
        stems = sorted(p.stem for p in DATA.glob("*.mp4") if (DATA / f"{p.stem}.wav").exists())
        self.stems = [s for s in stems if is_val(s) == self.val and (FEATS / f"{s}.npz").exists()
                      and (MOT / f"{s}.npz").exists() and (ENERGY / f"{s}.npy").exists()]

    def motion(self, s):  # (T, n_aux) clip-centred body-motion PCA (eval_out/fuha_lat, 25 fps = ft_data frames)
        if s not in self._mot:
            m = np.load(MOT / f"{s}.npz")["m"].astype(np.float32).reshape(-1, 1024)
            self._mot[s] = ((m - m.mean(0, keepdims=True)) @ self.Wp / self.sd).astype(np.float32)
            if len(self._mot) > 256:
                self._mot.pop(next(iter(self._mot)))
        return self._mot[s]

    def hid(self, s):
        if s not in self._hid:
            z = np.load(FEATS / f"{s}.npz")
            h = np.load(ENERGY / f"{s}.npy") if self.cond == "energy" else (clipnorm(z["hid"]) if self.norm else z["hid"])
            self._hid[s] = (h, z["speaking"].astype(bool))
            if len(self._hid) > 64:
                self._hid.pop(next(iter(self._hid)))
        return self._hid[s]

    def sample(self, rng, s=None, start=None, ref_at=None):
        s = s or self.stems[rng.integers(len(self.stems))]
        hid, spk = self.hid(s)
        cap = cv2.VideoCapture(str(DATA / f"{s}.mp4"))
        T = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 2 * (len(hid) - self.lag) - 2)
        if start is None:
            start = int(rng.integers(0, T - NF))
            if rng.random() < self.listen_frac:  # prefer a chunk where the partner talks and the participant does not
                e = np.load(ENERGY / f"{s}.npy")
                for _ in range(30):
                    st = int(rng.integers(0, T - NF))
                    w = e[st // 2:(st + NF) // 2]
                    if len(w) and (w[:, 1] > -2).mean() > 0.5 and (w[:, 0] > -2).mean() < 0.2:
                        start = st
                        break
        if ref_at is None:
            far = [f for f in range(0, T, 5) if abs(f - (start + NF // 2)) > 3 * FPS]
            ref_at = int(far[rng.integers(len(far))])
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref_at)
        ref = cap.read()[1][:, :, ::-1].copy()
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        fr = [cap.read()[1][:, :, ::-1].copy() for _ in range(NF)]
        cap.release()
        wav = read_wav(DATA / f"{s}.wav")
        end = (start + NF) * SR // FPS
        seg = wav[max(0, end - 8 * SR):end]
        seg = np.concatenate([np.zeros(8 * SR - len(seg), np.float32), seg])
        win = energy_window(hid, start) if self.cond == "energy" else hid_window(hid, start, self.lag)
        mo = self.motion(s)
        vel = np.abs(np.diff(mo[max(0, start - 1):start + NF], axis=0, prepend=mo[max(0, start - 1):max(0, start - 1) + 1]))
        vel = vel[-NF:]  # vel[i] = |motion[start+i] - motion[start+i-1]|
        en = np.stack([vel[0]] + [vel[4 * j - 3:4 * j + 1].mean(0) for j in range(1, (NF - 1) // 4 + 1)])
        tgt = (np.log(en + 0.02) - np.log(0.1)).astype(np.float32)  # motion energy (how much, not where)
        speak = float(spk[start // 2 + self.lag:(start + NF) // 2 + self.lag].mean())
        mc = motion_cond(mo, start)
        return dict(stem=s, start=start, ref_at=ref_at, ref=np.stack([ref]), frames=np.stack(fr), audio=seg, hid=win, speak=speak, mot_tgt=tgt,
                    mcond=mc)


def motion_cond(mo, start):
    """(9, n_aux + 1): per latent frame of the chunk starting at video frame `start`, the mean body-motion PCA of its
    video frames minus that of the last context frame (start + 4), plus a present flag = 1. Frames past the end repeat
    the last one."""
    T = len(mo)
    idx = lambda f: min(max(f, 0), T - 1)
    a = mo[idx(start + 4)]
    rows = [mo[idx(start)] - a] + [np.mean([mo[idx(f)] for f in range(start + 4 * j - 3, start + 4 * j + 1)], 0) - a
                                   for j in range(1, (NF - 1) // 4 + 1)]
    m = np.clip(10.0 * np.stack(rows), -3, 3).astype(np.float32)  # deltas ~0.04 sd; x10 ~ unit scale; clip: tracking jumps blew up the loss
    return np.concatenate([m, np.ones((len(m), 1), np.float32)], 1)


def clipnorm(h):
    """Per-clip, per-dimension standardisation (train/flow_lat.py): removes the speaker-constant part (voice
    identity) of the hidden states so the adapter cannot key on who is talking."""
    h = h.astype(np.float32)
    return ((h - h.mean(0, keepdims=True)) / (h.std(0, keepdims=True) + 1e-3)).astype(np.float16)


def hid_window(hid, start, lag, W=8):
    """(9, W, 3, 4096): for each latent frame of the chunk starting at video frame `start` (25 fps), the W PersonaPlex
    steps ending at (its last video frame)//2 + lag; latent frame j covers frame start (j=0) or start+4j-3..start+4j.
    Steps before 0 or past the end are zero."""
    last = [start] + [start + 4 * j for j in range(1, (NF - 1) // 4 + 1)]
    win = np.zeros((len(last), W, *hid.shape[1:]), np.float16)
    for j, f in enumerate(last):
        pe = min((f // 2) + lag, len(hid) - 1)
        lo = max(0, pe - W + 1)
        if pe >= 0:
            win[j, W - (pe - lo + 1):] = hid[lo:pe + 1]
    return win


def energy_window(e, start, W=25):
    """(9, W, 2): for each latent frame, the W energy steps ending at (its last video frame)//2 (causal, no lag:
    step p covers audio [80 p, 80 p + 80) ms); steps before 0 / past the end are silence (-8)."""
    last = [start] + [start + 4 * j for j in range(1, (NF - 1) // 4 + 1)]
    win = np.full((len(last), W, e.shape[1]), -8.0, np.float32)
    for j, f in enumerate(last):
        pe = min(f // 2, len(e) - 1)
        lo = max(0, pe - W + 1)
        if pe >= 0:
            win[j, W - (pe - lo + 1):] = e[lo:pe + 1]
    return win


_WAV = {}


def read_wav(p):
    if p not in _WAV:
        import soundfile as sf
        x, sr = sf.read(str(p), dtype="float32")
        assert sr == SR
        _WAV[p] = x if x.ndim == 1 else x.mean(1)
        if len(_WAV) > 64:
            _WAV.pop(next(iter(_WAV)))
    return _WAV[p]


# ---------------------------------------------------------------- conditioning
class Cond:
    def __init__(self, dev):
        self.dev = dev
        self.vae = WanVAE(vae_path=str(CKPT / CFG.vae_checkpoint), dtype=CFG.param_dtype, device=dev)
        self.clip = CLIPModel(dtype=CFG.clip_dtype, device=dev, checkpoint_path=str(CKPT / CFG.clip_checkpoint),
                              tokenizer_path=str(CKPT / CFG.clip_tokenizer))
        from transformers import Wav2Vec2FeatureExtractor
        self.w2v = Wav2Vec2Model.from_pretrained(str(W2V), local_files_only=True).to(dev).eval()
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(str(W2V), local_files_only=True)
        self.lat_h, self.lat_w = H // 8, Wd // 8

    def px(self, a):  # uint8 (T, H, W, 3) -> (1, 3, T, H, W) in [-1, 1]
        t = torch.from_numpy(a).to(self.dev).permute(3, 0, 1, 2)[None].to(CFG.param_dtype)
        return t / 127.5 - 1

    @torch.no_grad()
    def audio(self, seg, n_frames=8 * FPS):
        seg = loudness_norm(seg.astype(np.float64), SR)
        x = np.squeeze(self.fe(seg, sampling_rate=SR).input_values)
        x = torch.from_numpy(x).float().to(self.dev)[None]
        e = self.w2v(x, seq_len=n_frames, output_hidden_states=True)
        emb = torch.stack(e.hidden_states[1:], 1).squeeze(0).permute(1, 0, 2)  # (T, 12, 768)
        idx = torch.arange(n_frames - NF, n_frames)[:, None] + (torch.arange(5) - 2)[None]
        return emb[idx.clamp(0, n_frames - 1)][None]  # (1, 33, 5, 12, 768)

    @torch.no_grad()
    def build(self, smp):
        ref = self.px(smp["ref"])
        clip_fea = self.clip.visual(ref).to(CFG.param_dtype)
        pad = torch.cat([ref, torch.zeros(1, 3, NF - 1, H, Wd, device=self.dev, dtype=ref.dtype)], 2)
        cy = self.vae.encode(pad)  # (16, 9, h, w)
        msk = torch.zeros(1, NF + 3, self.lat_h, self.lat_w, device=self.dev)
        msk[:, :4] = 1
        msk = msk.view(1, (NF + 3) // 4, 4, self.lat_h, self.lat_w).transpose(1, 2)[0].to(CFG.param_dtype)
        y = torch.cat([msk, cy], 0)
        v = self.px(smp["frames"])
        x0 = self.vae.encode(v)
        mot = self.vae.encode(v[:, :, :NM])
        return dict(y=y, clip_fea=clip_fea, x0=x0, mot=mot, audio=self.audio(smp["audio"]),
                    mot_tgt=torch.from_numpy(smp["mot_tgt"]).to(self.dev)[None],
                    hid=torch.from_numpy(smp["hid"]).to(self.dev)[None],
                    mcond=torch.from_numpy(smp["mcond"]).to(self.dev)[None])


HEAD_W = 1.0  # loss weight inside the head box (set from --head_w); 1 = plain MSE
MOTION_COND = False  # --motion_cond: the adapter also sees the chunk's real body motion (teacher forcing)
FACE_ANCHOR = 0.0  # weight of the face-box anchor to the frozen model (set from --face_anchor); 0 = off
BODY_W = 1.0  # loss weight on the torso rows 330-720 (set from --body_w)


def loss_weight(shape, dev):
    """(1, 1, h, w) latent-grid weights: HEAD_W inside the head/face box (pixels rows 30-300, cols 90-330 of 720x416,
    where data/ft_prep.py and the character images put the head), 1 elsewhere, normalised to mean 1."""
    w = torch.ones(1, 1, shape[-2], shape[-1], device=dev)
    w[..., 330 // 8:, :] = BODY_W
    w[..., 30 // 8:300 // 8, 90 // 8:330 // 8] = HEAD_W
    return w / w.mean()


def forward(model, adapter, ctx, c, sigma, noise, use_duplex=True):
    """One velocity prediction for a built sample at noise level sigma (0..1)."""
    x0, mot = c["x0"], c["mot"]
    xt = (1 - sigma) * x0 + sigma * noise
    xt[:, :mot.shape[1]] = mot
    model._duplex_tokens = adapter(c["hid"], c.get("mcond") if MOTION_COND else None) if use_duplex else None
    seq_len = x0.shape[1] * x0.shape[2] * x0.shape[3] // 4
    t = torch.tensor([sigma * 1000.0], device=x0.device)
    out = model([xt.to(CFG.param_dtype)], t=t, context=[ctx], seq_len=seq_len, clip_fea=c["clip_fea"], y=[c["y"]],
                audio=c["audio"])[0]
    nm = mot.shape[1]
    err = (out[:, nm:].float() - (noise - x0)[:, nm:].float()) ** 2
    if FACE_ANCHOR > 0:  # face box: match the original model (LoRA off, no duplex tokens); elsewhere: the real frames
        with torch.no_grad():
            LoRA.on = False
            model._duplex_tokens = None  # the original model: no LoRA, no duplex tokens
            ref = model([xt.to(CFG.param_dtype)], t=t, context=[ctx], seq_len=seq_len, clip_fea=c["clip_fea"],
                        y=[c["y"]], audio=c["audio"])[0]
            LoRA.on = True
        model._duplex_tokens = None
        face = torch.zeros(1, 1, err.shape[-2], err.shape[-1], device=err.device)
        face[..., 30 // 8:300 // 8, 90 // 8:330 // 8] = 1
        w = loss_weight(err.shape, err.device) * (1 - face)
        anc = (out[:, nm:].float() - ref[:, nm:].float()) ** 2
        return (err * w).sum() / (w.sum() * err.shape[0] * err.shape[1] / w.shape[0] / w.shape[1]) * 1.0 \
            + FACE_ANCHOR * (anc * face).sum() / (face.sum() * anc.shape[0] * anc.shape[1])
    model._duplex_tokens = None
    return (err * loss_weight(err.shape, err.device)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gate_lr", type=float, default=1e-3)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lag", type=int, default=2)
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--teacher", type=int, default=0, help="1 = train on InfiniteTalk (multi-step teacher), t ~ U")
    ap.add_argument("--lora_sa", type=int, default=1, help="0 = LoRA only on the audio cross-attention")
    ap.add_argument("--clipnorm", type=int, default=0)
    ap.add_argument("--head_w", type=float, default=1.0, help="loss weight of the head box vs the rest")
    ap.add_argument("--face_anchor", type=float, default=0.0,
                    help=">0: in the face box the loss is to the frozen model's prediction (LoRA off), not the real frame")
    ap.add_argument("--motion_cond", type=int, default=0, help="1 = explicit body-motion condition on the adapter")
    ap.add_argument("--lora_ca", type=int, default=1, help="0 = no LoRA on the audio cross-attention")
    ap.add_argument("--body_w", type=float, default=1.0, help="loss weight of the torso rows vs the rest")
    ap.add_argument("--listen_frac", type=float, default=0.0, help="share of training chunks drawn from listening")
    ap.add_argument("--cond", default="hid", choices=["hid", "energy"], help="energy = own/partner loudness only")
    ap.add_argument("--in_drop", type=float, default=0.0)
    ap.add_argument("--ad_d", type=int, default=1024)
    ap.add_argument("--aux_w", type=float, default=0.0, help="weight of the motion-intent aux loss on the adapter")
    ap.add_argument("--dup_drop", type=float, default=0.0, help="drop the duplex tokens (for duplex CFG)")
    ap.add_argument("--n_val", type=int, default=24)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global HEAD_W, BODY_W, FACE_ANCHOR, MOTION_COND
    HEAD_W, BODY_W, FACE_ANCHOR, MOTION_COND = a.head_w, a.body_w, a.face_anchor, bool(a.motion_cond)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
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
    del t5
    torch.cuda.empty_cache()
    cond = Cond(dev)
    t0 = time.time()
    model = load_model(a.teacher).to(dev)
    model.eval()
    adapter = make_adapter(vars(a), len(model.blocks)).to(dev)
    install(model, adapter, a.lora_r, a.lora_r, lora_sa=bool(a.lora_sa), lora_ca=bool(a.lora_ca))
    model.to(dev)  # the new LoRA layers
    lora_ps, ad_ps = trainable(model, adapter)
    gate = [adapter.gate]
    ad_rest = [p for p in ad_ps if p is not adapter.gate]
    opt = torch.optim.AdamW([dict(params=lora_ps, lr=a.lr), dict(params=ad_rest, lr=a.lr),
                             dict(params=gate, lr=a.gate_lr, weight_decay=0.0)], weight_decay=0.01)
    allp = lora_ps + ad_ps
    for p in allp:  # identical init on every rank
        dist.broadcast(p.data, 0)
    tr = Clips(False, a.lag, norm=bool(a.clipnorm), cond=a.cond, listen_frac=a.listen_frac)
    va = Clips(True, a.lag, norm=bool(a.clipnorm), cond=a.cond)
    log(event="setup", load_s=round(time.time() - t0), n_train=len(tr.stems), n_val_clips=len(va.stems),
        n_lora=sum(p.numel() for p in lora_ps), n_adapter=sum(p.numel() for p in ad_ps), world=world, **vars(a))

    # fixed validation set: rank r owns items r, r + world, ...; same noise for every evaluation
    vrng = np.random.default_rng(1234)
    vitems = []
    for i in range(a.n_val):
        s = va.stems[vrng.integers(len(va.stems))]
        vitems.append((s, int(vrng.integers(0, 1900)), int(vrng.integers(0, 1900)), STEPS[i % 4]))

    @torch.no_grad()
    def validate():
        rows, prev = [], None
        for i in range(rank, a.n_val, world):
            s, st, rf, ts = vitems[i]
            r = np.random.default_rng(i)
            smp = va.sample(r, s=s, start=min(st, 1900), ref_at=rf)
            c = cond.build(smp)
            g = torch.Generator(device=dev).manual_seed(i)
            noise = torch.randn(c["x0"].shape, generator=g, device=dev, dtype=torch.float32).to(c["x0"].dtype)
            sig = shift_t(ts) / 1000
            l1 = forward(model, adapter, ctx, c, sig, noise, True).item()
            aux = F.mse_loss(adapter.last_aux.float(), c["mot_tgt"]).item()
            l0 = forward(model, adapter, ctx, c, sig, noise, False).item()
            own = c["hid"]
            if prev is not None:  # conversation signal of another validation clip: does the adapter use its input?
                c["hid"] = prev
                ls = forward(model, adapter, ctx, c, sig, noise, True).item()
            else:
                ls = float("nan")
            prev = own
            rows.append([l1, l0, smp["speak"], aux, ls])
        allr = [None] * world
        dist.all_gather_object(allr, rows)
        R = np.array([x for rr in allr for x in rr])
        lis = R[:, 2] < 0.3
        return dict(val_aux=round(R[:, 3].mean(), 4), val=round(R[:, 0].mean(), 5), val_nodup=round(R[:, 1].mean(), 5),
                    val_shuf=round(float(np.nanmean(R[:, 4])), 5),  # same items as val_p / val_nodup_p
                    val_p=round(float(R[~np.isnan(R[:, 4]), 0].mean()), 5),
                    val_nodup_p=round(float(R[~np.isnan(R[:, 4]), 1].mean()), 5),
                    val_listen=round(R[lis, 0].mean(), 5) if lis.any() else None,
                    val_listen_nodup=round(R[lis, 1].mean(), 5) if lis.any() else None, n_listen=int(lis.sum()))

    log(step=0, **validate())
    tl = time.time()
    run, run_aux = [], []
    for step in range(1, a.steps + 1):
        for _ in range(a.accum):
            smp = tr.sample(rng)
            c = cond.build(smp)
            ts = float(rng.uniform(1, 1000)) if a.teacher else STEPS[rng.integers(4)]
            noise = torch.randn_like(c["x0"])
            use = rng.random() >= a.dup_drop
            loss = forward(model, adapter, ctx, c, shift_t(ts) / 1000, noise, use)
            if a.aux_w > 0:
                if not use:
                    adapter(c["hid"])
                aux = F.mse_loss(adapter.last_aux.float(), c["mot_tgt"])
                run_aux.append(aux.item())
                loss = loss + a.aux_w * aux
            (loss / a.accum).backward()
            run.append(loss.item())
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in allp]
        flat = torch.cat([g.reshape(-1).float() for g in grads])
        dist.all_reduce(flat)
        flat /= world
        o = 0
        for p in allp:
            n = p.numel()
            p.grad = flat[o:o + n].view_as(p).to(p.dtype)
            o += n
        gn = torch.nn.utils.clip_grad_norm_(allp, 1.0)
        lr_scale = min(1.0, step / 100)
        for gq, base in zip(opt.param_groups, (a.lr, a.lr, a.gate_lr)):
            gq["lr"] = base * lr_scale
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            tr.refresh()
        if step % 10 == 0:
            log(n_train=len(tr.stems), step=step, loss=round(float(np.mean(run)), 5),
                aux=round(float(np.mean(run_aux)), 4) if run_aux else None, gn=round(gn.item(), 3),
                gate=round(adapter.gate.abs().mean().item(), 4), s_per_step=round((time.time() - tl) / 10, 2))
            run, run_aux, tl = [], [], time.time()
        if step % a.val_every == 0:
            log(step=step, **validate())
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            sd = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
            torch.save(dict(lora=sd, adapter=adapter.state_dict(), args=vars(a)), out / f"ckpt_{step:05d}.pt")
    dist.barrier()
    log(event="DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
