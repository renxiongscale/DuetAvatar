"""Low-dimensional turn-taking signals for the duplex FlashTalk adapter (train/ft_duplex.py --cond energy).

Per clip with ft_data, at 12.5 Hz (80 ms frames, the PersonaPlex step): log RMS of the participant's own close mic and
of the partner's (the other participant of the same V_S_I session, as in data/backbone_feats.py pairs()), each
referenced to that channel's speech level (its 95th percentile), so mic gain does not carry identity.

Out: eval_out/ft_energy/<clip>.npy (n_steps, 2) float32 [own, partner].

  .venv-dys/bin/python data/ft_energy.py --jobs 32
"""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "third_party/seamless/raw/x"
DATA = ROOT / "eval_out/ft_data"
SR, HOP = 16000, 1280


def load(p):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32)


def lrms(x):
    n = len(x) // HOP
    e = np.log(np.sqrt((x[:n * HOP].reshape(n, HOP) ** 2).mean(1)) + 1e-4)
    return (e - np.percentile(e, 95)).astype(np.float32)


def energy(own, partner):
    a, b = lrms(own), lrms(partner)
    n = max(len(a), len(b))
    pad = lambda e: np.concatenate([e, np.full(n - len(e), -8.0, np.float32)])
    return np.stack([pad(a), pad(b)], 1)


def partner_of(stem):
    pre = stem.rsplit("_", 1)[0]
    c = [p.stem for p in RAW.glob(f"{pre}_*.wav") if p.stem != stem and (RAW / f"{p.stem}.json").exists()]
    return c[0] if len(c) == 1 else None


def one(stem, out):
    f = out / f"{stem}.npy"
    if f.exists():
        return "skip"
    p = partner_of(stem)
    if p is None:
        return "FAIL"
    np.save(f, energy(load(DATA / f"{stem}.wav"), load(RAW / f"{p}.wav")))
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval_out/ft_energy"))
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in DATA.glob("*.mp4") if (DATA / f"{p.stem}.wav").exists())
    n = {"ok": 0, "skip": 0, "FAIL": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for s, r in zip(stems, ex.map(lambda s: one(s, out), stems)):
            n[r] += 1
            if r == "FAIL":
                print("FAIL", s, flush=True)
    print("ENERGY_DONE", n, flush=True)


if __name__ == "__main__":
    main()
