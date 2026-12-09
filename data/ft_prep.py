"""Training clips for the duplex FlashTalk adapter (train/ft_duplex.py).

For every clip with PersonaPlex features (eval_out/feats_pplex), the participant's portrait video (1080x1920, 30 fps)
is resampled to 25 fps and cropped with one fixed portrait box per clip (aspect 416:720), framed like the character
images (nose at 26 % of the height, hips at 71 %, centred on the shoulders; medians of the clip's COCO-WholeBody
keypoints, as in data/ub_frames.py), then scaled to 416x720. The participant's own close-mic audio -> 16 kHz mono.

Out: eval_out/ft_data/<clip>.mp4 (crf 17, no audio), eval_out/ft_data/<clip>.wav (16 kHz mono).

  .venv-dys/bin/python data/ft_prep.py --jobs 32
"""
import argparse
import subprocess

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "third_party/seamless/raw/x"


def box(stem, W=1080, H=1920):
    z = np.load(RAW / f"{stem}.npz")
    k = z["boxes_and_keypoints:keypoints"].astype(np.float32)
    valid = z["boxes_and_keypoints:is_valid_box"].astype(bool)
    if valid.sum() < 100:
        return None
    k = k[valid]
    nose = np.median(k[:, 0, 1]); hip = np.median(k[:, 11:13, 1]); cx = np.median(k[:, 5:7, 0])
    h = (hip - nose) / 0.45
    w = h * 416 / 720
    return cx - w / 2, nose - 0.26 * h, w, h


def one(stem, out):
    v, a = out / f"{stem}.mp4", out / f"{stem}.wav"
    if v.exists() and a.exists():
        return stem, "skip"
    b = box(stem)
    if b is None:
        return stem, "FAIL"
    x0, y0, w, h = b
    W, H = 1080, 1920
    pad = int(max(0, -x0, -y0, x0 + w - W, y0 + h - H)) + 2
    vf = (f"fps=25,pad={W + 2 * pad}:{H + 2 * pad}:{pad}:{pad}:color=gray,"
          f"crop={int(w)}:{int(h)}:{int(x0) + pad}:{int(y0) + pad},scale=416:720:flags=area")
    r1 = subprocess.run(["ffmpeg", "-loglevel", "quiet", "-y", "-i", str(RAW / f"{stem}.mp4"), "-an", "-map", "0:v:0",
                         "-vf", vf, "-c:v", "libx264", "-crf", "17",
                         "-pix_fmt", "yuv420p", "-g", "25", str(v) + ".tmp.mp4"])
    r2 = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(RAW / f"{stem}.wav"), "-ac", "1", "-ar", "16000",
                         str(a) + ".tmp.wav"])
    if r1.returncode or r2.returncode:
        return stem, "FAIL"
    Path(str(v) + ".tmp.mp4").rename(v); Path(str(a) + ".tmp.wav").rename(a)
    return stem, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval_out/ft_data"))
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in (ROOT / "eval_out/feats_pplex").glob("*.npz"))
    n = {"ok": 0, "skip": 0, "FAIL": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (s, r) in enumerate(ex.map(lambda s: one(s, out), stems)):
            n[r] += 1
            if r == "FAIL":
                print("FAIL", s, flush=True)
            if i % 100 == 0:
                print(i, n, flush=True)
    print("PREP_DONE", n, flush=True)


if __name__ == "__main__":
    main()
