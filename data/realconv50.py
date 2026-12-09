"""Benchmark set (realconv50): up to 50 val sessions, at most 3 per participant; superset of realconv8b + the 2 old ones.
Original doc: Held-out real-conversation eval set: 8 val sessions (train.ft_duplex.is_val), one participant each, a 20 s window
with ~50 % listening (energy rule), so both listening and speaking metrics exist. Writes eval_out/realconv8/<stem>.wav,
<stem>_partner.wav (symlinks to ft_data), real_<stem>.mp4 (muted 20 s cut) and windows.json {stem: start_sec}."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from train.ft_duplex import DATA, ENERGY, is_val
from train.stage2_router_init import partner_stem
OUT = ROOT / "eval_out/realconv50"; OUT.mkdir(exist_ok=True)
used = set()
from collections import Counter
people = Counter()
stems = sorted(p.stem for p in DATA.glob("*.wav") if "." not in p.stem and is_val(p.stem) and p.stem not in used)
rng = np.random.default_rng(0); rng.shuffle(stems)
sel, sess = {}, set()
for s in stems:
    pre = "_".join(s.split("_")[:3])
    if pre in sess or people[s.split("_")[3]] >= 3 or partner_stem(s) is None or not (ENERGY / f"{s}.npy").exists(): continue
    e = np.load(ENERGY / f"{s}.npy"); lis = (e[:, 1] > -2) & (e[:, 0] <= -2); spk = (e[:, 0] > -2)
    L = 250  # 20 s at 12.5 Hz
    best, bs = None, -1
    for st in range(25 * 12, len(lis) - L - 25, 25):  # skip the first 30 s
        sc = min(lis[st:st + L].mean(), spk[st:st + L].mean())
        if sc > bs: best, bs = st, sc
    if best is None or bs < 0.3: continue
    sel[s] = round(best / 12.5, 1); sess.add(pre); people[s.split("_")[3]] += 1
    p = partner_stem(s)
    for src, dst in [(DATA / f"{s}.wav", OUT / f"{s}.wav"), (DATA / f"{p}.wav", OUT / f"{s}_partner.wav")]:
        if not dst.exists(): dst.symlink_to(src)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(sel[s]), "-t", "20", "-i", str(DATA / f"{s}.mp4"),
                    "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(OUT / f"real_{s}.mp4")], check=True)
    print(s, sel[s], f"min(listen,speak)={bs:.2f}", flush=True)
    if len(sel) == 50: break
(OUT / "windows.json").write_text(json.dumps(sel, indent=1))
