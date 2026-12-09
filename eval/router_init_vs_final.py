"""Router weights by region on the held-out test clips (Mina), router initialization vs final student, both at the
inference gain: per-chunk maps saved by the renderer (eval_out/rc50out/{abl_init,M2n_realconv50}/<stem>.rmap.npy)."""
import json, subprocess, numpy as np, soundfile as sf, mediapipe as mp
from pathlib import Path
from mediapipe.tasks.python import vision, BaseOptions
H, W, G = 720, 416, 16
det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path="third_party/mediapipe_models/face_landmarker.task")))
MOUTH = [61, 291, 0, 17, 13, 14, 78, 308, 82, 312, 87, 317]
lst = [(l.split()[0], float(l.split()[1])) for l in open("eval_out/realconv50/list.txt") if l.strip()]
def regions(mp4):
    fr = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", mp4, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    im = np.frombuffer(fr, np.uint8).reshape(H, W, 3).copy(); lm = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im)).face_landmarks
    if not lm: return None
    lm = np.array([[q.x * W, q.y * H] for q in lm[0]]); reg = np.full((H // G, W // G), 3)
    fx0, fy0 = lm.min(0); fx1, fy1 = lm.max(0); fy0 -= 0.35 * (fy1 - fy0); ys, xs = np.mgrid[0:H // G, 0:W // G] * G + G / 2
    reg[(ys > fy1) & (xs > fx0 - 1.2 * (fx1 - fx0)) & (xs < fx1 + 1.2 * (fx1 - fx0))] = 2
    reg[(ys >= fy0) & (ys <= fy1) & (xs >= fx0) & (xs <= fx1)] = 1
    m = lm[MOUTH]; mx0, my0 = m.min(0) - 6; mx1, my1 = m.max(0) + 6
    reg[(ys >= my0) & (ys <= my1) & (xs >= mx0) & (xs <= mx1)] = 0
    return reg
out = {}
for tag, d in [("init", "eval_out/rc50out/abl_init"), ("final", "eval_out/rc50out/M2n_realconv50")]:
    acc = {"listen": [], "talk": []}
    for sp, st in lst:
        p = Path(d) / f"{Path(sp).name}.rmap.npy"
        if not p.exists(): continue
        reg = regions(str(p).replace(".rmap.npy", ".mp4"))
        if reg is None: continue
        r = np.load(p); y, sr = sf.read(f"{sp}_partner.wav"); o, _ = sf.read(f"{sp}.wav")
        y = y if y.ndim == 1 else y.mean(1); o = o if o.ndim == 1 else o.mean(1)
        a = lambda z, i: np.sqrt((z[int((st + i * 1.12) * sr):int((st + (i + 1) * 1.12) * sr)] ** 2).mean())
        for i in range(len(r)):
            if a(y, i) > 0.02 and a(o, i) < 0.01: acc["listen"].append([r[i][reg == j].mean() for j in range(4)])
            elif a(o, i) > 0.02 and a(y, i) < 0.01: acc["talk"].append([r[i][reg == j].mean() for j in range(4)])
    out[tag] = {ph: dict(zip(["mouth", "head", "body", "background"], np.mean(v, 0).round(3).tolist()), n=len(v)) for ph, v in acc.items()}
    print(tag, out[tag])
json.dump(out, open("eval_out/router_init_vs_final.json", "w"), indent=1)
