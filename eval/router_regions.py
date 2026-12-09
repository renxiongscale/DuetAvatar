"""Where the learned router sends the user's audio: mean router value r per region (mouth, rest of head, body, background)
in chunks where only the user speaks vs only the agent speaks, from the per-chunk router maps the renderer saves
(eval_out/human4/r4/<c>_f3_ours.rmap.npy, 45x26 tokens of 16 px). Regions from MediaPipe face landmarks on a frame."""
import json, subprocess
from pathlib import Path
import numpy as np, soundfile as sf, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
H, W, G = 720, 416, 16
det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path="third_party/mediapipe_models/face_landmarker.task")))
MOUTH = [61, 291, 0, 17, 13, 14, 78, 308, 82, 312, 87, 317]
out = {}
for c in "marcus priya walter diego linh poppy kenji grace rusty iris milo margaret".split():
    d = "eval_out/human4/r4" if Path(f"eval_out/human4/r4/{c}_f3_ours.rmap.npy").exists() else "eval_out/rmap3"  # same render settings
    try: r = np.load(f"{d}/{c}_f3_ours.rmap.npy")
    except FileNotFoundError: continue
    fr = subprocess.run(["ffmpeg", "-v", "error", "-ss", "3", "-i", f"{d}/{c}_f3_ours.mp4", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    im = np.frombuffer(fr, np.uint8).reshape(H, W, 3).copy()
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
    if not res.face_landmarks: print(c, "no face"); continue
    lm = np.array([[q.x * W, q.y * H] for q in res.face_landmarks[0]])
    reg = np.full((H // G, W // G), 3)  # 3 background
    fx0, fy0 = lm.min(0); fx1, fy1 = lm.max(0); fy0 -= 0.35 * (fy1 - fy0)  # include hair / forehead
    ys, xs = np.mgrid[0:H // G, 0:W // G] * G + G / 2
    reg[(ys > fy1) & (xs > fx0 - 1.2 * (fx1 - fx0)) & (xs < fx1 + 1.2 * (fx1 - fx0))] = 2  # body below the face
    reg[(ys >= fy0) & (ys <= fy1) & (xs >= fx0) & (xs <= fx1)] = 1  # head
    m = lm[MOUTH]; mx0, my0 = m.min(0) - 6; mx1, my1 = m.max(0) + 6
    reg[(ys >= my0) & (ys <= my1) & (xs >= mx0) & (xs <= mx1)] = 0  # mouth
    y, sr = sf.read(f"eval_out/selfplay/{c}_f3_partner.wav"); o, _ = sf.read(f"eval_out/selfplay/{c}_f3.wav")
    act = lambda z, i: np.sqrt((z[int(i * 1.12 * sr):int((i + 1) * 1.12 * sr)] ** 2).mean())
    L = [i for i in range(len(r)) if act(y, i) > 0.02 and act(o, i) < 0.01]; T = [i for i in range(len(r)) if act(o, i) > 0.02 and act(y, i) < 0.01]
    d = {}
    for nm, ch in (("listen", L), ("talk", T)):
        mm = r[ch].mean(0); d[nm] = {k: float(mm[reg == j].mean()) for j, k in enumerate(["mouth", "head", "body", "background"])}
    d["n"] = [len(L), len(T)]; out[c] = d
    print(c, d["n"], " ".join(f"{s}: " + " ".join(f"{k[:4]} {v:.2f}" for k, v in d[s].items()) for s in ("listen", "talk")))
json.dump(out, open("eval_out/router_regions.json", "w"), indent=1)
for s in ("listen", "talk"):
    print("MEAN", s, {k: round(float(np.mean([out[c][s][k] for c in out])), 2) for k in ["mouth", "head", "body", "background"]})
