"""Framing-independent motion metrics (MediaPipe Pose + FaceMesh), so renders of Mina (upper body) and real people
(full body, smaller in frame) can be compared. Positions are divided by the video's median shoulder width.
Per frame: nose, shoulder midpoint, wrists (visibility > .5), inner-lip gap / face height.
Reported separately over listening and speaking frames (centred 1.12 s audio window: listening = partner active
> 50 % and own < 20 %, speaking = own > 50 %; activity = 80 ms RMS > 0.12 * p95 as in eval/route_gen.py):
  head  = mean |d nose| per frame x100 (shoulder widths), body = same for the shoulder midpoint,
  nod   = same for nose minus shoulder midpoint, hands = same for wrists,
  sway  = std of the nose within 28-frame windows x100, mouth = mean lip gap / face height x100,
  open  = share of frames with lip gap / face height > .04.
usage: .venv-dys/bin/python eval/pose_metrics.py out.json video:wav_prefix:start_sec ...   (runs in parallel)"""
import json, subprocess, sys
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np
SR, FPS = 16000, 25


def wav(p):
    return np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar",
                                         str(SR), "-"], capture_output=True, check=True).stdout, np.float32)


def act(x):
    r = np.sqrt(np.add.reduceat(x[:len(x) // 1280 * 1280] ** 2, np.arange(0, len(x) // 1280 * 1280, 1280)) / 1280)
    return r > 0.12 * np.percentile(r, 95)  # 12.5 Hz


def one(spec):
    try:
        return _one(spec)
    except Exception as e:
        print("FAILED", spec, repr(e), flush=True)
        return None


def _one(spec):
    import mediapipe as mp
    vid, sp, st = spec.rsplit(":", 2); st = float(st)
    ao, ap = act(wav(f"{sp}.wav")), act(wav(f"{sp}_partner.wav"))
    cap = cv2.VideoCapture(vid); P = []
    with mp.solutions.pose.Pose(model_complexity=1) as pose, mp.solutions.face_mesh.FaceMesh(refine_landmarks=False) as fm:
        while True:
            ok, f = cap.read()
            if not ok: break
            h, w = f.shape[:2]; rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            r, q = pose.process(rgb), fm.process(rgb)
            row = np.full(12, np.nan)
            if r.pose_landmarks:
                L = r.pose_landmarks.landmark
                xy = lambda i: (L[i].x * w, L[i].y * h)
                row[0:2], row[2:4], row[4:6] = xy(0), xy(11), xy(12)
                for j, i in enumerate((15, 16)):
                    if L[i].visibility > .5: row[6 + 2 * j:8 + 2 * j] = xy(i)
            if q.multi_face_landmarks:
                M = q.multi_face_landmarks[0].landmark
                row[10] = abs(M[14].y - M[13].y) * h / max(1e-6, abs(M[152].y - M[10].y) * h)
            P.append(row)
    P = np.array(P); n = len(P)
    sw = np.nanmedian(np.hypot(*(P[:, 2:4] - P[:, 4:6]).T))
    nose, mid = P[:, 0:2] / sw, (P[:, 2:4] + P[:, 4:6]) / 2 / sw
    wr = [P[:, 6:8] / sw, P[:, 8:10] / sw]
    t = st + np.arange(n) / FPS; k = np.clip((t * 12.5).astype(int), 0, len(ao) - 1)
    win = lambda a: np.array([a[max(0, i - 7):i + 7].mean() for i in k])
    fo, fp = win(ao), win(ap)
    masks = {"listen": (fp > .5) & (fo < .2), "speak": fo > .5}
    sp_ = lambda a: np.hypot(*np.diff(a, axis=0).T)
    import os
    if os.environ.get("TRACK_DIR"):  # per-frame tracks for eval/timing_metrics.py
        td = Path(os.environ["TRACK_DIR"]); td.mkdir(parents=True, exist_ok=True)
        np.savez(td / (Path(vid).parent.name + "__" + Path(vid).stem + ".npz"), P=P, sw=sw, st=st,
                 ao=ao, ap=ap, fo=fo, fp=fp)
    out = {"video": vid, "frames": n, "shoulder_px": float(sw), "pose_ok": float(np.mean(~np.isnan(P[:, 0])))}
    for name, m in masks.items():
        m1 = m[1:] & m[:-1]
        sway = [np.nanstd(nose[i:i + 28], 0).sum() for i in range(0, n - 27, 28) if m[i:i + 28].all()]
        out[name] = dict(frac=float(m.mean()), head=100 * float(np.nanmean(sp_(nose)[m1])),
                         body=100 * float(np.nanmean(sp_(mid)[m1])), nod=100 * float(np.nanmean(sp_(nose - mid)[m1])),
                         hands=100 * float(np.nanmean(np.concatenate([sp_(x)[m1] for x in wr]))),
                         sway=100 * float(np.mean(sway)) if sway else None,
                         mouth=100 * float(np.nanmean(P[m, 10])), open=float(np.nanmean(P[m, 10] > .04)))
    return out


if __name__ == "__main__":
    with Pool(min(16, len(sys.argv) - 2)) as p:
        res = p.map(one, sys.argv[2:])
    res = [r for r in res if r is not None]
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for r in res:
        print(f"{r['video'].split('/')[-1]:44s}", " | ".join(
            f"{m}: " + " ".join(f"{k} {v:.2f}" for k, v in r[m].items() if v is not None) for m in ("listen", "speak")))
