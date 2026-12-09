"""per-frame face features with the official MediaPipe FaceLandmarker (52 ARKit blendshapes + head pitch/yaw/roll).
usage: face_feats.py <out_dir> video.mp4 ...   -> <out_dir>/<stem>.npy  (frames x 55, NaN where no face)"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2
MODEL = "third_party/mediapipe_models/face_landmarker.task"
def angles(M):
    R = np.array(M)[:3, :3]
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2])); yaw = np.degrees(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0])); return [pitch, yaw, roll]
def one(args):
    vid, out = args
    if Path(out).exists(): return out
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    opt = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.VIDEO,
                                       output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1)
    cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS) or 25; F = []; i = 0
    import os; MAXF = int(os.environ.get("MAXF", "0"))
    with vision.FaceLandmarker.create_from_options(opt) as fl:
        while not (MAXF and i >= MAXF):
            ok, f = cap.read()
            if not ok: break
            r = fl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps)); i += 1
            row = np.full(55, np.nan, np.float32)
            if r.face_blendshapes:
                row[:52] = [c.score for c in r.face_blendshapes[0]]; row[52:] = angles(r.facial_transformation_matrixes[0])
            F.append(row)
    np.save(out, np.array(F)); return out
if __name__ == "__main__":
    od = Path(sys.argv[1]); od.mkdir(parents=True, exist_ok=True)
    jobs = [(v, str(od / (Path(v).stem + ".npy"))) for v in sys.argv[2:]]
    with Pool(min(16, len(jobs))) as p:
        for o in p.imap_unordered(one, jobs): print("ok", o, flush=True)
