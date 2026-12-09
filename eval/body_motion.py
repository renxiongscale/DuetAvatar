"""Upper-body motion of the rendered avatar while it listens, on the held-out test clips (Mina): mean absolute frame
difference (grey levels, 0-255) in the torso/arms region below the face, in listening frames (partner speaks, participant
silent) and talking frames. No real reference exists: real participants stand while the avatar sits."""
import json, subprocess, numpy as np, soundfile as sf, sys
from pathlib import Path
sys.path.insert(0, "eval"); from pose_metrics import wav, act
FPS, SL = 25, 28
lst = [(l.split()[0], float(l.split()[1])) for l in open("eval_out/realconv50/list.txt") if l.strip()]
SYS = {"base": "eval_out/rc50out/basecalm_kpop", "ours": "eval_out/rc50out/M2n_realconv50", "silent": "eval_out/rc50out/abl_silent", "init": "eval_out/rc50out/abl_init"}
Y0, Y1 = 330, 700  # torso and hands of Mina in the 720x416 frame (the face ends near y=300)
def frames(p, skip):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-vf", f"select=gte(n\\,{skip}),crop=416:{Y1-Y0}:0:{Y0},scale=104:{(Y1-Y0)//4},format=gray", "-vsync", "0", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, (Y1 - Y0) // 4, 104).astype(float)
res = {k: {"listen": [], "talk": []} for k in SYS}
for sp, st in lst:
    ps = {k: f"{d}/{Path(sp).name}.mp4" for k, d in SYS.items()}
    if not all(Path(p).exists() for p in ps.values()): continue
    ao, ap = act(wav(f"{sp}.wav")), act(wav(f"{sp}_partner.wav"))
    for k, p in ps.items():
        F = frames(p, int(st * FPS) % SL)[:448]; D = np.abs(np.diff(F, axis=0)).mean((1, 2)); n = len(D)
        kk = np.clip(((st + np.arange(n) / FPS) * 12.5).astype(int), 0, len(ao) - 1); o, q = ao[kk].astype(bool), ap[kk].astype(bool)
        if (q & ~o).sum() > 10: res[k]["listen"].append(D[q & ~o].mean())
        if (o & ~q).sum() > 10: res[k]["talk"].append(D[o & ~q].mean())
out = {k: {ph: round(float(np.mean(v)), 3) for ph, v in d.items()} | {"n": len(d["listen"])} for k, d in res.items()}
print(out); json.dump(out, open("eval_out/body_motion.json", "w"), indent=1)
