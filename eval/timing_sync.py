"""Two analyses on the held-out test clips, same clips and tracks as eval/turn_metrics.py:
1. Event-locked head-speed trajectories around partner pauses (yield events), per system -> figure data.
2. Whose voice moves the mouth: per clip, correlation of jawOpen with the log energy of the participant's own audio
   and of the partner's audio, in frames where only the participant speaks (talk), only the partner speaks (listen),
   and both speak (overlap). Real listeners give the reference.
usage: timing_sync.py <list.txt> real_dir tag=dir ... -> eval_out/timing_sync.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "eval")
from pose_metrics import wav, act
FPS, SL, NCOMMON = 25, 28, 448
NAMES = json.load(open("eval_out/ff/names.json"))[1:]
JAW = NAMES.index("jawOpen")
PRE, POST = int(1.5 * FPS), int(1.0 * FPS)


def load(npy, skip):
    X = np.load(npy).astype(np.float64)
    if X.ndim < 2: return None
    X = X[skip:skip + NCOMMON, 1:]; ok = ~np.isnan(X).any(1)
    if ok.mean() < .5: return None
    X[~ok] = np.nanmedian(X[ok], 0); X = X - np.median(X, 0)
    hs = np.abs(np.diff(X[:, 51:54], axis=0, prepend=X[:1, 51:54])).sum(1)
    return X[:, JAW], hs


def energy(wavp, st, n):
    x = wav(wavp); h = 16000 // FPS; i0 = int(st * 16000)
    return np.log(np.array([np.sqrt((x[i0 + j * h:i0 + (j + 1) * h] ** 2).mean() + 1e-8) if i0 + (j + 1) * h <= len(x) else 1e-4 for j in range(n)]))


def vad(sp, st, n):
    ao, ap = act(wav(f"{sp}.wav")), act(wav(f"{sp}_partner.wav"))
    k = np.clip(((st + np.arange(n) / FPS) * 12.5).astype(int), 0, len(ao) - 1)
    return ao[k].astype(bool), ap[k].astype(bool)


def yields(o, p, n, shift=0):
    ev = [i for i in range(FPS, n) if p[i - 1] and not p[i] and not o[i:i + FPS].any()]
    return [i + shift for i in ev if PRE <= i + shift < n - POST]


lst = [(l.split()[0], float(l.split()[1])) for l in open(sys.argv[1]).read().split("\n") if l.strip()]
SYS = [("real", sys.argv[2])] + [tuple(a.split("=")) for a in sys.argv[3:]]
def ps(name, d, sp, st):
    stem = Path(sp).name
    return (f"{d}/real_{stem}.npy", 0) if name == "real" else (f"{d}/{stem}.npy", int(st * FPS) % SL)
VALID = [ci for ci, (sp, st) in enumerate(lst) if all(Path(ps(n, d, sp, st)[0]).exists() and load(*ps(n, d, sp, st)) is not None for n, d in SYS)]
print(f"clips valid for all systems: {len(VALID)}/{len(lst)}")
out = {"clips": len(VALID), "traj": {}, "sync": {}}
for name, d in SYS + [("real_shift3s", sys.argv[2])]:
    tr, cor = [], {k: [] for k in ("talk_own", "listen_partner", "overlap_own", "overlap_partner")}
    for ci in VALID:
        sp, st = lst[ci]
        jaw, hs = load(*ps("real" if name == "real_shift3s" else name, d, sp, st)); n = len(jaw)
        o, p = vad(sp, st, n)
        tr += [hs[i - PRE:i + POST] for i in yields(o, p, n, int(3 * FPS) if name == "real_shift3s" else 0)]
        if name == "real_shift3s": continue
        eo, ep = energy(f"{sp}.wav", st, n), energy(f"{sp}_partner.wav", st, n)
        def c(mask, e):
            return float(np.corrcoef(jaw[mask], e[mask])[0, 1]) if mask.sum() >= 25 and jaw[mask].std() > 1e-6 else None
        for k, m, e in (("talk_own", o & ~p, eo), ("listen_partner", p & ~o, ep), ("overlap_own", o & p, eo), ("overlap_partner", o & p, ep)):
            v = c(m, e)
            if v is not None: cor[k].append(v)
    T = np.array(tr); out["traj"][name] = {"mean": T.mean(0).tolist(), "sem": (T.std(0) / np.sqrt(len(T))).tolist(), "n": len(T)}
    if name != "real_shift3s":
        out["sync"][name] = {k: {"mean": float(np.mean(v)), "sem": float(np.std(v) / np.sqrt(len(v))), "n": len(v)} for k, v in cor.items() if v}
        print(name, " ".join(f"{k} {out['sync'][name][k]['mean']:+.2f}±{out['sync'][name][k]['sem']:.2f}(n{out['sync'][name][k]['n']})" for k in out["sync"][name]))
json.dump(out, open("eval_out/timing_sync.json", "w"), indent=1)
