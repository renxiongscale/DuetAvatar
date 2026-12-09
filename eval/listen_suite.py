"""Listening evaluation suite on MediaPipe blendshape + head-pose tracks (eval/face_feats.py).

Every metric is reported next to real-data controls, so a reader can check that the metric separates real
listening from known-wrong behaviour before trusting it on a model:
  real          the real listener of each clip                                    (should be best)
  real_shuf     the real listener, evaluated against another clip's partner       (natural, not responsive)
  real_shift    the real listener, partner audio shifted by 5 s                   (natural, wrong timing)

Features: 51 ARKit blendshapes + pitch/yaw/roll; each clip's median is subtracted (identity / resting face removed).
Listening frames: partner speaking, own silent (energy VAD, as eval/face_metrics.py).
Window = 2 s, stride 0.48 s (12 frames), windows with >= 80% listening frames.

  LFD-mouth / LFD-upper / LFD-head : local Frechet distance of window descriptors (mean, std, mean |velocity|)
                                     per region, to the real test listeners; random 50/50 clip splits so model and
                                     real-vs-real floor use the same sample sizes
  Mode-JSD / Mode-Ent / Trans-JSD  : ECHO-style: k-means listening prototypes fitted on TRAINING listeners only;
                                     JSD of mode histograms and of mode-transition matrices to real test listeners
  P-FD / dUser                     : DyaPlex-style: FD of [listener window, partner-audio window] to real pairs;
                                     dUser = (P-FD with the model's shuffled-partner render - P-FD matched) / P-FD matched
usage: listen_suite.py <list.txt> real_dir tag=dir[,shufdir] ...
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import linalg
sys.path.insert(0, "eval")
from pose_metrics import wav, act
FPS, SL, W, S = 25, 28, 50, 12
NAMES = json.load(open("eval_out/ff/names.json"))[1:]  # drop _neutral
REG = {"mouth": [i for i, n in enumerate(NAMES) if n.startswith(("jaw", "mouth", "cheek"))],
       "upper": [i for i, n in enumerate(NAMES) if n.startswith(("brow", "eye"))],
       "head": [51, 52, 53]}
rng = np.random.default_rng(0)


def vad(wavp, st, n):
    a = act(wav(wavp)); t = st + np.arange(n) / FPS; k = np.clip((t * 12.5).astype(int), 0, len(a) - 1)
    return np.array([a[max(0, i - 7):i + 7].mean() for i in k])


def energy(wavp, st, n):
    x = wav(wavp); h = 16000 // FPS; i0 = int(st * 16000)
    e = np.array([np.sqrt((x[i0 + j * h:i0 + (j + 1) * h] ** 2).mean() + 1e-8) if i0 + (j + 1) * h <= len(x) else 1e-4 for j in range(n)])
    return np.log(e)


NCOMMON = 448  # frames every system covers: renders start up to 27 frames before the real cut and last 476 frames


def feats(npy, maxf=None, skip=0):
    X = np.load(npy).astype(np.float64)
    if X.ndim < 2 or len(X) < W: return None, None
    X = X[skip:, 1:]
    if maxf: X = X[:maxf]
    ok = ~np.isnan(X).any(1)
    if ok.mean() < .5: return None, None
    X[~ok] = np.nanmedian(X[ok], 0)
    return X - np.median(X[ok], 0), ok


def windows(R, L, ext=None):
    """window descriptors over listening-only 2 s windows; ext = per-frame partner features appended (P-FD)."""
    out, idx = [], []
    for s in range(0, len(R) - W + 1, S):
        if L[s:s + W].mean() < .8: continue
        w = R[s:s + W]; v = np.abs(np.diff(w, axis=0))
        d = {r: np.r_[w[:, c].mean(0), w[:, c].std(0), v[:, c].mean(0)] for r, c in REG.items()}
        if ext is not None:
            e = ext[s:s + W]; d["partner"] = np.r_[e.mean(0), e.std(0), np.abs(np.diff(e, axis=0)).mean(0)]
        out.append(d); idx.append(s)
    return out, idx


def fd(a, b):
    m1, m2 = a.mean(0), b.mean(0); s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    c = linalg.sqrtm(s1 @ s2 + 1e-9 * np.eye(len(s1))).real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * c))


ZS = {}
def stack(ws, keys):
    return np.array([np.concatenate([(w[k] - ZS[k][0]) / ZS[k][1] if k in ZS else w[k] for k in keys]) for w in ws])


def jsd(p, q):
    p, q = p / p.sum(), q / q.sum(); m = (p + q) / 2
    kl = lambda a, b: np.sum(a[a > 0] * np.log(a[a > 0] / b[a > 0])); return float((kl(p, m) + kl(q, m)) / 2)


# ---------------------------------------------------------------- load
lst = [l.split() for l in open(sys.argv[1]).read().split("\n") if l.strip()]
lst = [(sp, float(st)) for sp, st in lst]
real_dir = sys.argv[2]
tags = {}
for a in sys.argv[3:]:
    t, d = a.split("="); ds = d.split(","); tags[t] = (ds[0], ds[1] if len(ds) > 1 else None)


def clip(npy, sp, st, partner_sp=None, shift=0.0, skip=0):
    """skip: frames to drop so a render (which starts on the 28-frame grid) begins at the real cut's time st"""
    R, ok = feats(npy, NCOMMON, skip)
    if R is None: return None
    n = len(R); psp = partner_sp or sp
    fo, fp = vad(f"{sp}.wav", st, n), vad(f"{psp}_partner.wav", st + shift, n)
    L = (fp > .5) & (fo < .2) & ok
    ext = np.stack([energy(f"{psp}_partner.wav", st + shift, n), energy(f"{sp}.wav", st, n)], 1)
    return dict(R=R, L=L, ext=ext)


C = {}
C["real"] = [clip(f"{real_dir}/real_{Path(sp).name}.npy", sp, st) for sp, st in lst]
C["real_shuf"] = [clip(f"{real_dir}/real_{Path(sp).name}.npy", sp, st, partner_sp=lst[(i + 7) % len(lst)][0])
                  for i, (sp, st) in enumerate(lst)]  # partner audio from another clip, at this clip's times
C["real_shift"] = [clip(f"{real_dir}/real_{Path(sp).name}.npy", sp, st, shift=5.0) for sp, st in lst]
for t, (d, _) in tags.items():
    C[t] = [clip(f"{d}/{Path(sp).name}.npy", sp, st, skip=int(st * FPS) % SL) for sp, st in lst]
shuf = {t: [clip(f"{s}/{Path(sp).name}.npy", sp, st, skip=int(st * FPS) % SL) for sp, st in lst]
        for t, (_, s) in tags.items() if s}  # rendered with a wrong partner, evaluated with the TRUE partner
keep = [i for i in range(len(lst)) if all(C[t][i] is not None for t in C) and all(v[i] is not None for v in shuf.values())]
print(f"clips {len(keep)}/{len(lst)}", flush=True)

# ---------------------------------------------------------------- prototypes from TRAINING listeners
sys.path.insert(0, ".")
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
proto = []; PR = []
PSTEM = json.load(open("eval_out/ff/proto_partner.json"))
import hashlib as _hl
def _held_out(stem):  # participants of the held-out (test) split, train/ft_duplex.py is_val: never used to fit metrics
    return int(_hl.md5(stem.split("_")[3].split(".")[0].encode()).hexdigest(), 16) % 1000 < 150
for p in sorted(Path("eval_out/ff/proto_train").glob("*.npy")):
    if _held_out(p.stem): continue
    R, ok = feats(p, 4500)
    if R is None: continue
    stem = p.stem; DATA = Path("eval_out/ft_data")
    ps = PSTEM.get(stem)
    if ps is None or not (DATA / f"{ps}.wav").exists(): continue
    n = len(R); fo = vad(str(DATA / f"{stem}.wav"), 0, n); fp = vad(str(DATA / f"{ps}.wav"), 0, n)
    ext = np.stack([energy(str(DATA / f"{ps}.wav"), 0, n), energy(str(DATA / f"{stem}.wav"), 0, n)], 1)
    PR.append((R, (fp > .5) & (fo < .2) & ok, ext))
from sklearn.decomposition import PCA
_F = np.concatenate([R[L] for R, L, _ in PR])
pm = PCA(6, random_state=0).fit(_F[:, REG["mouth"]]); pu = PCA(4, random_state=0).fit(_F[:, REG["upper"]])
print("PCA var kept mouth %.2f upper %.2f" % (pm.explained_variance_ratio_.sum(), pu.explained_variance_ratio_.sum()), flush=True)
MI, UI = list(REG["mouth"]), list(REG["upper"])
def reduce(R): return np.c_[pm.transform(R[:, MI]), pu.transform(R[:, UI]), R[:, 51:54]]
REG = {"mouth": list(range(0, 6)), "upper": list(range(6, 10)), "head": [10, 11, 12]}
for R, L, E in PR: proto += windows(reduce(R), L, E)[0]
for t in C:
    for d in C[t]:
        if d is not None: d["R"] = reduce(d["R"])
for v in shuf.values():
    for d in v:
        if d is not None: d["R"] = reduce(d["R"])
WIN = {t: [windows(C[t][i]["R"], C[t][i]["L"], C[t][i]["ext"])[0] for i in keep] for t in C}
WSH = {t: [windows(v[i]["R"], v[i]["L"], v[i]["ext"])[0] for i in keep] for t, v in shuf.items()}

for k in ["mouth", "upper", "head", "partner"]:
    A_ = np.array([w[k] for w in proto]); ZS[k] = (A_.mean(0), A_.std(0) + 1e-6)
K = 8; keysM = ["mouth", "upper", "head"]
sc = StandardScaler().fit(stack(proto, keysM)); km = KMeans(K, n_init=10, random_state=0).fit(sc.transform(stack(proto, keysM)))
print(f"prototype windows {len(proto)} from training listeners, K={K}", flush=True)


def modes(wl):  # per clip: mode sequence
    return [km.predict(sc.transform(stack(w, keysM))) if len(w) else np.array([], int) for w in wl]


def hist(ms): h = np.bincount(np.concatenate(ms), minlength=K).astype(float) + .5; return h


def trans(ms):
    T = np.full((K, K), .1)
    for m in ms:
        for a, b in zip(m[:-1], m[1:]): T[a, b] += 1
    return T.ravel()


# ---------------------------------------------------------------- metrics with matched-size random splits
def split_metric(t, f, n_rep=200):
    """f(model_clip_windows, real_clip_windows) on disjoint clip halves; t == 'real' -> real half vs other real half."""
    vals = []; n = len(keep)
    for _ in range(n_rep):
        p = rng.permutation(n); A, B = p[: n // 2], p[n // 2:]
        vals.append(f([WIN[t][i] for i in A], [WIN["real"][i] for i in B]))
    v = np.array(vals); return f"{v.mean():.3f}±{v.std():.3f}"


def lfd(region):
    def f(a, b):
        A = stack([w for c in a for w in c], [region]); B = stack([w for c in b for w in c], [region]); return fd(A, B)
    return f


def mode_jsd(a, b): return jsd(hist(modes(a)), hist(modes(b)))
def trans_jsd(a, b): return jsd(trans(modes(a)), trans(modes(b)))
def pfd(a, b):
    A = stack([w for c in a for w in c], keysM + ["partner"]); B = stack([w for c in b for w in c], keysM + ["partner"]); return fd(A, B)


cols = [("LFD-mouth", lfd("mouth")), ("LFD-upper", lfd("upper")), ("LFD-head", lfd("head")),
        ("Mode-JSD", mode_jsd), ("Trans-JSD", trans_jsd), ("P-FD", pfd)]
print("tag          | " + " | ".join(c for c, _ in cols) + " | Mode-Ent | dUser", flush=True)
for t in WIN:
    row = [split_metric(t, f) for _, f in cols]
    h = hist(modes(WIN[t])); p = h / h.sum(); ent = -(p * np.log(p)).sum()
    du = ""
    if t in WSH:  # model rendered with a wrong partner, scored against the true partner, same splits
        vals = []
        for _ in range(200):
            q = rng.permutation(len(keep)); A, B = q[: len(q) // 2], q[len(q) // 2:]
            m = pfd([WIN[t][i] for i in A], [WIN["real"][i] for i in B]); s = pfd([WSH[t][i] for i in A], [WIN["real"][i] for i in B])
            vals.append((s - m) / m)
        du = f"{100 * np.mean(vals):.1f}%±{100 * np.std(vals):.1f}"
    elif t == "real_shuf":
        du = "(control)"
    print(f"{t:12s} | " + " | ".join(row) + f" | {ent:.2f} | {du}", flush=True)
# real dUser analogue: P-FD(real_shuf) vs P-FD(real) is visible directly in the P-FD column
