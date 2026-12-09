"""Turn-boundary behaviour (where "about to speak" cues live).  Events from energy VAD (12.5 Hz, as face_metrics):
  onset  : own speech starts after >= 1 s own silence          (listener -> speaker)
  yield  : partner speech ends, own silent for the next 1 s     (partner pauses / hands over, avatar keeps listening)
Event-locked mean trajectories (-1.5 .. +1.0 s) of jawOpen, mouth activity, smile and head speed, each clip's median
removed.  Distance = mean |model - real| over the window, per signal; controls: real-vs-real split halves and the real
listener with its event times shifted by 3 s (right behaviour, wrong timing).
usage: turn_metrics.py <list.txt> real_dir tag=dir ..."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "eval")
from pose_metrics import wav, act
FPS, SL = 25, 28
NAMES = json.load(open("eval_out/ff/names.json"))[1:]
JAW = NAMES.index("jawOpen"); SM = [NAMES.index("mouthSmileLeft"), NAMES.index("mouthSmileRight")]
MOUTH = [i for i, n in enumerate(NAMES) if n.startswith(("jaw", "mouth"))]
PRE, POST = int(1.5 * FPS), int(1.0 * FPS)
SIG = ["jawOpen", "mouth-act", "smile", "head-speed"]
rng = np.random.default_rng(0)


NCOMMON = 448  # frames every system covers (see eval/listen_suite.py)


def track(npy, skip=0):
    X = np.load(npy).astype(np.float64)
    if X.ndim < 2: return None
    X = X[skip:skip + NCOMMON, 1:]; ok = ~np.isnan(X).any(1)
    if ok.mean() < .5: return None
    X[~ok] = np.nanmedian(X[ok], 0); X = X - np.median(X, 0)
    v = np.abs(np.diff(X, axis=0, prepend=X[:1]))
    S = np.stack([X[:, JAW], v[:, MOUTH].sum(1), X[:, SM].mean(1), v[:, 51:54].sum(1)], 1)
    return S


def events(sp, st, n, shift=0.0):
    ao, ap = act(wav(f"{sp}.wav")), act(wav(f"{sp}_partner.wav"))
    t = st + np.arange(n) / FPS; k = np.clip((t * 12.5).astype(int), 0, len(ao) - 1); o, p = ao[k], ap[k]
    on, yl = [], []
    for i in range(FPS, n):
        if o[i] and not o[i - 1] and not o[i - FPS:i].any(): on.append(i)
        if p[i - 1] and not p[i] and not o[i:i + FPS].any(): yl.append(i)
    sh = int(shift * FPS)
    keep = lambda e: [i + sh for i in e if PRE <= i + sh < n - POST]
    return keep(on), keep(yl)


def locked(S, ev): return [S[i - PRE:i + POST] for i in ev]


lst = [(l.split()[0], float(l.split()[1])) for l in open(sys.argv[1]).read().split("\n") if l.strip()]
real_dir = sys.argv[2]; tags = dict(a.split("=") for a in sys.argv[3:])
E = {}
SYS = [("real", real_dir)] + list(tags.items())
def path_skip(name, d, sp, st):
    stem = Path(sp).name
    return (f"{d}/real_{stem}.npy", 0) if name == "real" else (f"{d}/{stem}.npy", int(st * FPS) % SL)
# one clip set for every system: clips whose tracks are valid in all of them
VALID = [ci for ci, (sp, st) in enumerate(lst)
         if all(Path(path_skip(n, d, sp, st)[0]).exists() and track(*path_skip(n, d, sp, st)) is not None for n, d in SYS)]
print(f"clips valid for all systems: {len(VALID)}/{len(lst)}")
for name, d in SYS:
    on, yl = [], []
    for ci, (sp, st) in enumerate(lst):
        if ci not in VALID: continue
        f, skip = path_skip(name, d, sp, st)
        st2 = st  # renders are cropped by `skip` frames to start at the real cut
        S = track(f, skip)
        a, b = events(sp, st2, len(S))
        on += [(ci, x) for x in locked(S, a)]; yl += [(ci, x) for x in locked(S, b)]
        if name == "real":
            a2, b2 = events(sp, st2, len(S), shift=3.0)
            E.setdefault("real_shift3s", ([], []))
            E["real_shift3s"][0].extend((ci, x) for x in locked(S, a2)); E["real_shift3s"][1].extend((ci, x) for x in locked(S, b2))
    E[name] = (on, yl)


def dist(A, B): return np.abs(np.mean(A, 0) - np.mean(B, 0)).mean(0)


for k, ev in [(0, "onset (avatar starts speaking)"), (1, "yield (partner stops, avatar keeps listening)")]:
    print(f"== {ev}: events real {len(E['real'][k])}; distance to real (mean |traj diff|), per signal {SIG}")
    R = E["real"][k]; clips = sorted({c for c, _ in R})
    vals = []
    for _ in range(200):  # real-vs-real floor: split real clips in halves
        p = set(rng.permutation(clips)[: len(clips) // 2])
        A = [x for c, x in R if c in p]; B = [x for c, x in R if c not in p]
        if A and B: vals.append(dist(A, B))
    print(f"  {'real-vs-real':14s}", np.round(np.mean(vals, 0), 4), f"(n {len(R)})")
    print(f"  {'real-vs-real':14s} sd", np.round(np.std(vals, 0), 4))
    for t in E:
        if t == "real" or not E[t][k]: continue
        vals = []
        for _ in range(200):  # same split sizes: model events of half the clips vs real events of the other half
            p = set(rng.permutation(clips)[: len(clips) // 2])
            A = [x for c, x in E[t][k] if c in p]; B = [x for c, x in R if c not in p]
            if A and B: vals.append(dist(A, B))
        print(f"  {t:14s}", np.round(np.mean(vals, 0), 4), f"(n {len(E[t][k])})")
        print(f"  {t:14s} sd", np.round(np.std(vals, 0), 4))
    print("  mean trajectory at -1.0/-0.5/0/+0.5 s (jawOpen):")
    for t in E:
        if E[t][k]:
            m = np.mean([x for _, x in E[t][k]], 0)[:, 0]
            print(f"    {t:14s}", np.round(m[[PRE - 25, PRE - 12, PRE, PRE + 12]], 3))
