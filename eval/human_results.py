"""Decode the blind pair ratings and test them.

Input: a JSON dump of the study's `ratings` collection (one document per rater,
{answers: {pair_id: {listen, natural, plays, secs, at}}}) and
eval_out/human5/mapping.json (which system was shown on the left of each pair).
A/B answers are mapped to systems; "N" is a tie.

For each comparison set (A: DuetAvatar vs FlashTalk, B: DuetAvatar vs the
same model with the partner stream switched off) and each question it reports
  - judgments preferring DuetAvatar / tie / the other system,
  - the share of non-tie judgments preferring DuetAvatar with a two-sided sign test,
  - the same test over clips (majority per clip), which does not treat one
    rater's repeated judgments as independent.
Writes eval_out/human5/results.json with the numbers as paper macros.

usage: python eval/human_results.py ratings.json
"""
import json, sys
from math import comb
from pathlib import Path


def sign_p(k, n):  # two-sided exact binomial test, p=0.5
    if n == 0:
        return 1.0
    t = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n)


def docs(raw):
    """Accept a list of documents, {id: data}, or {documents/docs/items: [...]}."""
    if isinstance(raw, dict):
        for k in ("documents", "docs", "items", "rows"):
            if isinstance(raw.get(k), list):
                raw = raw[k]; break
        else:
            raw = [dict(v, _id=k) for k, v in raw.items() if isinstance(v, dict)]
    out = []
    for d in raw:
        d = d.get("data", d) if isinstance(d, dict) else {}
        if isinstance(d.get("answers"), dict):
            out.append(d["answers"])
    return out


raters = docs(json.load(open(sys.argv[1])))
MAP = {m["id"]: m for m in json.load(open(sys.argv[2] if len(sys.argv) > 2 else "eval_out/human5/mapping.json"))}
OTHER = {"A": "base", "B": "rs0"}

res, M = {}, {}
for s in ("A", "B"):
    for q in ("listen", "natural"):
        w = t = l = 0; per_clip = {}
        for ans in raters:
            for pid, a in ans.items():
                m = MAP.get(pid)
                if not m or m["set"] != s or a.get(q) not in ("A", "B", "N"):
                    continue
                if a[q] == "N":
                    t += 1; v = 0
                else:
                    pick = m["left"] if a[q] == "A" else m["right"]
                    v = 1 if pick == "ours" else -1
                    w += v == 1; l += v == -1
                per_clip.setdefault(pid, []).append(v)
        cw = sum(sum(v) > 0 for v in per_clip.values()); cl = sum(sum(v) < 0 for v in per_clip.values())
        r = dict(win=w, tie=t, loss=l, n=w + t + l, rate=w / max(1, w + l), p=sign_p(w, w + l),
                 clips=len(per_clip), clip_win=cw, clip_loss=cl, clip_p=sign_p(cw, cw + cl))
        res[f"{s}_{q}"] = r
        key = {"A": "Base", "B": "Silent"}[s] + {"listen": "Listen", "natural": "Natural"}[q]
        M[f"Hum{key}Rate"] = f"{100 * r['rate']:.0f}"
        M[f"Hum{key}Win"] = str(w); M[f"Hum{key}Tie"] = str(t); M[f"Hum{key}Loss"] = str(l)
        M[f"Hum{key}P"] = f"{r['p']:.3f}" if r["p"] >= 0.001 else "$<$0.001"
        M[f"Hum{key}ClipWin"] = str(cw); M[f"Hum{key}ClipLoss"] = str(cl)
        M[f"Hum{key}ClipP"] = f"{r['clip_p']:.3f}" if r["clip_p"] >= 0.001 else "$<$0.001"
        print(f"set {s} ({OTHER[s]}) {q:8s} ours {w} tie {t} other {l}  rate {r['rate']:.2f} p {r['p']:.4f} | "
              f"clips {len(per_clip)} ours {cw} other {cl} p {r['clip_p']:.4f}")
M["HumRaters"] = str(len(raters))
M["HumJudgments"] = str(sum(len(a) for a in raters))
Path(sys.argv[3] if len(sys.argv) > 3 else "eval_out/human5/results.json").write_text(json.dumps(dict(results=res, macros=M), indent=1))
print("raters", len(raters), "->", "results.json")
