"""Download every archive of one Seamless batch from HF (pairs are mostly completed inside a batch).
  python scripts/dl_seamless_batch.py improvised dev 0   -> third_party/seamless/raw/<label>/<split>/<batch>/NNNN.tar
Already-present archives are skipped. Extract with: tar xf <tar> -C third_party/seamless/raw/x
"""
import csv, sys, tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOT = Path(__file__).resolve().parents[1]
label, split, batch = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = csv.DictReader(open(ROOT / "third_party/seamless_interaction/assets/filelist.csv"))
arch = sorted({int(r["archive_idx"]) for r in rows if (r["label"], r["split"], r["batch_idx"]) == (label, split, str(batch))})
raw, x = ROOT / "third_party/seamless/raw", ROOT / "third_party/seamless/raw/x"
for a in arch:
    rel = f"{label}/{split}/{batch:04d}/{a:04d}.tar"
    done = raw / (rel + ".extracted")
    if done.exists():
        continue
    p = hf_hub_download("facebook/seamless-interaction", rel, repo_type="dataset", local_dir=str(raw))
    with tarfile.open(p) as t:
        ms = t.getmembers()
        bad = [m.name for m in ms if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts]
        if bad:
            raise RuntimeError(f"{rel}: unexpected tar members {bad[:3]}")
        t.extractall(x, members=ms)
    done.touch()
    print("ok", rel, flush=True)
print("DL_DONE", flush=True)
