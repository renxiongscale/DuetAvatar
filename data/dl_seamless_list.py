"""Download and extract a list of Seamless archives: JSON [[label, batch, archive], ...].
  python scripts/dl_seamless_list.py eval_out/train_archives.json
Archives under third_party/seamless/raw/<label>/train/<batch>/<archive>.tar, clips into raw/x.
Already-extracted archives (.extracted marker) are skipped."""
import json, sys, tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOT = Path(__file__).resolve().parents[1]
raw, x = ROOT / "third_party/seamless/raw", ROOT / "third_party/seamless/raw/x"
split = sys.argv[2] if len(sys.argv) > 2 else "train"
for label, batch, a in json.load(open(sys.argv[1])):
    rel = f"{label}/{split}/{batch:04d}/{a:04d}.tar"
    done = raw / (rel + ".extracted")
    if done.exists():
        continue
    try:
        p = hf_hub_download("facebook/seamless-interaction", rel, repo_type="dataset", local_dir=str(raw))
        with tarfile.open(p) as t:
            ms = t.getmembers()
            bad = [m.name for m in ms if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts]
            if bad:
                raise RuntimeError(f"unexpected tar members {bad[:3]}")
            t.extractall(x, members=ms)
        Path(p).unlink()  # clips are in raw/x; the tar is not needed again
        done.touch()
        print("ok", rel, flush=True)
    except Exception as e:  # noqa: BLE001
        print("fail", rel, str(e)[:200], flush=True)
print("DL_DONE", flush=True)
