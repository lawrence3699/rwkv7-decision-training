"""Fetch the stored step-2 features from the project's PRIVATE dataset repo into cache/s1/ (VM job, token=True).
    jobs.start('feat', '.venv/bin/python scripts/colab/vm_fetch_features.py', token=True)
Writes cache/s1/.fetched when everything is in place. Prints sizes only, never the token."""
import os, shutil, sys, time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import snapshot_download  # noqa: E402

REPO = os.environ.get("HF_CORPUS_REPO", "YOUR_HF_USER/jev-next-rwkv-head-corpus")  # private
names = sys.argv[1:] or ["sel", "sel-rev", "dev", "dev-rev", "cal", "gate", "long", "train", "train-rev"]
root = Path("/content/jev-v4/cache/s1"); root.mkdir(parents=True, exist_ok=True)
t = time.time()
dl = snapshot_download(REPO, repo_type="dataset", local_dir="/content/jev-v4/dl_feat", token=os.environ["HF_TOKEN"],
                       allow_patterns=[f"features/s1/{n}/*" for n in names], max_workers=16)
for n in names:
    src, dst = Path(dl) / "features" / "s1" / n, root / n
    if not (src / "info.json").exists():
        sys.exit(f"FETCH FAILED: {n} has no info.json")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(src), str(dst))
    size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
    print(f"{n}: {size / 1e9:.2f} GB", flush=True)
(root / ".fetched").write_text("ok\n")
print(f"FETCH DONE {time.time() - t:.0f} s")
