"""Private backup of the step-2 feature caches (the frozen backbone's features of the evaluation sets and of the 1/10
corpus) to the project's PRIVATE dataset repo, so a later session does not have to read the same text again
(evaluation sets: 37M tokens = 2.2 A100 hours; 1/10 corpus: 55M tokens = 3.2 hours).
Runs on the VM as a job with token=True; refuses when the repo is not private; prints sizes only, never the token.
    jobs.start('bak', '.venv/bin/python scripts/colab/vm_backup_features.py sel sel-rev dev dev-rev cal gate long', token=True)
"""
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import HfApi  # noqa: E402

REPO = os.environ.get("HF_CORPUS_REPO", "YOUR_HF_USER/jev-next-rwkv-head-corpus")  # private
names = sys.argv[1:] or ["sel", "sel-rev", "dev", "dev-rev", "cal", "gate", "long"]
api = HfApi(token=os.environ["HF_TOKEN"])
info = api.repo_info(REPO, repo_type="dataset")
assert info.private, f"{REPO} is not private: refusing to upload"
root = Path("/content/jev-v4/cache/s1")
for n in names:
    d = root / n
    if not (d / "info.json").exists():
        print("skip (not finished):", n, flush=True)
        continue
    size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    t = time.time()
    try:
        api.upload_folder(folder_path=str(d), path_in_repo=f"features/s1/{n}", repo_id=REPO, repo_type="dataset",
                          commit_message=f"step-2 features: {n}")
        print(f"uploaded {n}: {size / 1e9:.2f} GB in {time.time() - t:.0f} s", flush=True)
    except Exception as e:  # e.g. storage quota: keep going, report at the end
        print(f"FAILED {n}: {type(e).__name__}: {str(e)[:300]}", flush=True)
info = api.repo_info(REPO, repo_type="dataset", files_metadata=True)
feat = [s for s in info.siblings if s.rfilename.startswith("features/s1/")]
print("remote feature files:", len(feat), "| GB:", round(sum(s.size or 0 for s in feat) / 1e9, 2), "| private:", info.private)
