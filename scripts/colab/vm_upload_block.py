"""Store one trained output block (output_block.pt + report.json, not the training checkpoint) in the project's
PRIVATE dataset repo under blocks/<name>/ (VM job, token=True). Refuses when the repo is not private.
    jobs.start('upblk', '.venv/bin/python scripts/colab/vm_upload_block.py runs/s1/set-nojev s1/set-nojev', token=True)"""
import hashlib, os, sys, time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import HfApi  # noqa: E402

REPO = os.environ.get("HF_CORPUS_REPO", "YOUR_HF_USER/jev-next-rwkv-head-corpus")  # private
run, name = Path(sys.argv[1]), sys.argv[2]
for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 0):        # optional: wait (x 5 s) for the run to finish
    if (run / "report.json").exists():
        time.sleep(10)                                               # let the writer finish the file
        break
    time.sleep(5)
api = HfApi(token=os.environ["HF_TOKEN"])
info = api.repo_info(REPO, repo_type="dataset")
assert info.private, f"{REPO} is not private: refusing to upload"
for f in ("output_block.pt", "report.json"):
    p = run / f
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"blocks/{name}/{f}", repo_id=REPO, repo_type="dataset",
                    commit_message=f"output block {name}: {f}")
    print(f"uploaded blocks/{name}/{f}: {p.stat().st_size:,} bytes sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}", flush=True)
print("UPLOAD DONE | private:", info.private)
