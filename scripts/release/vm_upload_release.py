"""Upload the large files of the RWKV7-Decision-2.9B release from a VM to their Hugging Face repositories
(2026-12-02). The repositories are created PRIVATE when they do not exist; this script never makes anything public.

    vm_upload_release.py weights --repo RWKV-Agent-Lab/RWKV7-Decision-2.9B --file <final>/model.safetensors --sha256 <hex>
    vm_upload_release.py gguf    --repo RWKV-Agent-Lab/RWKV7-Decision-2.9B-GGUF --dir runs/gguf --formats F16,Q8_0,...

Needs HF_TOKEN in the environment (a job started with the token). Every file's sha256 is computed before the upload
and checked against the expected value (weights) or SHA256SUMS.txt (GGUF); the remote size is read back afterwards.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

NAME = "RWKV7-Decision-2.9B"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["weights", "gguf"])
    ap.add_argument("--repo", required=True); ap.add_argument("--file", default=None); ap.add_argument("--sha256", default=None)
    ap.add_argument("--dir", default=None); ap.add_argument("--formats", default="")
    a = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "0"
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(a.repo, repo_type="model")
    print(f"repo {a.repo}: private {info.private}", flush=True)
    todo = []
    if a.what == "weights":
        got = sha256(a.file)
        if got != a.sha256:
            sys.exit(f"UPLOAD FAILED the weights' sha256 is {got}, expected {a.sha256}")
        todo.append((Path(a.file), "model.safetensors", got))
    else:
        d = Path(a.dir)
        sums = {l.split()[1].lstrip("*"): l.split()[0] for l in (d / "SHA256SUMS.txt").read_text().splitlines() if l.strip()}
        for f in [x for x in a.formats.split(",") if x]:
            p = d / f"{NAME}-{f}.gguf"
            got = sha256(p)
            if got != sums.get(p.name):
                sys.exit(f"UPLOAD FAILED {p.name}: sha256 {got} is not the one in SHA256SUMS.txt")
            todo.append((p, p.name, got))
    done = {}
    for p, name, digest in todo:
        t0 = time.time()
        c = api.upload_file(path_or_fileobj=str(p), path_in_repo=name, repo_id=a.repo, repo_type="model", commit_message=f"Add {name}")
        size = next((s.size for s in api.model_info(a.repo, files_metadata=True).siblings if s.rfilename == name), None)
        if size != p.stat().st_size:
            sys.exit(f"UPLOAD FAILED {name}: remote size {size}, local {p.stat().st_size}")
        done[name] = {"sha256": digest, "bytes": size, "commit": getattr(c, "oid", None) or str(c)[-40:], "seconds": round(time.time() - t0)}
        print(f"uploaded {name}: {size:,} bytes in {time.time() - t0:.0f}s", flush=True)
    print("UPLOAD DONE " + json.dumps({"repo": a.repo, "private": api.repo_info(a.repo, repo_type="model").private, "files": done}), flush=True)


if __name__ == "__main__":
    main()
