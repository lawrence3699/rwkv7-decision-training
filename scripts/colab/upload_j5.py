"""Upload the head corpus v3 and a code snapshot to the PRIVATE HF dataset the Colab VMs read (next-generation Jev,
RWKV7-G1l 7.2B output block).

    .venv/bin/python scripts/colab/upload_j5.py [--repo YOUR_HF_USER/jev-next-rwkv-head-corpus] [--code-only] [--no-upload]
                                               [--extra mixtest-v1=data/pool-j5/mixtest-v1]

Repo layout:
    corpus-v3/*.jsonl, manifest.json, leak_check.json, heldout_units.json, pool_sources.json
    code.tar.gz        src/j5head, src/macjev (py), scripts/j5, scripts/colab/{jobs.py, *j5*, phase_s0.sh}
    SHA256SUMS         every file above (paths relative to the repo root)
--code-only re-packs and uploads only code.tar.gz (+ SHA256SUMS; the corpus lines are kept).
--extra NAME=DIR uploads the files of a local directory as NAME/ (a request file built for one experiment, e.g. the
mix test of 2026-11-28) and lists them in SHA256SUMS; lines of extras uploaded earlier are kept by later runs.
The login of the local huggingface_hub is used (never printed).
"""
import argparse, hashlib, io, tarfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "pool-j5" / "head-corpus-v3"
OUT = ROOT / "data" / "pool-j5" / "upload-v3"
CODE = ["src/j5head", "src/macjev", "scripts/j5", "scripts/colab/jobs.py", "scripts/colab/vm_setup_j5.sh",
        "scripts/colab/phase_s0.sh", "scripts/colab/phase_s0_trim.sh", "scripts/colab/vm_s0b_setup.sh",
        "scripts/colab/phase_s0b.sh", "scripts/colab/phase_s1.sh", "scripts/colab/phase_s1g.sh", "scripts/colab/s1_handover.sh",
        "scripts/colab/phase_fmt.sh", "scripts/colab/vm_backup_features.py", "scripts/colab/vm_fetch_features.py",
        "scripts/colab/vm_upload_block.py", "scripts/colab/di_rebuild_pinned.py", "scripts/di_run_shard.py",
        "data/pool-j5/fewshot",
        # full fine-tune of the 2.9B model (2026-11-27); scripts/j5 above already holds scripts/j5/ft
        "src/j5ft", "configs/j5ft", "scripts/colab/vm_setup_ft.sh", "scripts/colab/phase_ft.sh", "scripts/colab/ft2_cuda.sh",
        "scripts/colab/vm_ckpt_sync.py", "scripts/colab/vm_ckpt_restore.py", "scripts/colab/ft_disnap.sh", "scripts/colab/ft_score_one.sh",
        "scripts/colab/ft_mark_ema.sh", "scripts/colab/phase_mixtest.sh",
        # second full fine-tune (2026-11-29): scripts/j5 above already holds the probe and the report scripts
        "scripts/colab/phase_v4.sh",
        # the trial's second session and the main run of the second full fine-tune (2026-11-30)
        "scripts/colab/phase_v4b.sh", "scripts/colab/phase_v4c.sh", "scripts/colab/phase_v4_step2.sh",
        # the final step of the second full fine-tune (2026-12-02)
        "scripts/colab/phase_v4_final.sh",
        # the complete public run of the final model (2026-12-02)
        "scripts/colab/phase_v4_full.sh", "scripts/colab/vm_full_sync.py", "scripts/di_merge_shards.py"]
KEEP = (".py", ".sh", ".json", ".cu", ".cpp")      # .cu / .cpp: the CUDA WKV kernel of src/j5ft/cuda


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def pack_code(dst: Path) -> int:
    n = 0
    with tarfile.open(dst, "w:gz") as tar:                 # tarfile, not bsdtar: no AppleDouble "._*" members
        for rel in CODE:
            p = ROOT / rel
            files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.name.startswith(".") or f.suffix not in KEEP:
                    continue
                tar.add(f, arcname=str(f.relative_to(ROOT))); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="YOUR_HF_USER/jev-next-rwkv-head-corpus")
    ap.add_argument("--code-only", action="store_true"); ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--extra", action="append", default=[], help="NAME=DIR: upload the files of DIR as NAME/")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    n = pack_code(OUT / "code.tar.gz")
    sums = OUT / "SHA256SUMS"
    old = {}
    if sums.exists():
        old = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in sums.read_text().splitlines() if l.strip()}
    corpus = sorted(p for p in CORPUS.iterdir() if p.is_file() and not p.name.startswith("."))
    # a line-offset cache written next to a split by a local run is derived data: it is not part of the corpus
    # unless an earlier upload already listed it (the trainer rebuilds it in seconds)
    corpus = [p for p in corpus if not p.name.endswith(".offsets.npy") or f"corpus-v3/{p.name}" in old]
    lines = {}
    for p in corpus:
        key = f"corpus-v3/{p.name}"
        if a.code_only:
            assert key in old, f"{key} has no line in SHA256SUMS: run without --code-only first"
            lines[key] = old[key]
        else:
            lines[key] = sha(p)
    lines["code.tar.gz"] = sha(OUT / "code.tar.gz")
    extras = []                                             # (path in the repo, local file)
    for spec in a.extra:
        name, d = spec.split("=", 1)
        for p in sorted((ROOT / d).iterdir()):
            if p.is_file() and not p.name.startswith((".", "_")) and not p.name.endswith(".offsets.npy"):
                extras.append((f"{name}/{p.name}", p)); lines[f"{name}/{p.name}"] = sha(p)
    for k, v in old.items():                                # extras of earlier uploads stay listed (they stay in the repo)
        if k not in lines and not k.startswith("corpus-v3/") and k != "code.tar.gz":
            lines[k] = v
    sums.write_text("".join(f"{v}  {k}\n" for k, v in lines.items()))
    print(f"code.tar.gz: {n} files, {(OUT / 'code.tar.gz').stat().st_size:,} bytes; corpus files: {len(corpus)}, "
          f"{sum(p.stat().st_size for p in corpus):,} bytes; extra files: {[k for k, _ in extras]}")
    if a.no_upload:
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(a.repo, repo_type="dataset")
    assert info.private, f"{a.repo} is not private: refusing to upload"
    msg = f"head corpus v3 / code {time.strftime('%Y-%m-%d %H:%M')}"
    if not a.code_only:
        api.upload_folder(folder_path=str(CORPUS), path_in_repo="corpus-v3", repo_id=a.repo, repo_type="dataset",
                          commit_message=msg, ignore_patterns=[".*"])
        print("uploaded corpus-v3/")
    for k, p in extras:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=k, repo_id=a.repo, repo_type="dataset", commit_message=msg)
        print("uploaded", k)
    for p in (OUT / "code.tar.gz", sums):
        api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=a.repo, repo_type="dataset", commit_message=msg)
        print("uploaded", p.name)
    files = {s.rfilename: s.size for s in api.repo_info(a.repo, repo_type="dataset", files_metadata=True).siblings}
    missing = [k for k in lines if k not in files]
    print("remote files:", len(files), "| missing:", missing, "| private:", info.private)
    assert not missing


if __name__ == "__main__":
    main()
