"""Partial and final results of a FULL public-suite run, kept in the PRIVATE checkpoint repo, so that a lost Colab
session costs the time since the last upload and not the run (2026-12-02; the run takes about ten hours).

    vm_full_sync.py clean  --dir runs/di03-ft29/full-v4-final [--only shard-3]    cut a half-written last line off the parts' results
    vm_full_sync.py pull   --dir ... --name ft29-main-v4/full-public/full-v4-final      bring the parts back (a fresh VM)
    vm_full_sync.py push   --dir ... --name ...                         upload the parts as they are now (partial.tgz)
    vm_full_sync.py final  --dir ... --name ... [--extra FILE ...]      upload merged/ (results + the kit's score files) and
                                                                        the small extra files (a summary, a report)

What is uploaded: each part's results.jsonl (complete lines only), status.json, shard.json, environment.json and its
DONE mark; never a suite row (a result line holds the answers, the row's id and its sha256, not its text).
The kit's runner continues a part from its results file, so a pull followed by the same command goes on where the
upload was made. `--local-hub DIR` uses a directory in place of the Hub (tests).
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, tarfile, time
from pathlib import Path

REPO = os.environ.get("HF_CKPT_REPO", "YOUR_HF_USER/jev-next-rwkv-ft-ckpt")  # private
KEEP = ("results.jsonl", "status.json", "shard.json", "environment.json", "DONE")


def stamp() -> str:
    return time.strftime("%F %T")


def complete_lines(src: Path, dst: Path) -> int:
    """Copy a results file up to its last newline; a last line that does not parse is dropped as well."""
    data = src.read_bytes()
    data = data[:data.rfind(b"\n") + 1] if b"\n" in data else b""
    lines = data.splitlines(keepends=True)
    while lines:
        try:
            json.loads(lines[-1]); break
        except ValueError:
            lines.pop()
    dst.write_bytes(b"".join(lines))
    return len(lines)


def parts(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("shard-*") if p.is_dir())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["clean", "pull", "push", "final"])
    ap.add_argument("--dir", required=True); ap.add_argument("--name", default=None, help="folder in the repo")
    ap.add_argument("--repo", default=REPO); ap.add_argument("--local-hub", default=None)
    ap.add_argument("--only", default=None, help="clean: this part only"); ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    d = Path(a.dir)
    if a.mode == "clean":
        for p in parts(d):
            f = p / "results.jsonl"
            if f.exists() and a.only in (None, p.name):
                before = f.stat().st_size; tmp = f.with_suffix(".tmp"); n = complete_lines(f, tmp)
                if tmp.stat().st_size != before:
                    os.replace(tmp, f); print(f"[{stamp()}] {p.name}: a half-written end was cut off ({n} complete answers kept)", flush=True)
                else:
                    tmp.unlink()
        return
    if not a.name:
        raise SystemExit("--name: the folder in the repo")
    if a.local_hub:
        hub = Path(a.local_hub) / a.name; api = None
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi(token=os.environ["HF_TOKEN"])
        if not api.repo_info(a.repo, repo_type="model").private:
            raise SystemExit(f"{a.repo} is not private: refusing")

    def put(local: Path, name: str, message: str) -> None:
        if api is None:
            hub.mkdir(parents=True, exist_ok=True); shutil.copyfile(local, hub / name)
        else:
            api.upload_file(path_or_fileobj=str(local), path_in_repo=f"{a.name}/{name}", repo_id=a.repo, repo_type="model", commit_message=message)

    def get(name: str) -> Path | None:
        if api is None:
            return hub / name if (hub / name).exists() else None
        if f"{a.name}/{name}" not in api.list_repo_files(a.repo, repo_type="model"):
            return None
        return Path(hf_hub_download(a.repo, f"{a.name}/{name}", repo_type="model", token=os.environ["HF_TOKEN"], force_download=True))

    work = d / ".sync"; shutil.rmtree(work, ignore_errors=True)
    if a.mode == "push":
        ps = parts(d)
        if not ps:
            print(f"[{stamp()}] FULLSYNC nothing to upload yet", flush=True); return
        total = 0; done = 0
        for p in ps:
            (work / p.name).mkdir(parents=True)
            for f in KEEP:
                if (p / f).exists():
                    if f == "results.jsonl":
                        total += complete_lines(p / f, work / p.name / f)
                    else:
                        shutil.copyfile(p / f, work / p.name / f)
            done += (p / "DONE").exists()
        tgz = d / ".partial.tgz"
        with tarfile.open(tgz, "w:gz") as t:
            for p in sorted(work.iterdir()):
                t.add(p, arcname=p.name)
        put(tgz, "partial.tgz", f"{a.name}: {total} answers, {done} of {len(ps)} parts complete")
        print(f"[{stamp()}] FULLSYNC uploaded: {total} answers, {done} of {len(ps)} parts complete, {tgz.stat().st_size / 1e6:.1f} MB", flush=True)
        tgz.unlink(); shutil.rmtree(work, ignore_errors=True)
    elif a.mode == "pull":
        src = get("partial.tgz")
        if src is None:
            print(f"[{stamp()}] FULLSYNC nothing in the repo for {a.name}: a fresh run", flush=True); return
        work.mkdir(parents=True)
        with tarfile.open(src) as t:
            t.extractall(work, filter="data")
        n = 0
        for p in sorted(work.iterdir()):
            have = sum(1 for _ in open(d / p.name / "results.jsonl", "rb")) if (d / p.name / "results.jsonl").exists() else -1
            got = sum(1 for _ in open(p / "results.jsonl", "rb")) if (p / "results.jsonl").exists() else 0
            if got > have:                                  # the repo's copy of this part is further on than what is here
                shutil.rmtree(d / p.name, ignore_errors=True); shutil.copytree(p, d / p.name)
            n += max(got, have)
        shutil.rmtree(work, ignore_errors=True)
        print(f"[{stamp()}] FULLSYNC brought back: {n} answers in {len(parts(d))} parts ({sum((p / 'DONE').exists() for p in parts(d))} complete)", flush=True)
    else:
        m = d / "merged"
        if not (m / "results.jsonl").exists():
            raise SystemExit(f"no {m}/results.jsonl")
        tgz = d / ".merged.tgz"
        with tarfile.open(tgz, "w:gz") as t:
            for f in sorted(m.iterdir()):
                if f.is_file():
                    t.add(f, arcname=f"merged/{f.name}")
        put(tgz, "merged.tgz", f"{a.name}: the complete run (results and the kit's score files)")
        small = [m / f for f in ("scores.json", "benchmark-summary.json", "environment.json") if (m / f).exists()] + [Path(x) for x in a.extra if Path(x).exists()]
        for f in small:
            put(f, f.name, f"{a.name}: {f.name}")
        print(f"[{stamp()}] FULLSYNC FINAL uploaded: merged.tgz {tgz.stat().st_size / 1e6:.1f} MB + {len(small)} small files ({', '.join(f.name for f in small)})", flush=True)
        tgz.unlink()


if __name__ == "__main__":
    sys.exit(main())
