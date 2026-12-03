"""Bring a full fine-tune run back from the PRIVATE checkpoint repo onto a fresh VM (written by vm_ckpt_sync.py), so
the same train_ft.py command continues it. VM job with the token:

    jobs.start('restore', '.venv/bin/python scripts/colab/vm_ckpt_restore.py --run runs/ft29-main-b', token=True)

Downloads <run name>/sync.json; the state it lists (every file checked against its sha256 and size, then moved in as
<run>/state); train_log.jsonl / setup.json / skipped.jsonl (NOT report.json: that is the END of a session); the
exported model directories it lists (weights checked against the manifest's sha256); and baselines/ (the untrained
model's results that later comparisons need), unpacked relative to the project directory.
Ends with "RESTORE DONE ..." (also when the Hub has no state yet: a fresh run) or "RESTORE FAILED ...".
`--local-hub DIR` reads a directory in place of the Hub (tests).
`--no-state`: only baselines/ and the run's score files (a later experiment that compares itself with this run).
`--scoring`: a FINISHED run that is only scored on this VM (2026-11-30, the trial's arm lo): its report.json, the
training log, the snapshots asked for and its score files; no state (30 GB that only a trainer needs).
`--with-report`: report.json as well, next to the state (2026-12-02, the final step of a finished run: it compares the
training weights of the last state with their export, and its upload ends by the run's report).
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

REPO = os.environ.get("HF_CKPT_REPO", "YOUR_HF_USER/jev-next-rwkv-ft-ckpt")  # private
SMALL = ("train_log.jsonl", "setup.json", "skipped.jsonl")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str):
    print(f"RESTORE FAILED {msg}", flush=True)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--repo", default=REPO)
    ap.add_argument("--root", default=".", help="project directory (baselines/ is unpacked relative to it)")
    ap.add_argument("--snaps", default="all", help="all | none | comma list of snapshot tags to bring back")
    ap.add_argument("--local-hub", default=None)
    ap.add_argument("--no-state", action="store_true", help="only baselines/ and the run's score files: no state, no training log, no snapshots")
    ap.add_argument("--scoring", action="store_true", help="a finished run, to be scored here: report.json, training log, snapshots, score files; no state")
    ap.add_argument("--with-report", action="store_true", help="report.json too (a finished run whose state is needed as well)")
    a = ap.parse_args()
    if a.scoring and a.no_state:
        fail("--scoring and --no-state do not go together")
    if a.no_state:
        a.snaps = "none"
    run = Path(a.run); name = run.name; root = Path(a.root)
    t0 = time.time()
    tmp = run.parent / f".{name}.restore"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)

    if a.local_hub:
        hub_dir = Path(a.local_hub)

        def fetch(prefix: str) -> Path:                       # a file or a directory of the "repo"
            return hub_dir / prefix

        def listing() -> list[str]:
            return [str(p.relative_to(hub_dir)) for p in hub_dir.rglob("*") if p.is_file()]
    else:
        os.environ["HF_HUB_OFFLINE"] = "0"
        from huggingface_hub import HfApi, snapshot_download
        api = HfApi(token=os.environ["HF_TOKEN"])
        if not api.repo_info(a.repo, repo_type="model").private:
            fail(f"{a.repo} is not private")

        def fetch(prefix: str) -> Path:
            pats = [prefix] if "." in Path(prefix).name else [prefix.rstrip("/") + "/*", prefix.rstrip("/") + "/**"]
            d = snapshot_download(a.repo, repo_type="model", local_dir=str(tmp / "dl"), token=os.environ["HF_TOKEN"],
                                  allow_patterns=pats, max_workers=16)
            return Path(d) / prefix

        def listing() -> list[str]:
            return list(api.list_repo_files(a.repo, repo_type="model"))

    files = listing()
    # ---- baselines: the untrained model's results (own splits + the reasoning sample), needed by every comparison
    n_base = 0
    if any(f.startswith("baselines/") for f in files):
        src = fetch("baselines")
        for p in sorted(src.rglob("*")):
            if p.is_file():
                dst = root / p.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst); n_base += 1
    if f"{name}/sync.json" not in files:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"RESTORE DONE nothing on the Hub for {name} (a fresh run) | baseline files {n_base} | {time.time() - t0:.0f}s", flush=True)
        return
    idx = json.loads(fetch(f"{name}/sync.json").read_text())
    run.mkdir(parents=True, exist_ok=True)
    # ---- the state
    st = None if (a.no_state or a.scoring) else idx.get("state")
    local = None
    try:
        local = json.loads((run / "state" / "st.json").read_text())["st"]
    except Exception:
        pass
    if a.no_state or a.scoring:
        print(f"state: not asked for ({'--no-state' if a.no_state else '--scoring'})", flush=True)
    elif st is None:
        print("no state on the Hub yet", flush=True)
    elif local is not None and local["steps"] >= st["steps"]:
        print(f"local state at step {local['steps']} is not older than the Hub's (step {st['steps']}): kept", flush=True)
    else:
        src = fetch(f"{name}/state")
        new = run / "state.dl"; shutil.rmtree(new, ignore_errors=True); new.mkdir(parents=True)
        for f, info in st["files"].items():
            p = src / f
            if not p.exists() or p.stat().st_size != info["bytes"]:
                fail(f"state file {f}: missing or {p.stat().st_size if p.exists() else 0} bytes, the index says {info['bytes']}")
            if sha256_file(p) != info["sha256"]:
                fail(f"state file {f}: sha256 differs from the index")
            (shutil.copyfile if a.local_hub else shutil.move)(str(p), str(new / f))
        got = json.loads((new / "st.json").read_text())["st"]
        if got["steps"] != st["steps"] or got["tokens"] != st["tokens"]:
            fail(f"st.json says step {got['steps']}, the index says {st['steps']}")
        shutil.rmtree(run / "state", ignore_errors=True); shutil.rmtree(run / "state.old", ignore_errors=True)
        new.rename(run / "state")
        gb = sum(i["bytes"] for i in st["files"].values()) / 1e9
        print(f"state: step {st['steps']} ({st['tokens']:,} tokens, pass {st['epoch']} window {st['window']}), {gb:.1f} GB, sha256 ok", flush=True)
    # ---- small files
    for f in () if a.no_state else SMALL + (("report.json",) if a.scoring or a.with_report else ()):
        if f"{name}/{f}" in files and not (local is not None and st is not None and local["steps"] >= st["steps"]):
            shutil.copyfile(fetch(f"{name}/{f}"), run / f)
    if a.scoring:
        rep = json.loads((run / "report.json").read_text()) if (run / "report.json").exists() else {}
        if rep.get("status") != "done":
            fail(f"--scoring: the Hub's report of {name} says status {rep.get('status')!r}, not 'done'")
    # ---- exported model directories
    want = sorted(idx.get("snaps") or {}) if a.snaps == "all" else [] if a.snaps == "none" else [t for t in a.snaps.split(",") if t]
    got_snaps = []
    for tag in want:
        info = (idx.get("snaps") or {}).get(tag)
        if info is None:
            fail(f"snapshot {tag} is not in the index")
        dst = run / "snap" / tag
        try:
            if json.loads((dst / "ft_manifest.json").read_text()).get("weights_sha256") == info["weights_sha256"]:
                got_snaps.append(tag); continue               # already here
        except Exception:
            pass
        src = fetch(f"{name}/snap/{tag}")
        w = src / "model.safetensors"
        if not w.exists() or sha256_file(w) != info["weights_sha256"]:
            fail(f"snapshot {tag}: weights missing or sha256 differs from the index")
        shutil.rmtree(dst, ignore_errors=True); dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if a.local_hub else shutil.move)(str(src), str(dst))
        got_snaps.append(tag)
    # ---- scores of the progress snapshots already made (so they are not made again)
    n_di = 0
    if idx.get("di"):
        for sub, dst_root in (("di03", run.parent / "di03-ft29"), ("di", run / "di")):
            if not any(f.startswith(f"{name}/{sub}/") for f in files):
                continue
            src = fetch(f"{name}/{sub}")
            for p in sorted(src.rglob("*")):
                if p.is_file():
                    dst = dst_root / p.relative_to(src)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, dst); n_di += 1
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"RESTORE DONE {name}: state step {st['steps'] if st else None} | snapshots {got_snaps} | score files {n_di} | "
          f"baseline files {n_base} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
