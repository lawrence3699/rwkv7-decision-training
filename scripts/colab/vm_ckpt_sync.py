"""Checkpoint sync of a full fine-tune run to a PRIVATE HF model repo, for training that spans several Colab sessions
(2026-11-27, tier B: about 60 hours). VM job with the token:

    jobs.start('sync', '.venv/bin/python scripts/colab/vm_ckpt_sync.py --run runs/ft29-main-b', token=True)

What it keeps on the Hub, under <run name>/ :
    state/{model,ema}.safetensors, optim.pt, st.json     the newest full resumable state (scripts/j5/ft/train_ft.py)
    snap/<tag>/                                           every exported model directory (progress marks, best, last-*)
    sync.json                                             the index: step, tokens, sha256 + bytes of the state files,
                                                          the snapshots with the sha256 of their weights
    train_log.jsonl, setup.json, skipped.jsonl, report.json
One state upload is ONE commit (state files + index together), so a reader never sees half a state.

Consistency on the VM: the trainer replaces <run>/state as a whole (state.tmp -> state). The files are hard-linked into
<run>/.sync/ first and the copy is accepted only if st.json reads the same before the links, in the linked copy and
after them; a hard link keeps the frozen content even when the trainer swaps the directory meanwhile.

Storage: an upload replaces 28 GB of files. Squashing the history does NOT free them (2026-10-27: the v4 checkpoint
repo reached the account's 1 TB of private storage that way), so after every state upload the LFS objects that the
current files no longer use are deleted for good.

Ends when the trainer's report.json exists (this session is over: done or deadline) and everything is uploaded;
prints "SYNC FINAL ...". `--local-hub DIR` uses a directory in place of the Hub (tests).
`--finished`: the run ended BEFORE this job started (its report.json is older than the job): upload what is there
and end. `--di-prefix P`: the score directories runs/di03-ft29/P* belong to this run (default: main-<tier>-).
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, time
from pathlib import Path

REPO = os.environ.get("HF_CKPT_REPO", "YOUR_HF_USER/jev-next-rwkv-ft-ckpt")  # private
STATE_FILES = ("model.safetensors", "ema.safetensors", "optim.pt", "st.json")
SMALL = ("train_log.jsonl", "setup.json", "skipped.jsonl", "report.json")


def stamp() -> str:
    return time.strftime("%F %T")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class Hub:
    """The private repo, or a local directory standing in for it."""

    def __init__(self, repo: str, local: str | None):
        self.repo, self.local = repo, Path(local) if local else None
        if self.local is None:
            os.environ["HF_HUB_OFFLINE"] = "0"
            from huggingface_hub import HfApi
            self.api = HfApi(token=os.environ["HF_TOKEN"])
            info = self.api.repo_info(repo, repo_type="model")
            if not info.private:
                raise SystemExit(f"{repo} is not private: refusing to upload")
        else:
            self.local.mkdir(parents=True, exist_ok=True)

    def upload_dir(self, folder: Path, path_in_repo: str, message: str) -> None:
        if self.local is not None:
            for src in sorted(Path(folder).rglob("*")):
                if src.is_file():
                    dst = self.local / path_in_repo / src.relative_to(folder)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dst.with_name(dst.name + ".part"); shutil.copyfile(src, tmp); os.replace(tmp, dst)
            return
        self.api.upload_folder(repo_id=self.repo, repo_type="model", folder_path=str(folder), path_in_repo=path_in_repo,
                               commit_message=message)

    def read_json(self, path_in_repo: str):
        """A small JSON file of the repo, or None when it is not there."""
        if self.local is not None:
            return read_json(self.local / path_in_repo)
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            return read_json(Path(hf_hub_download(self.repo, path_in_repo, repo_type="model", token=os.environ["HF_TOKEN"],
                                                  force_download=True)))
        except EntryNotFoundError:
            return None

    def free_old_objects(self) -> str:
        """Squash the history, then delete the LFS objects no current file uses. Returns a line for the log.
        Deletes nothing unless the two listings agree: every large current file must name its object, and every
        such object must be in the list of stored objects. (A listing that misses a live file would otherwise get
        that file's object deleted.)"""
        if self.local is not None:
            return "local hub: nothing to free"
        api = self.api
        api.super_squash_history(repo_id=self.repo, repo_type="model", commit_message=f"squashed {stamp()}")
        info = api.repo_info(self.repo, repo_type="model", files_metadata=True)
        live, unnamed = set(), []
        for sib in info.siblings:
            lfs = getattr(sib, "lfs", None)
            oid = None if lfs is None else (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None))
            if oid:
                live.add(oid)
            elif (sib.size or 0) > 20 * 2 ** 20:
                unnamed.append(sib.rfilename)
        stored = list(api.list_lfs_files(self.repo, repo_type="model"))
        oids = {f.file_oid for f in stored}
        if not live or unnamed or not live <= oids:
            return (f"FREE SKIPPED: listings disagree (live {len(live)}, stored {len(stored)}, large files without an object "
                    f"{unnamed[:3]}, live objects missing from the store {len(live - oids)})")
        orphans = [f for f in stored if f.file_oid not in live]
        if orphans:
            api.permanently_delete_lfs_files(self.repo, orphans, rewrite_history=True, repo_type="model")
        used = getattr(api.repo_info(self.repo, repo_type="model", expand=["usedStorage"]), "used_storage", None)
        return (f"freed {len(orphans)} old objects ({sum(f.size for f in orphans) / 1e9:.1f} GB) | live {len(live)} | "
                f"repo storage {(used or 0) / 1e9:.1f} GB")


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def state_key(meta) -> tuple | None:
    return None if not meta else (meta["st"]["steps"], meta["st"]["tokens"], meta.get("saved"))


def freeze_state(run: Path, dst: Path) -> dict | None:
    """Hard-link the current state into dst/state. None when there is no complete state or the trainer replaced it
    meanwhile (the caller tries again)."""
    cur = run / "state"
    before = read_json(cur / "st.json")
    if before is None:
        return None
    out = dst / "state"; shutil.rmtree(dst, ignore_errors=True); out.mkdir(parents=True)
    try:
        for f in STATE_FILES:
            if (cur / f).exists():
                os.link(cur / f, out / f)
    except FileNotFoundError:
        return None
    linked, after = read_json(out / "st.json"), read_json(cur / "st.json")
    if state_key(before) != state_key(linked) or state_key(before) != state_key(after):
        return None
    need = [f for f in STATE_FILES if f != "ema.safetensors" or before.get("ema") is not None]
    if any(not (out / f).exists() for f in need):
        return None
    return before


def freeze_snap(src: Path, dst: Path) -> dict | None:
    """Hard-link one exported model directory (it is replaced as a whole by a rename). Returns its manifest."""
    man = read_json(src / "ft_manifest.json")
    if man is None:
        return None
    shutil.rmtree(dst, ignore_errors=True)
    try:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                (dst / f.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                os.link(f, dst / f.relative_to(src))
    except FileNotFoundError:
        return None
    again = read_json(dst / "ft_manifest.json")
    w = dst / "model.safetensors"                              # a directory caught while it is being replaced is skipped
    if not again or again.get("weights_sha256") != man.get("weights_sha256") or not w.exists() \
            or w.stat().st_size != man.get("weights_bytes"):
        return None
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--repo", default=REPO)
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between looks at the run directory")
    ap.add_argument("--local-hub", default=None); ap.add_argument("--once", action="store_true")
    ap.add_argument("--finished", action="store_true", help="the run is already over: upload what is there, then end")
    ap.add_argument("--di-prefix", default=None, help="score directories of this run under runs/di03-ft29 (default main-<tier>-)")
    a = ap.parse_args()
    run = Path(a.run); name = run.name
    hub = Hub(a.repo, a.local_hub)
    work = run / ".sync"
    index = {"run": name, "state": None, "snaps": {}, "di": {}}        # what the Hub holds
    seen = hub.read_json(f"{name}/sync.json")                 # a continued run: the restored state is already there
    if seen and seen.get("run") == name:
        index["state"], index["snaps"], index["di"] = seen.get("state"), dict(seen.get("snaps") or {}), dict(seen.get("di") or {})
        print(f"[{stamp()}] the Hub holds state step {index['state']['steps'] if index['state'] else None}, "
              f"snapshots {sorted(index['snaps'])}", flush=True)
    started = time.time()
    print(f"[{stamp()}] sync of {run} -> {a.local_hub or a.repo} ({name}/)", flush=True)

    def small_files(dst: Path) -> None:
        for f in SMALL:
            if (run / f).exists():
                shutil.copyfile(run / f, dst / f)

    def sync_state() -> bool:
        meta = read_json(run / "state" / "st.json")
        if meta is None or (index["state"] and state_key(meta) == tuple(index["state"]["key"])):
            return False
        frozen = freeze_state(run, work / "stage")
        if frozen is None:
            return False
        t0 = time.time()
        files = {f: {"bytes": (work / "stage" / "state" / f).stat().st_size, "sha256": sha256_file(work / "stage" / "state" / f)}
                 for f in STATE_FILES if (work / "stage" / "state" / f).exists()}
        st = frozen["st"]
        index["state"] = {"key": list(state_key(frozen)), "steps": st["steps"], "tokens": st["tokens"], "epoch": st["epoch"],
                          "window": st["window"], "windows_done": st["windows_done"], "status": st.get("status"),
                          "saved": frozen.get("saved"), "files": files}
        small_files(work / "stage")
        (work / "stage" / "sync.json").write_text(json.dumps({**index, "uploaded": stamp()}, indent=1))
        hub.upload_dir(work / "stage", name, f"{name}: state at step {st['steps']}")
        gb = sum(v["bytes"] for v in files.values()) / 1e9
        print(f"[{stamp()}] state step {st['steps']} ({st['tokens']:,} tokens, {gb:.1f} GB) uploaded in {time.time() - t0:.0f}s", flush=True)
        shutil.rmtree(work / "stage", ignore_errors=True)
        try:
            print(f"[{stamp()}]   {hub.free_old_objects()}", flush=True)
        except Exception as exc:                              # storage only: the upload itself is done
            print(f"[{stamp()}]   FREE FAILED {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        return True

    def sync_snaps() -> int:
        n = 0
        for d in sorted((run / "snap").iterdir()) if (run / "snap").exists() else []:
            man = read_json(d / "ft_manifest.json")
            if not d.is_dir() or d.name.endswith(".tmp") or man is None:
                continue
            if index["snaps"].get(d.name, {}).get("weights_sha256") == man.get("weights_sha256"):
                continue
            stage = work / "snapstage"
            shutil.rmtree(stage, ignore_errors=True)
            man = freeze_snap(d, stage / "snap" / d.name)
            if man is None:
                continue
            t0 = time.time()
            index["snaps"][d.name] = {k: man.get(k) for k in ("weights_sha256", "weights_bytes", "which", "steps", "tokens", "progress")}
            (stage / "sync.json").write_text(json.dumps({**index, "uploaded": stamp()}, indent=1))
            hub.upload_dir(stage, name, f"{name}: snapshot {d.name} (step {man.get('steps')})")
            print(f"[{stamp()}] snapshot {d.name} ({man.get('which')}, step {man.get('steps')}) uploaded in {time.time() - t0:.0f}s", flush=True)
            shutil.rmtree(stage, ignore_errors=True)
            n += 1
        return n

    di_root = run.parent / "di03-ft29"                         # scores of the progress snapshots (scripts/colab/phase_ft.sh maindi)
    di_prefix = a.di_prefix or "main-" + name.split("ft29-main-")[-1] + "-"

    def sync_di() -> int:
        """Small result files of the scored snapshots: runs/di03-ft29/main-<tier>-*/ and <run>/di/*.json. A fresh VM
        gets them back, so it does not score an old snapshot again."""
        new = [d for d in sorted(di_root.glob(di_prefix + "*")) if (d / "proxy.json").exists() and d.name not in index["di"]]
        if not new:
            return 0
        stage = work / "distage"; shutil.rmtree(stage, ignore_errors=True)
        for d in new:
            (stage / "di03" / d.name).mkdir(parents=True)
            for f in d.iterdir():
                if f.is_file() and f.stat().st_size < 50 * 2 ** 20:
                    shutil.copyfile(f, stage / "di03" / d.name / f.name)
            index["di"][d.name] = (read_json(d / "proxy.json") or {}).get("reasoning_proxy")
        for f in sorted((run / "di").glob("*.json")) if (run / "di").exists() else []:
            (stage / "di").mkdir(exist_ok=True); shutil.copyfile(f, stage / "di" / f.name)
        (stage / "sync.json").write_text(json.dumps({**index, "uploaded": stamp()}, indent=1))
        hub.upload_dir(stage, name, f"{name}: scores of {', '.join(d.name for d in new)}")
        print(f"[{stamp()}] scores uploaded: {', '.join(d.name for d in new)}", flush=True)
        shutil.rmtree(stage, ignore_errors=True)
        return len(new)

    fails = 0
    while True:
        try:
            did = sync_state()
            did = bool(sync_snaps()) or did
            did = bool(sync_di()) or did
            fails = 0
        except Exception as exc:                              # network or Hub trouble: try again
            fails += 1; did = False
            print(f"[{stamp()}] SYNC FAILED ({fails} in a row) {type(exc).__name__}: {str(exc)[:400]}", flush=True)
        rep = read_json(run / "report.json")
        over = rep is not None and (a.finished or (run / "report.json").stat().st_mtime >= started - 5)
        if over and not did and fails == 0:
            local = read_json(run / "state" / "st.json")
            if local is None or (index["state"] and state_key(local) == tuple(index["state"]["key"])):
                stage = work / "final"; shutil.rmtree(stage, ignore_errors=True); stage.mkdir(parents=True)
                small_files(stage)
                (stage / "sync.json").write_text(json.dumps({**index, "uploaded": stamp(), "session_status": rep.get("status")}, indent=1))
                try:
                    hub.upload_dir(stage, name, f"{name}: session ended ({rep.get('status')})")
                    print(f"[{stamp()}] SYNC FINAL status {rep.get('status')} | state step "
                          f"{index['state']['steps'] if index['state'] else None} | snapshots {sorted(index['snaps'])}", flush=True)
                    shutil.rmtree(work, ignore_errors=True)
                    return
                except Exception as exc:
                    print(f"[{stamp()}] SYNC FAILED (final) {type(exc).__name__}: {str(exc)[:400]}", flush=True)
        if a.once:
            return
        time.sleep(a.poll if not did else 1)


if __name__ == "__main__":
    sys.exit(main())
