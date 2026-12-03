"""A model directory from the AVERAGED weights of a run's last saved state, without touching the trainer.

    python scripts/j5/ft/export_state_ema.py --run runs/ft29-main-b --tag e025 [--like best] [--min-steps 930]

The progress marks of train_ft.py are raw-weight snapshots and snap/best is the averaged copy of the best evaluation,
which can be hours old. This writes snap/<tag> exactly as the trainer's `export(tag, "ema")` would at the step of the
state: the master weights of state/model.safetensors with the averaged tensors of state/ema.safetensors over them,
through the same `export_model`. Base files, dtype and rendering come from an existing snapshot of the run (--like).

  --min-steps N   leave (exit 3, "STATE TOO OLD") when the saved state is from before step N: wait for the next save.

The trainer replaces state/ as a whole about once an hour. The files are hard-linked aside first and st.json is read
before and after, so the weights and the step count always belong together. CPU only; about 25 GB of memory for the
2.9B model. Prints "EXPORT DONE ..." or "EXPORT FAILED ...".
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from j5ft.ckpt import base_snapshot, export_model, find_state


def freeze_state(run: Path, work: Path, tries: int = 5) -> tuple[Path, dict]:
    """Hard links of the state files that all belong to one save (st.json is written last and replaced with them)."""
    for _ in range(tries):
        d = find_state(run)
        if d is None:
            raise SystemExit("EXPORT FAILED no saved state")
        try:
            before = (d / "st.json").read_text()
            shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
            for f in ("model.safetensors", "ema.safetensors"):
                os.link(d / f, work / f)
            if d.name == "state" and (d / "st.json").read_text() == before:
                return work, json.loads(before)
        except FileNotFoundError:
            pass                                           # the trainer swapped the directory under us: look again
        time.sleep(3)
    raise SystemExit("EXPORT FAILED the state kept changing")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--like", default="best")
    ap.add_argument("--min-steps", type=int, default=0)
    args = ap.parse_args()
    import torch
    from safetensors.torch import load_file
    run = Path(args.run); out = run / "snap" / args.tag; work = run / ".ema-export"
    like = json.load(open(run / "snap" / args.like / "ft_manifest.json"))
    try:
        src, meta = freeze_state(run, work)
        st = meta["st"]
        if not meta.get("ema"):
            raise SystemExit("EXPORT FAILED the state has no averaged weights")
        if st["steps"] < args.min_steps:
            print(f"STATE TOO OLD step {st['steps']} < {args.min_steps} (saved {meta.get('saved')})", flush=True)
            raise SystemExit(3)
        base_dir = None
        if like.get("copied_from_base"):
            base_dir = base_snapshot(like["base"], like["base_revision"])
            if base_dir is None:
                raise SystemExit("EXPORT FAILED the base snapshot is not in the local cache")
        t0 = time.time()
        tensors = load_file(str(src / "model.safetensors"))
        averaged = load_file(str(src / "ema.safetensors"))
        missing = [n for n in averaged if n not in tensors]
        if missing or not averaged:
            raise SystemExit(f"EXPORT FAILED {len(missing)} averaged tensors are not in the model, e.g. {missing[:3]}")
        tensors.update(averaged)
        total = None
        log = run / "train_log.jsonl"
        if log.exists():
            rows = [l for l in log.read_text().splitlines() if l.strip()]
            total = json.loads(rows[-1]).get("of") if rows else None
        man = export_model(tensors, out, base_dir, {
            **{k: like[k] for k in ("base", "base_revision", "run", "layout", "cue", "opt_rule") if k in like},
            "which": "ema", "steps": st["steps"], "tokens": st["tokens"],
            "progress": round(st["windows_done"] / total, 4) if total else None,
            "from_state": meta.get("saved"), "averaging": meta["ema"]}, getattr(torch, like.get("dtype", "bfloat16")))
        print(f"EXPORT DONE {args.tag}: ema weights, step {man['steps']} progress {man['progress']} | "
              f"{man['weights_bytes'] / 2 ** 30:.2f} GB in {time.time() - t0:.0f}s | sha256 {man['weights_sha256'][:16]}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
