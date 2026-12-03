"""Checkpoints of the full fine-tune.

    <run>/state/            the full resumable state, replaced as a whole (written to state.tmp/, then swapped in)
        model.safetensors       fp32 master weights (parameters and buffers)
        ema.safetensors         fp32 averaged weights, when averaging is on
        optim.pt                optimizer state
        st.json                 progress + the settings a resume must match; written last: a state directory
                                without it is an interrupted save and is ignored
    <run>/snap/<tag>/       a model directory any RWKV-7 loader reads (`export_model`): bf16 weights, and the
                            config / code / tokenizer files of the base repo when its snapshot is given

A full state of the 2.9B model is about 30 GB with 8-bit Adam (11.8 weights + 11.8 averaged + 5.9 optimizer); the
swap needs room for two of them for a moment.
"""
from __future__ import annotations
import hashlib, json, os, shutil, time
from pathlib import Path

import torch

WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def save_state(run: str | Path, model, ema, opt, st: dict, settings: dict) -> float:
    """Write the full state; returns the seconds it took. Safe against a kill at any point: the previous state stays
    in place until the new one is complete."""
    from safetensors.torch import save_file
    t0 = time.time()
    run = Path(run); tmp, cur, old = run / "state.tmp", run / "state", run / "state.old"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(tmp / "model.safetensors"))
    ema_info = None
    if ema is not None:
        save_file({n: s.detach().cpu().contiguous() for n, s in ema.named_tensors().items()}, str(tmp / "ema.safetensors"))
        ema_info = {"decay": ema.decay, "warmup": ema.warmup, "updates": ema.updates}
    torch.save(opt.state_dict(), tmp / "optim.pt")
    _write_json(tmp / "st.json", {"st": st, "settings": settings, "ema": ema_info, "saved": time.strftime("%F %T")})
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        cur.rename(old)
    tmp.rename(cur)
    shutil.rmtree(old, ignore_errors=True)
    return time.time() - t0


def find_state(run: str | Path) -> Path | None:
    """The newest complete state directory (state.old is what is left when a save was killed between its renames)."""
    for d in (Path(run) / "state", Path(run) / "state.old"):
        if (d / "st.json").exists():
            return d
    return None


def load_state(run: str | Path, model, ema, opt, settings: dict, resume_keys: tuple[str, ...]) -> dict | None:
    """Load the full state into model / averaged weights / optimizer and return its progress dict, or None when
    there is no state. Refuses a state written with different settings."""
    from safetensors.torch import load_file
    d = find_state(run)
    if d is None:
        return None
    meta = json.load(open(d / "st.json", encoding="utf-8"))
    diff = sorted(k for k in resume_keys if meta["settings"].get(k) != settings.get(k))
    if diff:
        raise SystemExit(f"{d} was written with different settings ({', '.join(diff)}): use a new --out")
    dev = next(model.parameters()).device
    model.load_state_dict(load_file(str(d / "model.safetensors"), device=str(dev)))
    if ema is not None:
        if not (d / "ema.safetensors").exists():
            raise SystemExit(f"{d} has no averaged weights but this run averages: use a new --out")
        shadow = load_file(str(d / "ema.safetensors"))
        ema.load_state_dict({**meta["ema"], "names": list(ema.names), "shadow": [shadow[n] for n in ema.names]})
    opt.load_state_dict(torch.load(d / "optim.pt", map_location=dev, weights_only=False))
    return meta["st"]


def load_init(src: str | Path, model, ema, opt, expect: dict) -> dict:
    """Start a NEW run from another run's saved state: its weights, its averaged weights and its optimizer moments,
    none of its progress. Only the base model must be the same (`expect`: the settings that must match); data,
    schedule and averaging horizon are the new run's own. The averaged weights keep their update count, so their
    warm-up does not start again. Returns where the weights came from (stored in the new run's state)."""
    from safetensors.torch import load_file
    d = find_state(src)
    if d is None:
        raise SystemExit(f"init_from: no saved state in {src}")
    meta = json.load(open(d / "st.json", encoding="utf-8"))
    diff = sorted(k for k, v in expect.items() if meta["settings"].get(k) != v)
    if diff:
        raise SystemExit(f"init_from: {d} was written for a different model ({', '.join(diff)})")
    dev = next(model.parameters()).device
    model.load_state_dict(load_file(str(d / "model.safetensors"), device=str(dev)))
    if ema is not None:
        if (d / "ema.safetensors").exists():
            shadow = load_file(str(d / "ema.safetensors"))
            ema.load_state_dict({"decay": ema.decay, "warmup": ema.warmup, "updates": int((meta.get("ema") or {}).get("updates") or 0),
                                 "names": list(ema.names), "shadow": [shadow[n] for n in ema.names]})
        else:                                              # no average to take over: it starts at the loaded weights
            params = dict(model.named_parameters())
            with torch.no_grad():
                for n, s in zip(ema.names, ema.shadow):
                    s.copy_(params[n].detach().to(s.device, s.dtype))
    opt.load_state_dict(torch.load(d / "optim.pt", map_location=dev, weights_only=False))
    return {"run": str(src), "name": meta["settings"].get("name"), "steps": meta["st"]["steps"], "tokens": meta["st"]["tokens"],
            "windows_done": meta["st"]["windows_done"], "saved": meta.get("saved"),
            "ema_updates": (meta.get("ema") or {}).get("updates"), "ema_decay_there": (meta.get("ema") or {}).get("decay")}


def base_snapshot(model: str, revision: str) -> str | None:
    """Local directory of the base repo at its pinned commit (already downloaded: no network), or None."""
    if Path(model).is_dir():
        return model
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model, revision=revision, local_files_only=True)
    except Exception:
        return None


def export_model(tensors: dict[str, torch.Tensor], out_dir: str | Path, base_dir: str | None, manifest: dict,
                 dtype: torch.dtype = torch.bfloat16) -> dict:
    """Write a model directory: `model.safetensors` in `dtype` plus every non-weight file of the base snapshot
    (config, modeling code, tokenizer, licence). `ft_manifest.json` records where the weights came from and their
    sha256, which is what identifies the directory in caches and reports. Returns the manifest."""
    from safetensors.torch import save_file
    out = Path(out_dir); tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    save_file({k: v.detach().to("cpu", dtype).contiguous() for k, v in tensors.items()}, str(tmp / "model.safetensors"),
              metadata={"format": "pt"})
    copied = []
    if base_dir:
        for src in sorted(Path(base_dir).rglob("*")):
            rel = src.relative_to(base_dir)
            if src.is_dir() or src.name in WEIGHT_FILES or src.name == "README.md" or rel.parts[0].startswith(".") \
                    or (src.name.startswith("model-") and src.suffix == ".safetensors"):
                continue                                   # the base card describes the base model, not this one
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tmp / rel); copied.append(str(rel))
    man = {**manifest, "dtype": str(dtype).replace("torch.", ""), "weights_sha256": sha256_file(tmp / "model.safetensors"),
           "weights_bytes": (tmp / "model.safetensors").stat().st_size, "copied_from_base": copied,
           "exported": time.strftime("%F %T")}
    _write_json(tmp / "ft_manifest.json", man)
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return man
