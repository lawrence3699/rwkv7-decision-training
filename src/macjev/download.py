"""Pinned, hashed downloads of public Hugging Face dataset files (no credentials sent)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .paths import DOWNLOADS


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo: str, files: list[str], revision: str | None = None, repo_type: str = "dataset") -> dict:
    """Download ``files`` of ``repo`` at a pinned revision; return {"revision", "license", "files": {name: path}}.

    The revision is resolved once and recorded; later calls with revision=None reuse the
    recorded one so builders stay reproducible. A manifest with sha256 per file is kept.
    """
    from huggingface_hub import HfApi, hf_hub_download

    folder = DOWNLOADS / repo.replace("/", "--")
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if revision is None:
        revision = manifest.get("revision")
    info = None
    if revision is None or "license" not in manifest:
        api = HfApi()
        info = (api.dataset_info if repo_type == "dataset" else api.model_info)(repo, revision=revision, token=False)
        revision = revision or info.sha
    target = folder / revision
    out = {}
    recorded = manifest.get("files", {}) if manifest.get("revision") == revision else {}
    for name in files:
        path = Path(hf_hub_download(repo, name, repo_type=repo_type, revision=revision, local_dir=target, token=False))
        digest = _sha256(path)
        if name in recorded and recorded[name]["sha256"] != digest:
            raise RuntimeError(f"hash drift for {repo}/{name}")
        recorded[name] = {"sha256": digest, "bytes": path.stat().st_size}
        out[name] = str(path)
    license_ = manifest.get("license")
    if info is not None:
        card = getattr(info, "card_data", None)
        license_ = (card.get("license") if isinstance(card, dict) else getattr(card, "license", None)) if card else None
        license_ = license_ if isinstance(license_, str) else json.dumps(license_)
    manifest.update({"repo": repo, "repo_type": repo_type, "revision": revision, "license": license_, "files": recorded})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return {"revision": revision, "license": license_, "files": out}
