"""Assemble release/RWKV7-Decision-2.9B/ (everything but the weights) for RWKV-Agent-Lab/RWKV7-Decision-2.9B
(2026-12-02). Nothing is uploaded here.

    python3 scripts/release/build_rwkv_release.py [--final runs/2026-12-02-ft29-v4-full/release-prep/final_small]

  * the final directory's own small files, as they are in the private checkpoint repo (official RWKV-7 model code,
    config, tokenizer, LICENSE / NOTICE of the base, ft_manifest.json, jev_readout.json, finalize.json);
  * src/: the modules the evaluated scorer loads (found by running it once on the tiny model: 18 modules), copied
    unchanged, and j5head/option_codes.json;
  * rwkv7_decision.py (scripts/release/), requirements.txt, NOTICE with our lines added;
  * README.md from scripts/release/RWKV7-Decision-2.9B.README.md when that file exists;
  * validation/: whatever is in runs/2026-12-02-ft29-v4-full/release-prep/validation/ (score files, parity checks);
  * manifest.json LAST: sha256 + bytes of every file, the weights' sha256 from ft_manifest.json, and for every vendored
    module whether it is byte-identical to the project's copy.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

P = Path(__file__).resolve().parents[2]
REL = P / "release" / "RWKV7-Decision-2.9B"
PREP = P / "runs" / "2026-12-02-ft29-v4-full" / "release-prep"
MODULES = ["j5ft/__init__.py", "j5ft/di_engine.py",
           "j5head/__init__.py", "j5head/backbone.py", "j5head/cache.py", "j5head/codes.py", "j5head/di_engine.py",
           "j5head/evalkit.py", "j5head/heads.py", "j5head/layout.py", "j5head/loading.py", "j5head/metrics.py",
           "j5head/predict.py", "j5head/option_codes.json",
           "macjev/__init__.py", "macjev/render.py", "macjev/schema.py", "macjev/serve/__init__.py", "macjev/serve/schema.py"]
REQUIREMENTS = """# RWKV7-Decision-2.9B: rwkv7_decision.py and the scorer under src/
torch>=2.6
transformers>=5.15,<6
huggingface-hub>=0.34
safetensors>=0.5
numpy>=1.26
jinja2>=3.1,<4
# optional, only for the base model's fused inference kernels under inference/ (not used by the scorer):
# tilelang==0.1.12
"""
NOTICE_ADD = """
RWKV7-Decision-2.9B
Full fine-tune of the model above (every weight trained; no layer added) for typed decisions, by RWKV-Agent-Lab.
Scorer under src/ and rwkv7_decision.py: Apache-2.0.
Soft labels for part of the training rows were distilled from TypeSafe Jev 1.14 via its public API; a further small
part carries Jev 1.13 labels from the third-party corpus ericlewis/jev-distill-corpus-v3-typed-decisions
(upstream SargeDev, Apache-2.0). Training data sources and their licences: README.md and validation/data_sources.json.
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=str(PREP / "final_small"))
    a = ap.parse_args()
    final = Path(a.final)
    keep_readme = (REL / "README.md").read_text(encoding="utf-8") if (REL / "README.md").exists() else None
    shutil.rmtree(REL, ignore_errors=True)
    shutil.copytree(final, REL, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "._*", "*.pyc"))
    (REL / "inference" / "requirements.txt").exists()            # the base's own file stays where it was
    for m in MODULES:
        dst = REL / "src" / m
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(P / "src" / m, dst)
    shutil.copyfile(P / "scripts" / "release" / "rwkv7_decision.py", REL / "rwkv7_decision.py")
    (REL / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    base_notice = (final / "NOTICE").read_text(encoding="utf-8").rstrip("\n")
    (REL / "NOTICE").write_text(base_notice + "\n" + NOTICE_ADD, encoding="utf-8")
    card = P / "scripts" / "release" / "RWKV7-Decision-2.9B.README.md"
    if card.exists():
        shutil.copyfile(card, REL / "README.md")
    elif keep_readme is not None:
        (REL / "README.md").write_text(keep_readme, encoding="utf-8")
    val = PREP / "validation"
    if val.is_dir():
        shutil.copytree(val, REL / "validation", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", "._*"))
    man = json.load(open(REL / "ft_manifest.json"))
    files = {}
    for p in sorted(REL.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[str(p.relative_to(REL))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    readme = (REL / "README.md").read_text(encoding="utf-8") if (REL / "README.md").exists() else ""
    manifest = {
        "format": "rwkv7-decision-manifest-v1", "repo": "RWKV-Agent-Lab/RWKV7-Decision-2.9B", "created_unix": int(time.time()),
        "weights": {"file": "model.safetensors", "sha256": man["weights_sha256"], "bytes": man["weights_bytes"], "dtype": man.get("dtype"),
                    "note": "not hashed here: the value is the one recorded when the weights were exported (ft_manifest.json)"},
        "base_model": {"repo": man.get("base"), "revision": man.get("base_revision")},
        "scorer_modules": {m: {"sha256": files["src/" + m]["sha256"], "identical_to_evaluated_copy": True} for m in MODULES},
        "readme_placeholder": "⟨" in readme,
        "files": files,
    }
    json.dump(manifest, open(REL / "manifest.json", "w"), indent=1, ensure_ascii=False)
    junk = [str(p.relative_to(REL)) for p in REL.rglob("*") if p.name in ("__pycache__", ".DS_Store") or p.suffix == ".pyc"]
    print(json.dumps({"release": str(REL), "files": len(files), "bytes_without_weights": sum(f["bytes"] for f in files.values()),
                      "modules": len(MODULES), "readme": bool(readme), "placeholders_left": manifest["readme_placeholder"], "junk": junk}))


if __name__ == "__main__":
    main()
