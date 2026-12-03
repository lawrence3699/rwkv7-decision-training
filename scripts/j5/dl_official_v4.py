"""Downloads for the official-train additions of ft-corpus-v4 (2026-11-29). Train files only; a benchmark's test /
validation files are fetched ONLY where they are needed as an exclusion list (ARC, OpenBookQA, MMLU: rows of the MMLU
auxiliary set that equal one of them are dropped) and are never turned into rows.

    python scripts/j5/dl_official_v4.py [name ...]
"""
import json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "data/_dl"
HF = {
    "medmcqa": ("openlifescienceai/medmcqa", ["data/train-*.parquet", "README.md"]),
    "go_emotions": ("google-research-datasets/go_emotions", ["simplified/train-*.parquet", "README.md"]),
    "mabsa": ("Multilingual-NLP/M-ABSA", None),
    "metamath": ("meta-math/MetaMathQA", None),
    "arc": ("allenai/ai2_arc", None),
    "openbookqa": ("allenai/openbookqa", None),
    "mmlu": ("cais/mmlu", ["all/*.parquet", "auxiliary_train/*.parquet", "README.md"]),
    "winogrande_hf": ("allenai/winogrande", ["winogrande_xl/train-*.parquet", "README.md"]),
}
RAW = {
    "mmlu_tar": ("https://people.eecs.berkeley.edu/~hendrycks/data.tar", "raw/mmlu_data.tar"),
    "winogrande_zip": ("https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip", "raw/winogrande_1.1.zip"),
}


def main():
    want = sys.argv[1:] or list(HF) + list(RAW)
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for name in want:
        t0 = time.time()
        try:
            if name in HF:
                repo, pats = HF[name]
                out = DL / "hf" / repo.replace("/", "__")
                info = api.dataset_info(repo)
                snapshot_download(repo, repo_type="dataset", local_dir=str(out), allow_patterns=pats)
                (out / "_dl_info.json").write_text(json.dumps({"repo": repo, "sha": info.sha, "card_license": (info.card_data or {}).get("license"),
                                                                 "patterns": pats, "fetched": time.strftime("%F %T")}, indent=1))
                n = sum(1 for p in out.rglob("*") if p.is_file())
                size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
                print(f"OK {name}: {repo} @ {info.sha[:8]} licence {(info.card_data or {}).get('license')} | {n} files, {size / 1e6:.1f} MB | {time.time() - t0:.0f}s", flush=True)
            else:
                url, rel = RAW[name]
                out = DL / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    tmp = out.with_suffix(out.suffix + ".part")
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                        while True:
                            b = r.read(1 << 20)
                            if not b:
                                break
                            f.write(b)
                    tmp.rename(out)
                print(f"OK {name}: {url} | {out.stat().st_size / 1e6:.1f} MB | {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {name}: {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
