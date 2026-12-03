"""Assemble release/RWKV7-Decision-2.9B-GGUF/ (everything but the .gguf files) for
RWKV-Agent-Lab/RWKV7-Decision-2.9B-GGUF (2026-12-02). Nothing is uploaded here.

    python3 scripts/release/build_rwkv_gguf_release.py --val <dir with parity.json, fixtures.jsonl.stats.json,
                                                              llama_commit.txt, SHA256SUMS.txt>

  * the llama.cpp runtime: rwkv7_decision_gguf.py, rwkv7_score.cpp, build_rwkv7_score.sh, gguf_prepare.py;
  * src/: the evaluated scorer's modules, unchanged (the same 19 files as the PyTorch repository);
  * jev_readout.json, ft_manifest.json (from the final directory), the RWKV World vocabulary file, LICENSE / NOTICE;
  * validation/: parity.json (every format, passed or not), the gates written before the builds, the fixture stats;
  * README.md from the card template, filled from parity.json; release_config.json; manifest.json LAST.
Only the formats whose gate passed are listed as released files; the .gguf files themselves are uploaded from the VM.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

P = Path(__file__).resolve().parents[2]
REL = P / "release" / "RWKV7-Decision-2.9B-GGUF"
PREP = P / "runs" / "2026-12-02-ft29-v4-full" / "release-prep"
NAME = "RWKV7-Decision-2.9B"
ORDER = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_rwkv_release import MODULES, NOTICE_ADD, sha256  # noqa: E402

REQUIREMENTS = """# RWKV7-Decision-2.9B-GGUF: rwkv7_decision_gguf.py (the forward pass is rwkv7-score / llama.cpp)
torch>=2.6        # a CPU build is enough: tensors and a softmax
numpy>=1.26
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True); ap.add_argument("--final", default=str(PREP / "final_small"))
    a = ap.parse_args()
    val, final, G = Path(a.val), Path(a.final), P / "scripts" / "release" / "gguf"
    par = json.load(open(val / "parity.json"))
    sums = {}
    for line in (val / "SHA256SUMS.txt").read_text().splitlines():
        if line.strip():
            h, f = line.split(); sums[f.lstrip("*")] = h
    commit = (val / "llama_commit.txt").read_text().strip()
    released = [f for f in ORDER if par["formats"].get(f, {}).get("passed")]
    shutil.rmtree(REL, ignore_errors=True); (REL / "validation").mkdir(parents=True)
    for f in ("rwkv7_decision_gguf.py", "rwkv7_score.cpp", "build_rwkv7_score.sh", "rwkv_vocab_v20230424.txt"):
        shutil.copyfile(G / f, REL / f)
    shutil.copyfile(P / "scripts" / "release" / "gguf_prepare.py", REL / "gguf_prepare.py")
    for m in MODULES:
        dst = REL / "src" / m; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(P / "src" / m, dst)
    for f in ("jev_readout.json", "ft_manifest.json", "LICENSE"):
        shutil.copyfile(final / f, REL / f)
    (REL / "NOTICE").write_text((final / "NOTICE").read_text(encoding="utf-8").rstrip("\n") + "\n" + NOTICE_ADD +
                                "GGUF files: converted with llama.cpp (MIT) convert_hf_to_gguf.py and llama-quantize, unmodified.\n", encoding="utf-8")
    (REL / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    shutil.copyfile(val / "parity.json", REL / "validation" / "parity.json")
    shutil.copyfile(PREP / "GGUF_GATES.md", REL / "validation" / "GGUF_GATES.md")
    for f in ("fixtures.jsonl.stats.json", "tiny_check.json"):
        if (val / f).exists():
            shutil.copyfile(val / f, REL / "validation" / f)
    man = json.load(open(final / "ft_manifest.json"))
    cfg = {"format": "rwkv7-decision-gguf-release-v1", "repo": "RWKV-Agent-Lab/" + NAME + "-GGUF", "source_model": "RWKV-Agent-Lab/" + NAME,
           "source_weights_sha256": man["weights_sha256"], "llama_cpp_commit": commit, "scorer_protocol": "rwkv7-score-v1",
           "conversion": ["python gguf_prepare.py --model <RWKV7-Decision-2.9B folder> --vocab rwkv_vocab_v20230424.txt --out src_for_gguf",
                          "python <llama.cpp>/convert_hf_to_gguf.py src_for_gguf --outtype f16 --outfile " + NAME + "-F16.gguf",
                          "<llama.cpp>/build/bin/llama-quantize " + NAME + "-F16.gguf " + NAME + "-<FMT>.gguf <FMT>"],
           "released_formats": released, "not_released": {f: "gate not passed" for f in ORDER if f in par["formats"] and f not in released},
           "files": {f"{NAME}-{f}.gguf": {"sha256": sums.get(f"{NAME}-{f}.gguf"), "bytes": par["formats"][f].get("gguf_bytes")} for f in released},
           "parity": {f: {k: par["formats"][f]["gate_rows"][k] for k in ("n", "top1_agree", "mean_max_abs_dp", "acc_reference", "acc_format")} |
                         {"accuracy_drop_points": par["formats"][f]["accuracy_drop_points"], "dnll": par["formats"][f]["dnll"]} for f in ORDER if f in par["formats"]}}
    json.dump(cfg, open(REL / "release_config.json", "w"), indent=1)
    # ---- the card
    rows = ["| File | Size | Top-1 agreement with PyTorch | Accuracy (PyTorch reference) | dNLL |", "|---|---:|---:|---:|---:|"]
    for f in released:
        x = par["formats"][f]; g = x["gate_rows"]
        rows.append(f"| `{NAME}-{f}.gguf` | {x['gguf_bytes'] / 2**30:.2f} GiB | {100 * g['top1_agree']:.2f}% | {100 * g['acc_format']:.2f}% ({100 * g['acc_reference']:.2f}%) | {x['dnll']:+.4f} |")
    card = (P / "scripts" / "release" / "RWKV7-Decision-2.9B-GGUF.card.md").read_text(encoding="utf-8")
    g0 = par["formats"][released[0]]["gate_rows"] if released else {"n": 0}
    long0 = par["formats"][released[0]].get("long_rows") if released else None
    fields = {"FORMATS": " / ".join(released), "FILE_TABLE": "\n".join(rows), "N_GATE": f"{g0['n']:,}", "LLAMA_COMMIT": commit[:8], "LLAMA_COMMIT_FULL": commit,
              "LONG_NOTE": "" if not long0 else "On the 60 long-state questions (states of 4,097 to 30,000 tokens): " + ", ".join(
                  f"{f} {100 * par['formats'][f]['long_rows']['top1_agree']:.1f}%" for f in released if par["formats"][f].get("long_rows")) + " top-1 agreement.",
              "NOT_RELEASED": "" if not cfg["not_released"] else "Built and measured but **not released** (gate not passed, numbers in `validation/parity.json`): " + ", ".join(cfg["not_released"]) + "."}
    for k, v in fields.items():
        card = card.replace("⟨" + k + "⟩", v)
    (REL / "README.md").write_text(card, encoding="utf-8")
    files = {}
    for p in sorted(REL.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[str(p.relative_to(REL))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    json.dump({"format": "rwkv7-decision-manifest-v1", "repo": cfg["repo"], "created_unix": int(time.time()), "gguf_files": cfg["files"],
               "scorer_modules": {m: files["src/" + m]["sha256"] for m in MODULES}, "readme_placeholder": "⟨" in card, "files": files},
              open(REL / "manifest.json", "w"), indent=1)
    print(json.dumps({"release": str(REL), "released_formats": released, "not_released": list(cfg["not_released"]), "files": len(files),
                      "placeholders_left": "⟨" in card}))


if __name__ == "__main__":
    main()
