"""Second pass over the J5 text pool:

1. ``soft_source``: where a row's soft label comes from. "jev-1.14" when the vector equals the Jev 1.14 distribution
   stored for that id in data/jev-soft/final.jsonl; "native" for every other soft label (human votes / ratings kept
   by the source dataset); null when the row has a hard label only. Lets a build drop Jev-distilled labels cleanly.
2. Check against the raw text records still on disk (data/synth-v4): for every id found there, the decoded state,
   instructions and options must equal what the old renderer would have printed from the raw record.

Writes ``<split>.jsonl`` in place (via a temp file) and ``verify.json``.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from macjev.render import render_options, serialize_state  # noqa: E402
from macjev.schema import option_names  # noqa: E402

POOL = ROOT / "data/pool-j5/text-v1"


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def raw_index() -> dict:
    idx = {}
    for path in glob.glob(str(ROOT / "data/synth-v4/*/**/*.jsonl"), recursive=True):
        if "/_" in path or "teacher_jobs" in path:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    q = r.get("question")
                    if not isinstance(q, dict) or "id" not in r or "state" not in r:
                        continue
                    idx[r["id"]] = (h(serialize_state(r["state"])), h(q["ins"]), h("\x1f".join(render_options(q))),
                                    tuple(option_names(q)))
                except Exception:  # noqa: BLE001 - a file that is not a record file is skipped
                    continue
    return idx


def jev_soft() -> dict:
    out = {}
    with open(ROOT / "data/jev-soft/final.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r["soft"]
    return out


def main():
    raw, jev = raw_index(), jev_soft()
    print(f"raw records indexed: {len(raw):,}; jev soft labels: {len(jev):,}", flush=True)
    report = {"raw_indexed": len(raw), "jev_soft_ids": len(jev), "splits": {}}
    for split in ("train", "dev", "cal"):
        src = POOL / f"{split}.jsonl"
        if not src.exists():
            continue
        st, examples = collections.Counter(), []
        tmp = POOL / f".{split}.tmp"
        with open(src, encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8") as fo:
            for line in fi:
                r = json.loads(line)
                st["rows"] += 1
                # 1. soft label source
                src_name = None
                if r["soft"] is not None:
                    src_name = "native"
                    js = jev.get(r["id"])
                    if js is not None and len(js) == len(r["names"]):
                        try:
                            vec = [float(js[n]) for n in r["names"]]
                            if max(abs(a - b) for a, b in zip(vec, r["soft"])) < 1e-6:
                                src_name = "jev-1.14"
                        except KeyError:
                            pass
                r["soft_source"] = src_name
                st[f"soft:{src_name}"] += 1
                # 2. raw check
                ref = raw.get(r["id"])
                if ref is not None:
                    st["raw_found"] += 1
                    same = (h(r["state"]) == ref[0], h(r["ins"]) == ref[1],
                            h("\x1f".join(r["options"])) == ref[2], tuple(r["names"]) == ref[3])
                    if all(same):
                        st["raw_identical"] += 1
                    else:
                        st["raw_different"] += 1
                        st[f"diff:state={same[0]},ins={same[1]},opts={same[2]},names={same[3]}"] += 1
                        if len(examples) < 8:
                            examples.append({"id": r["id"], "component": r["component"], "same": same})
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, src)
        report["splits"][split] = {"counts": dict(sorted(st.items())), "different_examples": examples}
        print(split, dict(sorted(st.items())), flush=True)
    (POOL / "verify.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
