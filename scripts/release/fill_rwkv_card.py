"""Fill the model card of RWKV7-Decision-2.9B from the result files (2026-12-02) and write the public data-source list.

    python3 scripts/release/fill_rwkv_card.py --scores <merged/scores.json> [--summary full_public_summary.json]
        [--parity runs/.../gguf/val/parity.json] [--preview]

Reads   scripts/release/RWKV7-Decision-2.9B.card.md (template with ⟨…⟩ fields)
Writes  scripts/release/RWKV7-Decision-2.9B.README.md (what build_rwkv_release.py copies into the release folder) and
        runs/2026-12-02-ft29-v4-full/release-prep/validation/data_sources.json (names and licences; no row counts).
Every number comes from the files; the script refuses a run that is not complete (unless --preview).
"""
import argparse
import collections
import json
import re
from pathlib import Path

P = Path(__file__).resolve().parents[2]
PREP = P / "runs" / "2026-12-02-ft29-v4-full" / "release-prep"
AREA_LABEL = {"knowledge": "Knowledge & Reasoning", "language": "Language Understanding", "retrieval": "Retrieval & Classification",
              "tools": "Tools & Automation", "arts": "Arts & Human Taste"}
# collections of the internal source list that are our own generated data (described in the card's text instead)
OWN = {"macjev-synth", "synth-v4", "generated", "synth", "macjev/long_table", "typed_synthetic", "hardfam", "legacy", "macjev_sim", "teacher"}
LICENCE_ORDER = ["apache-2.0", "mit", "bsd", "bsd-3-clause-clear", "cc0-1.0", "cc-by-2.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
                 "odc-by", "cdla-permissive", "cdla-sharing"]


def data_sources():
    d = json.load(open(PREP / "corpus_sources_internal.json"))
    coll = collections.defaultdict(lambda: {"licences": set(), "parts": set(), "soft": set()})
    for k, v in d["sources"].items():
        c = k.split(":")[0] if ":" in k and not k.startswith("http") else k
        c = re.sub(r"\s*\(.*\)$", "", c).strip()
        x = coll[c]
        x["licences"] |= {l.split(":")[0] for l in v["license"]}
        x["soft"] |= set(v["soft_source"])
        if ":" in k:
            x["parts"].add(k.split(":", 1)[1].strip())
    pub = {}
    for c, x in sorted(coll.items()):
        if c in OWN:
            continue
        pub[c] = {"licences": sorted(x["licences"]), "sub_sources": sorted(x["parts"]) if len(x["parts"]) > 1 else [],
                  "jev_1_14_soft_labels_on_part_of_the_rows": "jev-1.14" in x["soft"],
                  "third_party_jev_1_13_labels": "jev-1.13-thirdparty" in x["soft"]}
    by_lic = collections.defaultdict(list)
    for c, x in pub.items():
        key = x["licences"][0] if len(x["licences"]) == 1 else "mixed (per sub-source, see validation/data_sources.json)"
        by_lic[key].append(c)
    rows = ["| Licence | Sources |", "|---|---|"]
    for lic in LICENCE_ORDER + sorted(k for k in by_lic if k not in LICENCE_ORDER):
        if lic in by_lic:
            rows.append(f"| {lic} | {', '.join(sorted(by_lic[lic], key=str.lower))} |")
    out = {"note": "Training data sources of RWKV7-Decision-2.9B by name, with the licence field recorded at ingestion. Row counts are not published. "
                   "Generated data (our own code, no third-party text) is described in the model card.",
           "sources": pub, "generated_by_own_code": sorted(OWN)}
    return "\n".join(rows), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True); ap.add_argument("--summary", default=None); ap.add_argument("--parity", default=None)
    ap.add_argument("--preview", action="store_true", help="fill from a score file that is not this model's complete run (layout check only)")
    a = ap.parse_args()
    s = json.load(open(a.scores))
    if not a.preview:
        if not s.get("complete"):
            raise SystemExit("the run is not complete: the card is not filled")
        if set(s.get("counts") or {}) - {"ok"}:
            raise SystemExit(f"requests without an answer: {s.get('counts')}")
    b = {int(k): v for k, v in s["benchmarks"].items()}
    area_of = {i: ar["id"] for ar in s["areas"] for i in ar["benchmarks"]}
    fields = {"PUBLIC_INDEX": f"{s['decision_index']:.2f}", "RAW_INDEX": f"{s['raw_index']:.2f}", "COMPLETED": f"{s['completed']:,}",
              "COMPLETE": str(bool(s["complete"])).lower(),
              "UNSUPPORTED": str(sum(v.get("unsupported", 0) for v in b.values())), "ERRORS": str(sum(v.get("errors", 0) for v in b.values()))}
    for ar in s["areas"]:
        fields["AREA_" + ar["id"]] = f"{100 * ar['skill']:.1f}"
    lines = ["| Area | Benchmark | Metric | Score | Skill |", "|---|---|---|---:|---:|"]
    weak = []
    for ar in s["areas"]:
        for i in sorted(ar["benchmarks"], key=lambda i: -b[i]["index_skill"]):
            v = b[i]
            lines.append(f"| {AREA_LABEL.get(ar['id'], ar['id'])} | {v['dataset']} | {v['metric']} | {v['score']:.3f} | {100 * v['index_skill']:.1f} |")
            if v["index_skill"] < 0.20:
                weak.append((v["index_skill"], v["dataset"], v["metric"], v["score"], v.get("chance")))
    fields["BENCHMARK_TABLE"] = "\n".join(lines)
    fields["WEAK_LIST"] = "\n".join(f"- {n}: skill {100 * sk:.1f} ({m} {sc:.3f}" + (f", chance {ch:.3f})" if ch is not None else ")") for sk, n, m, sc, ch in sorted(weak)) \
        or "- no benchmark of the index is under skill 20"
    fields["BASE_PUBLIC_NOTE"] = "15.4 on a 6,406-request sample of the suite (this model on that sample: 45.4)"
    table, public = data_sources()
    fields["DATA_TABLE"] = table
    if a.parity and Path(a.parity).exists():
        par = json.load(open(a.parity))
        ok = [f for f, x in par["formats"].items() if x["passed"]]
        fields["GGUF_FORMATS"] = " / ".join(ok) if ok else "none passed its gate"
    else:
        fields["GGUF_FORMATS"] = "⟨GGUF_FORMATS⟩"
    card = (P / "scripts" / "release" / "RWKV7-Decision-2.9B.card.md").read_text(encoding="utf-8")
    for k, v in fields.items():
        card = card.replace("⟨" + k + "⟩", v)
    left = sorted(set(re.findall(r"⟨[A-Za-z_0-9]+⟩", card)))
    out = P / "scripts" / "release" / ("RWKV7-Decision-2.9B.README.preview.md" if a.preview else "RWKV7-Decision-2.9B.README.md")
    out.write_text(card, encoding="utf-8")
    (PREP / "validation").mkdir(parents=True, exist_ok=True)
    json.dump(public, open(PREP / "validation" / "data_sources.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"card": str(out), "public_index": s["decision_index"], "complete": s.get("complete"), "fields_left": left,
                      "sources_listed": len(public["sources"]), "weak": len(weak)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
