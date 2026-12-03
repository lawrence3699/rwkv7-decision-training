"""Assemble release/RWKV7-Decision-7.2B-OutputBlock/ for RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock (2026-12-03):
the output block kept from the S1 trial of 2026-11-26 (frozen RWKV7-G1l 7.2B + a trained block). Nothing is uploaded here.

    .venv/bin/python scripts/release/build_output_block_release.py [--facts-only] [--rescan]

  * output_block.pt        the kept block (runs/2026-11-27-fmt/blocks/s1/set-nojev), copied unchanged
  * readout.json           what the runtime needs from the trainer's report (rendering, temperatures, shrink) + the
                           selection record; no internal paths
  * src/                   the scorer modules (the project's current ones, as in RWKV-Agent-Lab/RWKV7-Decision-2.9B)
  * rwkv7_output_block.py, requirements.txt, LICENSE, NOTICE
  * README.md              scripts/release/RWKV7-Decision-7.2B-OutputBlock.card.md with every ⟨FIELD⟩ filled from the
                           result files (no number is typed by hand)
  * validation/            heldout_results.json, trial_variants.json, reasoning_sample.json, serving_check.json,
                           data_sources.json, release_checks.json (when scripts/release/check_output_block_release.py
                           has been run on the built folder)
  * manifest.json LAST     sha256 + bytes of every file

Published: names, licences, percentages, evaluation counts per task. Not published: question text, training row counts
per source, anything of the Decision Index suite beyond the scores of the sample, converted leaderboard estimates.
Build twice: build -> check_output_block_release.py -> build (the second build copies the check result in and verifies
that it was made on the same weights, readout and modules).
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import statistics
import time
from pathlib import Path

P = Path(__file__).resolve().parents[2]
NAME = "RWKV7-Decision-7.2B-OutputBlock"
REPO = "RWKV-Agent-Lab/" + NAME
REL = P / "release" / NAME
BLOCK = P / "runs" / "2026-11-27-fmt" / "blocks" / "s1" / "set-nojev"
S1 = P / "runs" / "2026-11-26-s1"
S0 = P / "runs" / "2026-11-26-s0"
CORPUS = P / "data" / "pool-j5" / "head-corpus-v3"
PREP = P / "runs" / "2026-12-03-output-block-release"
OLD_CODE = PREP / "code-2026-11-26"                      # src/ of the code bundle the trial ran with
TEMPLATE = P / "scripts" / "release" / (NAME + ".card.md")
WEIGHTS_SHA = "4db610053dc1770e590009a960ec87cde57b6dc2467b49a86f49593b3b666ac9"
ORIGINAL_WEIGHTS_SHA = "65bf17d5d7d40196e5fbe864529d2794a683dfd035a4dcffd5e3102f80539d06"   # the 2026-11-26 file (not kept)
KEPT = "set-nojev"
BACKBONE_PARAMS = 7.2e9
MODULES = ["j5head/__init__.py", "j5head/backbone.py", "j5head/cache.py", "j5head/codes.py", "j5head/di_engine.py",
           "j5head/evalkit.py", "j5head/heads.py", "j5head/layout.py", "j5head/loading.py", "j5head/metrics.py",
           "j5head/predict.py", "j5head/option_codes.json",
           "macjev/__init__.py", "macjev/render.py", "macjev/schema.py", "macjev/serve/__init__.py", "macjev/serve/schema.py"]
REQUIREMENTS = """# RWKV7-Decision-7.2B-OutputBlock: rwkv7_output_block.py and the scorer under src/
torch>=2.6
transformers>=5.15,<6
huggingface-hub>=0.34
safetensors>=0.5
numpy>=1.26
jinja2>=3.1,<4
"""
NOTICE = """RWKV7-Decision-7.2B-OutputBlock
A trained output block ({params:,} parameters) for the FROZEN model RWKV/RWKV7-G1l-7.2B-20261031, by RWKV-Agent-Lab.

The backbone model (BlinkDL / RWKV, Apache-2.0) is NOT included in this repository; the runtime downloads it from its
own repository at commit {revision}, whose LICENSE and NOTICE apply to it. No backbone weight was changed.

Output block weights (output_block.pt), the scorer under src/ and rwkv7_output_block.py: Apache-2.0.

Labels: the block was trained without the soft labels distilled from TypeSafe Jev 1.14 that part of the corpus carries.
{pct_jev13}% of its training questions come from the third-party corpus ericlewis/jev-distill-corpus-v3-typed-decisions
(upstream SargeDev/jev-distill-corpus-v3, Apache-2.0), whose recorded label is the top answer of Jev 1.13.
Training data sources and their licences: README.md and validation/data_sources.json.
"""
# collections of the internal source list that are our own generated data (described in the card's text instead)
OWN = {"macjev-synth", "synth-v4", "generated", "synth", "macjev/long_table", "typed_synthetic", "hardfam", "legacy", "macjev_sim", "teacher"}
LICENCE_ORDER = ["apache-2.0", "mit", "bsd", "bsd-3-clause-clear", "cc0-1.0", "cc-by-2.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
                 "odc-by", "cdla-permissive", "cdla-sharing"]
JEV_SOFT = ("jev-1.14", "jev-1.13-thirdparty")           # what --drop-soft-sources removed from the targets
SPLITS = {"gate": "heldout_gate", "sel": "heldout_sel", "long": "long_eval"}
SPLIT_ROLE = {"gate": "test half: unseen tasks and sources; nothing was chosen on it",
              "sel": "selection half: unseen tasks and sources; used to choose the checkpoint, the variant and the shrinkage",
              "dev": "development rows: new rows of tasks seen in training; used for checkpoint selection",
              "long": "long documents held out of training; their task types are in training; nothing was chosen on it"}
# the ten benchmarks of the reasoning sample -> the collection of the training sample that is the benchmark's official train split
TRAIN_SPLIT_OF = {"GSM8K": "openai/gsm8k", "WinoGrande": "allenai/winogrande", "iSarcasmEval": "iabufarha/iSarcasmEval task A en",
                  "New Yorker": "jmhessel/newyorker_caption_contest"}
LOOKALIKE = {"CRUXEval": "generated:crux_type_synth", "GSM8K": "macjev-synth:gsm_templates"}   # our own generated tasks of the same type
BENCH_WORDS = re.compile(r"anli|gpqa|winogrande|gsm|isarcasm|nli4ct|crux|mmlu|bbh|big.?bench|new.?yorker", re.I)
SIZE = {"fold": "small", "final": "medium", "set": "large"}
GENERATOR_SOURCES = ("reasoning-core/procedural-choices", "tasksource/procedural-typed-decisions")
MINUS = "−"
QTYPE_NAME = {"choice": "choice", "noul": "true/false", "score": "score"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def J(p: Path):
    return json.load(open(p))


def pc(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def pts(a: float, b: float, d: int = 1) -> str:
    """Signed difference in points (b − a), with a real minus sign."""
    v = round(100 * (b - a), d)
    if v == 0:
        return "0.0"
    return ("+" if v > 0 else MINUS) + f"{abs(v):.{d}f}"


def signed(v: float, d: int = 1) -> str:
    v = round(v, d)
    if v == 0:
        return f"{0:.{d}f}"
    return ("+" if v > 0 else MINUS) + f"{abs(v):.{d}f}"


def collection(source: str) -> str:
    c = source.split(":")[0] if ":" in source and not source.startswith("http") else source
    return re.sub(r"\s*\(.*\)$", "", c).strip()


def most_common(counter: dict) -> str:
    return max(counter.items(), key=lambda kv: kv[1])[0]


def flatten(x, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f"{prefix}/{k}", out)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            flatten(v, f"{prefix}/{i}", out)
    else:
        out[prefix] = x
    return out


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------------------------- corpus facts (internal)
def corpus_facts(rescan: bool = False) -> dict:
    """Names and counts read from the corpus files, cached in PREP (internal: it has row counts per source)."""
    cache = PREP / "corpus_facts_internal.json"
    if cache.exists() and not rescan:
        return json.load(open(cache))
    out = {"splits": {}}
    for short, stem in SPLITS.items():
        cats, nreq, nq = {}, 0, 0
        for line in open(CORPUS / (stem + ".jsonl"), encoding="utf-8"):
            req = json.loads(line)
            nreq += 1
            for q in req["questions"]:
                nq += 1
                c = cats.setdefault(q["category"], {"n": 0, **{k: collections.Counter() for k in ("family", "source", "license", "upstream", "soft_source", "qtype")}})
                c["n"] += 1
                for k in ("family", "source", "license", "upstream", "soft_source", "qtype"):
                    c[k][str(q.get(k))] += 1
        out["splits"][short] = {"file": stem + ".jsonl", "requests": nreq, "questions": nq, "categories": cats}
    mini = {"requests": 0, "questions": 0, "categories": collections.Counter(), "soft_source": collections.Counter(), "lang": collections.Counter(),
            "qtype": collections.Counter(), "family": collections.Counter(), "sources": {}}
    for line in open(CORPUS / "mini.jsonl", encoding="utf-8"):
        req = json.loads(line)
        mini["requests"] += 1
        for q in req["questions"]:
            mini["questions"] += 1
            for k in ("soft_source", "lang", "qtype", "family"):
                mini[k][str(q.get(k))] += 1
            mini["categories"][q["category"]] += 1
            s = mini["sources"].setdefault(q["source"], {"n": 0, "license": collections.Counter(), "soft_source": collections.Counter()})
            s["n"] += 1
            s["license"][str(q.get("license"))] += 1
            s["soft_source"][str(q.get("soft_source"))] += 1
    out["mini"] = mini
    PREP.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w"), ensure_ascii=False)
    return json.load(open(cache))


def facts_only(f: dict):
    m = f["mini"]
    print("mini", m["requests"], m["questions"], "categories", len(m["categories"]), "sources", len(m["sources"]))
    print("soft_source", m["soft_source"]); print("lang", m["lang"]); print("qtype", m["qtype"]); print("family", m["family"])
    colls = collections.Counter()
    for s, v in m["sources"].items():
        colls[collection(s)] += v["n"]
    print("collections", len(colls), sorted(colls))
    print("benchmark words in training sources:", sorted({s for s in m["sources"] if BENCH_WORDS.search(s)}))
    for short, sp in f["splits"].items():
        print("-----", short, sp["requests"], sp["questions"], len(sp["categories"]))
        for c, v in sorted(sp["categories"].items()):
            print(" ", c, v["n"], dict(v["source"]), dict(v["license"]), dict(v["upstream"]), dict(v["soft_source"]), dict(v["family"]))


# ---------------------------------------------------------------------------------------------- public source names
def short_source(raw: str, fc: dict | None = None) -> str:
    """A public name for the source string of a task: the dataset behind it, via the public mix it came from."""
    srcs = list(fc["source"]) if fc else [raw]
    if all(collection(s) in OWN for s in srcs):
        return "generated by our own code"
    if collection(raw) in OWN:
        return "generated by our own code"
    m = re.match(r"^([^:]+):(.+?)\s*\((.+)\)$", raw)
    if m:
        coll, _, up = m.groups()
        if up.count(",") >= 3 and "bitext/Bitext-" in up:
            up = "bitext/Bitext-*-llm-chatbot-training-dataset (nine vertical datasets)"
        return f"{up} (via {coll.strip()})"
    m = re.match(r"^([^:]+):(.+)$", raw)
    if m and "/" in m.group(2):
        return f"{m.group(2).strip()} (via {m.group(1).strip()})"
    return raw


def label_note(src: str, soft: dict, n: int) -> tuple[str, bool, bool]:
    """(note, scored against Jev 1.13, Jev 1.14 distribution exists on part of the rows)."""
    jev13 = "jev-1.13-thirdparty" in soft
    if jev13 and soft["jev-1.13-thirdparty"] != n:
        raise SystemExit(f"a Jev-1.13 task with mixed labels: {src} {soft}")
    jev14 = "jev-1.14" in soft
    if jev13:
        note = "top answer of TypeSafe Jev 1.13 as recorded in the third-party corpus (not a human label)"
    elif any(k.startswith("openjev-v2") for k in soft):
        note = "label recorded in the corpus's Open-Jev stream (ZefanCai/Open-Jev)"
    elif src.startswith(GENERATOR_SOURCES):
        note = "computed by the corpus's generator program"
    elif collection(src) in OWN:
        note = "assigned by our generator"
    else:
        note = "the dataset's own label"
    return note, jev13, jev14


def task_rows(rep: dict, split: str, facts_split: dict | None) -> list[dict]:
    cats = rep["splits"][split]["categories"]
    rows = []
    for t in sorted(cats["final"]):
        f, s = cats["final"][t], cats["stock"][t]
        row = {"task": t, "n": f["n"], "chance": f["chance"], "untrained": s["acc"], "block": f["acc"],
               "difference_points": round(100 * (f["acc"] - s["acc"]), 2), "counted": f["n"] >= 20}
        if facts_split is not None:
            fc = facts_split["categories"][t]
            src, lic, up = most_common(fc["source"]), most_common(fc["license"]), most_common(fc["upstream"])
            note, jev13, jev14 = label_note(src, dict(fc["soft_source"]), fc["n"])
            row.update(source=short_source(src, fc), licence="—" if lic == "generated" else lic, label=note,
                       scored_against_jev_1_13=jev13, jev_1_14_soft_labels_on_part_of_the_rows_not_used_in_scoring=jev14,
                       held_out_as="documents of a task type seen in training" if split == "long" else ("task" if up.startswith("task:") else "dataset"),
                       family=most_common(fc["family"]), qtype=most_common(fc["qtype"]))
        rows.append(row)
    return rows


def groups(rows: list[dict]) -> dict:
    out = {}
    for kind in ("task", "dataset"):
        rs = [r for r in rows if r.get("held_out_as") == kind and r["counted"]]
        if not rs:
            continue
        u = statistics.mean(r["untrained"] for r in rs); b = statistics.mean(r["block"] for r in rs)
        out[kind] = {"tasks": len(rs), "questions": sum(r["n"] for r in rs), "untrained": u, "block": b, "gain_points": round(100 * (b - u), 2),
                     "up": sum(r["block"] > r["untrained"] for r in rs), "down": sum(r["block"] < r["untrained"] for r in rs),
                     "flat": sum(r["block"] == r["untrained"] for r in rs)}
    return out


def family_check(rep: dict) -> list[dict]:
    """Families with >= 200 questions on sel and gate whose accuracy fell by more than 1 point."""
    bad = []
    for split in ("sel", "gate"):
        fin, sto = rep["splits"][split]["final"]["family"], rep["splits"][split]["stock"]["family"]
        for fam, v in fin.items():
            if v["n"] >= 200 and v["acc"] - sto[fam]["acc"] < -0.01:
                bad.append({"split": split, "family": fam, "n": v["n"], "points": round(100 * (v["acc"] - sto[fam]["acc"]), 2)})
    return bad


def data_sources(mini: dict) -> tuple[str, dict]:
    coll = collections.defaultdict(lambda: {"licences": set(), "parts": set(), "soft": set()})
    for k, v in mini["sources"].items():
        c = collection(k)
        x = coll[c]
        x["licences"] |= {l.split(":")[0] for l in v["license"]}
        x["soft"] |= set(v["soft_source"])
        if ":" in k and not k.startswith("http"):
            x["parts"].add(k.split(":", 1)[1].strip())
    pub = {}
    for c, x in sorted(coll.items()):
        if c in OWN:
            continue
        pub[c] = {"licences": sorted(x["licences"]), "sub_sources": sorted(x["parts"]) if len(x["parts"]) > 1 else [],
                  "jev_1_14_soft_labels_on_part_of_the_rows_not_used_as_targets": "jev-1.14" in x["soft"],
                  "third_party_jev_1_13_labels": "jev-1.13-thirdparty" in x["soft"]}
    by_lic = collections.defaultdict(list)
    for c, x in pub.items():
        key = x["licences"][0] if len(x["licences"]) == 1 else "mixed (per sub-source, see validation/data_sources.json)"
        by_lic[key].append(c)
    rows = ["| Licence | Sources |", "|---|---|"]
    for lic in LICENCE_ORDER + sorted(k for k in by_lic if k not in LICENCE_ORDER):
        if lic in by_lic:
            rows.append(f"| {lic} | {', '.join(sorted(by_lic[lic], key=str.lower))} |")
    soft = mini["soft_source"]; nq = mini["questions"]
    out = {"note": "Training data sources of RWKV7-Decision-7.2B-OutputBlock (the training sample of the 2026-11-26 trial) by name, with the "
                   "licence field recorded at ingestion. Row counts are not published. Generated data (our own code, no third-party text) is "
                   "described in the model card. The soft labels distilled from TypeSafe Jev 1.14 that part of the rows carry were NOT used "
                   "as targets for this block (--drop-soft-sources jev-1.14,jev-1.13-thirdparty); the Jev 1.13 rows of the third-party "
                   "corpus trained on that corpus's recorded top answer.",
           "training_questions": nq, "training_requests": mini["requests"], "task_categories": len(mini["categories"]),
           "label_origin_share_of_training_questions": {
               "dataset_or_generator_label_only": round(soft.get("None", 0) / nq, 4),
               "jev_1_14_distribution_present_not_used": round(soft.get("jev-1.14", 0) / nq, 4),
               "jev_1_13_third_party_top_answer_as_label": round(soft.get("jev-1.13-thirdparty", 0) / nq, 4),
               "native_distribution_used": round(soft.get("native", 0) / nq, 4),
               "source_annotators_distribution_used": round(soft.get("source-annotators", 0) / nq, 4),
               "open_jev_stream_used": round((soft.get("openjev-v2", 0) + soft.get("openjev-v2:hard", 0)) / nq, 4)},
           "question_types": dict(mini["qtype"]), "languages": dict(mini["lang"]),
           "sources": pub, "generated_by_own_code": sorted(OWN)}
    return "\n".join(rows), out


# ---------------------------------------------------------------------------------------------- the build
def build(facts: dict) -> dict:
    import torch
    T0 = time.time()
    kept = J(BLOCK / "report.json")
    original = J(S1 / "runs" / "s1" / KEPT / "report.json")
    zero = J(S1 / "runs" / "s1" / "zero" / "report.json")
    summary = J(S1 / "runs" / "s1" / "summary.json")
    runs = {d.name: J(d / "report.json") for d in sorted((S1 / "runs" / "s1").iterdir()) if (d / "report.json").exists()}
    setpub = J(S1 / "runs" / "s1x" / "set-public" / "report.json")
    paired = {"one": J(S1 / "runs" / "s1-paired" / "one_order.json"), "two": J(S1 / "runs" / "s1-paired" / "two_orders.json")}
    prox = {("block", "one"): S1 / "runs" / "di03-j5-s0" / "s1-set-nojev", ("block", "two"): S1 / "runs" / "di03-j5-s0" / "s1-set-nojev-2orders",
            ("untrained", "one"): S0 / "runs" / "di03-j5-s0" / "r10-qfirst", ("untrained", "two"): S0 / "runs" / "di03-j5-s0" / "r10-qfirst-2orders"}
    proxies = {k: J(d / "proxy.json") for k, d in prox.items()}
    statuses = {k: J(d / "status.json") for k, d in prox.items()}
    envs = {k: J(d / "environment.json") for k, d in prox.items()}
    manifest_corpus = J(CORPUS / "manifest.json")
    leak = J(CORPUS / "leak_check.json")
    mini = facts["mini"]
    assert sha256(BLOCK / "output_block.pt") == WEIGHTS_SHA, "the kept block changed on disk"
    ck = torch.load(BLOCK / "output_block.pt", map_location="cpu", weights_only=True)
    n_params = sum(v.numel() for v in ck["state_dict"].values())
    assert n_params == kept["trainable_params"], (n_params, kept["trainable_params"])
    assert summary["best"] == KEPT and ck["model"] == kept["model"] and ck["revision"] == kept["revision"]

    # retrain vs original report
    fk, fo = flatten(kept), flatten(original)
    shared = set(fk) & set(fo)
    differ = sorted(k for k in shared if fk[k] != fo[k])
    num_shared = [k for k in shared if is_num(fk[k]) and is_num(fo[k])]
    retrain_cmp = {"leaves_retrain": len(fk), "leaves_original": len(fo), "shared": len(shared), "only_in_retrain": sorted(set(fk) - set(fo)),
                   "only_in_original": sorted(set(fo) - set(fk)), "different_values": differ,
                   "numeric_leaves_compared": len(num_shared), "numeric_leaves_equal": sum(fk[k] == fo[k] for k in num_shared)}
    assert not differ and retrain_cmp["numeric_leaves_equal"] == len(num_shared), retrain_cmp

    # hygiene assertions
    train_cats = set(mini["categories"])
    for s in ("gate", "sel"):
        leaked = set(facts["splits"][s]["categories"]) & train_cats
        assert not leaked, (s, leaked)
    assert set(facts["splits"]["long"]["categories"]) <= train_cats
    assert leak.get("verdict") == "PASS", leak.get("verdict")
    assert zero["splits"]["gate"]["stock"]["all"] == kept["splits"]["gate"]["stock"]["all"]

    # per-split tables
    split_facts = {"gate": facts["splits"]["gate"], "sel": facts["splits"]["sel"], "long": facts["splits"]["long"], "dev": None}
    tables = {s: task_rows(kept, s, split_facts[s]) for s in ("gate", "sel", "long", "dev")}
    for s in ("gate", "sel", "long", "dev"):
        counted = [r["block"] for r in tables[s] if r["counted"]]
        mac = kept["splits"][s]["final"]["macro"]
        assert len(counted) == mac["categories"], (s, len(counted), mac["categories"])
        assert abs(statistics.mean(counted) - mac["acc"]) < 1e-5, (s, statistics.mean(counted), mac["acc"])
        counted_s = [r["untrained"] for r in tables[s] if r["counted"]]
        assert abs(statistics.mean(counted_s) - kept["splits"][s]["stock"]["macro"]["acc"]) < 1e-5
    gate_groups = groups(tables["gate"]); sel_groups = groups(tables["sel"])
    assert gate_groups["task"]["tasks"] + gate_groups["dataset"]["tasks"] == len(tables["gate"])

    def split_metrics(rep, s):
        sp = rep["splits"][s]
        out = {}
        for who, key in (("untrained", "stock"), ("block", "final")):
            v = sp[key]
            out[who] = {"accuracy_over_tasks": v["macro"]["acc"], "chance_over_tasks": v["macro"]["chance"], "nll_over_tasks": v["macro"]["nll"],
                        "accuracy": v["all"]["acc"], "chance": v["all"]["chance"], "nll": v["all"]["nll"], "brier": v["all"]["brier"], "ece": v["all"]["ece"],
                        "mean_confidence": v["all"]["conf"],
                        "by_type": {k: {"n": x["n"], "acc": x["acc"], "nll": x["nll"], "ece": x["ece"]} for k, x in v["qtype"].items()},
                        "by_n_options": {k: {"n": x["n"], "acc": x["acc"], "ece": x["ece"]} for k, x in v["n_options"].items()},
                        "by_length": {k: {"n": x["n"], "acc": x["acc"], "ece": x["ece"]} for k, x in v["length"].items()},
                        "by_family": {k: {"n": x["n"], "acc": x["acc"]} for k, x in v["family"].items()}}
        z = zero["splits"][s]["final"]            # the untrained readout with a fitted temperature per type (no trained weights)
        out["untrained_with_temperature"] = {"accuracy_over_tasks": z["macro"]["acc"], "nll_over_tasks": z["macro"]["nll"], "accuracy": z["all"]["acc"],
                                             "nll": z["all"]["nll"], "brier": z["all"]["brier"], "ece": z["all"]["ece"], "mean_confidence": z["all"]["conf"],
                                             "by_type": {k: {"n": x["n"], "acc": x["acc"], "nll": x["nll"], "ece": x["ece"]} for k, x in z["qtype"].items()},
                                             "temperatures": zero["temperature"]}
        if "order_agreement" in sp:
            out["order_agreement_two_option_questions"] = {"n": sp["order_agreement"]["final"]["n"], "untrained": sp["order_agreement"]["stock"]["agreement"],
                                                           "block": sp["order_agreement"]["final"]["agreement"]}
        out.update(role=SPLIT_ROLE[s], questions=sp["final"]["all"]["n"], tasks_present=len(sp["categories"]["final"]),
                   tasks_counted=sp["final"]["macro"]["categories"], tasks_counted_rule="tasks with at least 20 questions")
        return out

    gates_computed = {}
    g = kept["splits"]["gate"]; sel = kept["splits"]["sel"]; dev = kept["splits"]["dev"]; lon = kept["splits"]["long"]
    gain_gate = g["final"]["macro"]["acc"] - g["stock"]["macro"]["acc"]
    fam_bad = family_check(kept)
    gates_computed = [
        {"check": "accuracy over unseen tasks (test half), trained minus untrained, at least +1.0 point", "value": f"{signed(100 * gain_gate)} points",
         "pass": 100 * gain_gate >= 1.0, "summary_key": "unseen tasks not below untrained"},
        {"check": "no task family with at least 200 questions (selection half and test half) more than 1 point down",
         "value": "; ".join(f"{b['split']}/{b['family']} {signed(b['points'])} (n {b['n']:,})" for b in fam_bad) or "none down", "pass": not fam_bad,
         "summary_key": "no task family more than 1 point down"},
        {"check": "same answer in both option orders on at least 95% of the two-option questions (selection half)",
         "value": f"{pc(sel['order_agreement']['final']['agreement'])}% (untrained {pc(sel['order_agreement']['stock']['agreement'])}%, n = {sel['order_agreement']['final']['n']:,})",
         "pass": sel["order_agreement"]["final"]["agreement"] >= 0.95, "summary_key": "order agreement >= 95% (original rule)"},
        {"check": "expected calibration error on the test half at most 0.075", "value": f"{g['final']['all']['ece']:.3f} (untrained {g['stock']['all']['ece']:.3f})",
         "pass": g["final"]["all"]["ece"] <= 0.075, "summary_key": "ECE on half 2 <= 0.075"},
        {"check": "long documents: accuracy over tasks not below the untrained readout",
         "value": f"{pc(lon['stock']['macro']['acc'])} → {pc(lon['final']['macro']['acc'])} ({signed(100 * (lon['final']['macro']['acc'] - lon['stock']['macro']['acc']))} points, n = {lon['final']['all']['n']:,})",
         "pass": lon["final"]["macro"]["acc"] >= lon["stock"]["macro"]["acc"], "summary_key": "long material not below untrained"},
    ]
    for c in gates_computed:
        assert c["pass"] == summary["gates"][c["summary_key"]]["pass"], (c, summary["gates"][c["summary_key"]])

    heldout = {"what": "RWKV7-Decision-7.2B-OutputBlock (the kept block of the 2026-11-26 trial) on our own held-out rows, read from the training "
                       "report of the released (retrained) weights. Accuracy = the most probable shown option is a gold option; chance = uniform over "
                       "the shown options; nll = log loss per question; ece = expected calibration error with 15 confidence bins; 'over tasks' = mean "
                       "over task categories with at least 20 questions. One question per request, one option order (as stored), the frozen "
                       "backbone RWKV/RWKV7-G1l-7.2B-20261031 in bfloat16, hidden states cached in float16. 'untrained' = the backbone's own "
                       "option-code logits, no temperature; 'untrained_with_temperature' = the same with a temperature per question type fitted "
                       "on the calibration rows (the trial's untrained reference run); 'block' = with the output block and its temperatures.",
               "backbone": {"repo": kept["model"], "revision": kept["revision"]}, "rendering": {"layout": kept["layout"], "cue": kept["cue"], "opt_rule": kept["opt_rule"]},
               "corpus_splits": {s: {"requests": manifest_corpus["splits"][SPLITS.get(s, s)]["requests"], "questions": manifest_corpus["splits"][SPLITS.get(s, s)]["questions"],
                                     "task_categories": manifest_corpus["splits"][SPLITS.get(s, s)]["task_categories"], "held_out_source_units": manifest_corpus["splits"][SPLITS.get(s, s)].get("units")}
                                 for s in ("heldout_gate", "heldout_sel", "long_eval", "dev_seen", "cal")},
               "evaluated_sample": {"dev": "every third request of dev_seen", "long": "every third request of long_eval", "gate": "all", "sel": "all"},
               "splits": {s: split_metrics(kept, s) for s in ("gate", "sel", "dev", "long")},
               "tasks": {"gate": tables["gate"], "sel": tables["sel"], "long": tables["long"]},
               "groups_by_what_was_held_out": {"note": "a breakdown made after the run from the per-task table; 'task' = a whole task of a procedurally "
                                                       "generated or distilled corpus (or one task of our own generators) was held out, 'dataset' = a whole "
                                                       "underlying dataset of a public mix was held out", "gate": gate_groups, "sel": sel_groups},
               "checks_set_before_the_run": gates_computed,
               "order_agreement_above_untrained_proposed_later_not_counted": summary["gates"]["order agreement above untrained (proposed rule)"],
               "family_check_detail": fam_bad,
               "selection_record": {"kept": kept["selection"], "shrink": kept["shrink"], "stock_buckets": kept["stock_buckets"], "temperature": kept["temperature"],
                                    "rule": "the variant with the highest combined score on the development and selection rows (0.607 × macro chance-corrected "
                                            "accuracy on the development rows + 0.494 × the same on the selection half); fixed before the run; the test half "
                                            "was read afterwards for every variant"},
               "retrain_vs_original": {**retrain_cmp, "original_weights_sha256": ORIGINAL_WEIGHTS_SHA, "released_weights_sha256": WEIGHTS_SHA},
               "leak_check": {"verdict": leak.get("verdict"), "similar_names_across_the_boundary": leak.get("similar_names") or leak.get("similar") or None}}

    # trial variants
    def variant(name, rep, exploratory=False):
        a = rep.get("args", {})
        v = {"run": name, "size": "untrained reference" if name == "zero" else SIZE.get(name.split("-")[0], "?"), "exploratory": exploratory,
             "trained_parameters": rep.get("trainable_params", 0), "seed": a.get("seed", 0), "train_share": a.get("train_share"),
             "train_questions": rep.get("train_questions", 0), "train_drop_families": a.get("train_drop_families") or "",
             "jev_soft_labels_used_as_targets": None if name == "zero" else not a.get("drop_soft_sources"),
             "second_order_share_two_option": a.get("pair_share_2opt"), "second_order_share_other": a.get("pair_share"),
             "tapped_final_layers": [int(x) for x in a["final_taps"].split(",")] if a.get("final_taps") else (None if name == "zero" else ck["taps"]),
             "lr": a.get("lr"), "steps": rep.get("steps"),
             "accuracy_over_tasks": {s: {"untrained": rep["splits"][s]["stock"]["macro"]["acc"], "block": rep["splits"][s]["final"]["macro"]["acc"]} for s in ("gate", "sel", "dev", "long")},
             "gate_ece": rep["splits"]["gate"]["final"]["all"]["ece"], "shrink": rep.get("shrink"), "stock_buckets": rep.get("stock_buckets"),
             "selection_score": rep["composite"]["dev+sel"]["final"]}
        if name != "zero":
            v["gate_groups"] = groups(task_rows(rep, "gate", facts["splits"]["gate"]))
        return v
    variants = [variant(n, r) for n, r in runs.items()] + [variant("set-public", setpub, exploratory=True)]
    trained = [v for v in variants if v["run"] != "zero" and not v["exploratory"]]
    assert len(trained) == 18, len(trained)
    kept_v = next(v for v in trained if v["run"] == KEPT)
    assert kept_v["selection_score"] == max(v["selection_score"] for v in trained)
    higher_gate = sorted([v for v in trained if v["accuracy_over_tasks"]["gate"]["block"] > kept_v["accuracy_over_tasks"]["gate"]["block"]],
                         key=lambda v: -v["accuracy_over_tasks"]["gate"]["block"])
    gate_stock = kept_v["accuracy_over_tasks"]["gate"]["untrained"]
    for v in variants:
        assert abs(v["accuracy_over_tasks"]["gate"]["untrained"] - gate_stock) < 1e-12

    def gate_gain(name):
        v = next(x for x in variants if x["run"] == name)
        return 100 * (v["accuracy_over_tasks"]["gate"]["block"] - v["accuracy_over_tasks"]["gate"]["untrained"])

    def gate_acc(name):
        return 100 * next(x for x in variants if x["run"] == name)["accuracy_over_tasks"]["gate"]["block"]
    sizes = [{"size": SIZE[p], "trained_parameters": next(x for x in variants if x["run"] == f"{p}-s0")["trained_parameters"],
              "gain_seed0": gate_gain(f"{p}-s0"), "gain_seed1": gate_gain(f"{p}-s1")} for p in ("fold", "final", "set")]
    for s in sizes:
        s["seed_gap"] = abs(s["gain_seed0"] - s["gain_seed1"])
    lc = {"25%": gate_gain("set-share25"), "50%": gate_gain("set-share50"), "100%": gate_gain("set-s0")}
    comparisons = [
        {"what": "Jev 1.14 soft labels as targets: used / not used (large block)", "runs": ["set-s0", KEPT], "labels": ["used", "not used"]},
        {"what": "Jev 1.14 soft labels as targets: used / not used (medium block)", "runs": ["final-s0", "final-nojev"], "labels": ["used", "not used"]},
        {"what": "share of questions also shown in the second option order (medium block): 0% / 25% / 100%", "runs": ["final-nopair", "final-s0", "final-pair100"], "labels": ["0%", "25%", "100%"]},
        {"what": "layers tapped at the cue (medium block): top layer / 3 layers / 6 layers", "runs": ["final-taps1", "final-taps3", "final-s0"], "labels": ["1", "3", "6"]},
    ]
    for c in comparisons:
        c["gate_accuracy_over_tasks"] = [gate_acc(r) for r in c["runs"]]
        c["range_points"] = max(c["gate_accuracy_over_tasks"]) - min(c["gate_accuracy_over_tasks"])
    var_max = max(comparisons, key=lambda c: c["range_points"])
    seed_max = max(sizes, key=lambda s: s["seed_gap"])
    trial = {"what": "Every training of the 2026-11-26 trial (S1): 18 trained variants on the same cached features of the same training sample, the "
                     "untrained reference (zero) and one exploratory block (set-public: trained without the distilled and procedural corpora). "
                     "Run-name prefixes: fold = small block, final = medium, set = large. 'selection_score' is the combined development + "
                     "selection score the kept variant was chosen by (0.607 × macro chance-corrected accuracy on the development rows + 0.494 × "
                     "the same on the selection half); it is a selection rule of this trial, not a leaderboard score. All variants except the "
                     "*-nojev ones used the soft labels distilled from TypeSafe Jev 1.14 via its public API as targets where present.",
             "kept": KEPT, "kept_by": "highest selection_score among the 18 trained variants",
             "variants_higher_than_the_kept_block_on_the_test_half": [{"run": v["run"], "gate_accuracy_over_tasks": v["accuracy_over_tasks"]["gate"]["block"]} for v in higher_gate],
             "sizes_gain_on_test_half_points": sizes, "learning_curve_large_block_gain_on_test_half_points": lc, "comparisons": comparisons,
             "seed_spread_selection_score": summary["seed_spread"], "variants": variants}

    # reasoning sample
    bench_names = list(proxies[("block", "one")]["benchmarks"])
    for k in ("one", "two"):
        pa = paired[k]
        assert pa["proxy_a"] == round(proxies[("untrained", k)]["reasoning_proxy"], 2) and pa["proxy_b"] == round(proxies[("block", k)]["reasoning_proxy"], 2), (k, pa)
        assert pa["rows"] == proxies[("block", k)]["rows"] == proxies[("untrained", k)]["rows"]
    mini_colls = {collection(s) for s in mini["sources"]}
    for b, c in TRAIN_SPLIT_OF.items():
        assert c in mini_colls, c
    for b, s in LOOKALIKE.items():
        assert s in mini["sources"], s
    assert "alisawuffles/WANLI" in mini_colls and "stanfordnlp/snli" in mini_colls
    r_rows = []
    for b in bench_names:
        pb = proxies[("block", "one")]["benchmarks"][b]
        row = {"benchmark": b, "catalog_id": pb["catalog_id"], "rows": pb["rows"], "cases": pb["completed_cases"], "metric": pb["metric"], "chance": pb["chance"],
               "official_train_split_in_training": b in TRAIN_SPLIT_OF, "own_generated_tasks_of_this_type_in_training": b in LOOKALIKE}
        for k in ("one", "two"):
            row[k + "_order" if k == "one" else "two_orders"] = {
                "untrained": {"value": proxies[("untrained", k)]["benchmarks"][b]["value"], "skill": proxies[("untrained", k)]["benchmarks"][b]["skill"]},
                "block": {"value": proxies[("block", k)]["benchmarks"][b]["value"], "skill": proxies[("block", k)]["benchmarks"][b]["skill"]},
                "difference_skill_x100": round(paired[k]["benchmarks"][b]["b"] - paired[k]["benchmarks"][b]["a"], 1), "ci95_of_difference": paired[k]["benchmarks"][b]["ci95"]}
        r_rows.append(row)
    reasoning = {"what": f"A {paired['one']['rows']:,}-request sample of the public Decision Index 0.3 suite: its ten reasoning benchmarks, about 200 requests "
                         "each, answered by the frozen backbone with the output block (original trained weights of the trial, sha256 "
                         f"{ORIGINAL_WEIGHTS_SHA}) and without it (the untrained reference runs of 2026-11-26), scored with the kit's metrics. skill = "
                         "max(0, (value − chance) / (1 − chance)); mean skill = 100 × mean of the ten skills. Differences and intervals from 300 paired "
                         "resamples of the rows within each benchmark (same draw for both runs). This is a sample, not the Decision Index; no Index "
                         "score is claimed and none is estimated here.",
                 "rows": paired["one"]["rows"],
                 "mean_skill": {"one_order": {"untrained": paired["one"]["proxy_a"], "block": paired["one"]["proxy_b"], "difference": paired["one"]["difference"],
                                              "ci95": paired["one"]["ci95"], "share_of_resamples_block_above_untrained": paired["one"]["share_of_resamples_b_above_a"]},
                                "two_orders": {"untrained": paired["two"]["proxy_a"], "block": paired["two"]["proxy_b"], "difference": paired["two"]["difference"],
                                               "ci95": paired["two"]["ci95"], "share_of_resamples_block_above_untrained": paired["two"]["share_of_resamples_b_above_a"]}},
                 "resamples": paired["one"]["resamples"], "benchmarks": r_rows,
                 "not_zero_shot": {"official_train_splits_in_training": TRAIN_SPLIT_OF, "own_generated_tasks_of_the_same_type": LOOKALIKE,
                                   "other_nli_datasets_in_training_not_anli": ["alisawuffles/WANLI", "stanfordnlp/snli"]},
                 "runs": {f"{who}_{k}": {"completed": statuses[(who, k)]["time"], "elapsed_seconds": statuses[(who, k)]["elapsed_seconds"], "answered": statuses[(who, k)]["completed"],
                                        "orders": envs[(who, k)]["engine_options"].get("orders", "given") if isinstance(envs[(who, k)].get("engine_options"), dict) else None,
                                        "runtime": envs[(who, k)].get("runtime")} for (who, k) in prox}}

    # serving check (fin.log line 4)
    serve_line = next(l for l in open(S1 / "logs" / "fin.log", encoding="utf-8") if l.startswith("serve vs train: "))
    serve = json.loads(serve_line[len("serve vs train: "):])
    serving = {"what": "The serving path (text rendering -> frozen backbone -> block -> probabilities, as rwkv7_output_block.py does it) against the cached "
                       "training features on 600 questions of the test half, on the A100 the trial ran on, 2026-11-26, with the ORIGINAL trained weights "
                       f"(sha256 {ORIGINAL_WEIGHTS_SHA}) and the 2026-11-26 scorer. Hidden states are cached in float16, so a probability difference "
                       "around 1e-3 is expected.", **serve}

    # readout.json
    a = kept["args"]
    public_args = {k: a.get(k) for k in ("mode", "d", "depth", "dropout", "tap_mix", "code_emb", "epochs", "bs", "lr", "wd", "warmup", "kl_weight", "ordinal_weight",
                                          "smoothing", "drop_soft_sources", "train_share", "pair_share", "pair_share_2opt", "consistency", "avg_last", "seed")}
    readout = {"format": "rwkv7-output-block-readout-v1", "repo": REPO,
               "model": kept["model"], "revision": kept["revision"], "layout": kept["layout"], "cue": kept["cue"], "opt_rule": kept["opt_rule"],
               "temperature": kept["temperature"], "shrink": kept["shrink"], "stock_buckets": kept["stock_buckets"],
               "temperature_note": "T(n) = exp(a + b ln n) for a question with n options, clipped to [0.05, 20]; form 'identity' = no temperature "
                                   "(rejected on the check half of the calibration rows)",
               "block": {"file": "output_block.pt", "sha256": WEIGHTS_SHA, "bytes": (BLOCK / "output_block.pt").stat().st_size, "trained_parameters": n_params,
                         "config": ck["head"], "taps": ck["taps"], "opt_taps": ck["opt_taps"], "n_layers": ck["n_layers"]},
               "training": {"steps": kept["steps"], "train_questions": kept["train_questions"], "train_requests": mini["requests"], "settings": public_args,
                            "selection": kept["selection"], "history": kept["history"],
                            "selection_score_definition": "0.607 × macro chance-corrected accuracy on the development rows + 0.494 × the same on the selection "
                                                          "half; the trial's selection rule, not a leaderboard score"},
               "shrink_macro_nll_on_sel": kept["shrink_macro_nll_on_sel"], "bucket_nll_on_sel": kept["bucket_nll_on_sel"],
               "from_report_sha256": sha256(BLOCK / "report.json")}

    # ------------------------------------------------------------------ write the folder
    keep_checks = PREP / "validation" / "release_checks.json"
    shutil.rmtree(REL, ignore_errors=True)
    (REL / "validation").mkdir(parents=True)
    shutil.copyfile(BLOCK / "output_block.pt", REL / "output_block.pt")
    json.dump(readout, open(REL / "readout.json", "w"), indent=1, ensure_ascii=False)
    for m in MODULES:
        dst = REL / "src" / m
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(P / "src" / m, dst)
    shutil.copyfile(P / "scripts" / "release" / "rwkv7_output_block.py", REL / "rwkv7_output_block.py")
    (REL / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    shutil.copyfile(P / "release" / "RWKV7-Decision-2.9B" / "LICENSE", REL / "LICENSE")
    pct = lambda k: 100 * mini["soft_source"].get(k, 0) / mini["questions"]
    (REL / "NOTICE").write_text(NOTICE.format(params=n_params, revision=kept["revision"], pct_jev13=f"{pct('jev-1.13-thirdparty'):.1f}"), encoding="utf-8")
    lic_table, sources_pub = data_sources(mini)
    for name, obj in (("heldout_results.json", heldout), ("trial_variants.json", trial), ("reasoning_sample.json", reasoning),
                      ("serving_check.json", serving), ("data_sources.json", sources_pub)):
        json.dump(obj, open(REL / "validation" / name, "w"), indent=1, ensure_ascii=False)

    # ------------------------------------------------------------------ the card
    gf, gs, gz = g["final"], g["stock"], zero["splits"]["gate"]["final"]
    F = {"PARAMS": f"{n_params:,}", "PARAMS_M": f"{n_params / 1e6:.1f}", "PARAM_SHARE": f"{100 * n_params / BACKBONE_PARAMS:.1f}%",
         "SHA256": WEIGHTS_SHA, "ORIGINAL_SHA": ORIGINAL_WEIGHTS_SHA, "BYTES_MB": f"{readout['block']['bytes'] / 1e6:.0f}",
         "REVISION": kept["revision"], "REVISION_SHORT": kept["revision"][:8],
         "GATE_TASKS": str(gf["macro"]["categories"]), "GATE_N": f"{gf['all']['n']:,}", "GATE_UNITS": str(manifest_corpus["splits"]["heldout_gate"].get("units")),
         "GATE_STOCK": pc(gs["macro"]["acc"]), "GATE_FINAL": pc(gf["macro"]["acc"]), "GATE_GAIN": f"{100 * gain_gate:.1f}",
         "GATE_NLL_STOCK": f"{gs['all']['nll']:.3f}", "GATE_NLL_TEMP": f"{gz['all']['nll']:.3f}", "GATE_NLL_FINAL": f"{gf['all']['nll']:.3f}",
         "GATE_ECE_STOCK": f"{gs['all']['ece']:.3f}", "GATE_ECE_TEMP": f"{gz['all']['ece']:.3f}", "GATE_ECE_FINAL": f"{gf['all']['ece']:.3f}",
         "GATE_ECE_CHOICE": f"{gf['qtype']['choice']['ece']:.3f}", "GATE_ECE_NOUL": f"{gf['qtype']['noul']['ece']:.3f}", "GATE_ECE_SCORE": f"{gf['qtype']['score']['ece']:.3f}",
         "GATE_ECE_SCORE_TEMP": f"{gz['qtype']['score']['ece']:.3f}",
         "LONG_TASKS": str(lon["final"]["macro"]["categories"]), "LONG_N": f"{lon['final']['all']['n']:,}", "LONG_PRESENT": str(len(lon["categories"]["final"])),
         "LONG_UNCOUNTED": str(len(lon["categories"]["final"]) - lon["final"]["macro"]["categories"]),
         "LONG_STOCK": pc(lon["stock"]["macro"]["acc"]), "LONG_FINAL": pc(lon["final"]["macro"]["acc"]), "LONG_GAIN": f"{100 * (lon['final']['macro']['acc'] - lon['stock']['macro']['acc']):.1f}",
         "R_N": f"{paired['one']['rows']:,}", "R1_A": f"{paired['one']['proxy_a']:.1f}", "R1_B": f"{paired['one']['proxy_b']:.1f}", "R1_DIFF": signed(paired["one"]["difference"]),
         "R1_CI": f"{signed(paired['one']['ci95'][0])} to {signed(paired['one']['ci95'][1])}",
         "R2_A": f"{paired['two']['proxy_a']:.1f}", "R2_B": f"{paired['two']['proxy_b']:.1f}", "R2_DIFF": signed(paired["two"]["difference"]),
         "R2_CI": f"{signed(paired['two']['ci95'][0])} to {signed(paired['two']['ci95'][1])}",
         "N_TRAINED": str(len(trained)),
         "BETTER_ON_GATE": (" and ".join(f"`{v['run']}` ({pc(v['accuracy_over_tasks']['gate']['block'])}%)" for v in higher_gate)
                            + f" {'is' if len(higher_gate) == 1 else 'are'} marginally higher there than the kept block ({pc(gf['macro']['acc'])}%)") if higher_gate
                           else "no variant is higher there than the kept block",
         "SEL_AGREE_STOCK": pc(sel["order_agreement"]["stock"]["agreement"]), "SEL_AGREE_FINAL": pc(sel["order_agreement"]["final"]["agreement"]),
         "SEL_AGREE_N": f"{sel['order_agreement']['final']['n']:,}",
         "LC25": f"{lc['25%']:.1f}", "LC50": f"{lc['50%']:.1f}", "LC100": f"{lc['100%']:.1f}",
         "VAR_MAX": f"{var_max['range_points']:.1f}", "VAR_MAX_WHAT": var_max["what"].split(":")[0].split(" (")[0],
         "VAR_SEED_SIZE": seed_max["size"], "VAR_SEED_GAP": f"{seed_max['seed_gap']:.1f}",
         "SETPUB_Q": f"{setpub['train_questions']:,}", "SETPUB_GAIN": f"{gate_gain('set-public'):.1f}",
         "RETRAIN_EQUAL": f"{retrain_cmp['numeric_leaves_equal']:,}",
         "SERVE_N": f"{serve['questions']:,}", "SERVE_AGREE": pc(serve["argmax_agreement"]), "SERVE_MEAN_DP": f"{serve['mean_abs_dp']:.4f}", "SERVE_MAX_DP": f"{serve['max_abs_dp']:.3f}",
         "TAPS": ", ".join(str(t) for t in ck["taps"]), "OPT_TAPS": " and ".join(str(t) for t in ck["opt_taps"]), "DEPTH": str(ck["head"]["depth"]), "D": str(ck["head"]["d"]),
         "TEMPS": "; ".join(f"{QTYPE_NAME[k]}: " + ("none (T = 1; a temperature did not help on the check half)" if v["form"] == "identity" else f"T = {2.718281828459045 ** v['a']:.3f}")
                            for k, v in kept["temperature"].items()),
         "PEAK_GB": "49.7",
         "TRAIN_Q": f"{kept['train_questions']:,}", "TRAIN_REQ": f"{mini['requests']:,}", "TRAIN_CATS": f"{len(mini['categories']):,}",
         "EPOCHS": f"{a['epochs']:g}", "STEPS": f"{kept['steps']:,}", "BS": str(a["bs"]), "LR": f"{a['lr']:g}", "WD": f"{a['wd']:g}", "WARMUP": f"{100 * a['warmup']:.0f}%",
         "DROPOUT": f"{a['dropout']:g}", "SMOOTHING": f"{a['smoothing']:g}", "ORDINAL": f"{a['ordinal_weight']:g}", "CONSISTENCY": f"{a['consistency']:g}",
         "PAIR2": f"{100 * a['pair_share_2opt']:.0f}%", "PAIR": f"{100 * a['pair_share']:.0f}%", "SEED": str(a["seed"]), "KL": f"{a['kl_weight']:g}", "DROP": a["drop_soft_sources"],
         "STEP_KEPT": f"{kept['selection']['best_single']['step']:,}", "EVAL_EVERY": str(kept["history"][0]["step"]), "AVG_LAST": str(a["avg_last"]),
         "TRAIN_TOKENS_M": "55.4", "TOK_S": "4,772",
         "PCT_GOLD": f"{pct('None'):.1f}", "PCT_JEV14": f"{pct('jev-1.14'):.1f}", "PCT_JEV13": f"{pct('jev-1.13-thirdparty'):.1f}", "PCT_NATIVE": f"{pct('native'):.1f}",
         "PCT_ANNOT": f"{pct('source-annotators'):.1f}", "PCT_OPENJEV": f"{pct('openjev-v2') + pct('openjev-v2:hard'):.1f}",
         "TABLE_LICENCES": lic_table}
    assert kept["history"][0]["step"] * len(kept["history"]) >= kept["steps"] - kept["history"][0]["step"]
    # module drift
    old_src = OLD_CODE / "src"
    changed = [m for m in MODULES if not (old_src / m).exists() or sha256(old_src / m) != sha256(P / "src" / m)]
    F["MODULES_CHANGED"] = str(len(changed)); F["MODULES_TOTAL"] = str(len(MODULES))

    # tables
    def tbl(header, rows):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---:" if h.endswith(")") or h in ("n", "Δ", "chance", "untrained", "block", "trained parameters", "seed 0", "seed 1", "questions", "rows", "tasks") else "---" for h in header) + "|"]
                         + ["| " + " | ".join(r) + " |" for r in rows])
    sp_rows = []
    for s, label, chosen in (("gate", "Test half: unseen tasks and sources", "no — read after everything was chosen"),
                             ("sel", "Selection half: unseen tasks and sources", "yes: checkpoint, which variant, shrinkage"),
                             ("dev", "Development rows: new rows of seen tasks", "yes: checkpoint selection"),
                             ("long", "Long documents (held-out documents of seen task types)", "no")):
        v = kept["splits"][s]
        tc = f"{v['final']['macro']['categories']}" + (f" of {len(v['categories']['final'])} present" if v["final"]["macro"]["categories"] != len(v["categories"]["final"]) else "")
        sp_rows.append([label, chosen, tc, f"{v['final']['all']['n']:,}", pc(v["stock"]["macro"]["acc"]), f"**{pc(v['final']['macro']['acc'])}**", pts(v["stock"]["macro"]["acc"], v["final"]["macro"]["acc"])])
    F["TABLE_SPLITS"] = tbl(["Rows", "used to choose anything?", "tasks counted (≥ 20 questions)", "questions", "untrained", "block", "Δ"], sp_rows)
    br = []
    for k in ("choice", "noul", "score"):
        br.append([f"type: {QTYPE_NAME[k]}", f"{gf['qtype'][k]['n']:,}", pc(gs["qtype"][k]["acc"]), pc(gf["qtype"][k]["acc"]), pts(gs["qtype"][k]["acc"], gf["qtype"][k]["acc"]),
                   f"{gs['qtype'][k]['ece']:.3f} → {gf['qtype'][k]['ece']:.3f}"])
    for k in ("2", "3-5", "6-10", "11-26", "27-255"):
        if k in gf["n_options"]:
            br.append([f"options: {k.replace('-', '–')}", f"{gf['n_options'][k]['n']:,}", pc(gs["n_options"][k]["acc"]), pc(gf["n_options"][k]["acc"]), pts(gs["n_options"][k]["acc"], gf["n_options"][k]["acc"]), ""])
    for k in ("<1K", "1-4K", "4-16K", ">=16K"):
        if k in gf["length"]:
            br.append([f"length: {k.replace('-', '–').replace('>=', '≥ ')} tokens", f"{gf['length'][k]['n']:,}", pc(gs["length"][k]["acc"]), pc(gf["length"][k]["acc"]), pts(gs["length"][k]["acc"], gf["length"][k]["acc"]), ""])
    F["TABLE_BREAKDOWN"] = tbl(["Test half, by", "n", "untrained", "block", "Δ", "ECE untrained → block"], br)
    gr = []
    for kind, label in (("task", "a whole task held out (procedural / distilled corpora, one own generator task)"), ("dataset", "a whole dataset of a public mix held out")):
        x = gate_groups[kind]
        gr.append([label, str(x["tasks"]), f"{x['questions']:,}", pc(x["untrained"]), f"**{pc(x['block'])}**", signed(x["gain_points"]), f"{x['up']} / {x['down']} / {x['flat']}"])
    F["TABLE_GROUPS"] = tbl(["Held out as", "tasks", "questions", "untrained", "block", "Δ", "tasks up / down / flat"], gr)
    F["TABLE_GATE_TASKS"] = tbl(["Task", "n", "chance", "untrained", "block", "Δ", "held out as", "source", "licence"],
                                [[f"`{r['task']}`" + (" ‡" if r["scored_against_jev_1_13"] else ""), str(r["n"]), pc(r["chance"], 0) + "%", pc(r["untrained"]), pc(r["block"]), pts(r["untrained"], r["block"]),
                                  r["held_out_as"], r["source"], r["licence"]] for r in tables["gate"]])
    F["TABLE_LONG_TASKS"] = tbl(["Task", "n", "chance", "untrained", "block", "Δ", "source", "licence"],
                                [[f"`{r['task']}`", str(r["n"]), pc(r["chance"], 0) + "%", pc(r["untrained"]), pc(r["block"]), pts(r["untrained"], r["block"]), r["source"], r["licence"]]
                                 for r in tables["long"] if r["counted"]])
    rr = []
    for r in r_rows:
        o, t = r["one_order"], r["two_orders"]
        rr.append([r["benchmark"] + (" †" if r["official_train_split_in_training"] else ""), str(r["rows"]), r["metric"], f"{r['chance']:.3f}",
                   f"{100 * o['untrained']['skill']:.1f} → {100 * o['block']['skill']:.1f} [{signed(o['ci95_of_difference'][0])}, {signed(o['ci95_of_difference'][1])}]",
                   f"{100 * t['untrained']['skill']:.1f} → {100 * t['block']['skill']:.1f} [{signed(t['ci95_of_difference'][0])}, {signed(t['ci95_of_difference'][1])}]"])
    rr.append(["**mean skill**", f"{paired['one']['rows']:,}", "", "", f"**{F['R1_A']} → {F['R1_B']}** [{signed(paired['one']['ci95'][0])}, {signed(paired['one']['ci95'][1])}]",
               f"**{F['R2_A']} → {F['R2_B']}** [{signed(paired['two']['ci95'][0])}, {signed(paired['two']['ci95'][1])}]"])
    F["TABLE_REASONING"] = tbl(["Benchmark", "rows", "metric", "chance", "one option order: untrained → block [95% interval of Δ]", "two option orders: untrained → block [95% interval of Δ]"], rr)
    F["TABLE_CHECKS"] = tbl(["Check set before the run", "result", "passed?"], [[c["check"], c["value"], "✅ yes" if c["pass"] else "❌ **no**"] for c in gates_computed])
    F["TABLE_SIZES"] = tbl(["Block", "trained parameters", "seed 0", "seed 1"],
                           [[s["size"] + (" (**this release**: seed 0, trained without Jev soft labels, see below)" if s["size"] == "large" else ""), f"{s['trained_parameters']:,}",
                             signed(s["gain_seed0"]), signed(s["gain_seed1"])] for s in sizes])
    F["TABLE_VARIANTS"] = tbl(["Comparison", "runs", "test half (accuracy over tasks)"],
                              [[c["what"], ", ".join(f"`{r}`" for r in c["runs"]), " / ".join(f"{x:.2f}" for x in c["gate_accuracy_over_tasks"])] for c in comparisons])
    card = TEMPLATE.read_text(encoding="utf-8")
    for k, v in F.items():
        card = card.replace("⟨" + k + "⟩", v)
    left = sorted(set(re.findall(r"⟨[A-Za-z_0-9]+⟩", card)))
    (REL / "README.md").write_text(card, encoding="utf-8")

    # ------------------------------------------------------------------ checks of a previous build, then the manifest
    files = {}
    for p in sorted(REL.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[str(p.relative_to(REL))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    checks_state = {"present": False, "hashes_match_this_build": False, "passed": False}
    if keep_checks.exists():
        chk = J(keep_checks)
        rec = chk.get("hashes", {})
        same = all(files.get(k, {}).get("sha256") == v for k, v in rec.items())
        checks_state = {"present": True, "hashes_match_this_build": same, "passed": bool(chk.get("passed")), "missing_or_changed": sorted(k for k, v in rec.items() if files.get(k, {}).get("sha256") != v)}
        if same:
            shutil.copyfile(keep_checks, REL / "validation" / "release_checks.json")
            files["validation/release_checks.json"] = {"sha256": sha256(keep_checks), "bytes": keep_checks.stat().st_size}
    manifest = {"format": "rwkv7-output-block-manifest-v1", "repo": REPO, "created_unix": int(time.time()),
                "block": {"file": "output_block.pt", "sha256": files["output_block.pt"]["sha256"], "bytes": files["output_block.pt"]["bytes"], "trained_parameters": n_params},
                "backbone": {"repo": kept["model"], "revision": kept["revision"], "included": False},
                "scorer_modules": {m: {"sha256": files["src/" + m]["sha256"], "identical_to_project_copy": sha256(P / "src" / m) == files["src/" + m]["sha256"],
                                       "identical_to_2026_11_26_evaluated_copy": m not in changed} for m in MODULES},
                "readme_placeholder": bool(left), "release_checks": checks_state, "files": files}
    assert files["output_block.pt"]["sha256"] == WEIGHTS_SHA
    json.dump(manifest, open(REL / "manifest.json", "w"), indent=1, ensure_ascii=False)
    junk = [str(p.relative_to(REL)) for p in REL.rglob("*") if p.name in ("__pycache__", ".DS_Store") or p.suffix == ".pyc" or p.name.startswith("._")]
    assert not junk, junk
    return {"release": str(REL), "files": len(files), "bytes": sum(f["bytes"] for f in files.values()), "placeholders_left": left, "modules_changed_since_trial": changed,
            "retrain_vs_original": {k: retrain_cmp[k] for k in ("shared", "different_values", "numeric_leaves_equal")}, "higher_on_gate": [v["run"] for v in higher_gate],
            "groups_gate": {k: (v["tasks"], round(100 * v["untrained"], 1), round(100 * v["block"], 1), v["up"], v["down"], v["flat"]) for k, v in gate_groups.items()},
            "variation": (var_max["what"], round(var_max["range_points"], 2), seed_max["size"], round(seed_max["seed_gap"], 2)), "checks": checks_state,
            "family_fail": fam_bad, "seconds": round(time.time() - T0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts-only", action="store_true", help="print the corpus facts and stop")
    ap.add_argument("--rescan", action="store_true", help="read the corpus files again instead of the cached facts")
    a = ap.parse_args()
    facts = corpus_facts(a.rescan)
    if a.facts_only:
        facts_only(facts)
        raise SystemExit(0)
    print(json.dumps(build(facts), ensure_ascii=False, indent=1))
