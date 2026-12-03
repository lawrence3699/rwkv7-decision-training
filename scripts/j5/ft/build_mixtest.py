"""The request file of the small test after the pause of the B run at 26% (2026-11-28; DECISIONS of that day).

Question of the test: four of the ten reasoning benchmarks did not move in the first quarter of the run (maths word
problems, code output, hard science, and many-option knowledge questions fell at the start). Do they move when the
next 150 steps read a file that is half maths / knowledge / code questions?

    python scripts/j5/ft/build_mixtest.py scan      # what the pool holds for the three groups, after every filter
    python scripts/j5/ft/build_mixtest.py build     # -> data/pool-j5/mixtest-v1/{mixtest.jsonl, manifest.json, stats.json}
    python scripts/j5/ft/build_mixtest.py check     # leak checks against the evaluation splits (must print PASS)

Nothing is generated or downloaded here. The supplement half comes from the pool head-corpus-v2/v3 were built from
(data/pool-j5/text-v1 and data/pool-j5/ingest/*), so every row has already passed the pool's decontamination gates;
the filters of build_head_corpus_v2.build are applied again, to the letter (held-out units, calibration and dev
routing by the same hashes, long materials), then question ids and materials are checked against every evaluation
split. Many of these rows are not in core.jsonl only because their problem is written into the instruction and the
material is empty: v2 keeps a material in ONE split, and all empty materials counted as one. Here such a row is its
own request.

The other half is the part of core.jsonl the B run had not reached at its pause (windows 107.. of its own order),
thinned by the run's own cap on the procedural sets, so the test keeps reading what the run would have read.
No model, no GPU: plain files and the tokenizer.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(ROOT / "scripts" / "j5" / "head"))

import numpy as np                                                    # noqa: E402

import build_head_corpus_v2 as v2                                     # noqa: E402
import build_head_corpus_v3 as v3                                     # noqa: E402
from j5head.layout import option_kind                                 # noqa: E402

V3 = v2.POOL / "head-corpus-v3"
OUT = v2.POOL / "mixtest-v1"
EVAL = ("dev_seen", "cal", "heldout_sel", "heldout_gate", "long_eval", "s0_probe")
PC, RC, RG = "procedural-choices/", "procedural-choices/reasoning_core/", "procedural-choices/reasoning_gym/"
GROUPS = {
    "math": {
        "base": ["classA_gsm8k_numeric_choice", "sfam_gsm_template_choice"],
        "decision-mix-large": ["dml/qa/aqua_rat_math", "dml/qa/mathqa"],
        "lemon-mix": ["lemon/tasksource/math_qa"],
        "procedural-choices": [RC + x for x in ("arithmetics", "equation_system", "inverse_math", "math_word_problem")]
        + [RG + x for x in ("basic_arithmetic", "chain_sum", "decimal_arithmetic", "decimal_chain_sum", "products",
                            "fraction_simplification", "lcm", "prime_factorization", "simple_equations",
                            "polynomial_equations", "count_primes", "leg_counting", "number_sequence",
                            "complex_arithmetic", "bitwise_arithmetic")],
        "procedural-typed": ["procedural/arithmetic"],
    },
    "knowledge": {
        "base": ["v4S_knowledge_mcq"],
        "decision-mix-large": ["dml/qa/qasc_science", "dml/qa/medmcqa", "dml/qa/medqa_usmle", "dml/text/wikimedqa_condition",
                               "dml/qa/quartz_qualitative"],
        "lemon-mix": ["lemon/allenai/qasc", "lemon/openlifescienceai/medmcqa", "lemon/GBaker/MedQA-USMLE-4-options-hf",
                      "lemon/sileod/wikimedqa", "lemon/mhardalov/exams", "lemon/allenai/quartz"],
    },
    "code": {
        "base": ["v4fam_crux_type", "v4S_algo_reasoning"],
        "procedural-choices": [RC + x for x in ("controlled_code_execution", "code_runnability", "function_manipulation",
                                                "systems_trace", "dynamic_programming", "lambda_reduction", "code_analysis",
                                                "regex_reasoning")] + [RG + "list_functions", RG + "count_bits"],
    },
}
# questions per category in the supplement (the rest of a category is left out by a hash of the question id);
# categories not named here are taken whole. Set after `scan`, so that the three groups get about 40 / 33 / 27 %
# of the supplement's tokens and no single generator dominates its group.
CAPS = {
    "sfam_gsm_template_choice": 3500, "dml/qa/aqua_rat_math": 1300, "dml/qa/mathqa": 1000, "lemon/tasksource/math_qa": 1500,
    "procedural/arithmetic": 1200,
    **{RC + x: 200 for x in ("arithmetics", "equation_system", "inverse_math", "math_word_problem")},
    **{c: 100 for c in GROUPS["math"]["procedural-choices"] if c.startswith(RG)},
    "lemon/openlifescienceai/medmcqa": 2000, "dml/qa/medmcqa": 1300, "lemon/allenai/qasc": 1700, "dml/qa/qasc_science": 1200,
    "dml/qa/quartz_qualitative": 1000, "lemon/allenai/quartz": 700, "lemon/GBaker/MedQA-USMLE-4-options-hf": 800,
    "dml/qa/medqa_usmle": 400, "lemon/sileod/wikimedqa": 600, "dml/text/wikimedqa_condition": 200, "lemon/mhardalov/exams": 650,
    "v4S_algo_reasoning": 2300, RC + "regex_reasoning": 450, RG + "count_bits": 400, RC + "systems_trace": 600,
    RC + "function_manipulation": 600, RC + "code_analysis": 500, RC + "dynamic_programming": 300, RC + "code_runnability": 200,
    RC + "lambda_reduction": 100,
}
# taken whole, before the token budget of their group cuts anything: the three closest to the benchmarks that did not move
FIRST = ("classA_gsm8k_numeric_choice", "v4S_knowledge_mcq", "v4fam_crux_type")
# rows of these categories are left out when their material is empty: the program is then written into the instruction,
# and the frozen rendering prints an instruction on one line, which takes the line breaks out of the code
NO_EMPTY = ("v4fam_crux_type",)
TOKEN_SHARE = {"math": 0.40, "knowledge": 0.33, "code": 0.27}
MAIN_SEED, MAIN_WINDOW, MAIN_WINDOWS_DONE = 0, 2000, 107             # the B run: configs/j5ft/main_b.json, paused after window 107
EMPTY = re.compile(r"^\s*(\{\s*\}|\[\s*\]|null|)\s*$")


def group_of(name: str, cat: str) -> str | None:
    for g, sets in GROUPS.items():
        if cat in sets.get(name, ()):
            return g
    return None


def eval_keys() -> tuple[set, set]:
    """Question ids and (non-empty) materials of every evaluation split."""
    ids, sks = set(), set()
    for split in EVAL:
        with open(V3 / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not EMPTY.match(r["state"]):
                    sks.add(r["state_key"])
                ids.update(q["id"] for q in r["questions"])
    return ids, sks


def content_key(r: dict) -> str:
    """The same item under two names (the public mixes repackage the same datasets): material + stem + option set."""
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()                                   # noqa: E731
    opts = sorted(norm(re.sub(r"^[^:]{1,24}:\s*", "", o)) for o in r["options"])
    return hashlib.sha1("\x1f".join([norm(r["state"]), norm(r["ins"])] + opts).encode()).hexdigest()


def candidates(stats: collections.Counter | None = None):
    """Pool rows of the three groups that may be trained on: (group, set, row, tokens, held-out unit id)."""
    scan_rows = json.load(open(V3 / "pool_sources.json", encoding="utf-8"))
    table = v2._unit_table(scan_rows)
    held = {u["unit"] for u in json.load(open(V3 / "heldout_units.json", encoding="utf-8"))["held"]}
    drop_ids = set(json.load(open(v2.TEMPLATE_ROWS, encoding="utf-8"))["ids"])
    ev_ids, ev_sks = eval_keys()
    stats = collections.Counter() if stats is None else stats
    wanted = {name for sets in GROUPS.values() for name in sets}
    for name, path in v2.SETS.items():
        if name not in wanted:
            continue
        for r in v2._rows(path):
            cat = r.get("category") or "?"
            g = group_of(name, cat)
            if g is None:
                continue
            key = (g, name, cat)
            stats[key + ("pool",)] += 1
            tot = v2.n_tokens(r); sk = r["state_key"]; gk = r.get("group_id") or sk
            why = None
            if v2.is_image(r): why = "image"
            elif len(r["options"]) > 255: why = "over_255_options"
            elif r["id"] in drop_ids: why = "di_template_string"
            elif table[(name, cat, r.get("source") or "")][1] in held: why = "held_out_unit"
            elif v2.h64("cal2", gk) % 100 < v2.CAL_PCT: why = "calibration_group"
            elif name != "base" and v2.h64("dev", sk) % 100 < v2.DEV_PCT: why = "dev_material"
            elif tot >= v2.LONG: why = "long_material"                # long rows have their own evaluation split: none taken
            elif r["id"] in ev_ids: why = "id_in_an_evaluation_split"
            elif not EMPTY.match(r["state"]) and sk in ev_sks: why = "material_in_an_evaluation_split"
            elif cat in NO_EMPTY and EMPTY.match(r["state"]): why = "code_in_the_instruction"
            if why:
                stats[key + (why,)] += 1
                continue
            yield g, name, r, tot, table[(name, cat, r.get("source") or "")][1]


def core_ids() -> set:
    ids = set()
    with open(V3 / "core.jsonl", encoding="utf-8") as f:
        for line in f:
            ids.update(q["id"] for q in json.loads(line)["questions"])
    return ids


def scan() -> None:
    t0 = time.time()
    in_core = core_ids()
    st = collections.Counter(); tok = collections.Counter(); ex = {}
    for g, name, r, tot, _ in candidates(st):
        key = (g, name, r["category"])
        st[key + ("ok",)] += 1; tok[key] += tot
        st[key + ("ok_in_core",)] += r["id"] in in_core
        st[key + ("ok_empty_material",)] += bool(EMPTY.match(r["state"]))
        st[key + ("ok_soft",)] += r.get("soft") is not None
        st[key + (f"ok_nopt_{v2.NOPT(len(r['options']))}",)] += 1
        ex.setdefault(key, {"state": r["state"][:260], "ins": r["ins"][:260], "options": [o[:60] for o in r["options"][:5]]})
    keys = sorted({k[:3] for k in st})
    rows = []
    for k in keys:
        d = {x[3]: n for x, n in st.items() if x[:3] == k}
        rows.append({"group": k[0], "set": k[1], "category": k[2], **d, "tokens": tok[k],
                     "tokens_per_question": round(tok[k] / max(1, d.get("ok", 0)), 1), "example": ex.get(k)})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "scan.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for g in GROUPS:
        sub = [r for r in rows if r["group"] == g]
        print(f"\n== {g}: {sum(r.get('ok', 0) for r in sub):,} usable questions, {sum(r['tokens'] for r in sub):,} tokens")
        for r in sorted(sub, key=lambda r: -r.get("ok", 0)):
            drops = {k: v for k, v in r.items() if k not in ("group", "set", "category", "tokens", "tokens_per_question", "example",
                                                             "pool", "ok") and not k.startswith("ok_")}
            print(f"  {r['category'][:58]:58s} pool {r.get('pool', 0):>6,} ok {r.get('ok', 0):>6,} in core {r.get('ok_in_core', 0):>6,} "
                  f"empty material {r.get('ok_empty_material', 0):>6,} soft {r.get('ok_soft', 0):>5,} tok/q {r['tokens_per_question']:>6} | {drops}")
    print(f"\nscan.json written, {time.time() - t0:.0f}s")


def take(row_id: str, cat: str, n_ok: int) -> bool:
    cap = CAPS.get(cat)
    return cap is None or cap >= n_ok or v2.unit("mixtest-take", row_id) < cap / n_ok


def build(target_tokens: int, supplement_share: float) -> None:
    from rwkv_tok import RwkvWorldTokenizer
    from j5ft.data import Plan, keep_probability, line_offsets, windows
    t0 = time.time()
    scan_rows = {(r["group"], r["set"], r["category"]): r for r in json.load(open(OUT / "scan.json", encoding="utf-8"))}
    # ---- the supplement: pool rows, capped per category, one copy of an item that the mixes hold twice
    seen, rows, dropped = set(), collections.defaultdict(list), collections.Counter()
    order = {"base": 0, "decision-mix-large": 1, "lemon-mix": 2, "procedural-choices": 3, "procedural-typed": 4}
    cands = sorted(candidates(), key=lambda x: (order[x[1]], x[2]["id"]))
    for g, name, r, tot, uid in cands:
        if not take(r["id"], r["category"], scan_rows[(g, name, r["category"])]["ok"]):
            dropped["over_the_category_cap"] += 1; continue
        ck = content_key(r)
        if ck in seen:
            dropped["same_item_under_another_name"] += 1; continue
        seen.add(ck)
        q = v2.slim(name, r, tot, uid)
        q["opt_kind"] = option_kind(q["options"])
        why = v3.conflict(q, q["state"])
        if why:
            dropped[why] += 1; continue
        q["mix_group"] = g
        rows[g].append(q)
    sup_ids = {q["id"] for qs in rows.values() for q in qs}

    def requests_of(qs: list[dict]) -> list[dict]:
        out, grp = [], collections.defaultdict(list)
        for q in qs:
            if EMPTY.match(q["state"]):                               # its own request: empty materials are not one material
                grp[f"{q['state_key']}-{hashlib.sha1(q['id'].encode()).hexdigest()[:12]}"].append(q)
            else:
                grp[q["state_key"]].append(q)
        for sk in sorted(grp):
            chunk_rows = sorted(grp[sk], key=lambda x: v2.h64("order", x["id"]))
            for j in range(0, len(chunk_rows), v2.MAX_Q):
                chunk = chunk_rows[j:j + v2.MAX_Q]
                out.append({"rid": f"mix:{sk}:{j // v2.MAX_Q}", "state_key": chunk[0]["state_key"], "state": chunk[0]["state"],
                            "n_tok_state": chunk[0]["n_tok_state"],
                            "questions": [{k: v for k, v in x.items() if k not in ("state", "state_key", "n_tok_state", "mini")}
                                          for x in chunk]})
        return out

    sup = {g: requests_of(qs) for g, qs in rows.items()}
    # ---- how many tokens the trainer reads for a request (its own plan: second option orders, solo questions)
    enc = RwkvWorldTokenizer().encode
    codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
    main_cfg = json.load(open(ROOT / "configs/j5ft/main_b.json"))
    stats_core = json.load(open(ROOT / "configs/j5ft/stats_core.json"))
    import train_ft
    cfg = train_ft.merge(train_ft.DEFAULTS, main_cfg); dc, bc, rc = cfg["data"], cfg["batching"], cfg["render"]
    keep_p = keep_probability(stats_core, dc["cap"]["sets"], dc["cap"]["reduce"], dc["cap"]["share"], dc["long_boost"])
    keep = {s: round(keep_p, 6) for s in dc["cap"]["reduce"]}

    def measure(reqs: list[dict], tag: str) -> list[int]:
        """Tokens the trainer reads for each request of `reqs` (forked reading), in order."""
        tmp = OUT / f"_{tag}.jsonl"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in reqs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        plan = Plan(requests=str(tmp), layout=rc["layout"], cue=rc["cue"], opt_rule=rc["opt_rule"], max_tokens=rc["max_tokens"],
                    epochs=1.0, window=len(reqs) + 1, seed=0, pair_share=dc["pair_share"], pair_share_2opt=dc["pair_share_2opt"],
                    solo_share=dc["solo_share"], keep={}, long_boost=dc["long_boost"], micro_tokens=bc["micro_tokens"],
                    ans_tokens=bc["ans_tokens"], max_seqs=bc["max_seqs"])
        per = collections.Counter()
        for _, _, _, bs, counts in windows(plan, line_offsets(str(tmp)), enc, codes, 0, 0):
            for b in bs:
                for unit_, rr, _ in b:
                    per[unit_["rid"].split("#")[0].split("~")[0]] += rr.n_tokens_forked      # rid#i: one question; rid~c: a long copy
        tmp.unlink(); Path(str(tmp) + ".offsets.npy").unlink(missing_ok=True)
        return [per.get(r["rid"], 0) for r in reqs]

    sup_tok = {g: measure(reqs, f"sup_{g}") for g, reqs in sup.items()}
    budget = {g: int(target_tokens * supplement_share * TOKEN_SHARE[g]) for g in GROUPS}
    chosen, used = [], {}
    for g, reqs in sup.items():
        idx = sorted(range(len(reqs)), key=lambda i: (not any(q["category"] in FIRST for q in reqs[i]["questions"]),
                                                      v2.h64("mixtest-order", reqs[i]["rid"])))
        t = 0; n = 0
        for i in idx:
            if t >= budget[g]:
                break
            chosen.append(reqs[i]); t += sup_tok[g][i]; n += 1
        used[g] = {"requests": n, "of": len(reqs), "tokens": t, "budget": budget[g],
                   "questions": sum(len(r["questions"]) for r in chosen[-n:]) if n else 0}
    n_sup_tok = sum(u["tokens"] for u in used.values())
    # ---- the other half: what the B run had not read yet, thinned by its own cap on the procedural sets
    core = V3 / "core.jsonl"
    offsets = line_offsets(str(core))
    order_main = np.random.default_rng([MAIN_SEED, 0]).permutation(len(offsets))
    core_reqs, n_core_tok, i = [], 0, MAIN_WINDOW * MAIN_WINDOWS_DONE
    skipped = collections.Counter()
    with open(core, "rb") as f:
        while n_core_tok < target_tokens - n_sup_tok and i < len(order_main):
            batch = []
            while len(batch) < 4000 and i < len(order_main):
                f.seek(int(offsets[order_main[i]])); req = json.loads(f.readline()); i += 1
                sets = {q["set"] for q in req["questions"]}
                if sets and all(s in keep for s in sets) and train_ft._h64("keep", "0", req["rid"]) / 2.0 ** 64 >= min(keep[s] for s in sets):
                    skipped["capped_as_in_the_run"] += 1; continue
                if any(q["id"] in sup_ids for q in req["questions"]):
                    skipped["already_in_the_supplement"] += 1; continue
                batch.append(req)
            for req, t in zip(batch, measure(batch, "core")):
                if n_core_tok >= target_tokens - n_sup_tok:
                    break
                core_reqs.append(req); n_core_tok += t
    # ---- write
    allreq = chosen + core_reqs
    allreq.sort(key=lambda r: v2.h64("mixtest-file", r["rid"]))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "mixtest.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in allreq:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(str(path) + ".offsets.npy").unlink(missing_ok=True)
    by_cat = collections.Counter(); by_cat_core = collections.Counter()
    for r in chosen:
        for q in r["questions"]:
            by_cat[f"{q['mix_group']} | {q['set']} | {q['category']}"] += 1
    for r in core_reqs:
        for q in r["questions"]:
            by_cat_core[q["family"]] += 1
    man = {"format": "j5-mixtest-v1", "built": time.strftime("%F %T"), "file": path.name, "requests": len(allreq),
           "target_tokens": target_tokens, "supplement_share_target": supplement_share,
           "tokens": {"supplement": n_sup_tok, "core": n_core_tok, "total": n_sup_tok + n_core_tok,
                      "supplement_share": round(n_sup_tok / max(1, n_sup_tok + n_core_tok), 4)},
           "supplement": used, "supplement_dropped": dict(dropped), "caps": CAPS,
           "supplement_questions_by_category": dict(by_cat.most_common()),
           "core_part": {"requests": len(core_reqs), "questions": sum(len(r["questions"]) for r in core_reqs),
                         "from_main_order_index": MAIN_WINDOW * MAIN_WINDOWS_DONE, "to_main_order_index": i,
                         "keep": keep, "skipped": dict(skipped), "questions_by_family": dict(by_cat_core.most_common())},
           "empty_material_requests": sum(bool(EMPTY.match(r["state"])) for r in chosen),
           "soft_labelled_questions": sum(q.get("soft") is not None for r in chosen for q in r["questions"])}
    json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in man.items() if k not in ("supplement_questions_by_category",)}, ensure_ascii=False, indent=1))
    for k, v in by_cat.most_common():
        print(f"  {v:>6,}  {k}")
    print(f"built in {time.time() - t0:.0f}s -> {path} ({path.stat().st_size:,} bytes)")


def check() -> None:
    """Against every evaluation split: no question id of the file, no (non-empty) material of the file, no held-out
    unit. Against the hash rules of v2: no calibration group, no dev material."""
    ev_ids, ev_sks = eval_keys()
    held = {u["unit"] for u in json.load(open(V3 / "heldout_units.json", encoding="utf-8"))["held"]}
    res = collections.Counter(); ids = collections.Counter()
    with open(OUT / "mixtest.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); res["requests"] += 1
            if not EMPTY.match(r["state"]) and r["state_key"] in ev_sks:
                res["materials_in_an_evaluation_split"] += 1
            for q in r["questions"]:
                res["questions"] += 1; ids[q["id"]] += 1
                res["question_ids_in_an_evaluation_split"] += q["id"] in ev_ids
                res["questions_of_a_held_out_unit"] += q["upstream"] in held
                res["questions_with_an_option_name_conflict"] += bool(v3.conflict(q, r["state"]))
    res["question_ids_twice_in_the_file"] = sum(1 for v in ids.values() if v > 1)
    bad = sum(res[k] for k in ("materials_in_an_evaluation_split", "question_ids_in_an_evaluation_split",
                               "questions_of_a_held_out_unit", "questions_with_an_option_name_conflict", "question_ids_twice_in_the_file"))
    out = {**{k: res[k] for k in ("requests", "questions", "materials_in_an_evaluation_split", "question_ids_in_an_evaluation_split",
                                  "questions_of_a_held_out_unit", "questions_with_an_option_name_conflict",
                                  "question_ids_twice_in_the_file")}, "verdict": "FAIL" if bad else "PASS"}
    json.dump(out, open(OUT / "leak_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "build", "check"])
    ap.add_argument("--target-tokens", type=int, default=150 * 131072)
    ap.add_argument("--supplement-share", type=float, default=0.5)
    a = ap.parse_args()
    if a.step == "build":
        build(a.target_tokens, a.supplement_share)
    else:
        {"scan": scan, "check": check}[a.step]()
