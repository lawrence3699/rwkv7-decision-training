"""ft-corpus-v4: the training file of the second full fine-tune of RWKV7-G1l 2.9B (2026-11-29; DECISIONS of that day).

    python scripts/j5/ft/build_corpus_v4.py index     # one pass over the pool: every row that may be trained on
    python scripts/j5/ft/build_corpus_v4.py plan      # the thinning that meets the budget and the limits (no file written)
    python scripts/j5/ft/build_corpus_v4.py build     # -> data/pool-j5/ft-corpus-v4/{core.jsonl, manifest.json}
    python scripts/j5/ft/build_corpus_v4.py stats     # what the trainer really reads (its own sampler and rendering)
    python scripts/j5/ft/build_corpus_v4.py check     # leak checks against the evaluation splits (must print PASS)

What is new against head-corpus-v3 (whose evaluation splits stay as they are: dev_seen, cal, heldout_sel,
heldout_gate, long_eval, s0_probe; every reading of the first run therefore stays comparable):

  smaller      about 2.6e8 rendered tokens instead of 4.7e8 (`TARGET_TOKENS`): the per-category caps of v2 are scaled
               down by one factor, the additions below come on top
  empty        a question whose material is empty is its own request. v2 kept a material in ONE split and all empty
               materials counted as one: no such question reached core (37,103 were left out), and the ones in
               dev_seen / heldout_sel are bundled eight unrelated questions to a request
  additions    data/pool-j5/ingest-v4/*: eight official training sets (scripts/j5/ingest_official_v4.py) and two
               program generators (gen_home_command.py, gen_long_read.py). Each row passed the pool's own gates there;
               here a row is also dropped when one of its texts (a sentence, a question, a product title) occurs in
               an evaluation split under any rendering, or when the pool already holds the same text
  yes / no     questions with two options true / false (`noul`) are thinned until they make up at most `NOUL_MAX` of
               the rendered tokens; the ones with a teacher distribution are kept twice as often
  hard labels  code-output questions without a teacher distribution and many-option calculation questions
               (`hard_compute`) are thinned to `HC_MAX` of the rendered tokens; `v4fam_crux_type` is left out
               (the mix test of 2026-11-28: CRUXEval 58 -> 46 right of 200 after 150 steps on such rows)

Rendered tokens are first ESTIMATED from the stored token counts (`estimate`, calibrated in `stats` against the
trainer's own rendering) so that the thinning can be solved without tokenising a billion tokens; `stats` then counts
the file with the trainer's sampler, and those are the numbers that go into the manifest.
"""
from __future__ import annotations
import argparse, array, collections, hashlib, json, math, re, shutil, sys, time, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "src", ROOT / "scripts" / "j5", ROOT / "scripts" / "j5" / "head", ROOT / "scripts" / "j5" / "ft"):
    sys.path.insert(0, str(p))

import numpy as np                                                    # noqa: E402

import build_head_corpus_v2 as v2                                     # noqa: E402
import build_head_corpus_v3 as v3                                     # noqa: E402
from j5head.layout import AUTO_SHORT_MAX, option_kind                 # noqa: E402

V3 = v2.POOL / "head-corpus-v3"
NEW = v2.POOL / "ingest-v4"
OUT = v2.POOL / "ft-corpus-v4"
EVAL = ("dev_seen", "cal", "heldout_sel", "heldout_gate", "long_eval", "s0_probe")
OLD_SETS = dict(v2.SETS)                                              # base + the five ingests of 2026-11-20
NEW_SETS = {d.name: d / "train.jsonl" for d in sorted(NEW.iterdir()) if (d / "train.jsonl").exists() and not d.name.startswith("_")} \
    if NEW.exists() else {}
SETS = {**OLD_SETS, **NEW_SETS}
NEW_FAMILY = {"arc-train": "knowledge", "medmcqa-train": "knowledge", "metamath-choice": "knowledge", "winogrande-rest": "language",
              "mabsa-train": "language", "goemotions-groups": "language", "esci-more": "retrieval", "apibank-train": "tools",
              "gen-home-command": "tools", "gen-long-read": "long"}
MAX_Q = {"gen-home-command": 20}                                      # questions per request (default v2.MAX_Q = 8): a home case is
                                                                      # answered as one request of ~18 questions, as it is served
TARGET_TOKENS = 262_000_000
NOUL_MAX, HC_MAX = 0.190, 0.009                                       # solved for; the limits are 20% and 1%
CAPS = dict(v2.CAPS["core"])                                          # rows per task category before the common scale factor
LONG_KEEP = 0.30                                                      # v2's share of the long stratum (old pool)
# rows a category keeps whatever the common scale factor says (base pool only):
#   official training sets of leaderboard benchmarks (the v4 "class A" ingesters): the data closest to the scored skills
#   our own generator families written for those skills
FLOOR_OFFICIAL, FLOOR_FAMILY = 8000, 4000
# the user's list of 2026-11-29 names two sets to be used in full; their older halves sit in the base pool
KEEP_FULL = {("base", "v4A_winogrande_fill"), ("base", "v4A_retrieval_shopping")}
_OFFICIAL = re.compile(r"^(v4A_|classA_|v4_classA_)")
_FAMILY = re.compile(r"^(sfam_|v4S_|v4fam_)")


def floor_of(name: str, cat: str) -> int:
    if name != "base":
        return 0
    return FLOOR_OFFICIAL if _OFFICIAL.match(cat) else FLOOR_FAMILY if _FAMILY.match(cat) else 0
# share of each new set that is used (by material); 1.0 = everything that passed its gates
NEW_KEEP = {"arc-train": 1.0, "medmcqa-train": 1.0, "metamath-choice": 0.75, "winogrande-rest": 1.0, "mabsa-train": 1.0,
            "goemotions-groups": 1.0, "esci-more": 1.0, "apibank-train": 1.0, "gen-home-command": 0.9, "gen-long-read": 1.0}
REMOVED = {("base", "v4fam_crux_type"): "code_output_hard_label"}
PC = "procedural-choices/"
CODE_CATS = {PC + "reasoning_core/" + x for x in ("controlled_code_execution", "code_runnability", "function_manipulation", "systems_trace",
                                                  "dynamic_programming", "lambda_reduction", "code_analysis", "regex_reasoning")} \
    | {PC + "reasoning_gym/list_functions", PC + "reasoning_gym/count_bits"}
COMPUTE_CATS = {"classA_gsm8k_numeric_choice", "sfam_gsm_template_choice", "procedural/arithmetic", "v4S_algo_reasoning"}
HC_OPTIONS = 8                                                        # "many options" from here on
# pool categories that hold the same upstream texts as a new set: a new row is dropped when the pool has its text
OVERLAP = {("base", "v4S_knowledge_mcq"), ("lemon-mix", "lemon/openlifescienceai/medmcqa"), ("decision-mix-large", "dml/qa/medmcqa"),
           ("base", "classA_gsm8k_numeric_choice"), ("lemon-mix", "lemon/google-research-datasets/go_emotions"),
           ("decision-mix-large", "dml/text/go_emotions"), ("base", "v4A_winogrande_fill"),
           ("lemon-mix", "lemon/tasksource/math_qa"), ("base", "v4A_scienceqa_text")}
# not ("base", "v4A_retrieval_shopping"): a new ESCI row is another judgement (another listing) of a query the pool may
# hold already; the adapter left out the judgements the pool has, by their official example ids
# sets whose upstream repeats a problem word for word (MetaMathQA: 3,758 problems, 8,245 rows): one question per problem.
# Two questions on one problem in one request would show the answer as the value both option lists share.
ONE_PER_MATERIAL = {"metamath-choice"}
EMPTY = re.compile(r"^\s*(\{\s*\}|\[\s*\]|null|\"\"|)\s*$")
_NEAR = re.compile(r"[\W_]+")
QT = {"choice": 0, "noul": 1, "score": 2}
SOFT = {None: 0, "jev-1.14": 1, "jev-1.13-thirdparty": 2}             # anything else with a distribution: 3


def h64(*parts: str) -> int:
    return v2.h64(*parts)


def near(s: str) -> str:
    return _NEAR.sub("", unicodedata.normalize("NFKC", s).casefold())


def _leaves(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from _leaves(v)


def text_units(state: str, ins: str) -> tuple[list[int], int | None]:
    """(hashes of the texts of the material: its string leaves when it is JSON, else the whole material; hash of the
    instruction when it is long enough to be content rather than a template). Rendering-independent."""
    obj = None
    if state[:1] in "{[":
        try:
            obj = json.loads(state)
        except ValueError:
            obj = None
    out = []
    for s in (_leaves(obj) if obj is not None else [state]):
        n = near(s)
        if len(n) >= 24:
            out.append(h64("unit", n))
    n = near(ins)
    return out, (h64("unit", n) if len(n) >= 40 else None)


def eval_keys() -> tuple[set, set, set]:
    """Question ids, (non-empty) materials and texts of every evaluation split. A text that occurs in 5 or more
    evaluation requests is a template string (an instruction pool, a field value), not content: left out."""
    ids, sks, cnt = set(), set(), collections.Counter()
    for split in EVAL:
        with open(V3 / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not EMPTY.match(r["state"]):
                    sks.add(r["state_key"])
                seen = set()
                for q in r["questions"]:
                    ids.add(q["id"])
                    leaves, ins = text_units(r["state"], q["ins"])
                    seen.update(leaves)
                    if ins is not None:
                        seen.add(ins)
                cnt.update(seen)
    return ids, sks, {u for u, c in cnt.items() if c < 5}


def hard_compute(name: str, cat: str, n_opt: int, has_soft: bool) -> bool:
    if has_soft:
        return False
    if cat in CODE_CATS:
        return True
    return n_opt >= HC_OPTIONS and (name == "procedural-choices" or cat in COMPUTE_CATS)


# ------------------------------------------------------------------------------------------------------------- index
FIELDS = (("set", "b"), ("cat", "i"), ("sk", "Q"), ("empty", "b"), ("state_tok", "i"), ("ins_tok", "i"), ("opts_tok", "i"),
          ("n_opt", "h"), ("qtype", "b"), ("soft", "b"), ("u_mat", "f"), ("u_q", "f"), ("offset", "q"), ("hc", "b"), ("long", "b"),
          ("group", "Q"))


def index() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    scan_rows = json.load(open(V3 / "pool_sources.json", encoding="utf-8"))
    table = v2._unit_table(scan_rows)
    held = {u["unit"] for u in json.load(open(V3 / "heldout_units.json", encoding="utf-8"))["held"]}
    drop_ids = set(json.load(open(v2.TEMPLATE_ROWS, encoding="utf-8"))["ids"])
    ev_ids, ev_sks, ev_units = eval_keys()
    print(f"evaluation splits: {len(ev_ids):,} question ids, {len(ev_sks):,} materials, {len(ev_units):,} texts  [{time.time() - t0:.0f}s]", flush=True)
    cols = {k: array.array(t) for k, t in FIELDS}
    cats, cat_i = [], {}
    drops = collections.Counter()
    pool_units: set[int] = set()
    names = list(SETS)

    def add(si, name, cat, r, sk64, empty, off, tot):
        key = (name, cat)
        if key not in cat_i:
            cat_i[key] = len(cats); cats.append(key)
        nt = r["n_tok"]["rwkv"]
        soft = 0 if r.get("soft") is None else SOFT.get(r.get("soft_source") or "?", 3)
        gk = r.get("group_id") or r["state_key"]
        vals = (si, cat_i[key], sk64, empty, int(nt["state"]), int(nt["ins"]), int(sum(nt["opts"])), len(r["options"]), QT[r["qtype"]], soft,
                h64("v4-mat", str(sk64)) / 2.0 ** 64, h64("v4-q", r["id"]) / 2.0 ** 64, off,
                hard_compute(name, cat, len(r["options"]), soft > 0), int(nt["state"]) >= v2.LONG, h64("v4-group", gk))
        for (k, _), v in zip(FIELDS, vals):
            cols[k].append(v)

    for si, name in enumerate(names):
        path, new = SETS[name], name in NEW_SETS
        pending = []                                                  # new sets: decided after the set's own templates are known
        unit_rows, ins_rows = collections.Counter(), collections.Counter()
        with open(path, "rb") as f:
            while True:
                off = f.tell()
                line = f.readline()
                if not line:
                    break
                r = json.loads(line)
                cat = r.get("category") or "?"
                key = (name, cat)
                tot = v2.n_tokens(r); sk = r["state_key"]; gk = r.get("group_id") or sk
                empty = bool(EMPTY.match(r["state"]))
                why = None
                if key in REMOVED: why = "removed:" + REMOVED[key]
                elif v2.is_image(r): why = "image"
                elif tot > v2.MAX_TOK: why = "over_32768_tokens"
                elif len(r["options"]) > 255: why = "over_255_options"
                elif r["id"] in ev_ids: why = "id_in_an_evaluation_split"
                elif not empty and sk in ev_sks: why = "material_in_an_evaluation_split"
                elif not new:
                    if r["id"] in drop_ids: why = "di_template_string"
                    elif table[(name, cat, r.get("source") or "")][1] in held: why = "held_out_unit"
                    elif h64("cal2", gk) % 100 < v2.CAL_PCT: why = "calibration_group"
                    elif name != "base" and h64("dev", sk) % 100 < v2.DEV_PCT: why = "dev_material"
                    elif tot >= v2.LONG and h64("long-eval", gk) % 100 < v2.LONG_EVAL_PCT: why = "long_eval_slice"
                if why is None:
                    q = {"qtype": r["qtype"], "options": r["options"], "ins": r["ins"], "opt_kind": option_kind(r["options"])}
                    c = v3.conflict(q, r["state"])
                    if c: why = "option_letters:" + c
                if why:
                    drops[(name, why)] += 1
                    continue
                sk64 = h64("empty", r["id"]) if empty else int(sk[:16], 16)
                if not new:
                    if key in OVERLAP:
                        leaves, ins = text_units(r["state"], r["ins"])
                        pool_units.update(leaves)
                        if ins is not None:
                            pool_units.add(ins)
                    add(si, name, cat, r, sk64, empty, off, tot)
                else:
                    leaves, ins = text_units(r["state"], r["ins"])
                    for u in set(leaves):
                        unit_rows[u] += 1
                    if ins is not None:
                        ins_rows[ins] += 1
                    pending.append((cat, {k: r[k] for k in ("id", "n_tok", "options", "qtype", "soft", "soft_source", "group_id", "state_key")},
                                    sk64, empty, off, tot, leaves, ins))
        if new:
            # an instruction carried by 40 or more rows of the set comes from the set's instruction pool: a template,
            # not content. Texts of the material are always content (a product title may sit in many rows).
            once = set()
            for cat, r, sk64, empty, off, tot, leaves, ins in sorted(pending, key=lambda x: h64("first", x[1]["id"])) if name in ONE_PER_MATERIAL else pending:
                us = list(leaves) + ([ins] if ins is not None and ins_rows[ins] < 40 else [])
                if name in ONE_PER_MATERIAL and sk64 in once:
                    drops[(name, "same_problem_again_in_the_set")] += 1
                    continue
                once.add(sk64)
                if any(u in ev_units for u in us):
                    drops[(name, "text_in_an_evaluation_split")] += 1
                elif any(u in pool_units for u in us):
                    drops[(name, "same_text_already_in_the_pool")] += 1
                else:
                    add(si, name, cat, r, sk64, empty, off, tot)
        print(f"{name:22s} indexed  [{time.time() - t0:.0f}s]  rows so far {len(cols['set']):,}", flush=True)
    np.savez(OUT / "_index.npz", **{k: np.frombuffer(cols[k], dtype=np.dtype(t)) for k, t in FIELDS})
    json.dump({"sets": names, "cats": cats, "drops": [[a, b, n] for (a, b), n in sorted(drops.items())], "built": time.strftime("%F %T")},
              open(OUT / "_index.json", "w", encoding="utf-8"), ensure_ascii=False)
    by = collections.defaultdict(dict)
    for (a, b), n in drops.items():
        by[a][b] = n
    for a in names:
        print(f"  dropped from {a}: {by.get(a, {})}")
    print(f"index: {len(cols['set']):,} candidate rows in {time.time() - t0:.0f}s")


def load_index():
    z = np.load(OUT / "_index.npz")
    meta = json.load(open(OUT / "_index.json", encoding="utf-8"))
    return {k: z[k] for k, _ in FIELDS}, meta


# ----------------------------------------------------------------------------------------------------------- estimate
# tokens of the frozen rendering around the stored counts (fitted to the trainer's rendering in `stats`)
PRE_BASE, PRE_PER_Q, TWICE_EXTRA, BLOCK_BASE, BLOCK_PER_OPT = 42.0, 5.0, 19.0, 15.0, 2.0
PAIR_SHARE, SOLO_SHARE = 0.25, 0.2
SOLO_MAX_TOKENS, SOLO_MAX_QUESTIONS = 2048, 8                         # configs/j5ft/v4_*.json: longer or larger requests are read once


def estimate(ix: dict, keep: np.ndarray, max_q: np.ndarray, corr: float = 1.0) -> dict:
    """Rendered tokens the trainer reads for the kept rows, attributed to the questions: {"q_tok" per kept row,
    "requests", "total"}. A material's rows form one request (split when it has more than max_q questions)."""
    idx = np.flatnonzero(keep)
    sk = ix["sk"][idx]
    order = np.argsort(sk, kind="stable")
    idx, sk = idx[order], sk[order]
    first = np.r_[True, sk[1:] != sk[:-1]]
    gid = np.cumsum(first) - 1
    n_g = int(gid[-1]) + 1 if len(gid) else 0
    n_q = np.bincount(gid, minlength=n_g).astype(np.float64)
    st = ix["state_tok"][idx][first].astype(np.float64)
    empty = ix["empty"][idx][first].astype(bool)
    twice = (~empty) & (st <= AUTO_SHORT_MAX)
    mq = max_q[ix["set"][idx][first]].astype(np.float64)
    chunks = np.ceil(n_q / mq)
    ins = ix["ins_tok"][idx].astype(np.float64); opts = ix["opts_tok"][idx].astype(np.float64); n_opt = ix["n_opt"][idx].astype(np.float64)
    qt = ix["qtype"][idx]
    block = ins + opts + BLOCK_PER_OPT * n_opt + BLOCK_BASE
    second = np.where(qt == 2, 0.0, np.where(n_opt == 2, 1.0, PAIR_SHARE)) * block
    qlist = np.bincount(gid, weights=ins + PRE_PER_Q, minlength=n_g)
    mat = st * np.where(twice, 2.0, 1.0) + np.where(twice, TWICE_EXTRA, 0.0) + PRE_BASE
    # read together: one preamble per chunk; read one question per request (solo_share of the multi-question requests): one per question
    pre_joint = chunks * mat + qlist
    pre_solo = n_q * mat + qlist
    multi = (n_q > 1) & (st <= SOLO_MAX_TOKENS) & (n_q / chunks <= SOLO_MAX_QUESTIONS)
    pre = np.where(multi, (1 - SOLO_SHARE) * pre_joint + SOLO_SHARE * pre_solo, pre_joint)
    q_tok = (block + second + (pre / n_q)[gid]) * corr
    out = np.empty(len(idx)); out[:] = q_tok
    back = np.empty(len(ix["sk"])); back[:] = 0.0
    back[idx] = out
    return {"q_tok": back, "requests": int(chunks.sum()), "materials": n_g, "total": float(out.sum())}


def thin(ix: dict, meta: dict, scale: float, k_noul: float, k_hc: float) -> np.ndarray:
    names = meta["sets"]
    old = np.array([n in OLD_SETS for n in names])[ix["set"]]
    n_cat = len(meta["cats"])
    short = ~ix["long"].astype(bool)
    n_short = np.bincount(ix["cat"][short], minlength=n_cat).astype(np.float64)
    cap = np.array([CAPS.get(a, 0) for a, _ in meta["cats"]], dtype=np.float64)
    keep_all = np.array([tuple(c) in {tuple(x) for x in v2.KEEP_ALL} | KEEP_FULL for c in meta["cats"]])
    floor = np.array([floor_of(a, b) for a, b in meta["cats"]], dtype=np.float64)
    p_cat = np.where(keep_all, 1.0, np.minimum(1.0, np.maximum(scale * cap, floor) / np.maximum(1.0, n_short)))
    p_new = np.array([NEW_KEEP.get(n, 1.0) for n in names])
    p = np.where(old, np.where(short, p_cat[ix["cat"]], LONG_KEEP), p_new[ix["set"]])
    keep = ix["u_mat"] < p
    noul_old = (ix["qtype"] == 1) & old
    keep &= ~(noul_old & (ix["soft"] == 0) & (ix["u_q"] >= k_noul))
    keep &= ~(noul_old & (ix["soft"] > 0) & (ix["u_q"] >= min(1.0, 2.0 * k_noul)))
    keep &= ~(ix["hc"].astype(bool) & (ix["u_q"] >= k_hc))
    return keep


def solve(ix: dict, meta: dict, corr: float = 1.0, verbose: bool = True):
    max_q = np.array([MAX_Q.get(n, v2.MAX_Q) for n in meta["sets"]])
    scale, k_noul, k_hc = 0.6, 0.5, 0.2
    for it in range(14):
        keep = thin(ix, meta, scale, k_noul, k_hc)
        e = estimate(ix, keep, max_q, corr)
        tot = e["total"]
        noul = float(e["q_tok"][keep & (ix["qtype"] == 1)].sum()) / tot
        hc = float(e["q_tok"][keep & ix["hc"].astype(bool)].sum()) / tot
        if verbose:
            print(f"  iteration {it}: scale {scale:.4f} noul keep {k_noul:.4f} hard-compute keep {k_hc:.4f} -> {tot / 1e6:.1f}M tokens, "
                  f"yes/no {100 * noul:.2f}%, hard compute {100 * hc:.2f}%", flush=True)
        if abs(tot - TARGET_TOKENS) < 0.004 * TARGET_TOKENS and abs(noul - NOUL_MAX) < 0.002 and abs(hc - HC_MAX) < 0.0006:
            break
        k_noul = float(min(1.0, max(0.01, k_noul * (NOUL_MAX / max(noul, 1e-9)) ** 1.1)))
        k_hc = float(min(1.0, max(0.001, k_hc * HC_MAX / max(hc, 1e-9))))
        old = np.array([n in OLD_SETS for n in meta["sets"]])[ix["set"]]
        t_old = float(e["q_tok"][keep & old].sum()); t_new = tot - t_old
        scale = float(max(0.05, scale * max(1e6, TARGET_TOKENS - t_new) / max(t_old, 1.0)))
    return keep, e, {"scale": scale, "noul_keep_hard": k_noul, "noul_keep_soft": min(1.0, 2 * k_noul), "hard_compute_keep": k_hc}


def composition(ix: dict, meta: dict, keep: np.ndarray, e: dict) -> dict:
    names = meta["sets"]; tot = e["total"]; q = e["q_tok"]
    out = {"tokens": tot, "questions": int(keep.sum()), "requests": e["requests"], "materials": e["materials"]}
    out["by_set"] = {n: {"questions": int((keep & (ix["set"] == i)).sum()), "tokens": float(q[keep & (ix["set"] == i)].sum()),
                         "share": round(float(q[keep & (ix["set"] == i)].sum()) / tot, 4)} for i, n in enumerate(names)}
    for label, mask in (("yes_no", ix["qtype"] == 1), ("choice", ix["qtype"] == 0), ("score", ix["qtype"] == 2),
                        ("hard_compute", ix["hc"].astype(bool)), ("long_material", ix["long"].astype(bool)),
                        ("empty_material", ix["empty"].astype(bool)), ("with_teacher_distribution", ix["soft"] > 0),
                        ("read_twice", (~ix["empty"].astype(bool)) & (ix["state_tok"] <= AUTO_SHORT_MAX))):
        m = keep & mask
        out[label] = {"questions": int(m.sum()), "tokens": float(q[m].sum()), "share": round(float(q[m].sum()) / tot, 4)}
    cat_tok = np.bincount(ix["cat"][keep], weights=q[keep], minlength=len(meta["cats"]))
    cat_n = np.bincount(ix["cat"][keep], minlength=len(meta["cats"]))
    cat_all = np.bincount(ix["cat"], minlength=len(meta["cats"]))
    out["by_category"] = [{"set": a, "category": b, "questions": int(cat_n[i]), "of": int(cat_all[i]), "tokens": float(cat_tok[i])}
                          for i, (a, b) in sorted(enumerate(meta["cats"]), key=lambda x: -cat_tok[x[0]]) if cat_n[i]]
    return out


def show(comp: dict, top: int = 45) -> None:
    print(f"\n{comp['questions']:,} questions in {comp['requests']:,} requests ({comp['materials']:,} materials), {comp['tokens'] / 1e6:.1f}M rendered tokens (estimate)")
    for k in ("choice", "yes_no", "score", "with_teacher_distribution", "hard_compute", "long_material", "empty_material", "read_twice"):
        v = comp[k]; print(f"  {k:28s} {v['questions']:>9,} questions  {v['tokens'] / 1e6:7.1f}M  {100 * v['share']:5.1f}%")
    print("  by set:")
    for n, v in comp["by_set"].items():
        print(f"    {n:22s} {v['questions']:>9,} questions  {v['tokens'] / 1e6:7.1f}M  {100 * v['share']:5.1f}%")
    print(f"  largest {top} categories:")
    for c in comp["by_category"][:top]:
        print(f"    {c['set'][:18]:18s} {c['category'][:52]:52s} {c['questions']:>7,} of {c['of']:>7,}  {c['tokens'] / 1e6:6.2f}M")


def plan(corr: float) -> None:
    ix, meta = load_index()
    by = collections.defaultdict(dict)
    for a, b, n in meta["drops"]:
        by[a][b] = n
    print(f"candidates: {len(ix['set']):,} rows of {len(meta['cats'])} categories")
    keep, e, knobs = solve(ix, meta, corr)
    comp = composition(ix, meta, keep, e)
    show(comp)
    json.dump({"knobs": knobs, "composition": comp, "correction": corr}, open(OUT / "plan.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# --------------------------------------------------------------------------------------------------------------- build
def unit_of(name: str, cat: str, source: str, table: dict) -> str:
    if name in NEW_SETS:
        return ("gen:" if name.startswith("gen-") else "official:") + name
    return table[(name, cat, source)][1]


def slim(name: str, r: dict, tot: int, uid: str) -> dict:
    q = v2.slim(name, r, tot, uid)
    if name in NEW_SETS:
        q["family"] = NEW_FAMILY[name]
    q["opt_kind"] = option_kind(q["options"])
    return q


def build(corr: float) -> None:
    t0 = time.time()
    ix, meta = load_index()
    keep, e, knobs = solve(ix, meta, corr, verbose=False)
    names = meta["sets"]
    table = v2._unit_table(json.load(open(V3 / "pool_sources.json", encoding="utf-8")))
    shard_dir = OUT / "_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True)
    fh = [open(shard_dir / f"{i:02d}.jsonl", "w", encoding="utf-8") for i in range(v2.N_SHARD)]
    n_rows = 0
    for si, name in enumerate(names):
        offs = np.sort(ix["offset"][keep & (ix["set"] == si)])
        with open(SETS[name], "rb") as f:
            for off in offs.tolist():
                f.seek(off)
                r = json.loads(f.readline())
                cat = r.get("category") or "?"
                q = slim(name, r, v2.n_tokens(r), unit_of(name, cat, r.get("source") or "", table))
                empty = bool(EMPTY.match(r["state"]))
                q["_req"] = f"{r['state_key']}-{hashlib.sha1(r['id'].encode()).hexdigest()[:12]}" if empty else r["state_key"]
                q["_max_q"] = MAX_Q.get(name, v2.MAX_Q)
                fh[h64("shard", q["_req"]) % v2.N_SHARD].write(json.dumps(q, ensure_ascii=False) + "\n")
                n_rows += 1
        print(f"{name:22s} written to shards  [{time.time() - t0:.0f}s]", flush=True)
    for x in fh:
        x.close()
    st = v2._Stats()
    drop = {"state", "state_key", "n_tok_state", "mini", "_req", "_max_q"}
    with open(OUT / "core.jsonl", "w", encoding="utf-8") as out:
        for i in range(v2.N_SHARD):
            grp = collections.defaultdict(list)
            with open(shard_dir / f"{i:02d}.jsonl", encoding="utf-8") as f:
                for line in f:
                    q = json.loads(line)
                    grp[q["_req"]].append(q)
            for key in sorted(grp):
                rows = sorted(grp[key], key=lambda x: h64("order", x["id"]))
                mq = max(x["_max_q"] for x in rows)
                for j in range(0, len(rows), mq):
                    chunk = rows[j:j + mq]
                    req = {"rid": f"v4:{key}:{j // mq}", "state_key": chunk[0]["state_key"], "state": chunk[0]["state"],
                           "n_tok_state": chunk[0]["n_tok_state"], "questions": [{k: v for k, v in x.items() if k not in drop} for x in chunk]}
                    out.write(json.dumps(req, ensure_ascii=False) + "\n")
                    st.add(req)
    shutil.rmtree(shard_dir)
    Path(str(OUT / "core.jsonl") + ".offsets.npy").unlink(missing_ok=True)
    by = collections.defaultdict(dict)
    for a, b, n in meta["drops"]:
        by[a][b] = n
    man = {"format": "j5-ft-corpus-v4", "built": time.strftime("%F %T"), "file": "core.jsonl", "evaluation_splits": str(V3.relative_to(ROOT)),
           "target_tokens": TARGET_TOKENS, "limits": {"yes_no_share": 0.20, "hard_compute_share": 0.01},
           "knobs": {**knobs, "caps_before_scale": CAPS, "floors": {"official_train_categories": FLOOR_OFFICIAL, "own_generator_families": FLOOR_FAMILY},
                     "kept_in_full": sorted(f"{a} | {b}" for a, b in KEEP_FULL),
                     "long_keep": LONG_KEEP, "new_keep": NEW_KEEP, "max_questions_per_request": {"default": v2.MAX_Q, **MAX_Q}},
           "removed_categories": {f"{a} | {b}": why for (a, b), why in REMOVED.items()},
           "hard_compute_definition": {"code_output_categories": sorted(CODE_CATS), "many_option_calculation": {"options_from": HC_OPTIONS,
                                       "sets": ["procedural-choices"], "categories": sorted(COMPUTE_CATS)}, "only_without_teacher_distribution": True},
           "dropped_before_thinning": by, "estimate": composition(ix, meta, keep, e), "estimate_correction": corr, "file_stats": st.report()}
    json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    show(man["estimate"], top=25)
    print(f"\ncore.jsonl: {st.req:,} requests, {st.q:,} questions, {(OUT / 'core.jsonl').stat().st_size / 2 ** 30:.2f} GB, built in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------------------------------------------- stats
def stats(config: str, limit: int) -> None:
    """What the trainer reads in one pass over the file: its own sampler (second option orders, solo questions) and
    its own rendering (the auto layout). Tokens are attributed to the questions: a request's preamble in equal parts,
    an answer block to its question."""
    from rwkv_tok import RwkvWorldTokenizer
    import train_ft
    from j5ft.data import Plan, line_offsets, n_windows, windows
    t0 = time.time()
    cfg = train_ft.merge(train_ft.DEFAULTS, json.load(open(config, encoding="utf-8")))
    dc, bc, rc = cfg["data"], cfg["batching"], cfg["render"]
    enc = RwkvWorldTokenizer().encode
    codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
    plan_ = Plan(requests=dc["requests"], layout=rc["layout"], cue=rc["cue"], opt_rule=rc["opt_rule"], max_tokens=rc["max_tokens"], epochs=1.0,
                 window=dc["window"], seed=cfg["seed"], pair_share=dc["pair_share"], pair_share_2opt=dc["pair_share_2opt"],
                 solo_share=dc["solo_share"], solo_max_tokens=dc["solo_max_tokens"], solo_max_questions=dc["solo_max_questions"],
                 keep={}, long_boost=dc["long_boost"], max_unit_tokens=dc["max_unit_tokens"],
                 micro_tokens=bc["micro_tokens"], ans_tokens=bc["ans_tokens"], max_seqs=bc["max_seqs"], limit_requests=limit)
    offsets = line_offsets(dc["requests"])
    tok = collections.Counter(); n = collections.Counter(); lay = collections.Counter(); cnt = collections.Counter()
    longest = 0
    for _, w, n_win, bs, counts in windows(plan_, offsets, enc, codes):
        for k, v in counts.items():
            cnt[k] += v
        for b in bs:
            for unit_, rr, rows in b:
                qs = unit_["questions"]
                lay[rr.layout] += 1; longest = max(longest, rr.longest)
                share = len(rr.preamble) / len(qs)
                own = collections.Counter()
                for (qi, second), a in zip(rows, rr.answers):
                    own[qi] += len(a.ids)
                long_ = len(rr.preamble) >= v2.LONG
                for qi, q in enumerate(qs):
                    t = share + own[qi]
                    keys = ["total", "set:" + q["set"], "qtype:" + q["qtype"], "family:" + q["family"],
                            "soft:" + (q.get("soft_source") or ("soft-unlabelled" if q.get("soft") else "gold-only"))]
                    if hard_compute(q["set"], q["category"], len(q["options"]), q.get("soft") is not None):
                        keys.append("hard_compute")
                    if long_:
                        keys.append("long_preamble")
                    keys.append("layout:" + rr.layout)
                    for k in keys:
                        tok[k] += t; n[k] += 1
        if w % 20 == 0:
            print(f"  window {w + 1}/{n_win}: {tok['total'] / 1e6:.1f}M tokens  [{time.time() - t0:.0f}s]", flush=True)
    total = tok["total"]
    steps = math.ceil(total / bc["step_tokens"])
    rep = {"config": config, "requests_in_file": len(offsets), "limit_requests": limit, "windows": n_windows(plan_, len(offsets)),
           "rendered_tokens": round(total), "optimizer_steps": steps, "longest_sequence": longest, "layouts": dict(lay), "counters": dict(cnt),
           "share": {k: round(v / total, 4) for k, v in sorted(tok.items(), key=lambda x: -x[1]) if k != "total"},
           "questions_rendered": {k: v for k, v in sorted(n.items(), key=lambda x: -x[1])}}
    name = "stats.json" if not limit else f"stats_first{limit}.json"
    json.dump(rep, open(OUT / name, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("requests_in_file", "rendered_tokens", "optimizer_steps", "longest_sequence", "layouts", "counters")}, indent=1))
    for k, v in rep["share"].items():
        print(f"  {k:36s} {100 * v:6.2f}%  {tok[k] / 1e6:8.2f}M  {n[k]:>9,} questions")
    print(f"done in {time.time() - t0:.0f}s -> {OUT / name}")


# --------------------------------------------------------------------------------------------------------------- check
def check() -> None:
    """core.jsonl against every evaluation split: question ids, (non-empty) materials, texts (new sets), held-out
    units, the pool's calibration / dev / long-evaluation hash rules (old sets), duplicate ids, option-letter
    conflicts. Also the two limits, from stats.json when it exists."""
    ev_ids, ev_sks, ev_units = eval_keys()
    held = {u["unit"] for u in json.load(open(V3 / "heldout_units.json", encoding="utf-8"))["held"]}
    res = collections.Counter(); ids = collections.Counter()
    ins_rows = collections.defaultdict(collections.Counter)
    hits = []
    with open(OUT / "core.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); res["requests"] += 1
            empty = bool(EMPTY.match(r["state"]))
            if not empty and r["state_key"] in ev_sks:
                res["materials_in_an_evaluation_split"] += 1
            if empty and len(r["questions"]) != 1:
                res["empty_material_requests_with_several_questions"] += 1
            for q in r["questions"]:
                res["questions"] += 1; ids[q["id"]] += 1
                res["question_ids_in_an_evaluation_split"] += q["id"] in ev_ids
                res["questions_of_a_held_out_unit"] += q["upstream"] in held
                res["questions_with_an_option_name_conflict"] += bool(v3.conflict(q, r["state"]))
                res["questions_of_a_removed_category"] += (q["set"], q["category"]) in REMOVED
                if q["set"] in NEW_SETS:
                    leaves, ins = text_units(r["state"], q["ins"])
                    res["texts_of_new_sets_in_an_evaluation_split"] += any(u in ev_units for u in leaves)
                    if ins is not None:
                        ins_rows[q["set"]][ins] += 1
                        if ins in ev_units:
                            hits.append((q["set"], ins))
                else:
                    sk = r["state_key"]
                    res["old_rows_of_a_dev_material"] += q["set"] != "base" and h64("dev", sk) % 100 < v2.DEV_PCT
    # an instruction of a new set that also occurs in an evaluation split: a failure unless it is one of the set's
    # pool instructions (20 or more rows of the file carry it)
    res["texts_of_new_sets_in_an_evaluation_split"] += sum(1 for s, u in hits if ins_rows[s][u] < 20)
    res["question_ids_twice_in_the_file"] = sum(1 for v in ids.values() if v > 1)
    keys = ("materials_in_an_evaluation_split", "question_ids_in_an_evaluation_split", "questions_of_a_held_out_unit",
            "questions_with_an_option_name_conflict", "questions_of_a_removed_category", "old_rows_of_a_dev_material",
            "texts_of_new_sets_in_an_evaluation_split", "question_ids_twice_in_the_file", "empty_material_requests_with_several_questions")
    out = {"requests": res["requests"], "questions": res["questions"], **{k: res[k] for k in keys}}
    bad = sum(res[k] for k in keys)
    sp = OUT / "stats.json"
    if sp.exists():
        s = json.load(open(sp))["share"]
        out["yes_no_share_of_rendered_tokens"] = s.get("qtype:noul", 0.0); out["hard_compute_share_of_rendered_tokens"] = s.get("hard_compute", 0.0)
        bad += out["yes_no_share_of_rendered_tokens"] > 0.20 or out["hard_compute_share_of_rendered_tokens"] > 0.01
    else:
        out["limits"] = "not checked: run `stats` first"
    out["verdict"] = "FAIL" if bad else "PASS"
    json.dump(out, open(OUT / "leak_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["index", "plan", "build", "stats", "check"])
    ap.add_argument("--correction", type=float, default=1.0, help="measured / estimated rendered tokens (from `stats`)")
    ap.add_argument("--config", default=str(ROOT / "configs/j5ft/v4_main.json"))
    ap.add_argument("--limit", type=int, default=0, help="stats: only the first N requests of the trainer's order")
    a = ap.parse_args()
    if a.step == "index":
        index()
    elif a.step == "plan":
        plan(a.correction)
    elif a.step == "build":
        build(a.correction)
    elif a.step == "stats":
        stats(a.config, a.limit)
    else:
        check()
