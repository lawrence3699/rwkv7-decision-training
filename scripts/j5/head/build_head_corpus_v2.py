"""Build head-corpus-v2: the training and evaluation files for the J5 output block (frozen RWKV-7 backbone).

Changes against v1 (build_head_corpus.py, kept for reference)
  * held-out data is chosen by UPSTREAM DATASET, across every set including the base pool. A dataset that is held
    out appears in no training tier under any of its names (the three public mixes repackage many of the same
    datasets). Single-generator sets and synthetic base tasks are held out by task instead.
  * the held-out part is split in two halves that never share a dataset:
        heldout_sel   layout / checkpoint / shrink / temperature decisions may look at it
        heldout_gate  read only for the pre-registered gates
  * long_eval: materials of at least 4,096 tokens that no training tier contains (seen datasets, unseen materials)
  * cal: calibration rows from every set (v1 had the base pool's own split only: 96% one synthetic family)
  * the 2,503 jev-distill-v3 rows whose option descriptions equal DI-public strings are left out
  * s0_probe: a small stratified sample for the zero-training arms (layout x cue x order)

    python scripts/j5/head/build_head_corpus_v2.py scan      # one pass over the pool: rows per (set, task, source)
    python scripts/j5/head/build_head_corpus_v2.py groups    # dataset groups + the held-out choice (no row is read)
    python scripts/j5/head/build_head_corpus_v2.py build     # writes the split files + manifest.json
    python scripts/j5/head/build_head_corpus_v2.py check     # leak checks on the written files (must print PASS)

One output line = one REQUEST: a material read once + up to MAX_Q questions answered from a forked state.
Every choice below is a hash of names or of the material, so the build is reproducible. No model is loaded.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "data" / "pool-j5"
OUT = POOL / "head-corpus-v2"
SETS = {"base": POOL / "text-v1" / "train.jsonl"}
for d in sorted((POOL / "ingest").iterdir()):
    if (d / "train.jsonl").exists():
        SETS[d.name] = d / "train.jsonl"
BASE_DEV, BASE_CAL = POOL / "text-v1" / "dev.jsonl", POOL / "text-v1" / "cal.jsonl"
TEMPLATE_ROWS = POOL / "ingest" / "jev-distill-v3" / "di_template_string_rows.json"

MAX_TOK = 32768
MAX_Q = 8                      # questions per request; larger groups are split
LONG = 4096                    # rows at least this long form their own stratum
N_SHARD = 64
CAPS = {                       # rows per task category (same as v1, so the tiers stay comparable)
    "core": {"base": 12000, "decision-mix-large": 1500, "lemon-mix": 1500, "jev-distill-v3": 2000,
             "procedural-choices": 1000, "procedural-typed": 5000},
    "mini": {"base": 400, "decision-mix-large": 150, "lemon-mix": 150, "jev-distill-v3": 200,
             "procedural-choices": 100, "procedural-typed": 400},
}
LONG_KEEP = {"core": 0.30, "mini": 0.03}       # share of the long stratum kept for training
LONG_EVAL_PCT = 15                             # % of long materials (seen datasets) set aside as long_eval
KEEP_ALL = {("base", "v4S_new_domain")}        # teacher-written new-domain scenarios with soft labels: never capped in core
PROTECTED = {("base", "v4S_new_domain")}       # ... and never held out: the only new-domain training text we wrote
HOLD_SHARE = 0.10                              # share of the units of every stratum that is held out
MAX_SCARCE_SHARE = 0.10                        # a unit with more than this share of all score-type, long or Chinese rows
                                               # stays in training (holding it out would starve that kind of row)
HELD_SHORT, HELD_LONG = 300, 100               # rows kept per held-out (set, task): short / long
DEV_PCT = 1                                    # % of ingest materials -> dev_seen (same hash as v1)
DEV_BASE_CAP = 500                             # base dev rows per task
CAL_PCT, CAL_CAP, CAL_BASE_CAP = 1, 40, 150    # % of materials of every set -> cal; rows per task
PROBE = {"dev_seen": 12, "heldout_sel": 60, "long_eval": 200}     # s0_probe: questions per task / requests in total

BASE_FAMILY = {"di_knowledge": "knowledge", "di_language": "language", "di_retrieval": "retrieval",
               "di_tools": "tools", "di_arts": "arts", "score": "score", "long": "long", "hard_long": "long",
               "new_domain": "new_domain", "public_ingests": "public"}
SYNTH = re.compile(r"^(macjev-synth:|synth:|synth-v4:|generated:|legacy:|hardfam:|macjev_sim:|macjev/|typed_synthetic|teacher:)")
PAREN = re.compile(r"\(([^()]*)\)")
# names that mean the same dataset family; over-grouping is safe (it only makes the held-out part stricter)
ALIASES = [
    ("clinc150", "clincoos"),
    ("massive11intent", "massiveintentclassification", "amazonmassiveintent", "amazonmassivescenario"),
    ("helpsteer", "helpsteer2", "helpsteer3"),
    ("promptinjectiondataset", "promptinjections"),
    ("medqausmle4options", "medqausmle4optionshf"),
    ("prm800k", "prm800kdpo"),
    ("semeval2010t8", "semeval2010task8"),
    ("docred", "docredorigin"),
    ("cuad", "cuadqa"),
    ("multiwoz21", "multiwozv22"),
    ("codecontests", "codecontestsplus"),
    ("scinli", "mscinli"),
    ("tabfact", "tablefactchecking"),
    ("arenahumanpreference140k", "arenahumanpreference55k"),
    ("aegisaicontentsafetydataset10", "aegisaicontentsafetydataset20"),
    ("wmtdahumanevaluation", "wmtmqmhumanevaluation", "wmtsqmhumanevaluation"),
    ("tm1", "tm2", "tm3"),
    ("spartqamchoice", "spartqayn"),
    ("cycicclassification", "cycicmultiplechoice"),
    ("brighteremotioncategories", "brighteremotionintensities"),
    ("blimp", "turblimp"),
]
PREFIX_GROUPS = ("bitext",)                    # every key with this prefix is one family


def h64(*parts: str) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest(), "big")


def unit(*parts: str) -> float:
    return h64(*parts) / 2.0 ** 64


def norm_name(name: str) -> str:
    """'google/civil_comments' -> 'civilcomments': last path component, lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]+", "", name.strip().split("/")[-1].lower())


def upstream_names(name: str, source: str | None, category: str) -> tuple[str, list[str]]:
    """('upstream', [dataset keys]) for rows that come from public datasets, ('task', [key]) for generated ones."""
    s = source or ""
    if name == "decision-mix-large":
        m = PAREN.search(s)
        ks = [norm_name(x) for x in m.group(1).split(",")] if m else []
        if ks:
            return "upstream", ks
    elif name == "lemon-mix":
        k = norm_name(s.split("LemonDecider-Decision-Mix:", 1)[-1])
        if k:
            return "upstream", [k]
    elif name == "base" and s and not SYNTH.match(s):
        k = norm_name(PAREN.sub("", s))
        if k:
            return "upstream", [k]
    return "task", [f"task:{name}/{category}"]


def family(name: str, r: dict) -> str:
    if name == "base":
        return BASE_FAMILY.get(r.get("component") or "", "general_synth")
    if name == "decision-mix-large":
        c = (r.get("category") or "").split("/")
        return "breadth:" + (c[1] if len(c) > 1 else "other")
    if name == "lemon-mix":
        return "breadth:lemon"
    if name == "jev-distill-v3":
        return "jevdistill"
    return "procedural"


def is_image(r: dict) -> bool:
    if r.get("component") == "vision":
        return True
    q = (r.get("n_tok") or {}).get("qwen") or {}
    return bool(q.get("image"))


def n_tokens(r: dict) -> int:
    nt = r["n_tok"]["rwkv"]
    return int(nt["state"]) + int(nt["ins"]) + sum(nt["opts"])


def perm_for(r: dict) -> list[int]:
    n = len(r["options"])
    idx = list(range(n))
    if r["qtype"] == "score":          # ordinal scale: keep the order
        return idx
    idx.sort(key=lambda i: h64("perm", r["id"], str(i)))
    return idx


def slim(name: str, r: dict, tot: int, unit_id: str) -> dict:
    nt = r["n_tok"]["rwkv"]
    return {"id": r["id"], "set": name, "category": r.get("category"), "family": family(name, r),
            "source": r.get("source"), "upstream": unit_id, "license": r.get("license"), "lang": r.get("lang"),
            "qtype": r["qtype"], "ins": r["ins"], "options": r["options"], "perm": perm_for(r),
            "gold": r.get("valid_idx") or [], "soft": r.get("soft"), "soft_source": r.get("soft_source"),
            "weight": r.get("weight", 1.0), "n_tok_q": int(nt["ins"]) + sum(nt["opts"]),
            "state_key": r["state_key"], "state": r["state"], "n_tok_state": int(nt["state"]), "n_tok_row": tot}


# ---------------------------------------------------------------------------------------------- scan
def _rows(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def scan() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    acc: dict[tuple, collections.Counter] = collections.defaultdict(collections.Counter)
    t0 = time.time()
    files = [(k, "train", p) for k, p in SETS.items()] + [("base", "dev", BASE_DEV), ("base", "cal", BASE_CAL)]
    for name, part, path in files:
        for r in _rows(path):
            c = acc[(part, name, r.get("category") or "?", r.get("source") or "")]
            c["n"] += 1
            if is_image(r):
                c["image"] += 1; continue
            tot = n_tokens(r)
            if tot > MAX_TOK:
                c["over"] += 1; continue
            c["text"] += 1
            c["long"] += tot >= LONG; c["long16k"] += tot >= 16384
            c["zh"] += r.get("lang") == "zh"; c["score"] += r["qtype"] == "score"
        print(f"{name}/{part}: scanned at {time.time() - t0:.0f}s", file=sys.stderr)
    out = [{"part": k[0], "set": k[1], "category": k[2], "source": k[3], **dict(v)} for k, v in sorted(acc.items())]
    (OUT / "pool_sources.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(out)} (part, set, task, source) combinations -> {OUT / 'pool_sources.json'}")


# ---------------------------------------------------------------------------------------------- groups
class _UF:
    def __init__(self):
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _unit_table(scan_rows: list[dict]):
    """Unit of every (set, task, source): datasets are merged across sets, aliases and multi-dataset tasks."""
    uf = _UF()
    for grp in ALIASES:
        for x in grp[1:]:
            uf.union(grp[0], x)
    keyed = {}
    for r in scan_rows:
        kind, ks = upstream_names(r["set"], r["source"], r["category"])
        for k in ks:
            for pre in PREFIX_GROUPS:
                if k.startswith(pre):
                    uf.union(pre, k)
            uf.union(ks[0], k)
        keyed[(r["set"], r["category"], r["source"])] = (kind, ks[0])
    return {k: (kind, uf.find(k0)) for k, (kind, k0) in keyed.items()}


def groups() -> dict:
    scan_rows = json.load(open(OUT / "pool_sources.json", encoding="utf-8"))
    table = _unit_table(scan_rows)
    units: dict[str, dict] = {}
    for r in scan_rows:
        kind, uid = table[(r["set"], r["category"], r["source"])]
        u = units.setdefault(uid, {"unit": uid, "kind": kind, "sets": set(), "tasks": set(), "sources": set(),
                                   "text": 0, "long": 0, "long16k": 0, "zh": 0, "score": 0, "protected": False})
        u["sets"].add(r["set"]); u["tasks"].add(f"{r['set']}/{r['category']}"); u["sources"].add(r["source"])
        for k in ("text", "long", "long16k", "zh", "score"):
            u[k] += r.get(k, 0)
        if (r["set"], r["category"]) in PROTECTED:
            u["protected"] = True
    strata: dict[str, list[dict]] = collections.defaultdict(list)
    total = {k: sum(u[k] for u in units.values()) for k in ("score", "long", "zh")}
    ineligible = []
    for u in units.values():
        if u["text"] == 0 or u["protected"]:
            continue
        big = {k: round(u[k] / total[k], 4) for k in total if u[k] > MAX_SCARCE_SHARE * total[k]}
        if big:
            ineligible.append({"unit": u["unit"], "rows": u["text"], "share_of_all": big})
            continue
        if u["kind"] == "task":
            s = "task:" + sorted(u["sets"])[0]
        elif u["long"] >= 100:
            s = "dataset:long"
        elif u["zh"] * 2 >= u["text"]:
            s = "dataset:chinese"
        elif u["score"] * 2 >= u["text"]:
            s = "dataset:score"
        else:
            s = "dataset:other"
        u["stratum"] = s
        strata[s].append(u)
    held = []
    for s in sorted(strata):
        us = sorted(strata[s], key=lambda u: h64("heldout-src-v2", u["unit"]))
        n = max(2, math.ceil(len(us) * HOLD_SHARE)) if len(us) >= 4 else 0
        for i, u in enumerate(us[:n]):
            u["half"] = "heldout_sel" if i % 2 == 0 else "heldout_gate"
            held.append(u)
    out = {"hold_share": HOLD_SHARE, "units": len(units), "max_scarce_share": MAX_SCARCE_SHARE,
           "never_held_too_large": ineligible, "never_held_protected": sorted(u["unit"] for u in units.values() if u["protected"]),
           "strata": {s: {"units": len(v), "held": sum("half" in u for u in v)} for s, v in sorted(strata.items())},
           "held": [{**{k: (sorted(v) if isinstance(v, set) else v) for k, v in u.items()}} for u in held]}
    (OUT / "heldout_units.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------------------------- build
def build() -> None:
    scan_rows = json.load(open(OUT / "pool_sources.json", encoding="utf-8"))
    table = _unit_table(scan_rows)
    held = {u["unit"]: u["half"] for u in json.load(open(OUT / "heldout_units.json", encoding="utf-8"))["held"]}
    n_cat = collections.Counter(); n_cat_long = collections.Counter()      # text rows per (part, set, task)
    for r in scan_rows:
        n_cat[(r["part"], r["set"], r["category"])] += r.get("text", 0)
        n_cat_long[(r["part"], r["set"], r["category"])] += r.get("long", 0)
    drop_ids = set(json.load(open(TEMPLATE_ROWS, encoding="utf-8"))["ids"])

    shard_dir = OUT / "_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    evals = ("heldout_sel", "heldout_gate", "long_eval", "dev_seen", "cal")
    splits = evals + ("core",)
    fh = {s: [open(_mk(shard_dir / s) / f"{i:02d}.jsonl", "w", encoding="utf-8") for i in range(N_SHARD)] for s in splits}
    skipped = collections.Counter()
    t0 = time.time()

    def held_row(part, name, cat, sk, tot):
        n_long = n_cat_long[(part, name, cat)]; n_short = n_cat[(part, name, cat)] - n_long
        p = min(1.0, HELD_LONG / max(1, n_long)) if tot >= LONG else min(1.0, HELD_SHORT / max(1, n_short))
        return unit("heldout-keep", sk) < p

    for name, path in SETS.items():
        for r in _rows(path):
            if is_image(r):
                skipped["image"] += 1; continue
            tot = n_tokens(r)
            if tot > MAX_TOK:
                skipped["over_32768"] += 1; continue
            if len(r["options"]) > 255:
                skipped["over_255_options"] += 1; continue
            if r["id"] in drop_ids:
                skipped["di_template_string"] += 1; continue
            cat, sk = r.get("category") or "?", r["state_key"]
            gk = r.get("group_id") or sk                      # rows of one source document stay on one side
            _, uid = table[(name, cat, r.get("source") or "")]
            if uid in held:
                if held_row("train", name, cat, sk, tot):
                    _w(fh[held[uid]], sk, slim(name, r, tot, uid))
                else:
                    skipped["heldout_not_sampled"] += 1
                continue
            n = n_cat[("train", name, cat)]
            if h64("cal2", gk) % 100 < CAL_PCT:
                if unit("cal-keep", sk) < min(1.0, CAL_CAP / max(1.0, n * CAL_PCT / 100)):
                    _w(fh["cal"], sk, slim(name, r, tot, uid))
                else:
                    skipped["cal_not_sampled"] += 1
                continue
            if name != "base" and h64("dev", sk) % 100 < DEV_PCT:
                _w(fh["dev_seen"], sk, slim(name, r, tot, uid)); continue
            u = unit("train", sk)
            if tot >= LONG:
                if h64("long-eval", gk) % 100 < LONG_EVAL_PCT:
                    _w(fh["long_eval"], sk, slim(name, r, tot, uid)); continue
                p_core, p_mini = LONG_KEEP["core"], LONG_KEEP["mini"]
            else:
                p_core, p_mini = min(1.0, CAPS["core"][name] / n), min(1.0, CAPS["mini"][name] / n)
                if (name, cat) in KEEP_ALL:
                    p_core, p_mini = 1.0, min(1.0, 4 * CAPS["mini"][name] / n)
            if u < p_core:
                row = slim(name, r, tot, uid)
                row["mini"] = u < p_mini
                _w(fh["core"], sk, row)
            else:
                skipped["train_not_sampled"] += 1
        print(f"{name}: routed at {time.time() - t0:.0f}s", file=sys.stderr)

    for part, path in (("dev", BASE_DEV), ("cal", BASE_CAL)):      # the base pool's own held-out splits
        for r in _rows(path):
            if is_image(r):
                skipped[f"base_{part}_image"] += 1; continue
            tot = n_tokens(r)
            if tot > MAX_TOK or len(r["options"]) > 255:
                skipped[f"base_{part}_over"] += 1; continue
            cat, sk = r.get("category") or "?", r["state_key"]
            _, uid = table[("base", cat, r.get("source") or "")]
            row = slim("base", r, tot, uid)
            if uid in held:
                if part == "dev" and held_row("dev", "base", cat, sk, tot):
                    _w(fh[held[uid]], sk, row)
                else:
                    skipped[f"base_{part}_heldout_dataset_dropped"] += 1
            elif part == "cal":
                if unit("cal-keep", sk) < min(1.0, CAL_BASE_CAP / max(1, n_cat[("cal", "base", cat)])):
                    _w(fh["cal"], sk, row)
                else:
                    skipped["base_cal_not_sampled"] += 1
            elif tot >= LONG:
                _w(fh["long_eval"], sk, row)
            elif unit("dev-keep", sk) < min(1.0, DEV_BASE_CAP / max(1, n_cat[("dev", "base", cat)])):
                _w(fh["dev_seen"], sk, row)
            else:
                skipped["base_dev_not_sampled"] += 1
    for lst in fh.values():
        for x in lst:
            x.close()

    manifest = {"format": "j5-head-corpus-v2", "max_questions_per_request": MAX_Q, "caps": CAPS, "long_keep": LONG_KEEP,
                "long_threshold": LONG, "long_eval_pct": LONG_EVAL_PCT, "hold_share": HOLD_SHARE,
                "heldout_rows_per_task": {"short": HELD_SHORT, "long": HELD_LONG},
                "dev": {"ingest_pct": DEV_PCT, "base_rows_per_task": DEV_BASE_CAP},
                "cal": {"pct": CAL_PCT, "rows_per_task": CAL_CAP, "base_rows_per_task": CAL_BASE_CAP},
                "protected_tasks": sorted(map(list, PROTECTED)), "splits": {}}
    names = splits + ("mini",)
    outs = {k: open(OUT / f"{k}.jsonl", "w", encoding="utf-8") for k in names}
    stats = {k: _Stats() for k in names}
    for i in range(N_SHARD):
        taken: set[str] = set()                              # a material lives in ONE split; evaluation wins over training
        for s in splits:
            grp = collections.defaultdict(list)
            with open(shard_dir / s / f"{i:02d}.jsonl", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    grp[row["state_key"]].append(row)
            for sk in sorted(grp):
                if sk in taken:
                    skipped[f"{s}_material_already_in_an_earlier_split"] += len(grp[sk]); continue
                rows = sorted(grp[sk], key=lambda x: h64("order", x["id"]))
                _emit(outs[s], stats[s], s, sk, rows)
                if s == "core":
                    mini = [x for x in rows if x.get("mini")]
                    if mini:
                        _emit(outs["mini"], stats["mini"], "mini", sk, mini)
            taken |= set(grp)
    for k, o in outs.items():
        o.close()
        manifest["splits"][k] = stats[k].report()
    shutil.rmtree(shard_dir)
    manifest["skipped"] = dict(skipped)
    manifest["splits"]["s0_probe"] = _probe()
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {a: v[a] for a in ("requests", "questions", "tokens_forked", "tokens_per_question",
                                              "task_categories", "units")}
                      for k, v in manifest["splits"].items()}, indent=1))
    print(json.dumps(manifest["skipped"], indent=1))
    print(f"done in {time.time() - t0:.0f}s")


def _probe() -> dict:
    """s0_probe: a few questions of every task, one question per request, for the zero-training arms."""
    st = _Stats()
    with open(OUT / "s0_probe.jsonl", "w", encoding="utf-8") as o:
        for split, k in PROBE.items():
            seen = collections.Counter(); n_req = 0
            reqs = [json.loads(l) for l in open(OUT / f"{split}.jsonl", encoding="utf-8")]
            for req in sorted(reqs, key=lambda x: h64("probe", x["rid"])):
                if split == "long_eval":
                    if n_req >= k:
                        break
                    qs = req["questions"][:1]
                else:
                    qs = [q for q in req["questions"] if seen[(q["set"], q["category"])] < k][:1]
                if not qs:
                    continue
                for q in qs:
                    seen[(q["set"], q["category"])] += 1
                n_req += 1
                r2 = {**req, "rid": "probe:" + req["rid"], "from": split, "questions": qs}
                o.write(json.dumps(r2, ensure_ascii=False) + "\n")
                st.add(r2)
    return st.report()


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _w(files, sk: str, row: dict) -> None:
    files[h64("shard", sk) % N_SHARD].write(json.dumps(row, ensure_ascii=False) + "\n")


NOPT = lambda n: "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11-26" if n <= 26 else "27-255"
LENB = lambda t: ("<=256" if t <= 256 else "257-1K" if t <= 1024 else "1K-4K" if t <= 4096 else "4K-8K" if t <= 8192
                  else "8K-16K" if t <= 16384 else "16K-32K+")


class _Stats:
    def __init__(self):
        self.req = self.q = self.tok_fork = self.tok_solo = self.options = 0
        self.c = {k: collections.Counter() for k in ("family", "qtype", "set", "lang", "soft", "length", "nq", "nopt",
                                                     "qtype_x_nopt")}
        self.cats, self.units = set(), set()

    def add(self, req: dict) -> None:
        qs = req["questions"]
        self.req += 1; self.q += len(qs)
        qt = sum(x["n_tok_q"] for x in qs)
        self.tok_fork += req["n_tok_state"] + qt
        self.tok_solo += req["n_tok_state"] * len(qs) + qt
        self.c["nq"][str(len(qs))] += 1
        self.c["length"][LENB(req["n_tok_state"] + qt)] += 1
        for x in qs:
            self.c["family"][x["family"]] += 1; self.c["qtype"][x["qtype"]] += 1; self.c["set"][x["set"]] += 1
            self.c["lang"][x.get("lang") or "?"] += 1
            self.c["soft"][x.get("soft_source") or ("soft-unlabelled" if x.get("soft") else "gold-only")] += 1
            n = len(x["options"]); self.options += n
            self.c["nopt"][NOPT(n)] += 1; self.c["qtype_x_nopt"][f"{x['qtype']}|{NOPT(n)}"] += 1
            self.cats.add((x["set"], x["category"])); self.units.add(x["upstream"])

    def report(self) -> dict:
        return {"requests": self.req, "questions": self.q, "tokens_forked": self.tok_fork,
                "tokens_per_question": self.tok_solo, "options": self.options, "task_categories": len(self.cats),
                "units": len(self.units), **{k: dict(v.most_common()) for k, v in self.c.items()}}


def _emit(out, stats: _Stats, split: str, sk: str, rows: list[dict]) -> None:
    for j in range(0, len(rows), MAX_Q):
        chunk = rows[j:j + MAX_Q]
        req = {"rid": f"{split}:{sk}:{j // MAX_Q}", "state_key": sk, "state": chunk[0]["state"],
               "n_tok_state": chunk[0]["n_tok_state"],
               "questions": [{k: v for k, v in x.items() if k not in ("state", "state_key", "n_tok_state", "mini")}
                             for x in chunk]}
        out.write(json.dumps(req, ensure_ascii=False) + "\n")
        stats.add(req)


# ---------------------------------------------------------------------------------------------- check
def check() -> None:
    """Leak checks on the written files. Training = core (mini is a subset of it)."""
    held = {u["unit"]: u for u in json.load(open(OUT / "heldout_units.json", encoding="utf-8"))["held"]}
    train_units, train_sk, train_ids, train_keys = set(), set(), set(), set()
    for l in open(OUT / "core.jsonl", encoding="utf-8"):
        r = json.loads(l)
        train_sk.add(r["state_key"])
        for q in r["questions"]:
            train_units.add(q["upstream"]); train_ids.add(q["id"])
            train_keys |= set(upstream_names(q["set"], q["source"], q["category"])[1])
    mini_bad = sum(1 for l in open(OUT / "mini.jsonl", encoding="utf-8")
                   for q in json.loads(l)["questions"] if q["id"] not in train_ids)
    res = {"heldout_units_in_training": sorted(set(held) & train_units), "mini_questions_not_in_core": mini_bad}
    held_keys = set()
    for split in ("heldout_sel", "heldout_gate", "long_eval", "dev_seen", "cal", "s0_probe"):
        units, sk_hit, id_hit = set(), 0, 0
        for l in open(OUT / f"{split}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            sk_hit += r["state_key"] in train_sk
            for q in r["questions"]:
                units.add(q["upstream"]); id_hit += q["id"] in train_ids
                if split.startswith("heldout"):
                    held_keys |= set(upstream_names(q["set"], q["source"], q["category"])[1])
        res[split] = {"materials_also_in_training": sk_hit, "question_ids_also_in_training": id_hit, "units": len(units)}
        if split.startswith("heldout"):
            res[split]["units_shared_with_training"] = sorted(units & train_units)
            res[split]["units_not_marked_held"] = sorted(u for u in units if held.get(u, {}).get("half") != split)
    sel = {q["upstream"] for l in open(OUT / "heldout_sel.jsonl", encoding="utf-8") for q in json.loads(l)["questions"]}
    gate = {q["upstream"] for l in open(OUT / "heldout_gate.jsonl", encoding="utf-8") for q in json.loads(l)["questions"]}
    res["units_in_both_heldout_halves"] = sorted(sel & gate)
    # names that contain one another across the boundary are listed for a human look (not a failure by itself)
    res["similar_names_across_boundary"] = sorted(
        f"{a} ~ {b}" for a in held_keys if not a.startswith("task:") and len(a) >= 5
        for b in train_keys if not b.startswith("task:") and a != b and (a in b or b in a))
    bad = (res["heldout_units_in_training"] or mini_bad or res["units_in_both_heldout_halves"]
           or any(isinstance(v, dict) and (v["materials_also_in_training"] or v["question_ids_also_in_training"]
                                           or v.get("units_shared_with_training") or v.get("units_not_marked_held"))
                  for v in res.values()))
    res["verdict"] = "FAIL" if bad else "PASS"
    (OUT / "leak_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "groups", "build", "check"])
    step = ap.parse_args().step
    if step == "groups":
        g = groups()
        print(json.dumps({k: g[k] for k in ("units", "strata", "never_held_too_large", "never_held_protected")}, indent=1))
        for u in g["held"]:
            print(f"  {u['half']:13s} {u['stratum']:18s} {u['unit']:40s} rows {u['text']:>7,} long {u['long']:>5,} "
                  f"zh {u['zh']:>6,} sets {','.join(u['sets'])}")
    else:
        {"scan": scan, "build": build, "check": check}[step]()
