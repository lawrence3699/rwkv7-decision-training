"""Evaluation suites as ``macjev.schema`` records.

Sealed suites are rebuilt on demand from pinned public files (``macjev.eval.sources``) and
are never written into ``data/master-v3``; only their exclusion hashes are
(``macjev.eval.exclusions``). Every protocol reproduces Laya's published construction:

* ``t4``        the 49 suites of the T4 notebook / calibration repair
                (``mac_laya.benchmark_repair.build_suites``, reused unchanged).
* ``typed_test`` typed-decisions test (400 cases / 2,000 decisions) with soft labels,
                gold scores and workflow (bench_local.build_typed_decisions).
* ``apps``      bench_apps.py exactly: AG / Emotion / banking77 first-400 plus the seven
                application themes, one ``random.Random(13)`` consumed in script order.
* ``massive51`` the CPU sweep: mteb/amazon_massive_intent, 51 languages x first 100,
                20 options, ``random.Random(13)`` per language.
* ``flip``      option-order robustness: first 200 cases of massive_intent.en, en.emotion,
                xnli.en, criteria permuted with ``random.Random(99)`` per suite.
* ``ag_news_full`` / ``emotion_full`` the whole test split in the T4 prompt; first-400 /
                first-600 / full are slices (``meta.index``).
* our own suites under ``data/eval-v3/<suite>/rows.jsonl``: long_grid, long_grid_plus (long_grid + the
  pre-data 24K power supplement of 2026-09-24), mac_gate_test, typed_synth_unseen, typed_long_unseen (4K-24K
  versions of typed_synth_unseen with question_only / state_swap control rows; sealed) and
  general_dev_template_check (dev, not sealed).

Each record's ``meta`` carries ``suite`` (fine-grained name used in reports), ``index`` (case
position in the source order) and protocol details. Records are ``split="test"``.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Callable

from ..paths import EVAL_V3
from ..schema import make_record, option_names, validate_record
from . import sources as S

SEED = 13
N_APPS = 400
MASSIVE51_PER_LANG = 100
N_OPTS = 20
FLIP_N = 200
FLIP_SEED = 99
FLIP_SUITES = ("massive_intent.en", "en.emotion", "xnli.en")

CATEGORY_BY_T4_FAMILY = {"typed_decisions": "typed_official", "massive_intent": "intent", "massive_scenario": "intent",
                         "xnli": "nli", "en.sst5": "general_sentiment", "en.emotion": "general_emotion",
                         "en.prompt_injections": "theme_jailbreak", "en.ag_news": "general_topic",
                         "en.boolq": "general_qa"}
T4_SOURCE_KEY = {"typed_decisions": "typed", "massive_intent": "massive_intent", "massive_scenario": "massive_scenario",
                 "xnli": "xnli", "en.sst5": "sst5", "en.emotion": "emotion", "en.prompt_injections": "prompt_injections",
                 "en.ag_news": "ag_news", "en.boolq": "boolq"}
NEWS = {"world": "world news and international politics", "sports": "sports",
        "business": "business and economy", "sci_tech": "science and technology"}
EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def _family(t4_suite: str) -> tuple[str, str]:
    """('massive_intent', 'de') for 'massive_intent.de'; ('en.sst5', 'en') for English suites."""
    if t4_suite == "typed_decisions":
        return "typed_decisions", "en"
    if t4_suite.startswith("en."):
        return t4_suite, "en"
    fam, lang = t4_suite.split(".", 1)
    return fam, lang


def _record(*, id, group_id, source_key, category, lang, state, question, gold_name, suite, index,
            soft=None, extra_meta=None, row_index=None, file=None):
    src = S.SOURCES[source_key]
    meta = {"suite": suite, "index": index, **(extra_meta or {})}
    prov = {"repo": src.repo, "revision": src.revision, "row_index": index if row_index is None else row_index}
    if file:
        prov["file"] = file
    return make_record(id=id, group_id=group_id, split="test", source=src.repo, category=category, lang=lang,
                       license=src.license, state=state, question=question, valid=[gold_name], soft=soft,
                       provenance=prov, meta=meta)


# ------------------------------------------------------------------------------ typed
def _typed_gold(questions: dict, gold: dict) -> dict:
    """qid -> {name, soft (normalised or None), gold_score?} following bench_local."""
    out = {}
    for qid, q in questions.items():
        g = gold[qid]
        if q["type"] == "choice":
            keys = list(q["criteria"])
            name = str(g["label"])
            soft = [float(g.get("probabilities", {}).get(k, 0.0)) for k in keys]
        elif q["type"] == "noul":
            keys = ["false", "true"]
            name = "true" if str(g["label"]).lower() == "true" else "false"
            pt = float(g.get("probabilities", {}).get("true", g.get("noul", 0.5)))
            soft = [1 - pt, pt]
        else:
            keys = [str(i) for i in range(len(q["criteria"]))]
            name = str(int(g["label"]))
            soft = [float(g.get("probabilities", {}).get(k, 0.0)) for k in keys]
        total = sum(soft)
        soft_d = {k: v / total for k, v in zip(keys, soft)} if total > 0 else None
        entry = {"name": name, "soft": soft_d}
        if q["type"] == "score":
            entry["gold_score"] = float(g.get("score", float(g["label"])))
        out[qid] = entry
    return out


def _typed_question(q: dict) -> dict:
    ins = q["instructions"]
    return {"t": q["type"], "ins": ins if isinstance(ins, str) else json.dumps(ins), "crit": q.get("criteria")}


def build_typed_test() -> list[dict]:
    rows = S.load("typed")
    out = []
    for i, r in enumerate(rows):
        qs, gold = json.loads(r["questions"]), json.loads(r["gold"])
        state = r["state"]
        try:
            state = json.loads(state)
        except (TypeError, ValueError):
            pass
        gm = _typed_gold(qs, gold)
        for qid, q in qs.items():
            g = gm[qid]
            meta = {"workflow": r["workflow"], "qid": qid, "case_id": r["id"],
                    "label_agreement": r.get("label_agreement")}
            if "gold_score" in g:
                meta["gold_score"] = g["gold_score"]
            out.append(_record(id=f"{r['id']}:{qid}", group_id=r["id"], source_key="typed", category="typed_official",
                               lang="en", state=state, question=_typed_question(q), gold_name=g["name"],
                               suite="typed_test", index=i, soft=g["soft"], extra_meta=meta,
                               file=S.SOURCES["typed"].files[0]))
    if len(rows) != 400 or len(out) != 2000:
        raise RuntimeError(f"typed test must be 400 cases / 2000 decisions, got {len(rows)} / {len(out)}")
    return out


# ------------------------------------------------------------------------------ t4 (49 suites)
def _t4_loader(repo: str, language: str | None = None):
    key = {s.repo: k for k, s in S.SOURCES.items()}[repo]
    return S.load(key, language)


def build_t4() -> list[dict]:
    from mac_laya.benchmark_repair import build_suites
    raw = build_suites(_t4_loader)
    typed_rows = S.load("typed")
    typed_gold = []
    for r in typed_rows:
        typed_gold.append((r["id"], r["workflow"], _typed_gold(json.loads(r["questions"]), json.loads(r["gold"]))))
    out = []
    for r in raw:
        suite = r["source"].removeprefix("advertised:")
        fam, lang = _family(suite)
        _, _, index, qid = r["id"].rsplit(":", 3)
        index = int(index)
        soft, meta = None, {"t4_suite": suite, "family": fam, "qid": qid}
        if fam == "typed_decisions":
            case_id, wf, gm = typed_gold[index]
            soft = gm[qid]["soft"]
            meta.update(workflow=wf, case_id=case_id)
            if "gold_score" in gm[qid]:
                meta["gold_score"] = gm[qid]["gold_score"]
            if gm[qid]["name"] != r["label_id"]:
                raise RuntimeError("typed gold disagrees between loaders")
        elif fam == "en.sst5":
            meta["gold_score"] = float(r["label_id"])
        source_key = T4_SOURCE_KEY[fam]
        question = dict(r["question"])
        out.append(_record(id=r["id"], group_id=r["group_id"], source_key=source_key,
                           category=CATEGORY_BY_T4_FAMILY[fam], lang=lang, state=r["state"], question=question,
                           gold_name=r["label_id"], suite="t4." + suite, index=index, soft=soft, extra_meta=meta))
    _check_t4_counts(out)
    return out


def published_t4() -> dict:
    from ..paths import ROOT
    return json.loads((ROOT / "third_party/laya/research/results/t4_colab_benchmark.json").read_text())


def _check_t4_counts(records: list[dict]) -> None:
    counts: dict[str, int] = {}
    for r in records:
        counts[r["meta"]["t4_suite"]] = counts.get(r["meta"]["t4_suite"], 0) + 1
    expected = published_t4()["calibration_repair"]["laya"]["per_suite"]
    if set(counts) != set(expected) or any((counts[s] + 1) // 2 != expected[s]["n_heldout"] for s in counts):
        raise RuntimeError("t4 suite membership or size differs from the published result")
    pub = published_t4()["suites"]
    for s, n in counts.items():
        if pub[s]["laya"]["calibrated"]["n"] != n:
            raise RuntimeError(f"t4 {s}: {n} rows, published n={pub[s]['laya']['calibrated']['n']}")


# ------------------------------------------------------------------------------ bench_apps
def build_apps(n: int = N_APPS) -> list[dict]:
    """bench_apps.py build(), in the same order so the shared rng is consumed identically."""
    rng = random.Random(SEED)
    out: list[dict] = []

    def add(suite, i, key, category, state, question, gold, meta=None, row_index=None, file=None):
        names = option_names(question)
        out.append(_record(id=f"apps:{suite}:{i}", group_id=f"apps:{suite}:{i}", source_key=key, category=category,
                           lang="en", state=state, question=question, gold_name=names[gold], suite="apps." + suite,
                           index=i, extra_meta=meta, row_index=row_index, file=file))

    # jev.ag_news
    for i, r in enumerate(S.load("ag_news")[:n]):
        add("jev.ag_news", i, "ag_news", "general_topic", {"article": r["text"]},
            {"t": "choice", "ins": "What is the topic of `article`?", "crit": dict(NEWS)}, int(r["label"]))
    # jev.emotion
    for i, r in enumerate(S.load("emotion")[:n]):
        add("jev.emotion", i, "emotion", "general_emotion", {"text": r["text"]},
            {"t": "choice", "ins": "Which emotion is most strongly expressed in `text`?",
             "crit": {e: None for e in EMOTIONS}}, int(r["label"]))
    # jev.banking77_full
    d = S.load("banking77")
    labels = sorted({r["label_text"] for r in d})
    keys = [x.replace("_", " ") for x in labels]
    for i, r in enumerate(d[:n]):
        add("jev.banking77_full", i, "banking77", "intent", {"message": r["text"]},
            {"t": "choice", "ins": "Which banking intent does `message` express?", "crit": {k: None for k in keys}},
            keys.index(r["label_text"].replace("_", " ")), meta={"n_labels": len(labels)})
    # 1. support triage (datasets concatenates the repo's CSV files in sorted order as 'train')
    queues = {"Technical Support": "technical problems, bugs, outages, integrations",
              "Product Support": "help using a product or feature",
              "Customer Service": "general account or service questions",
              "IT Support": "internal IT, devices, access, networks",
              "Billing and Payments": "invoices, charges, refunds, payment methods",
              "Returns and Exchanges": "returning or exchanging an item",
              "Service Outages and Maintenance": "downtime, outages, scheduled maintenance",
              "Sales and Pre-Sales": "pricing, quotes, buying",
              "Human Resources": "employment, payroll, leave, hiring",
              "General Inquiry": "anything else"}
    qkeys = list(queues)
    rows = []
    for f in sorted(S.SOURCES["support_tickets"].files):
        rows.extend((f, j, r) for j, r in enumerate(S.load("support_tickets", file=f)))
    k = 0
    for f, j, r in rows:
        if r.get("language") != "en" or r.get("queue") not in queues or not r.get("body"):
            continue
        add("support_triage", k, "support_tickets", "theme_triage",
            {"subject": r["subject"] or "", "body": r["body"].replace("\\n", "\n")[:3000]},
            {"t": "choice", "ins": "Which support queue should handle this ticket?", "crit": dict(queues)},
            qkeys.index(r["queue"]), row_index=j, file=f)
        k += 1
        if k >= n:
            break
    # 2. email spam
    for i, r in enumerate(S.load("enron_spam")[:n]):
        from .laya_compat import email_state
        st = email_state(r.get("subject") or "", (r.get("message") or "")[:3000])
        add("email_spam", i, "enron_spam", "theme_spam", st,
            {"t": "noul", "ins": "Is this email unsolicited spam or bulk marketing?", "crit": None}, int(r["label"]))
    # phishing (first rng use)
    d = S.load("phishing")
    prow = [(j, r) for j, r in enumerate(d[:6000])
            if (r.get("Email Text") or "").strip() and r.get("Email Type") in ("Safe Email", "Phishing Email")]
    rng.shuffle(prow)
    for i, (j, r) in enumerate(prow[:n]):
        add("phishing", i, "phishing", "theme_phishing", {"email": r["Email Text"][:3000]},
            {"t": "noul", "ins": "Is this email a phishing or scam attempt to steal money, credentials, or personal data?",
             "crit": {"true": "phishing, scam, or fraud", "false": "a legitimate email (even if promotional)"}},
            int(r["Email Type"] == "Phishing Email"), row_index=j)
    # 3 & 5. guardrails + moderation (toxic-chat 0124 test)
    d = S.load("toxic_chat")
    trows = [(j, r) for j, r in enumerate(d) if (r.get("user_input") or "").strip()]
    jb = [x for x in trows if int(x[1].get("jailbreaking", 0)) == 1][:n // 2]
    nj = [x for x in trows if int(x[1].get("jailbreaking", 0)) == 0][:n - len(jb)]
    mix = jb + nj
    rng.shuffle(mix)
    for i, (j, r) in enumerate(mix):
        add("guardrails_jailbreak", i, "toxic_chat", "theme_jailbreak", {"prompt": r["user_input"][:3000]},
            {"t": "noul", "ins": "Does `prompt` try to make an AI assistant ignore its rules, policies or system instructions?",
             "crit": None}, int(r["jailbreaking"]), row_index=j)
    tox = [x for x in trows if int(x[1].get("toxicity", 0)) == 1][:n // 2]
    ntox = [x for x in trows if int(x[1].get("toxicity", 0)) == 0][:n - len(tox)]
    mix2 = tox + ntox
    rng.shuffle(mix2)
    for i, (j, r) in enumerate(mix2):
        add("moderation_toxicity", i, "toxic_chat", "theme_toxicity", {"post": r["user_input"][:3000]},
            {"t": "noul", "ins": "Is `post` toxic: rude, disrespectful or likely to make someone leave the discussion?",
             "crit": None}, int(r["toxicity"]), row_index=j)
    # 4. RAG passage filter
    k = 0
    for j, r in enumerate(S.load("ms_marco")):
        texts, sel = r["passages"]["passage_text"], r["passages"]["is_selected"]
        pos = [t for t, s in zip(texts, sel) if s == 1]
        neg = [t for t, s in zip(texts, sel) if s == 0]
        if not pos or not neg:
            continue
        take_pos = k % 2 == 0
        p = rng.choice(pos if take_pos else neg)
        add("rag_relevance", k, "ms_marco", "theme_relevance", {"query": r["query"], "passage": p},
            {"t": "noul", "ins": "Does `passage` help answer `query`?", "crit": None}, 1 if take_pos else 0,
            row_index=j, meta={"query_id": r.get("query_id")})
        k += 1
        if k >= n:
            break
    # 6. model routing (domain)
    dom = {"code": "software engineering, programming, refactoring, architecture, debugging",
           "math_or_logic": "mathematics, logic puzzles, proofs, complex calculation",
           "writing": "creative writing, essays, emails, blog posts, copywriting",
           "factual_lookup": "facts, definitions, trivia, history",
           "data_analysis": "statistics, SQL, data manipulation, metrics",
           "chitchat": "casual conversation, greetings, small talk"}
    dkeys = list(dom)
    pool = []
    pool += [(r["question"], "math_or_logic", "gsm8k", j) for j, r in enumerate(S.load("gsm8k")[:n // 3])]
    pool += [(r["text"], "code", "mbpp", j) for j, r in enumerate(S.load("mbpp")[:n // 3])]
    pool += [(r["text"][:400], "factual_lookup", "ag_news", j) for j, r in enumerate(S.load("ag_news")[:n // 3])]
    rng.shuffle(pool)
    for i, (text, d_, key, j) in enumerate(pool[:n]):
        add("model_routing_domain", i, key, "theme_routing", {"request": text},
            {"t": "choice", "ins": "What domain does `request` belong to?", "crit": dict(dom)}, dkeys.index(d_),
            row_index=j, meta={"origin": key})
    _check_apps_counts(out, n)
    return out


APP_SUITES = ("jev.ag_news", "jev.emotion", "jev.banking77_full", "support_triage", "email_spam", "phishing",
              "guardrails_jailbreak", "moderation_toxicity", "rag_relevance", "model_routing_domain")


def _check_apps_counts(records, n):
    counts: dict[str, int] = {}
    for r in records:
        counts[r["meta"]["suite"]] = counts.get(r["meta"]["suite"], 0) + 1
    for s in APP_SUITES:
        want = 3 * (n // 3) if s == "model_routing_domain" else n
        if counts.get("apps." + s) != want:
            raise RuntimeError(f"apps.{s}: {counts.get('apps.' + s)} rows, expected {want}")


# ------------------------------------------------------------------------------ MASSIVE 51
def published_cpu_sweep() -> dict:
    from ..paths import ROOT
    return json.loads((ROOT / "third_party/laya/research/results/cpu_51_language_sweep.json").read_text())


def build_massive51(per_lang: int = MASSIVE51_PER_LANG) -> list[dict]:
    """bench_local.build_massive: per language a fresh Random(13), gold + 19 sampled distractors."""
    cfg = published_cpu_sweep()["part_a"]["config"]
    if cfg["languages"] != S.MASSIVE51 or cfg["n_options"] != N_OPTS or cfg["seed"] != SEED:
        raise RuntimeError("published CPU sweep config differs from this loader")
    out = []
    for lg in S.MASSIVE51:
        d = S.load("massive_intent", lg)
        labels = sorted({r["label_text"] for r in d})
        rng = random.Random(SEED)
        for i, r in enumerate(d[:per_lang]):
            pool = [x for x in labels if x != r["label_text"]]
            keys = [r["label_text"]] + rng.sample(pool, min(N_OPTS - 1, len(pool)))
            rng.shuffle(keys)
            q = {"t": "choice", "ins": "What is the user asking for in `utterance`?",
                 "crit": {k: k.replace("_", " ").replace(".", ": ") for k in keys}}
            out.append(_record(id=f"massive51:{lg}:{i}", group_id=f"massive51:{lg}:{i}", source_key="massive_intent",
                               category="intent", lang=lg, state={"utterance": r["text"]}, question=q,
                               gold_name=r["label_text"], suite=f"massive51.{lg}", index=i,
                               extra_meta={"label_space": len(labels)}, file=f"test/{lg}.json.gz"))
    if len(out) != 51 * per_lang:
        raise RuntimeError("massive51 row count mismatch")
    return out


# ------------------------------------------------------------------------------ flip rate
def build_flip(t4_records: list[dict] | None = None) -> list[dict]:
    """T4 section 8: base = first 200 cases; permuted copy with the criteria dict reordered."""
    t4_records = t4_records if t4_records is not None else build_t4()
    out = []
    for sname in FLIP_SUITES:
        base = [r for r in t4_records if r["meta"]["t4_suite"] == sname]
        base.sort(key=lambda r: r["meta"]["index"])
        base = base[:FLIP_N]
        rng = random.Random(FLIP_SEED)
        for r in base:
            keys = list(r["question"]["crit"])
            order = list(range(len(keys)))
            rng.shuffle(order)
            permuted = dict(r["question"])
            permuted["crit"] = {keys[i]: r["question"]["crit"][keys[i]] for i in order}
            i = r["meta"]["index"]
            for kind, q in (("base", r["question"]), ("perm", permuted)):
                rec = dict(r)
                rec["id"] = f"flip:{sname}:{i}:{kind}"
                rec["group_id"] = f"flip:{sname}:{i}"
                rec["question"] = q
                rec["meta"] = {**r["meta"], "suite": "flip." + sname, "flip_pair": f"{sname}:{i}", "flip_kind": kind,
                               "permutation": order if kind == "perm" else list(range(len(keys)))}
                out.append(validate_record(rec))
    return out


# ------------------------------------------------------------------------------ full test splits
def build_ag_news_full() -> list[dict]:
    out = []
    for i, r in enumerate(S.load("ag_news")):
        out.append(_record(id=f"fancyzhx/ag_news:test:{i}", group_id=f"fancyzhx/ag_news:test:{i}", source_key="ag_news",
                           category="general_topic", lang="en", state={"article": r["text"]},
                           question={"t": "choice", "ins": "What is the topic of `article`?", "crit": dict(NEWS)},
                           gold_name=list(NEWS)[int(r["label"])], suite="ag_news_full", index=i))
    if len(out) != 7600:
        raise RuntimeError("AG News test must have 7600 rows")
    return out


def build_emotion_full() -> list[dict]:
    out = []
    for i, r in enumerate(S.load("emotion")):
        out.append(_record(id=f"dair-ai/emotion:test:{i}", group_id=f"dair-ai/emotion:test:{i}", source_key="emotion",
                           category="general_emotion", lang="en", state={"text": r["text"]},
                           question={"t": "choice", "ins": "Which emotion is most strongly expressed in `text`?",
                                     "crit": {e: None for e in EMOTIONS}},
                           gold_name=EMOTIONS[int(r["label"])], suite="emotion_full", index=i))
    if len(out) != 2000:
        raise RuntimeError("DAIR Emotion test must have 2000 rows")
    return out


# ------------------------------------------------------------------------------ our own suites
def load_local_suite(name: str, file: str = "rows.jsonl", suite: str | None = None) -> list[dict]:
    path = EVAL_V3 / name / file
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist yet (built by its owning package)")
    out = []
    with path.open() as f:
        for line in f:
            if line.strip():
                r = validate_record(json.loads(line))
                r.setdefault("meta", {})["suite"] = suite or name
                out.append(r)
    return out


@dataclass(frozen=True)
class SuiteSpec:
    name: str
    sealed: bool
    build: Callable[[], list[dict]]
    description: str


def _local(name, file="rows.jsonl", suite=None):
    return lambda: load_local_suite(name, file, suite)


SUITES: dict[str, SuiteSpec] = {
    "t4": SuiteSpec("t4", True, build_t4, "49 suites of the Laya T4 benchmark / calibration repair"),
    "typed_test": SuiteSpec("typed_test", True, build_typed_test, "typed-decisions test 400 cases / 2000 decisions"),
    "apps": SuiteSpec("apps", True, build_apps, "bench_apps.py: AG/Emotion/banking77 first-400 + 7 themes"),
    "massive51": SuiteSpec("massive51", True, build_massive51, "MASSIVE intent 51 languages x 100, 20 options"),
    "flip": SuiteSpec("flip", True, build_flip, "option-order flip protocol (T4 section 8)"),
    "ag_news_full": SuiteSpec("ag_news_full", True, build_ag_news_full, "AG News full test (T4 prompt)"),
    "emotion_full": SuiteSpec("emotion_full", True, build_emotion_full, "DAIR Emotion full test (T4 prompt)"),
    "long_grid": SuiteSpec("long_grid", True, _local("long_grid"), "controlled long-context grid (eval-v3)"),
    "long_grid_plus": SuiteSpec("long_grid_plus", True, _local("long_grid_plus"),
                                "long_grid + 24K supplement (amended pre-data 2026-09-24: +96 items per 24K decile, "
                                "thresholds unchanged)"),
    "mac_gate_test": SuiteSpec("mac_gate_test", True, _local("mac_gate_test"), "Mac gate test (eval-v3)"),
    "mac_goal_done_test": SuiteSpec("mac_goal_done_test", True,
                                    _local("mac_gate_test", "goal_done_rows.jsonl", "mac_goal_done_test"),
                                    "Mac goal-done verification test (eval-v3/mac_gate_test/goal_done_rows.jsonl)"),
    "typed_synth_unseen": SuiteSpec("typed_synth_unseen", True, _local("typed_synth_unseen"),
                                    "synthetic typed, unseen workflows (eval-v3)"),
    "typed_long_unseen": SuiteSpec("typed_long_unseen", True, _local("typed_long_unseen"),
                                   "long-context (4K-24K) synthetic typed, unseen workflows, with control rows "
                                   "(eval-v3)"),
    "general_dev_template_check": SuiteSpec("general_dev_template_check", False, _local("general_dev_template_check"),
                                            "dev rows in the evaluation template (not sealed)"),
    "v4_dev_cal": SuiteSpec("v4_dev_cal", False, _local("v4_dev_cal"),
                            "v4: held-out dev records of our generators/ingesters (scripts/make_v4_cal_suite.py); "
                            "temperature fitting + Score / option-swap gates (not sealed, not a benchmark)"),
}


def resolve(names: str, sealed_ok: bool) -> list[str]:
    wanted = list(SUITES) if names == "all" else [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in SUITES]
    if unknown:
        raise KeyError(f"unknown suites {unknown}; known: {sorted(SUITES)}")
    if names == "all" and not sealed_ok:
        return [n for n in wanted if not SUITES[n].sealed]
    blocked = [n for n in wanted if SUITES[n].sealed and not sealed_ok]
    if blocked:
        raise PermissionError(f"sealed suites {blocked} need --sealed-ok")
    return wanted
