"""Official-train additions of ft-corpus-v4 (2026-11-29; DECISIONS of that day): adapters that turn the TRAIN split of
eight public datasets into J5 text-pool rows under data/pool-j5/ingest-v4/<name>/train.jsonl.

    python scripts/j5/ingest_official_v4.py arc | medmcqa | winogrande | esci | mabsa | goemotions | apibank | metamath | all
                                            [--limit N] [--workers 6] [--no-gates]

Every adapter reads a train split only and hands its records to `ingest_lib.run_ingest`: licence whitelist, names that
are never trained on, Decision Index public-suite hashes, the v4 contamination gates, isolation from the pool's dev /
cal materials, duplicates against the whole pool (text-v1 + data/pool-j5/ingest + the sets written here). Isolation
from the evaluation splits of head-corpus-v3 by TEXT (the same sentence under another rendering) is the corpus
builder's job (scripts/j5/ft/build_corpus_v4.py), which also thins every set to its token budget.

What is deliberately NOT taken (counted in each manifest):
  * `cais/mmlu` auxiliary_train as such. Its eight source files are RACE (87,716 of 99,842 rows; RACE is for
    non-commercial research only), OpenBookQA (4,956; no licence stated for the data: the card says "unknown", the
    Apache-2.0 of its GitHub repo covers the code), MCTest (1,477; research licence), a set of law questions of
    unstated origin (1,115) and ARC (the rest; CC BY-SA 4.0). Only ARC passes the licence whitelist, so ARC is read
    from its own repo, train split, minus every question that also occurs in an ARC test / validation split or in an
    MMLU test / validation / dev split (the leaderboard counts 15 ARC test rows that are duplicated in ARC train).
  * M-ABSA `restaurant` and `laptop`: their sentences and category names are those of the ACOS benchmark (SemEval-16
    restaurants, the ACOS laptop set), whose test split is scored by the leaderboard and cannot be told apart here.
  * API-Bank: the three `*-api-train.json` files only (the generated training dialogues). `test-data/` and the
    `*-response-train.json` files are never opened. The project's list of names that are never trained on contains
    "api-bank" (the v4 data contract dropped the whole repo); the user's instruction of 2026-11-29 asks for its
    training part, so this one adapter passes that name through `allow_forbidden` and the manifest says so.
"""
from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import pickle
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "head"))
import ingest_lib as L  # noqa: E402
import ingest_sources as S  # noqa: E402

OLD_INGEST = L.INGEST
L.INGEST = L.POOL / "ingest-v4"                       # the new sets live apart: head-corpus-v2/v3 keep reading the old ones
DL = L.ROOT / "data/_dl"
HF = DL / "hf"
CLASSA = L.ROOT / "data/synth-v4/classA"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NORM = re.compile(r"[\W_]+")


def _earlier(skip: str) -> set:
    rows = set()
    for d in (OLD_INGEST, L.INGEST):
        for p in sorted(d.glob("*/keys.pkl")):
            if p.parent.name != skip and not p.parent.name.startswith("_"):
                rows |= pickle.loads(p.read_bytes())
    return rows


L.earlier_ingest_keys = _earlier                       # duplicates are checked against the old AND the new sets


def norm(s) -> str:
    return _NORM.sub("", str(s).lower())


def frac(key: str, salt: str) -> float:
    return L.stable_fraction(key, salt)


def pick(seq, key: str, salt: str):
    return seq[int(frac(key, salt) * len(seq)) % len(seq)]


def shuffled(seq, key: str, salt: str) -> list:
    return sorted(seq, key=lambda x: frac(f"{key}|{x!r}", salt))


def lettered(texts: list[str]) -> dict:
    return {LETTERS[i]: t for i, t in enumerate(texts)}


def parquet_rows(pattern: str, columns=None):
    for p in sorted(glob.glob(str(pattern), recursive=True)):
        yield from S.iter_parquet(p, columns)


# ====================================================================================================== 1. ARC (train)
ARC_INS = ("Which option answers the question?", "Choose the correct answer.", "Select the best answer to the question.",
           "Which of the options is correct?", "Pick the right answer.")


def arc(skips, limit=None):
    ban = set()                                        # questions of splits that are scored somewhere: exclusion only
    for pat in ("allenai__ai2_arc/**/test-*.parquet", "allenai__ai2_arc/**/validation-*.parquet",
                "cais__mmlu/all/test-*.parquet", "cais__mmlu/all/validation-*.parquet", "cais__mmlu/all/dev-*.parquet"):
        for r in parquet_rows(HF / pat, ["question"]):
            ban.add(norm(r["question"]))
    seen, n = set(), 0
    for sub in ("ARC-Easy", "ARC-Challenge"):
        for r in parquet_rows(HF / f"allenai__ai2_arc/{sub}/train-*.parquet"):
            n += 1
            if limit and n > limit:
                return
            q, texts, labels = r["question"].strip(), [t.strip() for t in r["choices"]["text"]], list(r["choices"]["label"])
            if norm(q) in ban:
                skips["question_also_in_a_scored_split"] += 1
                continue
            if r["answerKey"] not in labels or len(set(map(norm, texts))) != len(texts) or not 3 <= len(texts) <= 5:
                skips["bad_options"] += 1
                continue
            key = norm(q) + "|" + "|".join(sorted(map(norm, texts)))
            if key in seen:
                skips["duplicate_in_train"] += 1
                continue
            seen.add(key)
            gold = LETTERS[labels.index(r["answerKey"])]
            inline = frac(r["id"], "arc-layout") < 0.6
            yield S.record(rid=f"o4:arc:{r['id']}", group=f"o4:arc:{r['id']}", source=f"allenai/ai2_arc ({sub}, train)",
                           category="official/arc_science", lang="en", licence="cc-by-sa-4.0",
                           state={} if inline else {"science_question": q},
                           qtype="choice", ins=q if inline else pick(ARC_INS, r["id"], "arc-ins"), crit=lettered(texts),
                           valid=[gold], soft=None, meta={"label_method": "source", "subset": sub, "split": "train"})


# ==================================================================================================== 2. MedMCQA (train)
MED_TARGET = 46000
MED_INS = ("Choose the correct answer to the question.", "Which option is correct?", "Select the best answer.",
           "Answer the medical question by choosing one option.", "Which of the options answers `question`?")


def medmcqa(skips, limit=None):
    n = 0
    for r in parquet_rows(HF / "openlifescienceai__medmcqa/data/train-*.parquet",
                          ["id", "question", "opa", "opb", "opc", "opd", "cop", "choice_type", "subject_name", "topic_name"]):
        n += 1
        if limit and n > limit:
            return
        if frac(r["id"], "med") >= MED_TARGET / 182822:
            skips["not_sampled"] += 1
            continue
        q = (r["question"] or "").strip()
        texts = [str(r[k] or "").strip() for k in ("opa", "opb", "opc", "opd")]
        if len(q) < 12 or any(not t for t in texts) or len(set(map(norm, texts))) != 4 or r["cop"] not in (0, 1, 2, 3):
            skips["bad_question_or_options"] += 1
            continue
        inline = frac(r["id"], "med-layout") < 0.5
        state = {} if inline else {k: v for k, v in (("subject", r["subject_name"]), ("topic", r["topic_name"]), ("question", q)) if v}
        yield S.record(rid=f"o4:medmcqa:{r['id']}", group=f"o4:medmcqa:{r['id']}", source="openlifescienceai/medmcqa (train)",
                       category="official/medmcqa", lang="en", licence="apache-2.0", state=state, qtype="choice",
                       ins=q if inline else pick(MED_INS, r["id"], "med-ins"), crit=lettered(texts), valid=[LETTERS[r["cop"]]],
                       soft=None, meta={"label_method": "source", "subject": r["subject_name"], "choice_type": r["choice_type"]})


# ============================================================================================== 3. WinoGrande (train_xl)
WG_ZIP = DL / "raw/winogrande_1.1.zip"
WG_MEMBERS = ("winogrande_1.1/train_xl.jsonl", "winogrande_1.1/train_xl-labels.lst")     # dev / test are never opened
WG_INS = ("Which option fills the blank `_` so that the sentence makes sense?", "Fill the gap in the sentence with the option that fits.",
          "Choose the word or phrase that belongs in the blank.", "Which candidate does the blank `_` refer to?",
          "Pick the option that correctly completes the sentence.")
_WORD = re.compile(r"[a-z']+")
_STOP = frozenset("a an the and or but if then so because as of to in on at by for with from into is are was were be been "
                  "it its his her their he she they them this that had has have not".split())


def _content(sentence: str) -> frozenset:
    return frozenset(w for w in _WORD.findall(sentence.lower()) if w not in _STOP)


def winogrande(skips, limit=None):
    used, dev_sets = set(), []
    for part in ("train", "dev"):                      # clusters the pool already holds (and its held-out slice)
        with open(CLASSA / "winogrande_train" / f"{part}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                used.add(r["group_id"].split(":", 1)[1])
                if part == "dev":
                    dev_sets.append(_content(r["provenance"].get("sentence") or json.dumps([r["state"], r["question"]])))
    by_word = collections.defaultdict(list)
    for i, s in enumerate(dev_sets):
        for w in s:
            by_word[w].append(i)
    with zipfile.ZipFile(WG_ZIP) as z:
        rows = [json.loads(l) for l in z.read(WG_MEMBERS[0]).decode("utf-8").splitlines() if l.strip()]
        labels = z.read(WG_MEMBERS[1]).decode("utf-8").split()
    if len(rows) != len(labels):
        raise SystemExit("winogrande: rows and labels differ in number")
    for n, (r, lab) in enumerate(zip(rows, labels), 1):
        if limit and n > limit:
            return
        stem = r["qID"].rsplit("-", 1)[0]
        if stem in used:
            skips["cluster_already_in_the_pool_or_its_dev"] += 1
            continue
        if lab not in ("1", "2") or r["sentence"].count("_") != 1 or norm(r["option1"]) == norm(r["option2"]):
            skips["bad_row"] += 1
            continue
        c = _content(r["sentence"])
        cand = collections.Counter(i for w in c for i in by_word.get(w, ()))
        if any(k / max(1, len(c | dev_sets[i])) >= 0.8 for i, k in cand.items()):
            skips["near_duplicate_of_a_held_out_sentence"] += 1
            continue
        o1, o2 = r["option1"].strip(), r["option2"].strip()
        style = int(frac(r["qID"], "wg-layout") * 3)
        if style == 0:                                 # the candidates are the option names
            state, ins, crit, valid = r["sentence"], pick(WG_INS, r["qID"], "wg-ins"), {o1: None, o2: None}, [o1 if lab == "1" else o2]
        elif style == 1:                               # lettered candidates, sentence as a field
            state, ins = {"sentence_with_blank": r["sentence"]}, pick(WG_INS, r["qID"], "wg-ins")
            crit, valid = {"a": o1, "b": o2}, ["a" if lab == "1" else "b"]
        else:                                          # no material: the sentence is in the instruction
            state, ins = {}, f"{pick(WG_INS, r['qID'], 'wg-ins')} Sentence: {r['sentence']}"
            crit, valid = {"a": o1, "b": o2}, ["a" if lab == "1" else "b"]
        yield S.record(rid=f"o4:winogrande:{r['qID']}", group=f"winogrande:{stem}", source="allenai/winogrande (train_xl)",
                       category="official/winogrande_fill", lang="en", licence="cc-by-2.0", state=state, qtype="choice", ins=ins,
                       crit=crit, valid=valid, soft=None, meta={"label_method": "source", "qID": r["qID"], "layout": style})


# =========================================================================================================== 4. ESCI (train)
ESCI_TARGET_Q = 66000
ESCI_ITEMS = 5                                         # listings per multi-listing request
ESCI_INS = ("How well does listing `{item}` match the shopper's search?", "Classify result `{item}` for this search.",
            "Is `{item}` an exact match, a substitute, a complement, or irrelevant to the search?",
            "Judge the relevance of `{item}` to `search`.")
ESCI_PICK = ("Which listing is an exact match for the search?", "Pick the result that exactly matches what the shopper searched for.",
             "Which of the results is the exact match for `search`?")


def esci(skips, limit=None):
    sys.path.insert(0, str(L.ROOT / "src"))
    from macjev.v4data import classa_esci_train as E
    import build_head_corpus_v2 as v2                  # the pool's own rule for which groups sit in calibration
    used_examples, used_queries = set(), collections.Counter()
    with open(CLASSA / "esci_train" / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)["provenance"]
            used_examples.update(p["example_ids"]); used_queries[int(p["query_id"])] += 1
    mirror = {n: L.ROOT / "data/downloads" / "tasksource--esci" / E.MIRROR_REVISION / n for n in E.MIRROR_FILES}
    official = E.load_official_train(E.official_dir() / E.OFFICIAL_EXAMPLES)     # row filter split == 'train'
    rows = E.load_mirror(mirror)
    kept = E.filter_rows(rows, official, skips)
    per_loc = E.group_queries(kept, skips)
    quota = {loc: int(ESCI_TARGET_Q * share) for loc, share in E.LOCALE_SHARE.items()}
    made, n = collections.Counter(), 0
    for loc, queries in per_loc.items():
        for qid, ps in queries:
            if made[loc] >= quota.get(loc, 0):
                break
            n += 1
            if limit and n > limit:
                return
            gid = E.group_of(qid)
            if E.is_dev(qid):
                skips["held_out_query_cluster"] += 1
                continue
            if v2.h64("cal2", gid) % 100 < v2.CAL_PCT:
                skips["query_in_the_calibration_slice"] += 1
                continue
            ps = [p for p in ps if int(p["example_id"]) not in used_examples]
            seen_t, uniq = set(), []
            for p in shuffled(ps, str(qid), "esci-prod"):
                t = norm(E.clean(p["product_title"]))
                if t and t not in seen_t:
                    seen_t.add(t); uniq.append(p)
            if len(uniq) < 2:
                skips["query_with_too_few_unused_listings"] += 1
                continue
            lang, store = E.LOCALE_LANG[loc], E.LOCALE_MARKET[loc]
            names = shuffled(list(E.LABELS.values()), str(qid), "esci-names")
            crit = {nm: pick(E.LABEL_DESC[nm], f"{qid}{nm}", "esci-desc") for nm in names}
            if frac(str(qid), "esci-form") < 0.5:      # one request: several listings, one question per listing
                chosen = uniq[:ESCI_ITEMS]
                keys = E.ITEM_KEYS[:len(chosen)]
                state = {"store": store, "search": chosen[0]["query"],
                         "results": [{"item": k, **E.listing(p, full=False)} for k, p in zip(keys, chosen)]}
                for k, p in zip(keys, chosen):
                    made[loc] += 1
                    yield S.record(rid=f"o4:esci:q{qid}.m.{p['example_id']}", group=gid, source="tasksource/esci (ESCI official train)",
                                   category="official/esci_shopping", lang=lang, licence="apache-2.0", state=state, qtype="choice",
                                   ins=pick(ESCI_INS, f"{qid}{k}", "esci-ins").format(item=k), crit=crit,
                                   valid=[E.LABELS[E.SOURCE_LABEL[p["esci_label"]]]], soft=None,
                                   meta={"label_method": "source", "task": "esci_label_multi", "query_id": qid,
                                         "example_id": int(p["example_id"]), "locale": loc})
                exact = [k for k, p in zip(keys, chosen) if p["esci_label"] == "Exact"]
                if len(exact) == 1 and len(chosen) >= 3:
                    made[loc] += 1
                    yield S.record(rid=f"o4:esci:q{qid}.pick", group=gid, source="tasksource/esci (ESCI official train)",
                                   category="official/esci_shopping", lang=lang, licence="apache-2.0", state=state, qtype="choice",
                                   ins=pick(ESCI_PICK, str(qid), "esci-pick"),
                                   crit={k: E.clip(E.clean(p["product_title"]), 40) for k, p in zip(keys, chosen)},
                                   valid=exact, soft=None,
                                   meta={"label_method": "source", "task": "esci_pick_exact", "query_id": qid, "locale": loc})
            else:                                      # single listing with its details, one question
                for p in uniq[:3]:
                    made[loc] += 1
                    yield S.record(rid=f"o4:esci:q{qid}.s.{p['example_id']}", group=gid, source="tasksource/esci (ESCI official train)",
                                   category="official/esci_shopping", lang=lang, licence="apache-2.0",
                                   state={"store": store, "search": p["query"], "listing": E.listing(p, full=True)}, qtype="choice",
                                   ins=pick(E.LABEL_INS, f"{qid}{p['example_id']}", "esci-ins1"), crit=crit,
                                   valid=[E.LABELS[E.SOURCE_LABEL[p["esci_label"]]]], soft=None,
                                   meta={"label_method": "source", "task": "esci_label", "query_id": qid,
                                         "example_id": int(p["example_id"]), "locale": loc})


# ========================================================================================================= 5. M-ABSA (train)
MABSA = HF / "Multilingual-NLP__M-ABSA"
MABSA_DOMAINS = ("coursera", "hotel", "phone", "sight", "food")     # restaurant / laptop: the ACOS benchmark's own sentences
MABSA_LANGS = ("en", "zh", "ja", "ko", "de", "es", "fr", "pt", "ru", "ar", "hi", "id", "vi", "th", "tr", "nl", "sv", "da", "hr", "sk", "sw")
MABSA_LANG_W = {"en": 5.0, "zh": 3.0, "ja": 1.5, "ko": 1.5, "de": 1.0, "es": 1.0, "fr": 1.0}      # the rest 0.6 each
MABSA_PER_SENTENCE = 3                                 # languages one source sentence is taken in
MABSA_SUBJECT = {"coursera": "an online course", "hotel": "a hotel", "phone": "a phone purchase", "sight": "a recorded lecture",
                 "food": "a food product"}
_POL = {"positive": "positive", "pos": "positive", "negative": "negative", "neg": "negative", "neutral": "neutral", "neu": "neutral"}


def _cat_name(c: str) -> str:
    return re.sub(r"\s+", " ", c.replace("#", ": ").replace("_", " ")).strip().lower()


def mabsa(skips, limit=None):
    n = 0
    for dom in MABSA_DOMAINS:
        files = {lang: open(MABSA / dom / lang / "train.txt", encoding="utf-8").read().splitlines() for lang in MABSA_LANGS}
        if len({len(v) for v in files.values()}) != 1:
            raise SystemExit(f"M-ABSA {dom}: the languages are not line-aligned")
        parsed = {}
        for lang, lines in files.items():
            out = []
            for l in lines:
                try:
                    s, t = l.rsplit("####", 1)
                    tr = [(str(a).strip(), _cat_name(str(c)), _POL.get(str(p).strip().lower())) for a, c, p in ast.literal_eval(t)]
                except (ValueError, SyntaxError):
                    out.append(None); continue
                out.append((s.strip(), tr))
            parsed[lang] = out
        cats = sorted({c for row in parsed["en"] if row for _, c, _ in row[1]})
        for i in range(len(files["en"])):
            key = f"{dom}:{i}"
            w = sorted(MABSA_LANGS, key=lambda g: -MABSA_LANG_W.get(g, 0.6) / (1e-9 + frac(key + g, "mabsa-lang")))    # weighted, no replacement
            for lang in w[:MABSA_PER_SENTENCE]:
                n += 1
                if limit and n > limit:
                    return
                row = parsed[lang][i]
                if row is None or len(row[0]) < 12:
                    skips["unreadable_or_too_short"] += 1
                    continue
                sent, trip = row
                trip = [t for t in trip if t[2]]       # "conflict" and unreadable polarities are left out
                rid = f"o4:mabsa:{dom}:{lang}:{i}"
                state = {"review_of": MABSA_SUBJECT[dom], "text": sent}
                base = dict(group=rid, source=f"Multilingual-NLP/M-ABSA ({dom}, train)", category=f"official/mabsa_{dom}", lang=lang,
                            licence="apache-2.0", state=state, soft=None)
                made = 0
                for j, (term, cat, pol) in enumerate(shuffled(trip, key + lang, "mabsa-trip")[:2]):
                    target = f"\"{term}\"" if term and term.upper() != "NULL" else f"the {cat}"
                    yield S.record(rid=f"{rid}:pol{j}", qtype="choice", ins=f"What is the sentiment of the text toward {target}?",
                                   crit={"positive": None, "negative": None, "neutral": None}, valid=[pol],
                                   meta={"label_method": "source", "task": "polarity"}, **base)
                    made += 1
                gold_cats = {c for _, c, _ in trip}
                if trip and len(cats) - len(gold_cats) >= 3 and frac(key + lang, "mabsa-cat") < 0.6:
                    term, cat, _ = shuffled(trip, key + lang, "mabsa-catpick")[0]
                    wrong = shuffled([c for c in cats if c not in gold_cats], key + lang, "mabsa-wrong")[:3]
                    opts = shuffled([cat] + wrong, key + lang, "mabsa-order")
                    target = f"the opinion about \"{term}\"" if term and term.upper() != "NULL" else "the opinion in the text"
                    yield S.record(rid=f"{rid}:cat", qtype="choice", ins=f"Which aspect category does {target} concern?",
                                   crit={c: None for c in opts}, valid=[cat], meta={"label_method": "source", "task": "category"}, **base)
                    made += 1
                if trip and frac(key + lang, "mabsa-noul") < 0.5:
                    term, cat, pol = shuffled(trip, key + lang, "mabsa-nl")[0]
                    truth = frac(key + lang, "mabsa-truth") < 0.5
                    asked = pol if truth else pick([p for p in ("positive", "negative", "neutral") if p != pol
                                                    and not any(c2 == cat and p2 == p for _, c2, p2 in trip)] or [None], key + lang, "mabsa-flip")
                    if asked:
                        yield S.record(rid=f"{rid}:yn", qtype="noul", ins=f"Does the text express a {asked} opinion about the {cat}?",
                                       crit=None, valid=["true" if truth else "false"], meta={"label_method": "source", "task": "polarity_yes_no"}, **base)
                        made += 1
                elif not trip and frac(key + lang, "mabsa-none") < 0.5:
                    yield S.record(rid=f"{rid}:any", qtype="choice", ins="Does the text express an opinion about some aspect of its subject?",
                                   crit={"an opinion about an aspect": None, "no opinion about any aspect": None},
                                   valid=["no opinion about any aspect"], meta={"label_method": "source", "task": "has_opinion"}, **base)
                    made += 1
                if not made:
                    skips["sentence_without_a_question"] += 1


# ==================================================================================================== 6. go_emotions (train)
GE_LABELS = ("admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
             "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
             "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral")
GE_GROUP = {"positive": ("admiration", "amusement", "approval", "caring", "desire", "excitement", "gratitude", "joy", "love",
                         "optimism", "pride", "relief"),
            "negative": ("anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment", "fear", "grief",
                         "nervousness", "remorse", "sadness"),
            "ambiguous": ("confusion", "curiosity", "realization", "surprise")}
GE_TARGET = 12500                                      # comments; each becomes one group of yes / no statements
GE_INS = ("Does the comment express {e}?", "Is {e} one of the emotions in this comment?", "Would an annotator tag this comment with {e}?")


def goemotions(skips, limit=None):
    card = (HF / "google-research-datasets__go_emotions/README.md").read_text(encoding="utf-8")
    names = re.findall(r"'(\d+)':\s*([a-z]+)", card.split("config_name: simplified", 1)[-1])
    if [b for _, b in names[:28]] != list(GE_LABELS):
        raise SystemExit("go_emotions: the label list of the card is not the one written here")
    group_of = {e: g for g, es in GE_GROUP.items() for e in es}
    n = 0
    for r in parquet_rows(HF / "google-research-datasets__go_emotions/simplified/train-*.parquet"):
        n += 1
        if limit and n > limit:
            return
        text = (r["text"] or "").strip()
        gold = [GE_LABELS[i] for i in r["labels"]]
        if frac(r["id"], "ge") >= GE_TARGET / 43410:
            skips["not_sampled"] += 1
            continue
        if len(text) < 15 or "[NAME]" in text and len(text) < 30 or not gold:
            skips["too_short"] += 1
            continue
        emo = [e for e in gold if e != "neutral"]
        pool = [e for e in GE_LABELS[:27] if e not in emo]
        near_ = [e for e in pool if emo and group_of[e] in {group_of[x] for x in emo}]
        n_neg = min(8 - len(gold), len(gold) + 2)
        neg = shuffled(near_, r["id"], "ge-near")[:(n_neg + 1) // 2]
        neg += [e for e in shuffled(pool, r["id"], "ge-far") if e not in neg][:n_neg - len(neg)]
        if "neutral" not in gold and frac(r["id"], "ge-neutral") < 0.25:
            neg = neg[:-1] + ["neutral"]
        rid = f"o4:goemo:{r['id']}"
        for e in shuffled(gold + neg, r["id"], "ge-order"):
            word = "no particular emotion (a neutral tone)" if e == "neutral" else e
            yield S.record(rid=f"{rid}:{e}", group=rid, source="google-research-datasets/go_emotions (simplified, train)",
                           category="official/go_emotions_sata", lang="en", licence="apache-2.0", state={"reddit_comment": text},
                           qtype="noul", ins=pick(GE_INS, r["id"] + e, "ge-ins").format(e=word), crit=None,
                           valid=["true" if e in gold else "false"], soft=None,
                           meta={"label_method": "source", "task": "multi_label_statement", "n_gold": len(gold)})


# ======================================================================================================= 7. API-Bank (train)
AB = HF / "liminghao1630__API-Bank/training-data"
AB_FILES = ("lv1-api-train.json", "lv2-api-train.json", "lv3-api-train.json")       # the *-response-* files and test-data/: never opened
AB_SEARCH_CAP = 1200                                   # ToolSearcher(keywords=...) calls: easy, so only a part of them
AB_INS = ("Which API request should the assistant issue next?", "Choose the API call that correctly continues the dialogue.",
          "Given the API descriptions and the dialogue, which request is the right next step?", "Select the correct API request.")
_REQ = re.compile(r"API-Request:\s*\[(\w+)\((.*)\)\]\s*$", re.S)
_TIME = re.compile(r"The current time is (.+?)\.\n")


def apibank(skips, limit=None):
    samples = []
    for name in AB_FILES:
        for i, x in enumerate(json.load(open(AB / name, encoding="utf-8"))):
            m = _REQ.search(x["output"].strip())
            body = x["input"].rsplit("Generate API Request:", 1)[0].strip()
            if not m or "\nUser:" not in "\n" + body:
                skips["unreadable_sample"] += 1
                continue
            t = _TIME.search(x["instruction"])
            samples.append({"id": f"{name.split('-')[0]}:{i}", "api": m.group(1), "call": f"{m.group(1)}({m.group(2).strip()})",
                            "body": body, "time": t.group(1) if t and "{{" not in t.group(1) else None})
    by_api = collections.defaultdict(list)
    for s in samples:
        by_api[s["api"]].append(s["call"])
    all_calls = sorted({s["call"] for s in samples})
    n = searches = 0
    seen = set()
    for s in samples:
        n += 1
        if limit and n > limit:
            return
        if len(s["call"]) > 400:
            skips["request_too_long"] += 1
            continue
        key = norm(s["body"]) + "|" + norm(s["call"])
        if key in seen:                                # level 2 repeats level 1 dialogues
            skips["duplicate_sample"] += 1
            continue
        seen.add(key)
        if s["api"] == "ToolSearcher":
            if frac(s["id"], "ab-search") >= AB_SEARCH_CAP / 3700:
                skips["tool_search_not_sampled"] += 1
                continue
            searches += 1
        same = [c for c in shuffled(sorted(set(by_api[s["api"]])), s["id"], "ab-same") if c != s["call"]][:2]
        listed = set(re.findall(r'"apiCode":\s*"(\w+)"', s["body"])) - {s["api"]}
        other = [c for a in sorted(listed) for c in shuffled(sorted(set(by_api.get(a, ()))), s["id"] + a, "ab-listed")[:1]]
        wrong = (same + other)[:3]
        for c in shuffled(all_calls, s["id"], "ab-any"):
            if len(wrong) >= 3:
                break
            if c != s["call"] and c not in wrong and len(c) <= 400:
                wrong.append(c)
        opts = shuffled([s["call"]] + wrong, s["id"], "ab-order")
        state = (f"Current time: {s['time']}\n" if s["time"] else "") + "API descriptions and dialogue:\n" + s["body"]
        yield S.record(rid=f"o4:apibank:{s['id']}", group=f"o4:apibank:{s['id']}", source="liminghao1630/API-Bank (training-data, api-train)",
                       category="official/apibank_call", lang="en", licence="mit", state=state, qtype="choice",
                       ins=pick(AB_INS, s["id"], "ab-ins"), crit=lettered(opts), valid=[LETTERS[opts.index(s["call"])]], soft=None,
                       meta={"label_method": "source", "task": "next_api_request", "api": s["api"], "level": s["id"].split(":")[0]})


# ===================================================================================================== 8. MetaMathQA (train)
MM_TAKE = {"GSM_Rephrased": 13000, "GSM_SV": 7000, "GSM_FOBAR": 7000, "GSM_AnsAug": 4000, "MATH_Rephrased": 2500,
           "MATH_AnsAug": 2500, "MATH_SV": 1000, "MATH_FOBAR": 1000}
MM_SIZE = {"GSM_Rephrased": 80000, "GSM_AnsAug": 80000, "MATH_AnsAug": 75000, "MATH_Rephrased": 50000, "GSM_SV": 40000,
           "GSM_FOBAR": 40000, "MATH_FOBAR": 15000, "MATH_SV": 15000}
MM_INS = ("What is the answer to the problem?", "Solve the problem and choose the correct value.", "Which value answers the problem?",
          "Work out the result and pick it from the options.")
_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w]|\.\d)")
_ANS = re.compile(r"The answer is:\s*(.+?)\s*$")


def _number(s: str):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return None
    return float(s)


def _fmt(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}" if decimals else str(int(round(x)))


def metamath(skips, limit=None):
    data = json.load(open(HF / "meta-math__MetaMathQA/MetaMathQA-395K.json", encoding="utf-8"))
    excl = set()                                       # a rewritten problem is judged by the problem it was made from
    for p in sorted(L.EXCL.glob("*.jsonl")):
        with p.open() as f:
            for line in f:
                excl.add(json.loads(line)["hash"])
    for n, x in enumerate(data, 1):
        if limit and n > limit:
            return
        kind = x["type"]
        rid = f"{kind}:{n - 1}"
        if x.get("original_question") and L.content_hash(x["original_question"]) in excl:
            skips["original_problem_is_a_public_suite_text"] += 1
            continue
        if frac(rid, "mm") >= 1.6 * MM_TAKE[kind] / MM_SIZE[kind]:           # 1.6x: about a third has no plain number as its answer
            skips["not_sampled"] += 1
            continue
        m = _ANS.search(x["response"].strip())
        gold = _number(m.group(1)) if m else None
        if gold is None or abs(gold) >= 1e12:
            skips["answer_is_not_a_plain_number"] += 1
            continue
        raw = m.group(1).strip().replace(",", "").replace("$", "").rstrip(".")
        dec = len(raw.split(".")[1]) if "." in raw else 0
        cand = []                                      # other numbers of the worked solution first: the plausible wrong answers
        for t in _NUM.findall(x["response"][:m.start()]):
            v = _number(t)
            if v is not None and abs(v - gold) > 10 ** -(dec + 1) and abs(v) < 1e12:
                cand.append(v)
        cand = shuffled(sorted(set(cand)), rid, "mm-cand")[:6]
        step = 10 ** -dec if dec else 1.0
        near_ = [gold + step, gold - step, gold * 2, gold / 2 if dec or gold % 2 == 0 else gold + 2 * step, gold * 10, gold + 10 * step,
                 gold - 10 * step, -gold if gold else gold + 3 * step]
        if gold >= 0:
            near_ = [v for v in near_ if v >= 0]
        wrong, shown = [], {_fmt(gold, dec)}
        for v in shuffled(cand, rid, "mm-a")[:2] + shuffled(near_, rid, "mm-b") + cand:
            s = _fmt(v, dec)
            if s not in shown:
                shown.add(s); wrong.append(v)
            if len(wrong) == 3:
                break
        if len(wrong) < 3:
            skips["too_few_wrong_values"] += 1
            continue
        vals = sorted([gold] + wrong)
        opts = [_fmt(v, dec) for v in vals]
        problem = x["query"].strip()
        inline = frac(rid, "mm-layout") < 0.3
        yield S.record(rid=f"o4:metamath:{rid}", group=f"o4:metamath:{norm(x.get('original_question') or problem)[:60]}:{L.h8(x.get('original_question') or problem).hex()}",
                       source=f"meta-math/MetaMathQA ({kind})", category="official/metamath_" + kind.split("_")[0].lower(), lang="en",
                       licence="mit", state={} if inline else problem, qtype="choice",
                       ins=problem if inline else pick(MM_INS, rid, "mm-ins"), crit=lettered(opts),
                       valid=[LETTERS[opts.index(_fmt(gold, dec))]], soft=None,
                       meta={"label_method": "source", "task": "numeric_choice_4", "augmentation": kind})


ADAPTERS = {
    "arc": dict(fn=arc, name="arc-train", origin={"repo": "allenai/ai2_arc", "split": "train (ARC-Easy + ARC-Challenge)", "license": "cc-by-sa-4.0",
                                                    "note": "the ARC part of cais/mmlu auxiliary_train, read from its own repo; questions that also "
                                                            "occur in an ARC test / validation or an MMLU test / validation / dev split are left out"}),
    "medmcqa": dict(fn=medmcqa, name="medmcqa-train", origin={"repo": "openlifescienceai/medmcqa", "split": "train", "license": "apache-2.0"}),
    "winogrande": dict(fn=winogrande, name="winogrande-rest", origin={"file": "winogrande_1.1.zip: train_xl.jsonl + train_xl-labels.lst",
                                                                     "license": "cc-by-2.0", "note": "the clusters the pool did not hold yet"}),
    "esci": dict(fn=esci, name="esci-more", origin={"repo": "tasksource/esci (train shards 0-1) checked against amazon-science/esci-data "
                                                            "examples with split == 'train'", "license": "apache-2.0"}),
    "mabsa": dict(fn=mabsa, name="mabsa-train", origin={"repo": "Multilingual-NLP/M-ABSA", "split": "train", "license": "apache-2.0",
                                                        "domains": list(MABSA_DOMAINS), "left_out": ["restaurant", "laptop"]}),
    "goemotions": dict(fn=goemotions, name="goemotions-groups", origin={"repo": "google-research-datasets/go_emotions (simplified)",
                                                                        "split": "train", "license": "apache-2.0"}),
    "apibank": dict(fn=apibank, name="apibank-train", allow=("api-bank",),
                    origin={"repo": "liminghao1630/API-Bank", "files": list(AB_FILES), "license": "mit",
                            "forbidden_name_exception": "user instruction of 2026-11-29: the official training part only"}),
    "metamath": dict(fn=metamath, name="metamath-choice", origin={"repo": "meta-math/MetaMathQA", "split": "train (augmented from the GSM8K and "
                                                                  "MATH training sets)", "license": "mit"}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=sorted(ADAPTERS) + ["all"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N upstream records (smoke test)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args()
    for which in (sorted(ADAPTERS) if a.which == "all" else [a.which]):
        ad = ADAPTERS[which]
        origin = dict(ad["origin"])
        skips = collections.Counter()
        origin["adapter_skips"] = skips
        name = ad["name"] if not a.limit else "_" + ad["name"]
        L.run_ingest(name, ad["fn"](skips, a.limit), component="official_train_v4", origin=origin, workers=a.workers,
                     use_gates=not a.no_gates, allow_forbidden=ad.get("allow", ()))
        print("adapter skips:", dict(skips), flush=True)


if __name__ == "__main__":
    main()
