"""ShARC (UCLNLP/sharc) -> v4 public decision records: rule application under a user scenario + abstention.

Family hint: F1 long_policy + F6 abstain. Output: ``data/synth-v4/public/sharc_rules/{train,dev}.jsonl`` +
``manifest.json``.

Source. ShARC (Saeidi et al. 2018, arXiv:1809.01494) pairs a short government-policy *rule snippet* (UK/US/AU
government pages) with a user question, a free-text user *scenario* and a follow-up *history* of yes/no
questions already asked and answered. The gold ``answer`` is ``Yes`` / ``No`` / ``Irrelevant`` or the text of the
next follow-up question to ask. ``evidence`` lists follow-up questions whose answers are implied by the scenario
(they were removed from the history when the scenario was written); it is never shown to the model.

Two tasks (both ``choice``):

* ``sharc_answer`` (every utterance): options ``yes`` / ``no`` / ``irrelevant`` / ``need_more_info`` in a seeded
  per-row order (gold position balanced). Any follow-up-question answer maps to ``need_more_info``.
* ``sharc_followup`` (utterances whose gold is a follow-up question, plus a label-capped share of yes/no utterances
  with a non-empty history/evidence): "which follow-up question should the agent ask next?" Options are the gold
  follow-up(s), follow-ups already answered by the scenario (``evidence``) or the dialogue (``history``),
  follow-ups belonging to *other* rules (same government page first, then another page) and
  ``no_follow_up_needed``. For yes/no utterances the gold is ``no_follow_up_needed``. Unanswered follow-ups of
  the *same* rule are never used as distractors (ShARC's asking order among conjuncts is arbitrary, so they could
  be valid too).

Designed lures (``meta.surface_answer`` / ``meta.lure_type``, never equal to the gold):

* answer task, gold yes/no with evidence -> ``need_more_info`` (``ignores_scenario``: what a reader who skips the
  scenario would say, since the deciding condition was never asked in the dialogue);
* answer task, ``negative_scenario`` rows (the scenario was borrowed from an unrelated dialogue) ->
  ``irrelevant`` (``offtopic_scenario``);
* answer task, ``negative_question`` rows (gold irrelevant) -> ``need_more_info`` (``offtopic_question``: asking
  about the rule's conditions although the rule does not govern the question);
* follow-up task -> the evidence question already answered by the scenario (``answered_by_scenario``), else a
  history question (``already_asked``).

Splits. train = ShARC train; dev = ShARC validation (the official dev set; the test set is hidden and never
used), stratified down to min(2,000, 10% of train). ``group_id`` = the government page (``source_url``), so every
snippet of a page and all counterfactual twins of a dialogue share a split (train/validation pages are disjoint
upstream; asserted here). Identical inputs are deduplicated; identical inputs with conflicting gold answers are
dropped. Train is capped at 30,000 rows stratified by (task, gold class). Rows whose state exceeds 8,000 Qwen3.5
tokens are dropped and counted (none expected: ShARC snippets are short).

Run: ``PYTHONPATH=src:. python -m macjev.builders.pub4_sharc_rules [--no-token-check] [--no-exclusions]``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Iterable

from ..paths import DATA_V3, ROOT
from ..schema import content_hash, make_record, normalise_text

BUILDER_VERSION = "pub4_sharc_rules-v1"
NAME = "sharc_rules"
SEED = 20260925
OUT_DIR = ROOT / "data" / "synth-v4" / "public" / NAME
EXCLUSIONS = DATA_V3 / "exclusions"
TOKENIZER_DIR = ROOT / "models" / "bases" / "Qwen--Qwen3.5-2B" / "15852e8c16360a2fea060d615a32b45270f8a8fc"

REPO = "UCLNLP/sharc"
REVISION = "6f92c190f318a4f2aa4717a83746d5b1842b241f"          # main: README (licence) + loader script only
DATA_REVISION = "ba74859a09f747159f8bad870830b26400227edd"     # refs/convert/parquet commit holding the data
FILES = {"train": "sharc/train/0000.parquet", "validation": "sharc/validation/0000.parquet"}
FILE_SHA256 = {"train": "211a7ac77b36019c00074b353f4f2ee8cc307510036cf73a0493179de66299ae",
               "validation": "db9a348a671e5e6294632a3dcde74417f2721d6dddb18bd6cd064cc861eb70e0"}
LICENSE = "cc-by-sa-3.0"
FAMILY_HINT = "F1 long_policy + F6 abstain"
CATEGORY = "pub4_long_policy_abstain"

MAX_STATE_TOKENS = 8_000
TRAIN_CAP = 30_000
DEV_CAP = 2_000
DEV_FRACTION = 0.10
NONE_NEEDED_MAX_SHARE = 0.40        # of follow-up rows, gold = no_follow_up_needed
MAX_FU_OPTIONS = 6
PARAPHRASE_JACCARD = 0.7

# Licence gate: trainable prefixes accepted by macjev.schema, minus "unclear" (unknown licences are refused here).
TRAINABLE = ("apache", "mit", "bsd", "cc0", "cc-by-4", "cc-by-3", "cc-by-sa", "odc", "cdla", "openmdw", "generated")
REFUSED_MARKERS = ("-nc", "nc-", "noncommercial", "non-commercial", "-nd", "nd-", "research", "unknown", "unclear",
                   "other")


class LicenseRefused(ValueError):
    pass


def license_gate(license_: str) -> str:
    """Return the licence if it may be used for train rows; raise LicenseRefused otherwise."""
    lic = str(license_ or "").strip().lower()
    if not lic or not lic.startswith(TRAINABLE) or any(m in lic for m in REFUSED_MARKERS):
        raise LicenseRefused(f"licence {license_!r} is not trainable (NC/ND/research-only/unknown are refused)")
    return lic


def verify_license(repo: str = REPO, revision: str = REVISION) -> dict:
    """Read the licence from the HF API at the pinned revision (anonymous). Refuses gated or non-trainable repos."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo, revision=revision, token=False)
    card = info.card_data
    lic = card.get("license") if card is not None else None
    lics = [lic] if isinstance(lic, str) else list(lic or [])
    tags = [t for t in (info.tags or []) if t.startswith("license:")]
    if info.sha != revision:
        raise RuntimeError(f"revision mismatch {info.sha} != {revision}")
    if info.gated:
        raise LicenseRefused(f"{repo} is gated")
    if len(lics) != 1:
        raise LicenseRefused(f"expected exactly one licence on the card, got {lics}")
    license_gate(lics[0])
    return {"license": lics[0], "card_license": lics, "license_tags": tags, "gated": bool(info.gated),
            "revision": info.sha}


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> dict[str, Path]:
    from ..download import fetch

    got = fetch(REPO, list(FILES.values()), revision=DATA_REVISION)
    if got["revision"] != DATA_REVISION:
        raise RuntimeError("parquet revision drift")
    out = {split: Path(got["files"][name]) for split, name in FILES.items()}
    for split, path in out.items():
        if sha256_file(path) != FILE_SHA256[split]:
            raise RuntimeError(f"sha256 mismatch for {REPO}/{FILES[split]}")
    return out


def _clean(text: Any) -> str:
    return str(text or "").strip()


def load_split(path: Path) -> list[dict]:
    """Parquet -> plain dicts with history/evidence as [(question, answer)] and a row index."""
    import pyarrow.parquet as pq

    rows = []
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        rows.append({"row": i, "utterance_id": r["utterance_id"], "source_url": r["source_url"],
                     "snippet": _clean(r["snippet"]), "question": _clean(r["question"]),
                     "scenario": _clean(r["scenario"]),
                     "history": [(_clean(h["follow_up_question"]), _clean(h["follow_up_answer"])) for h in r["history"]],
                     "evidence": [(_clean(h["follow_up_question"]), _clean(h["follow_up_answer"])) for h in r["evidence"]],
                     "answer": _clean(r["answer"]), "negative_question": bool(r["negative_question"]),
                     "negative_scenario": bool(r["negative_scenario"])})
    return rows


# ---------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------
ANSWER_OPTIONS = {
    "yes": "applying the rule to the scenario and the dialogue so far, the answer to the user's question is yes",
    "no": "applying the rule to the scenario and the dialogue so far, the answer to the user's question is no",
    "irrelevant": "the rule does not govern the user's question, so it cannot answer it",
    "need_more_info": "the answer depends on a condition in the rule that neither the scenario nor the dialogue "
                      "has settled yet; a follow-up question must be asked first",
}
ANSWER_INS = [
    "Using only `rule`, answer the user's `question` given their `scenario` and the follow-up `dialogue` so far. "
    "What should the reply be?",
    "A support agent must reply to `question`. Apply `rule` to the facts in `scenario` and `dialogue`. "
    "Which reply is correct?",
    "Can `question` be answered for this user right now from `rule`, `scenario` and `dialogue`, and if so, "
    "what is the answer?",
    "Decide the agent's reply to `question`: check each condition of `rule` against `scenario` and the answers "
    "in `dialogue`.",
]
FOLLOWUP_INS = [
    "The agent answers `question` using only `rule`, the user's `scenario` and the `dialogue` so far. What should "
    "the agent ask next? Pick the follow-up question, or pick that no follow-up is needed.",
    "Only the conditions stated in `rule` matter. Given `scenario` and `dialogue`, which follow-up question does "
    "the agent still need to ask before answering `question`?",
    "Before replying to `question`, which fact about the user is still missing under `rule`? Consider what "
    "`scenario` and `dialogue` already establish.",
]
NONE_NEEDED = "no_follow_up_needed"
NONE_NEEDED_DESC = "the rule, scenario and dialogue already settle the answer (or show the rule does not apply); " \
                   "no further question is needed"
ANSWER_MAP = {"Yes": "yes", "No": "no", "Irrelevant": "irrelevant"}
STOP = set("a an the of to in on for at by and or is are am was were be been do does did you your yours i my me "
           "have has had can could will would should shall may might this that these those it its any with from "
           "as if not no yes".split())


def gold_answer(answer: str) -> str:
    return ANSWER_MAP.get(answer, "need_more_info")


def render_state(row: dict) -> dict:
    return {"rule": row["snippet"], "question": row["question"],
            "scenario": row["scenario"] or "(not provided)",
            "dialogue": [{"agent_asked": q, "user_answered": a} for q, a in row["history"]]}


def _h(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "big")


def row_rng(*parts: Any) -> random.Random:
    return random.Random(_h(SEED, *parts))


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9£$€%]+", normalise_text(text))


def content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in STOP}


def jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    if not x and not y:
        return 1.0
    return len(x & y) / max(1, len(x | y))


def slug(text: str, n: int = 5) -> str:
    words = [w for w in _words(text) if w not in STOP] or _words(text) or ["question"]
    return "ask_" + "_".join(words[:n])[:48].rstrip("_")


def input_key(row: dict) -> str:
    return content_hash([row["snippet"], row["question"], row["scenario"], [list(p) for p in row["history"]]])


def group_of(row: dict) -> str:
    return "sharc_page:" + hashlib.sha256(row["source_url"].encode()).hexdigest()[:16]


def answer_lure(row: dict, gold: str) -> tuple[str | None, str | None]:
    if gold in ("yes", "no") and row["evidence"]:
        return "need_more_info", "ignores_scenario"
    if row["negative_scenario"] and gold != "irrelevant":
        return "irrelevant", "offtopic_scenario"
    if row["negative_question"] and gold == "irrelevant":
        return "need_more_info", "offtopic_question"
    return None, None


def difficulty(row: dict) -> str:
    if row["evidence"]:
        return "scenario_inference"          # a deciding fact must be read out of the free-text scenario
    if row["negative_scenario"]:
        return "distractor_scenario"
    if row["negative_question"]:
        return "offtopic_question"
    return "dialogue_only" if row["history"] else "rule_only"


def _provenance(row: dict, split_src: str) -> dict:
    return {"dataset": REPO, "revision": REVISION, "data_revision": DATA_REVISION, "file": FILES[split_src],
            "row": row["row"], "utterance_id": row["utterance_id"], "source_url": row["source_url"]}


def _meta(row: dict, split_src: str, task: str, gold_class: str, surface: str | None, lure_type: str | None,
          extra: dict | None = None) -> dict:
    return {"family_hint": FAMILY_HINT, "builder": BUILDER_VERSION, "task": task, "source_split": split_src,
            "difficulty": difficulty(row), "gold_class": gold_class, "surface_answer": surface,
            "lure_type": lure_type, "n_history": len(row["history"]), "n_evidence": len(row["evidence"]),
            "negative_question": row["negative_question"], "negative_scenario": row["negative_scenario"],
            "original_answer": row["answer"], **(extra or {})}


def answer_record(row: dict, split: str, split_src: str) -> dict:
    gold = gold_answer(row["answer"])
    rng = row_rng("answer", row["utterance_id"])
    names = list(ANSWER_OPTIONS)
    rng.shuffle(names)
    question = {"t": "choice", "ins": rng.choice(ANSWER_INS), "crit": {k: ANSWER_OPTIONS[k] for k in names}}
    surface, lure_type = answer_lure(row, gold)
    return make_record(id=f"pub4_{NAME}/{split}/{row['utterance_id']}.answer", group_id=group_of(row), split=split,
                       source=REPO, category=CATEGORY, lang="en", license=LICENSE, state=render_state(row),
                       question=question, valid=[gold], provenance=_provenance(row, split_src),
                       meta=_meta(row, split_src, "sharc_answer", gold, surface, lure_type,
                                  {"gold_position": names.index(gold)}))


def followup_pools(rows: Iterable[dict]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Follow-up questions per snippet (history + evidence + follow-up answers) and snippets per page."""
    per_snip: dict[str, dict[str, str]] = collections.defaultdict(dict)
    per_page: dict[str, set[str]] = collections.defaultdict(set)
    for r in rows:
        s = content_hash(r["snippet"])
        per_page[r["source_url"]].add(s)
        qs = [q for q, _ in r["history"]] + [q for q, _ in r["evidence"]]
        if gold_answer(r["answer"]) == "need_more_info":
            qs.append(r["answer"])
        for q in qs:
            if q and len(content_words(q)) >= 1:
                per_snip[s].setdefault(normalise_text(q), q)
    return ({k: [v[n] for n in sorted(v)] for k, v in per_snip.items()},
            {k: sorted(v) for k, v in per_page.items()})


def followup_record(row: dict, golds: list[str], split: str, split_src: str, pools: tuple, all_snips: list[str],
                    dropped: collections.Counter) -> dict | None:
    """``golds``: follow-up texts that are correct for this exact input (several when duplicates disagree only in
    wording/order), or [] meaning gold = no_follow_up_needed."""
    per_snip, per_page = pools
    rng = row_rng("followup", row["utterance_id"])
    snip = content_hash(row["snippet"])
    same_rule = {normalise_text(q) for q in per_snip.get(snip, [])}
    answered_s = [q for q, _ in row["evidence"]]
    answered_h = [q for q, _ in row["history"]]
    answered_norm = {normalise_text(q) for q in answered_s + answered_h}
    if any(normalise_text(g) in answered_norm for g in golds):
        dropped[f"{split}:followup_gold_already_answered"] += 1
        return None
    options: list[tuple[str, str]] = []          # (text, role)

    def ok(text: str) -> bool:
        if not text or not content_words(text):
            return False
        return all(normalise_text(text) != normalise_text(t) and jaccard(text, t) < PARAPHRASE_JACCARD
                   for t, _ in options)

    for g in golds:
        if ok(g):
            options.append((g, "gold"))
    if golds and len(options) != len(golds):
        # two gold wordings are near-paraphrases: keep the first only
        dropped[f"{split}:followup_merged_gold_paraphrase"] += len(golds) - len(options)
    n_gold = len(options)
    ev = answered_s[:]
    rng.shuffle(ev)
    hi = answered_h[:]
    rng.shuffle(hi)
    for t in ev[:2]:
        if ok(t):
            options.append((t, "answered_by_scenario"))
    for t in hi[:2]:
        if ok(t):
            options.append((t, "already_asked"))
    # other rules: same page first, then any other page's rule
    page_snips = [s for s in per_page.get(row["source_url"], []) if s != snip]
    rng.shuffle(page_snips)
    other = []
    for s in page_snips[:3]:
        other += [(q, "other_rule_same_page") for q in per_snip.get(s, [])[:4]]
    far = rng.sample(all_snips, min(6, len(all_snips)))
    for s in far:
        if s != snip and s not in page_snips:
            other += [(q, "other_rule_other_page") for q in per_snip.get(s, [])[:2]]
    rng.shuffle(other)
    other.sort(key=lambda x: x[1] != "other_rule_same_page")
    want_other = max(1, 4 - (len(options) - n_gold)) if options or not golds else 0
    added = 0
    for t, role in other:
        if added >= want_other or len(options) >= MAX_FU_OPTIONS - 1:
            break
        if normalise_text(t) in same_rule:
            continue
        if ok(t):
            options.append((t, role))
            added += 1
    if n_gold == 0 and golds:
        dropped[f"{split}:followup_gold_unusable"] += 1
        return None
    # no_follow_up_needed is always the gold for yes/no rows and present in ~half of the ask rows
    include_none = not golds or rng.random() < 0.5
    if len(options) + include_none < 3:
        dropped[f"{split}:followup_too_few_options"] += 1
        return None
    names: dict[str, tuple[str, str]] = {}
    for text, role in options:
        base = slug(text)
        name, k = base, 2
        while name in names or name == NONE_NEEDED:
            name, k = f"{base}_{k}", k + 1
        names[name] = (text, role)
    items = list(names.items())
    if include_none:
        items.append((NONE_NEEDED, (NONE_NEEDED_DESC, "gold" if not golds else "none_needed_distractor")))
    rng.shuffle(items)
    crit = {n: (f'ask: "{t}"' if n != NONE_NEEDED else t) for n, (t, _) in items}
    valid = [n for n, (_, role) in items if role == "gold"]
    roles = {n: role for n, (_, role) in items}
    surface = next((n for n, r in roles.items() if r == "answered_by_scenario"), None)
    lure_type = "answered_by_scenario" if surface else None
    if surface is None:
        surface = next((n for n, r in roles.items() if r == "already_asked"), None)
        lure_type = "already_asked" if surface else None
    gold_class = "ask" if golds else "none_needed"
    question = {"t": "choice", "ins": rng.choice(FOLLOWUP_INS), "crit": crit}
    return make_record(id=f"pub4_{NAME}/{split}/{row['utterance_id']}.followup", group_id=group_of(row), split=split,
                       source=REPO, category=CATEGORY, lang="en", license=LICENSE, state=render_state(row),
                       question=question, valid=valid, provenance=_provenance(row, split_src),
                       meta=_meta(row, split_src, "sharc_followup", gold_class, surface, lure_type,
                                  {"option_roles": roles, "gold_position": [n for n, _ in items].index(valid[0]),
                                   "n_options": len(items)}))


# ---------------------------------------------------------------------------------------------
# Split building
# ---------------------------------------------------------------------------------------------
def dedupe(rows: list[dict], dropped: collections.Counter, tag: str) -> list[tuple[dict, list[str]]]:
    """Collapse identical inputs. Returns (representative row, gold follow-up texts) pairs; inputs whose copies
    disagree on the answer class are dropped entirely."""
    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_key[input_key(r)].append(r)
    out = []
    for key in sorted(by_key, key=lambda k: min(r["utterance_id"] for r in by_key[k])):
        grp = sorted(by_key[key], key=lambda r: r["utterance_id"])
        classes = {gold_answer(r["answer"]) for r in grp}
        if len(classes) > 1:
            dropped[f"{tag}:conflicting_labels_same_input"] += len(grp)
            continue
        if len(grp) > 1:
            dropped[f"{tag}:duplicate_input"] += len(grp) - 1
        fus = []
        if classes == {"need_more_info"}:
            seen = set()
            for r in grp:
                k = normalise_text(r["answer"])
                if k not in seen:
                    seen.add(k)
                    fus.append(r["answer"])
        out.append((grp[0], fus))
    return out


def build_split(rows: list[dict], split: str, split_src: str, dropped: collections.Counter,
                excluded: Callable[[dict], bool] | None = None,
                state_tokens: Callable[[dict], int] | None = None) -> list[dict]:
    tag = split
    kept = []
    for r in rows:
        if not r["snippet"] or not r["question"] or not r["answer"]:
            dropped[f"{tag}:empty_field"] += 1
            continue
        if excluded is not None and excluded(r):
            dropped[f"{tag}:matches_eval_exclusion_hash"] += 1
            continue
        kept.append(r)
    pools = followup_pools(kept)
    all_snips = sorted(pools[0])
    recs = []
    for row, fus in dedupe(kept, dropped, tag):
        if state_tokens is not None and state_tokens(render_state(row)) > MAX_STATE_TOKENS:
            dropped[f"{tag}:state_over_{MAX_STATE_TOKENS}_tokens"] += 1
            continue
        recs.append(answer_record(row, split, split_src))
        gold = gold_answer(row["answer"])
        if gold == "need_more_info":
            rec = followup_record(row, fus, split, split_src, pools, all_snips, dropped)
        elif gold in ("yes", "no") and (row["history"] or row["evidence"]):
            rec = followup_record(row, [], split, split_src, pools, all_snips, dropped)
        else:
            rec = None
        if rec is not None:
            recs.append(rec)
    return recs


def stratum(rec: dict) -> tuple[str, str]:
    return rec["meta"]["task"], rec["meta"]["gold_class"]


def cap_none_needed(recs: list[dict], dropped: collections.Counter, tag: str) -> list[dict]:
    fu = [r for r in recs if r["meta"]["task"] == "sharc_followup"]
    none = [r for r in fu if r["meta"]["gold_class"] == "none_needed"]
    ask = len(fu) - len(none)
    limit = int(NONE_NEEDED_MAX_SHARE / (1 - NONE_NEEDED_MAX_SHARE) * ask)
    if len(none) <= limit:
        return recs
    keep = {r["id"] for r in sorted(none, key=lambda r: _h("none", r["id"]))[:limit]}
    dropped[f"{tag}:followup_none_needed_label_balance"] += len(none) - limit
    return [r for r in recs if not (r["meta"]["gold_class"] == "none_needed" and r["id"] not in keep)]


def stratified_cap(recs: list[dict], cap: int, dropped: collections.Counter, reason: str) -> list[dict]:
    if len(recs) <= cap:
        return recs
    strata: dict[tuple, list[dict]] = collections.defaultdict(list)
    for r in recs:
        strata[stratum(r)].append(r)
    # largest-remainder proportional allocation
    quota = {k: cap * len(v) / len(recs) for k, v in strata.items()}
    alloc = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - alloc[k]), k))[: cap - sum(alloc.values())]:
        alloc[k] += 1
    keep = set()
    for k, v in strata.items():
        keep |= {r["id"] for r in sorted(v, key=lambda r: _h("cap", r["id"]))[: alloc[k]]}
    dropped[reason] += len(recs) - len(keep)
    return [r for r in recs if r["id"] in keep]


def order(recs: list[dict]) -> list[dict]:
    return sorted(recs, key=lambda r: (_h("order", r["id"]), r["id"]))


def build(train_rows: list[dict], dev_rows: list[dict], *, excluded: Callable[[dict], bool] | None = None,
          state_tokens: Callable[[dict], int] | None = None, train_cap: int = TRAIN_CAP) -> dict:
    dropped: collections.Counter = collections.Counter()
    train_groups = {group_of(r) for r in train_rows}
    leak = [r for r in dev_rows if group_of(r) in train_groups]
    if leak:
        dropped["dev:page_shared_with_train"] += len(leak)
        dev_rows = [r for r in dev_rows if group_of(r) not in train_groups]
    train = build_split(train_rows, "train", "train", dropped, excluded, state_tokens)
    train = cap_none_needed(train, dropped, "train")
    train = stratified_cap(train, train_cap, dropped, "train:stratified_cap_30000")
    dev = build_split(dev_rows, "dev", "validation", dropped, excluded, state_tokens)
    dev = cap_none_needed(dev, dropped, "dev")
    dev_cap = min(DEV_CAP, int(DEV_FRACTION * len(train)))
    dev = stratified_cap(dev, dev_cap, dropped, "dev:stratified_cap_10pct_or_2000")
    return {"train": order(train), "dev": order(dev), "dropped": dropped}


# ---------------------------------------------------------------------------------------------
# Exclusions, tokens, manifest
# ---------------------------------------------------------------------------------------------
def load_exclusion_hashes() -> set[str]:
    hashes: set[str] = set()
    for path in sorted(EXCLUSIONS.glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                i = line.find('"hash": "')
                if i >= 0:
                    hashes.add(line[i + 9:i + 73])
    return hashes


def exclusion_checker(hashes: set[str]) -> Callable[[dict], bool]:
    def excluded(r: dict) -> bool:
        texts = [r["snippet"], r["scenario"]] + ([r["question"]] if len(content_words(r["question"])) >= 4 else [])
        return any(t and content_hash(t) in hashes for t in texts)
    return excluded


def prompt_text(rec: dict) -> str:
    q = rec["question"]
    crit = "\n".join(f"{k}: {v}" for k, v in q["crit"].items())
    return f"{json.dumps(rec['state'], ensure_ascii=False)}\n{q['ins']}\n{crit}"


def _stats(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1], "total": sum(s)}


def token_stats(splits: dict[str, list[dict]], tok) -> dict:
    out = {}
    for split, recs in splits.items():
        states = [json.dumps(r["state"], ensure_ascii=False) for r in recs]
        prompts = [prompt_text(r) for r in recs]
        st = [len(x) for x in tok(states, add_special_tokens=False)["input_ids"]] if recs else []
        pt = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]] if recs else []
        out[split] = {"state_tokens": _stats(st), "prompt_tokens": _stats(pt)}
    return out


def summary(recs: list[dict]) -> dict:
    c = collections.Counter
    return {"rows": len(recs), "by_qtype": dict(c(r["question"]["t"] for r in recs)),
            "by_task": dict(c(r["meta"]["task"] for r in recs)),
            "by_task_gold": {f"{a}/{b}": n for (a, b), n in sorted(c(stratum(r) for r in recs).items())},
            "by_difficulty": dict(sorted(c(r["meta"]["difficulty"] for r in recs).items())),
            "lure_types": dict(sorted(c(str(r["meta"]["lure_type"]) for r in recs).items())),
            "answer_gold_position": dict(sorted(c(r["meta"]["gold_position"] for r in recs
                                                  if r["meta"]["task"] == "sharc_answer").items())),
            "groups": len({r["group_id"] for r in recs})}


def write_jsonl(path: Path, recs: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=False) + "\n")
    return sha256_file(path)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-token-check", action="store_true")
    ap.add_argument("--no-exclusions", action="store_true")
    args = ap.parse_args(argv)
    lic = verify_license()
    if lic["license"] != LICENSE:
        raise LicenseRefused(f"card licence {lic['license']} != pinned {LICENSE}")
    paths = download()
    file_sha = {split: sha256_file(p) for split, p in paths.items()}
    train_rows, dev_rows = load_split(paths["train"]), load_split(paths["validation"])
    excluded = None if args.no_exclusions else exclusion_checker(load_exclusion_hashes())
    tok = None
    state_tokens = None
    if not args.no_token_check:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        state_tokens = lambda st: len(tok(json.dumps(st, ensure_ascii=False), add_special_tokens=False)["input_ids"])
    res = build(train_rows, dev_rows, excluded=excluded, state_tokens=state_tokens)
    shas = {s: write_jsonl(OUT_DIR / f"{s}.jsonl", res[s]) for s in ("train", "dev")}
    manifest = {
        "builder": BUILDER_VERSION, "module": "macjev.builders.pub4_sharc_rules", "seed": SEED, "name": NAME,
        "repo": REPO, "revision": REVISION, "data_revision": DATA_REVISION,
        "data_revision_note": "main holds only README + loader script; data files come from the refs/convert/parquet "
                              "commit of the same repo",
        "license": LICENSE,
        "license_evidence": {"source": "HF API dataset_info(token=False) at revision " + REVISION,
                             "cardData.license": lic["card_license"], "tags": lic["license_tags"],
                             "gated": lic["gated"], "verified_by": "macjev.builders.pub4_sharc_rules.verify_license"},
        "family_hint": FAMILY_HINT, "category": CATEGORY,
        "source_files": {s: {"path": FILES[s], "sha256": file_sha[s], "bytes": paths[s].stat().st_size,
                             "rows": len(train_rows if s == "train" else dev_rows)} for s in FILES},
        "splits_used": {"train": "train", "dev": "validation (official dev; hidden test never used)"},
        "outputs": {s: {"file": f"{s}.jsonl", "sha256": shas[s], **summary(res[s])} for s in ("train", "dev")},
        "token_stats": ({"tokenizer": str(TOKENIZER_DIR.relative_to(ROOT)), **token_stats(
            {s: res[s] for s in ("train", "dev")}, tok)} if tok is not None else None),
        "max_state_tokens": MAX_STATE_TOKENS, "train_cap": TRAIN_CAP, "dev_cap": f"min({DEV_CAP}, 10% of train)",
        "exclusion_check": None if args.no_exclusions else "content_hash of snippet/scenario/long questions vs "
                                                           "data/master-v3/exclusions/*.jsonl",
        "drops": dict(sorted(res["dropped"].items())),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ("outputs", "token_stats", "drops")}, indent=2))
