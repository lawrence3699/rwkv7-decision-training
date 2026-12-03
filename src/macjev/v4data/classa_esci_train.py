"""Class A ingest: Amazon Shopping Queries (ESCI) official TRAIN split -> v4 di_retrieval records.

Output: ``data/synth-v4/classA/esci_train/{train,dev}.jsonl`` + ``manifest.json`` (V4 data contract §2 class A,
§3 row fields via ``rowspec.enrich``; component ``di_retrieval``; lb_tags.overlap ``in_domain_train``).

Source. ESCI (Reddy et al. 2022, arXiv:2206.06588; amazon-science/esci-data, Apache-2.0) annotates
<query, product> pairs with E(xact) / S(ubstitute) / C(omplement) / I(rrelevant). The official product file is
1.1 GB, so product text comes from the public HF mirror ``tasksource/esci`` (Apache-2.0; the two official files
joined), of which only two *train* shards (~235 MB) are downloaded; its test shards are never downloaded. Every
used example is cross-checked against the official examples parquet (51 MB, sha256 = the LFS oid), opened with a
pyarrow row filter ``split == 'train'`` so no test row is materialised: example_id, query_id, product_id, locale and
label must all agree, which proves each row is an official TRAIN judgement with its source label.

The mirror joined products on ``product_id`` only (the official recipe joins on (locale, product_id)), so a product
listed in two locales duplicates the example with possibly wrong-locale text. Such duplicated example_ids are
dropped (both copies), as is the first/last row of the downloaded range (a duplicate pair could straddle a shard
border).

Two tasks (one request per query; ``choice``):

* ``esci_label``: search query + one listing -> exact / substitute / complement / irrelevant (option order and
  option wording drawn per row from our own paraphrase pools). The product is drawn uniformly from the query's
  available judgements, so the label prior is the source's natural distribution.
* ``esci_pick_exact``: search query + 4-8 listings (one labelled Exact, the rest drawn uniformly from the query's
  non-Exact judgements) -> which listing is the exact match. Gold position is uniform (seeded shuffle).

States are JSON objects with field names defined here. Instructions come from our own pools (>=20 per task).
Locale mix targets us 70 / es 15 / jp 15 (US first). Splits by cluster: ``group_id`` = query_id (the dataset's
native grouping; ESCI is stratified by query); ~7% of query clusters are a held-out dev slice (``split='dev'``,
``meta.dev_pool='DIS'``). Duplicate normalised query strings within a locale keep only one query_id.

Run: ``PYTHONPATH=src:. python -m macjev.v4data.classa_esci_train [--no-token-check] [--no-exclusions]``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import random
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from ..builders.pub4_sharc_rules import LicenseRefused, license_gate, load_exclusion_hashes, sha256_file
from ..paths import DOWNLOADS, ROOT
from ..schema import TRAINABLE_LICENSE_PREFIXES, content_hash, make_record, normalise_text
from . import rowspec

BUILDER_VERSION = "classa_esci_train-v1"
NAME = "esci_train"
MODULE = "macjev.v4data.classa_esci_train"
SEED = 20260925
OUT_DIR = ROOT / "data" / "synth-v4" / "classA" / NAME
TOKENIZER_DIR = ROOT / "models" / "bases" / "Qwen--Qwen3.5-2B" / "15852e8c16360a2fea060d615a32b45270f8a8fc"

COMPONENT = "di_retrieval"
FAMILY = "esci_train"
CATEGORY = "v4A_retrieval_shopping"
DI_NAME = "Amazon ESCI"
DI_ID_EXPECTED = 37

MIRROR_REPO = "tasksource/esci"
MIRROR_REVISION = "8113b17a5d4099e20243282c926f1bc1a08a4d13"
MIRROR_FILES = ("data/train-00000-of-00011-2d36455632bef8a2.parquet",
                "data/train-00001-of-00011-18b81793a483996f.parquet")
MIRROR_SHA256 = {MIRROR_FILES[0]: "bd6e1217eef98968103d9731ae52e5e1e640b8af8810956ad144cb13481bf3b9",
                 MIRROR_FILES[1]: "3303187f5aca0b5c8d8b9c9eb270685ec60d1c240ede1444619042a4e2c96ea0"}
OFFICIAL_REPO = "amazon-science/esci-data"
OFFICIAL_COMMIT = "7916cdf6ab75a462e77f20ab40428a10923998d5"
OFFICIAL_EXAMPLES = "shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
OFFICIAL_EXAMPLES_SHA256 = "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"   # = git-lfs oid
OFFICIAL_LICENSE_SHA256 = "09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b"    # LICENSE @ commit
LICENSE = "apache-2.0"
MAX_DOWNLOAD_BYTES = 400 * 1024 * 1024

TARGET_ROWS = 15_000         # v4 10-25: x5.5 (ESCI gap); v3 contract had capped tokens at ~0.9M
TASK_SHARE = {"esci_label": 0.6, "esci_pick_exact": 0.4}
LOCALE_SHARE = {"us": 0.70, "es": 0.15, "jp": 0.15}
LOCALE_LANG = {"us": "en", "es": "es", "jp": "ja"}
LOCALE_MARKET = {"us": "United States store", "es": "Spain store", "jp": "Japan store"}
DEV_PERCENT = 7
PICK_MIN, PICK_MAX = 4, 8
MAX_STATE_TOKENS = 1_500
LABELS = {"E": "exact", "S": "substitute", "C": "complement", "I": "irrelevant"}
SOURCE_LABEL = {"Exact": "E", "Substitute": "S", "Complement": "C", "Irrelevant": "I"}

# ---------------------------------------------------------------------------------------------
# Our own wording pools (never copied from any benchmark)
# ---------------------------------------------------------------------------------------------
LABEL_DESC = {
    "exact": ["the listing is the thing the shopper searched for and meets every requirement stated in the search",
              "a direct hit: this product matches the search, including any brand, size, quantity or other detail "
              "the shopper spelled out",
              "the product fully satisfies the search as typed; nothing the shopper asked for is missing or wrong"],
    "substitute": ["not an exact match -- some stated detail is off -- but it could stand in for what the shopper "
                   "wants and do the same job",
                   "misses at least one requirement of the search, yet it is a usable replacement serving the same "
                   "purpose",
                   "a close alternative: different in some requested attribute, but functionally it could replace the "
                   "searched item"],
    "complement": ["not what was searched for, but something typically bought or used together with the searched "
                   "item",
                   "does not match the search itself; it is an accessory or companion product for the item the shopper "
                   "wants",
                   "an add-on to the searched item rather than the item itself (used alongside it)"],
    "irrelevant": ["unrelated to the search, or fails a central requirement so badly it is neither a replacement nor "
                   "a companion",
                   "does not serve the shopper's search in any useful way: not a match, not a stand-in, not an "
                   "add-on",
                   "off-target for this search; showing it would not help the shopper at all"],
}
LABEL_INS = [
    "A shopper typed `search` into the store. How well does `listing` answer that search?",
    "Judge the relevance of `listing` to the shopper's `search`. Pick the category that fits best.",
    "Classify this search result: is `listing` an exact match for `search`, a substitute, a complement, or "
    "irrelevant?",
    "You are auditing product search quality. Rate how `listing` relates to the typed `search`.",
    "Read `search` and the product details in `listing`. Which relationship between them is correct?",
    "Given the shopper's `search`, decide which kind of result `listing` is.",
    "Would the shopper who typed `search` consider `listing` exactly what they wanted, a stand-in, an accessory, or "
    "a miss?",
    "Check every requirement in `search` (item type, brand, size, count, colour, compatibility) against `listing` "
    "and label the result.",
    "An annotator must tag each search result. Which tag belongs to `listing` for the query in `search`?",
    "Label the query-product pair: `search` is the query, `listing` is the product shown.",
    "How relevant is the product in `listing` for someone searching `search` in `store`?",
    "Decide whether `listing` matches `search` exactly, could replace the wanted item, goes with it, or is "
    "unrelated.",
    "The search engine returned `listing` for `search`. Grade that result.",
    "Look at what the shopper asked for in `search`. What is `listing` with respect to that request?",
    "Assign the relevance class for this search/result pair (query in `search`, item in `listing`).",
    "Compare the product in `listing` with the intent behind `search`. Which description fits?",
    "For the search in `search`, is the item in `listing` a correct match? If not, is it at least a replacement "
    "or an accessory?",
    "Evaluate this marketplace result: `search` vs. `listing`. Choose the matching relevance judgement.",
    "Think about whether a shopper searching `search` would buy `listing` instead, alongside, or not at all, and "
    "label it.",
    "Product search relevance check: what is the relationship between `listing` and `search`?",
    "Rate the search hit in `listing` for the query `search`, taking every stated detail of the query literally.",
    "A customer searched `search`. Categorise the product shown in `listing`.",
]
PICK_INS = [
    "A shopper typed `search`. Exactly one of the `results` is an exact match. Which one?",
    "Which listing in `results` is precisely what the shopper searching `search` asked for?",
    "Pick the result that satisfies every requirement of `search`; the others are only stand-ins, accessories or "
    "misses.",
    "From `results`, choose the product that exactly matches the query in `search`.",
    "Only one of these search results is an exact hit for `search`. Select it.",
    "Read `search` carefully (brand, size, count, colour, compatibility) and select the one listing in `results` "
    "that fully matches.",
    "The store returned several `results` for `search`. Which item is the exact match?",
    "Find the product in `results` a shopper who typed `search` would consider exactly right.",
    "Among the listed `results`, which one is the correct item for the search `search`?",
    "Which of the `results` should be ranked first because it exactly matches `search`?",
    "Choose the single exact match for `search` from `results`; the rest fall short of the query in some way.",
    "Search quality audit: identify the result in `results` that matches `search` exactly.",
    "Given the shopper's query in `search` and the candidate products in `results`, which candidate is the exact "
    "match?",
    "Which product from `results` answers `search` with nothing missing or wrong?",
    "Compare each item in `results` with `search`. Which one is exactly what was searched for?",
    "One listing in `results` meets all of the query's requirements. Name it.",
    "For the query `search` in `store`, select the result that is an exact match.",
    "A shopper wants precisely what `search` describes. Which of the `results` should they buy?",
    "Identify the exact-match listing for `search` among `results`.",
    "Which result in `results` is the right product for `search` (not a substitute, not an accessory)?",
    "Scan `results` and select the item that matches the search `search` on every stated detail.",
]
ITEM_KEYS = [f"item_{c}" for c in "abcdefgh"]

# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def _h(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "big")


def row_rng(*parts: Any) -> random.Random:
    return random.Random(_h(SEED, *parts))


def clean(text: Any) -> str:
    if text is None:
        return ""
    s = str(text)
    if s.strip() in ("None", "nan", "NaN", "null", "-"):
        return ""
    s = html.unescape(html.unescape(s))
    s = _TAG.sub(" ", s)
    return _WS.sub(" ", s).strip()


def clip(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    cut = text[:n]
    sp = cut.rfind(" ")
    if sp >= n * 0.6:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-") + " ..."


def bullets(raw: Any, k: int, n: int) -> list[str]:
    if raw is None:
        return []
    parts = [clean(p) for p in str(raw).split("\n")]
    return [clip(p, n) for p in parts if p][:k]


def listing(p: dict, *, full: bool) -> dict:
    """Our own JSON view of a product. ``full`` for single-listing rows, compact for multi-listing rows."""
    out: dict[str, Any] = {"name": clip(clean(p["product_title"]), 220 if full else 110)}
    if clean(p.get("product_brand")):
        out["maker"] = clip(clean(p["product_brand"]), 60 if full else 30)
    if clean(p.get("product_color")):
        out["colour_or_variant"] = clip(clean(p["product_color"]), 60 if full else 30)
    if not full:                 # multi-listing rows stay compact (token budget)
        return out
    bl = bullets(p.get("product_bullet_point"), 3, 180)
    if bl:
        out["highlights"] = bl
    elif clean(p.get("product_description")):
        out["about"] = clip(clean(p["product_description"]), 400)
    return out


def group_of(query_id: int) -> str:
    return f"esci_query:{int(query_id)}"


def is_dev(query_id: int) -> bool:
    return _h("dev", int(query_id)) % 100 < DEV_PERCENT


def _provenance(ps: list[dict]) -> dict:
    return {"dataset": MIRROR_REPO, "revision": MIRROR_REVISION, "file": ps[0]["_file"], "line": ps[0]["_line"],
            "lines": [[p["_file"], p["_line"]] for p in ps],
            "upstream": f"{OFFICIAL_REPO}@{OFFICIAL_COMMIT}", "upstream_split": "train",
            "query_id": int(ps[0]["query_id"]), "product_id": ps[0]["product_id"] if len(ps) == 1 else None,
            "product_ids": [p["product_id"] for p in ps], "example_ids": [int(p["example_id"]) for p in ps],
            "product_locale": ps[0]["product_locale"]}


def _enrich(rec: dict, di_id: int) -> dict:
    return rowspec.enrich(rec, data_class="A", component=COMPONENT, family=FAMILY, label_method="source_label",
                          teacher=[], generator={"name": BUILDER_VERSION, "version": "1", "seed": SEED},
                          twin_id=None, di=[di_id], jevbench=None, overlap="in_domain_train")


def label_record(qid: int, prods: list[dict], split: str, di_id: int) -> dict:
    rng = row_rng("label", qid)
    p = prods[rng.randrange(len(prods))]
    gold = LABELS[SOURCE_LABEL[p["esci_label"]]]
    names = list(LABELS.values())
    rng.shuffle(names)
    crit = {n: rng.choice(LABEL_DESC[n]) for n in names}
    loc = p["product_locale"]
    state = {"store": LOCALE_MARKET[loc], "search": p["query"], "listing": listing(p, full=True)}
    question = {"t": "choice", "ins": rng.choice(LABEL_INS), "crit": crit}
    rec = make_record(id=f"v4A_{NAME}/{split}/q{qid}.label.{p['example_id']}", group_id=group_of(qid), split=split,
                      source=MIRROR_REPO, category=CATEGORY, lang=LOCALE_LANG[loc], license=LICENSE, state=state,
                      question=question, valid=[gold], provenance=_provenance([p]),
                      meta={"builder": BUILDER_VERSION, "task": "esci_label", "gold_class": gold,
                            "source_label": p["esci_label"], "locale": loc, "gold_position": names.index(gold),
                            "small_version": int(p["small_version"]), "n_options": 4,
                            "dev_pool": "DIS" if split == "dev" else None})
    return _enrich(rec, di_id)


def pick_eligible(prods: list[dict]) -> bool:
    ex = [p for p in prods if p["esci_label"] == "Exact"]
    non = [p for p in prods if p["esci_label"] != "Exact"]
    return bool(ex) and len(non) >= PICK_MIN - 1


def pick_record(qid: int, prods: list[dict], split: str, di_id: int, dropped: collections.Counter) -> dict | None:
    rng = row_rng("pick", qid)
    ex = sorted((p for p in prods if p["esci_label"] == "Exact"), key=lambda p: p["product_id"])
    non = sorted((p for p in prods if p["esci_label"] != "Exact"), key=lambda p: p["product_id"])
    gold = ex[rng.randrange(len(ex))]
    k = min(rng.randint(PICK_MIN, PICK_MAX), len(non) + 1)
    rng.shuffle(non)
    chosen = [gold]
    seen = {normalise_text(clean(gold["product_title"]))}
    for p in non:
        if len(chosen) >= k:
            break
        t = normalise_text(clean(p["product_title"]))
        if t in seen:            # identical visible title to another option: cannot be told apart
            continue
        seen.add(t)
        chosen.append(p)
    if len(chosen) < PICK_MIN:
        dropped[f"{split}:pick_too_few_distinct_titles"] += 1
        return None
    rng.shuffle(chosen)
    keys = ITEM_KEYS[:len(chosen)]
    results = [{"item": key, **listing(p, full=False)} for key, p in zip(keys, chosen)]
    crit = {key: f"{key} ({clip(clean(p['product_title']), 40)})" for key, p in zip(keys, chosen)}
    gold_key = keys[chosen.index(gold)]
    loc = gold["product_locale"]
    state = {"store": LOCALE_MARKET[loc], "search": gold["query"], "results": results}
    question = {"t": "choice", "ins": rng.choice(PICK_INS), "crit": crit}
    rec = make_record(id=f"v4A_{NAME}/{split}/q{qid}.pick", group_id=group_of(qid), split=split, source=MIRROR_REPO,
                      category=CATEGORY, lang=LOCALE_LANG[loc], license=LICENSE, state=state, question=question,
                      valid=[gold_key], provenance=_provenance(chosen),
                      meta={"builder": BUILDER_VERSION, "task": "esci_pick_exact", "gold_class": "exact",
                            "option_labels": {key: p["esci_label"] for key, p in zip(keys, chosen)},
                            "locale": loc, "gold_position": chosen.index(gold), "n_options": len(chosen),
                            "dev_pool": "DIS" if split == "dev" else None})
    return _enrich(rec, di_id)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
PRODUCT_COLS = ("example_id", "query", "query_id", "product_id", "product_locale", "esci_label", "small_version",
                "large_version", "product_title", "product_description", "product_bullet_point", "product_brand",
                "product_color")


def load_mirror(paths: dict[str, Path]) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for name in MIRROR_FILES:
        t = pq.read_table(paths[name], columns=list(PRODUCT_COLS))
        for i, r in enumerate(t.to_pylist()):
            r["_file"], r["_line"] = name, i
            rows.append(r)
    return rows


def load_official_train(path: Path) -> dict[int, tuple]:
    """example_id -> (query_id, product_id, locale, label) for official TRAIN rows only (row filter; test rows are
    never materialised)."""
    import pyarrow.parquet as pq

    cols = ["example_id", "query_id", "product_id", "product_locale", "esci_label", "split"]
    t = pq.read_table(path, columns=cols, filters=[("split", "==", "train")])
    assert set(t.column("split").unique().to_pylist()) == {"train"}
    return {int(e): (int(q), p, l, lab) for e, q, p, l, lab in
            zip(*[t.column(c).to_pylist() for c in cols[:5]])}


def filter_rows(rows: list[dict], official: dict[int, tuple] | None, dropped: collections.Counter,
                excluded: Callable[[str], bool] | None = None) -> list[dict]:
    """Drop join duplicates, boundary rows, non-train / label-mismatch rows, unusable rows, exclusion hits."""
    counts = collections.Counter(int(r["example_id"]) for r in rows)
    out = []
    for i, r in enumerate(rows):
        eid = int(r["example_id"])
        if i == 0 or i == len(rows) - 1:
            dropped["boundary_guard"] += 1
            continue
        if counts[eid] > 1:
            dropped["mirror_join_duplicate_example"] += 1
            continue
        if official is not None:
            o = official.get(eid)
            if o is None:
                dropped["not_official_train"] += 1
                continue
            if o != (int(r["query_id"]), r["product_id"], r["product_locale"], SOURCE_LABEL.get(r["esci_label"])):
                dropped["official_mismatch"] += 1
                continue
        if r["esci_label"] not in SOURCE_LABEL or r["product_locale"] not in LOCALE_LANG:
            dropped["unknown_label_or_locale"] += 1
            continue
        if not clean(r["query"]) or not clean(r["product_title"]):
            dropped["empty_query_or_title"] += 1
            continue
        if excluded is not None and (excluded(r["query"]) or excluded(r["product_title"])):
            dropped["matches_eval_exclusion_hash"] += 1
            continue
        out.append(r)
    return out


def group_queries(rows: list[dict], dropped: collections.Counter) -> dict[str, list[tuple[int, list[dict]]]]:
    """locale -> [(query_id, products)] in seeded order; one query_id per (locale, normalised query)."""
    by_q: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_q[int(r["query_id"])].append(r)
    first: dict[tuple, int] = {}
    per_loc: dict[str, list[tuple[int, list[dict]]]] = collections.defaultdict(list)
    for qid in sorted(by_q):
        ps = sorted(by_q[qid], key=lambda p: int(p["example_id"]))
        locs = {p["product_locale"] for p in ps}
        if len(locs) != 1:
            dropped["query_mixed_locale"] += len(ps)
            continue
        key = (ps[0]["product_locale"], normalise_text(ps[0]["query"]))
        if key in first:
            dropped["duplicate_normalised_query"] += len(ps)
            continue
        first[key] = qid
        per_loc[ps[0]["product_locale"]].append((qid, ps))
    for loc in per_loc:
        per_loc[loc].sort(key=lambda x: (_h("order", loc, x[0]), x[0]))
    return per_loc


def _alloc(total: int, shares: dict[str, float]) -> dict[str, int]:
    raw = {k: total * v for k, v in shares.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def build(rows: list[dict], *, di_id: int, official: dict[int, tuple] | None = None,
          excluded: Callable[[str], bool] | None = None, state_tokens: Callable[[dict], int] | None = None,
          target: int = TARGET_ROWS) -> dict:
    dropped: collections.Counter = collections.Counter()
    kept = filter_rows(rows, official, dropped, excluded)
    per_loc = group_queries(kept, dropped)
    recs: list[dict] = []
    for loc, n_loc in _alloc(target, LOCALE_SHARE).items():
        quota = _alloc(n_loc, TASK_SHARE)
        made = collections.Counter()
        for qid, ps in per_loc.get(loc, []):
            if made["esci_label"] >= quota["esci_label"] and made["esci_pick_exact"] >= quota["esci_pick_exact"]:
                break
            split = "dev" if is_dev(qid) else "train"
            rec = None
            if made["esci_pick_exact"] < quota["esci_pick_exact"] and pick_eligible(ps):
                rec = pick_record(qid, ps, split, di_id, dropped)
            if rec is None and made["esci_label"] < quota["esci_label"]:
                rec = label_record(qid, ps, split, di_id)
            if rec is None:
                continue
            if state_tokens is not None and state_tokens(rec["state"]) > MAX_STATE_TOKENS:
                dropped[f"{split}:state_over_{MAX_STATE_TOKENS}_tokens"] += 1
                continue
            errs = rowspec.validate_v4(rec)
            if errs:
                dropped[f"{split}:validate_v4:{errs[0][:40]}"] += 1
                continue
            made[rec["meta"]["task"]] += 1
            recs.append(rec)
        for task, q in quota.items():
            if made[task] < q:
                dropped[f"shortfall:{loc}:{task}"] += q - made[task]
    order = lambda r: (_h("order", r["id"]), r["id"])  # noqa: E731
    return {"train": sorted((r for r in recs if r["split"] == "train"), key=order),
            "dev": sorted((r for r in recs if r["split"] == "dev"), key=order), "dropped": dropped,
            "source_rows_kept": len(kept), "queries_available": {k: len(v) for k, v in per_loc.items()}}


# ---------------------------------------------------------------------------------------------
# Download, licence, stats, manifest
# ---------------------------------------------------------------------------------------------
def official_dir() -> Path:
    return DOWNLOADS / OFFICIAL_REPO.replace("/", "--") / OFFICIAL_COMMIT


def download() -> dict:
    from ..download import fetch

    got = fetch(MIRROR_REPO, list(MIRROR_FILES), revision=MIRROR_REVISION)
    if got["revision"] != MIRROR_REVISION:
        raise RuntimeError("mirror revision drift")
    paths = {n: Path(got["files"][n]) for n in MIRROR_FILES}
    for n, p in paths.items():
        if sha256_file(p) != MIRROR_SHA256[n]:
            raise RuntimeError(f"sha256 mismatch for {MIRROR_REPO}/{n}")
    base = official_dir()
    ex = base / OFFICIAL_EXAMPLES
    lic = base / "LICENSE"
    urls = {ex: f"https://media.githubusercontent.com/media/{OFFICIAL_REPO}/{OFFICIAL_COMMIT}/{OFFICIAL_EXAMPLES}",
            lic: f"https://raw.githubusercontent.com/{OFFICIAL_REPO}/{OFFICIAL_COMMIT}/LICENSE"}
    for path, url in urls.items():
        if not path.exists():
            import urllib.request
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, path)
    if sha256_file(ex) != OFFICIAL_EXAMPLES_SHA256:
        raise RuntimeError("official examples sha256 != LFS oid")
    if sha256_file(lic) != OFFICIAL_LICENSE_SHA256:
        raise RuntimeError("official LICENSE sha256 drift")
    total = sum(p.stat().st_size for p in [*paths.values(), ex, lic])
    if total > MAX_DOWNLOAD_BYTES:
        raise RuntimeError(f"download {total} bytes exceeds the 400 MB budget")
    return {"mirror": paths, "official_examples": ex, "official_license": lic, "bytes": total}


def verify_license(license_path: Path) -> dict:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(MIRROR_REPO, revision=MIRROR_REVISION, token=False)
    card = info.card_data
    lic = card.get("license") if card is not None else None
    lics = [lic] if isinstance(lic, str) else list(lic or [])
    if info.sha != MIRROR_REVISION:
        raise RuntimeError("mirror revision mismatch")
    if info.gated:
        raise LicenseRefused(f"{MIRROR_REPO} is gated")
    if lics != [LICENSE]:
        raise LicenseRefused(f"mirror card licence {lics} != {LICENSE}")
    license_gate(lics[0])
    text = license_path.read_text()
    if "Apache License" not in text or "Version 2.0" not in text:
        raise LicenseRefused("official LICENSE is not Apache-2.0")
    if not LICENSE.startswith(TRAINABLE_LICENSE_PREFIXES):
        raise LicenseRefused("licence not trainable")
    return {"mirror_card_license": lics, "mirror_tags": [t for t in (info.tags or []) if t.startswith("license:")],
            "mirror_gated": bool(info.gated), "official_license_file": f"{OFFICIAL_REPO}@{OFFICIAL_COMMIT}/LICENSE",
            "official_license_sha256": sha256_file(license_path),
            "official_license_first_line": "Apache License Version 2.0, January 2004",
            "official_readme_statement": "This project is licensed under the Apache-2.0 License.",
            "official_notice": "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved."}


def prompt_text(rec: dict) -> str:
    q = rec["question"]
    crit = "\n".join(f"{k}: {v}" for k, v in q["crit"].items())
    return f"{json.dumps(rec['state'], ensure_ascii=False)}\n{q['ins']}\n{crit}"


def _stats(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {"n": len(s), "mean": round(sum(s) / len(s), 1), "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(0.95 * len(s)))], "max": s[-1], "total": sum(s)}


def token_stats(splits: dict[str, list[dict]], tok) -> dict:
    out = {}
    for split, recs in splits.items():
        st = [len(x) for x in tok([json.dumps(r["state"], ensure_ascii=False) for r in recs],
                                  add_special_tokens=False)["input_ids"]] if recs else []
        pt = [len(x) for x in tok([prompt_text(r) for r in recs], add_special_tokens=False)["input_ids"]] if recs else []
        by_task: dict[str, list[int]] = collections.defaultdict(list)
        for r, n in zip(recs, pt):
            by_task[r["meta"]["task"]].append(n)
        out[split] = {"state_tokens": _stats(st), "prompt_tokens": _stats(pt),
                      "prompt_tokens_by_task": {k: _stats(v) for k, v in sorted(by_task.items())}}
    return out


def summary(recs: list[dict]) -> dict:
    c = collections.Counter
    return {"rows": len(recs), "groups": len({r["group_id"] for r in recs}),
            "by_qtype": dict(c(r["question"]["t"] for r in recs)),
            "by_task": dict(sorted(c(r["meta"]["task"] for r in recs).items())),
            "by_lang": dict(sorted(c(r["lang"] for r in recs).items())),
            "by_task_gold": dict(sorted(c(f"{r['meta']['task']}/{r['meta']['gold_class']}" for r in recs).items())),
            "pick_n_options": dict(sorted(c(r["meta"]["n_options"] for r in recs
                                            if r["meta"]["task"] == "esci_pick_exact").items())),
            "gold_position": dict(sorted(c(f"{r['meta']['task']}/{r['meta']['gold_position']}" for r in recs).items())),
            "state_empty": sum(bool(r["meta"]["state_empty"]) for r in recs),
            "dev_pool": dict(c(str(r["meta"]["dev_pool"]) for r in recs))}


def label_prior(res: dict, kept_counts: dict) -> dict:
    lab = collections.Counter(r["meta"]["gold_class"] for s in ("train", "dev") for r in res[s]
                              if r["meta"]["task"] == "esci_label")
    n = sum(lab.values()) or 1
    return {"source": "natural distribution of the ESCI official train judgements in the downloaded shards "
                      "(esci_label: one product drawn uniformly per query); esci_pick_exact: exactly one Exact "
                      "option per row, gold position uniform via seeded shuffle",
            "esci_label_output": {k: round(v / n, 4) for k, v in sorted(lab.items())},
            "source_rows_kept_by_label": kept_counts}


def write_jsonl(path: Path, recs: list[dict]) -> str:
    rowspec.write_jsonl(path, recs)
    return sha256_file(path)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-token-check", action="store_true")
    ap.add_argument("--no-exclusions", action="store_true")
    args = ap.parse_args(argv)
    di_id = rowspec.di_ids()[DI_NAME]
    if di_id != DI_ID_EXPECTED:
        raise RuntimeError(f"DI id for {DI_NAME} changed: {di_id}")
    if rowspec.forbidden_source(MIRROR_REPO) or rowspec.forbidden_source(OFFICIAL_REPO):
        raise RuntimeError("forbidden source")
    dl = download()
    lic = verify_license(dl["official_license"])
    official = load_official_train(dl["official_examples"])
    rows = load_mirror(dl["mirror"])
    excluded = None
    if not args.no_exclusions:
        hashes = load_exclusion_hashes()
        excluded = lambda text: bool(clean(text)) and content_hash(clean(text)) in hashes  # noqa: E731
    tok = None
    state_tokens = None
    if not args.no_token_check:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
        state_tokens = lambda st: len(tok(json.dumps(st, ensure_ascii=False), add_special_tokens=False)["input_ids"])  # noqa: E731
    res = build(rows, di_id=di_id, official=official, excluded=excluded, state_tokens=state_tokens)
    kept_counts = dict(collections.Counter(r["esci_label"] for r in filter_rows(rows, official,
                                                                                  collections.Counter(), excluded)))
    shas = {s: write_jsonl(OUT_DIR / f"{s}.jsonl", res[s]) for s in ("train", "dev")}
    manifest = {
        "builder": BUILDER_VERSION, "module": MODULE, "seed": SEED, "name": NAME,
        "data_class": "A", "component": COMPONENT, "family": FAMILY, "category": CATEGORY,
        "repo": MIRROR_REPO, "revision": MIRROR_REVISION,
        "upstream": {"repo": f"github.com/{OFFICIAL_REPO}", "commit": OFFICIAL_COMMIT,
                     "paper": "Reddy et al. 2022, Shopping Queries Dataset, arXiv:2206.06588"},
        "license": LICENSE,
        "license_evidence": {"source": f"HF API dataset_info(token=False) {MIRROR_REPO}@{MIRROR_REVISION} + "
                                       f"GitHub {OFFICIAL_REPO}@{OFFICIAL_COMMIT} LICENSE/README/NOTICE", **lic,
                             "verified_by": f"{MODULE}.verify_license"},
        "attribution": "Shopping Queries Dataset (ESCI), Amazon.com, Inc. or its affiliates, Apache-2.0; "
                       "product text via the tasksource/esci mirror (Apache-2.0).",
        "source_files": {
            **{f"{MIRROR_REPO}/{n}": {"sha256": sha256_file(p), "bytes": p.stat().st_size,
                                      "rows": sum(1 for r in rows if r["_file"] == n)}
               for n, p in dl["mirror"].items()},
            f"{OFFICIAL_REPO}/{OFFICIAL_EXAMPLES}": {"sha256": sha256_file(dl["official_examples"]),
                                                     "bytes": dl["official_examples"].stat().st_size,
                                                     "train_rows_read": len(official),
                                                     "use": "split/label verification only (row filter "
                                                            "split=='train')"},
            f"{OFFICIAL_REPO}/LICENSE": {"sha256": sha256_file(dl["official_license"]),
                                         "bytes": dl["official_license"].stat().st_size}},
        "download_bytes_total": dl["bytes"],
        "splits_used": {"train": "official ESCI train (large_version; mirror train shards 0-1 of 11), query "
                                 "clusters not held out",
                        "dev": f"held-out ~{DEV_PERCENT}% of official-train query clusters (meta.dev_pool='DIS'); "
                               "no official validation split exists"},
        "forbidden_splits": {"test": "never read: mirror test shards never downloaded; the official examples "
                                     "parquet is opened only with the pyarrow row filter split=='train' (test rows "
                                     "never materialised); the DI 0.2 gate G5 (query_id, product_id, normalised "
                                     "query) runs later in T11"},
        "class_A_benchmark": di_id,
        "label_prior": label_prior(res, kept_counts),
        "decontamination": {"eval_exclusion_hashes": None if args.no_exclusions else
                            "content_hash of query and product title vs data/master-v3/exclusions/*.jsonl",
                            "di_gate": "pending (T11); gate fields left null", "canary": "rowspec.validate_v4"},
        "outputs": {s: {"file": f"{s}.jsonl", "sha256": shas[s], **summary(res[s])} for s in ("train", "dev")},
        "queries_available": res["queries_available"], "source_rows_kept": res["source_rows_kept"],
        "token_stats": ({"tokenizer": str(TOKENIZER_DIR.relative_to(ROOT)),
                         **token_stats({s: res[s] for s in ("train", "dev")}, tok)} if tok is not None else None),
        "max_state_tokens": MAX_STATE_TOKENS, "target_rows": TARGET_ROWS, "task_share": TASK_SHARE,
        "locale_share": LOCALE_SHARE, "instruction_pool_sizes": {"esci_label": len(LABEL_INS),
                                                                 "esci_pick_exact": len(PICK_INS)},
        "teacher_jobs": [], "drops": dict(sorted(res["dropped"].items())),
    }
    errs = rowspec.validate_manifest_v4(manifest, data_class="A")
    if errs:
        raise RuntimeError(f"manifest invalid: {errs}")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ("outputs", "token_stats", "drops", "label_prior")}, indent=2,
                     ensure_ascii=False))
