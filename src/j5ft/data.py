"""Training windows for the full fine-tune: which requests are read in a pass, how they are rendered and batched.

A pass goes through the request file in a seeded random order, `window` requests at a time. Everything is a pure
function of (seed, pass, window), so a run resumed at a window boundary reads exactly the batches an uninterrupted
run would have read. The rules of the frozen-backbone trainer are kept and imported, not copied (option orders,
solo share, second orders, batching: scripts/j5/head/train_online.py and extract_features.py). New here:

  cap          requests whose questions all come from a `reduce` set are kept with probability `keep[set]` per
               pass (a different subset every pass). `keep_probability` derives it from the token counts of the
               split (scripts/j5/ft/corpus_stats.py) so that the capped sets together stay at a given token share.
  long boost   a request whose material has at least `long_from` tokens is read `long_boost` times per pass, each
               copy with its own option orders.
  unit limit   a unit (preamble + its longest answer block) above `max_unit_tokens` is not trained on (the
               fallback if the longest materials do not fit in memory; counted, never silent).
  solo limits  (v4, 2026-11-29) a multi-question request is read one question per request with probability
               `solo_share`; that re-reads its material once per question. `solo_max_tokens` / `solo_max_questions`
               keep requests with a longer material or with more questions together (0 = no limit, the first
               runs): a 7,000-token document with six questions, or a home case with eighteen, is read once.
"""
from __future__ import annotations
import json, math, sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "j5", ROOT / "scripts" / "j5" / "head"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extract_features import batches, is_solo, split_request                    # noqa: E402
from train_online import _h64, line_offsets, order_for, prefetch                # noqa: E402,F401
from j5head.layout import CTX_LIMIT, Question, anchor_last, render_answer, render_request    # noqa: E402

LONG_FROM = 4096                      # tokens of material from which a request counts as long


@dataclass
class Plan:
    """Everything that decides the batches. Stored in every checkpoint: a run resumes only with the same plan."""
    requests: str
    layout: str = "qfirst"
    cue: str = "paren"
    opt_rule: str = "v3"
    max_tokens: int = CTX_LIMIT        # trained context: longer renderings fall back to a shorter layout, else are skipped
    epochs: float = 1.0
    window: int = 2000                 # requests per window (shuffle / checkpoint unit)
    seed: int = 0
    pair_share: float = 0.25           # share of requests whose questions are also shown in a second option order
    pair_share_2opt: float = 1.0       # share of two-option questions also shown in the other order
    solo_share: float = 0.2            # share of multi-question requests rendered one question per request
    solo_max_tokens: int = 0           # ... only when the material has at most this many tokens (0 = any length)
    solo_max_questions: int = 0        # ... and the request at most this many questions (0 = any number)
    keep: dict = field(default_factory=dict)     # set -> probability that a request of only that set is read in a pass
    long_boost: int = 1
    long_from: int = LONG_FROM
    max_unit_tokens: int = 0           # 0 = no limit beyond max_tokens
    micro_tokens: int = 8192           # padded preamble tokens of one micro-batch
    ans_tokens: int = 8192             # padded tokens of one group of answer blocks
    max_seqs: int = 256
    limit_requests: int = 0

    def as_dict(self) -> dict:
        """What a checkpoint stores. A field added after the first runs is left out while it has its default, so
        the states of those runs still match their plan."""
        d = asdict(self)
        for k in ("solo_max_tokens", "solo_max_questions"):
            if not d[k]:
                del d[k]
        return d


def keep_probability(stats: dict, cap_sets: list[str], reduce_sets: list[str], share: float, long_boost: int) -> float:
    """Probability with which a request of a `reduce` set is kept so that the `cap_sets` together make up `share`
    of the tokens read in a pass. `stats["tokens"][set] = {"short", "long"}` (material + question tokens of the
    requests whose questions all belong to that set); long requests count `long_boost` times."""
    tok = lambda s: stats["tokens"].get(s, {}).get("short", 0) + long_boost * stats["tokens"].get(s, {}).get("long", 0)   # noqa: E731
    red = sum(tok(s) for s in reduce_sets)
    fixed = sum(tok(s) for s in cap_sets if s not in reduce_sets)
    other = sum(tok(s) for s in stats["tokens"]) - red - fixed
    if red <= 0:
        return 1.0
    return float(max(0.0, min(1.0, (share * (other + fixed) - fixed) / ((1.0 - share) * red))))


def n_windows(plan: Plan, n_requests: int) -> list[int]:
    """Windows of every pass (the last pass may be a fraction of the file)."""
    n = n_requests if not plan.limit_requests else min(plan.limit_requests, n_requests)
    out = []
    for epoch in range(math.ceil(plan.epochs)):
        n_used = n if epoch + 1 <= plan.epochs else int(round((plan.epochs - epoch) * n))
        out.append(math.ceil(n_used / plan.window))
    return out


def windows(plan: Plan, offsets: np.ndarray, enc, codes: list[str], start_epoch: int = 0, start_window: int = 0):
    """Yields (epoch, window, windows in this pass, batches, counts). A batch is a list of (unit, RenderedRequest,
    rows): unit = {"rid", "questions"}, rows[i] = (question index, is_second_order) describes answer block i."""
    n = len(offsets) if not plan.limit_requests else min(plan.limit_requests, len(offsets))
    per_pass = n_windows(plan, len(offsets))
    with open(plan.requests, "rb") as f:
        for epoch in range(start_epoch, math.ceil(plan.epochs)):
            order = np.random.default_rng([plan.seed, epoch]).permutation(len(offsets))[:n]
            n_used = n if epoch + 1 <= plan.epochs else int(round((plan.epochs - epoch) * n))
            for w in range(start_window if epoch == start_epoch else 0, per_pass[epoch]):
                items = []
                counts = {"requests": 0, "capped_requests": 0, "long_copies": 0, "over_limit_units": 0,
                          "over_budget_units": 0, "questions_with_more_options_than_codes": 0}
                for off in sorted(offsets[order[w * plan.window:min((w + 1) * plan.window, n_used)]].tolist()):
                    f.seek(off); req = json.loads(f.readline()); counts["requests"] += 1
                    sets = {q["set"] for q in req["questions"]}
                    if sets and all(s in plan.keep for s in sets):
                        if _h64("keep", str(epoch), req["rid"]) / 2.0 ** 64 >= min(plan.keep[s] for s in sets):
                            counts["capped_requests"] += 1
                            continue
                    copies = plan.long_boost if req["n_tok_state"] >= plan.long_from else 1
                    counts["long_copies"] += copies - 1
                    for c in range(copies):
                        tag = f"e{epoch}" if c == 0 else f"e{epoch}c{c}"
                        first = None if (epoch == 0 and c == 0) else tag        # pass 0, first copy: the corpus's own order
                        rid0 = req["rid"] if c == 0 else f"{req['rid']}~{c}"
                        solo = is_solo(f"{rid0}|e{epoch}", plan.solo_share) \
                            and (not plan.solo_max_tokens or req["n_tok_state"] <= plan.solo_max_tokens) \
                            and (not plan.solo_max_questions or len(req["questions"]) <= plan.solo_max_questions)
                        for rid, qd in split_request({**req, "rid": rid0}, solo):
                            keep = [q for q in qd if len(q["options"]) <= len(codes)]
                            counts["questions_with_more_options_than_codes"] += len(qd) - len(keep)
                            if not keep:
                                continue
                            qs = [Question(q["ins"], q["options"], order_for(q, first), ordered=q["qtype"] == "score")
                                  for q in keep]
                            rr = render_request(req["state"], qs, codes, enc, plan.layout, plan.cue, plan.max_tokens or None,
                                                plan.opt_rule)
                            if rr.over_limit:                # longer than the trained context in every layout
                                counts["over_limit_units"] += 1
                                continue
                            if plan.max_unit_tokens and rr.longest > plan.max_unit_tokens:
                                counts["over_budget_units"] += 1
                                continue
                            rows = [(i, False) for i in range(len(qs))]
                            whole = _h64("pair", tag, rid) / 2.0 ** 64 < plan.pair_share
                            for i, q in enumerate(keep):
                                if q["qtype"] == "score" or len(q["options"]) < 2:
                                    continue
                                two = len(q["options"]) == 2 and _h64("pair2", tag, rid, q["id"]) / 2.0 ** 64 < plan.pair_share_2opt
                                if not (whole or two):
                                    continue
                                alt = order_for(q, "alt" + tag)
                                if alt == qs[i].perm:        # the same order twice teaches nothing: mirror it instead
                                    alt = anchor_last(q["options"], alt[::-1])
                                if alt == qs[i].perm:
                                    continue
                                rr.answers.append(render_answer(Question(q["ins"], q["options"], alt), codes, enc, plan.cue,
                                                                plan.opt_rule))
                                rows.append((i, True))
                            items.append(({"rid": rid, "questions": keep}, rr, rows))
                bs = list(batches(items, plan.micro_tokens, plan.ans_tokens, plan.max_seqs))
                np.random.default_rng([plan.seed, epoch, w]).shuffle(bs)
                yield epoch, w, per_pass[epoch], bs, counts


def rows_of(batch, owner: list[int], qidx: list[int], drop_soft: set[str] = frozenset()):
    """Targets of the answer blocks of a batch, in the row order of TrainableRwkv.forward_batch:
    (metas, pairs). metas[i] = {gold, soft, perm, qtype, weight, set, n_opt}; pairs = [(row of the first order,
    row of the second order)] of the questions shown twice."""
    metas, pair_key = [], {}
    for b, ai in zip(owner, qidx):
        unit, rr, rows = batch[b]
        qi, second = rows[ai]; q = unit["questions"][qi]
        soft = None if q.get("soft_source") in drop_soft else q.get("soft")
        metas.append({"gold": q.get("gold") or [], "soft": soft, "perm": rr.answers[ai].perm, "qtype": q["qtype"],
                      "weight": float(q.get("weight") or 1.0), "set": q.get("set"), "n_opt": len(q["options"])})
        pair_key.setdefault((b, qi), [None, None])[int(second)] = len(metas) - 1
    return metas, [(a, b) for a, b in pair_key.values() if a is not None and b is not None]
