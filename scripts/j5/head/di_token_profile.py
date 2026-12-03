"""How many backbone tokens does a Decision Index public run cost in each layout? Tokenizer only, no model.

LOCAL / eval-VM only: reads the DI suite, which is never uploaded. Prints and writes NUMBERS only (no question text).
Every in-edition row is turned into a request exactly as `j5head.di_engine.J5Engine` does (same state serialisation,
same option rendering, options in the given order) and rendered with `j5head.layout`; nothing is answered.

    PYTHONPATH=src:di/kit python scripts/j5/head/di_token_profile.py --suite-dir di/suite-0.3 \
        --out runs/2026-11-20-j5-output-block/di_token_profile.json
"""
from __future__ import annotations
import argparse, collections, gzip, json, sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(ROOT / "di" / "kit"))

BUCKETS = (1024, 4096, 8192, 16384, 34304)


def bucket(n: int) -> str:
    for b in BUCKETS:
        if n <= b:
            return f"<={b}"
    return f">{BUCKETS[-1]}"


def work(job):
    suite_dir, edition, path, worker, of, layouts = job
    from decision_index.suite.io import Suite
    from j5head.di_engine import parse_any
    from j5head.layout import (CTX_LIMIT, DEFAULT_CUE, DEFAULT_OPTION_RULE, Question, RenderedRequest, render_answer,
                               render_preamble)
    from j5head.loading import frozen_codes
    from macjev.render import render_options, serialize_state
    from rwkv_tok import RwkvWorldTokenizer
    suite = Suite(suite_dir, edition)
    enc = RwkvWorldTokenizer().encode
    codes, _ = frozen_codes(enc)
    tot = {lay: collections.Counter() for lay in layouts}
    used = {lay: collections.Counter() for lay in layouts}
    length = {lay: collections.Counter() for lay in layouts}
    track = collections.defaultdict(collections.Counter)
    with gzip.open(path, "rt") as f:
        for n, line in enumerate(f):
            if n % of != worker:
                continue
            row = json.loads(line); ev = row["_evaluation"]
            if not suite.in_edition(ev):
                continue
            specs = [parse_any(qid, q, True) for qid, q in row["questions"].items()]
            state = serialize_state(row["state"])
            qs = [Question(s.internal["ins"], render_options(s.internal), None, ordered=s.type == "score") for s in specs]
            answers = [render_answer(q, codes, enc, DEFAULT_CUE) for q in qs if len(q.options) <= len(codes)]
            t = track[str(ev.get("dataset"))]
            t["requests"] += 1; t["questions"] += len(qs)
            for lay in layouts:
                pre, lay_used, over = render_preamble(state, qs, enc, lay, max(len(a.ids) for a in answers), CTX_LIMIT)
                rr = RenderedRequest(preamble=pre, answers=answers, layout=lay_used, over_limit=over)
                c = tot[lay]
                c["requests"] += 1; c["questions"] += len(qs); c["tokens"] += rr.n_tokens_forked
                c["preamble_tokens"] += len(pre); c["answer_tokens"] += sum(len(a.ids) for a in answers)
                c["tokens_if_every_question_reread"] += sum(len(pre) + len(a.ids) for a in answers)
                c["over_limit"] += int(over); c["questions_over_255_options"] += len(qs) - len(answers)
                c["max_questions"] = max(c["max_questions"], len(qs))
                used[lay][lay_used] += 1; length[lay][bucket(rr.longest)] += 1
                t[f"tokens_{lay}"] += rr.n_tokens_forked; t[f"over_limit_{lay}"] += int(over)
    return tot, used, length, dict(track)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True); ap.add_argument("--edition", default=None)
    ap.add_argument("--layouts", default="old,qfirst,qofirst,twice"); ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from decision_index.suite.io import Suite
    layouts = args.layouts.split(",")
    paths = [str(p) for p in Suite(args.suite_dir, args.edition).row_paths]
    jobs = [(args.suite_dir, args.edition, p, w, args.workers, layouts) for p in paths for w in range(args.workers)]
    tot = {lay: collections.Counter() for lay in layouts}; used = {lay: collections.Counter() for lay in layouts}
    length = {lay: collections.Counter() for lay in layouts}; track = collections.defaultdict(collections.Counter)
    with Pool(args.workers) as pool:
        for a, b, c, d in pool.imap_unordered(work, jobs):
            for lay in layouts:
                mq = max(tot[lay]["max_questions"], a[lay]["max_questions"])
                tot[lay].update(a[lay]); tot[lay]["max_questions"] = mq
                used[lay].update(b[lay]); length[lay].update(c[lay])
            for k, v in d.items():
                track[k].update(v)
    res = {"suite_dir": args.suite_dir, "cue": DEFAULT_CUE, "opt_rule": DEFAULT_OPTION_RULE, "order": "given",
           "layouts": {lay: {**dict(tot[lay]), "layouts_used": dict(used[lay]),
                             "requests_by_longest_sequence": {k: length[lay][k] for k in [bucket(b) for b in BUCKETS] + [f">{BUCKETS[-1]}"]}}
                       for lay in layouts},
           "by_dataset": {k: dict(v) for k, v in sorted(track.items())}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    for lay in layouts:
        c = res["layouts"][lay]
        print(f"{lay:8s} requests {c['requests']:,} questions {c['questions']:,} tokens {c['tokens'] / 1e6:.1f}M "
              f"(preamble {c['preamble_tokens'] / 1e6:.1f}M + answers {c['answer_tokens'] / 1e6:.1f}M; re-reading per question "
              f"would be {c['tokens_if_every_question_reread'] / 1e6:.1f}M) over the limit {c['over_limit']} "
              f"used {c['layouts_used']} longest {c['requests_by_longest_sequence']} max questions {c['max_questions']}")


if __name__ == "__main__":
    main()
