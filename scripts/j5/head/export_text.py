"""Plain-text export of a head-corpus split in the frozen rendering: one line per question, exactly the text the
backbone reads (the same segment functions as `layout.render_request`), plus the answer.

    python scripts/j5/head/export_text.py --requests data/pool-j5/head-corpus-v3/mini.jsonl \\
        --out data/pool-j5/head-corpus-v3-text/mini.jsonl --sample-txt data/pool-j5/head-corpus-v3-text/sample.txt

Every output line:
    text         the full context (material read once + this question's answer block, ending in the cue "(")
                 followed by the written-out answer
    completion   the written-out answer at the end of `text` ("B) beta"); the prompt is text[:-len(completion)]
    answer       the option code of the first right answer ("B")
    gold, soft   all right codes; the teacher / annotator distribution over the DISPLAYED codes, when there is one
    rid, id, set, category, qtype, lang, license, source, soft_source, weight, n_opt, n_q, layout, cue, opt_rule

--solo-share is the share of multi-question requests that are written one question per context (same hash as the
trainer). A request that is longer than the trained context in every layout is skipped and counted.
"""
import argparse, collections, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(Path(__file__).parent))

from j5head.layout import (CTX_LIMIT, CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, LAYOUTS, OPTION_RULES, Question,      # noqa: E402
                           anchor_last, answer_segments, option_kind, preamble_segments, render_request, request_text,
                           shown_options, text_hash)

META = ("id", "set", "category", "qtype", "lang", "license", "source", "soft_source", "weight")


def is_solo(rid: str, share: float) -> bool:                          # same rule as extract_features.is_solo
    return share >= 1.0 or (share > 0.0 and text_hash("solo|" + rid) / 2.0 ** 64 < share)


def units_of(req: dict, solo: bool):
    qs = req["questions"]
    if solo and len(qs) > 1:
        return [(f"{req['rid']}#{i}", [q]) for i, q in enumerate(qs)]
    return [(req["rid"], qs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--layout", default="qfirst", choices=LAYOUTS); ap.add_argument("--cue", default=DEFAULT_CUE, choices=list(CUES))
    ap.add_argument("--opt-rule", default=DEFAULT_OPTION_RULE, choices=OPTION_RULES)
    ap.add_argument("--solo-share", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=CTX_LIMIT)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many requests")
    ap.add_argument("--sample-txt", default=None, help="also write a few examples as readable text")
    ap.add_argument("--sample-n", type=int, default=2, help="examples per (question type, option naming)")
    args = ap.parse_args()

    from rwkv_tok import RwkvWorldTokenizer
    enc = RwkvWorldTokenizer().encode
    codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
    cue = CUES[args.cue]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    n = collections.Counter(); layouts = collections.Counter(); samples = collections.defaultdict(list)
    with open(args.requests, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as w:
        for line in f:
            if args.limit and n["requests"] >= args.limit:
                break
            req = json.loads(line); n["requests"] += 1
            for rid, qd in units_of(req, is_solo(req["rid"], args.solo_share)):
                keep = [q for q in qd if len(q["options"]) <= len(codes)]
                n["questions_with_more_options_than_codes"] += len(qd) - len(keep)
                if not keep:
                    continue
                qs = [Question(q["ins"], q["options"],
                               list(range(len(q["options"]))) if q["qtype"] == "score" else anchor_last(q["options"], q["perm"]),
                               ordered=q["qtype"] == "score") for q in keep]
                rr = render_request(req["state"], qs, codes, enc, args.layout, args.cue, args.max_tokens or None, args.opt_rule)
                if rr.over_limit:
                    n["units_over_the_token_limit"] += 1; n["questions_over_the_token_limit"] += len(keep)
                    continue
                pre, blocks = request_text(req["state"], qs, codes, rr.layout, args.cue, args.opt_rule)
                if n["checked"] < 300:                    # the text is the token rendering, segment by segment
                    ids = [t for seg in preamble_segments(req["state"], qs, rr.layout, args.opt_rule) for t in enc(seg)]
                    assert ids == rr.preamble, rid
                    for q_, a in zip(qs, rr.answers):
                        assert [t for seg in answer_segments(q_, codes, args.cue, args.opt_rule) for t in enc(seg)] == a.ids, rid
                    n["checked"] += 1
                layouts[rr.layout] += 1; n["units"] += 1
                for q, qq, block, a in zip(keep, qs, blocks, rr.answers):
                    shown = shown_options(q["options"], qq.ordered, args.opt_rule)
                    pos = {src: p for p, src in enumerate(a.perm)}
                    gold = [codes[pos[g]] for g in (q.get("gold") or [])]
                    if not gold:
                        n["questions_without_a_right_answer"] += 1
                        continue
                    line_of = lambda code_pos: cue.option.format(code=codes[code_pos], text=shown[a.perm[code_pos]])
                    # after "(" the model writes "B) beta"; after "Answer:" it writes " B"
                    completion = line_of(pos[q["gold"][0]])[1:] if args.cue == "paren" else cue.prefix + gold[0]
                    prompt = pre + block
                    row = {"rid": rid, **{k: q.get(k) for k in META}, "n_opt": len(q["options"]), "n_q": len(keep),
                           "layout": rr.layout, "cue": args.cue, "opt_rule": args.opt_rule,
                           "text": prompt + completion, "completion": completion, "answer": gold[0], "gold": gold}
                    if q.get("soft"):
                        row["soft"] = {codes[pos[s]]: round(float(p), 6) for s, p in enumerate(q["soft"])}
                    w.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n["questions"] += 1; n["chars"] += len(row["text"])
                    key = (q["qtype"], option_kind(q["options"]))
                    if args.sample_txt and len(samples[key]) < args.sample_n and len(prompt) < 2500:
                        samples[key].append({**row, "prompt": prompt})
    info = {"requests_file": args.requests, "layout": args.layout, "cue": args.cue, "opt_rule": args.opt_rule,
            "solo_share": args.solo_share, "max_tokens": args.max_tokens, **dict(n), "layouts_used": dict(layouts)}
    (out.parent / (out.stem + ".info.json")).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.sample_txt:
        with open(args.sample_txt, "w", encoding="utf-8") as s:
            for (qtype, kind), rows in sorted(samples.items()):
                for r in rows:
                    s.write(f"{'=' * 100}\n[{qtype} | options named by: {kind} | {r['set']} | {r['category']}]\n{'-' * 100}\n")
                    s.write(r["prompt"] + f"  <<< read here. Right answer: {r['answer']}   written out: ({r['completion']}\n\n")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
