"""Head corpus v3 = head corpus v2, prepared for the frozen rendering of 2026-11 (cue `paren`, option rule `v3`).

Nothing is re-sampled: every split keeps the requests and the hold-out units of v2. What changes:

  * every question gets `opt_kind` (how its options are named by their source: layout.option_kind). The option
    texts themselves stay as they arrive: the names are removed at render time by `layout.shown_options`, so the
    trainer and the server always apply the same rule and S0 can still read the same questions with `--opt-rule raw`;
  * questions whose letters cannot be reconciled with our option codes are taken out of the TRAINING splits
    (core, mini) and only flagged (`opt_conflict`) in the evaluation splits:
        letters_in_material   the options are named A, B, ... and the stem or the material refers to those letters
        bare_letters          the options are nothing but letters (the material lists what they stand for)
    Shuffled, such a question shows "(A) ..." next to a material that calls the same option "C".
  * the manifest counts the tokens the backbone reads in the new rendering (material read once, then forked).

    python scripts/j5/head/build_head_corpus_v3.py build     # -> data/pool-j5/head-corpus-v3/
    python scripts/j5/head/build_head_corpus_v3.py check     # the v2 leak checks on the v3 files (must print PASS)
"""
import argparse, collections, json, re, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(Path(__file__).parent))

import build_head_corpus_v2 as v2                                     # noqa: E402
from j5head.layout import (CTX_LIMIT, DEFAULT_CUE, DEFAULT_OPTION_RULE, Question, anchor_last, clean_line,      # noqa: E402
                           option_kind, render_request, shown_options)

IN, OUT = v2.POOL / "head-corpus-v2", v2.POOL / "head-corpus-v3"
TRAIN = ("core", "mini")
EVAL = ("dev_seen", "cal", "heldout_sel", "heldout_gate", "long_eval", "s0_probe")
LAYOUT = "qfirst"                                                     # S0 decides between qfirst and twice
_BARE = re.compile(r"[A-Za-z]")
# "option B", "answer (C)", or a line that starts with "A.", "B)", "(C)", "D:"
_REFERS = re.compile(r"(?i:\b(?:option|choice|answer|statement)s?)\s+\(?[A-J]\)?(?![A-Za-z])|(?:^|\n)[ \t]*\(?[A-J][).:][ \t]")
SCAN_CHARS = 20000                                                    # of the material, head and tail


def conflict(q: dict, state: str) -> str | None:
    if q["qtype"] != "choice":
        return None
    if all(_BARE.fullmatch(clean_line(o)) for o in q["options"]):
        return "bare_letters"
    if q["opt_kind"] == "letter":
        mat = state if len(state) <= 2 * SCAN_CHARS else state[:SCAN_CHARS] + "\n" + state[-SCAN_CHARS:]
        if _REFERS.search(q["ins"]) or _REFERS.search(mat):
            return "letters_in_material"
    return None


def build() -> None:
    from rwkv_tok import RwkvWorldTokenizer
    enc = RwkvWorldTokenizer().encode
    codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"format": "j5-head-corpus-v3", "built_from": "head-corpus-v2 (same requests, same hold-out units)",
           "rendering": {"layout": LAYOUT + " (S0 decides between qfirst and twice)", "cue": DEFAULT_CUE,
                         "opt_rule": DEFAULT_OPTION_RULE, "context_limit": CTX_LIMIT},
           "note": "n_tok_state / n_tok_q / n_tok_row are the v2 counts of the raw texts; rendered_tokens_* below are "
                   "the tokens of the new rendering (stored option order, questions of a request read together)",
           "splits": {}}
    t0 = time.time()
    for split in TRAIN + EVAL:
        st = v2._Stats()
        kinds, shown_changed = collections.Counter(), collections.Counter()
        dropped, flagged, layouts = collections.Counter(), collections.Counter(), collections.Counter()
        tok = collections.Counter(); req_gone = 0
        with open(IN / f"{split}.jsonl", encoding="utf-8") as f, open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as out:
            for line in f:
                req = json.loads(line)
                keep = []
                for q in req["questions"]:
                    q["opt_kind"] = option_kind(q["options"])
                    why = conflict(q, req["state"])
                    if why and split in TRAIN:
                        dropped[why] += 1
                        continue
                    if why:
                        q["opt_conflict"] = why; flagged[why] += 1
                    keep.append(q)
                if not keep:
                    req_gone += 1
                    continue
                req["questions"] = keep
                out.write(json.dumps(req, ensure_ascii=False) + "\n")
                st.add(req)
                qs = []
                for q in keep:
                    kinds[q["opt_kind"]] += 1
                    ordered = q["qtype"] == "score"
                    if shown_options(q["options"], ordered, DEFAULT_OPTION_RULE) != shown_options(q["options"], ordered, "raw"):
                        shown_changed[q["opt_kind"]] += 1
                    if len(q["options"]) <= len(codes):
                        perm = list(range(len(q["options"]))) if ordered else anchor_last(q["options"], q["perm"])
                        qs.append((q, Question(q["ins"], q["options"], perm, ordered=ordered)))
                    else:
                        tok["questions_with_more_options_than_codes"] += 1
                if qs:
                    rr = render_request(req["state"], [x for _, x in qs], codes, enc, LAYOUT, DEFAULT_CUE, CTX_LIMIT)
                    layouts[rr.layout] += 1; tok["over_limit_requests"] += int(rr.over_limit)
                    tok["rendered_tokens_forked"] += rr.n_tokens_forked
                    tok["rendered_tokens_preamble"] += len(rr.preamble)
                    tok["rendered_tokens_answers"] += sum(len(a.ids) for a in rr.answers)
                    # a second option order costs one more answer block
                    tok["second_order_tokens_two_option_questions"] += sum(
                        len(a.ids) for (q, _), a in zip(qs, rr.answers) if len(q["options"]) == 2 and q["qtype"] != "score")
                    tok["second_order_tokens_other_questions"] += sum(
                        len(a.ids) for (q, _), a in zip(qs, rr.answers) if len(q["options"]) > 2 and q["qtype"] != "score")
        rep = st.report()
        rep.update(opt_kind=dict(kinds.most_common()), options_shown_differently_by_rule=dict(shown_changed.most_common()),
                   questions_removed=dict(dropped), requests_removed=req_gone, questions_flagged=dict(flagged),
                   layouts_used=dict(layouts), **dict(tok))
        man["splits"][split] = rep
        print(f"{split:13s} requests {rep['requests']:>8,} questions {rep['questions']:>9,} removed {sum(dropped.values()):>6,} "
              f"flagged {sum(flagged.values()):>5,} rendered {tok['rendered_tokens_forked']:>12,} tokens  "
              f"[{time.time() - t0:.0f}s]", flush=True)
    for name in ("heldout_units.json", "pool_sources.json"):
        shutil.copy2(IN / name, OUT / name)
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


def check() -> None:
    v2.OUT = OUT                                                      # the same checks, on the v3 files
    v2.check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "check"])
    {"build": build, "check": check}[ap.parse_args().step]()
