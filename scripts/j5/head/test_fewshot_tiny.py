"""CPU test of the few-shot prefix and the position prior with the TINY random RWKV-7 (no real model).

  1. A request answered after the stored prefix state equals the same request read as ONE full sequence
     (prefix tokens + request without the system line + answer block): batching, padding, forks included.
  2. Requests of different buckets in one call each get their own prefix; a call of mixed buckets equals the
     calls made one by one; calling twice gives the same numbers (the stored state is not written to).
  3. Without examples for a bucket the request is read exactly as before.
  4. The position prior moves the probabilities exactly as subtracting the bias from the logits does, per order.
  5. The Decision Index engine accepts both options and passes the kit's validation.

usage: python scripts/j5/head/test_fewshot_tiny.py --ref-dir <dir with rwkv7_ref/> --fewshot data/pool-j5/fewshot/fewshot-v1.json
"""
import argparse, json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5")); sys.path.insert(0, str(ROOT / "di" / "kit"))
import torch
from j5head.layout import Question, fewshot_ids, render_answer, render_preamble
from j5head.loading import load_backbone
from j5head.predict import Predictor, fewshot_key

ap = argparse.ArgumentParser(); ap.add_argument("--ref-dir", required=True); ap.add_argument("--fewshot", required=True)
args = ap.parse_args()
net, enc = load_backbone(tiny_ref_dir=args.ref_dir, device="cpu")
few = json.load(open(args.fewshot, encoding="utf-8"))
reqs = [
    {"state": "The invoice was approved on day 3 by team gamma.", "questions": [{"ins": "Was the invoice approved?", "options": ["false: no", "true: yes"], "qtype": "noul"}]},
    {"state": "A trophy did not fit in the case because it was too big.", "questions": [{"ins": "What was too big?", "options": ["a: the trophy", "b: the case"], "qtype": "choice"}]},
    {"state": "Tom has 3 apples and buys 4 more.", "questions": [{"ins": "How many apples now?", "options": ["A: 5", "B: 7", "C: 12", "D: 1"], "qtype": "choice"},
                                                                  {"ins": "Did he buy any?", "options": ["false: no", "true: yes"], "qtype": "noul"}]},
    {"state": "x = 2\nprint(x * 5)", "questions": [{"ins": "What is printed?", "options": [f"o{i}: {i}" for i in range(4, 14)], "qtype": "choice"}]},
    {"state": "The service was slow but the food was good.", "questions": [{"ins": "Rate the review.", "options": ["1: bad", "2: mixed", "3: good"], "qtype": "score"}]},
]
plain = Predictor(net, enc)
fs = Predictor(net, enc, fewshot=few, orders=("given", "reverse"))
fs1 = Predictor(net, enc, fewshot=few)
assert set(fs1.prefix) == {k for k, v in few["buckets"].items() if v}, fs1.prefix.keys()

# 1. against one full sequence
worst = 0.0
for req in reqs:
    key = fewshot_key(req["questions"][0])
    pre_ids = fewshot_ids(few["buckets"][key], fs1.codes, enc, fs1.layout, fs1.cue, fs1.opt_rule)
    assert len(pre_ids) == fs1.prefix[key][1]
    got = fs1([req])[0]
    for q, p in zip(req["questions"], got):
        qq = Question(q["ins"], q["options"], None, ordered=q["qtype"] == "score")
        a = render_answer(qq, fs1.codes, enc, fs1.cue, fs1.opt_rule)
        pre, _, _ = render_preamble(req["state"], [Question(x["ins"], x["options"], None, ordered=x["qtype"] == "score") for x in req["questions"]],
                                    enc, fs1.layout, len(a.ids), None, fs1.opt_rule, header=False)
        logits, _ = fs1.bb.read_unforked(pre_ids + pre + a.ids, len(pre_ids) + len(pre) + a.final)
        ref = torch.softmax(logits[:len(q["options"])].float(), -1)
        worst = max(worst, float((ref - torch.tensor(p)).abs().max()))
assert worst < 2e-4, worst
print(f"1. prefix state == one full sequence: max |dp| {worst:.1e}")

# 2. mixed call == single calls; repeatable; differs from the plain reading
mixed = fs1(reqs); single = [fs1([r])[0] for r in reqs]; again = fs1(reqs)
d = max(abs(x - y) for a, b in zip(mixed, single) for p, q in zip(a, b) for x, y in zip(p, q))
d2 = max(abs(x - y) for a, b in zip(mixed, again) for p, q in zip(a, b) for x, y in zip(p, q))
moved = max(abs(x - y) for a, b in zip(mixed, plain(reqs)) for p, q in zip(a, b) for x, y in zip(p, q))
assert d < 2e-4 and d2 == 0.0 and moved > 1e-3, (d, d2, moved)
two = fs(reqs)
assert all(abs(sum(p) - 1) < 1e-5 for a in two for p in a)
print(f"2. mixed buckets == one by one: {d:.1e}; twice the same: {d2:.0e}; examples change the answer by up to {moved:.3f}")

# 3. a bucket without examples is read as before
part = Predictor(net, enc, fewshot={"buckets": {"noul": few["buckets"]["noul"]}})
p_part, p_plain = part(reqs), plain(reqs)
same = max(abs(x - y) for i in (1, 3, 4) for p, q in zip(p_part[i], p_plain[i]) for x, y in zip(p, q))
assert same == 0.0, same
print("3. bucket without examples: identical to the plain reading")

# 4. position prior
prior = {"choice|2": [0.7, -0.7], "choice|4": [0.4, 0.0, -0.1, -0.3], "noul|2": [0.2, -0.2]}
pp = Predictor(net, enc, prior=prior)
got, base = pp(reqs), plain(reqs)
for i, qi, key in ((1, 0, "choice|2"), (2, 0, "choice|4"), (2, 1, "noul|2")):
    ref = torch.softmax(torch.log(torch.tensor(base[i][qi])) - torch.tensor(prior[key]), -1)
    assert float((ref - torch.tensor(got[i][qi])).abs().max()) < 1e-5
assert got[3] == base[3] and got[4] == base[4]
rev = Predictor(net, enc, prior=prior, orders=("reverse",))([reqs[1]])[0][0]
rev0 = Predictor(net, enc, orders=("reverse",))([reqs[1]])[0][0]            # source order; shown mirrored: bias applies to display positions
ref = torch.softmax(torch.log(torch.tensor(rev0[::-1])) - torch.tensor(prior["choice|2"]), -1).tolist()[::-1]
assert max(abs(x - y) for x, y in zip(ref, rev)) < 1e-5, (ref, rev)
print("4. position prior: subtracts the bias at the DISPLAY positions, per order")

# 5. the engine
from decision_index.engines.base import validate
from j5head.di_engine import J5Engine
with tempfile.TemporaryDirectory() as tmp:
    pf = Path(tmp) / "prior.json"; json.dump(prior, open(pf, "w"))
    state = {"note": "Invoice approved on day 3 by team gamma. The limit for gamma is 6000."}
    questions = {"approved": {"type": "noul", "instructions": "Was the invoice approved?"},
                 "team": {"type": "choice", "instructions": "Which team approved it?", "criteria": {"alpha": None, "beta": "the beta team", "gamma": ""}}}
    for label, opt in (("few-shot", {"fewshot": args.fewshot}), ("few-shot, 2 orders, prior", {"fewshot": args.fewshot, "prior": str(pf), "orders": "given,reverse"})):
        eng = J5Engine(device="cpu", tiny_ref_dir=args.ref_dir, **opt)
        eng.warmup()
        resp, raw = eng(state=state, questions=questions)
        validate(questions, resp)
        assert eng.provenance["fewshot"]["prefix_tokens"], eng.provenance
        print(f"5. engine [{label}]: valid response; prefix tokens {eng.provenance['fewshot']['prefix_tokens']}")
print("FEWSHOT TINY OK")
