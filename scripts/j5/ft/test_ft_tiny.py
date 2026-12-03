"""CPU unit test of the full fine-tuning path with a TINY random-weight RWKV-7 (4 layers x 64): no real model.

Checks, against the official modeling code:
  1. the block-by-block forward gives the numbers of the frozen path (the model's own forward, padding and
     batching included), with and without gradient checkpointing;
  2. gradients: reading the preamble once and forking the state gives the gradient of reading every question as
     its own full sequence; checkpointing changes nothing; answer blocks read in several groups change nothing;
  3. the gradient of an answer reaches the material (a token that only occurs there gets a gradient);
  4. the loss: the full-vocabulary term equals the restricted cross-entropy minus the log of the mass on the shown
     codes; rows without a teacher or without gold, score rows and paired orders all run and are finite;
  5. the fp32 WKV wrapper is installed once, and bf16 autocast runs end to end close to fp32 (skipped where this
     CPU build has no bf16 kernels);
  6. the sampler: same plan -> same batches; a resume in the middle of a pass continues with the same windows;
     every two-option question is shown in both orders; only `reduce` sets are capped; long requests are doubled;
     `keep_probability` hits the requested token share;
  7. an exported model directory answers exactly like the weights it was written from (trainable path vs frozen
     path on the reloaded export);
  8. the `auto` layout rule (v4): a material of at most 1,024 tokens is read twice, a longer or an empty one once
     (qfirst); the tokens are exactly those of the layout it resolves to; the length fallback still works; the
     sampler and the serving predictor apply the same rule (same probabilities as the training path);
  9. the `mixed` full-vocabulary target (v4): equals the restricted term's target (0.7 teacher + 0.3 smoothed gold,
     smoothed gold alone, teacher alone) and is the old `plain` target when there is neither teacher nor smoothing.

usage: python scripts/j5/ft/test_ft_tiny.py --ref-dir <dir that contains the package rwkv7_ref/> [--corpus <dir>]
"""
import argparse, copy, json, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

ap = argparse.ArgumentParser(); ap.add_argument("--ref-dir", required=True)
ap.add_argument("--corpus", default=str(ROOT / "data" / "pool-j5" / "head-corpus-v3"))
args = ap.parse_args()

import numpy as np
import torch
import torch.nn.functional as F

from j5head.backbone import FrozenBackbone
from j5head.layout import AUTO, AUTO_SHORT_MAX, Question, clean_block, cue_code_ids, render_request
from j5head.predict import Predictor
from j5head.loading import load_backbone
from j5ft.ckpt import export_model
from j5ft.data import Plan, keep_probability, line_offsets, rows_of, windows
from j5ft.loss import ft_loss
from j5ft.model import TrainableRwkv, install_fp32_wkv, prepare_trainable

model, enc = load_backbone(tiny_ref_dir=args.ref_dir)
codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
ids = cue_code_ids(enc, codes, "paren")
RARE = "zyxwvut"                                        # appears in one material only
reqs = [("Invoice 4471 was approved on day 3 by team gamma. The limit for gamma is 6000. " + RARE,
         [Question("Was invoice 4471 approved?", ["false: no", "true: yes"]),
          Question("Which team approved it?", ["A: alpha", "B: beta", "C: gamma", "D: delta"], perm=[2, 0, 3, 1]),
          Question("Rate the urgency.", ["level 0", "level 1", "level 2"], ordered=True)]),
        ("A short note. " * 40, [Question("Is the note long?", ["no", "yes"])]),
        ("Forty candidates applied. " * 5,
         [Question("Which is first?", [f"candidate {i}" for i in range(40)]), Question("Any?", ["no", "yes"])])]
batch = [render_request(s, qs, codes, enc, "qfirst", "paren") for s, qs in reqs]
n_ans = sum(len(r.answers) for r in batch)

# 1. forward: block by block == the frozen path
frozen = FrozenBackbone(copy.deepcopy(model), taps=[model.config.num_hidden_layers], code_token_ids=ids)
base = frozen.read(batch, want=("code_logits",))
prepare_trainable(model)
assert install_fp32_wkv(model) is False, "the fp32 WKV wrapper must be installed exactly once"
worst = 0.0
for cp in (False, True):
    got = TrainableRwkv(model, ids, amp=False, checkpointing=cp).read(batch)
    assert len(got) == n_ans
    worst = max(worst, max((a.code_logits - b.code_logits).abs().max().item() for a, b in zip(base, got)),
                max(abs(a.marker_mass - b.marker_mass) for a, b in zip(base, got)))
print(f"1. forward vs the frozen path: worst abs diff {worst:.1e}")
assert worst < 1e-5, worst


# 2. gradients: fork == full sequences; checkpointing and grouping change nothing
def grad_of(tm, fork, group=None):
    model.zero_grad()
    c, z, _, _ = tm.forward_batch(batch, max_ans_tokens=group, fork_state=fork)
    loss = (z - c[:, 0]).sum() + 1e-3 * (c[:, :2] ** 2).sum()
    loss.backward()
    return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters()])


rel = lambda a, b: ((a - b).norm() / b.norm()).item()   # noqa: E731
plain, cp_on = TrainableRwkv(model, ids, amp=False, checkpointing=False), TrainableRwkv(model, ids, amp=False, checkpointing=True)
l_ref, g_ref = grad_of(plain, fork=False)
d_fork = rel(grad_of(plain, True)[1], g_ref)
d_cp = max(rel(grad_of(cp_on, True)[1], grad_of(plain, True)[1]), rel(grad_of(cp_on, False)[1], g_ref))
d_group = max(rel(grad_of(cp_on, True, 64)[1], g_ref), rel(grad_of(cp_on, False, 64)[1], g_ref))
print(f"2. gradient, fork vs full sequences: rel {d_fork:.1e} | checkpointing on vs off: {d_cp:.1e} | grouped answers: {d_group:.1e}")
assert d_fork < 1e-5 and d_cp < 1e-6 and d_group < 1e-5, (d_fork, d_cp, d_group)

# 3. the answer's gradient reaches the material
rare = [t for t in enc(" " + RARE) if sum(t in r.preamble for r in batch) == 1 and not any(t in a.ids for r in batch for a in r.answers)]
assert rare, "the test needs a token that occurs in one material only"
model.zero_grad()
c, z, owner, _ = cp_on.forward_batch(batch)
(z - c[:, 0])[[i for i, o in enumerate(owner) if o == 0]].sum().backward()
g_rare = model.rwkv7.emb.weight.grad[rare].abs().sum().item()
print(f"3. gradient on a material-only token: {g_rare:.2e}")
assert g_rare > 0

# 4. the loss
metas = [{"gold": [1], "soft": None, "perm": [0, 1], "qtype": "noul", "weight": 1.0},
         {"gold": [2], "soft": [0.1, 0.1, 0.7, 0.1], "perm": [2, 0, 3, 1], "qtype": "choice", "weight": 1.0},
         {"gold": [1], "soft": None, "perm": [0, 1, 2], "qtype": "score", "weight": 0.5},
         {"gold": [], "soft": [0.3, 0.7], "perm": [1, 0], "qtype": "choice", "weight": 1.0},
         {"gold": [0], "soft": None, "perm": [0] + list(range(1, 40)), "qtype": "choice", "weight": 1.0},
         {"gold": [1], "soft": None, "perm": [1, 0], "qtype": "noul", "weight": 1.0}]
model.zero_grad()
c, z, _, _ = cp_on.forward_batch(batch)
loss, wsum, parts = ft_loss(c, z, metas, pairs=[(0, 5)])
loss.backward()
assert torch.isfinite(loss) and abs(wsum - 5.5) < 1e-6 and all(v == v for v in parts.values()), (loss, wsum, parts)
rows = [0, 4]                                            # gold only, no smoothing: CE_full = CE_restricted - log(mass)
sub = [metas[i] for i in rows]
l_full, _, p_full = ft_loss(c[rows].detach(), z[rows].detach(), sub, [], smoothing=0.0, consistency_weight=0.0, vocab_weight=1.0)
logmass = sum(torch.logsumexp(c[i, :len(metas[i]["perm"])].detach(), 0) - z[i].detach() for i in rows) / len(rows)
d_loss = abs(p_full["vocab"] - (p_full["restricted"] - logmass.item()))
print(f"4. loss {loss.item():.4f}, parts {parts}; full-vocabulary identity off by {d_loss:.1e}")
assert d_loss < 1e-4, d_loss

# 5. bf16 autocast end to end (CPU kernels permitting)
try:
    amp = TrainableRwkv(model, ids, amp=True, checkpointing=True)
    model.zero_grad()
    ca, za, _, _ = amp.forward_batch(batch)
    ft_loss(ca, za, metas, pairs=[(0, 5)])[0].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    k = [len(m["perm"]) for m in metas]
    dp = max((F.softmax(ca[i, :k[i]].float(), -1) - F.softmax(c[i, :k[i]].detach(), -1)).abs().max().item() for i in range(n_ans))
    print(f"5. bf16 autocast: runs, finite gradients, worst probability difference to fp32 {dp:.3f}")
    assert dp < 0.1, dp
except (RuntimeError, NotImplementedError) as e:
    print(f"5. bf16 autocast: SKIPPED on this CPU build ({str(e)[:90]})")

# 6. the sampler
corpus = Path(args.corpus)
stats = json.load(open(ROOT / "configs" / "j5ft" / "stats_mini.json"))
cap, reduce_ = ["procedural-choices", "procedural-typed", "jev-distill-v3"], ["procedural-choices", "procedural-typed"]
x = keep_probability(stats, cap, reduce_, 0.15, 2)
tok = lambda s: stats["tokens"][s]["short"] + 2 * stats["tokens"][s]["long"]   # noqa: E731
share = (x * sum(tok(s) for s in reduce_) + tok("jev-distill-v3")) / (sum(tok(s) for s in stats["tokens"]) - (1 - x) * sum(tok(s) for s in reduce_))
assert abs(share - 0.15) < 1e-9, share
req_file = str(corpus / "mini.jsonl")
plan = Plan(requests=req_file, max_tokens=3000, window=50, limit_requests=200, keep={s: x for s in reduce_}, long_boost=2,
            micro_tokens=4096, ans_tokens=4096, max_seqs=64)
offsets = line_offsets(req_file)
sig = lambda ws: [(e, w, [[(u["rid"], tuple(rr.preamble[:8]), len(rr.answers), tuple(map(tuple, rows))) for u, rr, rows in b] for b in bs])   # noqa: E731
                  for e, w, _, bs, _ in ws]
a = list(windows(plan, offsets, enc, codes))
assert sig(a) == sig(list(windows(plan, offsets, enc, codes))), "the same plan must give the same batches"
assert sig(a)[2:] == sig(list(windows(plan, offsets, enc, codes, 0, 2))), "a resume must continue with the same windows"
two = second = capped_other = 0
for _, _, _, bs, counts in a:
    for b in bs:
        for unit, rr, rows in b:
            assert len(rows) == len(rr.answers)
            shown_twice = {qi for qi, sec in rows if sec}
            for qi, q in enumerate(unit["questions"]):
                if q["qtype"] != "score" and len(q["options"]) == 2:
                    two += 1; second += qi in shown_twice
counts = {k: sum(w[4][k] for w in a) for k in a[0][4]}
print(f"6. sampler: keep {x:.4f} -> capped share 15.00%; {two} two-option questions, {second} shown in both orders; counts {counts}")
assert two > 0 and second == two, (two, second)
assert counts["requests"] == 200 and counts["capped_requests"] > 0
import dataclasses
b = list(windows(dataclasses.replace(plan, long_from=300), offsets, enc, codes))        # "long" from 300 tokens: copies appear
copies = [u["rid"] for w in b for bt in w[3] for u, _, _ in bt if "~1" in u["rid"]]
n_copies = sum(w[4]["long_copies"] for w in b)
print(f"   long boost (threshold lowered to 300 tokens for the test): {n_copies} second copies, {len(copies)} units rendered from them")
assert n_copies > 0 and copies, (n_copies, len(copies))
solo_all = dataclasses.replace(plan, solo_share=1.0, keep={})                  # every multi-question request question by question ...
lim = dataclasses.replace(solo_all, solo_max_tokens=200, solo_max_questions=2)   # ... unless its material or its size is over a limit
by_req = {}
for l in open(req_file, encoding="utf-8"):
    r_ = json.loads(l); by_req[r_["rid"]] = {"n_tok_state": r_["n_tok_state"], "questions": [0] * len(r_["questions"])}
together = lambda ws: {u["rid"]: len(u["questions"]) for w in ws for bt in w[3] for u, _, _ in bt if len(u["questions"]) > 1}   # noqa: E731
t_all, t_lim = together(list(windows(solo_all, offsets, enc, codes))), together(list(windows(lim, offsets, enc, codes)))
assert not t_all, "solo_share = 1 must split every request"
assert t_lim and all(by_req[r]["n_tok_state"] > 200 or len(by_req[r]["questions"]) > 2 for r in t_lim), t_lim
print(f"   solo limits: {len(t_lim)} multi-question requests stay whole (material over 200 tokens or more than 2 questions), none without the limits")
assert Plan(requests="x").as_dict().keys() == {k for k in Plan(requests="x", solo_max_tokens=5).as_dict() if k != "solo_max_tokens"}
metas6, pairs6 = rows_of(a[0][3][0], [0], [0])
assert metas6[0]["perm"] == a[0][3][0][0][1].answers[0].perm

# 7. an exported directory answers like the weights it was written from
with tempfile.TemporaryDirectory() as tmp:
    with torch.no_grad():
        for p in model.parameters():                     # move away from the initial weights first
            p.add_(0.01 * torch.randn_like(p))
    want = cp_on.read(batch)
    export_model(dict(model.state_dict()), Path(tmp) / "m", None, {"base": "tiny", "base_revision": "tiny-random"}, torch.float32)
    again, _ = load_backbone(str(Path(tmp) / "m"), None, "cpu", args.ref_dir)
    got = FrozenBackbone(again, taps=[again.config.num_hidden_layers], code_token_ids=ids).read(batch, want=("code_logits",))
    d_exp = max((a_.code_logits - b_.code_logits).abs().max().item() for a_, b_ in zip(want, got))
    changed = max((a_.code_logits - b_.code_logits).abs().max().item() for a_, b_ in zip(want, base))
print(f"7. export -> reload: worst abs diff {d_exp:.1e} (the weights moved the logits by {changed:.2f})")
assert d_exp < 1e-5 and changed > 1e-3, (d_exp, changed)

# 8. the auto layout rule
qs8 = [Question("Was it approved?", ["false: no", "true: yes"]), Question("Which team?", ["A: alpha", "B: beta", "C: gamma"])]
n_tok = lambda s: len(enc(clean_block(s)))               # noqa: E731
words, short = [], ""
while True:                                              # the longest material of at most AUTO_SHORT_MAX tokens
    words.append(f"item{len(words) % 97} ok.")
    nxt = " ".join(words)
    if n_tok(nxt) > AUTO_SHORT_MAX:
        break
    short = nxt
long_ = nxt
assert n_tok(short) <= AUTO_SHORT_MAX < n_tok(long_), (n_tok(short), n_tok(long_))
for name, mat, want in (("short", short, "twice"), ("one token over", long_, "qfirst"), ("empty", "{}", "qfirst"),
                        ("blank", "", "qfirst"), ("tiny", "Day 3.", "twice")):
    r = render_request(mat, qs8, codes, enc, AUTO, "paren")
    ref = render_request(mat, qs8, codes, enc, want, "paren")
    assert r.layout == r.wanted == want and r.preamble == ref.preamble and [a.ids for a in r.answers] == [a.ids for a in ref.answers], name
size_twice = render_request(short, qs8, codes, enc, "twice").longest
r = render_request(short, qs8, codes, enc, AUTO, "paren", max_tokens=size_twice - 1)      # no room: read once, and say so
assert (r.wanted, r.layout, r.over_limit) == ("twice", "qfirst", False), (r.wanted, r.layout, r.over_limit)
plan8 = Plan(requests=req_file, layout=AUTO, max_tokens=6000, window=50, limit_requests=200, micro_tokens=4096, ans_tokens=4096, max_seqs=64)
lay8 = {"twice": 0, "qfirst": 0, "old": 0}
for _, _, _, bs, _ in windows(plan8, offsets, enc, codes):
    for b in bs:
        for unit, rr, rows in b:
            lay8[rr.layout] += 1
            assert rr.layout == rr.wanted or rr.wanted == "twice", (rr.layout, rr.wanted)
assert lay8["twice"] > 0 and lay8["qfirst"] > 0, lay8
model.eval()
pred = Predictor(model, enc, layout=AUTO, cue="paren", orders=("given",), max_tokens=None)
worst8 = 0.0
for mat in (short, long_, "{}"):
    req = {"state": mat, "questions": [{"ins": q.ins, "options": q.options, "qtype": "choice"} for q in qs8]}
    served = pred([req])[0]
    rr = render_request(mat, [Question(q.ins, q.options, list(range(len(q.options)))) for q in qs8], codes, enc, AUTO, "paren")
    assert pred.last_info[0]["layout"] == rr.layout == pred.last_info[0]["wanted"]
    with torch.no_grad():
        c8, _, _, _ = TrainableRwkv(model, ids, amp=False, checkpointing=False).forward_batch([rr])
    for i, q in enumerate(qs8):
        p = F.softmax(c8[i, :len(q.options)].float(), -1)
        worst8 = max(worst8, (p - torch.tensor(served[i])).abs().max().item())
model.train()
print(f"8. auto layout: {n_tok(short)} tokens -> twice, {n_tok(long_)} -> qfirst, empty -> qfirst; sampler {lay8}; "
      f"serving vs training path worst probability difference {worst8:.1e}")
assert worst8 < 1e-5, worst8

# 9. the mixed full-vocabulary target
torch.manual_seed(0)
c9, z9 = torch.randn(3, len(codes)), torch.full((3,), 9.0)
m9 = [{"gold": [1], "soft": None, "perm": [0, 1, 2], "qtype": "choice", "weight": 1.0},
      {"gold": [2], "soft": [0.2, 0.1, 0.6, 0.1], "perm": [3, 2, 0, 1], "qtype": "choice", "weight": 2.0},
      {"gold": [], "soft": [0.3, 0.7], "perm": [1, 0], "qtype": "choice", "weight": 1.0}]
sm, kl = 0.05, 0.7
t0 = torch.full((3,), sm / 3); t0[1] += 1 - sm
h1 = torch.full((4,), sm / 4); h1[1] += 1 - sm                        # gold 2 is shown at display position 1
s1 = torch.tensor([0.1, 0.6, 0.2, 0.1])                               # soft in display order: perm [3, 2, 0, 1]
t1 = kl * s1 + (1 - kl) * h1
t2 = torch.tensor([0.7, 0.3])
want9 = sum(w * -(t * (c9[i, :len(t)] - z9[i])).sum() for i, (t, w) in enumerate(((t0, 1.0), (t1, 2.0), (t2, 1.0)))) / 4.0
got9 = ft_loss(c9, z9, m9, [], kl, sm, 0.0, 0.0, 1.0, "mixed")[2]["vocab"]
same9 = abs(ft_loss(c9[:1], z9[:1], m9[:1], [], kl, 0.0, 0.0, 0.0, 1.0, "mixed")[2]["vocab"]
            - ft_loss(c9[:1], z9[:1], m9[:1], [], kl, 0.0, 0.0, 0.0, 1.0, "plain")[2]["vocab"])
print(f"9. mixed full-vocabulary target: off by {abs(got9 - float(want9)):.1e} from the hand computation; equals plain without teacher and smoothing ({same9:.1e})")
assert abs(got9 - float(want9)) < 1e-5 and same9 < 1e-6
print("PASS")
