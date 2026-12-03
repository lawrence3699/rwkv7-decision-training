"""CPU unit test with a TINY random-weight RWKV-7 (3 layers x 64 wide): no real model is loaded.

Checks, against the official modeling code:
  1. every answer cue tokenises cleanly: the option code is one token and the tokens before it do not change;
  2. reading the preamble once and forking the state gives the same numbers as reading every question
     as its own full sequence (padding and batching included), for every layout and cue;
  3. taps taken with forward hooks equal `output_hidden_states`;
  4. reading the answer blocks in several groups (each forking the preamble state) equals reading them in one pass,
     and reading the same batch twice gives the same numbers (the shared state is not written to);
  5. the answer blocks of a request do not influence each other; a request rendered alone equals the same request
     inside a batch;
  6. the rendered-length rule falls back to a shorter layout;
  7. shapes of the returned features, the on-device path and the batch collation;
  8. option rules: which part of an option is displayed, that the text export is the token rendering, and that
     the rule changes the tokens only where it changes the text.

usage: python scripts/j5/head/test_backbone_tiny.py --ref-dir <dir that contains the package rwkv7_ref/>
"""
import argparse, importlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts" / "j5"))

ap = argparse.ArgumentParser(); ap.add_argument("--ref-dir", required=True); ap.add_argument("--impl", default="chunked")
args = ap.parse_args()
sys.path.insert(0, args.ref_dir)
import torch
ref = importlib.import_module("rwkv7_ref.modeling_rwkv7")
cfg_mod = importlib.import_module("rwkv7_ref.configuration_rwkv7")

from rwkv_tok import RwkvWorldTokenizer
from j5head.layout import (CUES, DEFAULT_CUE, DEFAULT_OPTION_RULE, LAYOUTS, OPTION_RULES, Question, answer_segments,
                           cue_code_ids, cue_mismatches, option_kind, preamble_segments, render_request, request_text,
                           shown_options)
from j5head.backbone import FrozenBackbone, stack_features

torch.manual_seed(0)
cfg = cfg_mod.Rwkv7Config(vocab_size=65536, hidden_size=64, num_hidden_layers=3, head_dim=16, num_heads=4,
                          decay_low_rank_dim=8, a_low_rank_dim=8, v_low_rank_dim=8, gate_low_rank_dim=8,
                          wkv_implementation=args.impl)
model = ref.Rwkv7ForCausalLM(cfg).float().eval()
with torch.no_grad():                     # zero-init heads would make the test vacuous
    for n, p in model.named_parameters():
        if p.abs().sum() == 0:
            p.normal_(0, 0.05)
tok = RwkvWorldTokenizer(); enc = tok.encode
codes = json.load(open(ROOT / "src" / "j5head" / "option_codes.json"))["codes"]
TAPS = [0, 1, 2, 3]

# 1. cues
for cue in CUES:
    bad = cue_mismatches(enc, codes, cue)
    assert not bad, (cue, bad[:5])
print(f"cues {', '.join(CUES)}: every one of the {len(codes)} codes is a single token after an unchanged prefix")

long_opts = [f"candidate {i} with a short description" for i in range(40)]
reqs_raw = [
    ("Invoice 4471 was approved on day 3 by team gamma. The limit for gamma is 6000.",
     [Question("Was invoice 4471 approved?", ["false: no, the statement does not hold", "true: yes, the statement holds"]),
      Question("Which team approved it?", ["A: alpha", "B: beta", "C: gamma", "D: delta"], perm=[2, 0, 3, 1]),
      Question("Rate the urgency.", ["level 0", "level 1", "level 2"], ordered=True)]),
    ("A short note.\n\n\nSecond paragraph after blank lines, with a longer body so the two requests differ in length. " * 3,
     [Question("Is the note long?", ["no", "yes"])]),
    ("Forty candidates applied. " * 5,
     [Question("Which candidate is listed first?", long_opts), Question("Any candidate at all?", ["no", "yes"])]),
]
N_ANS = sum(len(qs) for _, qs in reqs_raw)
WANT = ("code_logits", "final", "opts")


def diff(a, b):
    """Largest absolute difference between two feature lists (code logits, final taps, option taps)."""
    assert len(a) == len(b)
    d = 0.0
    for x, y in zip(a, b):
        assert (x.req, x.q, x.n_opt) == (y.req, y.q, y.n_opt)
        d = max(d, (x.code_logits - y.code_logits).abs().max().item(), (x.final - y.final).abs().max().item(),
                (x.opts - y.opts).abs().max().item(), abs(x.marker_mass - y.marker_mass))
    return d


worst = 0.0
for cue in CUES:
    ids = cue_code_ids(enc, codes, cue)
    bb = FrozenBackbone(model, taps=TAPS, code_token_ids=ids)
    plain = FrozenBackbone(model, taps=TAPS, code_token_ids=ids, use_hooks=False)
    assert bb.blocks is not None and plain.blocks is None
    for layout in (LAYOUTS if cue == DEFAULT_CUE else ("qfirst",)):
        batch = [render_request(s, qs, codes, enc, layout, cue) for s, qs in reqs_raw]
        assert all(r.layout == layout and not r.over_limit for r in batch)
        feats = bb.read(batch, want=WANT + ("block",))
        assert len(feats) == N_ANS
        # 2. forked vs one full sequence per question
        d_full = 0.0
        for f in feats:
            r = batch[f.req]; a = r.answers[f.q]
            logits, final = bb.read_unforked(r.flat(f.q), len(r.preamble) + a.final)
            d_full = max(d_full, (logits - f.code_logits).abs().max().item(), (final - f.final).abs().max().item())
            assert f.final.shape == (len(TAPS), 64) and f.opts.shape == (f.n_opt, len(TAPS), 64)
            assert f.block.shape == (len(a.ids), len(TAPS), 64) and f.code_logits.shape == (len(codes),)
            assert torch.equal(f.block[a.final], f.final) and torch.equal(f.block[a.opt_end], f.opts)
            assert 0.0 <= f.marker_mass <= 1.0 + 1e-6
        # 3. hooks vs output_hidden_states   4. grouped vs one pass, and twice in a row
        base = bb.read(batch, want=WANT)
        d_hook = diff(base, plain.read(batch, want=WANT))
        d_block = diff(base, feats)
        d_group = max(diff(base, bb.read(batch, want=WANT, max_ans_tokens=1)),
                      diff(base, bb.read(batch, want=WANT, max_seqs=2)),
                      diff(base, bb.read(batch, want=WANT, max_ans_tokens=300, max_seqs=3)),
                      diff(base, bb.read_safe(batch, want=WANT, max_ans_tokens=64)[0]))
        d_twice = diff(base, bb.read(batch, want=WANT))
        # 5. answers do not influence each other; a request alone equals the request in a batch
        one = render_request(reqs_raw[0][0], reqs_raw[0][1], codes, enc, layout, cue)
        one.answers = one.answers[1:2]
        g = bb.read([one], want=WANT)[0]
        d_alone = max((g.final - base[1].final).abs().max().item(), (g.code_logits - base[1].code_logits).abs().max().item())
        d_solo = diff(base[:3], bb.read(batch[:1], want=WANT))
        # 7. on-device path + collation
        dev_feats = bb.read(batch, want=WANT, to_cpu=False)
        z0, final, mask, opts = stack_features(dev_feats, [1, 3], [3], True, bb.device)
        K = max(f.n_opt for f in dev_feats)
        assert z0.shape == (N_ANS, K) and final.shape == (N_ANS, 2, 64) and opts.shape == (N_ANS, K, 1, 64)
        assert mask.sum(1).tolist() == [f.n_opt for f in dev_feats]
        assert torch.allclose(final[0], base[0].final[[1, 3]].to(final.dtype)) and torch.allclose(z0[0, :2], base[0].code_logits[:2])
        worst = max(worst, d_full, d_hook, d_block, d_group, d_twice, d_alone, d_solo)
        print(f"{cue:9s} {layout:7s} fork-vs-full {d_full:.1e}  hooks {d_hook:.1e}  groups {d_group:.1e}  "
              f"twice {d_twice:.1e}  alone {d_alone:.1e}  solo-batch {d_solo:.1e}")

# 6. length rule: a limit the 'twice' layout does not fit falls back to a shorter one
s, qs = reqs_raw[1]
full = {lay: render_request(s, qs, codes, enc, lay) for lay in LAYOUTS}
size = {lay: r.longest for lay, r in full.items()}        # preamble + the longest answer block
assert size["twice"] > size["qfirst"] > size["old"], size
r = render_request(s, qs, codes, enc, "twice", max_tokens=size["twice"] - 1)
assert r.layout == "qfirst" and not r.over_limit, (r.layout, r.over_limit)
r = render_request(s, qs, codes, enc, "twice", max_tokens=size["qfirst"] - 1)
assert r.layout == "old" and not r.over_limit, (r.layout, r.over_limit)
r = render_request(s, qs, codes, enc, "twice", max_tokens=size["old"] - 1)
assert r.layout == "old" and r.over_limit
r = render_request(s, qs, codes, enc, "twice", max_tokens=size["twice"])
assert r.layout == "twice" and not r.over_limit
print(f"length rule: twice {size['twice']} > qfirst {size['qfirst']} > old {size['old']} tokens; fallback chain ok")

# 8. option rules
cases = {
    "letter": (["A: Z", "B: J", "C: V,G"], ["Z", "J", "V,G"]),
    "index": (["0: entailment", "1: neutral", "2: contradiction"], ["entailment", "neutral", "contradiction"]),
    "word": (["terms: Terms", "need_more: the rule does not say", "non_disparagement: Non-Disparagement"],
             ["Terms", "need_more: the rule does not say", "Non-Disparagement"]),
    "bool": (["false: no, the statement does not hold", "true: yes, the statement holds"], None),
    "none": (["email_addcontact", "alarm_remove"], None),
    "level": (["level 0: low", "level 1: high"], None),
}
for kind, (opts, want) in cases.items():
    assert option_kind(opts) == kind, (kind, option_kind(opts))
    assert shown_options(opts, False, "raw") == opts
    assert shown_options(opts, False, "v3") == (want or opts), (kind, shown_options(opts, False, "v3"))
assert shown_options(cases["bool"][0], False, "v3n") == ["no, the statement does not hold", "yes, the statement holds"]
assert shown_options(["A: Yes", "B: Yes"], False, "v3") == ["A: Yes", "B: Yes"]            # the names tell them apart
assert shown_options(["level 0: 0", "level 1: 1"], True, "v3") == ["level 0: 0", "level 1: 1"]   # an ordinal scale
s, qs = reqs_raw[0]
for rule in OPTION_RULES:
    for layout in LAYOUTS:
        r = render_request(s, qs, codes, enc, layout, DEFAULT_CUE, None, rule)
        pre, blocks = request_text(s, qs, codes, layout, DEFAULT_CUE, rule)
        assert [t for seg in preamble_segments(s, qs, layout, rule) for t in enc(seg)] == r.preamble
        for q, a, block in zip(qs, r.answers, blocks):
            assert [t for seg in answer_segments(q, codes, DEFAULT_CUE, rule) for t in enc(seg)] == a.ids
            assert block.endswith(CUES[DEFAULT_CUE].tail) and a.final == len(a.ids) - 1
raw = request_text(s, qs, codes, "qfirst", DEFAULT_CUE, "raw")[1]
new = request_text(s, qs, codes, "qfirst", DEFAULT_CUE, DEFAULT_OPTION_RULE)[1]
assert "(A) C: gamma" in raw[1] and "(A) gamma" in new[1] and "C: gamma" not in new[1], (raw[1], new[1])
assert raw[0] == new[0] and raw[2] == new[2]                # true / false and the ordinal scale are shown as they arrive
print(f"option rules {', '.join(OPTION_RULES)}: displayed texts, text export == token rendering; default {DEFAULT_OPTION_RULE}")

print(f"impl={args.impl} worst abs diff {worst:.3e}")
assert worst < 2e-4, worst
print("PASS")
