"""J5 output block for a frozen RWKV-7 backbone (first target: RWKV7-G1l 7.2B).

The backbone is never trained. A request is rendered as text, the material is read once, the recurrent state is
forked per question, and the answer is read from the logits of single-token option codes at the answer position.
The output block is a small trained correction of that readout: logits = gamma[type] * stock + delta, delta = 0 at
the start, so an untrained block IS the untouched model.

layout.py      text layout, option codes in the answer block, length rule (no model needed)
codes.py       the 255 single-token option codes of the RWKV World vocabulary (frozen in option_codes.json)
loading.py     pinned-revision model + tokenizer loading; a tiny random model for CPU tests
backbone.py    FrozenBackbone: one read of the material, state fork per question, tap vectors, stock readout
cache.py       feature shards on disk (+ mirror to durable storage), Cache reader
heads.py       OutputBlock (probe | fold | final | set | set_attn), losses, folding into LM-head rows
metrics.py     accuracy / NLL / ECE / temperature fitting (numpy)
evalkit.py     evaluation on caches, composite score, shrink / fallback buckets / temperatures, final report
predict.py     Predictor: text in -> calibrated probabilities out (the serving path)
di_engine.py   Decision Index kit engine around Predictor

Scripts live in scripts/j5/head/: build_head_corpus_v2.py, extract_features.py, train_cached.py, train_online.py,
check_serving.py, export_fold.py, test_backbone_tiny.py; di_token_profile.py (token cost of a Decision Index
public run per layout) and di_subset_rows.py (rows file of chosen DI benchmarks) read the local DI suite.
"""
