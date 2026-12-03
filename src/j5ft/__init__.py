"""Full fine-tuning of an RWKV-7 backbone for the next-generation Jev (first target: RWKV7-G1l 2.9B).

Every weight is trained and nothing is added: the answer is the model's own next-token distribution over the
single-token option codes at the cue position. A trained model is an ordinary RWKV-7 checkpoint, so everything that
reads the untouched model (j5head.backbone.FrozenBackbone, j5head.predict.Predictor, the Decision Index engine,
scripts/j5/head/extract_features.py --no-features) reads a fine-tuned one without change.

Text rendering, option codes and metrics are j5head's (layout.py, codes.py, metrics.py, evalkit.py): training and
serving must see the same tokens.

model.py     TrainableRwkv: blocks called one by one (gradient checkpointing + a forked state with gradients),
             fp32 master weights with bf16 autocast, fp32 full-vocabulary readout at the cue position
loss.py      restricted cross-entropy to gold / teacher, ordinal term, two-order consistency, full-vocabulary term
data.py      windows of rendered requests: per-set cap, long-material boost, second option orders, solo share
evalft.py    read an evaluation split with any reader (trainable or frozen path) -> evalkit reports
ckpt.py      full resumable state (fp32 weights, averaged weights, optimizer, progress) and bf16 model exports
di_engine.py Decision Index engine for an exported fine-tune

Scripts live in scripts/j5/ft/: train_ft.py, eval_ft.py, finalize_ft.py, gate_ft.py, profile_ft.py,
corpus_stats.py, test_ft_tiny.py, smoke_ft_tiny.sh.
"""
