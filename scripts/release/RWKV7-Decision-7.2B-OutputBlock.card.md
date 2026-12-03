---
license: apache-2.0
base_model: RWKV/RWKV7-G1l-7.2B-20261031
base_model_relation: adapter
pipeline_tag: text-classification
language:
  - en
  - zh
tags:
  - rwkv
  - rwkv7
  - decision-model
  - output-head
  - frozen-backbone
  - classification
  - research-artifact
---

# RWKV7-Decision-7.2B-OutputBlock

**A small trained output block for the frozen [RWKV7-G1l 7.2B](https://huggingface.co/RWKV/RWKV7-G1l-7.2B-20261031)
model.** ⟨PARAMS_M⟩M trained parameters (about ⟨PARAM_SHARE⟩ of the backbone's parameter count) read hidden states of
six layers of the frozen model and correct its own readout of single-token option codes. Give it a state (text or
JSON) and typed questions (true/false, choice, score); it returns a probability for every option in one pass, without
generating text. No backbone weight is changed. The backbone is **not** in this repository: it is downloaded from its
own repository at a pinned commit. By **RWKV-Agent-Lab**, Apache-2.0.

**This is a research artifact, not our recommended decision model.** It is the block kept from a small-scale trial
(2026-11-26, a tenth of our corpus). On our own held-out tasks it is more accurate than the untouched model
(+⟨GATE_GAIN⟩ points over ⟨GATE_TASKS⟩ unseen tasks; +⟨LONG_GAIN⟩ on long documents) and has a lower log loss, but
it does not help on a sample of public reasoning benchmarks, and it missed two of the five checks we had set before
the run. We then stopped the frozen-backbone path and fine-tuned the whole model instead: for actual use take
[RWKV7-Decision-2.9B](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B). This block is published so that the
result, including where it fails, can be inspected and reproduced.

| | **Frozen 7.2B + this block** | the same frozen model, its own readout |
|---|---:|---:|
| Unseen tasks, our own held-out rows (accuracy averaged over ⟨GATE_TASKS⟩ tasks, n = ⟨GATE_N⟩) | **⟨GATE_FINAL⟩%** | ⟨GATE_STOCK⟩% |
| Long documents, our own held-out rows (⟨LONG_TASKS⟩ tasks, n = ⟨LONG_N⟩) | **⟨LONG_FINAL⟩%** | ⟨LONG_STOCK⟩% |
| Log loss per question on the unseen tasks | **⟨GATE_NLL_FINAL⟩** | ⟨GATE_NLL_STOCK⟩ (⟨GATE_NLL_TEMP⟩ with a fitted temperature and no trained weights) |
| Expected calibration error on the unseen tasks | ⟨GATE_ECE_FINAL⟩ | ⟨GATE_ECE_STOCK⟩ (⟨GATE_ECE_TEMP⟩ with a fitted temperature and no trained weights) |
| Sample of public reasoning benchmarks (mean skill, one option order, n = ⟨R_N⟩) | ⟨R1_B⟩ | ⟨R1_A⟩ |
| Trained parameters | ⟨PARAMS⟩ | 0 |

<sub>"Its own readout" = the same rendering and the same frozen backbone, the model's own next-token logits over the
option codes, no trained weights and no temperature. Reasoning sample: difference ⟨R1_DIFF⟩, 95% interval ⟨R1_CI⟩
(paired resampling). Protocols under [Results](#results).</sub>

## What it does

A state and a typed question go in; a probability for every option comes out. The model cannot answer outside the
options it is given.

- **choice**: pick one of N named options (up to 255 in one pass, more in two rounds);
- **noul** (yes/no): the probability that a statement about the state is true;
- **score**: a distribution over 2 to 10 ordered levels.

```python
from rwkv7_output_block import Rwkv7OutputBlock

m = Rwkv7OutputBlock(".")       # this folder; downloads the frozen 7.2B backbone (bfloat16, CUDA) on first use

state = {"ticket": "My card was charged twice for order 1832.", "plan": "pro", "history": ["refund requested 2 days ago"]}

# several questions about one state: one call, the state is read once
out = m.decide(state, {
    "team":    {"type": "choice", "instructions": "Which team should handle this?",
                "criteria": {"billing": "payments and refunds", "tech": "bugs and outages", "sales": None}},
    "refund":  {"type": "noul", "instructions": "The customer is asking for a refund."},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["not urgent", {"label": "soon", "description": "within a day"}, "immediately"]},
})
out["answers"]["team"]["probabilities"]   # {"billing": p, "tech": p, "sales": p}
out["answers"]["refund"]["noul"]          # probability that the statement is true
out["answers"]["urgency"]["probabilities"]

# one question at a time
m.ask(state, "The customer is asking for a refund.")                                  # true / false
m.ask(state, "Which team should handle this?", options=["billing", "tech", "sales"])  # choice
m.ask(state, "How urgent is this?", levels=["not urgent", "soon", "immediately"])     # score

base = Rwkv7OutputBlock(".", block=False)  # the frozen model's own readout, same rendering: the comparison column above
```

## Quick start

```bash
hf download RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock --local-dir rwkv7-output-block
cd rwkv7-output-block && pip install -r requirements.txt
python rwkv7_output_block.py --state "My card was charged twice for order 1832." \
       --question "Which team should handle this?" --options '["billing", "tech", "sales"]'
python rwkv7_output_block.py --no-block --state "..." --question "..."     # the same backbone without the block
```

The first run downloads the backbone (about 14.4 GB, bfloat16) from
[RWKV/RWKV7-G1l-7.2B-20261031](https://huggingface.co/RWKV/RWKV7-G1l-7.2B-20261031) at commit `⟨REVISION⟩` and executes
that repository's model code (`trust_remote_code`). A CUDA GPU that holds the backbone is required; the block itself is
⟨BYTES_MB⟩ MB. `rwkv7_output_block.py` calls the scorer under `src/` (sha256 of every module in `manifest.json`) and
adds no arithmetic of its own.

## Results

Protocols were fixed before the run (see [Checks set before the run](#checks-set-before-the-run)). Every number below is
accuracy averaged over tasks unless it says otherwise; "untrained" is the frozen model's own readout in the same
rendering; one question per request; one option order (as stored). Temperatures were fitted on separate calibration
rows, never on evaluation rows. Full tables: `validation/heldout_results.json`.

### Our own held-out rows

Rows of our corpus that were kept out of training. The unseen tasks come from ⟨GATE_UNITS⟩ held-out source units
whose tasks and texts are in no training row (`leak_check` passed). Four groups of rows, with different roles:

⟨TABLE_SPLITS⟩

The kept block is the one of ⟨N_TRAINED⟩ trained variants with the highest combined development + selection score,
by a rule fixed before the run; nothing was chosen on the test half. The test half was read for every variant
afterwards: ⟨BETTER_ON_GATE⟩ (`validation/trial_variants.json`).

**Calibration is not what the block adds.** The untrained readout is over-confident (ECE ⟨GATE_ECE_STOCK⟩ on the test
half), but a single temperature per question type fitted on the calibration rows, with no trained weights, already
brings it to ⟨GATE_ECE_TEMP⟩; the block reaches ⟨GATE_ECE_FINAL⟩ (choice ⟨GATE_ECE_CHOICE⟩, true/false
⟨GATE_ECE_NOUL⟩, score ⟨GATE_ECE_SCORE⟩; the score type is worse than with the temperature alone, ⟨GATE_ECE_SCORE_TEMP⟩).
What the block adds is accuracy (+⟨GATE_GAIN⟩ points) and a lower log loss (⟨GATE_NLL_FINAL⟩ against ⟨GATE_NLL_TEMP⟩
for the temperature alone and ⟨GATE_NLL_STOCK⟩ raw).

**Test half by question type, number of options and length** (accuracy per question):

⟨TABLE_BREAKDOWN⟩

**Where the gain comes from.** A breakdown made after the run, by what was held out: a whole *task* of a procedurally
generated or distilled corpus (plus one task of our own generators), or a whole underlying *dataset* of a public mix:

⟨TABLE_GROUPS⟩

<details>
<summary>All ⟨GATE_TASKS⟩ tasks of the test half</summary>

⟨TABLE_GATE_TASKS⟩

‡ The gold label of these tasks is the top answer of TypeSafe Jev 1.13 as recorded in the third-party corpus, not a
human label. Sources are given as the dataset behind the task (via the public mix it was taken from); licences as
recorded at ingestion.
</details>

<details>
<summary>The ⟨LONG_TASKS⟩ counted tasks of the long-document rows (n = ⟨LONG_N⟩; the ⟨LONG_PRESENT⟩ tasks present include ⟨LONG_UNCOUNTED⟩ with fewer than 20 questions, not counted)</summary>

⟨TABLE_LONG_TASKS⟩
</details>

### Public reasoning benchmarks: no gain

A sample of the public Decision Index 0.3 suite: ⟨R_N⟩ requests from its ten reasoning benchmarks (about 200 per
benchmark), answered by the frozen model with and without the block, scored with the kit's metrics; skill =
max(0, (score − chance) / (1 − chance)) × 100, mean over the ten benchmarks. This is a sample, **not** the Decision
Index; no Index score is claimed. Intervals are 95% intervals of the difference (block − untrained) from 300 paired
resamples of the rows within each benchmark.

⟨TABLE_REASONING⟩

<sub>† The official *train* split of this benchmark is in the training data (never its test rows), so this is not
zero-shot. The training data also contains our own generated tasks modelled on two of the benchmark types (code-output
prediction as in CRUXEval; templated arithmetic word problems as in GSM8K) and two other NLI datasets (WANLI, SNLI),
not ANLI. No rows of the other benchmarks are in training. These runs used the original trained weights of the trial
(see [Provenance](#provenance-of-the-released-weights)). For scale: on the same ⟨R_N⟩ rows,
[RWKV7-Decision-2.9B](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B) reaches a mean skill of 37.3 with
one order and 39.3 with two.</sub>

### Checks set before the run

⟨TABLE_CHECKS⟩

Order agreement is the share of two-option questions on the selection half that get the same answer when the two
options are shown in the other order; it rose from ⟨SEL_AGREE_STOCK⟩% to ⟨SEL_AGREE_FINAL⟩% (n = ⟨SEL_AGREE_N⟩) but
stays far below the 95% line.

### What the trial showed

Three block sizes, two seeds each, trained on the same features (gain on the test half, accuracy over tasks):

⟨TABLE_SIZES⟩

Learning curve of the large block: a quarter, a half and all of the training sample give +⟨LC25⟩, +⟨LC50⟩ and
+⟨LC100⟩ points on the test half (same number of steps).

Other comparisons (test-half accuracy over tasks, %):

⟨TABLE_VARIANTS⟩

The largest change on the test half among these comparisons is ⟨VAR_MAX⟩ points (⟨VAR_MAX_WHAT⟩); for comparison,
two seeds of the same ⟨VAR_SEED_SIZE⟩ block differ by ⟨VAR_SEED_GAP⟩ points there. **These comparison runs used
soft labels distilled from TypeSafe Jev 1.14 via its public API as targets where available; the released block did
not** (see [Training](#training)). An exploratory block trained without the distilled and procedural corpora
(⟨SETPUB_Q⟩ training questions) gains +⟨SETPUB_GAIN⟩ points on the test half instead of +⟨GATE_GAIN⟩.

### Provenance of the released weights

- The trial's own weight file of this block was not kept. `output_block.pt` is a **retrain** from the same cached
  features with the same seed and settings; its training report equals the original on every shared number
  (⟨RETRAIN_EQUAL⟩ numeric values compared, 0 differ; `validation/heldout_results.json` → `retrain_vs_original`).
  All held-out numbers above are read from that report.
- The serving-path check (⟨SERVE_N⟩ test-half questions rendered and read by the serving code against the cached
  training features: ⟨SERVE_AGREE⟩% same answer, mean absolute probability difference ⟨SERVE_MEAN_DP⟩, largest
  ⟨SERVE_MAX_DP⟩; `validation/serving_check.json`) and the reasoning-benchmark runs were made with the **original**
  trained weights (sha256 `⟨ORIGINAL_SHA⟩`) and the 2026-11-26 version of the scorer.
- The scorer shipped under `src/` is the project's current version, the same modules as in RWKV7-Decision-2.9B.
  ⟨MODULES_CHANGED⟩ of the ⟨MODULES_TOTAL⟩ modules changed since the trial (additions: a length-based layout choice,
  local fine-tune loading, few-shot options; none is used here). `validation/release_checks.json` records the checks
  made on this exact folder: the shipped weights and modules recompute the held-out tables from the cached features on
  CPU, the run script answers on a tiny test model, and the 2026-11-26 and the shipped scorer give the same
  probabilities on that test model.
- **The released folder was not run end to end on the 7.2B backbone before publication** (the evaluated numbers come
  from the trial's runs). Reports of a mismatch are welcome in the Community tab.

## How it works

- **One rendering.** The state and the list of questions are rendered as text; each question then gets its own short
  answer part that ends in a cue. Options are shown with single-token codes. Nothing is generated.
- **Read once, fork per question.** RWKV-7 is recurrent: after the state has been read, everything the model knows
  about it is a fixed-size state per layer. Each question continues from a copy of that state.
- **The block.** At the cue, the frozen model's own next-token logits over the shown option codes are `z0`. The block
  reads the hidden states of layers ⟨TAPS⟩ at the cue (question vector) and of layers ⟨OPT_TAPS⟩ at the end of each
  option line (one vector per option), mixes the taps with learned weights, passes the option vectors through
  ⟨DEPTH⟩ permutation-invariant set layers (each option sees the mean and the maximum over all options and the
  question vector; no attention), and ends in a linear layer that gives one correction per option. The answer is
  `softmax((gamma[type] · z0 + correction) / T[type])`. The correction is zero at initialisation, so an untrained block
  answers exactly like the frozen model. Width ⟨D⟩, ⟨PARAMS⟩ parameters, float32 (⟨BYTES_MB⟩ MB).
- **Temperatures.** One per question type, fitted on separate calibration rows and accepted only when they helped on
  the other half of those rows: ⟨TEMPS⟩.
- **More than 255 options** are answered in two rounds (groups first, then the finalists together).

## Scope and limits

- **Hardware.** Evaluated on one A100 80GB (bfloat16; batched feature extraction peaked at ⟨PEAK_GB⟩ GB). Smaller
  GPUs are untested; the backbone alone needs about 14.4 GB.
- **Remote code.** The backbone repository's model code runs (`trust_remote_code`). `output_block.pt` is loaded with
  `torch.load(..., weights_only=True)`.
- **Text only.** No image input. **34,304 tokens** is the context the backbone was trained with; a longer request is
  still answered, outside what was evaluated.
- **What was evaluated:** one question per request and one option order (as given). `orders="given,reverse"` and
  several questions per request work but were not evaluated with this block.
- **Decision Index.** The training data was de-duplicated against the public Decision Index 0.3 suite and uses no
  suite rows or suite build scripts; it includes the official train splits of several benchmarks (see above).
- **Decisions only.** The block scores the options you give it. It does not generate text and takes no actions.

## Training

- **Backbone:** [RWKV/RWKV7-G1l-7.2B-20261031](https://huggingface.co/RWKV/RWKV7-G1l-7.2B-20261031) (revision
  `⟨REVISION_SHORT⟩`), Apache-2.0, frozen: its hidden states and option-code logits were extracted once (float16 cache)
  and the block was trained on the cache.
- **Data:** a tenth of our corpus: ⟨TRAIN_Q⟩ questions in ⟨TRAIN_REQ⟩ requests (⟨TRAIN_CATS⟩ task categories), each
  question also cached in a second option order.
- **Optimisation:** ⟨EPOCHS⟩ passes, ⟨STEPS⟩ steps of ⟨BS⟩ questions, AdamW (learning rate ⟨LR⟩, weight decay ⟨WD⟩,
  ⟨WARMUP⟩ warm-up), dropout ⟨DROPOUT⟩, label smoothing ⟨SMOOTHING⟩, an ordinal term (weight ⟨ORDINAL⟩) for score
  questions, and a consistency term (weight ⟨CONSISTENCY⟩) between the two option orders, shown for ⟨PAIR2⟩ of the
  two-option questions and ⟨PAIR⟩ of the others. Seed ⟨SEED⟩.
- **Targets:** the gold label. Where the corpus carries a probability distribution from the data source itself
  (`native`, `source-annotators`, Open-Jev) it is mixed in (weight ⟨KL⟩). **The soft labels distilled from TypeSafe
  Jev 1.14 and the Jev 1.13 distributions of the third-party corpus were removed from the targets of this block**
  (`--drop-soft-sources ⟨DROP⟩`); the Jev 1.14 rows then train on their dataset's or generator's own gold label, the
  Jev 1.13 rows on that corpus's recorded top answer.
- **Selection:** the checkpoint at step ⟨STEP_KEPT⟩ (evaluated every ⟨EVAL_EVERY⟩ steps; the average of the last
  ⟨AVG_LAST⟩ snapshots was compared and not kept), shrinkage factor and per-bucket fallback to the untrained readout
  chosen on the development and selection rows (both kept at "no shrinkage, no fallback"); temperatures on the
  calibration rows. `readout.json` has the record.
- **Cost of the trial:** each of the ⟨N_TRAINED⟩ variants trained in minutes on the cached features (about 0.13 s per
  step); the extraction of the features (⟨TRAIN_TOKENS_M⟩M training tokens read at ⟨TOK_S⟩ tokens/s, plus the
  evaluation sets) was the main cost.
- **Code:** [rwkv7-decision-training](https://github.com/lawrence3699/rwkv7-decision-training): `scripts/j5/head/extract_features.py` (feature cache),
  `train_cached.py` (the block), `s1_summary.py` (the pre-registered summary), the trial grid `scripts/colab/phase_s1.sh`.

<!-- BEGIN DATA_LICENCES -->
## Training data and licences

- **Backbone:** RWKV7-G1l 7.2B (BlinkDL / RWKV), Apache-2.0; not included, downloaded from its own repository with
  its own `LICENSE` and `NOTICE`.
- **Labels of the ⟨TRAIN_Q⟩ training questions.** ⟨PCT_GOLD⟩% have only the dataset's or generator's own label.
  ⟨PCT_JEV14⟩% also carry a distribution distilled from TypeSafe Jev 1.14 via its public API, **not used** as a target
  for this block. ⟨PCT_JEV13⟩% come from the third-party corpus
  [ericlewis/jev-distill-corpus-v3-typed-decisions](https://huggingface.co/datasets/ericlewis/jev-distill-corpus-v3-typed-decisions)
  (upstream SargeDev/jev-distill-corpus-v3, Apache-2.0), whose recorded label is the top answer of Jev 1.13; the block
  trained on that label, not on the distribution. ⟨PCT_NATIVE⟩% carry a distribution from the data source itself
  (`native`), ⟨PCT_ANNOT⟩% from the source's annotators, ⟨PCT_OPENJEV⟩% a label or distribution from that corpus's
  Open-Jev stream ([ZefanCai/Open-Jev](https://huggingface.co/datasets/ZefanCai/Open-Jev), CC0); these were used.
- **Sources** (by name; `validation/data_sources.json` has the licence and the label flags of each; row counts are not
  published):

⟨TABLE_LICENCES⟩

- **Generated data** (our own code, no third-party text): household-device command cases, long-document reading
  cases, tool and API catalogues, procedural tasks, programmatic tables, and a small set of questions written by an
  LLM.
- **Decision Index hygiene:** every training row was checked against the texts of the public Decision Index 0.3 suite
  (a row is dropped when its whole state, a long state string, its instructions or a long option equals a suite
  text); official test splits were never opened. No suite rows and no suite build scripts were used.
- **Evaluation-only data** (0 training rows): the held-out tasks and documents above, the calibration rows, and the
  Decision Index sample.
<!-- END DATA_LICENCES -->

## Files

| | |
|---|---|
| `output_block.pt` | the block (float32, ⟨BYTES_MB⟩ MB), sha256 `⟨SHA256⟩`; a plain `state_dict` plus its configuration |
| `readout.json` | what the runtime needs (backbone commit, rendering, temperatures, shrinkage, fallback buckets) and the training and selection record |
| `rwkv7_output_block.py`, `src/` | the runtime: `src/` is the scorer, `rwkv7_output_block.py` loads the block and checks it against `manifest.json` |
| `validation/` | held-out tables, the trial's variants, the reasoning sample, the serving check, the data sources, the checks made on this folder |
| `manifest.json` | sha256 and size of every file |

## Disclaimers

> **Not affiliated with TypeSafe AI or Jev.** This block was trained without the distilled Jev 1.14 soft labels, but
> ⟨PCT_JEV13⟩% of its training questions carry labels that are Jev 1.13's top answer as recorded in a third-party corpus,
> and the other variants of the trial used soft labels distilled from TypeSafe Jev 1.14 via its public API. No Jev
> weights or code are included. The providers' terms of use may restrict how models trained on such outputs may be
> used, so check them for your use case.

**AI disclosure:** code written with AI coding assistants (Claude Code) under the maintainer's direction; the
maintainer designed the project, trained the block and verified the results.

## Licence

Apache-2.0 for the block, the runtime and this card. The backbone RWKV7-G1l 7.2B is Apache-2.0 and is not
redistributed here; `NOTICE` lists what this repository adds.

## Citation

```bibtex
@misc{rwkv7decision72boutputblock2026,
  title        = {RWKV7-Decision-7.2B-OutputBlock: a trained output block for the frozen RWKV7-G1l 7.2B},
  author       = {RWKV-Agent-Lab},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock}},
  note         = {Output block for RWKV/RWKV7-G1l-7.2B-20261031 (frozen); research artifact}
}
```

## Contact

Maintainer: [chaoliangUNSW](https://huggingface.co/chaoliangUNSW) (RWKV-Agent-Lab). Questions and reports: the
Community tab of this repository.
