# rwkv7-decision-training

Training, evaluation and release code of the **RWKV7-Decision** models: decision models (single choice, multiple
choice, scoring) built on the frozen or fine-tuned RWKV-7 "G1l" backbones, serving the Jev-style `/v1/systemone`
request shape.

| Model | Recipe | Published |
|---|---|---|
| [RWKV7-Decision-2.9B](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B) (+ [GGUF](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-2.9B-GGUF)) | full fine-tune of `RWKV/RWKV7-G1l-2.9B-20261031` | 2026-12-03, our recommended model |
| [RWKV7-Decision-7.2B-OutputBlock](https://huggingface.co/RWKV-Agent-Lab/RWKV7-Decision-7.2B-OutputBlock) | frozen `RWKV/RWKV7-G1l-7.2B-20261031` + a 33.7M-parameter output block | 2026-12-03, research artifact |

This repository is **code only**: no training data, no evaluation questions, no weights. The data recipe below
rebuilds the corpus from the official *train* splits of public datasets plus our own generators; the parts that
need a paid API (Jev soft labels) are optional. Numbers quoted here are the ones measured during the two training
campaigns (November 2026) and are also in the two model cards with their protocols.

## Layout

```
src/j5ft/        full fine-tune: model wrapper (state fork, bf16 autocast, fp32 master weights), data sampler,
                 loss over the option codes, checkpoints, evaluation, Decision Index engine, CUDA WKV kernel
src/j5head/      output block: frozen-backbone feature extraction, block architectures (fold / final / set),
                 question layout, prediction, Decision Index engine
src/macjev/      the parts of our earlier Jev-Style project the two import (request schema, rendering, metrics,
                 calibration, serving schema, data gates). Only the imported subset is here.
scripts/j5/      corpus: pool conversion, official-dataset ingest, two generators, Jev soft labels, leak checks
scripts/j5/ft/   2.9B pipeline: build_corpus_v4, train_ft, eval_ft, finalize_ft, gate_ft, reports, CPU smoke test
scripts/j5/head/7.2B pipeline: build_head_corpus_v3, extract_features, train_cached, s1_summary, export, checks
scripts/colab/   what ran on the Colab VMs (phase_*.sh, vm_*.sh/.py) and the Mac-side operation scripts
scripts/release/ builders of the three Hugging Face repositories, the GGUF conversion and parity scorer
configs/j5ft/    every training configuration we ran, including the pre-registered gates (v4_pilot_gates.json)
```

Everything was run from the repository root with `PYTHONPATH=src` (plus `di/kit` for the Decision Index engine).

## Install

```bash
git clone https://github.com/lawrence3699/rwkv7-decision-training
cd rwkv7-decision-training
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,data]"              # torch, transformers 5.x, huggingface_hub, bitsandbytes, pyarrow ...
# optional: the Decision Index kit, needed by the *_di / di_* scripts and the engines
git clone https://github.com/apolinario/decision-index di/kit      # we used commit 25c6ec7 (edition 0.4)
export PYTHONPATH=src:di/kit
```

The VM setup we actually used is `scripts/colab/vm_setup_j5.sh` / `vm_setup_ft.sh` (pinned versions: torch 2.14.1
cu130, transformers 5.17.0; the 2.9B model at commit `80a22af8…`, the 7.2B at `100541a7…`).

## Recipe 1: full fine-tune of the 2.9B (RWKV7-Decision-2.9B)

Hardware: one A100 80 GB (peak 64.8 GB with gradient checkpointing, bf16 autocast and 8-bit AdamW). Throughput
8.8–9.5 M tokens/hour with the CUDA kernel in `src/j5ft/cuda/` (`model.wkv: "cuda"`, built on the VM with nvcc +
ninja); the stock Transformers forward is about 4.2 M tokens/hour. The released model read 2.62e8 tokens in 1,983
optimizer steps, 29.4 hours of training.

```bash
# 1. corpus (see "Data" below): data/pool-j5/ft-corpus-v4/core.jsonl
python scripts/j5/ft/build_corpus_v4.py index && python scripts/j5/ft/build_corpus_v4.py build
python scripts/j5/ft/build_corpus_v4.py check          # leak checks against the evaluation splits: must print PASS
# 2. untrained baseline on our own splits, through the serving path
python scripts/j5/ft/eval_ft.py --model RWKV/RWKV7-G1l-2.9B-20261031 --revision 80a22af822eb49b5c5a370abccf7a4a365f0f863 --out runs/ft29-s1/base
# 3. train (configs/j5ft/v4_main.json = the released run: lr 3.5e-6, 10% warm-up, one pass, EMA 0.995)
python scripts/j5/ft/train_ft.py --config configs/j5ft/v4_main.json --out runs/ft29-main-v4
# 4. choose the weights (our dev set + held-out half 1 only), temperatures, option orders; export
python scripts/j5/ft/finalize_ft.py --run runs/ft29-main-v4 --out runs/ft29-main-v4/final --candidates best,last-raw,last-ema --average p070,p080,p090,p100
# 5. pre-registered checks against the untrained model
python scripts/j5/ft/gate_ft.py --base runs/ft29-s1/base --new runs/ft29-main-v4/final/eval --stage main --out runs/ft29-main-v4/gate.json
```

On Colab the same steps are `scripts/colab/phase_ft.sh` (one step name per job; every step is skipped when its
result exists). Training survives the session limit: `train_ft.py` saves a resumable state at every window end,
`vm_ckpt_sync.py` mirrors it to a private Hugging Face repo while training, `vm_ckpt_restore.py` brings it back on
the next VM, and the Mac-side `ft_supervisor.zsh` starts sessions, watches, and hands over (three VMs for the
released run). The CPU flow test of this whole path with a tiny random RWKV-7 is `scripts/j5/ft/smoke_ft_tiny.sh`
(see Tests).

What the released run measured (details and protocols in the model card): Decision Index 0.3 public set, all
140,178 rows, public score 47.04; on the leaderboard's reasoning sample our conversion of the ten-task accuracy
went from 17.1 (untrained, two option orders averaged) to 39.3; MMLU-Pro 1,000 rows 32.5 → 39.8; our unseen
public-dataset tasks 56.5 → 71.5; long materials 23.6 → 66.5. Weak spots that did not move: code-output questions
(CRUXEval), GPQA, HLE, RAGTruth.

## Recipe 2: frozen 7.2B + output block (RWKV7-Decision-7.2B-OutputBlock)

The backbone is never trained. It reads every request once (features are cached), then small blocks are trained on
the cache in minutes. Feature extraction ran at about 4,800 tokens/s on an A100 (the trial used a tenth of the
corpus, 109,601 questions = 55.4 M training tokens, each question cached in two option orders, plus the evaluation
splits); block training took about 0.13 s per step.

```bash
# 1. corpus: data/pool-j5/head-corpus-v3 (build_head_corpus_v3.py; leak_check.json must say PASS)
# 2. zero-training readout + feature cache, one file per split (train, mirrored train, dev, sel, gate, cal, long)
python scripts/j5/head/extract_features.py --model RWKV/RWKV7-G1l-7.2B-20261031 --revision 100541a755612fa970f77e04c17d3b25ff7d9d29 \
    --requests data/pool-j5/head-corpus-v3/mini.jsonl --out cache/train --layout qfirst --cue paren --taps 8,16,20,24,28,32 --opt-taps 24,32
# 3. train blocks on the cache (modes zero / probe / fold / final / set); the trial grid is scripts/colab/phase_s1.sh
python scripts/j5/head/train_cached.py --mode set --train cache/train --train-alt cache/train-rev --dev cache/dev \
    --sel cache/sel --gate cache/gate --cal cache/cal --reversed cache/dev-rev cache/sel-rev --out runs/s1/set-nojev --seed 0
# 4. the pre-registered summary over the grid (decisions written before any block was trained)
python scripts/j5/head/s1_summary.py --runs runs/s1 --out runs/s1
# 5. serving path vs training path, Decision Index engine, fork parity
python scripts/j5/head/check_serving.py --revision 100541a755612fa970f77e04c17d3b25ff7d9d29 --cache cache/sel --head runs/s1/set-nojev/head.pt --engine
```

Result of the trial (18 trained variants over three sizes and two seeds, plus the untrained readout): the largest block (`set`, 33.7 M parameters) raised our
unseen tasks from 51.9 to 55.0 (36 tasks, n = 11,237) and long materials from 22.4 to 35.6, but the leaderboard's
reasoning sample did not improve (converted 20 vs 23 untrained), so the frozen-backbone route was stopped and the
2.9B full fine-tune became the main line. The block was released as a research artifact with those numbers.

## Data

The corpus is not distributed. It is rebuilt from:

- the **official train splits** of public datasets, each through an adapter in `scripts/j5/ingest_official_v4.py`
  and `scripts/j5/ingest_sources.py` (licence whitelist, names that are never trained on, line-by-line hash
  deduplication against the public Decision Index suite, contamination gates, isolation from dev / calibration);
- our earlier Jev-Style text pool converted with `scripts/j5/convert_pool_to_text.py`;
- two generators, `scripts/j5/gen_home_command.py` (home-appliance command simulator) and `scripts/j5/gen_long_read.py`
  (long-material questions);
- optional **soft labels from TypeSafe Jev 1.14** through its public API (`scripts/j5/ft/jev_soft_v4.py`, decision D3
  of the project; the released 2.9B used them for 52% of its rendered tokens). Without `TYPESAFE_API_KEY` the
  corpus is hard-labelled and the recipe still runs.

Every build ends with a leak check against the evaluation splits and the public Decision Index suite hashes
(`build_corpus_v4.py check`, `leak_check.json`). No Decision Index suite row is ever a training row, and none is in
this repository; the `di_*` scripts read a local suite you rebuild yourself with the kit (`vm_s0b_setup.sh` shows how).

## Tests

Both pipelines have a CPU flow test with a tiny random RWKV-7 (official modelling code, 4 layers × 64). They check
that the code runs and agrees with itself (kill-and-resume ends bit-identical, serving path = training path,
Decision Index engine validates); they say nothing about the real models.

```bash
# the official modelling code, copied once into a local package rwkv7_ref/ (configuration_rwkv7.py, modeling_rwkv7.py, empty __init__.py)
scripts/j5/ft/smoke_ft_tiny.sh  <dir containing rwkv7_ref/>           # full fine-tune: train, kill -9, resume, finalize, gates, DI engine
scripts/j5/ft/test_sync_tiny.sh <dir containing rwkv7_ref/>           # checkpoint sync / restore across three "VMs"
scripts/j5/head/smoke_tiny.sh   <dir containing rwkv7_ref/> <corpus>  # output block: caches, three sizes, resume, serving, exports
```

The tests read `data/pool-j5/head-corpus-v3/mini.jsonl` (a corpus must be built first) and need `di/kit`.
`scripts/j5/ft/test_wkv_cuda.py` checks the CUDA kernel against the reference recurrence (GPU only).

## Operations scripts (Colab)

`scripts/colab/` has two kinds of file. `phase_*.sh`, `vm_*.sh`, `vm_*.py`, `upload_j5.py` ran **on the VM**.
`ft_*.zsh`, `gg_session.zsh`, `cx.py`, `cx_get.py`, `set_token.py`, `tick_loop.sh`, `wait_remote.sh` ran **on the
author's Mac** and drive the `colab` CLI: they start a session, upload the code bundle, run a phase script
detached, keep the session alive, download results, and hand a training run over to a new VM when the session
limit comes. They are kept because "how to run a 30-hour fine-tune on Colab sessions" was most of the work; they
are not a product. Set `REPO_ROOT`, `COLAB_PY` (python of the google-colab-cli tool), `HF_CORPUS_REPO` and
`HF_CKPT_REPO` (your own private repos for the corpus + feature caches and for the checkpoints). The Hugging Face
token is only ever typed into `set_token.py` (getpass); nothing here reads it from a file.

## Known limits

- The code is a research pipeline written for two campaigns, not a library: paths such as `/content/jev-v4`
  (the Colab VM) and run names appear in the Colab scripts, and the configuration files are the ones we ran.
- Training of the 2.9B needs 80 GB of GPU memory as configured; the 40 GB A100 does not fit.
- The 7.2B output block code was validated end to end on the tiny model and on cached features; the released
  folder was not re-run end to end on the real 7.2B after packaging (said on its card).

## Licence and provenance

Apache-2.0 (see `LICENSE`, `NOTICE`). The base models are Apache-2.0 by the RWKV project; the official modelling code
is downloaded, not vendored. The CUDA kernel follows the structure of RWKV-LM's training kernel and adds the carried
state. This project is not affiliated with TypeSafe AI or Jev. Parts of this code were written with AI coding
assistants.

```bibtex
@misc{rwkv7decisiontraining2026,
  title  = {rwkv7-decision-training: training and evaluation code of the RWKV7-Decision models},
  author = {RWKV-Agent-Lab},
  year   = {2026},
  url    = {https://github.com/lawrence3699/rwkv7-decision-training}
}
```
