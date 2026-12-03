#!/bin/bash
# S0b setup on the Colab VM (after vm_setup_j5.sh): clone the public Decision Index kit at the pinned commit and
# REBUILD the public 0.3 suite from its official sources on this VM (the laptop's copy is never uploaded), then cut
# the ten reasoning benchmarks (at most PER rows each) into di/work/. CPU + network only, so it can run next to the
# GPU arms. Evaluation only: nothing under di/ is ever read by training code.
# Needs HF_TOKEN (one source is gated): jobs.start('s0bsetup', 'bash scripts/colab/vm_s0b_setup.sh', token=True).
# Log ends with "S0BSETUP DONE" or "S0BSETUP FAILED <step>".
W=/content/jev-v4
cd $W && . .venv/bin/activate || exit 9
unset UV_SYSTEM_PYTHON PYTHONPATH
log() { echo "[s0bsetup] $* $(date '+%F %T')"; }
fail() { log "S0BSETUP FAILED $*"; exit 1; }
KIT_COMMIT=${KIT_COMMIT:-25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d}
PER=${PER:-200}
log start
if [ ! -d di/kit/.git ]; then
  mkdir -p di && git clone -q https://github.com/apolinario/decision-index.git di/kit || fail clone
fi
(cd di/kit && git checkout -q "$KIT_COMMIT" && git log -1 --format='kit %h %ci %s') || fail checkout
uv pip install -q --python .venv/bin/python "pyarrow>=20" "pandas>=2.0" "mido>=1.3" "python-chess>=1.10" "tiktoken>=0.7" "httpx>=0.27,<1" "scipy>=1.11" || fail deps
python -c "import torch, transformers, numpy, huggingface_hub; print('kept', torch.__version__, transformers.__version__, numpy.__version__, huggingface_hub.__version__)" || fail imports
cd di || fail cd
export HF_HUB_DISABLE_XET=1 PYTHONPATH=$W/di/kit
if [ ! -f work/artifacts/benchmark-suite/release-v1-rebuilt/manifest.json ]; then
  log "suite rebuild (fetch + normalize)"
  env -u HF_HUB_DISABLE_IMPLICIT_TOKEN python -m decision_index suite rebuild --work work > $W/logs/di_rebuild.log 2>&1 \
    || { tail -n 30 $W/logs/di_rebuild.log; fail rebuild; }
fi
log "pinned rebuild"
env -u HF_HUB_DISABLE_IMPLICIT_TOKEN python $W/scripts/colab/di_rebuild_pinned.py --work work > $W/logs/di_rebuild_pinned.log 2>&1 \
  || { tail -n 30 $W/logs/di_rebuild_pinned.log; fail rebuild_pinned; }
tail -n 3 $W/logs/di_rebuild_pinned.log
python -m decision_index suite import \
  --rows work/artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz \
  --added-rows work/artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz \
  --gsm8k-rows work/artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz > $W/logs/di_import.log 2>&1 \
  || { tail -n 30 $W/logs/di_import.log; fail import; }
tail -n 8 $W/logs/di_import.log
python -m decision_index suite verify --dir suite-0.3 > $W/logs/di_verify.json 2>&1 || fail verify
python -c "import json,sys; r=json.load(open('$W/logs/di_verify.json')); print({k: r.get(k) for k in ('edition','match','added_match','gsm8k_match','exclusions_match','subsets_match')}); sys.exit(0 if r.get('match') else 1)" || fail verify_
cd $W || fail cd
PYTHONPATH=$W/src:$W/di/kit python scripts/j5/head/di_subset_rows.py --suite-dir di/suite-0.3 --set reasoning10 \
  --per-dataset "$PER" --headline-tracks --cap iSarcasmEval=600 --out di/work/j5-reasoning10-n$PER.jsonl.gz || fail subset
# v4 round (2026-11-29), evaluation only: the rest-of-index sample of the same-skill probe and 1,000 MMLU-Pro rows
PYTHONPATH=$W/src:$W/di/kit python scripts/j5/head/di_panel_rows.py --suite-dir di/suite-0.3 --out di/work/j5-panel-rest.jsonl.gz > $W/logs/di_panel_rows.json 2>&1 \
  && python -c "import json; d=json.load(open('$W/logs/di_panel_rows.json')); print('[s0bsetup] probe sample:', d['benchmarks'], 'benchmarks,', d['rows'], 'rows')" \
  || log "probe sample NOT cut (see logs/di_panel_rows.json)"
PYTHONPATH=$W/src:$W/di/kit python scripts/j5/head/di_subset_rows.py --suite-dir di/suite-0.3 --datasets "MMLU-Pro" --per-dataset 1000 \
  --out di/work/j5-mmlupro-n1000.jsonl.gz 2>&1 | tr -d '\n' | cut -c1-200 || log "MMLU-Pro sample NOT cut"
echo
df -h /content | tail -n 1
log "S0BSETUP DONE"
