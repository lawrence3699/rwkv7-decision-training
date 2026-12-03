#!/bin/bash
# S0b: the UNTRAINED RWKV7-G1l 7.2B on the ten reasoning benchmarks of the rebuilt public Decision Index suite
# (after vm_s0b_setup.sh), through the kit's own runner and the project's engine, then the reasoning proxy and its
# rough leaderboard estimate. Env: REV, PER (rows per benchmark, as in the setup), LAYOUT (qfirst | twice), TAG,
# OPTS (more engine options, e.g. OPTS="--option orders=given,reverse": probabilities averaged over two option orders).
#   jobs.start('s0b', 'bash scripts/colab/phase_s0b.sh')
W=/content/jev-v4
cd $W && . .venv/bin/activate || exit 9
unset UV_SYSTEM_PYTHON
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REV=${REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}; PER=${PER:-200}; LAYOUT=${LAYOUT:-qfirst}; TAG=${TAG:-r10-$LAYOUT}
S=di/work/j5-reasoning10-n$PER.jsonl.gz; O=runs/di03-j5-s0/$TAG
log() { echo "[s0b] $* $(date '+%F %T')"; }
[ -f $S ] || { log "S0B FAILED no rows file (run vm_s0b_setup.sh first)"; exit 2; }
mkdir -p runs/di03-j5-s0
log "start $TAG"
python scripts/di_run_shard.py --shard 0 --of 1 --rows $S --suite-dir di/suite-0.3 --engine j5head.di_engine:J5Engine \
  --out $O --option revision=$REV --option layout=$LAYOUT ${OPTS:-} > logs/s0b_$TAG.log 2>&1 \
  || { tail -n 20 logs/s0b_$TAG.log; log "S0B FAILED run"; exit 3; }
tail -n 2 logs/s0b_$TAG.log | cut -c1-600
python scripts/j5/head/di_subset_score.py --rows $S --results $O/results.jsonl --out $O/proxy.json || { log "S0B FAILED score"; exit 4; }
log "S0B DONE $TAG"
