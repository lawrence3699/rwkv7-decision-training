#!/bin/bash
# S0 of the next-generation Jev output block: the UNTRAINED RWKV7-G1l 7.2B read with full probabilities.
# Every arm is one zero-training readout (extract_features.py --no-features): resumable, skipped when finished.
#
#   bash scripts/colab/phase_s0.sh probe      speed + memory on a slice, then fork-vs-full parity (run this first)
#   bash scripts/colab/phase_s0.sh main       the comparison arms, most important first
#   bash scripts/colab/phase_s0.sh long       the long-material set (a quarter of all S0 tokens on its own)
#   bash scripts/colab/phase_s0.sh extra      arms that only refine (multi vs solo, v3n)
#
# Arm names: <split>.<layout>.<cue>.<rule>[.rev|.multi|.solo]   (scripts/j5/head/s0_report.py reads them)
# Env: REV (backbone commit), MAXPRE / MAXANS / MAXSEQS (batch budget, set from the probe), PY, XARGS (extra
# arguments for every model run, e.g. the tiny-model flags of a local dry run), XEXT (extra arguments for the
# extractions only), SUB (take every SUB-th request: dry runs only).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/head; C=${CORPUS:-data/pool-j5/head-corpus-v3}; O=${OUT:-cache/s0}
REV=${REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}
MAXPRE=${MAXPRE:-40000}; MAXANS=${MAXANS:-16000}; MAXSEQS=${MAXSEQS:-256}; SUB=${SUB:-1}; XARGS=${XARGS:-}; XEXT=${XEXT:-}
export PYTHONPATH=src HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$O"
fails=0

arm() {   # arm <name> <split file> <every> [extract_features arguments]
  local name=$1 file=$2 every=$3; shift 3
  if [ -f "$O/$name/info.json" ]; then echo "[s0] $name: already done"; return 0; fi
  echo "[s0] $name: start $(date '+%F %T')"
  $PY $H/extract_features.py --revision "$REV" --no-features --requests "$C/$file.jsonl" --every $((every * SUB)) \
      --out "$O/$name" --max-pre-tokens "$MAXPRE" --max-ans-tokens "$MAXANS" --max-seqs "$MAXSEQS" $XARGS $XEXT "$@" \
      2>&1 | grep --line-buffered -v '^{"model"' 
  if [ -f "$O/$name/info.json" ]; then
    $PY -c "import json; i=json.load(open('$O/$name/info.json')); print('[s0] $name: done', i['questions'], 'questions |', i['tokens_per_second'], 'tok/s | peak', i.get('peak_gpu_gb'), 'GB |', i['seconds'], 's | layouts', i['layouts_used'])"
  else
    echo "[s0] $name: FAILED"; fails=$((fails + 1))
  fi
}

case "${1:-main}" in
probe)
  # 1 in 10 of the probe file: speed and peak memory with the default batch budget
  arm speed.qfirst.paren.v3 s0_probe 10 --solo-share 1.0
  # the state fork on the loaded model, in the precision it runs in (gate: argmax >= 0.995, mean |dp| <= 0.005)
  $PY $H/check_serving.py --revision "$REV" --fork-parity 200 --every $((45 * SUB)) --requests "$C/s0_probe.jsonl" \
      --strict $XARGS 2>&1 | tail -n 12 || fails=$((fails + 1))
  $PY $H/check_serving.py --revision "$REV" --fork-parity 60 --every $((30 * SUB)) --requests "$C/long_eval.jsonl" \
      --strict $XARGS 2>&1 | tail -n 12 || fails=$((fails + 1))
  ;;
main)
  arm probe.qfirst.paren.v3        s0_probe    1 --solo-share 1.0
  arm sel.qfirst.paren.v3          heldout_sel 1 --solo-share 1.0
  arm probe.twice.paren.v3         s0_probe    1 --solo-share 1.0 --layout twice
  arm sel.twice.paren.v3           heldout_sel 1 --solo-share 1.0 --layout twice
  arm probe.qfirst.paren.raw       s0_probe    1 --solo-share 1.0 --opt-rule raw
  arm probe.qfirst.answer_nl.v3    s0_probe    1 --solo-share 1.0 --cue answer_nl
  arm probe.qfirst.paren.v3.rev    s0_probe    1 --solo-share 1.0 --perm reverse
  ;;
long)
  arm long.qfirst.paren.v3         long_eval   1 --solo-share 1.0
  ;;
extra)
  arm dev4.qfirst.paren.v3.multi   dev_seen    4 --solo-share 0.0
  arm dev4.qfirst.paren.v3.solo    dev_seen    4 --solo-share 1.0
  arm probe.qfirst.paren.v3n       s0_probe    1 --solo-share 1.0 --opt-rule v3n
  arm sel.qfirst.paren.v3.rev      heldout_sel 1 --solo-share 1.0 --perm reverse
  ;;
*) echo "usage: phase_s0.sh probe|main|long|extra"; exit 2 ;;
esac
echo "[s0] phase ${1:-main} finished with $fails failure(s) $(date '+%F %T')"
exit $fails
