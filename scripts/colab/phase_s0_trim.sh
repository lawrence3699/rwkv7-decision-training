#!/bin/bash
# S0, second half, trimmed to the approved budget (2026-11-26): the A100 costs 10.99 credits/h (the plan assumed
# 6.77), so the less decisive arms read a subset. Most decisive first; every arm is resumable and skipped when
# finished, so the job can be stopped after any arm. Same arm names as phase_s0.sh (s0_report.py pairs the
# questions two arms share). Waits for a running extraction to end first.
#   jobs.start('s0trim', 'bash scripts/colab/phase_s0_trim.sh')
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f extract_features.py > /dev/null; do sleep 5; done
PY=${PY:-.venv/bin/python}; H=scripts/j5/head; C=data/pool-j5/head-corpus-v3; O=cache/s0
REV=${REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}
MAXPRE=${MAXPRE:-40000}; MAXANS=${MAXANS:-16000}; MAXSEQS=${MAXSEQS:-256}
export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fails=0
arm() {   # arm <name> <split file> <every> [extract_features arguments]
  local name=$1 file=$2 every=$3; shift 3
  if [ -f "$O/$name/info.json" ]; then echo "[s0] $name: already done"; return 0; fi
  echo "[s0] $name: start $(date '+%F %T')"
  $PY $H/extract_features.py --revision "$REV" --no-features --requests "$C/$file.jsonl" --every "$every" \
      --out "$O/$name" --max-pre-tokens "$MAXPRE" --max-ans-tokens "$MAXANS" --max-seqs "$MAXSEQS" --solo-share 1.0 "$@" \
      2>&1 | grep --line-buffered -v '^{"model"\|Loading weights'
  if [ -f "$O/$name/info.json" ]; then
    $PY -c "import json; i=json.load(open('$O/$name/info.json')); print('[s0] $name: done', i['questions'], 'questions |', i['tokens_per_second'], 'tok/s | peak', i.get('peak_gpu_gb'), 'GB |', i['seconds'], 's | layouts', i['layouts_used'])"
  else
    echo "[s0] $name: FAILED"; fails=$((fails + 1))
  fi
}
for step in ${STEPS:-twice s0b seltwice raw rev nl long v3n multi}; do
  case $step in
  twice)    arm probe.twice.paren.v3       s0_probe    1 --layout twice ;;
  s0b)      if [ -f di/work/j5-reasoning10-n${PER:-200}.jsonl.gz ]; then bash scripts/colab/phase_s0b.sh || fails=$((fails + 1));
            else echo "[s0] s0b: the rebuilt suite is not ready, skipped for now"; fi ;;
  seltwice) arm sel.twice.paren.v3         heldout_sel 2 --layout twice ;;
  raw)      arm probe.qfirst.paren.raw     s0_probe    1 --opt-rule raw --only-changed-vs v3 ;;
  rev)      arm probe.qfirst.paren.v3.rev  s0_probe    2 --perm reverse ;;
  nl)       arm probe.qfirst.answer_nl.v3  s0_probe    3 --cue answer_nl ;;
  long)     arm long.qfirst.paren.v3       long_eval   4 ;;
  v3n)      arm probe.qfirst.paren.v3n     s0_probe    1 --opt-rule v3n --only-changed-vs v3 ;;
  multi)    arm dev4.qfirst.paren.v3.multi dev_seen    12 --solo-share 0.0
            arm dev4.qfirst.paren.v3.solo  dev_seen    12 ;;
  parity)   $PY $H/check_serving.py --revision "$REV" --fork-parity 200 --every 45 --requests "$C/s0_probe.jsonl" 2>&1 \
              | grep -v "Loading weights" | tail -n 60 ;;
  *) echo "unknown step $step" ;;
  esac
done
echo "[s0] trimmed phase finished with $fails failure(s) $(date '+%F %T')"
exit $fails
