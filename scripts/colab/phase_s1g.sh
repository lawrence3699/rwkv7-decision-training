#!/bin/bash
# Step 2, the training grid only, as a fallback driver for phase_s1.sh when time is short: the SAME 19 runs with the
# same settings, but started in order of importance for the pre-registered decisions, from a pool that refills as soon
# as one run ends, and with a deadline after which no new run starts. Finished runs (report.json) are skipped, so it
# can take over from phase_s1.sh (stop that job first: both would write the same folders).
#   PAR=6 DEADLINE_EPOCH=$(date -d "2026-11-26 15:40" +%s) bash scripts/colab/phase_s1g.sh     (no new run after it)
#   then: STEPS="summary di" bash scripts/colab/phase_s1.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/head; O=${OUT:-cache/s1}; R=${RUNS:-runs/s1}
EPOCHS=${EPOCHS:-3}; D=${D:-1024}; TDEV=${TDEV:-cuda}; PAR=${PAR:-6}; TAPS3=${TAPS3:-24,28,32}; TAPS1=${TAPS1:-32}
END=${DEADLINE_EPOCH:-4102444800}
export PYTHONPATH=src HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${THREADS:-2}
mkdir -p "$R" logs
EVAL="--dev $O/dev --sel $O/sel --gate $O/gate $O/long --cal $O/cal --reversed $O/dev-rev $O/sel-rev"
NOJEV="--drop-soft-sources jev-1.14,jev-1.13-thirdparty"

spec() {    # the arguments of one named run: identical to phase_s1.sh
  case $1 in
    zero)          echo "--mode zero" ;;
    fold-s[01]|final-s[01]|set-s[01]) echo "--mode ${1%-s*} --seed ${1#*-s}" ;;
    final-nojev)   echo "--mode final $NOJEV" ;;
    set-nojev)     echo "--mode set $NOJEV" ;;
    final-share25) echo "--mode final --train-share 0.25" ;;
    final-share50) echo "--mode final --train-share 0.5" ;;
    set-share25)   echo "--mode set --train-share 0.25" ;;
    set-share50)   echo "--mode set --train-share 0.5" ;;
    fold-share25)  echo "--mode fold --train-share 0.25" ;;
    fold-share50)  echo "--mode fold --train-share 0.5" ;;
    final-pair100) echo "--mode final --pair-share 1.0" ;;
    final-nopair)  echo "--mode final --pair-share 0 --pair-share-2opt 0" ;;
    final-taps3)   echo "--mode final --final-taps $TAPS3" ;;
    final-taps1)   echo "--mode final --final-taps $TAPS1" ;;
    *) return 1 ;;
  esac
}

ORDER=${ORDER:-zero final-s0 set-s0 fold-s0 final-s1 set-s1 fold-s1 set-share50 set-share25 final-share50 fold-share50 final-share25 fold-share25 set-nojev final-pair100 final-nopair final-nojev final-taps3 final-taps1}
running=0; skipped=""
for name in $ORDER; do
  if [ -f "$R/$name/report.json" ]; then echo "[s1g] run $name: already done"; continue; fi
  args=$(spec "$name") || { echo "[s1g] unknown run $name"; continue; }
  if [ "$running" -ge "$PAR" ]; then wait -n; running=$((running - 1)); fi
  if [ "$(date +%s)" -ge "$END" ]; then skipped="$skipped $name"; continue; fi
  ( $PY $H/train_cached.py --train $O/train --train-alt $O/train-rev $EVAL --epochs "$EPOCHS" --d "$D" --device "$TDEV" \
        --out "$R/$name" $args > "logs/s1_$name.log" 2>&1
    if [ -f "$R/$name/report.json" ]; then echo "[s1g] run $name: done $(date '+%T')"
    else echo "[s1g] run $name: FAILED"; tail -n 6 "logs/s1_$name.log"; fi ) &
  echo "[s1g] run $name: start $(date '+%T')"
  running=$((running + 1))
done
wait
[ -n "$skipped" ] && echo "[s1g] NOT RUN (deadline):$skipped"
echo "[s1g] grid finished $(date '+%F %T')"
