#!/bin/bash
# Step 2 of the 7.2B training plan (docs/J5_7.2B_整体训练规划_2026-11-26.md): small-scale trial on stored features.
#   bash scripts/colab/phase_s1.sh            all steps:  evalcache traincache grid summary di
#   STEPS="grid summary" bash scripts/colab/phase_s1.sh
# evalcache   features of the evaluation sets (dev 1/3, cal, both held-out halves, long 1/3); dev and sel in both
#             option orders from one preamble pass (--alt-out)
# traincache  features of the 1/10 corpus (mini), both option orders from one preamble pass
# grid        output blocks trained on the stored features: three sizes x two seeds, without Jev labels, learning
#             curve, pair share, tap subsets (PAR runs side by side; minutes each)
# summary     scripts/j5/head/s1_summary.py: one table + the pre-registered decisions + runs/s1/best.txt
# di          the best block on the rebuilt Decision Index reasoning sample (needs vm_s0b_setup.sh), one order and two
# Every extraction is resumable and skipped when finished; a finished training run (report.json) is skipped.
# Env for dry runs: PY, XARGS (model flags), XEXT (extraction only), SUB (every SUB-th request), EPOCHS, D, TDEV, PAR,
# TAPS3 / TAPS1 (the tap subsets of the two tap runs).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/head; C=${CORPUS:-data/pool-j5/head-corpus-v3}; O=${OUT:-cache/s1}; R=${RUNS:-runs/s1}
REV=${REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}
MAXPRE=${MAXPRE:-40000}; MAXANS=${MAXANS:-16000}; MAXSEQS=${MAXSEQS:-256}; SUB=${SUB:-1}; XARGS=${XARGS:-}; XEXT=${XEXT:-}
EPOCHS=${EPOCHS:-3}; D=${D:-1024}; TDEV=${TDEV:-cuda}; PAR=${PAR:-4}; TAPS3=${TAPS3:-24,28,32}; TAPS1=${TAPS1:-32}
export PYTHONPATH=src HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$O" "$R" logs
fails=0

cache() {   # cache <name> <split file> <every> <solo share> [extract_features arguments]
  local name=$1 file=$2 every=$3 solo=$4; shift 4
  if [ -f "$O/$name/info.json" ]; then echo "[s1] cache $name: already done"; return 0; fi
  echo "[s1] cache $name: start $(date '+%F %T')"
  $PY $H/extract_features.py --revision "$REV" --requests "$C/$file.jsonl" --every $((every * SUB)) --solo-share "$solo" \
      --out "$O/$name" --max-pre-tokens "$MAXPRE" --max-ans-tokens "$MAXANS" --max-seqs "$MAXSEQS" $XARGS $XEXT "$@" \
      2>&1 | grep --line-buffered -v '^{"model"\|Loading weights'
  if [ -f "$O/$name/info.json" ]; then
    $PY -c "import json; i=json.load(open('$O/$name/info.json')); print('[s1] cache $name: done', i['questions'], 'questions |', i['backbone_tokens'], 'tokens |', i['tokens_per_second'], 'tok/s | peak', i.get('peak_gpu_gb'), 'GB |', i['seconds'], 's | float16', i.get('float16'))"
  else
    echo "[s1] cache $name: FAILED"; fails=$((fails + 1))
  fi
}

EVAL="--dev $O/dev --sel $O/sel --gate $O/gate $O/long --cal $O/cal --reversed $O/dev-rev $O/sel-rev"
running=0
run() {     # run <name> <train_cached arguments>: one output block; PAR of them side by side
  local name=$1; shift
  if [ -f "$R/$name/report.json" ]; then echo "[s1] run $name: already done"; return 0; fi
  ( $PY $H/train_cached.py --train $O/train --train-alt $O/train-rev $EVAL --epochs "$EPOCHS" --d "$D" --device "$TDEV" \
        --out "$R/$name" "$@" > "logs/s1_$name.log" 2>&1
    if [ -f "$R/$name/report.json" ]; then echo "[s1] run $name: done $(date '+%T')"
    else echo "[s1] run $name: FAILED"; tail -n 6 "logs/s1_$name.log"; fi ) &
  running=$((running + 1))
  if [ "$running" -ge "$PAR" ]; then wait; running=0; fi
}

for step in ${STEPS:-evalcache traincache grid summary di}; do
  case $step in
  evalcache)
    cache sel   heldout_sel  1 1.0 --alt-out "$O/sel-rev"
    cache dev   dev_seen     3 1.0 --alt-out "$O/dev-rev"
    cache cal   cal          1 1.0
    cache gate  heldout_gate 1 1.0
    cache long  long_eval    3 1.0
    ;;
  traincache)
    cache train mini         1 0.5 --alt-out "$O/train-rev" --skip-over-limit
    ;;
  grid)
    NOJEV="--drop-soft-sources jev-1.14,jev-1.13-thirdparty"
    run zero          --mode zero
    for m in fold final set; do for s in 0 1; do run "$m-s$s" --mode $m --seed $s; done; done
    run final-nojev   --mode final $NOJEV
    run set-nojev     --mode set $NOJEV
    run final-share25 --mode final --train-share 0.25
    run final-share50 --mode final --train-share 0.5
    run set-share25   --mode set --train-share 0.25
    run set-share50   --mode set --train-share 0.5
    run fold-share25  --mode fold --train-share 0.25
    run fold-share50  --mode fold --train-share 0.5
    run final-pair100 --mode final --pair-share 1.0
    run final-nopair  --mode final --pair-share 0 --pair-share-2opt 0
    run final-taps3   --mode final --final-taps "$TAPS3"
    run final-taps1   --mode final --final-taps "$TAPS1"
    wait; running=0
    for d in "$R"/*/; do [ -f "$d/report.json" ] || { echo "[s1] no report: $d"; fails=$((fails + 1)); }; done
    ;;
  summary)
    $PY $H/s1_summary.py --runs "$R" --out "$R" || fails=$((fails + 1))
    ;;
  di)
    best=$(cat "$R/best.txt" 2>/dev/null)
    if [ -z "$best" ] || [ ! -f di/work/j5-reasoning10-n${PER:-200}.jsonl.gz ]; then
      echo "[s1] di: no best run or the rebuilt suite is not ready, skipped"; fails=$((fails + 1))
    else
      HEAD="--option head=$R/$best/output_block.pt --option report=$R/$best/report.json"
      TAG=s1-$best OPTS="$HEAD" bash scripts/colab/phase_s0b.sh || fails=$((fails + 1))
      TAG=s1-$best-2orders OPTS="$HEAD --option orders=given,reverse" bash scripts/colab/phase_s0b.sh || fails=$((fails + 1))
    fi
    ;;
  *) echo "unknown step $step" ;;
  esac
done
echo "[s1] finished with $fails failure(s) $(date '+%F %T')"
exit $fails
