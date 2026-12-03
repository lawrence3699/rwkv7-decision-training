#!/bin/bash
# Format round (2026-11-27): ways of ASKING the untrained RWKV7-G1l 7.2B, plus one re-weighted output block, each
# scored on the rebuilt Decision Index reasoning sample and compared, on the same rows, with the step-1 runs of the
# untrained model (their results are uploaded from the laptop: model outputs only, no suite rows).
#   jobs.start('fmt', 'bash scripts/colab/phase_fmt.sh')            STEPS default: probe blocks wait di paired
# probe   scripts/j5/head/fmt_probe.py on our own held-out questions (needs nothing but the corpus)
# blocks  needs the stored features (vm_fetch_features.py): the best step-2 block again (kept this time) and one
#         block with the leaderboard-like training tasks weighted x20
# wait    until vm_s0b_setup.sh has rebuilt the public suite
# di      six leaderboard-sample runs, at most PAR at a time
# paired  di_paired_bootstrap.py of every run against the matching untrained run
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=.venv/bin/python; H=scripts/j5/head; O=${OUT:-cache/s1}; RR=${RUNROOT:-runs}; TDEV=${TDEV:-cuda}; REV=${REV:-100541a755612fa970f77e04c17d3b25ff7d9d29}; PAR=${PAR:-3}
FEW=data/pool-j5/fewshot/fewshot-v1.json; PRIOR=data/pool-j5/fewshot/prior-v1.json
BOOST_RX=${BOOST_RX:-'v4A_isarcasm|v4fam_crux_type|v4A_caption_matching|classA_gsm8k_numeric_choice|v4A_winogrande_fill|sfam_gsm_template_choice|alisawuffles/WANLI'}
U=runs/2026-11-26-s0/runs/di03-j5-s0; T=runs/di03-j5-s0; ROWS=di/work/j5-reasoning10-n200.jsonl.gz
NOJEV=$RR/s1/set-nojev; BOOST=$RR/s1x/set-boost
mkdir -p logs $RR/fmt $RR/s1 $RR/s1x
say() { echo "[fmt] $* $(date '+%T')"; }
for step in ${STEPS:-probe blocks wait di paired}; do
  case $step in
  probe)
    say "probe start"
    PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 \
      $PY $H/fmt_probe.py --revision "$REV" --requests data/pool-j5/head-corpus-v3/heldout_gate.jsonl --per-task ${PER_TASK:-60} \
      --fewshot $FEW --prior $PRIOR --out $RR/fmt/probe.json 2>&1 | grep -av "Loading weights" | tee logs/fmt_probe.log | grep -a "questions of\|acc \|DONE\|Error\|Traceback"
    say "probe end"
    ;;
  blocks)
    say "waiting for the stored features"
    until [ -f $O/.fetched ]; do sleep 5; done
    EV="--dev $O/dev --sel $O/sel --gate $O/gate $O/long --cal $O/cal --reversed $O/dev-rev $O/sel-rev"
    COMMON="--train $O/train --train-alt $O/train-rev $EV --epochs 3 --d 1024 --device $TDEV --mode set"
    say "two blocks start"
    ( export PYTHONPATH=src HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
      $PY $H/train_cached.py $COMMON --drop-soft-sources jev-1.14,jev-1.13-thirdparty --out $NOJEV > logs/fmt_set-nojev.log 2>&1 &
      $PY $H/train_cached.py $COMMON --boost-categories "$BOOST_RX" --boost 20 --out $BOOST > logs/fmt_set-boost.log 2>&1 &
      wait )
    for r in $NOJEV $BOOST; do
      [ -f $r/report.json ] && $PY - $r <<'PYEOF' || say "block $r FAILED"
import json, sys
r = json.load(open(sys.argv[1] + "/report.json")); c = r["composite"]["dev+sel"]; g = r["splits"]["gate"]
acc = lambda k: 100 * (g[k].get("macro") or {}).get("acc", float("nan"))
print("[fmt] block %s: composite dev+sel %.2f (untrained %.2f) | unseen tasks %.1f -> %.1f" % (sys.argv[1], 100 * c["final"], 100 * c["stock"], acc("stock"), acc("final")))
PYEOF
    done
    grep -a "^boost" logs/fmt_set-boost.log
    say "blocks end"
    ;;
  wait)
    say "waiting for the rebuilt public suite"
    until [ -f $ROWS ] && grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; do
      grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null && { say "suite rebuild FAILED"; exit 3; }
      sleep 5
    done
    say "suite ready"
    ;;
  di)
    running=0
    di_run() {   # di_run <tag> <engine options>
      if [ -f $T/$1/proxy.json ]; then say "di $1: already done"; return 0; fi
      if [ "$running" -ge "$PAR" ]; then wait -n; running=$((running - 1)); fi
      ( TAG=$1 OPTS="$2" OMP_NUM_THREADS=2 bash scripts/colab/phase_s0b.sh > logs/fmt_di_$1.log 2>&1
        grep -a "reasoning proxy\|S0B FAILED" logs/fmt_di_$1.log | sed "s/^/[fmt] di $1: /" ) &
      running=$((running + 1)); say "di $1: start"
    }
    di_run fmt-fs       "--option fewshot=$FEW"
    di_run fmt-fs-2o    "--option fewshot=$FEW --option orders=given,reverse"
    di_run fmt-prior    "--option prior=$PRIOR"
    di_run fmt-3o       "--option orders=given,reverse,canonical"
    di_run fmt-prior-2o "--option prior=$PRIOR --option orders=given,reverse"
    for i in $(seq 1 ${BOOST_WAIT:-240}); do [ -f $BOOST/report.json ] && break; sleep 5; done     # the block job may still be training
    if [ -f $BOOST/report.json ]; then di_run fmt-boost "--option head=$BOOST/output_block.pt --option report=$BOOST/report.json"; else say "di fmt-boost: no block, skipped"; fi
    wait
    say "di end"
    ;;
  paired)
    mkdir -p $RR/fmt/paired
    for pair in fmt-fs:r10-qfirst fmt-fs-2o:r10-qfirst-2orders fmt-prior:r10-qfirst fmt-3o:r10-qfirst-2orders fmt-prior-2o:r10-qfirst-2orders fmt-boost:r10-qfirst fmt-fs-2o:r10-qfirst; do
      b=${pair%%:*}; a=${pair##*:}
      [ -f $T/$b/proxy.json ] || { say "paired $b: no run"; continue; }
      PYTHONPATH=$W/src:$W/di/kit $PY $H/di_paired_bootstrap.py --rows $ROWS --a $U/$a/results.jsonl --b $T/$b/results.jsonl \
        --n 300 --out $RR/fmt/paired/${b}__vs__$a.json > /dev/null \
        && $PY -c "import json; d=json.load(open('$RR/fmt/paired/${b}__vs__$a.json')); print('[fmt] paired $b vs $a: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))"
    done
    ;;
  *) echo "unknown step $step" ;;
  esac
done
say "finished"
