#!/bin/bash
# The trial run of the second full fine-tune (new corpus v4 + changed recipe) on the Colab VM (2026-11-29; DECISIONS
# of that day): TWO learning rates in one session. The untouched 2.9B model reads the first 13.4% of ft-corpus-v4
# (about 35M tokens, about 270 steps) once with lr 3.5e-6 (arm lo, configs/j5ft/v4_pilot.json) and once more, from
# the untouched model again, with lr 1e-5 (arm hi, v4_pilot_lr1e5.json): same seed, same requests in the same order.
# Then everything is scored on the same rows while the card is free and the checks written down before the run are
# printed (scripts/j5/ft/v4_pilot_report.py).
#   jobs.start('v4pilot', 'bash scripts/colab/phase_v4.sh', token=True)
# Needs: vm_setup_ft.sh done (the corpus comes with the corpus repo, dl/ft-corpus-v4), vm_s0b_setup.sh started (the
# rebuilt public suite is only needed after training), the first run's score files restored
# (vm_ckpt_restore.py --run runs/ft29-main-b --no-state: the untrained model's old results and the first run's marks).
# Order: training, one arm after the other (the suite is rebuilt meanwhile), then all scoring side by side:
#   reasoning sample, two option orders   untrained (auto layout), each arm's averaged and raw weights [, SNAPS]
#   rest-of-index sample (the same-skill probe, report only)   untrained, each arm's averaged weights
#   1,000 MMLU-Pro rows (the "nothing forgotten" check)        untrained in both layouts, each arm's averaged weights
#   our own splits (eval_ft.py)                                untrained (auto layout), each arm's averaged weights
# Run directories: runs/ft29-v4-pilot-<arm> (training, own-split scores); runs/ft29-v4-pilot (what belongs to both:
# the untrained model's own-split scores, the paired files, the probe, the report).
# The first arm must train; when a later arm does not, it is dropped and the report says so.
# Every step is skipped when its result exists, so the job can be started again. The log ends with "V4PILOT DONE" or
# "V4PILOT FAILED <why>". Nothing here decides anything: the report goes to the user.
# Env: ARMS ("name=config ..."), PILOT_MINUTES (the trainer's own time limit, per arm), UPLOAD=0 (nothing to the Hub),
# PAR (scoring runs side by side), REFS (score tags of the first run, shown next to the arms), SNAPS (more snapshots
# to score, e.g. "p050").
# Dry run on a laptop with the tiny model: W=$PWD RUNS=<dir> ARMS="lo=<cfg> hi=<cfg>" XARGS="--tiny-ref-dir <ref>
# --device cpu" DIARGS="--option tiny_ref_dir=<ref> --option device=cpu --limit 40" UPLOAD=0 REFS="" SETS=dev:150,sel:60
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; R=${RUNS:-runs}
MODEL=RWKV/RWKV7-G1l-2.9B-20261031; REV=${REV:-80a22af822eb49b5c5a370abccf7a4a365f0f863}
PB=$R/ft29-v4-pilot; DI=$R/di03-ft29; T=v4p
ARMS=${ARMS:-"lo=configs/j5ft/v4_pilot.json hi=configs/j5ft/v4_pilot_lr1e5.json"}
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; REST=${REST:-di/work/j5-panel-rest.jsonl.gz}; MMLU=${MMLU:-di/work/j5-mmlupro-n1000.jsonl.gz}
DATA=${DATA:-data/pool-j5/ft-corpus-v4}; XARGS=${XARGS:-}; DIARGS=${DIARGS:-}; UPLOAD=${UPLOAD:-1}; SYNCARGS=${SYNCARGS:-}
REFS=${REFS-main-b-ema-s398-2o main-b-e025-s930-2o}; SNAPS=${SNAPS:-}; PAR=${PAR:-4}
SETS=${SETS:-dev:6,sel:2,gate:1,long:3}; REVSETS=${REVSETS:-gate}; GATES=${GATES:-configs/j5ft/v4_pilot_gates.json}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH      # nvcc + ninja: the CUDA WKV kernel (model.wkv = cuda)
mkdir -p logs "$PB/di" "$DI"
say() { echo "[v4] $* $(date '+%T')"; }
fail() { say "V4PILOT FAILED $*"; exit 1; }
PLANNED=$(for spec in $ARMS; do printf '%s ' "${spec%%=*}"; done)

# 1. the corpus: with the corpus repo in dl/ (sha256 checked by vm_setup_j5.sh), moved next to the evaluation splits
if [ ! -f $DATA/core.jsonl ]; then
  [ -f dl/ft-corpus-v4/core.jsonl ] || fail "no corpus (dl/ft-corpus-v4/core.jsonl)"
  mkdir -p "$(dirname $DATA)" && cp -r dl/ft-corpus-v4 $DATA || fail "the corpus could not be copied"
fi
$PY - $DATA <<'PYEOF' || fail "the corpus is not the one its leak check describes"
import json, sys
d = sys.argv[1]; c = json.load(open(d + "/leak_check.json")); s = json.load(open(d + "/stats.json"))
n = sum(1 for _ in open(d + "/core.jsonl", "rb"))
assert n == c["requests"] == s["requests_in_file"], (n, c["requests"], s["requests_in_file"])
assert c["verdict"] == "PASS", c
print(f"[v4] corpus ok: {n:,} requests, {s['rendered_tokens']:,} tokens in one pass, yes/no {c['yes_no_share_of_rendered_tokens']}, "
      f"hard compute {c['hard_compute_share_of_rendered_tokens']}, leak check {c['verdict']}")
PYEOF

# 2. training, one arm after the other, each from the untouched base; a second start continues the arm's own saved
#    state. 3. each arm's state and snapshots go to the private checkpoint repo (ft29-v4-pilot-<arm>/) in the
#    background as soon as the arm is done (the first one while the second arm trains).
TRAINED=""; SYNCPIDS=""
for spec in $ARMS; do
  arm=${spec%%=*}; cfg=${spec#*=}; P=$PB-$arm; log=logs/ft_v4pilot_$arm.log
  [ -f "$cfg" ] || fail "no config $cfg (arm $arm)"
  if [ -f $P/report.json ] && grep -q '"status": "done"' $P/report.json; then say "train $arm: already done"; else
    ok=0
    for try in 1 2; do
      rm -f $P/report.json $P/STOP
      say "train $arm start (try $try, $cfg)"
      $PY $H/train_ft.py --config $cfg --out $P --stop-after-minutes ${PILOT_MINUTES:-290} $XARGS >> $log 2>&1
      rc=$?; tail -n 2 $log | cut -c1-300
      grep -q '"status": "done"' $P/report.json 2>/dev/null && { ok=1; break; }
      grep -q '"status": "deadline"' $P/report.json 2>/dev/null && { say "train $arm: the trainer reached its time limit before the end of the trial"; break; }
      say "train $arm ended without a report (rc $rc)"; tail -n 15 $log | cut -c1-300
    done
    if [ $ok -ne 1 ]; then
      [ -z "$TRAINED" ] && fail "training of arm $arm did not finish"
      say "ARM $arm DROPPED: its training did not finish; scoring goes on with:$TRAINED"; break
    fi
  fi
  TRAINED="$TRAINED $arm"
  grep -a "^resumed\|  eval \|^finished" $log | sed "s/^/[v4] $arm /" | cut -c1-300
  $PY - $P $arm <<'PYEOF'
import json, sys
log = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl")]; rep = json.load(open(sys.argv[1] + "/report.json")); c = rep["counters"]
print(f"[v4] train {sys.argv[2]}: peak lr {max(l['lr'] for l in log):.2e} | loss per window", [round(l["loss"], 3) for l in log], "| steps", rep["steps"],
      "| tokens", f"{rep['tokens']:,}", "| tokens/hour", f"{rep['tokens_per_hour']:,}", "| peak GB", rep["peak_gpu_gb"], "| oom", c["oom_events"],
      "skipped", c["skipped_oom"], "bad steps", c["bad_steps"], "| snapshots", rep["snapshots"])
PYEOF
  for w in ema raw; do [ -f $P/snap/last-$w/ft_manifest.json ] || fail "no snapshot last-$w of arm $arm"; done
  if [ "$UPLOAD" = "1" ] && { [ -n "${HF_TOKEN:-}" ] || [ -n "$SYNCARGS" ]; }; then
    ( $PY scripts/colab/vm_ckpt_sync.py --run $P --finished --di-prefix $T-$arm- $SYNCARGS > logs/v4sync_$arm.log 2>&1; echo $? > logs/v4sync_$arm.rc ) &
    SYNCPIDS="$SYNCPIDS $!"; say "upload $arm started"
  else say "upload $arm: off"; fi
done
[ -n "$TRAINED" ] || fail "no arm trained"
say "trained arms:$TRAINED (planned: $PLANNED)"

# 4. scores, PAR runs side by side on the free card
say "waiting for the rebuilt public suite"
t0=$(date +%s)
until [ -f $ROWS ] && [ -f $REST ] && [ -f $MMLU ] && { [ -n "$DIARGS" ] || grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; }; do
  grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null && fail "the suite rebuild failed"
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && fail "no rebuilt suite (or one of its three samples) after an hour"
  sleep 5
done
refs=""
for t in $REFS; do [ -f $DI/$t/results.jsonl ] && refs="$refs $t" || say "no earlier results $DI/$t: left out (they come with the restore)"; done
REFS=$refs

pids=()
slot() {   # wait until fewer than PAR scoring runs are alive (the uploads do not count)
  local n p
  while :; do
    n=0
    for p in $(jobs -rp); do case " $SYNCPIDS " in *" $p "*) ;; *) n=$((n + 1));; esac; done
    [ "$n" -lt "$PAR" ] && return 0
    sleep 3
  done
}
di_run() {   # di_run <tag> <rows> <engine> <engine options...>: one run over a rows file (skipped when its results are complete)
  local tag=$1 rows=$2 engine=$3; shift 3
  if [ -f $DI/$tag/DONE ]; then say "di $tag: already done"; return 0; fi
  slot
  ( OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard 0 --of 1 --rows $rows --suite-dir di/suite-0.3 --engine $engine \
        --out $DI/$tag "$@" $DIARGS > logs/ftdi_$tag.log 2>&1 && touch $DI/$tag/DONE
    [ -f $DI/$tag/DONE ] && echo "[v4] di $tag: done $(date '+%T')" || { echo "[v4] di $tag: FAILED"; tail -n 5 logs/ftdi_$tag.log; } ) &
  pids+=($!); say "di $tag: start"
}
own_eval() {   # own_eval <name> <out dir> <log> <eval_ft.py model options...>
  local name=$1 out=$2 log=$3; shift 3
  if [ -f $out/report.json ]; then say "eval $name: already done"; return 0; fi
  slot
  ( $PY $H/eval_ft.py "$@" --sets "$SETS" --reversed "$REVSETS" --out $out $XARGS > $log 2>&1
    [ -f $out/report.json ] && echo "[v4] eval $name: done $(date '+%T')" || { echo "[v4] eval $name: FAILED"; tail -n 5 $log; } ) &
  pids+=($!); say "eval $name: start"
}
STOCK="j5ft.di_engine:StockEngine --option model=$MODEL --option revision=$REV --option orders=given,reverse"
FT="j5ft.di_engine:FtEngine --option orders=given,reverse"
# the long ones first
for arm in $TRAINED; do di_run $T-$arm-ema-2o-rest $REST $FT --option model=$PB-$arm/snap/last-ema; done
di_run $T-base-auto-2o-rest $REST $STOCK --option layout=auto
own_eval base-auto $PB/eval/base-auto logs/ft_v4eval_base.log --model $MODEL --revision "$REV" --layout auto
for arm in $TRAINED; do own_eval $arm-ema $PB-$arm/eval/ema logs/ft_v4eval_$arm.log --model $PB-$arm/snap/last-ema; done
for arm in $TRAINED; do di_run $T-$arm-ema-2o $ROWS $FT --option model=$PB-$arm/snap/last-ema; done
di_run $T-base-auto-2o      $ROWS $STOCK --option layout=auto
for arm in $TRAINED; do di_run $T-$arm-ema-2o-mmlu $MMLU $FT --option model=$PB-$arm/snap/last-ema; done
di_run $T-base-auto-2o-mmlu $MMLU $STOCK --option layout=auto
di_run $T-base-qfirst-2o-mmlu $MMLU $STOCK --option layout=qfirst
for arm in $TRAINED; do di_run $T-$arm-raw-2o $ROWS $FT --option model=$PB-$arm/snap/last-raw; done
for arm in $TRAINED; do for s in $SNAPS; do
  [ -f $PB-$arm/snap/$s/ft_manifest.json ] && di_run $T-$arm-$s-2o $ROWS $FT --option model=$PB-$arm/snap/$s || say "no snapshot $s of arm $arm"
done; done
wait ${pids[@]+"${pids[@]}"} 2>/dev/null

# 5. the numbers
tags="$T-base-auto-2o"
for arm in $TRAINED; do tags="$tags $T-$arm-ema-2o $T-$arm-raw-2o"; for s in $SNAPS; do [ -f $DI/$T-$arm-$s-2o/DONE ] && tags="$tags $T-$arm-$s-2o"; done; done
for tag in $tags; do
  [ -f $DI/$tag/DONE ] || fail "di $tag gave no results"
  $PY scripts/j5/head/di_subset_score.py --rows $ROWS --results $DI/$tag/results.jsonl --out $DI/$tag/proxy.json > logs/ftdi_${tag}_score.log 2>&1 \
    || fail "di $tag could not be scored"
  grep -a "reasoning proxy" logs/ftdi_${tag}_score.log | sed "s/^/[v4] di $tag: /"
done
paired() {   # paired <b tag> <a tag>
  $PY scripts/j5/head/di_paired_bootstrap.py --rows $ROWS --a $DI/$2/results.jsonl --b $DI/$1/results.jsonl --n 300 \
      --out $PB/di/${1}__vs__$2.json > /dev/null \
    && $PY -c "import json; d=json.load(open('$PB/di/${1}__vs__$2.json')); print('[v4] paired $1 vs $2: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))" \
    || say "paired $1 vs $2 FAILED"
}
prev=""
for arm in $TRAINED; do
  for w in ema raw; do
    paired $T-$arm-$w-2o $T-base-auto-2o
    for other in $REFS; do paired $T-$arm-$w-2o $other; done
  done
  [ -n "$prev" ] && paired $T-$arm-ema-2o $T-$prev-ema-2o       # the two learning rates against each other
  prev=$arm
done
[ -f $DI/base-2o/results.jsonl ] && paired $T-base-auto-2o base-2o       # what the reading rule alone does to the untrained model
[ -f $DI/$T-base-auto-2o-rest/DONE ] || fail "di $T-base-auto-2o-rest gave no results"
for arm in $TRAINED; do
  [ -f $DI/$T-$arm-ema-2o-rest/DONE ] || fail "di $T-$arm-ema-2o-rest gave no results"
  $PY scripts/j5/head/di_panel_score.py --rows $ROWS $REST --results $DI/$T-$arm-ema-2o/results.jsonl $DI/$T-$arm-ema-2o-rest/results.jsonl \
      --base-results $DI/$T-base-auto-2o/results.jsonl $DI/$T-base-auto-2o-rest/results.jsonl --bootstrap ${BOOT:-300} \
      --out $PB/di/panel_$arm.json > logs/v4panel_$arm.log 2>&1 || { tail -n 5 logs/v4panel_$arm.log; fail "the same-skill probe of arm $arm could not be scored"; }
  tail -n 4 logs/v4panel_$arm.log | sed "s/^/[v4] probe $arm: /"
done
$PY $H/v4_pilot_report.py --base $PB --arms "$TRAINED" --planned "$PLANNED" --di $DI --tag $T --rows $ROWS --mmlu $MMLU --gates $GATES \
    --refs "$REFS" --out $PB/pilot_report.json || fail "the report script failed"
cp $PB/pilot_report.json $PB/di/pilot_report.json

# 6. the uploads must be complete before the session is closed; a second pass sends the scores made meanwhile
#    (every arm's folder gets the small files of the whole trial: all score directories, the paired files, the report)
if [ -n "$SYNCPIDS" ]; then
  say "waiting for the uploads"
  wait $SYNCPIDS
  allok=1
  for arm in $TRAINED; do
    grep -a "uploaded in\|SYNC F\|FREE" logs/v4sync_$arm.log | tail -n 6 | cut -c1-240 | sed "s/^/[v4] sync $arm: /"
    mkdir -p $PB-$arm/di && cp $PB/di/*.json $PB-$arm/di/
    $PY scripts/colab/vm_ckpt_sync.py --run $PB-$arm --finished --di-prefix $T- $SYNCARGS > logs/v4sync2_$arm.log 2>&1
    tail -n 2 logs/v4sync2_$arm.log | cut -c1-240 | sed "s/^/[v4] sync $arm: /"
    [ "$(cat logs/v4sync_$arm.rc 2>/dev/null)" = "0" ] && grep -aq "SYNC FINAL" logs/v4sync_$arm.log && grep -aq "SYNC FINAL" logs/v4sync2_$arm.log || allok=0
  done
  [ $allok -eq 1 ] || say "upload NOT complete (the scores are in $PB* and $DI)"
fi
say "V4PILOT DONE"
