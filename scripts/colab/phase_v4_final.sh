#!/bin/bash
# The end of the second full fine-tune (2026-12-02; the user's go-ahead of that night, DECISIONS of that day): ONE
# session on a fresh VM, with the finished run brought back by
#   vm_ckpt_restore.py --run runs/ft29-main-v4 --with-report --snaps best,last-raw,last-ema,p070,p080,p090,p100
# and the untrained model's leaderboard-sample answers by the restore of runs/ft29-v4-pilot-lo (--no-state).
#
#   1. the choice of the weights: scripts/j5/ft/finalize_ft.py over best / last-raw / last-ema / the plain average of
#      the 70 / 80 / 90 / 100% snapshots, on our own dev set and held-out half 1 ONLY; then the temperatures and
#      one option order or two for the chosen weights -> <run>/final (a second try reads no candidate again)
#   2. what the trial's second session had to leave out, now for the final model (none of it chooses anything):
#        long materials and the mirrored option order (our own splits; with them held-out half 2, the trial's check 4)
#        the same-skill probe (the rest-of-index sample, in SHARDS parts side by side) for the final and the untrained model
#        MMLU-Pro 1,000 rows (the trial's check 1), the reasoning sample for the final model as it ships, and for the
#        average of the four snapshots (the raw and the averaged weights at 100% were read by the main run itself)
#        the training weights against their export (finalize_ft.py --parity-only; needs the run's last state)
#   3. scripts/j5/ft/v4_final_report.py -> <run>/final_report.json; the small files, the average and the final
#      directory (as snap/final) go to the private checkpoint repo (once after step 1, once at the end).
# The last line "V4FINAL DONE" / "V4FINAL FAILED <why>" makes the driver (scripts/colab/ft_v4final.zsh) close the session.
#
# One card, many readers: every job declares what it holds of the card (BIG: a reader of our own splits, about 30 GB;
# SMALL: one leaderboard-sample run, about 9 GB) and is started only while the sum stays inside BUDGET. The jobs are
# asked in the order of their importance; a big job that waits keeps the small ones from taking its place.
#   jobs.start('v4final', 'END_EPOCH=<epoch> bash scripts/colab/phase_v4_final.sh', token=True)
# Env: END_EPOCH (0 = none: after it nothing is started, what runs is stopped, the report is written from what is
# complete), CANDS, AVERAGE, FINARGS, PARITY (questions; 0 = no comparison), SET_GATE / SET_LONG (own splits),
# SHARDS, BUDGET / BIG / SMALL (GB), UPLOAD=0 (no upload), SYNCARGS (e.g. --local-hub DIR).
# Dry run on a laptop with the tiny model: W=$PWD RUNS=<dir> XARGS="--tiny-ref-dir <ref> --device cpu"
#   DIARGS="--option tiny_ref_dir=<ref> --option device=cpu --limit 40" FINARGS="--dev-every 150 --sel-every 60 --cal-every 80" ...
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; R=${RUNS:-runs}
MODEL=RWKV/RWKV7-G1l-2.9B-20261031; REV=${REV:-80a22af822eb49b5c5a370abccf7a4a365f0f863}
TIER=${TIER:-v4}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29; T=main-$TIER; B=${BASE_TAG:-v4p-base-auto-2o}
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; REST=${REST:-di/work/j5-panel-rest.jsonl.gz}; MMLU=${MMLU:-di/work/j5-mmlupro-n1000.jsonl.gz}
XARGS=${XARGS:-}; DIARGS=${DIARGS:-}; UPLOAD=${UPLOAD:-1}; SYNCARGS=${SYNCARGS:-}
CANDS=${CANDS:-best,last-raw,last-ema}; AVERAGE=${AVERAGE:-p070,p080,p090,p100}; FINARGS=${FINARGS:---cal-every 3}; PARITY=${PARITY:-400}
SET_GATE=${SET_GATE:-gate:1}; SET_LONG=${SET_LONG:-long:3}; SHARDS=${SHARDS:-2}; GATES=${GATES:-configs/j5ft/v4_pilot_gates.json}
BUDGET=${BUDGET:-78}; BIG=${BIG:-32}; SMALL=${SMALL:-10}; END_EPOCH=${END_EPOCH:-0}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH      # nvcc + ninja: the CUDA WKV kernel (the comparison reads the run's own)
ST=logs/v4final; mkdir -p logs $ST "$M/di" "$DI"
say() { echo "[vf] $* $(date '+%T')"; }
late() { [ "$END_EPOCH" -gt 0 ] && [ "$(date +%s)" -ge "$END_EPOCH" ]; }
FINISHED=0
trap 'if [ $FINISHED -ne 1 ]; then echo "[vf] V4FINAL FAILED the script ended where it should not $(date +%T)"; fi' EXIT

# ---- 0. what must be here
for s in $(echo "$CANDS,$AVERAGE" | tr ',' ' '); do
  [ -f $M/snap/$s/ft_manifest.json ] && [ -f $M/snap/$s/model.safetensors ] || { FINISHED=1; say "V4FINAL FAILED no snapshot $s in $M/snap"; exit 1; }
done
[ -f $M/setup.json ] || { FINISHED=1; say "V4FINAL FAILED no setup.json in $M"; exit 1; }
[ -f $DI/$B/results.jsonl ] || say "NOTE no answers of the untrained model ($DI/$B): the paired lines will be missing"
say "final step of $M: candidates $CANDS + average of $AVERAGE | untrained answers $B | budget $BUDGET GB (big $BIG, small $SMALL) | state $([ -f $M/state/st.json ] && echo here || echo 'not here: no comparison of the training weights')"

# ---- the jobs
JP=(0); JG=(0); JC=(x)
alive_gb() {   # alive_gb [class]: GB declared by the jobs that are alive (of one class, or all)
  local i s=0
  for i in "${!JP[@]}"; do
    [ "${JP[$i]}" = 0 ] && continue
    [ -n "${1:-}" ] && [ "${JC[$i]}" != "$1" ] && continue
    kill -0 "${JP[$i]}" 2>/dev/null && s=$((s + ${JG[$i]}))
  done
  echo $s
}
running() { local i n=0; for i in "${!JP[@]}"; do [ "${JP[$i]}" != 0 ] && kill -0 "${JP[$i]}" 2>/dev/null && n=$((n + 1)); done; echo $n; }
started() { [ -f $ST/$1.started ]; }
okd() { [ "$(cat $ST/$1.rc 2>/dev/null)" = "0" ]; }
PENDING=0; WAITBIG=0
task() {   # task <B|S> <name> <ready 0|1> <possible 0|1> <command...>
  local cls=$1 name=$2 ready=$3 possible=$4 gb; shift 4
  started $name && return 0
  [ "$possible" = 1 ] || return 0
  PENDING=$((PENDING + 1))
  [ "$ready" = 1 ] || return 0
  late && return 0
  gb=$SMALL; [ $cls = B ] && gb=$BIG
  if [ $(( $(alive_gb) + gb )) -gt $BUDGET ]; then [ $cls = B ] && WAITBIG=1; return 0; fi
  if [ $cls = S ] && [ $WAITBIG = 1 ] && [ $(( $(alive_gb S) + gb )) -gt $(( BUDGET - 2 * BIG )) ]; then return 0; fi
  : > $ST/$name.started
  ( trap - EXIT; "$@"; echo $? > $ST/$name.rc ) &
  JP+=($!); JG+=($gb); JC+=($cls)
  say "start $name ($(alive_gb) of $BUDGET GB)"
}
t_finalize() {
  local try
  for try in 1 2; do
    echo "=== finalize try $try $(date '+%F %T')" >> logs/v4final_finalize.log
    $PY -u $H/finalize_ft.py --run $M --out $M/final --candidates $CANDS --average $AVERAGE --parity 0 $FINARGS $XARGS >> logs/v4final_finalize.log 2>&1
    [ -f $M/final/jev_readout.json ] && [ -f $M/final/finalize.json ] && { echo "[vf] finalize: done $(date '+%T')"; return 0; }
    echo "[vf] finalize try $try FAILED:"; tail -n 6 logs/v4final_finalize.log | cut -c1-300
  done
  return 1
}
t_parity() {
  $PY -u $H/finalize_ft.py --run $M --parity-only --parity $PARITY $XARGS > logs/v4final_parity.log 2>&1
  [ -f $M/parity.json ] && { echo "[vf] $(grep -a 'training weights vs export' logs/v4final_parity.log | tail -n 1 | cut -c1-260)"; return 0; }
  echo "[vf] parity FAILED:"; tail -n 6 logs/v4final_parity.log | cut -c1-300; return 1
}
t_own() {   # t_own <name> <sets> <reversed> <eval_ft.py model options...>
  local name=$1 sets=$2 rev=$3; shift 3
  $PY $H/eval_ft.py "$@" --sets "$sets" --reversed "$rev" --out $M/eval/$name $XARGS > logs/v4final_eval_$name.log 2>&1
  [ -f $M/eval/$name/report.json ] && { echo "[vf] eval $name: done $(date '+%T')"; return 0; }
  echo "[vf] eval $name FAILED:"; tail -n 6 logs/v4final_eval_$name.log | cut -c1-300; return 1
}
t_di() {   # t_di <out name> <rows> <shard> <of> <engine + options...>
  local out=$1 rows=$2 k=$3 of=$4; shift 4
  OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard $k --of $of --rows $rows --suite-dir di/suite-0.3 --engine "$@" \
      --out $DI/$out $DIARGS > logs/ftdi_$out.log 2>&1 && touch $DI/$out/DONE
  [ -f $DI/$out/DONE ] && { echo "[vf] di $out: done $(date '+%T')"; return 0; }
  echo "[vf] di $out FAILED:"; tail -n 5 logs/ftdi_$out.log | cut -c1-300; return 1
}
STOCK="j5ft.di_engine:StockEngine --option model=$MODEL --option revision=$REV --option orders=given,reverse --option layout=auto"
FT="j5ft.di_engine:FtEngine"
rest_tasks() {   # rest_tasks <tag> <ready> <possible> <engine + options...>: the probe's sample in SHARDS parts
  local tag=$1 ready=$2 possible=$3 k; shift 3
  k=0; while [ $k -lt $SHARDS ]; do task S di-$tag-rest.$k $ready $possible t_di $tag-rest.s$k $REST $k $SHARDS "$@"; k=$((k + 1)); done
}
sync_now() {   # the average, the final directory and the scores so far go to the checkpoint repo
  [ "$UPLOAD" = "1" ] && { [ -n "${HF_TOKEN:-}" ] || [ -n "$SYNCARGS" ]; } || { say "upload: off"; return 0; }
  [ -f $M/report.json ] || { say "upload: no report.json of the run here (restore it with --with-report): NOT uploaded"; return 1; }
  $PY scripts/colab/vm_ckpt_sync.py --run $M --finished $SYNCARGS > logs/v4final_sync_$1.log 2>&1
  grep -a "uploaded\|SYNC F" logs/v4final_sync_$1.log | tail -n 5 | cut -c1-240 | sed "s/^/[vf] sync $1: /"
  grep -aq "SYNC FINAL" logs/v4final_sync_$1.log
}

# ---- the loop: every few seconds each job that has not started is asked, in this order
SYNCPID=""; SYNC1=0; t0=$(date +%s); CH=""
while :; do
  PENDING=0; WAITBIG=0
  suite=0; nosuite=0
  if [ -f $ROWS ] && [ -f $REST ] && [ -f $MMLU ] && { [ -n "$DIARGS" ] || grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; }; then suite=1
  elif grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 5400 ]; then nosuite=1; fi
  di_ok=$((1 - nosuite))
  [ -z "$CH" ] && CH=$(sed -n 's/^chosen: //p' logs/v4final_finalize.log 2>/dev/null | tail -n 1)
  fin_ended=0; [ -f $ST/finalize.rc ] && fin_ended=1
  fin_ok=0; okd finalize && fin_ok=1
  fin_possible=1; [ $fin_ended = 1 ] && [ $fin_ok = 0 ] && fin_possible=0
  have_ch=0; [ -n "$CH" ] && have_ch=1
  have_state=0; [ "$PARITY" -gt 0 ] && [ -f $M/state/st.json ] && have_state=1
  have_avg=0; [ -f $M/snap/average/ft_manifest.json ] && have_avg=1
  one_order=0; [ $fin_ok = 1 ] && grep -q '"orders": "given"' $M/final/jev_readout.json 2>/dev/null && one_order=1

  task B finalize 1 1 t_finalize
  task B parity 1 $have_state t_parity
  task B own-final-gate $have_ch $fin_possible t_own final-gate "$SET_GATE" "${SET_GATE%%:*}" --model $M/snap/$CH
  task B own-final-long $have_ch $fin_possible t_own final-long "$SET_LONG" "" --model $M/snap/$CH
  task B own-base 1 1 t_own base-auto "$SET_GATE,$SET_LONG" "" --model $MODEL --revision "$REV" --layout auto
  r=$(( suite * fin_ok )); p=$(( di_ok * fin_possible ))
  rest_tasks $T-final-2o $r $p $FT --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given,reverse
  task S di-final-2o $r $p t_di $T-final-2o $ROWS 0 1 $FT --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given,reverse
  task S di-final-mmlu $r $p t_di $T-final-2o-mmlu $MMLU 0 1 $FT --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given,reverse
  task S di-final-1o $(( r * one_order )) $(( p * (1 - fin_ok + one_order > 0 ? 1 : 0) )) t_di $T-final $ROWS 0 1 $FT --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given
  rest_tasks $T-base-auto-2o $suite $di_ok $STOCK
  task S di-base-mmlu $suite $di_ok t_di $T-base-auto-2o-mmlu $MMLU 0 1 $STOCK
  task S di-average $(( suite * have_avg )) $(( di_ok * (have_avg + fin_possible > 0 ? 1 : 0) )) t_di $T-average-2o $ROWS 0 1 $FT --option model=$M/snap/average --option orders=given,reverse

  # the chosen weights are safe as soon as they are known (once; in the background, the card is not used)
  if [ $fin_ok = 1 ] && [ $SYNC1 = 0 ]; then
    SYNC1=1
    rm -rf $M/snap/final; cp -al $M/final $M/snap/final 2>/dev/null || cp -R $M/final $M/snap/final
    cp $M/final/finalize.json $M/final/jev_readout.json $M/di/ 2>/dev/null
    grep -a "^candidate\|^chosen\|^two option\|^temperatures\|^average of" logs/v4final_finalize.log | cut -c1-300 | sed 's/^/[vf] finalize: /'
    ( trap - EXIT; sync_now first ) & SYNCPID=$!
  fi
  if [ $PENDING -eq 0 ] && [ "$(running)" -eq 0 ]; then break; fi
  if late; then
    say "END_EPOCH: the session's time is up; what still runs is stopped and left out"
    for i in "${!JP[@]}"; do
      [ "${JP[$i]}" = 0 ] && continue
      kill -0 "${JP[$i]}" 2>/dev/null || continue
      kids=$(pgrep -P "${JP[$i]}" 2>/dev/null | tr '\n' ' ')
      kill -KILL "${JP[$i]}" 2>/dev/null; [ -n "$kids" ] && kill -TERM $kids 2>/dev/null
    done
    sleep 5; break
  fi
  sleep 5
done
[ -n "$SYNCPID" ] && wait $SYNCPID 2>/dev/null
for n in $(ls $ST | sed -n 's/\.started$//p'); do
  [ -f $ST/$n.rc ] || { say "job $n: stopped unfinished"; continue; }
  okd $n || say "job $n: FAILED (rc $(cat $ST/$n.rc))"
done
okd finalize || say "NO final model: finalize did not finish (see logs/v4final_finalize.log)"

# ---- 3. the numbers
merge() {   # merge <tag>: the parts of a run in SHARDS parts become one results file
  local tag=$1 k=0
  while [ $k -lt $SHARDS ]; do [ -f $DI/$tag.s$k/DONE ] || return 1; k=$((k + 1)); done
  mkdir -p $DI/$tag; : > $DI/$tag/results.jsonl
  k=0; while [ $k -lt $SHARDS ]; do cat $DI/$tag.s$k/results.jsonl >> $DI/$tag/results.jsonl; k=$((k + 1)); done
  touch $DI/$tag/DONE
  say "di $tag: $SHARDS parts, $(wc -l < $DI/$tag/results.jsonl | tr -d ' ') answers"
}
merge $T-final-2o-rest || say "di $T-final-2o-rest: not complete"
merge $T-base-auto-2o-rest || say "di $T-base-auto-2o-rest: not complete"
paired() {   # paired <b tag> <a tag>
  $PY scripts/j5/head/di_paired_bootstrap.py --rows $ROWS --a $DI/$2/results.jsonl --b $DI/$1/results.jsonl --n 300 \
      --out $M/di/${1}__vs__$2.json > /dev/null \
    && $PY -c "import json; d=json.load(open('$M/di/${1}__vs__$2.json')); print('[vf] paired $1 vs $2: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))" \
    || say "paired $1 vs $2 FAILED"
}
for tag in $T-final-2o $T-final $T-average-2o; do
  [ -f $DI/$tag/DONE ] || continue
  $PY scripts/j5/head/di_subset_score.py --rows $ROWS --results $DI/$tag/results.jsonl --out $DI/$tag/proxy.json > logs/ftdi_${tag}_score.log 2>&1 \
    || { say "di $tag could not be scored"; continue; }
  grep -a "reasoning proxy" logs/ftdi_${tag}_score.log | sed "s/^/[vf] di $tag: /"
  [ -f $DI/$B/results.jsonl ] && paired $tag $B
done
if [ -f $DI/$T-final-2o/DONE ] && [ -f $DI/$T-final-2o-rest/DONE ] && [ -f $DI/$T-base-auto-2o-rest/DONE ] && [ -f $DI/$B/results.jsonl ]; then
  if $PY scripts/j5/head/di_panel_score.py --rows $ROWS $REST --results $DI/$T-final-2o/results.jsonl $DI/$T-final-2o-rest/results.jsonl \
      --base-results $DI/$B/results.jsonl $DI/$T-base-auto-2o-rest/results.jsonl --bootstrap ${PANELBOOT:-300} \
      --out $M/di/panel_final.json > logs/v4final_panel.log 2>&1; then tail -n 4 logs/v4final_panel.log | sed "s/^/[vf] probe: /"
  else tail -n 5 logs/v4final_panel.log; say "the same-skill probe could not be scored"; rm -f $M/di/panel_final.json; fi
else say "same-skill probe: a run is missing, no panel"; fi
# the runs that are not the reasoning sample get a small file that says what they are (the upload takes a score
# directory by its proxy.json)
for tag in $T-final-2o-mmlu $T-base-auto-2o-mmlu $T-final-2o-rest $T-base-auto-2o-rest; do
  [ -f $DI/$tag/DONE ] && [ ! -f $DI/$tag/proxy.json ] && echo "{\"reasoning_proxy\": null, \"note\": \"not the reasoning sample: see final_report.json\", \"answers\": $(wc -l < $DI/$tag/results.jsonl | tr -d ' ')}" > $DI/$tag/proxy.json
done
PYTHONPATH=$PYTHONPATH:$H $PY $H/v4_final_report.py --run $M --di $DI --tag $T --base-tag $B --rows $ROWS --mmlu $MMLU --gates $GATES \
    --out $M/final_report.json 2>&1 | cut -c1-600 || say "the report script FAILED"
[ -f $M/final_report.json ] && say "REPORT written: $M/final_report.json" || say "NO report file"
cp $M/final_report.json $M/parity.json $M/finalize_scores.json $M/di/ 2>/dev/null
for n in base-auto final-gate final-long; do [ -f $M/eval/$n/report.json ] && cp $M/eval/$n/report.json $M/di/eval_$n.json; done
if okd finalize; then cp $M/final/finalize.json $M/final/jev_readout.json $M/di/ 2>/dev/null; fi

# ---- the upload must be complete before the session is closed
up=1; sync_now last || up=0
[ $up = 1 ] || say "upload NOT complete (the files are in $M and $DI on this VM; the driver copies the small ones back)"
FINISHED=1
if okd finalize; then say "V4FINAL DONE"; else say "V4FINAL FAILED no final model"; exit 1; fi
