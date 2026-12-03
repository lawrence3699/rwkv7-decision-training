#!/bin/bash
# phase_v4.sh with its scoring in another order (2026-11-29 23:00; DECISIONS of that day, "打分顺序"). Why: each arm of
# the trial trained 4.75 h instead of the 4.1 h of the plan, so about 100 minutes of the session's limit (680 min,
# 125 credits) are left for the scoring. phase_v4.sh starts the three long runs of the same-skill probe first (three
# quarters of all the text that is scored) and needs them for its report: the session could have ended without a
# report. Here:
#   A. the runs the checks read come first: our own splits, the reasoning sample in two orders, MMLU-Pro, then the
#      raw weights; when they are done the numbers and the report are written (pilot_report.json, every check);
#   B. the same-skill probe (a report only, no check reads it) takes the free places after them and runs only while
#      there is time: it is stopped PROBE_RESERVE seconds before END_EPOCH, or earlier when the text read so far says
#      it would end more than PROBE_SLACK seconds too late; when it ends in time the report is written once more.
# Training, the checks and the limits are those of phase_v4.sh. The uploads of the weights are let finish before a
# last line that makes the driver close the session.
#   jobs.start('v4tail', 'TAKEOVER=1 END_EPOCH=<epoch> bash scripts/colab/phase_v4b.sh', token=True)
# TAKEOVER=1: started next to the running job of phase_v4.sh. It waits until that job has printed "trained arms:",
# takes its place in the job list (the driver watches the name v4pilot and logs/v4pilot.log), ends it and goes on in
# its log. Such a job does not train (NO_TRAIN=1): an arm without a finished training is left out, as phase_v4.sh does
# for an arm that did not finish.
# Env as phase_v4.sh, and: END_EPOCH (when the last line must be written; 0 = no limit), PROBE=0 (no probe),
# PROBE_RESERVE, PROBE_MIN (the probe is not started with less than this many seconds), PROBE_SLACK, PROBE_ETA_AFTER.
# Dry run on a laptop with the tiny model: as phase_v4.sh, with NO_TRAIN=1 on a directory whose arms are trained.
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; R=${RUNS:-runs}
MODEL=RWKV/RWKV7-G1l-2.9B-20261031; REV=${REV:-80a22af822eb49b5c5a370abccf7a4a365f0f863}
PB=$R/ft29-v4-pilot; DI=$R/di03-ft29; T=v4p
ARMS=${ARMS:-"lo=configs/j5ft/v4_pilot.json hi=configs/j5ft/v4_pilot_lr1e5.json"}
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; REST=${REST:-di/work/j5-panel-rest.jsonl.gz}; MMLU=${MMLU:-di/work/j5-mmlupro-n1000.jsonl.gz}
DATA=${DATA:-data/pool-j5/ft-corpus-v4}; XARGS=${XARGS:-}; DIARGS=${DIARGS:-}; UPLOAD=${UPLOAD:-1}; SYNCARGS=${SYNCARGS:-}
REFS=${REFS-main-b-ema-s398-2o main-b-e025-s930-2o}; SNAPS=${SNAPS:-}; PAR=${PAR:-4}
SETS=${SETS:-dev:6,sel:2,gate:1,long:3}; REVSETS=${REVSETS-gate}; GATES=${GATES:-configs/j5ft/v4_pilot_gates.json}
TAKEOVER=${TAKEOVER:-0}; NO_TRAIN=${NO_TRAIN:-$TAKEOVER}; END_EPOCH=${END_EPOCH:-0}; PROBE=${PROBE:-1}
PROBE_RESERVE=${PROBE_RESERVE:-600}; PROBE_MIN=${PROBE_MIN:-900}; PROBE_SLACK=${PROBE_SLACK:-600}; PROBE_ETA_AFTER=${PROBE_ETA_AFTER:-600}
PROBE_ETA_ROWS=${PROBE_ETA_ROWS:-50}
OLDJOB=${OLDJOB:-v4pilot}; SELFJOB=${SELFJOB:-v4tail}; OLDLOG=${OLDLOG:-logs/$OLDJOB.log}; JOBS_JSON=${JOBS_JSON:-logs/jobs.json}
# The trial's second session (2026-11-30, phase_v4c.sh; the first one was lost with its VM while arm hi trained):
#   LASTWORD      the word of the last line; the driver closes the session at "V4PILOT DONE / FAILED" only
#   ONLY=own      our own splits and nothing else (they need no rebuilt suite), then the end
#   TRAIN_ONLY=1  the end as soon as the arms are trained (the uploads go on by themselves)
#   LIVESYNC=1    an arm's state goes to the checkpoint repo WHILE it trains: a lost VM then costs the time since the
#                 last saved state and not the arm
#   PLANNED_ARMS  the arms of the plan, when this start has only some of them in ARMS
#   RAW=0         no runs with the raw (not averaged) weights: they are shown for information, no check reads them
#   (and SETS=gate:1 REVSETS= reads, of our own files, only what check 4 reads: one own-splits run with the default
#   sets took 60-70 minutes for ONE model on 2026-11-27, half of it the long materials of look L1)
#   BASE_FIRST=1  the untrained model's runs first, then arm by arm (when the time runs out, the arms that are
#                 complete can still be read)
#   CUTOFF        an epoch (0 = none): after it no run is started, the runs still going are stopped and set aside,
#                 and the report is written from what is complete (an arm with a missing input reads "incomplete")
LASTWORD=${LASTWORD:-V4PILOT}; ONLY=${ONLY:-}; TRAIN_ONLY=${TRAIN_ONLY:-0}; LIVESYNC=${LIVESYNC:-0}; RAW=${RAW:-1}
BASE_FIRST=${BASE_FIRST:-0}; CUTOFF=${CUTOFF:-0}
late() { [ "$CUTOFF" -gt 0 ] && [ "$(date +%s)" -ge "$CUTOFF" ]; }
WEIGHTS="ema"; [ "$RAW" = "1" ] && WEIGHTS="ema raw"
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH      # nvcc + ninja: the CUDA WKV kernel (model.wkv = cuda)
mkdir -p logs "$PB/di" "$DI"
say() { echo "[v4] $* $(date '+%T')"; }
SYNCPIDS=""; SYNCON=0; FINISHED=0
wait_syncs() {   # until every upload of weights has ended, or END_EPOCH
  local p alive
  while :; do
    alive=0; for p in $SYNCPIDS; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && return 0
    if [ "$END_EPOCH" -gt 0 ] && [ "$(date +%s)" -ge "$END_EPOCH" ]; then say "the uploads are not complete at the end of the session's time"; return 1; fi
    sleep 5
  done
}
# The driver closes the session when it reads the last line: the weights must be in the checkpoint repo before it.
fail() {
  FINISHED=1
  if [ -n "$SYNCPIDS" ]; then say "stopping ($*): the uploads are let finish first"; wait_syncs; fi
  say "$LASTWORD FAILED $*"; exit 1
}
trap 'if [ $FINISHED -ne 1 ]; then FINISHED=1; say "the script ends where it should not: the uploads are let finish first"; wait_syncs; say "$LASTWORD FAILED the script ended where it should not"; fi' EXIT
PLANNED=${PLANNED_ARMS:-$(for spec in $ARMS; do printf '%s ' "${spec%%=*}"; done)}
# an upload's pid is kept in logs/v4sync_<arm>.pid: a later start of this script (or one after TRAIN_ONLY) finds a
# running upload and waits for it instead of starting a second one on the same folder
sync_pid() { local p; p=$(cat logs/v4sync_$1.pid 2>/dev/null); [ -n "$p" ] && kill -0 "$p" 2>/dev/null && ps -o args= -p "$p" 2>/dev/null | grep -q "phase_v4b" && echo "$p"; }
can_upload() { [ "$UPLOAD" = "1" ] && { [ -n "${HF_TOKEN:-}" ] || [ -n "$SYNCARGS" ]; }; }

# 0. taking over from the running job of phase_v4.sh, as soon as its training phase is over
if [ "$TAKEOVER" = "1" ]; then
  echo "[v4b] waiting until job $OLDJOB has trained its arms ($OLDLOG) $(date '+%T')"
  until grep -aq "^\[v4\] trained arms:" "$OLDLOG" 2>/dev/null; do
    if grep -aq "V4PILOT DONE\|V4PILOT FAILED" "$OLDLOG" 2>/dev/null; then
      FINISHED=1; echo "[v4b] job $OLDJOB ended by itself: nothing to take over $(date '+%T')"; exit 0
    fi
    sleep 2
  done
  # the job list first (the driver must never see the name v4pilot without a living job), then the old job's end
  OLDPG=${OLDPG:-}
  if [ -z "$OLDPG" ]; then
    $PY - "$JOBS_JSON" "$OLDJOB" "$SELFJOB" "$OLDLOG" > logs/v4b_takeover.txt 2>&1 <<'PYEOF'
import json, os, sys
reg, old, me, log = sys.argv[1:5]
r = json.load(open(reg))
pg = int(r[old]["pid"])
r[old] = dict(r[me], log=os.path.abspath(log), took_over_from=pg)
tmp = reg + ".tmp"
with open(tmp, "w") as f:
    json.dump(r, f, indent=1)
os.replace(tmp, reg)
print("OLDPG", pg)
PYEOF
    OLDPG=$(sed -n 's/^OLDPG \([0-9][0-9]*\)$/\1/p' logs/v4b_takeover.txt | head -n 1)
  fi
  MYPG=$(ps -o pgid= -p $$ | tr -d ' ')
  if [ -z "$OLDPG" ] || [ "$OLDPG" = "$MYPG" ]; then
    FINISHED=1; echo "[v4b] no takeover (old process group '$OLDPG', mine '$MYPG'): job $OLDJOB goes on alone $(date '+%T')"
    cat logs/v4b_takeover.txt 2>/dev/null | tail -n 3; exit 0
  fi
  echo "[v4b] taking over from process group $OLDPG; from here on in $OLDLOG $(date '+%T')"
  exec >> "$OLDLOG" 2>&1
  say "TAKEOVER by phase_v4b.sh: the runs the checks read come first, the same-skill probe last and only while there is time; the first job (process group $OLDPG) is ended"
  old_alive() { ps -e -o pgid=,stat= 2>/dev/null | awk -v g="$OLDPG" '$1 == g && $2 !~ /^Z/ { n++ } END { exit n ? 0 : 1 }'; }
  kill -TERM -- -"$OLDPG" 2>/dev/null
  n=0; while old_alive && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
  if old_alive; then kill -KILL -- -"$OLDPG" 2>/dev/null; sleep 3; fi
  old_alive && say "takeover: processes of the first job are still there"
fi

# 1. the corpus (checked by the job that trained)
if [ "$NO_TRAIN" != "1" ]; then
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
fi

# 2. training, one arm after the other, each from the untouched base; a second start continues the arm's own saved
#    state. 3. each arm's state and snapshots go to the private checkpoint repo (ft29-v4-pilot-<arm>/) in the
#    background as soon as the arm is done (an upload that is complete is not started again).
TRAINED=""
for spec in $ARMS; do
  arm=${spec%%=*}; cfg=${spec#*=}; P=$PB-$arm; log=logs/ft_v4pilot_$arm.log
  [ -f "$cfg" ] || fail "no config $cfg (arm $arm)"
  if [ -f $P/report.json ] && grep -q '"status": "done"' $P/report.json; then say "train $arm: already done"
  elif [ "$NO_TRAIN" = "1" ]; then
    [ -z "$TRAINED" ] && fail "arm $arm has no finished training (this job does not train)"
    say "ARM $arm DROPPED: its training did not finish; scoring goes on with:$TRAINED"; break
  else
    ok=0
    if [ "$LIVESYNC" = "1" ] && can_upload && [ -z "$(sync_pid $arm)" ]; then
      rm -f logs/v4sync_$arm.rc $P/report.json      # (the upload ends by itself when the trainer's report is there)
      ( trap - EXIT; $PY scripts/colab/vm_ckpt_sync.py --run $P --di-prefix $T-$arm- $SYNCARGS > logs/v4sync_$arm.log 2>&1; echo $? > logs/v4sync_$arm.rc ) &
      echo $! > logs/v4sync_$arm.pid; SYNCPIDS="$SYNCPIDS $!"; say "upload $arm started: every saved state goes to the checkpoint repo while the arm trains"
    fi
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
      if [ ! -f $P/report.json ] && [ -n "$(sync_pid $arm)" ]; then   # no report will come: that upload would never end
        p=$(sync_pid $arm); pkill -TERM -P $p 2>/dev/null; sleep 2; kill -TERM $p 2>/dev/null
        say "upload $arm stopped (the trainer left no report); the checkpoint repo keeps the last state it got"
      fi
      [ -z "$TRAINED" ] && fail "training of arm $arm did not finish"
      say "ARM $arm DROPPED: its training did not finish; scoring goes on with:$TRAINED"; break
    fi
  fi
  TRAINED="$TRAINED $arm"
  if [ "$NO_TRAIN" != "1" ]; then
    grep -a "^resumed\|  eval \|^finished" $log | sed "s/^/[v4] $arm /" | cut -c1-300
    $PY - $P $arm <<'PYEOF'
import json, sys
log = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl")]; rep = json.load(open(sys.argv[1] + "/report.json")); c = rep["counters"]
print(f"[v4] train {sys.argv[2]}: peak lr {max(l['lr'] for l in log):.2e} | loss per window", [round(l["loss"], 3) for l in log], "| steps", rep["steps"],
      "| tokens", f"{rep['tokens']:,}", "| tokens/hour", f"{rep['tokens_per_hour']:,}", "| peak GB", rep["peak_gpu_gb"], "| oom", c["oom_events"],
      "skipped", c["skipped_oom"], "bad steps", c["bad_steps"], "| snapshots", rep["snapshots"])
PYEOF
  fi
  for w in ema raw; do [ -f $P/snap/last-$w/ft_manifest.json ] || fail "no snapshot last-$w of arm $arm"; done
  if can_upload; then
    SYNCON=1
    p=$(sync_pid $arm)
    if [ -n "$p" ]; then
      case " $SYNCPIDS " in *" $p "*) ;; *) SYNCPIDS="$SYNCPIDS $p";; esac
      say "upload $arm: running (it was started earlier)"
    elif [ "$(cat logs/v4sync_$arm.rc 2>/dev/null)" = "0" ] && grep -aq "SYNC FINAL" logs/v4sync_$arm.log 2>/dev/null; then say "upload $arm: complete already"
    else
      rm -f logs/v4sync_$arm.rc
      ( trap - EXIT; $PY scripts/colab/vm_ckpt_sync.py --run $P --finished --di-prefix $T-$arm- $SYNCARGS > logs/v4sync_$arm.log 2>&1; echo $? > logs/v4sync_$arm.rc ) &
      echo $! > logs/v4sync_$arm.pid; SYNCPIDS="$SYNCPIDS $!"; say "upload $arm started"
    fi
  else say "upload $arm: off"; fi
done
[ -n "$TRAINED" ] || fail "no arm trained"
say "trained arms:$TRAINED (planned: $PLANNED)"
if [ "$TRAIN_ONLY" = "1" ]; then FINISHED=1; say "$LASTWORD DONE: training only (the uploads go on by themselves)"; exit 0; fi

# 4. scores, PAR runs side by side on the free card
pids=()
slot() {   # wait until fewer than PAR scoring runs are alive (the uploads do not count); 1 = CUTOFF has passed
  local n p
  while :; do
    late && return 1
    n=0
    for p in $(jobs -rp); do case " $SYNCPIDS " in *" $p "*) ;; *) n=$((n + 1));; esac; done
    [ "$n" -lt "$PAR" ] && return 0
    sleep 3
  done
}
di_run() {   # di_run <tag> <rows> <engine> <engine options...>: one run over a rows file (skipped when its results are complete)
  local tag=$1 rows=$2 engine=$3; shift 3
  if [ -f $DI/$tag/DONE ]; then say "di $tag: already done"; return 0; fi
  slot || { say "di $tag: NOT started (the session's time is up)"; return 0; }
  date +%s > logs/ftdi_$tag.t0
  ( trap - EXIT
    OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard 0 --of 1 --rows $rows --suite-dir di/suite-0.3 --engine $engine \
        --out $DI/$tag "$@" $DIARGS > logs/ftdi_$tag.log 2>&1 && touch $DI/$tag/DONE
    [ -f $DI/$tag/DONE ] && echo "[v4] di $tag: done $(date '+%T')" || { echo "[v4] di $tag: FAILED"; tail -n 5 logs/ftdi_$tag.log; } ) &
  pids+=($!); say "di $tag: start"
}
own_eval() {   # own_eval <name> <out dir> <log> <eval_ft.py model options...>
  local name=$1 out=$2 log=$3; shift 3
  if [ -f $out/report.json ]; then say "eval $name: already done"; return 0; fi
  slot || { say "eval $name: NOT started (the session's time is up)"; return 0; }
  ( trap - EXIT
    $PY $H/eval_ft.py "$@" --sets "$SETS" --reversed "$REVSETS" --out $out $XARGS > $log 2>&1
    [ -f $out/report.json ] && echo "[v4] eval $name: done $(date '+%T')" || { echo "[v4] eval $name: FAILED"; tail -n 5 $log; } ) &
  pids+=($!); say "eval $name: start"
}
STOCK="j5ft.di_engine:StockEngine --option model=$MODEL --option revision=$REV --option orders=given,reverse"
FT="j5ft.di_engine:FtEngine --option orders=given,reverse"
own_base() { own_eval base-auto $PB/eval/base-auto logs/ft_v4eval_base.log --model $MODEL --revision "$REV" --layout auto; }
own_arm() { own_eval $1-ema $PB-$1/eval/ema logs/ft_v4eval_$1.log --model $PB-$1/snap/last-ema; }
own_all() {   # our own splits: the untrained model, then every trained arm's averaged weights
  local arm
  own_base
  for arm in $TRAINED; do own_arm $arm; done
}
if [ "$ONLY" = "own" ]; then
  own_all
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}" 2>/dev/null
  FINISHED=1; say "$LASTWORD DONE: our own splits only"; exit 0
fi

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

# A. what the checks read (4: our own splits; 3: the reasoning sample; 1: MMLU-Pro), then the raw weights
if [ "$BASE_FIRST" = "1" ]; then
  own_base
  di_run $T-base-auto-2o      $ROWS $STOCK --option layout=auto
  di_run $T-base-auto-2o-mmlu $MMLU $STOCK --option layout=auto
  di_run $T-base-qfirst-2o-mmlu $MMLU $STOCK --option layout=qfirst
  for arm in $TRAINED; do
    own_arm $arm
    di_run $T-$arm-ema-2o $ROWS $FT --option model=$PB-$arm/snap/last-ema
    di_run $T-$arm-ema-2o-mmlu $MMLU $FT --option model=$PB-$arm/snap/last-ema
  done
else
  own_all
  for arm in $TRAINED; do di_run $T-$arm-ema-2o $ROWS $FT --option model=$PB-$arm/snap/last-ema; done
  di_run $T-base-auto-2o      $ROWS $STOCK --option layout=auto
  for arm in $TRAINED; do di_run $T-$arm-ema-2o-mmlu $MMLU $FT --option model=$PB-$arm/snap/last-ema; done
  di_run $T-base-auto-2o-mmlu $MMLU $STOCK --option layout=auto
  di_run $T-base-qfirst-2o-mmlu $MMLU $STOCK --option layout=qfirst
fi
[ "$RAW" = "1" ] && for arm in $TRAINED; do di_run $T-$arm-raw-2o $ROWS $FT --option model=$PB-$arm/snap/last-raw; done
for arm in $TRAINED; do for s in $SNAPS; do
  [ -f $PB-$arm/snap/$s/ft_manifest.json ] && di_run $T-$arm-$s-2o $ROWS $FT --option model=$PB-$arm/snap/$s || say "no snapshot $s of arm $arm"
done; done
pidsA=(${pids[@]+"${pids[@]}"}); pids=()
# B. the same-skill probe takes the places that come free (each start waits for one)
PTAGS="$T-base-auto-2o-rest"; for arm in $TRAINED; do PTAGS="$PTAGS $T-$arm-ema-2o-rest"; done
probe_left() { if [ "$END_EPOCH" -gt 0 ]; then echo $(( END_EPOCH - PROBE_RESERVE - $(date +%s) )); else echo 99999999; fi; }
probe_missing() { local t; for t in $PTAGS; do [ -f $DI/$t/DONE ] || return 0; done; return 1; }
if ! probe_missing; then probe="done"
elif [ "$PROBE" != "1" ]; then probe="not run (switched off)"
elif [ "$(probe_left)" -lt "$PROBE_MIN" ]; then
  pl=$(probe_left); [ $pl -lt 0 ] && pl=0
  probe="not started: $(( pl / 60 )) min of the session's time were left for it"
else
  probe="running"
  di_run $T-base-auto-2o-rest $REST $STOCK --option layout=auto
  for arm in $TRAINED; do di_run $T-$arm-ema-2o-rest $REST $FT --option model=$PB-$arm/snap/last-ema; done
fi
pidsP=(${pids[@]+"${pids[@]}"})
say "same-skill probe (report only): $probe"
CUT=0
if [ ${#pidsA[@]} -gt 0 ] && [ "$CUTOFF" -gt 0 ]; then      # the runs are given until CUTOFF, not longer
  while :; do
    alive=0; for p in "${pidsA[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && break
    if late; then
      CUT=1; say "CUTOFF: the session's time is up; the runs that are not finished are stopped and left out of the report"
      for p in "${pidsA[@]}"; do
        kill -0 $p 2>/dev/null || continue
        kids=$(pgrep -P $p 2>/dev/null | tr '\n' ' ')
        kill -KILL $p 2>/dev/null; [ -n "$kids" ] && kill -TERM $kids 2>/dev/null
      done
      sleep 5; break
    fi
    sleep 5
  done
fi
[ ${#pidsA[@]} -gt 0 ] && wait "${pidsA[@]}" 2>/dev/null      # (a bare "wait" would wait for the probe as well)
late && CUT=1

# 5. the numbers of the checks, and the report
set_aside() {   # a run without its DONE mark has a results file that is not complete: the report must not read it
  [ -d $DI/$1 ] || return 0
  rm -rf $DI/$1.unfinished; mv $DI/$1 $DI/$1.unfinished; say "di $1: its unfinished results are set aside ($DI/$1.unfinished)"
}
MISSING=""
[ -f $PB/eval/base-auto/report.json ] || { MISSING="$MISSING eval-base-auto"; say "eval base-auto: NO report"; }
for arm in $TRAINED; do [ -f $PB-$arm/eval/ema/report.json ] || { MISSING="$MISSING eval-$arm-ema"; say "eval $arm-ema: NO report"; }; done
for tag in $T-base-auto-2o-mmlu $T-base-qfirst-2o-mmlu $(for arm in $TRAINED; do printf '%s ' $T-$arm-ema-2o-mmlu; done); do
  [ -f $DI/$tag/DONE ] || { MISSING="$MISSING $tag"; say "di $tag: NO complete results"; set_aside $tag; }
done
tags="$T-base-auto-2o"
for arm in $TRAINED; do for w in $WEIGHTS; do tags="$tags $T-$arm-$w-2o"; done; for s in $SNAPS; do [ -f $DI/$T-$arm-$s-2o/DONE ] && tags="$tags $T-$arm-$s-2o"; done; done
for tag in $tags; do
  if [ ! -f $DI/$tag/DONE ]; then
    [ $CUT -eq 1 ] || fail "di $tag gave no results"
    MISSING="$MISSING $tag"; say "di $tag: NO complete results"; set_aside $tag; continue
  fi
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
  for w in $WEIGHTS; do
    paired $T-$arm-$w-2o $T-base-auto-2o
    for other in $REFS; do paired $T-$arm-$w-2o $other; done
  done
  [ -n "$prev" ] && paired $T-$arm-ema-2o $T-$prev-ema-2o       # the two learning rates against each other
  prev=$arm
done
[ -f $DI/base-2o/results.jsonl ] && paired $T-base-auto-2o base-2o       # what the reading rule alone does to the untrained model
mark_probe() {   # the report says what became of the probe
  $PY - $PB/pilot_report.json "$1" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); d["same_skill_probe_status"] = sys.argv[2]
with open(sys.argv[1], "w") as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
PYEOF
  cp $PB/pilot_report.json $PB/di/pilot_report.json
}
report() {   # report <what became of the probe>
  $PY $H/v4_pilot_report.py --base $PB --arms "$TRAINED" --planned "$PLANNED" --di $DI --tag $T --rows $ROWS --mmlu $MMLU --gates $GATES \
      --refs "$REFS" --out $PB/pilot_report.json || return 1
  mark_probe "$1"
}
panels() {   # the probe's numbers, one file per arm (di_panel_score.py); 1 when one of them could not be made
  local arm bad=0
  for arm in $TRAINED; do
    if $PY scripts/j5/head/di_panel_score.py --rows $ROWS $REST --results $DI/$T-$arm-ema-2o/results.jsonl $DI/$T-$arm-ema-2o-rest/results.jsonl \
        --base-results $DI/$T-base-auto-2o/results.jsonl $DI/$T-base-auto-2o-rest/results.jsonl --bootstrap ${BOOT:-300} \
        --out $PB/di/panel_$arm.json > logs/v4panel_$arm.log 2>&1; then tail -n 4 logs/v4panel_$arm.log | sed "s/^/[v4] probe $arm: /"
    else tail -n 5 logs/v4panel_$arm.log; say "the same-skill probe of arm $arm could not be scored"; rm -f $PB/di/panel_$arm.json; bad=1; fi
  done
  return $bad
}
rm -f $PB/di/panel_*.json                 # the report reads these: none from an earlier start when the probe is not complete
if [ "$probe" = "done" ]; then panels || probe="run, but not scored for every arm"; fi
report "$probe" || fail "the report script failed"
if [ -z "$MISSING" ]; then say "REPORT written: every check (same-skill probe: $probe)"
else say "REPORT written, but NOT every check: no complete results of$MISSING (same-skill probe: $probe)"; fi

# 6. the uploads must be complete before the session is closed; a second pass sends the scores made meanwhile
#    (every arm's folder gets the small files of the whole trial: all score directories, the paired files, the report)
sync_scores() {
  local arm allok=1
  say "waiting for the uploads"
  wait_syncs || allok=0
  for arm in $TRAINED; do
    grep -a "uploaded in\|SYNC F\|FREE" logs/v4sync_$arm.log | tail -n 6 | cut -c1-240 | sed "s/^/[v4] sync $arm: /"
    mkdir -p $PB-$arm/di && cp $PB/di/*.json $PB-$arm/di/
    $PY scripts/colab/vm_ckpt_sync.py --run $PB-$arm --finished --di-prefix $T- $SYNCARGS > logs/v4sync2_$arm.log 2>&1
    tail -n 2 logs/v4sync2_$arm.log | cut -c1-240 | sed "s/^/[v4] sync $arm: /"
    [ "$(cat logs/v4sync_$arm.rc 2>/dev/null)" = "0" ] && grep -aq "SYNC FINAL" logs/v4sync_$arm.log && grep -aq "SYNC FINAL" logs/v4sync2_$arm.log || allok=0
  done
  [ $allok -eq 1 ] || say "upload NOT complete (the scores are in $PB* and $DI)"
}

# B, the end: the probe runs on while there is time
if [ "$probe" = "running" ]; then
  [ $SYNCON -eq 1 ] && sync_scores          # the checks' numbers are safe whatever comes
  probe_eta() {   # seconds until the slowest probe run ends, by the share of the text it has read (nothing = not known)
    $PY - $REST $DI logs $PROBE_ETA_ROWS $PTAGS 2>/dev/null <<'PYEOF'
import gzip, os, sys, time
rest, di, logs, least = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
size = [len(l) for l in gzip.open(rest, "rt")]
total, worst, now = sum(size), 0.0, time.time()
for t in sys.argv[5:]:
    if os.path.exists(f"{di}/{t}/DONE"):
        continue
    try:
        k = sum(1 for _ in open(f"{di}/{t}/results.jsonl", "rb")); t0 = float(open(f"{logs}/ftdi_{t}.t0").read())
    except (OSError, ValueError):
        raise SystemExit(0)
    read, ran = sum(size[:k]), now - t0 - 90          # about 90 s go to the start (imports, the weights)
    if k < least or ran <= 0 or read <= 0:
        raise SystemExit(0)
    worst = max(worst, (total - read) * ran / read)
print(int(worst))
PYEOF
  }
  tP=$(date +%s); stop=""
  while :; do
    alive=0; for p in ${pidsP[@]+"${pidsP[@]}"}; do kill -0 $p 2>/dev/null && alive=1; done
    [ $alive -eq 0 ] && break
    if [ "$END_EPOCH" -gt 0 ]; then
      now=$(date +%s); guard=$((END_EPOCH - PROBE_RESERVE))
      if [ $now -ge $guard ]; then stop="stopped unfinished: the session's time was up"; break; fi
      if [ $((now - tP)) -ge $PROBE_ETA_AFTER ]; then
        eta=$(probe_eta)
        if [ -n "$eta" ] && [ $((now + eta)) -gt $((guard + PROBE_SLACK)) ]; then
          stop="stopped unfinished: by the text read so far it would have ended about $(( (now + eta - guard) / 60 )) min after the session's time"; break
        fi
      fi
    fi
    sleep 20
  done
  if [ -n "$stop" ]; then
    for p in ${pidsP[@]+"${pidsP[@]}"}; do
      kids=$(pgrep -P $p 2>/dev/null | tr '\n' ' ')
      kill -KILL $p 2>/dev/null; [ -n "$kids" ] && kill -TERM $kids 2>/dev/null
    done
    for t in $PTAGS; do [ -f $DI/$t/DONE ] || say "probe run $t: $(wc -l < $DI/$t/results.jsonl 2>/dev/null | tr -d ' ') rows read when it was stopped"; done
    probe=$stop
  fi
  [ ${#pidsP[@]} -gt 0 ] && wait "${pidsP[@]}" 2>/dev/null
  if [ -z "$stop" ]; then
    if probe_missing; then probe="run, but a run ended without results"
    else
      probe="done"; panels || probe="run, but not scored for every arm"
      report "$probe" || { say "the report could not be written again: the first one stays"; mark_probe "$probe (not in this report: writing it again failed)"; }
    fi
  fi
  [ "$probe" = "done" ] || mark_probe "$probe"
  say "same-skill probe (report only): $probe"
fi
[ $SYNCON -eq 1 ] && sync_scores
FINISHED=1
say "$LASTWORD DONE"
