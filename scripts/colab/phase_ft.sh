#!/bin/bash
# Full fine-tune of RWKV7-G1l 2.9B on the Colab VM (docs/J5_2.9B_全量微调实施方案_2026-11-27.md), one step name per
# job; every step is skipped when its result exists, so a job can be started again.
#   jobs.start('ft1',   'STEPS="profile smoke base" bash scripts/colab/phase_ft.sh')          # step 1 (GPU)
#   jobs.start('ftdi',  'STEPS="wait basedi" bash scripts/colab/phase_ft.sh')                 # after vm_s0b_setup.sh
#   jobs.start('pilot', 'STEPS="pilot pilotdi piloteval gate" bash scripts/colab/phase_ft.sh')  # step 2
#   jobs.start('main',  'TIER=a STEPS="main" bash scripts/colab/phase_ft.sh')                 # step 3 (continues a saved state)
#   jobs.start('final', 'TIER=a STEPS="finalize finaleval finaldi maingate" bash scripts/colab/phase_ft.sh')   # step 4
#
# profile    scripts/j5/ft/profile_ft.py: serving path vs training path, forked gradients, memory and speed
# smoke      about 24 real optimizer steps (configs/j5ft/s1.json): one window, stop with a saved state, continue
# base       the UNTRAINED model on our own splits through the serving path (eval_ft.py)
# wait       until vm_s0b_setup.sh has rebuilt the public Decision Index suite on this VM
# basedi     the untrained model on the reasoning sample of that suite: one option order, and two averaged
# pilot      one pass over the 1/10 corpus (configs/j5ft/pilot.json)
# pilotdi    the 25 / 50 / 100% snapshots on the reasoning sample + paired comparison with the untrained model
# piloteval  the 100% snapshot on our own splits
# gate       scripts/j5/ft/gate_ft.py: the checks written down before the run
# v4corpus   the second full fine-tune (2026-11-30): ft-corpus-v4 from the corpus repo's download into data/, checked
#            against its own leak check and stats; the job ends here when it is not right
# main       configs/j5ft/main_$TIER.json (or CFG_MAIN); ends itself after MAIN_MINUTES with a saved state
# maindi     every progress snapshot of the main run (snap/pNNN) that has no score yet: reasoning sample, two option
#            orders, paired with the untrained model (scripts/colab/ft_disnap.sh calls this while training goes on)
# finalize   choice of weights, temperatures, option orders, training weights vs export (finalize_ft.py)
# finaleval / finaldi / maingate   the final directory on our own splits, on the reasoning sample, and the checks
#
# Env: PILOT_MINUTES / MAIN_MINUTES (a session's own time limit), PAR (leaderboard-sample runs side by side),
# BASE_SETS / REV_SETS (splits of eval_ft.py), BASE_TAG (the untrained run the progress snapshots are paired with;
# the second full fine-tune reads materials twice, so its pair is v4p-base-auto-2o), MARKS (when set, maindi scores
# only these progress snapshots, e.g. "p025 p050 p100"). Dry run on a laptop with the tiny model: W=$PWD XARGS="--tiny-ref-dir
# <ref> --device cpu" DIARGS="--option tiny_ref_dir=<ref> --option device=cpu --limit 40" CFG_S1=... CFG_PILOT=...
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft
MODEL=RWKV/RWKV7-G1l-2.9B-20261031; REV=${REV:-80a22af822eb49b5c5a370abccf7a4a365f0f863}
R=${RUNS:-runs}; S1=$R/ft29-s1; P=$R/ft29-pilot; TIER=${TIER:-a}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; PAR=${PAR:-3}; XARGS=${XARGS:-}; DIARGS=${DIARGS:-}
BASE_TAG=${BASE_TAG:-base-2o}; MARKS=${MARKS:-}; DATA4=${DATA4:-data/pool-j5/ft-corpus-v4}
CFG_S1=${CFG_S1:-configs/j5ft/s1.json}; CFG_PILOT=${CFG_PILOT:-configs/j5ft/pilot.json}; CFG_MAIN=${CFG_MAIN:-configs/j5ft/main_$TIER.json}
BASE_SETS=${BASE_SETS:-dev:6,sel:2,gate:1,long:3}; REV_SETS=${REV_SETS:-gate}
FINAL_SETS=${FINAL_SETS:-dev:3,sel:1,gate:1,long:3,cal:1}; FINAL_REV=${FINAL_REV:-sel,gate}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH      # nvcc + ninja: the CUDA WKV kernel (model.wkv = cuda)
mkdir -p logs "$S1" "$P" "$DI"
say() { echo "[ft] $* $(date '+%T')"; }
fails=0

running=0
di_run() {   # di_run <tag> <engine> <engine options...>: one run over the reasoning sample + its score, PAR side by side
  local tag=$1 engine=$2; shift 2
  if [ -f $DI/$tag/proxy.json ]; then say "di $tag: already done"; return 0; fi
  if [ "$running" -ge "$PAR" ]; then wait -n; running=$((running - 1)); fi
  ( OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard 0 --of 1 --rows $ROWS --suite-dir di/suite-0.3 --engine $engine \
        --out $DI/$tag "$@" $DIARGS > logs/ftdi_$tag.log 2>&1 \
      && $PY scripts/j5/head/di_subset_score.py --rows $ROWS --results $DI/$tag/results.jsonl --out $DI/$tag/proxy.json > logs/ftdi_${tag}_score.log 2>&1
    if [ -f $DI/$tag/proxy.json ]; then grep -a "reasoning proxy" logs/ftdi_${tag}_score.log | sed "s/^/[ft] di $tag: /"
    else echo "[ft] di $tag: FAILED"; tail -n 5 logs/ftdi_$tag.log; fi ) &
  running=$((running + 1)); say "di $tag: start"
}
di_wait() { wait; running=0; }
paired() {   # paired <trained tag> <untrained tag> <out dir>
  [ -f $DI/$1/results.jsonl ] && [ -f $DI/$2/results.jsonl ] || { say "paired $1 vs $2: a run is missing"; fails=$((fails + 1)); return 1; }
  mkdir -p $3
  $PY scripts/j5/head/di_paired_bootstrap.py --rows $ROWS --a $DI/$2/results.jsonl --b $DI/$1/results.jsonl --n 300 \
      --out $3/${1}__vs__$2.json > /dev/null \
    && $PY -c "import json; d=json.load(open('$3/${1}__vs__$2.json')); print('[ft] paired $1 vs $2: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))"
}
marked() {   # marked <pNNN>: is this progress snapshot one of MARKS (all of them when MARKS is empty)
  [ -z "$MARKS" ] && return 0
  case " $MARKS " in *" $1 "*) return 0;; esac
  return 1
}
need_suite() {
  [ -f $ROWS ] && return 0
  say "no rows file $ROWS (run vm_s0b_setup.sh first)"; fails=$((fails + 1)); return 1
}

for step in ${STEPS:-profile smoke base}; do
  case $step in
  profile)
    if [ -f $S1/profile.json ] && grep -q '"long"' $S1/profile.json; then say "profile: already done"; else
      say "profile start"
      $PY $H/profile_ft.py --revision "$REV" --out $S1/profile.json ${PROFILE_ARGS:-} $XARGS 2>&1 | grep -av "Loading weights" | tee logs/ft_profile.log | cut -c1-400
      grep -aq "PROFILE DONE" logs/ft_profile.log || { say "profile FAILED"; fails=$((fails + 1)); }
    fi ;;
  smoke)
    if [ -f $S1/train/report.json ] && grep -q '"status": "done"' $S1/train/report.json; then say "smoke: already done"; else
      say "smoke start: one window, then stop"
      $PY $H/train_ft.py --config $CFG_S1 --out $S1/train --max-windows 1 $XARGS > logs/ft_smoke1.log 2>&1 || { tail -n 20 logs/ft_smoke1.log; say "smoke FAILED (first session)"; fails=$((fails + 1)); continue; }
      grep -a "state saved\|finished" logs/ft_smoke1.log | sed 's/^/[ft]   /'
      say "smoke: continue from the saved state"
      $PY $H/train_ft.py --config $CFG_S1 --out $S1/train $XARGS > logs/ft_smoke2.log 2>&1 || { tail -n 20 logs/ft_smoke2.log; say "smoke FAILED (second session)"; fails=$((fails + 1)); continue; }
      $PY - $S1/train logs/ft_smoke2.log <<'PYEOF' || fails=$((fails + 1))
import json, sys
log = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl")]; rep = json.load(open(sys.argv[1] + "/report.json"))
resumed = any(l.startswith("resumed") for l in open(sys.argv[2], errors="replace"))
c = rep["counters"]
print("[ft] smoke: loss per window", [l["loss"] for l in log], "| steps", rep["steps"], "| tokens/hour", f"{rep['tokens_per_hour']:,}",
      "| peak GB", rep["peak_gpu_gb"], "| resumed", resumed, "| skipped", c["skipped_oom"], "oom", c["oom_events"], "bad steps", c["bad_steps"])
ok = rep["status"] == "done" and resumed and log[-1]["loss"] < log[0]["loss"] and not c["bad_steps"] and not c["nonfinite_batches"]
print("[ft] smoke:", "PASS" if ok else "CHECK: the loss did not fall, the run did not resume, or a step was refused")
sys.exit(0 if ok else 1)
PYEOF
    fi ;;
  base)
    if [ -f $S1/base/report.json ]; then say "base: already done"; else
      say "base start"
      $PY $H/eval_ft.py --model $MODEL --revision "$REV" --sets "$BASE_SETS" --reversed "$REV_SETS" --out $S1/base $XARGS 2>&1 \
        | grep -av "Loading weights" | tee logs/ft_base.log | cut -c1-400
      [ -f $S1/base/report.json ] || { say "base FAILED"; fails=$((fails + 1)); }
    fi ;;
  wait)
    say "waiting for the rebuilt public suite"
    until [ -f $ROWS ] && grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; do
      grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null && { say "suite rebuild FAILED"; exit 3; }
      sleep 5
    done
    say "suite ready" ;;
  basedi)
    need_suite || continue
    di_run base    j5ft.di_engine:StockEngine --option model=$MODEL --option revision=$REV
    di_run base-2o j5ft.di_engine:StockEngine --option model=$MODEL --option revision=$REV --option orders=given,reverse
    di_wait ;;
  pilot)
    if [ -f $P/report.json ] && grep -q '"status": "done"' $P/report.json; then say "pilot: already done"; else
      say "pilot start"
      $PY $H/train_ft.py --config $CFG_PILOT --out $P --stop-after-minutes ${PILOT_MINUTES:-330} $XARGS > logs/ft_pilot.log 2>&1
      rc=$?; tail -n 2 logs/ft_pilot.log | cut -c1-300
      [ $rc -eq 0 ] && grep -q '"status": "done"' $P/report.json 2>/dev/null || { say "pilot NOT finished (rc $rc): start the job again to continue from the saved state"; fails=$((fails + 1)); }
    fi ;;
  pilotdi)
    need_suite || continue
    for s in p100 p050 p025; do
      [ -d $P/snap/$s ] || { say "no snapshot $s"; fails=$((fails + 1)); continue; }
      di_run $s-2o j5ft.di_engine:FtEngine --option model=$P/snap/$s --option orders=given,reverse
    done
    [ -d $P/snap/p100 ] && di_run p100 j5ft.di_engine:FtEngine --option model=$P/snap/p100
    [ -d $P/snap/best ] && di_run best-2o j5ft.di_engine:FtEngine --option model=$P/snap/best --option orders=given,reverse
    di_wait
    for s in p100 p050 p025 best; do [ -f $DI/$s-2o/proxy.json ] && paired $s-2o base-2o $P/di; done
    [ -f $DI/p100/proxy.json ] && paired p100 base $P/di ;;
  piloteval)
    if [ -f $P/eval/p100/report.json ]; then say "piloteval: already done"; else
      say "piloteval start"
      $PY $H/eval_ft.py --model $P/snap/p100 --sets "$BASE_SETS" --reversed "$REV_SETS" --out $P/eval/p100 $XARGS 2>&1 \
        | grep -av "Loading weights" | tee logs/ft_piloteval.log | cut -c1-400
      [ -f $P/eval/p100/report.json ] || { say "piloteval FAILED"; fails=$((fails + 1)); }
    fi ;;
  gate)
    $PY $H/gate_ft.py --base $S1/base --new $P/eval/p100 --di-paired $P/di/p100-2o__vs__base-2o.json --stage pilot --out $P/gate.json \
      | sed 's/^/[ft] /' || fails=$((fails + 1)) ;;
  v4corpus)
    if [ ! -f $DATA4/core.jsonl ]; then
      [ -f dl/ft-corpus-v4/core.jsonl ] || { say "v4corpus FAILED: no corpus (dl/ft-corpus-v4/core.jsonl)"; exit 3; }
      mkdir -p "$(dirname $DATA4)" && cp -r dl/ft-corpus-v4 $DATA4 || { say "v4corpus FAILED: the corpus could not be copied"; exit 3; }
    fi
    $PY - $DATA4 <<'PYEOF' || { say "v4corpus FAILED: the corpus is not the one its leak check describes"; exit 3; }
import json, sys
d = sys.argv[1]; c = json.load(open(d + "/leak_check.json")); s = json.load(open(d + "/stats.json"))
n = sum(1 for _ in open(d + "/core.jsonl", "rb"))
assert n == c["requests"] == s["requests_in_file"], (n, c["requests"], s["requests_in_file"])
assert c["verdict"] == "PASS", c
print(f"[ft] corpus ok: {n:,} requests, {s['rendered_tokens']:,} tokens in one pass, leak check {c['verdict']}")
PYEOF
    ;;
  main)
    if [ -f $M/report.json ] && grep -q '"status": "done"' $M/report.json; then say "main: already done"; else
      rm -f $M/report.json $M/STOP      # the report of an earlier session (deadline): this session's end is a NEW report
      say "main start (tier $TIER, $CFG_MAIN)"
      $PY $H/train_ft.py --config $CFG_MAIN --out $M --stop-after-minutes ${MAIN_MINUTES:-1320} $XARGS >> logs/ft_main_$TIER.log 2>&1
      rc=$?; tail -n 2 logs/ft_main_$TIER.log | cut -c1-300
      if [ $rc -eq 0 ] && grep -q '"status": "done"' $M/report.json 2>/dev/null; then say "main: DONE"
      elif [ $rc -eq 0 ] && grep -q '"status": "deadline"' $M/report.json 2>/dev/null; then say "main: session limit or stop request reached, state saved (start the job again to continue)"
      else say "main FAILED (rc $rc)"; tail -n 25 logs/ft_main_$TIER.log | cut -c1-400; fails=$((fails + 1)); fi
    fi ;;
  maindi)
    need_suite || continue
    [ -f $DI/$BASE_TAG/results.jsonl ] || { say "maindi: no untrained run $DI/$BASE_TAG (restore the baselines or run basedi)"; fails=$((fails + 1)); continue; }
    for d in $M/snap/p[0-9][0-9][0-9]; do
      [ -f $d/ft_manifest.json ] || continue
      marked $(basename $d) || continue
      t=main-$TIER-$(basename $d)-2o
      di_run $t j5ft.di_engine:FtEngine --option model=$d --option orders=given,reverse
    done
    di_wait
    for d in $M/snap/p[0-9][0-9][0-9]; do
      marked $(basename $d) || continue
      t=main-$TIER-$(basename $d)-2o
      [ -f $DI/$t/proxy.json ] && [ ! -f $M/di/${t}__vs__$BASE_TAG.json ] && paired $t $BASE_TAG $M/di
    done ;;
  finalize)
    if [ -f $M/final/jev_readout.json ]; then say "finalize: already done"; else
      say "finalize start"
      $PY $H/finalize_ft.py --run $M --out $M/final --parity ${PARITY:-400} ${FINALIZE_ARGS:-} $XARGS 2>&1 | grep -av "Loading weights" | tee logs/ft_finalize.log | cut -c1-400
      [ -f $M/final/jev_readout.json ] || { say "finalize FAILED"; fails=$((fails + 1)); }
    fi ;;
  finaleval)
    if [ -f $M/eval/final/report.json ]; then say "finaleval: already done"; else
      say "finaleval start"
      $PY $H/eval_ft.py --model $M/final --sets "$FINAL_SETS" --reversed "$FINAL_REV" --out $M/eval/final $XARGS 2>&1 \
        | grep -av "Loading weights" | tee logs/ft_finaleval.log | cut -c1-400
      [ -f $M/eval/final/report.json ] || { say "finaleval FAILED"; fails=$((fails + 1)); }
    fi ;;
  finaldi)
    need_suite || continue
    di_run final-$TIER     j5ft.di_engine:FtEngine --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given
    di_run final-$TIER-2o  j5ft.di_engine:FtEngine --option model=$M/final --option readout=$M/final/jev_readout.json --option orders=given,reverse
    di_wait
    paired final-$TIER-2o base-2o $M/di; paired final-$TIER base $M/di ;;
  maingate)
    $PY $H/gate_ft.py --base $S1/base --new $M/eval/final --di-paired $M/di/final-$TIER-2o__vs__base-2o.json --stage main --out $M/gate.json \
      | sed 's/^/[ft] /' || fails=$((fails + 1)) ;;
  *) echo "unknown step $step"; fails=$((fails + 1)) ;;
  esac
done
say "finished with $fails failure(s)"
exit $fails
