#!/bin/bash
# The mix test on the Colab VM (2026-11-28; DECISIONS of that day): a branch of the B run's saved state reads the
# half-supplement file once (configs/j5ft/mixtest.json, about 150 steps), then its averaged and raw weights are
# scored on the rebuilt Decision Index reasoning sample and compared with the reading at the pause.
#   jobs.start('mixtest', 'bash scripts/colab/phase_mixtest.sh', token=True)
# Needs: vm_setup_ft.sh done (the test file comes with the corpus repo, dl/mixtest-v1), the B run's state restored
# (vm_ckpt_restore.py --run runs/ft29-main-b --snaps none: also brings the untrained model's results and the scores of
# the B run's marks), vm_s0b_setup.sh started (the rebuilt suite is only needed after training).
# Every step is skipped when its result exists, so the job can be started again. The log ends with "MIXTEST DONE" or
# "MIXTEST FAILED <why>". Report only: nothing here decides anything.
# Env: MIX_MINUTES (the trainer's own time limit), UPLOAD=0 (do not send the branch's state and snapshots to the Hub),
# REF (the reading the branch is compared with). Dry run on a laptop with the tiny model: W=$PWD RUNS=<dir> CFG=<cfg>
# XARGS="--tiny-ref-dir <ref> --device cpu" DIARGS="--option tiny_ref_dir=<ref> --option device=cpu --limit 40" UPLOAD=0
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; R=${RUNS:-runs}
T=$R/ft29-mixtest; SRC=$R/ft29-main-b; DI=$R/di03-ft29; CFG=${CFG:-configs/j5ft/mixtest.json}
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; XARGS=${XARGS:-}; DIARGS=${DIARGS:-}
REF=${REF:-main-b-e025-s930-2o}; UPLOAD=${UPLOAD:-1}; DATA=${DATA:-data/pool-j5/mixtest-v1}; SYNCARGS=${SYNCARGS:-}
export PYTHONPATH=$W/src:$W/di/kit HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=$W/.venv/bin:/usr/local/cuda/bin:$PATH      # nvcc + ninja: the CUDA WKV kernel (model.wkv = cuda)
mkdir -p logs "$T" "$DI"
say() { echo "[mix] $* $(date '+%T')"; }
fail() { say "MIXTEST FAILED $*"; exit 1; }

# 1. the test file: with the corpus repo in dl/ (sha256 checked by vm_setup_j5.sh), moved next to the corpus
if [ ! -f $DATA/mixtest.jsonl ]; then
  [ -f dl/mixtest-v1/mixtest.jsonl ] || fail "no test file (dl/mixtest-v1/mixtest.jsonl)"
  mkdir -p "$(dirname $DATA)" && cp -r dl/mixtest-v1 $DATA || fail "the test file could not be copied"
fi
$PY - $DATA <<'PYEOF' || fail "the test file is not the one its manifest describes"
import json, sys
d = sys.argv[1]; m = json.load(open(d + "/manifest.json")); c = json.load(open(d + "/leak_check.json"))
n = sum(1 for _ in open(d + "/mixtest.jsonl", "rb"))
assert n == m["requests"] == c["requests"], (n, m["requests"], c["requests"])
assert c["verdict"] == "PASS", c
print(f"[mix] test file ok: {n:,} requests, {m['tokens']['total']:,} tokens, supplement share {m['tokens']['supplement_share']}, leak check {c['verdict']}")
PYEOF
[ -f $SRC/state/st.json ] || [ -f $T/state/st.json ] || fail "no saved state of the B run in $SRC (restore it first)"

# 2. training: a branch of the B run's state; a second start continues the branch's own state
if [ -f $T/report.json ] && grep -q '"status": "done"' $T/report.json; then say "train: already done"; else
  for try in 1 2; do
    rm -f $T/report.json $T/STOP
    say "train start (try $try)"
    $PY $H/train_ft.py --config $CFG --out $T --stop-after-minutes ${MIX_MINUTES:-240} $XARGS >> logs/ft_mixtest.log 2>&1
    rc=$?; tail -n 2 logs/ft_mixtest.log | cut -c1-300
    grep -q '"status": "done"' $T/report.json 2>/dev/null && break
    grep -q '"status": "deadline"' $T/report.json 2>/dev/null && fail "the trainer reached its time limit before the end of the file"
    say "train ended without a report (rc $rc)"; tail -n 15 logs/ft_mixtest.log | cut -c1-300
  done
  grep -q '"status": "done"' $T/report.json 2>/dev/null || fail "training did not finish"
fi
grep -a "^branch\|^resumed\|  eval \|^finished" logs/ft_mixtest.log | sed 's/^/[mix] /' | cut -c1-300
$PY - $T <<'PYEOF'
import json, sys
log = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl")]; rep = json.load(open(sys.argv[1] + "/report.json")); c = rep["counters"]
print("[mix] train: loss per window", [round(l["loss"], 3) for l in log], "| steps", rep["steps"], "| tokens", f"{rep['tokens']:,}",
      "| tokens/hour", f"{rep['tokens_per_hour']:,}", "| peak GB", rep["peak_gpu_gb"], "| oom", c["oom_events"], "skipped", c["skipped_oom"],
      "bad steps", c["bad_steps"], "| snapshots", rep["snapshots"])
PYEOF

# 3. the branch's state and snapshots to the private checkpoint repo (ft29-mixtest/), next to the scoring
if [ "$UPLOAD" = "1" ] && { [ -n "${HF_TOKEN:-}" ] || [ -n "$SYNCARGS" ]; }; then
  ( $PY scripts/colab/vm_ckpt_sync.py --run $T --finished --di-prefix mix- $SYNCARGS > logs/mixsync.log 2>&1; echo $? > logs/mixsync.rc ) &
  SYNC=$!; say "upload started"
else SYNC=""; say "upload: off"; fi

# 4. scores: averaged and raw weights of the branch, two option orders, side by side
say "waiting for the rebuilt public suite"
t0=$(date +%s)
until [ -f $ROWS ] && { [ -n "$DIARGS" ] || grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; }; do
  grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null && fail "the suite rebuild failed"
  [ $(( $(date +%s) - t0 )) -gt 3600 ] && fail "no rebuilt suite after an hour"
  sleep 5
done
for t in base-2o $REF; do [ -f $DI/$t/results.jsonl ] && [ -f $DI/$t/proxy.json ] || fail "no earlier results $DI/$t (they come with the restore)"; done
for w in ema raw; do
  tag=mix-$w-2o
  if [ -f $DI/$tag/proxy.json ]; then say "di $tag: already done"; continue; fi
  [ -f $T/snap/last-$w/ft_manifest.json ] || fail "no snapshot last-$w"
  ( OMP_NUM_THREADS=2 $PY scripts/di_run_shard.py --shard 0 --of 1 --rows $ROWS --suite-dir di/suite-0.3 --engine j5ft.di_engine:FtEngine \
        --out $DI/$tag --option model=$T/snap/last-$w --option orders=given,reverse $DIARGS > logs/ftdi_$tag.log 2>&1 \
      && $PY scripts/j5/head/di_subset_score.py --rows $ROWS --results $DI/$tag/results.jsonl --out $DI/$tag/proxy.json > logs/ftdi_${tag}_score.log 2>&1 ) &
  say "di $tag: start"
done
wait $(jobs -p | grep -v "^${SYNC:-none}$") 2>/dev/null
mkdir -p $T/di
for w in ema raw; do
  tag=mix-$w-2o
  [ -f $DI/$tag/proxy.json ] || { tail -n 5 logs/ftdi_$tag.log; fail "di $tag gave no score"; }
  grep -a "reasoning proxy" logs/ftdi_${tag}_score.log | sed "s/^/[mix] di $tag: /"
  for other in base-2o $REF; do
    $PY scripts/j5/head/di_paired_bootstrap.py --rows $ROWS --a $DI/$other/results.jsonl --b $DI/$tag/results.jsonl --n 300 \
        --out $T/di/${tag}__vs__$other.json > /dev/null \
      && $PY -c "import json; d=json.load(open('$T/di/${tag}__vs__$other.json')); print('[mix] paired $tag vs $other: %.2f -> %.2f | difference %+.2f (%+.2f .. %+.2f) | estimate %.1f -> %.1f' % (d['proxy_a'], d['proxy_b'], d['difference'], d['ci95'][0], d['ci95'][1], 7.2+0.82*d['proxy_a'], 7.2+0.82*d['proxy_b']))" \
      || say "paired $tag vs $other FAILED"
  done
done
$PY $H/mixtest_report.py --rows $ROWS --di $DI --ref $REF --new mix-ema-2o --also mix-raw-2o --out $T/mixtest_report.json \
  || fail "the report script failed"

cp $T/mixtest_report.json $T/di/mixtest_report.json

# 5. the upload must be complete before the session is closed; a second pass sends the scores made meanwhile
if [ -n "$SYNC" ]; then
  say "waiting for the upload"
  wait $SYNC
  grep -a "uploaded in\|SYNC F\|FREE" logs/mixsync.log | tail -n 6 | cut -c1-240 | sed 's/^/[mix] sync: /'
  $PY scripts/colab/vm_ckpt_sync.py --run $T --finished --di-prefix mix- $SYNCARGS > logs/mixsync2.log 2>&1
  tail -n 2 logs/mixsync2.log | cut -c1-240 | sed 's/^/[mix] sync: /'
  [ "$(cat logs/mixsync.rc 2>/dev/null)" = "0" ] && grep -aq "SYNC FINAL" logs/mixsync.log && grep -aq "SYNC FINAL" logs/mixsync2.log \
    || say "upload NOT complete (the scores are in $T and $DI)"
fi
say "MIXTEST DONE"
