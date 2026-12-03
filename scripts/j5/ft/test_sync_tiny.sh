#!/bin/bash
# CPU test of the checkpoint sync / restore path with the tiny random model: a run that is carried across three
# "VMs" through a directory standing in for the private repo must end with the same weights as an uninterrupted run.
#   scripts/j5/ft/test_sync_tiny.sh <ref-dir> [work-dir]
#     session 1 (vm1): one window, then the session limit             -> sync uploads states, snapshots, the end
#     session 2 (vm2): restore, continue, a stop request (STOP file)  -> sync again
#     session 3 (vm3): restore, continue to the end
# The sync job runs NEXT TO the trainer in every session, as on the real VM.
set -euo pipefail
REF=$1; W=${2:-$(mktemp -d)}
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; CFG=configs/j5ft/smoke.json
TINY="--tiny-ref-dir $REF --device cpu"; NAME=ft29-main-t
export PYTHONPATH="src:di/kit${PYTHONPATH:+:$PYTHONPATH}"
rm -rf "$W"; mkdir -p "$W/hub/baselines/runs/ft29-s1/base"; echo '{"untrained": true}' > "$W/hub/baselines/runs/ft29-s1/base/report.json"
echo "work dir: $W"

echo "== 0. the uninterrupted run"
$PY $H/train_ft.py --config $CFG --out $W/a $TINY > $W/a.log 2>&1 || { tail -n 20 $W/a.log; exit 1; }
tail -n 1 $W/a.log | sed 's/^/  /'

session() {   # session <vm> <extra trainer args...>: restore, then trainer + sync side by side; waits for both
  local vm=$1; shift
  local run=$W/$vm/runs/$NAME
  mkdir -p $W/$vm/runs
  $PY scripts/colab/vm_ckpt_restore.py --run $run --root $W/$vm --local-hub $W/hub | sed "s/^/  [$vm restore] /"
  $PY scripts/colab/vm_ckpt_sync.py --run $run --local-hub $W/hub --poll 0.2 > $W/$vm-sync.log 2>&1 &
  local sp=$!
  $PY $H/train_ft.py --config $CFG --out $run $TINY "$@" > $W/$vm.log 2>&1 || { tail -n 20 $W/$vm.log; kill $sp; exit 1; }
  tail -n 1 $W/$vm.log | sed "s/^/  [$vm] /"
  wait $sp || { tail -n 20 $W/$vm-sync.log; exit 1; }
  grep "SYNC FINAL" $W/$vm-sync.log | sed "s/^/  [$vm sync] /" || { echo "  FAIL: no final sync in $vm"; tail -n 20 $W/$vm-sync.log; exit 1; }
}

echo "== 1. session 1: one window, then the session limit"
session vm1 --max-windows 1
mkdir -p $W/vm1/runs/di03-ft29/main-t-p025-2o $W/vm1/runs/$NAME/di     # a scored snapshot, as phase_ft.sh maindi leaves it
echo '{"reasoning_proxy": 12.3}' > $W/vm1/runs/di03-ft29/main-t-p025-2o/proxy.json
echo '{"difference": 0.2}' > $W/vm1/runs/$NAME/di/main-t-p025-2o__vs__base-2o.json
$PY scripts/colab/vm_ckpt_sync.py --run $W/vm1/runs/$NAME --local-hub $W/hub --once | sed 's/^/  [vm1 sync, scores] /'

echo "== 2. session 2 on a fresh VM: restore, continue, stop request during its second window"
mkdir -p $W/vm2/runs/$NAME
( while [ ! -f $W/vm2/runs/$NAME/progress.json ]; do sleep 0.1; done; touch $W/vm2/runs/$NAME/STOP ) &
session vm2
grep -q "finished: deadline" $W/vm2.log || { echo "  FAIL: the stop request did not end session 2 with a saved state"; exit 1; }
grep -q "^resumed" $W/vm2.log || { echo "  FAIL: session 2 did not resume"; exit 1; }
[ -f $W/vm2/runs/di03-ft29/main-t-p025-2o/proxy.json ] && [ -f $W/vm2/runs/$NAME/di/main-t-p025-2o__vs__base-2o.json ] \
  && [ -f $W/vm2/runs/ft29-s1/base/report.json ] || { echo "  FAIL: scores or baselines were not restored"; exit 1; }
echo "  stop request honoured; scores and baselines restored"

echo "== 3. session 3 on a fresh VM: restore, continue to the end"
session vm3
grep -q "finished: done" $W/vm3.log || { echo "  FAIL: session 3 did not finish"; exit 1; }

echo "== 4. same weights as the uninterrupted run"
for s in last-raw last-ema p025 p050 p100; do
  cmp -s $W/a/snap/$s/model.safetensors $W/vm3/runs/$NAME/snap/$s/model.safetensors || { echo "  FAIL: $s differs from the uninterrupted run"; exit 1; }
  cmp -s $W/a/snap/$s/model.safetensors $W/hub/$NAME/snap/$s/model.safetensors || { echo "  FAIL: $s on the hub differs"; exit 1; }
  echo "  a == vm3 == hub: $s bit-identical"
done
$PY - "$W" "$NAME" <<'PYEOF'
import json, sys
w, name = sys.argv[1:3]
idx = json.load(open(f"{w}/hub/{name}/sync.json")); rep = json.load(open(f"{w}/vm3/runs/{name}/report.json")); a = json.load(open(f"{w}/a/report.json"))
log = [json.loads(l) for l in open(f"{w}/vm3/runs/{name}/train_log.jsonl")]; loga = [json.loads(l) for l in open(f"{w}/a/train_log.jsonl")]
assert idx["state"]["steps"] == rep["steps"] == a["steps"], (idx["state"]["steps"], rep["steps"], a["steps"])
assert [l["loss"] for l in log] == [l["loss"] for l in loga], "the training log of the carried run differs"
assert idx.get("session_status") == "done" and "main-t-p025-2o" in idx["di"], idx.get("session_status")
print(f"  hub index: state step {idx['state']['steps']}, snapshots {sorted(idx['snaps'])}, scores {sorted(idx['di'])}; training log identical ({len(log)} windows)")
PYEOF
echo "SYNC TEST PASS"
