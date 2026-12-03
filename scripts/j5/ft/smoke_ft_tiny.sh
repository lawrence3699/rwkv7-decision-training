#!/bin/bash
# CPU flow test of the whole full fine-tuning pipeline with a TINY random RWKV-7 (official modeling code, 4 layers x 64).
# It checks that the pipeline runs and agrees with itself; it says nothing about the real model.
# The smoke config turns torch's deterministic algorithms on: without them the embedding's gradient is summed in a
# thread-dependent order and two runs differ in the last bits (measured 2026-11-27: 1e-5 on the embedding).
#
#   scripts/j5/ft/smoke_ft_tiny.sh <ref-dir> [work-dir]
#     ref-dir   a directory that contains the package rwkv7_ref/ (modeling_rwkv7.py, configuration_rwkv7.py of the
#               official model repo, plus an empty __init__.py)
#
# Steps: unit test -> training run -> kill -9 at the first saved state, resume -> stop at a window limit, resume
# -> the three runs end with bit-identical weights -> evaluation of the untrained and the trained model through the
# serving path -> finalize (choice, temperatures, orders, training weights vs export) -> gate table -> Decision
# Index engine on the final directory -> the step-1 profile script.
# Another recipe: CFG (config), MARKS (the progress snapshots it must leave), AVG (snapshots averaged into one more
# candidate), LAYOUT (the layout the UNTRAINED model is evaluated in; a trained export carries its own). The v4 recipe:
#   CFG=configs/j5ft/smoke_v4.json MARKS="p070 p080 p090 p100" AVG=p070,p080,p090,p100 LAYOUT=auto scripts/j5/ft/smoke_ft_tiny.sh <ref>
set -euo pipefail
REF=$1; W=${2:-$(mktemp -d)}
PY=${PY:-.venv/bin/python}; H=scripts/j5/ft; CFG=${CFG:-configs/j5ft/smoke.json}
MARKS=${MARKS:-p050 p100}; AVG=${AVG:-p050,p100}; LAYOUT=${LAYOUT:-}; M1=${MARKS%% *}
TINY="--tiny-ref-dir $REF --device cpu"
export PYTHONPATH="src:di/kit${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$W"; echo "work dir: $W"

echo "== 1. unit test"
$PY $H/test_ft_tiny.py --ref-dir "$REF" | tail -n 9

echo "== 2. training run"
$PY $H/train_ft.py --config $CFG --out $W/a $TINY > $W/a.log 2>&1 || { tail -n 20 $W/a.log; exit 1; }
grep -c '"window"' $W/a.log | sed 's/^/  windows logged: /'; tail -n 1 $W/a.log | sed 's/^/  /'
$PY - "$W/a" $MARKS <<'PYEOF'
import json, sys
log = [json.loads(l) for l in open(sys.argv[1] + "/train_log.jsonl")]
rep = json.load(open(sys.argv[1] + "/report.json"))
print(f"  loss {log[0]['loss']} -> {log[-1]['loss']} over {rep['steps']} steps; snapshots {rep['snapshots']}; best {rep['best']['which']} at {rep['best']['at']}")
print(f"  learning rate per window: {[round(l['lr'], 6) for l in log]}")
assert log[-1]["loss"] < log[0]["loss"] and rep["status"] == "done" and {"best", "last-raw", "last-ema", *sys.argv[2:]} <= set(rep["snapshots"])
PYEOF

echo "== 3. kill -9 at the first saved state, then resume"
$PY $H/train_ft.py --config $CFG --out $W/b $TINY > $W/b-killed.log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null && [ ! -f $W/b/state/st.json ]; do sleep 0.2; done
if kill -9 $pid 2>/dev/null; then wait $pid 2>/dev/null || true; echo "  killed at the first saved state"; else echo "  WARNING: finished before it could be killed"; fi
$PY $H/train_ft.py --config $CFG --out $W/b $TINY > $W/b.log 2>&1 || { tail -n 20 $W/b.log; exit 1; }
grep -q "^resumed" $W/b.log && echo "  resumed from the saved state" || echo "  WARNING: the second run did not report a resume"

echo "== 4. stop at a window limit (the deadline path), then continue"
$PY $H/train_ft.py --config $CFG --out $W/c $TINY --max-windows 2 > $W/c1.log 2>&1 || { tail -n 20 $W/c1.log; exit 1; }
grep -q "finished: deadline" $W/c1.log && echo "  first session ended with status deadline" || { tail -n 5 $W/c1.log; exit 1; }
$PY $H/train_ft.py --config $CFG --out $W/c $TINY > $W/c2.log 2>&1 || { tail -n 20 $W/c2.log; exit 1; }

echo "== 5. the three runs end with the same weights"
for r in b c; do for s in last-raw last-ema $M1; do
  cmp -s $W/a/snap/$s/model.safetensors $W/$r/snap/$s/model.safetensors || { echo "  FAIL: $s of run $r differs from the uninterrupted run"; exit 1; }
  echo "  a == $r: $s bit-identical"
done; done

echo "== 6. evaluation through the serving path: untrained and trained"
SETS="--sets dev:150,sel:60,gate:60,cal:80 --reversed sel,gate --max-pre-tokens 16000 --max-ans-tokens 8000"
$PY $H/eval_ft.py $TINY $SETS ${LAYOUT:+--layout $LAYOUT} --out $W/eval/base | tail -n 6
$PY $H/eval_ft.py $TINY $SETS --model $W/a/snap/last-raw --out $W/eval/tuned | tail -n 6

echo "== 7. finalize"
$PY $H/finalize_ft.py $TINY --run $W/a --out $W/a/final --average $AVG --parity 80 --dev-every 150 --sel-every 60 --cal-every 80 \
    --max-pre-tokens 16000 --max-ans-tokens 8000 | tail -n 9
$PY - "$W/a/final" <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1] + "/finalize.json")); r = json.load(open(sys.argv[1] + "/jev_readout.json"))
assert f["parity"]["pass"] and f["parity"]["mean_abs_prob_diff"] < 1e-6, f["parity"]
assert r["orders"] in ("given", "given,reverse") and set(r["temperature"]) == {"choice", "noul", "score"}
print(f"  candidates {sorted(f['candidates'])} -> {f['chosen']}; training weights vs export exact; readout file ok")
PYEOF

echo "== 8. gate table (flow only: a random tiny model fails the checks, and there are no leaderboard files here)"
$PY $H/gate_ft.py --base $W/eval/base --new $W/eval/tuned --stage pilot --out $W/gate.json | sed 's/^/  /'

echo "== 9. Decision Index engine on the final directory"
$PY - "$W/a/final" "$REF" <<'PYEOF'
import sys
from decision_index.engines.base import validate
from j5ft.di_engine import FtEngine
d, ref = sys.argv[1:3]
state = "Invoice 4471 was approved on day 3 by team gamma."
qs = {"approved": {"type": "noul", "instructions": "Was invoice 4471 approved?"},
      "team": {"type": "choice", "instructions": "Which team approved it?", "criteria": {"alpha": None, "beta": None, "gamma": None}}}
for label, opt in (("readout file", {"readout": d + "/jev_readout.json"}), ("no readout, two orders", {"orders": "given,reverse"})):
    eng = FtEngine(model=d, device="cpu", tiny_ref_dir=ref, **opt)
    resp, raw = eng(state=state, questions=qs)
    validate(qs, resp)
    p = eng.provenance
    assert p["backbone_trained"] is True and p["output_block"] is None and p["fine_tune"]["weights_sha256"] and resp["model"] == "jev-next-rwkv7-ft"
    print(f"  engine [{label}]: ok | orders {p['orders']} | layout {p['layout']} cue {p['cue']} rule {p['opt_rule']} | trained {p['backbone_trained']}")
    eng.close()
PYEOF

echo "== 10. step-1 profile script (flow only)"
$PY $H/profile_ft.py $TINY --optim adamw --micro 2048 --long 3000 --parity 40 --batches 2 --flat-at 2048 --max-tokens 6000 \
    --out $W/profile.json | cut -c1-260 | tail -n 9
echo "SMOKE PASS ($W)"
