#!/bin/bash
# The second session of the v4 trial (2026-11-30; DECISIONS of that day, 04:05). The first session lost its VM while
# arm hi trained (the laptop that keeps the Colab session alive slept): arm lo was complete in the checkpoint repo,
# nothing of arm hi was, and nothing had been scored. This runs on a fresh VM, with arm lo brought back by
#   vm_ckpt_restore.py --run runs/ft29-v4-pilot-lo --scoring --snaps last-ema,last-raw
#   0. our own splits for the untrained model and arm lo, on the free card (the rebuilt public suite is not needed for
#      them; it takes about 50 minutes to make). Checks 4 and 5 of arm lo are printed early ("EARLY" lines), and the
#      restored weights and the scoring program are seen working before five hours of training. Bounded in time.
#      Of our own files only held-out half 2 is read, once (SETS=gate:1 REVSETS=): that is all check 4 reads. The
#      default sets took 60-70 minutes for one model (2026-11-27); the session has about 100 minutes for ALL scoring.
#      Left out for that reason, none of them read by a check: long materials (look L1), the mirrored option order
#      (look L2), the raw weights (RAW=0), the same-skill probe (PROBE=0). They can be read later from the checkpoint repo.
#   1. arm hi trains from the untouched base (the same config as in the first session); every state it saves goes to
#      the checkpoint repo while it trains.
#   2. everything is scored and the report is written for both arms: phase_v4b.sh as a NEW process. When
#      logs/v4_score_script names a file, that file is run in its place: a repair made while arm hi trains needs no
#      restart of this job (never write over a script that is running).
# The last line "V4PILOT DONE / FAILED" comes from step 2 and makes the driver close the session.
#   jobs.start('v4pilot', 'PILOT_MINUTES=315 bash scripts/colab/phase_v4c.sh', token=True)
# Env as phase_v4b.sh (they are passed on), and OWN_LIMIT: seconds step 0 may take.
set -uo pipefail
W=${W:-/content/jev-v4}; cd "$W" || exit 1
PY=${PY:-.venv/bin/python}; R=${RUNS:-runs}; PB=$R/ft29-v4-pilot
LO=${LO:-configs/j5ft/v4_pilot.json}; HI=${HI:-configs/j5ft/v4_pilot_lr1e5.json}
OWN_LIMIT=${OWN_LIMIT:-2700}; GATES=${GATES:-configs/j5ft/v4_pilot_gates.json}
export SETS=${SETS:-gate:1} REVSETS=${REVSETS-} RAW=${RAW:-0} PROBE=${PROBE:-0} PAR=${PAR:-8}
V4B=scripts/colab/phase_v4b.sh
mkdir -p logs
say() { echo "[v4] $* $(date '+%T')"; }
LIMIT=""; command -v timeout > /dev/null 2>&1 && LIMIT="timeout $OWN_LIMIT"

say "SESSION 2 of the trial: arm lo was trained on 2026-11-29 and is read from the checkpoint repo; arm hi is trained again from the start"
[ -f $PB-lo/report.json ] && grep -q '"status": "done"' $PB-lo/report.json || { say "V4PILOT FAILED arm lo is not here as a finished run ($PB-lo)"; exit 1; }

# 0 ---- our own splits
say "STEP 0: our own splits for the untrained model and arm lo (at most $((OWN_LIMIT / 60)) min)"
ARMS="lo=$LO" PLANNED_ARMS="lo hi" NO_TRAIN=1 ONLY=own UPLOAD=0 LASTWORD=V4STEP0 $LIMIT bash $V4B
rc=$?
if [ $rc -ne 0 ]; then
  say "STEP 0 ended with rc $rc: what is left of it is stopped; the splits are read again in step 2"
  pkill -TERM -f "scripts/j5/ft/eval_ft.py" 2> /dev/null; sleep 5; pkill -KILL -f "scripts/j5/ft/eval_ft.py" 2> /dev/null
fi
PYTHONPATH=scripts/j5/ft $PY - $PB $GATES <<'PYEOF' || say "EARLY: no early reading (a report of step 0 is missing)"
import json, sys
from v4_pilot_report import macro_acc
pb, G = sys.argv[1], json.load(open(sys.argv[2]))
b = json.load(open(pb + "/eval/base-auto/report.json")); n = json.load(open(pb + "-lo/eval/ema/report.json"))
g0, g1 = macro_acc(b, "gate"), macro_acc(n, "gate")
gain = 100 * (g1 - g0)
print(f"[v4] EARLY arm lo, check 4 (unseen public-dataset tasks, held-out half 2, accuracy over tasks): {100 * g0:.1f} -> {100 * g1:.1f} "
      f"({gain:+.1f}); needed >= +{G['gate_min_gain_points']} points -> {'ok' if gain >= G['gate_min_gain_points'] else 'FAIL'}")
l0, l1 = macro_acc(b, "long", "raw"), macro_acc(n, "long", "raw")
if l0 is not None and l1 is not None:
    print(f"[v4] EARLY arm lo, look L1 (long materials, accuracy over tasks): {100 * l0:.1f} -> {100 * l1:.1f} ({100 * (l1 - l0):+.1f}); wanted: not below the untrained model")
oa = (n["splits"].get("gate") or {}).get("order_agreement_two_options")
if oa:
    print(f"[v4] EARLY arm lo, look L2 (two-option questions, same answer in both orders, n {oa['n']:,}): {oa['agreement']:.3f}; wanted >= {G['min_order_agreement']}")
rep = json.load(open(pb + "-lo/report.json")); log = [json.loads(l) for l in open(pb + "-lo/train_log.jsonl")]; c = rep["counters"]
hours = G["main_tokens"] / max(1.0, rep["tokens_per_hour"])
credits = hours * G["credits_per_hour"] * G["main_overhead_factor"] + G["main_overhead_credits"]
healthy = rep["status"] == "done" and not c["bad_steps"] and not c.get("nonfinite_batches", 0) and log[-1]["loss"] < log[0]["loss"]
print(f"[v4] EARLY arm lo, check 5 (training health and cost of the full run): status {rep['status']}, bad steps {c['bad_steps']}, "
      f"out-of-memory skips {c['skipped_oom']}, loss {log[0]['loss']:.3f} -> {log[-1]['loss']:.3f}, {rep['tokens_per_hour'] / 1e6:.2f}M tokens/hour "
      f"-> full run {hours:.1f} h, about {credits:.0f} credits; needed <= {G['max_main_credits']} -> {'ok' if healthy and credits <= G['max_main_credits'] else 'FAIL'}")
print("[v4] EARLY: checks 1 and 3 of arm lo need the rebuilt public suite; they come with the report, after arm hi")
PYEOF

# 1 ---- arm hi
say "STEP 1: arm hi trains (its state goes to the checkpoint repo while it trains)"
ARMS="lo=$LO hi=$HI" LIVESYNC=1 TRAIN_ONLY=1 LASTWORD=V4STEP1 bash $V4B
say "STEP 1 ended with rc $?"

# 2 ---- the scores and the report (a new process; see the head of this file)
SCORE=$(head -n 1 logs/v4_score_script 2> /dev/null | tr -d '[:space:]')
[ -n "$SCORE" ] && [ -f "$SCORE" ] || SCORE=$V4B
say "STEP 2: scores and report ($SCORE)"
ARMS="lo=$LO hi=$HI" NO_TRAIN=1 exec bash "$SCORE"
