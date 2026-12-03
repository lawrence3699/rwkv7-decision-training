#!/bin/bash
# Step 2: takes the training grid over from the running phase_s1.sh the moment the training cache is finished
# (phase_s1.sh runs 4 at a time in a fixed order; phase_s1g.sh runs the same 19 runs from a refilling pool, most
# important first, with a deadline), then runs the summary and the two leaderboard-sample runs with phase_s1.sh.
#   jobs.start('s1h', 'PAR=6 DEADLINE_EPOCH=<epoch> bash scripts/colab/s1_handover.sh')
cd /content/jev-v4 || exit 1
L=logs/s1.log
echo "[s1h] waiting for the training cache $(date '+%F %T')"
until grep -aq "cache train: done" $L; do
  if grep -aq "cache train: FAILED\|\[s1\] finished" $L; then echo "[s1h] the training cache failed: nothing taken over"; exit 3; fi
  sleep 2
done
pid=$(.venv/bin/python -c "import json; print(json.load(open('logs/jobs.json'))['s1']['pid'])")
echo "[s1h] training cache done; stopping job s1 (process group $pid) $(date '+%T')"
kill -TERM -- -"$pid" 2>/dev/null
for i in $(seq 1 30); do pgrep -f "phase_s1.sh|train_cached.py" > /dev/null || break; sleep 1; done
pkill -KILL -f "phase_s1.sh|train_cached.py" 2>/dev/null; sleep 1
for d in runs/s1/*/; do [ -d "$d" ] && [ ! -f "$d/report.json" ] && rm -rf "$d"; done     # runs that had just been started
echo "[s1h] s1 stopped; grid starts $(date '+%T')" | tee -a $L
bash scripts/colab/phase_s1g.sh >> $L 2>&1
STEPS="summary di" bash scripts/colab/phase_s1.sh >> $L 2>&1
echo "[s1h] finished rc=$? $(date '+%F %T')"
