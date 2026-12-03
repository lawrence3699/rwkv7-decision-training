#!/bin/zsh
# Local keep-alive + watcher for the v4 Colab training (2026-10-26). Every EVERY seconds run jobs.status() on the VM
# via scripts/colab/cx.py: the kernel stays busy (Colab reclaims VMs whose kernel looks idle ~20-25 min after the
# last execution, 09-2026 lessons) and progress lands in logs/colab/ticks_<s>.log (+ last_tick_<s>.txt).
# Exits -- so the Claude session gets a background-task notification -- on: an EVENT line (a job ended), no job
# RUNNING any more (2026-10-28: an EVENT can be lost with a retried cell), session lost (cx rc 2), or 3 failed ticks.     zsh scripts/colab/tick_loop.sh [session] [seconds]
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
S=${1:-v4}; EVERY=${2:-480}
CPY=${COLAB_PY:?set COLAB_PY to the python of the google-colab-cli tool}
mkdir -p logs/colab
fails=0
while true; do
  out=$($CPY scripts/colab/cx.py -s $S --retry 2 --timeout 120 \
        -c "exec(open('/content/jev-v4/scripts/colab/jobs.py').read()); status()" 2>&1); rc=$?
  { echo "=== $(date '+%F %T') rc=$rc"; echo "$out"; } >> logs/colab/ticks_$S.log
  echo "$out" > logs/colab/last_tick_$S.txt
  if [ $rc -eq 2 ]; then echo "SESSION LOST $S $(date '+%F %T')"; echo "$out" | tail -n 3; exit 2; fi
  if [ $rc -ne 0 ]; then
    fails=$((fails + 1))
    if [ $fails -ge 3 ]; then echo "TICK FAILING $S x3 $(date '+%F %T')"; echo "$out" | tail -n 5; exit 3; fi
  else
    fails=0
  fi
  if echo "$out" | grep -q "^EVENT"; then echo "$out" | grep "^EVENT"; echo "$out" | tail -n 25; exit 0; fi
  # 2026-10-28: a retried cell (--retry after "Connection was lost.") can run status() twice, and the EVENT of the
  # first run is lost with its output -> the GPU sat idle 33 min. So also stop as soon as no job is RUNNING.
  if [ $rc -eq 0 ] && ! echo "$out" | grep -q '^\[[^]]*\] RUNNING'; then
    echo "NO JOB RUNNING $S $(date '+%F %T')"; echo "$out" | tail -n 25; exit 0
  fi
  sleep $EVERY
done
