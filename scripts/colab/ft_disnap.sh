#!/bin/bash
# While the main run trains: score every new progress snapshot (snap/pNNN) on the rebuilt Decision Index reasoning
# sample, two option orders, and pair it with the untrained model (report only; nothing here feeds training).
# The trainer's cached memory fills the card, so the scorer BORROWS it: it writes <run>/HOLD, the trainer finishes its
# window, frees its cache and waits (<run>/HOLDING), the snapshot is scored (about 15 minutes), HOLD is removed and
# training goes on. A snapshot that fails twice is left alone (training is not held a third time for it).
# Ends after the trainer's session is over.
# MARKS (optional, e.g. "p025 p050 p100"): only these progress snapshots are scored; the others cost no held training.
# BASE_TAG is passed on to phase_ft.sh (the untrained run of the pairs).
#     jobs.start('disnap', 'bash scripts/colab/ft_disnap.sh b')
W=${W:-/content/jev-v4}; cd $W || exit 1
TIER=${1:-b}; R=${RUNS:-runs}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29
ROWS=${ROWS:-di/work/j5-reasoning10-n200.jsonl.gz}; HOLD_WAIT=${HOLD_WAIT:-1800}; POLL=${POLL:-60}; MARKS=${MARKS:-}
export MARKS
trap 'rm -f $M/HOLD' EXIT
sleep ${START_DELAY:-30}                    # the main job removes the previous session's report first
until [ -f $ROWS ] && { [ -n "${NO_SUITE_LOG:-}" ] || grep -aq "S0BSETUP DONE" logs/s0bsetup.log 2>/dev/null; }; do
  grep -aq "S0BSETUP FAILED" logs/s0bsetup.log 2>/dev/null && { echo "[disnap] suite rebuild FAILED"; exit 3; }
  [ -f $M/report.json ] && { echo "[disnap] the session ended before the suite was ready"; exit 0; }
  sleep 20
done
echo "[disnap] suite ready $(date '+%T')"
todo() {   # the snapshots without a score that have not failed twice
  local d t
  for d in $M/snap/p[0-9][0-9][0-9]; do
    [ -f $d/ft_manifest.json ] || continue
    if [ -n "$MARKS" ]; then case " $MARKS " in *" $(basename $d) "*) ;; *) continue;; esac; fi
    t=main-$TIER-$(basename $d)-2o
    [ -f $DI/$t/proxy.json ] && continue
    [ "$(cat $M/di/.tries-$t 2>/dev/null || echo 0)" -ge 2 ] && continue
    echo $t
  done
}
while true; do
  over=0; [ -f $M/report.json ] && over=1   # looked at BEFORE scoring: a snapshot written just before the end is still scored
  new=$(todo)
  if [ -n "$new" ]; then
    if [ $over = 0 ]; then
      touch $M/HOLD; t0=$(date +%s)
      echo "[disnap] $(echo $new | tr '\n' ' '): asking the trainer for the card $(date '+%T')"
      until [ -f $M/HOLDING ] || [ -f $M/report.json ] || [ $(( $(date +%s) - t0 )) -gt $HOLD_WAIT ]; do sleep 2; done
      [ -f $M/HOLDING ] && echo "[disnap] the trainer is holding after $(( $(date +%s) - t0 ))s" || echo "[disnap] no answer from the trainer after $(( $(date +%s) - t0 ))s: scoring anyway"
    fi
    mkdir -p $M/di
    for t in $new; do echo $(( $(cat $M/di/.tries-$t 2>/dev/null || echo 0) + 1 )) > $M/di/.tries-$t; done
    TIER=$TIER PAR=${PAR:-1} STEPS=maindi bash scripts/colab/phase_ft.sh 2>&1 | grep -av "already done\|finished with 0 failure"
    rm -f $M/HOLD
    echo "[disnap] card returned $(date '+%T')"
  fi
  [ $over = 1 ] && break
  sleep $POLL
done
echo "[disnap] finished $(date '+%T')"
