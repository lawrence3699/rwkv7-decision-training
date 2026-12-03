#!/bin/bash
# The reading of ONE progress mark for the AVERAGED weights. The marks are raw-weight snapshots (ft_disnap.sh scores
# them); near the top learning rate the raw weights jitter and read lower than the averaged ones (10% of the B run:
# 20.0 against 22.2). This waits for the mark and its raw score, then for the first saved state at or after the
# mark's step, exports the averaged weights of that state as snap/eNNN (scripts/j5/ft/export_state_ema.py, CPU only)
# and scores them with ft_score_one.sh (the same "borrow the card" handshake, about 16 minutes of held training).
# The result is also appended to logs/disnap.log as "[ema] paired ...", which the supervisor reports as a MARK line
# ("[ema] paired FAILED pNNN: ..." when there is no reading). Report only; nothing here feeds training.
#     jobs.start('ema25', 'bash scripts/colab/ft_mark_ema.sh b p025')
# A mark that already has its reading (brought back from the checkpoint repo on a later VM) is left alone, so the
# job can be started in every session. MAX_LAG_STEPS (0 = no limit): no reading when the saved state is more than
# this many steps past the mark (a later session's state is not "the weights at the mark").
W=${W:-/content/jev-v4}; cd $W || exit 1
TIER=${1:-b}; MARK=$2; R=${RUNS:-runs}; M=$R/ft29-main-$TIER; DI=$R/di03-ft29; PY=${PY:-.venv/bin/python}
POLL=${POLL:-30}; RAW_WAIT=${RAW_WAIT:-5400}; STATE_WAIT=${STATE_WAIT:-7200}
SCORE=${SCORE:-bash scripts/colab/ft_score_one.sh}; OUT=${OUT_LOG:-logs/disnap.log}
[ -n "$MARK" ] || { echo "usage: ft_mark_ema.sh <tier> <pNNN>"; exit 2; }
E=e${MARK#p}; raw=main-$TIER-$MARK-2o; MAX_LAG_STEPS=${MAX_LAG_STEPS:-0}
have=$(ls -d $DI/main-$TIER-$E-s*-2o 2>/dev/null | while read -r d; do [ -f $d/proxy.json ] && basename $d; done | head -n 1)
[ -n "$have" ] && { echo "[ema] $MARK already has its reading ($have): nothing to do"; exit 0; }
fail() { echo "[ema] FAILED $MARK: $1"; echo "[ema] paired FAILED $MARK: $1" >> $OUT; exit 1; }

until [ -f $M/snap/$MARK/ft_manifest.json ]; do
  [ -f $M/report.json ] && { echo "[ema] the session ended before $MARK"; exit 0; }
  sleep $POLL
done
N=$($PY -c "import json; print(json.load(open('$M/snap/$MARK/ft_manifest.json'))['steps'])") || fail "no step count in the manifest"
echo "[ema] $MARK is step $N $(date '+%T'); waiting for its raw score"
t0=$(date +%s)                              # the raw score first: two scorers must not ask for the card at once
until [ -f $DI/$raw/proxy.json ] || [ $(( $(date +%s) - t0 )) -gt $RAW_WAIT ]; do
  [ "$(cat $M/di/.tries-$raw 2>/dev/null || echo 0)" -ge 2 ] && [ ! -f $M/HOLD ] && break      # it failed twice
  sleep $POLL
done
state_step() { $PY -c "import json; print(json.load(open('$M/state/st.json'))['st']['steps'])" 2>/dev/null || echo -1; }
t0=$(date +%s)
until [ "$(state_step)" -ge "$N" ]; do
  [ -f $M/report.json ] && break            # the session ended: its last state is the newest there will be
  [ $(( $(date +%s) - t0 )) -gt $STATE_WAIT ] && fail "no saved state at or after step $N within ${STATE_WAIT}s"
  sleep $POLL
done
if [ "$MAX_LAG_STEPS" -gt 0 ] && [ "$(state_step)" -gt $(( N + MAX_LAG_STEPS )) ]; then
  fail "the saved state (step $(state_step)) is more than $MAX_LAG_STEPS steps past the mark (step $N)"
fi
s=""
for try in 1 2 3; do
  out=$($PY scripts/j5/ft/export_state_ema.py --run $M --tag $E --like $MARK --min-steps $N 2>&1); rc=$?
  echo "$out" | tail -n 2
  [ $rc -eq 0 ] && { s=$(echo "$out" | sed -n 's/^EXPORT DONE .* step \([0-9]*\) progress.*/\1/p' | tail -n 1); break; }
  sleep $POLL
done
[ -n "$s" ] || fail "the averaged weights could not be exported"
if [ "$MAX_LAG_STEPS" -gt 0 ] && [ "$s" -gt $(( N + MAX_LAG_STEPS )) ]; then      # checked on the step that was exported
  rm -rf $M/snap/$E
  fail "the saved state (step $s) is more than $MAX_LAG_STEPS steps past the mark (step $N)"
fi
until [ ! -f $M/HOLD ]; do sleep $POLL; done
echo "[ema] scoring snap/$E (averaged weights, step $s) $(date '+%T')"
$SCORE $TIER $E $E-s$s 2>&1 | tee logs/ema_$MARK.out
line=$(grep -a "^\[extra\] paired " logs/ema_$MARK.out | tail -n 1)
[ -n "$line" ] || fail "scoring gave no result"
echo "[ema] ${line#\[extra\] }" >> $OUT
echo "[ema] done $(date '+%T')"
