#!/bin/zsh
# The user's rule for the B run (2026-11-28 00:35): train on to 25%; if the reading of the AVERAGED weights at 25%
# is under 25 points, pause first and talk. Waits for that reading in the supervisor's log (the MARK line that
# scripts/colab/ft_mark_ema.sh produces on the VM) and decides once:
#   7.2 + 0.82 x proxy < 25.0  ->  logs/colab/ft_PAUSE: the supervisor stops the trainer at the next window with a
#                                  saved state, uploads it, closes the session and reports PAUSED
#   otherwise                  ->  nothing, training goes on
# No reading (export or scoring failed) -> no pause, only the line in the log.
# Log: logs/colab/ft_rule25.log, one "RULE25 PAUSE | CONTINUE | NO READING | SUPERVISOR NOT RUNNING" line at the end.
#   nohup zsh scripts/colab/ft_rule25.zsh > /dev/null 2>&1 &
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
L=${SUPLOG:-logs/colab/ft_sup.log}; O=${RULELOG:-logs/colab/ft_rule25.log}; PAUSEFILE=${PAUSEFILE:-logs/colab/ft_PAUSE}
LINE=${LINE:-25.0}; TAG=${TAG:-e025}; TIER=${TIER:-b}; S=${S:-ft}; POLL=${POLL:-60}
CPY=${COLAB_PY:?set COLAB_PY to the python of the google-colab-cli tool}
say() { echo "$(date '+%F %T') $*" >> $O; }
say "waiting for the averaged-weights reading $TAG (pause under $LINE)"
while true; do
  l=$(grep -E " MARK \[ema\] paired (FAILED p${TAG#e}:|main-$TIER-$TAG-s[0-9]+-2o vs base-2o: )" $L 2>/dev/null | tail -n 1)
  [ -n "$l" ] && break
  if [ -z "$NOSUP" ] && ! pgrep -f "ft_supervisor.zsh" > /dev/null; then say "RULE25 SUPERVISOR NOT RUNNING: no decision"; exit 3; fi
  sleep $POLL
done
p=$(echo "$l" | sed -n 's/.* vs base-2o: [0-9.]* -> \([0-9.]*\) |.*/\1/p')
if [ -z "$p" ]; then say "RULE25 NO READING: ${l[1,220]}"; exit 4; fi
est=$(awk -v p=$p 'BEGIN { printf "%.3f", 7.2 + 0.82 * p }')
if ! awk -v e=$est -v t=$LINE 'BEGIN { exit !(e < t) }'; then
  say "RULE25 CONTINUE estimate $est (proxy $p) is not under $LINE: training goes on"; exit 0
fi
touch $PAUSEFILE
say "estimate $est (proxy $p) is under $LINE: pause file written"
if [ -z "$NOSUP" ]; then              # the supervisor asks the trainer once; if that cell was lost, ask again here
  n0=$(wc -l < $L | tr -d ' '); t0=$(date +%s)
  until sed -n "$((n0 + 1)),\$p" $L | grep -q "stop requested on the VM: pause file\| PAUSED "; do
    if [ $(( $(date +%s) - t0 )) -gt 900 ]; then
      $CPY scripts/colab/cx.py -s $S --retry 2 --timeout 60 -c "open('/content/jev-v4/runs/ft29-main-$TIER/STOP', 'w').write('stop\n'); print('STOP written')" 2>&1 | grep -q "STOP written" \
        && say "the supervisor did not confirm within 15 min: STOP written on the VM directly" || say "ALERT the STOP file could not be written either"
      break
    fi
    sleep 30
  done
fi
say "RULE25 PAUSE estimate $est (proxy $p) is under $LINE: pause requested"
