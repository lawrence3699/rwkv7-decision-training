#!/bin/zsh
# Local driver of the final step of the second full fine-tune (2026-12-02; DECISIONS of that day): ONE Colab session
# of about three and a half hours that chooses the weights of the finished run runs/ft29-main-v4 and reads the final
# model (scripts/colab/phase_v4_final.sh). Nothing is trained.
#
#   nohup zsh scripts/colab/ft_v4final.zsh > logs/colab/ft_v4final.out 2>&1 &
#
# 80 GB card (A100 high-memory shape, or H100) -> token -> vm_setup_ft.sh (code + evaluation splits, from the private
# corpus repo) -> rebuild of the public suite and its three samples (background) -> the untrained model's answers
# (runs/ft29-v4-pilot-lo, score files only) and the finished run (state, report, the seven snapshots the choice
# needs) from the private checkpoint repo -> VM job `v4final`. A status cell every TICK seconds keeps the VM alive.
# The session is closed when the job says V4FINAL DONE / FAILED, when the job is gone, or MAX_MIN minutes after the
# session started, whatever comes first; the small result files are copied back first. MAX_MIN is shortened when the
# machine's rate would let the session cost more than MAX_CREDITS; the VM job stops its own work 35 minutes earlier
# (END_EPOCH) and writes its report from what is complete.
# Lines that matter go to logs/colab/ft_v4final.log with one of the words
#   BOOTED RUNNING FIN VFDONE LOST ALERT
# Nothing here decides anything about the model: the report goes to the user.
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
export S=${S:-v4f} CELLS=${CELLS:-logs/colab/cells_v4f}
FT_SUP_SOURCE_ONLY=1 source scripts/colab/ft_supervisor.zsh      # its helpers: say cell py start_job wait_log balance stop_session fetch_results
LOG=logs/colab/ft_v4final.log; OUT=${VFOUT:-runs/2026-12-02-ft29-v4-final}
RUN="runs/ft29-main-v4"                                          # fetch_results packs this, the score directories and the logs (no weights)
TICK=${TICK:-240}; MAX_MIN=${MAX_MIN:-330}; FLOOR=${FLOOR:-100}; MAX_CREDITS=${MAX_CREDITS:-60}; ROUNDS=${ROUNDS:-80}
SNAPS=${SNAPS:-best,last-raw,last-ema,p070,p080,p090,p100}; VFENV=${VFENV:-}; VFPUTS=${VFPUTS:-}; VFTAG=${VFTAG:-1}
VFNEED_AC=${VFNEED_AC:-0}
mkdir -p $OUT $CELLS

VFPROBE=$(py vfprobe <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
import os, subprocess
W = '/content/jev-v4'
r = _reg(); j = r.get('v4final')
def tail(p, n, pats=None):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 600000)); ls = f.read().decode(errors='replace').splitlines()
    except FileNotFoundError:
        return []
    ls = [l for l in ls if l.strip() and (pats is None or l.startswith(pats))]
    return ls[-n:]
print('PROBE job=%s' % ('none' if j is None else ('alive' if _alive(j['pid']) else 'ended')))
print('GPU', subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(),
      '| disk free', subprocess.run("df -h /content | awk 'NR==2{print \$4}'", shell=True, capture_output=True, text=True).stdout.strip(),
      '| readers', subprocess.run("pgrep -fc 'finalize_ft.py|eval_ft.py|di_run_shard.py'", shell=True, capture_output=True, text=True).stdout.strip())
for l in tail(W + '/logs/v4final_finalize.log', 2):
    print('NOW', l.strip()[:200])
for l in tail(W + '/logs/s0bsetup.log', 1):
    print('SUITE', l.strip()[:120])
for l in tail(W + '/logs/v4final.log', 220, ('[vf]', '[final]')):
    print('FIN', l.strip()[:420])
EOF
)

finish() {   # finish <word> <text>: results back, session closed, last line
  fetch_results $VFTAG
  stop_session
  say "$1 $2 | balance $(balance)"
}

say "final-step driver start: session $S, limit $MAX_MIN min / $MAX_CREDITS credits, balance $(balance)"
say "power: $(pmset -g batt | head -n 1 | cut -c1-40) | SleepDisabled $(pmset -g | awk '/SleepDisabled/ {print $2}')"
if [ "$VFNEED_AC" = "1" ] && ! pmset -g batt | head -n 1 | grep -q "AC Power"; then
  say "ALERT this Mac runs on battery: not starting (a Mac that sleeps loses the Colab session)"; exit 1
fi
if session_alive; then say "ALERT a session named $S already exists: not starting another one"; exit 1; fi
bal=$(balance)
if [ -z "$bal" ] || [ ${bal%.*} -lt $FLOOR ]; then say "ALERT balance '$bal' is under $FLOOR: not starting"; exit 1; fi

# ---- boot: only an 80 GB card will do (two readers of our own splits and a leaderboard-sample run share it)
say "BOOT: asking for an 80 GB card, A100 (high-memory shape) or H100 (session $S)"
got=0
for i in $(seq 1 $ROUNDS); do
  for spec in "A100 --high-mem" "H100"; do
    colab new -s $S --gpu ${=spec} > $CELLS/new_$S.out 2>&1
    if session_alive; then
      mem=$($CPY scripts/colab/cx.py -s $S --retry 2 --timeout 60 -c "import subprocess; print('GPUMEM', subprocess.run('nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits', shell=True, capture_output=True, text=True).stdout.strip())" 2>&1 | sed -n 's/^GPUMEM \([0-9]*\).*/\1/p' | head -n 1)
      if [ -n "$mem" ] && [ $mem -ge 75000 ]; then got=1; break 2; fi
      say "the card granted for '$spec' has '$mem' MiB: released (the step needs 80 GB)"
      colab stop -s $S > /dev/null 2>&1; sleep 10
      if session_alive; then sleep 20; colab stop -s $S > /dev/null 2>&1; fi
      continue
    fi
    echo "$(date '+%T') $spec: $(grep -o 'Service Unavailable\|Bad Request\|Too Many Requests\|Forbidden\|Unauthorized\|quota[^.]*\|entitlement[^.]*' $CELLS/new_$S.out | head -n 1)" >> $CELLS/new_$S.tries
  done
  [ $(( i % 10 )) -eq 0 ] && say "still waiting for a card (round $i): $(tail -n 4 $CELLS/new_$S.tries | cut -c10- | tr '\n' ';' | cut -c1-200)"
  sleep 60
done
[ $got -eq 1 ] || { say "ALERT no 80 GB card after $ROUNDS rounds"; exit 1; }
T0=$(date +%s)
say "BOOTED $(colab sessions 2>&1 | grep "^\[$S\]") | asked for: $spec | card memory $mem MiB | balance $(balance)"
# The wait for a card can take hours (2026-12-02: none in 80 rounds), so the power is looked at when the card is there:
# on battery with less than VFMIN_BATT percent the session would outlive the battery; the card is given back.
pw=$(pmset -g batt)
if ! echo "$pw" | head -n 1 | grep -q "AC Power"; then
  pct=$(echo "$pw" | grep -o '[0-9]*%' | head -n 1 | tr -d '%')
  if [ -n "$pct" ] && [ $pct -lt ${VFMIN_BATT:-60} ]; then
    say "ALERT a card was granted, but this Mac runs on battery at $pct% (under ${VFMIN_BATT:-60}%): the card is given back, nothing was started"
    stop_session; exit 1
  fi
  say "NOTE this Mac runs on battery ($pct%): the session goes on; a closed lid or an empty battery loses it"
fi
abort() { say "ALERT $1"; finish VFDONE "aborted during the boot"; exit 1; }
tok=0
for k in 1 2 3; do
  out=$($CPY scripts/colab/cx.py -s $S --timeout 40 -f scripts/colab/set_token.py --hf-token 2>&1)
  if echo "$out" | grep -q "HF_TOKEN set in kernel env: True"; then tok=1; break; fi
  say "token try $k failed: interrupting the kernel"
  $CPY scripts/colab/cx.py -s $S --interrupt -c "pass" > /dev/null 2>&1; sleep 5
done
[ $tok -eq 1 ] || abort "the token did not reach the kernel"
cell $(py mkdirs <<'EOF'
import os
for d in ('scripts/colab', 'logs', 'runs'):
    os.makedirs('/content/jev-v4/' + d, exist_ok=True)
print('dirs ok')
EOF
) 60 2 > /dev/null
$CPY scripts/colab/cx.py -s $S --retry 2 --put scripts/colab/vm_setup_j5.sh scripts/colab/vm_setup_ft.sh scripts/colab/jobs.py 2>&1 | grep -c " OK " | read nput
[ "$nput" = "3" ] || abort "the setup files did not reach the VM"
start_job setup 'bash scripts/colab/vm_setup_ft.sh' True || abort "setup did not start"
out=$(wait_log logs/setup.log 'FTSETUP DONE|FAILED' 1800)
echo "$out" | grep -q "FTSETUP DONE" || abort "setup: $(echo $out | tail -n 2 | cut -c1-300)"
say "setup done ($(( ($(date +%s) - T0) / 60 )) min after the session started)"
rate=$(colab usage 2>&1 | sed -n 's/.*Usage rate: \([0-9.]*\).*/\1/p' | head -n 1)
if [ -n "$rate" ] && awk -v r=$rate 'BEGIN { exit !(r > 1) }'; then
  cap=$(awk -v r=$rate -v c=$MAX_CREDITS -v m=$MAX_MIN 'BEGIN { x = int(c / r * 60); print (x < m ? x : m) }')
  say "usage rate $rate credits/hour -> the session is closed after $cap min at the latest (at most $MAX_CREDITS credits)"; MAX_MIN=$cap
else
  say "usage rate not readable ('$rate'): the time limit stays $MAX_MIN min"
fi
END_EPOCH=$(( T0 + (MAX_MIN - 35) * 60 ))
if [ -n "$VFPUTS" ]; then
  want=$(echo $VFPUTS | wc -w | tr -d ' ')
  $CPY scripts/colab/cx.py -s $S --retry 2 --put ${=VFPUTS} 2>&1 | grep -c " OK " | read nput
  [ "$nput" = "$want" ] || abort "the newer files did not reach the VM ($nput of $want)"
  say "newer files written to the VM: $VFPUTS"
fi
start_job s0bsetup 'bash scripts/colab/vm_s0b_setup.sh' True || say "ALERT the suite rebuild did not start (no leaderboard-sample numbers)"
start_job restorex ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run runs/ft29-v4-pilot-lo --no-state" True || abort "the restore of the untrained model's answers did not start"
out=$(wait_log logs/restorex.log 'RESTORE DONE|RESTORE FAILED|Traceback' 900)
echo "$out" | grep -q "RESTORE DONE" || abort "restore of the untrained model's answers: $(echo $out | tail -n 3 | cut -c1-400)"
say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
start_job restore ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run $RUN --with-report --snaps $SNAPS" True || abort "the restore of the run did not start"
out=$(wait_log logs/restore.log 'RESTORE DONE|RESTORE FAILED|Traceback' 2400)
echo "$out" | grep -q "RESTORE DONE ft29-main-v4: state step" || abort "restore of the run: $(echo $out | tail -n 3 | cut -c1-400)"
say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
start_job v4final "${VFENV:+$VFENV }END_EPOCH=$END_EPOCH bash scripts/colab/phase_v4_final.sh" True || abort "the final-step job did not start"
say "RUNNING the final-step job started ($(( ($(date +%s) - T0) / 60 )) min after the session started; its own time limit is $(date -r $END_EPOCH '+%H:%M'))"

# ---- watch
fails=0; n=0; last=$(date +%s)
while true; do
  sleep $TICK
  now=$(date +%s)
  [ $(( now - last )) -gt $(( TICK + 300 )) ] && say "ALERT $(( now - last )) s since the last status cell: this Mac slept or stood still (the Colab session lives only while it is asked)"
  last=$now
  out=$(cell $VFPROBE 120 2); rc=$?
  { echo "=== $(date '+%F %T') rc=$rc"; echo "$out"; } >> logs/colab/ticks_$S.log
  echo "$out" > logs/colab/last_tick_$S.txt
  age=$(( ($(date +%s) - T0) / 60 ))
  if [ $rc -eq 2 ]; then say "LOST the session is gone after $age min | balance $(balance)"; exit 2; fi
  if [ $rc -ne 0 ] || ! echo "$out" | grep -q "^PROBE"; then
    fails=$((fails + 1))
    if [ $fails -ge 3 ] && ! session_alive; then say "LOST the session is not listed any more ($age min) | balance $(balance)"; exit 2; fi
    [ $(( fails % 15 )) -eq 0 ] && say "ALERT $fails status cells in a row failed (the session is still listed)"
    [ $age -gt $MAX_MIN ] && { say "ALERT $age min and no status: closing the session"; finish VFDONE "closed at the time limit without a status"; exit 1; }
    continue
  fi
  fails=0; n=$((n + 1))
  echo "$out" | grep "^FIN " | while read -r l; do
    grep -qxF "$l" $CELLS/seen_$S.txt 2>/dev/null || { echo "$l" >> $CELLS/seen_$S.txt; say "$l"; }
  done
  [ $(( n % 4 )) -eq 1 ] && say "tick ($age min): $(echo "$out" | grep '^GPU' | cut -c1-90) | $(echo "$out" | grep '^NOW' | tail -n 1 | cut -c1-170) | $(echo "$out" | grep '^SUITE' | cut -c1-80)"
  if echo "$out" | grep -q "^FIN .*V4FINAL DONE"; then finish VFDONE "the final step finished after $age min"; exit 0; fi
  if echo "$out" | grep -q "^FIN .*V4FINAL FAILED"; then say "ALERT the final-step job failed"; finish VFDONE "the final step FAILED after $age min"; exit 1; fi
  if echo "$out" | grep "^PROBE" | grep -q "job=ended\|job=none"; then
    say "ALERT the final-step job is gone without a last line: $(echo "$out" | grep '^FIN ' | tail -n 1 | cut -c1-200)"
    finish VFDONE "the final-step job ended without a result after $age min"; exit 1
  fi
  if [ $age -gt $MAX_MIN ]; then say "ALERT $age min: over the time limit, closing the session"; finish VFDONE "closed at the time limit"; exit 1; fi
done
