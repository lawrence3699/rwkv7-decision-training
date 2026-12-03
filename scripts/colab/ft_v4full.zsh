#!/bin/zsh
# Local driver of the complete public Decision Index run of the final model (2026-12-02; DECISIONS of that day): ONE
# Colab session of about ten hours on an 80 GB card (scripts/colab/phase_v4_full.sh). Nothing is trained, nothing is
# chosen, nothing is published: the run's result files go to the PRIVATE checkpoint repo and the small ones come back.
#
#   nohup zsh scripts/colab/ft_v4full.zsh > logs/colab/ft_v4full.out 2>&1 &
#
# 80 GB card -> token -> vm_setup_ft.sh (code, from the private corpus repo) -> rebuild of the public suite on the VM
# (background, tried again when a source does not answer) -> the final directory (snap/final) from the private
# checkpoint repo -> VM job `v4full`. A status cell every TICK seconds keeps the VM alive.
# The session is closed when the job says V4FULL DONE / PARTIAL / FAILED, when the job is gone, or MAX_MIN minutes
# after the session started, whatever comes first. MAX_MIN is shortened so that the session cannot take the balance
# under KEEP credits; the VM job stops its own work 15 minutes earlier (END_EPOCH) and uploads what it has.
# A session that is lost or ends PARTIAL loses nothing but the time since the last upload (every 30 minutes): starting
# this driver again continues the run on a new VM (the parts come back from the repo).
# Lines that matter go to logs/colab/ft_v4full.log with one of the words
#   BOOTED RUNNING FULL VUDONE LOST ALERT
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
export S=${S:-v4u} CELLS=${CELLS:-logs/colab/cells_v4u}
FT_SUP_SOURCE_ONLY=1 source scripts/colab/ft_supervisor.zsh      # its helpers: say cell py start_job wait_log balance stop_session
LOG=logs/colab/ft_v4full.log; OUT=${VUOUT:-runs/2026-12-02-ft29-v4-full}
RUN="runs/ft29-main-v4"
TICK=${TICK:-240}; MAX_MIN=${MAX_MIN:-780}; FLOOR=${FLOOR:-100}; KEEP=${KEEP:-65}; ROUNDS=${ROUNDS:-600}
VUENV=${VUENV:-}; VUPUTS=${VUPUTS:-}; VUNEED_AC=${VUNEED_AC:-0}
mkdir -p $OUT $CELLS
VUTAG=$(( $(ls -d $OUT/session-*.tgz 2>/dev/null | wc -l) + 1 ))

VUPROBE=$(py vuprobe <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
import os, subprocess
W = '/content/jev-v4'
r = _reg(); j = r.get('v4full')
def tail(p, n, pats=None):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 600000)); ls = f.read().decode(errors='replace').splitlines()
    except FileNotFoundError:
        return []
    starts = [i for i, l in enumerate(ls) if l.startswith('=== start')]
    if starts:
        ls = ls[starts[-1]:]                 # this start of the job only
    ls = [l for l in ls if l.strip() and (pats is None or l.startswith(pats))]
    return ls[-n:]
print('PROBE job=%s' % ('none' if j is None else ('alive' if _alive(j['pid']) else 'ended')))
print('GPU', subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(),
      '| per part MiB', subprocess.run("nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | tr '\\\\n' ' '", shell=True, capture_output=True, text=True).stdout.strip(),
      '| disk free', subprocess.run("df -h /content | awk 'NR==2{print \$4}'", shell=True, capture_output=True, text=True).stdout.strip(),
      '| readers', subprocess.run("pgrep -fc 'di_run_shard.py'", shell=True, capture_output=True, text=True).stdout.strip(),
      '| answers', subprocess.run("cat " + W + "/runs/di03-ft29/full-v4-final/shard-*/results.jsonl 2>/dev/null | wc -l", shell=True, capture_output=True, text=True).stdout.strip())
for l in tail(W + '/logs/s0bsetup.log', 1):
    print('SUITE', l.strip()[:120])
for l in tail(W + '/logs/v4full.log', 260, ('[vfu]',)):
    print('FULL', l.strip()[:420])
EOF
)

fetch_small() {   # the small result files of this session (no weights, no suite rows, not the result lines: those are in the repo)
  cell $(py packu <<EOF
import subprocess
cmd = r"""cd /content/jev-v4 && { find $RUN/di runs/di03-ft29/full-v4-final logs -type f \( -name '*.json' -o -name '*.log' -o -name '*.rc' -o -name '*.txt' -o -name 'budget' \) ! -name 'results.jsonl' -size -20M; } | tar czf /content/v4full_small.tgz -T - && ls -la /content/v4full_small.tgz"""
print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout[-300:])
EOF
) 300 1 > /dev/null 2>&1
  .venv/bin/python scripts/colab/cx_get.py -s $S /content/v4full_small.tgz $OUT/session-$VUTAG.tgz 2>&1 | tail -n 1 | grep -q GET_OK \
    && say "small result files copied back: $OUT/session-$VUTAG.tgz" || say "small result files NOT copied back (session-$VUTAG); the private repo has the results"
}
finish() {   # finish <word> <text>: results back, session closed, last line
  fetch_small
  stop_session
  say "$1 $2 | balance $(balance)"
}

# ADOPT=1 ADOPT_T0=<epoch of the session's start> MAX_MIN=<minutes>: take over a session whose driver is gone (or whose
# time limit has to change): no boot, no setup, the VM job is left as it is; only the watch below.
ADOPT=${ADOPT:-0}; RESUMES=0
say "full-run driver start: session $S, limit $MAX_MIN min, keeps $KEEP credits, balance $(balance)${ADOPT:+ | adopt=$ADOPT}"
say "power: $(pmset -g batt | head -n 1 | cut -c1-40) | SleepDisabled $(pmset -g | awk '/SleepDisabled/ {print $2}')"
if [ "$VUNEED_AC" = "1" ] && ! pmset -g batt | head -n 1 | grep -q "AC Power"; then
  say "ALERT this Mac runs on battery: not starting (a Mac that sleeps loses the Colab session)"; exit 1
fi
if [ "$ADOPT" = "1" ]; then
  session_alive || { say "ALERT adopt: there is no session $S"; exit 1; }
  T0=${ADOPT_T0:?}                 # epoch of the start of the session
  say "ADOPT the session $S (started $(date -r $T0 '+%m-%d %H:%M:%S')): it is closed after $MAX_MIN min at the latest ($(date -r $(( T0 + MAX_MIN * 60 )) '+%m-%d %H:%M')); a VM job that stops at its own time limit is started again on the same VM"
else
if session_alive; then say "ALERT a session named $S already exists: not starting another one"; exit 1; fi
bal=$(balance)
if [ -z "$bal" ] || [ ${bal%.*} -lt $FLOOR ]; then say "ALERT balance '$bal' is under $FLOOR: not starting"; exit 1; fi
MAX_CREDITS=$(( ${bal%.*} - KEEP ))

# ---- boot: only an 80 GB card will do (five parts of the run share it)
say "BOOT: asking for an 80 GB card, A100 (high-memory shape) or H100 (session $S)"
got=0
for i in $(seq 1 $ROUNDS); do
  for spec in "A100 --high-mem" "H100"; do
    colab new -s $S --gpu ${=spec} > $CELLS/new_$S.out 2>&1
    if session_alive; then
      mem=$($CPY scripts/colab/cx.py -s $S --retry 2 --timeout 60 -c "import subprocess; print('GPUMEM', subprocess.run('nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits', shell=True, capture_output=True, text=True).stdout.strip())" 2>&1 | sed -n 's/^GPUMEM \([0-9]*\).*/\1/p' | head -n 1)
      if [ -n "$mem" ] && [ $mem -ge 75000 ]; then got=1; break 2; fi
      say "the card granted for '$spec' has '$mem' MiB: released (the run needs 80 GB)"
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
pw=$(pmset -g batt)
if ! echo "$pw" | head -n 1 | grep -q "AC Power"; then
  pct=$(echo "$pw" | grep -o '[0-9]*%' | head -n 1 | tr -d '%')
  if [ -n "$pct" ] && [ $pct -lt ${VUMIN_BATT:-80} ]; then
    say "ALERT a card was granted, but this Mac runs on battery at $pct% (under ${VUMIN_BATT:-80}%): the card is given back, nothing was started"
    stop_session; exit 1
  fi
  say "NOTE this Mac runs on battery ($pct%): the session goes on; a closed lid or an empty battery loses it"
fi
abort() { say "ALERT $1"; finish VUDONE "aborted during the boot"; exit 1; }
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
  say "usage rate $rate credits/hour -> the session is closed after $cap min at the latest (at most $MAX_CREDITS credits, so that $KEEP stay)"; MAX_MIN=$cap
else
  say "usage rate not readable ('$rate'): the time limit stays $MAX_MIN min"
fi
END_EPOCH=$(( T0 + (MAX_MIN - 15) * 60 ))
if [ -n "$VUPUTS" ]; then
  want=$(echo $VUPUTS | wc -w | tr -d ' ')
  $CPY scripts/colab/cx.py -s $S --retry 2 --put ${=VUPUTS} 2>&1 | grep -c " OK " | read nput
  [ "$nput" = "$want" ] || abort "the newer files did not reach the VM ($nput of $want)"
  say "newer files written to the VM: $VUPUTS"
fi
start_job s0bsetup 'for i in 1 2 3 4 5 6; do bash scripts/colab/vm_s0b_setup.sh && break; echo "[s0bsetup] try $i failed: again in 90 s"; sleep 90; done' True || abort "the suite rebuild did not start"
start_job restore ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run $RUN --scoring --snaps final" True || abort "the restore of the final directory did not start"
out=$(wait_log logs/restore.log 'RESTORE DONE|RESTORE FAILED|Traceback' 1500)
echo "$out" | grep -q "RESTORE DONE ft29-main-v4: .*snapshots \['final'\]" || abort "restore of the final directory: $(echo $out | tail -n 3 | cut -c1-400)"
say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
start_job v4full "${VUENV:+$VUENV }END_EPOCH=$END_EPOCH bash scripts/colab/phase_v4_full.sh" True || abort "the full-run job did not start"
say "RUNNING the full-run job started ($(( ($(date +%s) - T0) / 60 )) min after the session started; its own time limit is $(date -r $END_EPOCH '+%m-%d %H:%M'))"
fi   # not ADOPT

# ---- watch
fails=0; n=0; last=$(date +%s)
while true; do
  sleep $TICK
  now=$(date +%s)
  [ $(( now - last )) -gt $(( TICK + 300 )) ] && say "ALERT $(( now - last )) s since the last status cell: this Mac slept or stood still (the Colab session lives only while it is asked)"
  last=$now
  out=$(cell $VUPROBE 120 2); rc=$?
  { echo "=== $(date '+%F %T') rc=$rc"; echo "$out"; } >> logs/colab/ticks_$S.log
  echo "$out" > logs/colab/last_tick_$S.txt
  age=$(( ($(date +%s) - T0) / 60 ))
  if [ $rc -eq 2 ]; then say "LOST the session is gone after $age min (the answers up to the last upload are in the private repo; start the driver again to go on) | balance $(balance)"; exit 2; fi
  if [ $rc -ne 0 ] || ! echo "$out" | grep -q "^PROBE"; then
    fails=$((fails + 1))
    if [ $fails -ge 3 ] && ! session_alive; then say "LOST the session is not listed any more ($age min; start the driver again to go on) | balance $(balance)"; exit 2; fi
    [ $(( fails % 15 )) -eq 0 ] && say "ALERT $fails status cells in a row failed (the session is still listed)"
    [ $age -gt $MAX_MIN ] && { say "ALERT $age min and no status: closing the session"; finish VUDONE "closed at the time limit without a status"; exit 1; }
    continue
  fi
  fails=0; n=$((n + 1))
  echo "$out" | grep "^FULL " | while read -r l; do
    grep -qxF "$l" $CELLS/seen_$S.txt 2>/dev/null || { echo "$l" >> $CELLS/seen_$S.txt; say "$l"; }
  done
  [ $(( n % 4 )) -eq 1 ] && say "tick ($age min): $(echo "$out" | grep '^GPU' | cut -c1-230) | $(echo "$out" | grep '^SUITE' | cut -c1-80)"
  if echo "$out" | grep -q "^FULL .*V4FULL DONE"; then finish VUDONE "the full public run finished after $age min"; exit 0; fi
  if echo "$out" | grep -q "^FULL .*V4FULL PARTIAL"; then
    if [ $RESUMES -lt ${MAX_RESUMES:-2} ] && [ $age -lt $(( MAX_MIN - 30 )) ]; then
      RESUMES=$((RESUMES + 1)); END_EPOCH=$(( T0 + (MAX_MIN - 15) * 60 ))
      say "the VM job stopped at its own time limit with the run not complete ($age min): started again on the same VM (no rebuild; time $RESUMES), new limit $(date -r $END_EPOCH '+%m-%d %H:%M')"
      start_job v4full "${VUENV:+$VUENV }END_EPOCH=$END_EPOCH bash scripts/colab/phase_v4_full.sh" True && continue
      say "ALERT the VM job could not be started again"
    fi
    say "ALERT the run is not complete: $(echo "$out" | grep 'V4FULL PARTIAL' | tail -n 1 | cut -c1-200)"; finish VUDONE "the session ended with a PARTIAL run after $age min (start the driver again to go on)"; exit 3
  fi
  if echo "$out" | grep -q "^FULL .*V4FULL FAILED"; then say "ALERT the full-run job failed"; finish VUDONE "the full run FAILED after $age min"; exit 1; fi
  if echo "$out" | grep "^PROBE" | grep -q "job=ended\|job=none"; then
    say "ALERT the full-run job is gone without a last line: $(echo "$out" | grep '^FULL ' | tail -n 1 | cut -c1-200)"
    finish VUDONE "the full-run job ended without a result after $age min"; exit 1
  fi
  if [ $age -gt $MAX_MIN ]; then say "ALERT $age min: over the time limit, closing the session"; finish VUDONE "closed at the time limit"; exit 1; fi
done
