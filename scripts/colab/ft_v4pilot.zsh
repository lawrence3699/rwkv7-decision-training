#!/bin/zsh
# Local driver of the v4 trial run (2026-11-29; DECISIONS of that day): ONE Colab session of about ten hours, two
# learning rates one after the other (3.5e-6, then 1e-5; same requests, same order), then both scored on the same rows.
#
#   nohup zsh scripts/colab/ft_v4pilot.zsh > logs/colab/ft_v4pilot.out 2>&1 &
#
# 80 GB card (A100 high-memory shape, or H100) -> token -> vm_setup_ft.sh (code + evaluation splits + ft-corpus-v4,
# from the private corpus repo) -> rebuild of the public suite and its three samples (background) -> the first run's
# score files from the private checkpoint repo (no state) -> VM job `v4pilot` (scripts/colab/phase_v4.sh: per arm the
# untouched model reads 13.4% of the new corpus, then everything is scored and the agreed checks are printed). A status
# cell every TICK seconds keeps the VM alive. The session is closed when the job says V4PILOT DONE / FAILED, when the
# job is gone, or MAX_MIN minutes after the session started, whatever comes first; the small result files are copied
# back first. MAX_MIN is shortened when the machine's rate would let the session cost more than MAX_CREDITS.
# Lines that matter go to logs/colab/ft_v4pilot.log with one of the words
#   BOOTED RUNNING V4 V4DONE LOST ALERT
# Nothing here decides anything about the model: the report goes to the user. The first run (B) is only read.
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
export S=${S:-v4}
FT_SUP_SOURCE_ONLY=1 source scripts/colab/ft_supervisor.zsh      # its helpers: say cell py start_job wait_log balance stop_session fetch_results
LOG=logs/colab/ft_v4pilot.log; OUT=${V4OUT:-runs/2026-11-29-ft29-v4-pilot}
RUN="runs/ft29-v4-pilot runs/ft29-v4-pilot-lo runs/ft29-v4-pilot-hi"     # fetch_results packs these (no weights)
TICK=${TICK:-240}; MAX_MIN=${MAX_MIN:-680}; PILOT_MINUTES=${PILOT_MINUTES:-290}; FLOOR=${FLOOR:-300}
MAX_CREDITS=${MAX_CREDITS:-125}; ROUNDS=${ROUNDS:-80}
# The second session (2026-11-30; the first one lost its VM when this Mac slept with its lid closed, on battery):
#   S=v4q V4TAG=2 V4OUT=runs/2026-11-30-ft29-v4-pilot-s2 MAX_CREDITS=75 V4NEED_AC=1 V4RESTORE_LO=1 \
#   V4PUTS="scripts/colab/phase_v4b.sh scripts/colab/phase_v4c.sh scripts/colab/vm_ckpt_restore.py" \
#   V4JOB="PILOT_MINUTES=315 bash scripts/colab/phase_v4c.sh" nohup zsh scripts/colab/ft_v4pilot.zsh ...
# V4PUTS: files newer than the code in the corpus repo, written to the VM after the setup. V4RESTORE_LO=1: arm lo
# (trained in the first session) is brought back from the checkpoint repo to be scored. V4NEED_AC=1: no start on battery.
V4TAG=${V4TAG:-1}; V4JOB=${V4JOB:-"PILOT_MINUTES=$PILOT_MINUTES bash scripts/colab/phase_v4.sh"}; V4PUTS=${V4PUTS:-}
V4RESTORE_LO=${V4RESTORE_LO:-0}; V4NEED_AC=${V4NEED_AC:-0}
mkdir -p $OUT

MIXPROBE=$(py v4probe <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
import glob, json, os, subprocess
W = '/content/jev-v4'
runs = sorted(glob.glob(W + '/runs/ft29-v4-pilot-*/train_log.jsonl'), key=os.path.getmtime)
M = os.path.dirname(runs[-1]) if runs else W + '/runs/ft29-v4-pilot-lo'        # the arm that trained last
arm = M.rsplit('-', 1)[-1]
r = _reg(); j = r.get('v4pilot')
def tail(p, n, pat=None):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 400000)); ls = f.read().decode(errors='replace').splitlines()
    except FileNotFoundError:
        return []
    ls = [l for l in ls if l.strip() and (pat is None or pat in l)]
    return ls[-n:]
rep = []
for d in sorted(glob.glob(W + '/runs/ft29-v4-pilot-*')):
    try:
        rep.append(d.rsplit('-', 1)[-1] + ':' + str(json.load(open(d + '/report.json')).get('status')))
    except Exception:
        rep.append(d.rsplit('-', 1)[-1] + ':running')
print('PROBE mix=%s report=%s' % ('none' if j is None else ('alive' if _alive(j['pid']) else 'ended'), ','.join(rep) or 'none'))
print('GPU', subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(),
      '| disk free', subprocess.run("df -h /content | awk 'NR==2{print \$4}'", shell=True, capture_output=True, text=True).stdout.strip())
for l in tail(M + '/train_log.jsonl', 1):
    try:
        d = json.loads(l)
        print('TRAIN arm %s window %s/%s step %s tokens %.1fM tok/s %s loss %.4f acc %.3f mass %.3f lr %.2e peak %s GB oom %s skipped %s bad %s' % (
              arm, d['window'] + 1, d['of'], d['steps'], d['tokens'] / 1e6, d['tokens_per_second'], d['loss'], d['parts'].get('acc', 0), d['parts'].get('mass', 0),
              d['lr'], d['peak_gpu_gb'], d['oom_events'], d['skipped_oom'], d['bad_steps']))
    except Exception as e:
        print('TRAIN unreadable', repr(e)[:80])
for l in tail(W + '/logs/v4pilot.log', 80, '[v4]'):
    print('MIX', l.strip()[:300])
for p in sorted(glob.glob(W + '/logs/v4sync_*.log')):
    for l in tail(p, 1):
        print('SYNC', os.path.basename(p)[7:-4], l.strip()[:200])
EOF
)

finish() {   # finish <word> <text>: results back, session closed, last line
  fetch_results $V4TAG
  stop_session
  say "$1 $2 | balance $(balance)"
}

say "v4 trial driver start: session $S, limit $MAX_MIN min, balance $(balance)"
say "power: $(pmset -g batt | head -n 1 | cut -c1-40) | SleepDisabled $(pmset -g | awk '/SleepDisabled/ {print $2}')"
if [ "$V4NEED_AC" = "1" ] && ! pmset -g batt | head -n 1 | grep -q "AC Power"; then
  say "ALERT this Mac runs on battery: not starting (a Mac that sleeps loses the Colab session)"; exit 1
fi
if [ -n "$ADOPT" ]; then   # ADOPT=1 T0=<epoch of the session's start>: go on with a session that is already there (boot loop skipped)
  session_alive || { say "ALERT ADOPT: no session named $S"; exit 1; }
  T0=${T0:-$(date +%s)}
  say "ADOPT: going on with the session that is there: $(colab sessions 2>&1 | grep "^\[$S\]")"
else
if session_alive; then say "ALERT a session named $S already exists: not starting another one"; exit 1; fi
bal=$(balance)
if [ -z "$bal" ] || [ ${bal%.*} -lt $FLOOR ]; then say "ALERT balance '$bal' is under $FLOOR: not starting"; exit 1; fi

# ---- boot (as the supervisor's, with the first run's score files only and the trial job)
# Only an 80 GB card will do. The A100 of the standard shape has 40 GB (granted once, 2026-11-28 20:15, and released);
# the high-memory H100 is refused for this account ("quota or entitlement"). Whatever is granted is checked.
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
fi
abort() { say "ALERT $1"; finish V4DONE "aborted during the boot"; exit 1; }
# The token cell asks with getpass(); when the reply does not arrive (2026-11-28 21:43, right after the boot) the
# kernel stays on the prompt and every later cell waits behind it: interrupt, then try again.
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
if [ -n "$V4PUTS" ]; then
  want=$(echo $V4PUTS | wc -w | tr -d ' ')
  $CPY scripts/colab/cx.py -s $S --retry 2 --put ${=V4PUTS} 2>&1 | grep -c " OK " | read nput
  [ "$nput" = "$want" ] || abort "the newer files did not reach the VM ($nput of $want)"
  say "newer files written to the VM: $V4PUTS"
fi
start_job s0bsetup 'bash scripts/colab/vm_s0b_setup.sh' True
start_job restore ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run runs/ft29-main-b --no-state" True || abort "restore did not start"
out=$(wait_log logs/restore.log 'RESTORE DONE|RESTORE FAILED|Traceback' 900)
echo "$out" | grep -q "RESTORE DONE" || abort "restore: $(echo $out | tail -n 3 | cut -c1-400)"
say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
if [ "$V4RESTORE_LO" = "1" ]; then
  start_job restorelo ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run runs/ft29-v4-pilot-lo --scoring --snaps last-ema,last-raw" True || abort "the restore of arm lo did not start"
  out=$(wait_log logs/restorelo.log 'RESTORE DONE|RESTORE FAILED|Traceback' 1500)
  echo "$out" | grep -q "RESTORE DONE ft29-v4-pilot-lo" || abort "restore of arm lo: $(echo $out | tail -n 3 | cut -c1-400)"
  say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
fi
start_job v4pilot "$V4JOB" True || abort "the trial job did not start"
say "RUNNING the trial job started ($(( ($(date +%s) - T0) / 60 )) min after the session started)"

# ---- watch
fails=0; n=0; last=$(date +%s)
while true; do
  sleep $TICK
  now=$(date +%s)
  [ $(( now - last )) -gt $(( TICK + 300 )) ] && say "ALERT $(( now - last )) s since the last status cell: this Mac slept or stood still (the Colab session lives only while it is asked)"
  last=$now
  out=$(cell $MIXPROBE 120 2); rc=$?
  { echo "=== $(date '+%F %T') rc=$rc"; echo "$out"; } >> logs/colab/ticks_$S.log
  echo "$out" > logs/colab/last_tick_$S.txt
  age=$(( ($(date +%s) - T0) / 60 ))
  if [ $rc -eq 2 ]; then say "LOST the session is gone after $age min | balance $(balance)"; exit 2; fi
  if [ $rc -ne 0 ] || ! echo "$out" | grep -q "^PROBE"; then
    fails=$((fails + 1))
    if [ $fails -ge 3 ] && ! session_alive; then say "LOST the session is not listed any more ($age min) | balance $(balance)"; exit 2; fi
    [ $(( fails % 15 )) -eq 0 ] && say "ALERT $fails status cells in a row failed (the session is still listed)"
    [ $age -gt $MAX_MIN ] && { say "ALERT $age min and no status: closing the session"; finish V4DONE "closed at the time limit without a status"; exit 1; }
    continue
  fi
  fails=0; n=$((n + 1))
  echo "$out" | grep "^MIX " | while read -r l; do
    grep -qxF "$l" $CELLS/seen_$S.txt 2>/dev/null || { echo "$l" >> $CELLS/seen_$S.txt; say "$l"; }
  done
  [ $(( n % 5 )) -eq 1 ] && say "tick ($age min): $(echo "$out" | grep '^TRAIN' | cut -c1-190) | $(echo "$out" | grep '^GPU' | cut -c1-60) | $(echo "$out" | grep '^SYNC' | cut -c1-110 | tr '\n' ';')"
  if echo "$out" | grep -q "^MIX .*V4PILOT DONE"; then finish V4DONE "the trial finished after $age min"; exit 0; fi
  if echo "$out" | grep -q "^MIX .*V4PILOT FAILED"; then say "ALERT the trial job failed"; finish V4DONE "the trial FAILED after $age min"; exit 1; fi
  if echo "$out" | grep "^PROBE" | grep -q "mix=ended\|mix=none"; then
    say "ALERT the trial job is gone without a last line: $(echo "$out" | grep '^MIX ' | tail -n 1 | cut -c1-200)"
    finish V4DONE "the trial job ended without a result after $age min"; exit 1
  fi
  if [ $age -gt $MAX_MIN ]; then say "ALERT $age min: over the time limit, closing the session"; finish V4DONE "closed at the time limit"; exit 1; fi
done
