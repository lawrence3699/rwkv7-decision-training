#!/bin/zsh
# Local driver of the full fine-tune's main run (tier B: about 60 hours = three Colab sessions). 2026-11-27.
#
#   nohup zsh scripts/colab/ft_supervisor.zsh > logs/colab/ft_sup.out 2>&1 &
#
# One session: get an A100 -> token -> vm_setup_ft.sh -> rebuild the public suite (background) -> restore the run from
# the private checkpoint repo -> start three VM jobs: main (train_ft.py, ends itself after MAIN_MINUTES with a saved
# state), sync (vm_ckpt_sync.py: every new state and snapshot goes to the Hub), disnap (ft_disnap.sh: scores progress
# snapshots). Then a status cell every TICK seconds: it keeps the VM alive and is how this script sees what happened.
#   main ended, report "deadline"  -> wait for the sync's final upload -> stop the session -> next session
#   main ended, report "done"      -> wait for sync and disnap -> copy the results back -> stop -> DONE
#   main ended without a report    -> one restart on the same VM; a second crash: copy the logs back, stop, ALERT
#   session lost (reclaimed)       -> next session from the Hub's state (at most MAX_LOST times)
#   balance under FLOOR, or the file logs/colab/ft_PAUSE exists -> ask the trainer to stop (STOP file), then PAUSED
# Every line that matters goes to logs/colab/ft_sup.log with one of the words
#   BOOTED RUNNING EVAL MARK ROLLOVER LOST PAUSED DONE ALERT
# (scripts/colab/ft_watch.zsh waits for them). Nothing here decides anything about the model: marks and evaluations
# are reported, the run goes on.
#
# The second full fine-tune (2026-11-30, the user's go-ahead of that day; DECISIONS) runs with the same script:
#   S=v4m TIER=v4 SUPLOG=logs/colab/ft_sup_v4.log CELLS=logs/colab/cells_v4m OUT=runs/2026-11-30-ft29-main-v4 \
#   PAUSEFILE=logs/colab/ft_PAUSE_v4 FLOOR=150 MAIN_STEPS="v4corpus main" MAIN_ENV="CFG_MAIN=configs/j5ft/v4_main.json" \
#   SIDE_ENV="BASE_TAG=v4p-base-auto-2o" MARKS="p025 p050 p100" EMA_MARKS="p025 p050 p100" MAX_LAG_STEPS=120 \
#   EXTRA_RESTORE=runs/ft29-v4-pilot-lo REGRESS_ACC=0.05 EST_FLOOR=16.9 nohup zsh scripts/colab/ft_supervisor.zsh ...
#   MAIN_STEPS / MAIN_ENV   the steps of phase_ft.sh the main job runs, and environment in front of it
#   SIDE_ENV                environment in front of the scorers (ft_disnap.sh, ft_mark_ema.sh)
#   MARKS                   the progress snapshots ft_disnap.sh scores (empty: all of them)
#   EMA_MARKS               the marks whose AVERAGED weights are read too (ft_mark_ema.sh, one VM job per mark)
#   EXTRA_RESTORE           runs whose score files are brought back with --no-state (the untrained run of the pairs)
#   PUTS                    local files written to the VM after the setup (newer than the code in the corpus repo)
#   REGRESS_ACC, EST_FLOOR  the two stop rules that read the model's numbers (0 = off, as in the first run): the
#                           averaged weights' held-out accuracy of an in-training evaluation more than REGRESS_ACC
#                           under the best one so far; a mark's averaged-weights estimate under EST_FLOOR. Either
#                           one ends the run like the budget floor does: stop request, state saved, PAUSED.
#   PAUSEFILE               the file that asks for a pause (the first run's logs/colab/ft_PAUSE is still there)
#   NEED_AC=1               no start while this Mac runs on battery
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
TIER=${TIER:-b}; S=${S:-ft}; RUN=${RUN:-runs/ft29-main-$TIER}
CPY=${COLAB_PY:?set COLAB_PY to the python of the google-colab-cli tool}
LOG=${SUPLOG:-logs/colab/ft_sup.log}; CELLS=${CELLS:-logs/colab/cells}; OUT=${OUT:-runs/2026-11-27-ft29-main-$TIER}
TICK=${TICK:-240}; MAIN_MINUTES=${MAIN_MINUTES:-1335}; MAX_AGE_MIN=${MAX_AGE_MIN:-1416}
FLOOR=${FLOOR:-180}; MAX_LOST=${MAX_LOST:-4}; MAX_SESSIONS=${MAX_SESSIONS:-7}
PAUSEFILE=${PAUSEFILE:-logs/colab/ft_PAUSE}; MAIN_STEPS=${MAIN_STEPS:-main}; MAIN_ENV=${MAIN_ENV:-}; SIDE_ENV=${SIDE_ENV:-}
MARKS=${MARKS:-}; EMA_MARKS=${EMA_MARKS:-}; MAX_LAG_STEPS=${MAX_LAG_STEPS:-0}; EXTRA_RESTORE=${EXTRA_RESTORE:-}; PUTS=${PUTS:-}
REGRESS_ACC=${REGRESS_ACC:-0}; EST_FLOOR=${EST_FLOOR:-0}; NEED_AC=${NEED_AC:-0}; ROUNDS=${ROUNDS:-80}
mkdir -p logs/colab $CELLS $OUT
NOISE="jupyter_kernel_client\|__del__\|self.stop\|~~~\|_manager\|AttributeError: 'KernelClient'\|SyntaxWarning\|new version\|colab update\|silence this"

say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }

# run a cell given as a file; prints its output; returns cx.py's exit code (2 = the session is gone)
cell() {   # cell <file> [timeout] [retries]
  local out rc
  out=$($CPY scripts/colab/cx.py -s $S --retry ${3:-2} --timeout ${2:-120} -f $1 2>&1); rc=$?
  echo "$out" | grep -v "$NOISE"
  return $rc
}

py() {     # py <name> <<'EOF' ... : write a cell file from stdin, print its path
  local f=$CELLS/$1.py; cat > $f; echo $f
}

session_alive() { colab sessions 2>&1 | grep -q "^\[$S\]"; }

balance() { colab usage 2>&1 | sed -n 's/.*Current balance: \([0-9.]*\).*/\1/p' | head -n 1; }

stop_session() {
  colab stop -s $S 2>&1 | grep -v "$NOISE" | tail -n 2
  sleep 5
  if session_alive; then sleep 20; colab stop -s $S > /dev/null 2>&1; fi
  say "session stopped | balance $(balance) | $(colab usage 2>&1 | grep -i 'usage rate')"
}

start_job() {   # start_job <name> <command> <True|False>   (a start cell often loses its connection although the job runs)
  local name=$1 cmd=$2 tok=$3 f g out
  f=$(py start_$name <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
start('$name', r'''$cmd''', token=$tok)
EOF
)
  g=$(py check_$name <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
r = _reg(); j = r.get('$name')
print('JOBSTATE', '$name', 'missing' if j is None else ('alive' if _alive(j['pid']) else 'ended'), '' if j is None else int(_time.time() - j['started']))
EOF
)
  cell $f 60 0 > /dev/null 2>&1
  sleep 4
  out=$(cell $g 60 3 | grep JOBSTATE)
  if echo "$out" | grep -q "missing" || [ -z "$out" ]; then
    say "start $name: not registered, starting again"
    cell $f 60 0 > /dev/null 2>&1; sleep 4
    out=$(cell $g 60 3 | grep JOBSTATE)
  fi
  say "job $out"
  echo "$out" | grep -q "alive\|ended"
}

wait_log() {    # wait_log <remote log> <regex> <timeout seconds>: 0 = matched (lines printed), 1 = timeout, 2 = session gone
  local f g out rc t0=$(date +%s)
  f=$(py waitlog <<EOF
import re, os
p = '/content/jev-v4/$1'
t = open(p, errors='replace').read() if os.path.exists(p) else ''
t = t[t.rfind('=== start'):] if '=== start' in t else t
m = [l for l in t.splitlines() if re.search(r'''$2''', l)]
print('MATCH' if m else 'WAIT'); print('\n'.join(l[:300] for l in m[-4:]))
EOF
)
  while true; do
    out=$(cell $f 60 2); rc=$?
    [ $rc -eq 2 ] && return 2
    if echo "$out" | grep -q "^MATCH"; then echo "$out" | grep -v "^MATCH"; return 0; fi
    [ $(( $(date +%s) - t0 )) -gt $3 ] && return 1
    sleep 20
  done
}

start_main() {   # start_main <minutes>: the trainer's job (it continues a saved state when there is one)
  start_job main "${MAIN_ENV:+$MAIN_ENV }TIER=$TIER MAIN_MINUTES=$1 STEPS=\"$MAIN_STEPS\" bash scripts/colab/phase_ft.sh" False
}
start_side() {   # start_side <probe line>: the jobs next to the trainer, each one only when it is not alive
  local probe=$1 m
  echo "$probe" | grep -q "sync=alive" || start_job sync ".venv/bin/python scripts/colab/vm_ckpt_sync.py --run $RUN" True || say "ALERT sync did not start"
  echo "$probe" | grep -q "disnap=alive" || start_job disnap "${SIDE_ENV:+$SIDE_ENV }${MARKS:+MARKS=\"$MARKS\" }bash scripts/colab/ft_disnap.sh $TIER" False || say "ALERT disnap did not start"
  if ! echo "$probe" | grep -q "ema=alive"; then          # (a mark that has its reading ends its job at once)
    for m in ${=EMA_MARKS}; do
      start_job ema${m#p} "${SIDE_ENV:+$SIDE_ENV }MAX_LAG_STEPS=$MAX_LAG_STEPS bash scripts/colab/ft_mark_ema.sh $TIER $m" False || say "ALERT the averaged-weights reading of $m did not start"
    done
  fi
}

boot() {
  # Only an 80 GB card will do (training keeps 76 GB). The A100 of the standard shape has 40 GB (granted once,
  # 2026-11-28 20:15); the high-memory H100 is refused for this account. Whatever is granted is checked.
  say "BOOT: asking for an 80 GB card, A100 (high-memory shape) or H100 (session $S)"
  local i spec mem got=0 out tok=0 k want nput r
  for i in $(seq 1 $ROUNDS); do
    for spec in "A100 --high-mem" "H100"; do
      colab new -s $S --gpu ${=spec} > $CELLS/new.out 2>&1
      if session_alive; then
        mem=$($CPY scripts/colab/cx.py -s $S --retry 2 --timeout 60 -c "import subprocess; print('GPUMEM', subprocess.run('nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits', shell=True, capture_output=True, text=True).stdout.strip())" 2>&1 | sed -n 's/^GPUMEM \([0-9]*\).*/\1/p' | head -n 1)
        if [ -n "$mem" ] && [ $mem -ge 75000 ]; then got=1; break 2; fi
        say "the card granted for '$spec' has '$mem' MiB: released (the run needs 80 GB)"
        colab stop -s $S > /dev/null 2>&1; sleep 10
        if session_alive; then sleep 20; colab stop -s $S > /dev/null 2>&1; fi
        continue
      fi
      echo "$(date '+%T') $spec: $(grep -o 'Service Unavailable\|Bad Request\|Too Many Requests\|Forbidden\|Unauthorized\|quota[^.]*\|entitlement[^.]*' $CELLS/new.out | head -n 1)" >> $CELLS/new.tries
    done
    [ $(( i % 10 )) -eq 0 ] && say "still waiting for a card (round $i): $(tail -n 4 $CELLS/new.tries 2>/dev/null | cut -c10- | tr '\n' ';' | cut -c1-200)"
    sleep 60
  done
  [ $got -eq 1 ] || { say "ALERT no 80 GB card after $ROUNDS rounds"; return 1; }
  T0=$(date +%s); echo $T0 > $CELLS/t0.txt
  say "BOOTED $(colab sessions 2>&1 | grep "^\[$S\]") | asked for: $spec | card memory $mem MiB | balance $(balance)"
  # The token cell asks with getpass(); when the reply does not arrive (2026-11-28 21:43, right after a boot) the
  # kernel stays on the prompt and every later cell waits behind it: interrupt, then try again.
  for k in 1 2 3; do
    out=$($CPY scripts/colab/cx.py -s $S --timeout 40 -f scripts/colab/set_token.py --hf-token 2>&1)
    if echo "$out" | grep -q "HF_TOKEN set in kernel env: True"; then tok=1; break; fi
    say "token try $k failed: interrupting the kernel"
    $CPY scripts/colab/cx.py -s $S --interrupt -c "pass" > /dev/null 2>&1; sleep 5
  done
  [ $tok -eq 1 ] || { say "ALERT the token did not reach the kernel"; return 1; }
  cell $(py mkdirs <<'EOF'
import os
for d in ('scripts/colab', 'logs', 'runs'):
    os.makedirs('/content/jev-v4/' + d, exist_ok=True)
print('dirs ok')
EOF
) 60 2 > /dev/null
  $CPY scripts/colab/cx.py -s $S --retry 2 --put scripts/colab/vm_setup_j5.sh scripts/colab/vm_setup_ft.sh scripts/colab/jobs.py 2>&1 | grep -c " OK " | read nput
  [ "$nput" = "3" ] || { say "ALERT the setup files did not reach the VM"; return 1; }
  start_job setup 'bash scripts/colab/vm_setup_ft.sh' True || { say "ALERT setup did not start"; return 1; }
  out=$(wait_log logs/setup.log 'FTSETUP DONE|FAILED' 1800);
  echo "$out" | grep -q "FTSETUP DONE" || { say "ALERT setup: $(echo $out | tail -n 2 | cut -c1-300)"; return 1; }
  say "setup done ($(( ($(date +%s) - T0) / 60 )) min after the session started) | $(colab usage 2>&1 | grep -i 'usage rate')"
  if [ -n "$PUTS" ]; then
    want=$(echo $PUTS | wc -w | tr -d ' ')
    $CPY scripts/colab/cx.py -s $S --retry 2 --put ${=PUTS} 2>&1 | grep -c " OK " | read nput
    [ "$nput" = "$want" ] || { say "ALERT the newer files did not reach the VM ($nput of $want)"; return 1; }
    say "newer files written to the VM: $PUTS"
  fi
  start_job s0bsetup 'bash scripts/colab/vm_s0b_setup.sh' True
  k=0
  for r in ${=EXTRA_RESTORE}; do          # score files of earlier runs (no state): the untrained run of the pairs
    k=$((k + 1))
    start_job restorex$k ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run $r --no-state" True || { say "ALERT the restore of $r did not start"; return 1; }
    out=$(wait_log logs/restorex$k.log 'RESTORE DONE|RESTORE FAILED|Traceback' 900)
    echo "$out" | grep -q "RESTORE DONE" || { say "ALERT restore of $r: $(echo $out | tail -n 3 | cut -c1-400)"; return 1; }
    say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
  done
  start_job restore ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run $RUN" True || { say "ALERT restore did not start"; return 1; }
  out=$(wait_log logs/restore.log 'RESTORE DONE|RESTORE FAILED|Traceback' 3000)
  echo "$out" | grep -q "RESTORE DONE" || { say "ALERT restore: $(echo $out | tail -n 3 | cut -c1-400)"; return 1; }
  say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
  start_main $MAIN_MINUTES || { say "ALERT main did not start"; return 1; }
  start_side "none"
  say "RUNNING session $NSESS: main + sync + disnap${EMA_MARKS:+ + the averaged-weights readings ($EMA_MARKS)} started ($(( ($(date +%s) - T0) / 60 )) min after the session started)"
  return 0
}

PROBE=$(py probe <<EOF
exec(open('/content/jev-v4/scripts/colab/jobs.py').read())
import json, os, subprocess
W = '/content/jev-v4'; M = W + '/$RUN'
r = _reg()
def js(n):
    j = r.get(n)
    return 'none' if j is None else ('alive' if _alive(j['pid']) else 'ended')
def rd(p):
    try:
        return json.load(open(p))
    except Exception:
        return None
rep = rd(M + '/report.json'); st = rd(M + '/state/st.json'); pr = rd(M + '/progress.json')
em = [js(n) for n in r if n.startswith('ema')]
ema = 'none' if not em else ('alive' if 'alive' in em else 'ended')
rc = open(W + '/logs/main.rc').read().strip() if os.path.exists(W + '/logs/main.rc') else '-'
def tail(p, n, pat=None):
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 400000)); ls = f.read().decode(errors='replace').splitlines()
    except FileNotFoundError:
        return []
    ls = [l for l in ls if l.strip() and (pat is None or pat in l)]
    return ls[-n:]
nf = int(any('NONFINITE' in l for l in tail(W + '/logs/ft_main_$TIER.log', 6)))      # the trainer stopped itself: bad steps in a row
print('PROBE main=%s rc=%s report=%s sync=%s disnap=%s ema=%s s0b=%s nf=%s step=%s saved=%s' % (js('main'), rc, (rep or {}).get('status', 'none'), js('sync'),
      js('disnap'), ema, js('s0bsetup'), nf, (pr or {}).get('step'), (st or {}).get('st', {}).get('steps')))
print('GPU', subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip(),
      '| disk free', subprocess.run("df -h /content | awk 'NR==2{print \$4}'", shell=True, capture_output=True, text=True).stdout.strip())
for l in tail(M + '/train_log.jsonl', 1):
    try:
        d = json.loads(l)
        print('TRAIN progress %.4f step %s tokens %.1fM tok/s %s loss %.4f acc %.3f mass %.3f lr %.2e peak %s GB oom %s skipped %s bad %s' % (
              d['progress'], d['steps'], d['tokens'] / 1e6, d['tokens_per_second'], d['loss'], d['parts'].get('acc', 0), d['parts'].get('mass', 0),
              d['lr'], d['peak_gpu_gb'], d['oom_events'], d['skipped_oom'], d['bad_steps']))
    except Exception as e:
        print('TRAIN unreadable', repr(e)[:80])
for l in tail(W + '/logs/ft_main_$TIER.log', 40, '  eval '):
    print('EVAL', l.strip()[:260])
for l in tail(W + '/logs/disnap.log', 40, '] paired '):
    print('MARK', l.strip()[:260])
for l in tail(W + '/logs/sync.log', 2):
    print('SYNC', l.strip()[:230])
for l in tail(W + '/logs/main.log', 2):
    print('MAIN', l.strip()[:230])
EOF
)

request_stop() {   # ask the trainer to end at the next window with a saved state; 0 = the VM confirmed
  cell $(py stopreq <<EOF
import os
os.makedirs('/content/jev-v4/$RUN', exist_ok=True); open('/content/jev-v4/$RUN/STOP', 'w').write('stop\n'); print('STOP written')
EOF
) 60 2 | grep -q "STOP written" && say "stop requested on the VM: $1"
}

guard() {   # the stop rules that read the model's numbers, from this run's lines in $LOG (all sessions); 0 = stop, GUARD_WHY says why
  local best last est
  if [ "$REGRESS_ACC" != "0" ]; then
    best=$(grep -a " EVAL .*\[ema\]" $LOG 2>/dev/null | sed -n 's/.*held-out acc \([0-9.]*\).*/\1/p' | sort -n | tail -n 1)
    last=$(grep -a " EVAL .*\[ema\]" $LOG 2>/dev/null | tail -n 1 | sed -n 's/.*held-out acc \([0-9.]*\).*/\1/p')
    if [ -n "$best" ] && [ -n "$last" ] && awk -v b=$best -v l=$last -v d=$REGRESS_ACC 'BEGIN { exit !(l < b - d) }'; then
      GUARD_WHY="the averaged weights' held-out accuracy is $last, more than $REGRESS_ACC under the best evaluation so far ($best)"; return 0
    fi
  fi
  if [ "$EST_FLOOR" != "0" ]; then
    est=$(grep -a " MARK \[ema\] paired main-" $LOG 2>/dev/null | tail -n 1 | sed -n 's/.*| estimate [0-9.]* -> \([0-9.]*\).*/\1/p')
    if [ -n "$est" ] && awk -v e=$est -v f=$EST_FLOOR 'BEGIN { exit !(e < f) }'; then
      GUARD_WHY="the averaged weights' estimate at the last mark is $est, under $EST_FLOOR (the untrained model)"; return 0
    fi
  fi
  return 1
}

fetch_results() {   # the small result files of this session (no weights), best effort
  local tag=$1
  cell $(py pack <<EOF
import subprocess
cmd = r"""cd /content/jev-v4 && find $RUN runs/di03-ft29 logs -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.log' -o -name '*.rc' -o -name '*.txt' \) ! -path '*/state/*' ! -path '*/state.tmp/*' ! -path '*/.sync/*' ! -path '*/snap/*' -size -30M | tar czf /content/ft_main_results.tgz -T - && ls -la /content/ft_main_results.tgz"""
print(subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout[-300:])
EOF
) 300 1 > /dev/null 2>&1
  .venv/bin/python scripts/colab/cx_get.py -s $S /content/ft_main_results.tgz $OUT/session-$tag.tgz 2>&1 | tail -n 1 | grep -q GET_OK \
    && say "results copied back: $OUT/session-$tag.tgz" || say "results NOT copied back (session-$tag); the Hub has the training log and the scores"
}

wait_jobs_end() {   # wait_jobs_end <minutes> <job> [job...]: ticks until the jobs are no longer alive; 0 = all ended
  local limit=$1 t0=$(date +%s) out j left; shift
  while true; do
    out=$(cell $PROBE 120 2); [ $? -eq 2 ] && return 2
    left=0
    for j in "$@"; do echo "$out" | grep "^PROBE" | grep -q "$j=alive" && left=1; done
    [ $left -eq 0 ] && return 0
    [ $(( $(date +%s) - t0 )) -gt $(( limit * 60 )) ] && return 1
    sleep 60
  done
}

watch() {   # returns: 10 DONE, 11 ROLLOVER, 12 LOST, 13 ERROR
  local out rc fails=0 n=0 probe rep mainst crashes=0 bal age l step laststep="" lastchange=$(date +%s) stallwarn=0
  local lasttick=$(date +%s) now stopwhy="" stopok=0
  while true; do
    now=$(date +%s)
    [ $(( now - lasttick )) -gt $(( TICK + 420 )) ] && say "ALERT $(( now - lasttick )) s since the last status cell: this Mac slept or stood still (the Colab session lives only while it is asked)"
    lasttick=$now
    out=$(cell $PROBE 120 2); rc=$?
    { echo "=== $(date '+%F %T') rc=$rc"; echo "$out"; } >> logs/colab/ticks_$S.log
    echo "$out" > logs/colab/last_tick_$S.txt
    if [ $rc -eq 2 ]; then say "LOST the session is gone"; return 12; fi
    if [ $rc -ne 0 ] || ! echo "$out" | grep -q "^PROBE"; then
      fails=$((fails + 1))
      if [ $fails -ge 3 ] && ! session_alive; then say "LOST the session is not listed any more"; return 12; fi
      [ $(( fails % 15 )) -eq 0 ] && say "ALERT $fails status cells in a row failed (the session is still listed)"
      sleep 60; continue
    fi
    fails=0; n=$((n + 1))
    # new evaluation and mark lines, once each
    echo "$out" | grep "^EVAL \|^MARK " | while read -r l; do
      grep -qxF "$l" $CELLS/seen.txt 2>/dev/null || { echo "$l" >> $CELLS/seen.txt; say "$l"; }
    done
    probe=$(echo "$out" | grep "^PROBE"); rep=$(echo "$probe" | sed 's/.* report=\([a-z]*\).*/\1/'); mainst=$(echo "$probe" | sed 's/.* main=\([a-z]*\).*/\1/')
    [ $(( n % 15 )) -eq 1 ] && say "tick: $(echo "$out" | grep '^TRAIN' | cut -c1-200) | $(echo "$out" | grep '^SYNC' | tail -n 1 | cut -c1-120)"
    echo "$out" | grep "^SYNC" | grep -q "SYNC FAILED\|FREE FAILED\|FREE SKIPPED" && { grep -q "syncwarn-$(date +%F-%H)" $CELLS/seen.txt 2>/dev/null || { echo "syncwarn-$(date +%F-%H)" >> $CELLS/seen.txt; say "ALERT sync: $(echo "$out" | grep '^SYNC' | tail -n 1 | cut -c1-200)"; }; }
    age=$(( ($(date +%s) - T0) / 60 ))
    # a trainer that is alive but has not finished a window for 45 minutes (an evaluation takes minutes, a save 90 s)
    step=$(echo "$out" | sed -n 's/^TRAIN progress \([0-9.]*\) step .*/\1/p' | head -n 1)
    if [ "$step" != "$laststep" ]; then laststep=$step; lastchange=$(date +%s); stallwarn=0
    elif [ "$mainst" = "alive" ] && [ $(( $(date +%s) - lastchange )) -gt 2700 ] && [ $stallwarn -eq 0 ]; then
      stallwarn=1; say "ALERT no new training window for $(( ($(date +%s) - lastchange) / 60 )) min (progress $step): $(echo "$out" | grep '^GPU' | cut -c1-80)"
    fi
    if [ "$mainst" = "ended" ]; then
      if [ "$rep" = "deadline" ] || [ "$rep" = "done" ]; then
        say "main ended with report '$rep' after $age min; waiting for the final upload"
        wait_jobs_end 45 sync; rc=$?
        [ $rc -eq 2 ] && { say "LOST during the final upload"; return 12; }
        [ $rc -eq 1 ] && say "ALERT the sync job did not finish within 45 min: $(cell $PROBE 120 2 | grep '^SYNC' | tail -n 1 | cut -c1-200)"
        if [ "$rep" = "done" ]; then
          wait_jobs_end 90 disnap ema sync || say "ALERT disnap, a reading of the averaged weights, or sync still running after 90 min"
          # scores and model directories made after the trainer's report (the sync job had ended by then)
          if start_job syncfinal ".venv/bin/python scripts/colab/vm_ckpt_sync.py --run $RUN --finished" True; then
            wait_log logs/syncfinal.log 'SYNC FINAL' 1500 > /dev/null || say "ALERT the last upload did not confirm within 25 min"
          fi
          cell $PROBE 120 2 | grep "^MARK " | while read -r l; do grep -qxF "$l" $CELLS/seen.txt 2>/dev/null || { echo "$l" >> $CELLS/seen.txt; say "$l"; }; done
          fetch_results $NSESS; stop_session; return 10
        fi
        fetch_results $NSESS; stop_session; return 11
      fi
      crashes=$((crashes + 1))
      say "ALERT main ended WITHOUT a report (rc $(echo "$probe" | sed 's/.* rc=\([^ ]*\).*/\1/'), $age min): $(echo "$out" | grep '^MAIN' | tail -n 1 | cut -c1-200)"
      if echo "$probe" | grep -q " nf=1 "; then        # bad steps in a row: the same state would give them again
        say "ALERT the trainer stopped itself after optimizer steps with a non-finite gradient: not restarted (the Hub has the last saved state)"
        fetch_results $NSESS-badsteps; stop_session; return 13
      fi
      if [ $crashes -le 1 ] && [ $age -lt $(( MAX_AGE_MIN - 120 )) ] && [ $PAUSE -eq 0 ]; then
        say "restarting main on the same VM (it continues from the last saved state)"
        start_main $(( MAIN_MINUTES - age ))
        start_side "$(cell $PROBE 60 2 | grep "^PROBE")"
        sleep $TICK; continue
      fi
      fetch_results $NSESS-crash; stop_session; return 13
    fi
    # budget floor, pause request, and the stop rules that read the model's numbers
    if [ $PAUSE -eq 0 ]; then
      if [ -f $PAUSEFILE ]; then PAUSE=1; stopwhy="pause file"; fi
      if [ $PAUSE -eq 0 ] && [ $(( n % 8 )) -eq 0 ]; then
        bal=$(balance)
        if [ -n "$bal" ] && [ ${bal%.*} -lt $FLOOR ]; then PAUSE=1; say "ALERT balance $bal is under the floor $FLOOR"; stopwhy="budget floor"; fi
      fi
      if [ $PAUSE -eq 0 ] && guard; then PAUSE=1; say "ALERT stop rule: $GUARD_WHY"; stopwhy="stop rule"; fi
    fi
    if [ $PAUSE -eq 1 ] && [ $stopok -eq 0 ]; then      # asked again at every tick until the VM confirms
      request_stop "${stopwhy:-pause}" && stopok=1
    fi
    if [ $age -gt $MAX_AGE_MIN ]; then
      say "ALERT the session is $age min old and main is still running: stopping it (the Hub has the last hourly state)"
      fetch_results $NSESS-age; stop_session; return 11
    fi
    sleep $TICK
  done
}

PAUSE=0; NSESS=0; NLOST=0
[ -n "$FT_SUP_SOURCE_ONLY" ] && return 0        # tests: define the functions and the cells only
say "supervisor start: tier $TIER, run $RUN, session limit $MAIN_MINUTES min, floor $FLOOR credits, balance $(balance)"
say "power: $(pmset -g batt | head -n 1 | cut -c1-40) | SleepDisabled $(pmset -g | awk '/SleepDisabled/ {print $2}') | stop rules: held-out accuracy fall $REGRESS_ACC, estimate floor $EST_FLOOR | marks ${MARKS:-all}, averaged ${EMA_MARKS:-none}"
if [ "$NEED_AC" = "1" ] && ! pmset -g batt | head -n 1 | grep -q "AC Power"; then
  say "ALERT this Mac runs on battery: not starting (a Mac that sleeps loses the Colab session)"; exit 1
fi
[ -f $PAUSEFILE ] && { say "ALERT the pause file $PAUSEFILE exists: not starting"; exit 1; }
while true; do
  NSESS=$((NSESS + 1))
  [ $NSESS -gt $MAX_SESSIONS ] && { say "ALERT $MAX_SESSIONS sessions used: stopping here"; exit 1; }
  if session_alive; then say "ALERT a session named $S already exists: not starting another one"; exit 1; fi
  if ! boot; then
    say "ALERT boot failed in session $NSESS"; session_alive && { fetch_results $NSESS-boot; stop_session; }
    exit 1
  fi
  watch; r=$?
  case $r in
    10) say "DONE the main run finished (session $NSESS) | balance $(balance)"; exit 0 ;;
    11) if [ $PAUSE -eq 1 ]; then say "PAUSED after session $NSESS (state on the Hub) | balance $(balance)"; exit 0; fi
        say "ROLLOVER session $NSESS ended at its limit | balance $(balance)" ;;
    12) NLOST=$((NLOST + 1)); session_alive && stop_session
        [ $NLOST -gt $MAX_LOST ] && { say "ALERT the session was lost $NLOST times: stopping here"; exit 1; }
        say "LOST x$NLOST: starting a new session from the Hub's state | balance $(balance)" ;;
    *)  say "ALERT main crashed twice in session $NSESS: stopped (state on the Hub up to the last upload) | balance $(balance)"; exit 1 ;;
  esac
done
