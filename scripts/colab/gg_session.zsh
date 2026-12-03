#!/bin/zsh
# Local driver of the GGUF session of RWKV7-Decision-2.9B (2026-12-02): one cheap GPU VM (L4) that builds llama.cpp,
# converts / quantizes the final weights and checks every GGUF against PyTorch (scripts/release/gguf/vm_gguf.sh).
# It does NOT close the session: the uploads to the (private) repositories are done from the same VM afterwards.
#   nohup zsh scripts/colab/gg_session.zsh > logs/colab/gg_session.out 2>&1 &
# Words in logs/colab/gg_session.log: BOOTED RUNNING GG GGDONE LOST ALERT
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
export S=${S:-gg} CELLS=${CELLS:-logs/colab/cells_gg}
FT_SUP_SOURCE_ONLY=1 source scripts/colab/ft_supervisor.zsh
LOG=logs/colab/gg_session.log; TICK=${TICK:-180}; GPU=${GPU:-"L4,T4 --high-mem"}; MAX_MIN=${MAX_MIN:-240}; GGENV=${GGENV:-}
mkdir -p $CELLS
say "gguf driver start: session $S ($GPU), balance $(balance)"
if session_alive; then say "the session $S exists already: going on with it"; else
  got=0
  for i in $(seq 1 ${ROUNDS:-60}); do
    for spec in ${(s:,:)GPU}; do
      colab new -s $S --gpu ${=spec} > $CELLS/new_$S.out 2>&1
      if session_alive; then got=1; GPU=$spec; break 2; fi
    done
    [ $(( i % 10 )) -eq 0 ] && say "still waiting for a machine (round $i): $(grep -o 'Service Unavailable\|Bad Request\|Too Many Requests\|Forbidden\|quota[^.]*' $CELLS/new_$S.out | head -n 1)"
    sleep 90
  done
  [ $got -eq 1 ] || { say "ALERT no machine of ($GPU) after ${ROUNDS:-60} rounds"; exit 1; }
fi
T0=$(date +%s)
say "BOOTED $(colab sessions 2>&1 | grep "^\[$S\]") | balance $(balance)"
tok=0
for k in 1 2 3; do
  out=$($CPY scripts/colab/cx.py -s $S --timeout 40 -f scripts/colab/set_token.py --hf-token 2>&1)
  if echo "$out" | grep -q "HF_TOKEN set in kernel env: True"; then tok=1; break; fi
  $CPY scripts/colab/cx.py -s $S --interrupt -c "pass" > /dev/null 2>&1; sleep 5
done
[ $tok -eq 1 ] || { say "ALERT the token did not reach the kernel (the session is left open)"; exit 1; }
cell $(py mkdirs <<'PYEOF'
import os
for d in ('scripts/colab', 'scripts/release/gguf', 'logs', 'runs'):
    os.makedirs('/content/jev-v4/' + d, exist_ok=True)
print('dirs ok')
PYEOF
) 60 2 > /dev/null
$CPY scripts/colab/cx.py -s $S --retry 2 --put scripts/colab/vm_setup_j5.sh scripts/colab/jobs.py 2>&1 | grep -c " OK " | read nput
[ "$nput" = "2" ] || { say "ALERT the setup files did not reach the VM"; exit 1; }
if ! cell $(py hassetup <<'PYEOF'
import os
print('SETUPSTATE', 'done' if os.path.exists('/content/jev-v4/logs/setup.log') and 'SETUP DONE' in open('/content/jev-v4/logs/setup.log').read() else 'no')
PYEOF
) 60 2 | grep -q "SETUPSTATE done"; then
  start_job setup 'J5_MODEL=RWKV/RWKV7-G1l-2.9B-20261031 J5_REV=80a22af822eb49b5c5a370abccf7a4a365f0f863 bash scripts/colab/vm_setup_j5.sh' True || { say "ALERT setup did not start"; exit 1; }
  out=$(wait_log logs/setup.log 'SETUP DONE|SETUP FAILED' 1800)
  echo "$out" | grep -q "SETUP DONE" || { say "ALERT setup: $(echo $out | tail -n 2 | cut -c1-300)"; exit 1; }
fi
say "setup done ($(( ($(date +%s) - T0) / 60 )) min) | $(colab usage 2>&1 | grep -i 'usage rate')"
FILES=(scripts/release/gguf_prepare.py scripts/release/rwkv7_decision.py scripts/release/gguf/rwkv7_score.cpp scripts/release/gguf/build_rwkv7_score.sh
       scripts/release/gguf/rwkv7_decision_gguf.py scripts/release/gguf/gguf_parity.py scripts/release/gguf/gguf_tiny_check.py
       scripts/release/gguf/vm_gguf.sh scripts/release/gguf/rwkv_vocab_v20230424.txt scripts/colab/vm_ckpt_restore.py src/j5ft/di_engine.py)
$CPY scripts/colab/cx.py -s $S --retry 2 --put $FILES 2>&1 | grep -c " OK " | read nput
[ "$nput" = "${#FILES}" ] || { say "ALERT the GGUF files did not reach the VM ($nput of ${#FILES})"; exit 1; }
start_job restore ".venv/bin/python scripts/colab/vm_ckpt_restore.py --run runs/ft29-main-v4 --scoring --snaps final" True || { say "ALERT the restore did not start"; exit 1; }
out=$(wait_log logs/restore.log 'RESTORE DONE|RESTORE FAILED|Traceback' 1500)
echo "$out" | grep -q "RESTORE DONE ft29-main-v4: .*snapshots \['final'\]" || { say "ALERT restore: $(echo $out | tail -n 3 | cut -c1-300)"; exit 1; }
say "$(echo "$out" | grep 'RESTORE DONE' | tail -n 1)"
start_job gguf "${GGENV:+$GGENV }bash scripts/release/gguf/vm_gguf.sh" False || { say "ALERT the GGUF job did not start"; exit 1; }
say "RUNNING the GGUF job started ($(( ($(date +%s) - T0) / 60 )) min after the session started)"
PROBE=$(py ggprobe <<'PYEOF'
import os, subprocess
p = '/content/jev-v4/logs/gguf.log'
ls = [l for l in open(p, errors='replace').read().splitlines() if l.strip()] if os.path.exists(p) else []
starts = [i for i, l in enumerate(ls) if l.startswith('=== start')]
ls = ls[starts[-1]:] if starts else ls              # this start of the job only
print('PROBE lines', len(ls))
print('GPU', subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip())
for l in ls[-40:]:
    print('GG', l.strip()[:400])
PYEOF
)
n=0
while true; do
  sleep $TICK
  out=$(cell $PROBE 120 2); rc=$?
  echo "$out" > logs/colab/last_tick_$S.txt
  age=$(( ($(date +%s) - T0) / 60 ))
  if [ $rc -eq 2 ]; then say "LOST the session is gone after $age min | balance $(balance)"; exit 2; fi
  echo "$out" | grep "^GG " | while read -r l; do
    grep -qxF "$l" $CELLS/seen_$S.txt 2>/dev/null || { echo "$l" >> $CELLS/seen_$S.txt; say "$l"; }
  done
  if echo "$out" | grep -q "^GG .*GGUF DONE"; then say "GGDONE the GGUF job finished after $age min (the session stays open for the uploads) | balance $(balance)"; exit 0; fi
  if echo "$out" | grep -q "^GG .*GGUF FAILED"; then say "ALERT GGDONE the GGUF job FAILED after $age min (the session stays open) | balance $(balance)"; exit 1; fi
  if [ $age -gt $MAX_MIN ]; then say "ALERT $age min: over the time limit; closing the session"; stop_session; exit 1; fi
done
