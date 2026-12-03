#!/bin/zsh
# Wait until a remote file on the Colab VM matches a regex (polls through scripts/colab/cx.py every SEC seconds),
# then print the matching lines + the file's tail. For run_in_background waits (2026-10-26).
#   zsh scripts/colab/wait_remote.sh /content/jev-v4/logs/bake.log 'bake a \(15M|G3 FAILED|FAILED|BAKE DONE' [60] [v4]
cd "${REPO_ROOT:?set REPO_ROOT to the path of this repository}" || exit 1
F=$1; PAT=$2; SEC=${3:-60}; S=${4:-v4}
CPY=${COLAB_PY:?set COLAB_PY to the python of the google-colab-cli tool}
code="import re, os
p = '$F'
t = open(p, errors='replace').read() if os.path.exists(p) else ''
t = t[t.rfind('=== start'):] if '=== start' in t else t     # only the latest job start (logs are appended)
m = [l for l in t.splitlines() if re.search(r'''$PAT''', l)]
print('MATCH' if m else 'WAIT')
print('\n'.join(m[-5:]))
print('--- tail'); print('\n'.join(t.splitlines()[-12:]))"
while true; do
  out=$($CPY scripts/colab/cx.py -s $S --retry 2 --timeout 60 -c "$code" 2>&1); rc=$?
  if [ $rc -eq 2 ]; then echo "SESSION LOST $S"; exit 2; fi
  if echo "$out" | grep -q "^MATCH"; then echo "$out" | grep -v "jupyter_kernel_client\|__del__\|self.stop\|~~~\|_manager\|AttributeError: 'KernelClient'"; exit 0; fi
  sleep $SEC
done
