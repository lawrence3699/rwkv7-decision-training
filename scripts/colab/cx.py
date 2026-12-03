"""Run Python on a live Colab session WITHOUT the CLI's local history / debug log (2026-10-26, v4 Colab training).

`colab exec` writes every executed cell (and `--env KEY=VALUE` preludes) to ~/.config/colab-cli/history/<s>.jsonl,
so secrets must not go through it. This helper talks to the same kernel directly (pattern from
src/cloud_v3/colab_2b/remote_exec.py) and, with --hf-token, answers the cell's getpass() prompt with the local HF
login read into memory: the token travels only as a stdin reply (not in the cell source, so not in the VM's IPython
history either) and ends up in the kernel's os.environ only.
Run with the colab CLI's interpreter:
  ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab/cx.py -s v4 -f scripts/colab/set_token.py --hf-token
  ... cx.py -s v4 -c "print(1)" --timeout 60
Exit 1 if the cell raised; exit 2 if the session is gone (reclaimed / stopped)."""
import argparse
import sys
from pathlib import Path

from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

ap = argparse.ArgumentParser()
ap.add_argument("-s", "--session", default="v4")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("-f", "--file")
g.add_argument("-c", "--code")
g.add_argument("--put", nargs="+", metavar="PATH",
               help="project-relative files to write under /content/jev-v4/ (base64 inside the cell, sha256 checked)")
ap.add_argument("--timeout", type=float, default=120)
ap.add_argument("--hf-token", action="store_true", help="answer stdin prompts with the local HF token (in memory)")
ap.add_argument("--interrupt", action="store_true", help="interrupt the kernel (e.g. stuck on a prompt), then exit")
ap.add_argument("--retry", type=int, default=0, help="retries after 'Connection was lost.' -- ONLY for idempotent cells "
                "(the cell may already have run: a launch cell that lost its connection still started its job)")
a = ap.parse_args()

# one client at a time per session (the tick loop, waits and manual cells would otherwise collide; 09-2026 lesson:
# an exec issued while another one is starting can hang)
import fcntl
import time as _t
_lockf = open(Path(__file__).resolve().parents[2] / "logs" / "colab" / f"cx_{a.session}.lock", "a+")
_t0 = _t.time()
while True:
    try:
        fcntl.flock(_lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        break
    except BlockingIOError:
        if _t.time() - _t0 > a.timeout + 300:
            print("[cx] could not get the session lock", file=sys.stderr)
            raise SystemExit(5)
        _t.sleep(1)

# hard wall-clock cap: connection setup is not covered by the execute timeout (10-26: a client hung 8 min while
# holding the lock and starved the keep-alive ticks)
import signal


def _alarm(signum, frame):
    print("[cx] hard timeout", file=sys.stderr)
    os._exit(6)


import os
signal.signal(signal.SIGALRM, _alarm)
signal.alarm(int((a.timeout + 60) * (a.retry + 1)) + 30)

s = state.store.get(a.session)
if s is None:
    print(f"[cx] no saved session {a.session!r}", file=sys.stderr)
    raise SystemExit(2)
try:
    assignment = next((x for x in state.client.list_assignments() if x.endpoint == s.endpoint), None)
except Exception as exc:                                 # auth / network hiccup: caller retries
    print(f"[cx] list_assignments failed: {type(exc).__name__}", file=sys.stderr)
    raise SystemExit(3)
if assignment is None:
    print(f"[cx] session {a.session!r} is no longer assigned (reclaimed or stopped)", file=sys.stderr)
    raise SystemExit(2)

proxy = assignment.runtime_proxy_info
if a.interrupt:
    import requests
    r = requests.post(proxy.url.rstrip("/") + f"/api/kernels/{s.kernel_id}/interrupt",
                      params={"authuser": "0", "colab-runtime-proxy-token": proxy.token}, timeout=30)
    print("[cx] interrupt ->", r.status_code)
    raise SystemExit(0 if r.ok else 1)
def _on_kernel(kid):              # persist like `colab exec` does: without a saved kernel id EVERY call opens a new
    s.kernel_id = kid              # kernel (10-26 v4b: 9 kernels, and the token landed in a different one than the job)
    state.store.add(s)


def _on_session(sid):
    s.session_id = sid
    state.store.add(s)


def _runtime():
    return ColabRuntime(proxy.url, proxy.token, kernel_id=s.kernel_id, session_id=s.session_id,
                        on_kernel_started=_on_kernel, on_session_started=_on_session)


rt = _runtime()
hook = None
if a.hf_token:
    tok = (Path.home() / ".cache/huggingface/token").read_text().strip()

    def hook(msg):                                       # noqa: E306  never printed or logged
        # jupyter_kernel_client calls the hook with the input_request message; the reply must be SENT here
        # (returning a value does nothing -- the kernel then waits forever and the client spins)
        rt.kernel_client._manager.client.input(tok)
if a.put:
    import base64
    import hashlib
    root = Path(__file__).resolve().parents[2]
    parts = ["import base64, hashlib, os"]
    for rel in a.put:
        data = (root / rel).read_bytes()
        dst = "/content/jev-v4/" + rel
        parts.append(f"d = base64.b64decode({base64.b64encode(data).decode()!r})\n"
                     f"os.makedirs(os.path.dirname({dst!r}), exist_ok=True)\n"
                     f"open({dst!r} + '.tmp', 'wb').write(d); os.replace({dst!r} + '.tmp', {dst!r})\n"
                     f"h = hashlib.sha256(open({dst!r}, 'rb').read()).hexdigest()\n"
                     f"print({rel!r}, 'OK' if h == {hashlib.sha256(data).hexdigest()!r} else 'SHA MISMATCH', len(d))")
    code = "\n".join(parts)
else:
    code = Path(a.file).read_text() if a.file else a.code
failed = False


def show(o):
    global failed
    t = o.get("output_type")
    if t == "stream":
        print(o.get("text", ""), end="", flush=True)
    elif t == "error":
        failed = True
        print(f"{o.get('ename')}: {o.get('evalue')}", file=sys.stderr)
        for line in o.get("traceback", [])[-8:]:
            print(line, file=sys.stderr)
    elif "text/plain" in o.get("data", {}):
        print(o["data"]["text/plain"], flush=True)


def _stop(r):
    # best effort: a lost websocket can make a graceful stop hang, so never wait on it for long
    import threading
    t = threading.Thread(target=lambda: r.stop(shutdown_kernel=False), daemon=True)
    t.start()
    t.join(10)


code_rc = 0
for attempt in range(a.retry + 1):
    try:
        rt.execute_code(code, allow_stdin=bool(hook), stdin_hook=hook, output_hook=show, timeout=a.timeout)
        break
    except (RuntimeError, TimeoutError) as exc:
        # "Connection was lost." / no execute reply within --timeout (outputs may already have been printed)
        _stop(rt)
        if attempt == a.retry or not (isinstance(exc, TimeoutError) or "Connection was lost" in str(exc)):
            print(f"[cx] {type(exc).__name__}: {exc}", file=sys.stderr)
            code_rc = 4
            break
        import time
        time.sleep(5)
        rt = _runtime()
_stop(rt)
sys.stdout.flush()
sys.stderr.flush()
os._exit(code_rc or (1 if failed else 0))
