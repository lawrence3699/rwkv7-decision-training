"""Copy one file from the Colab VM to this Mac through the kernel (2026-10-28: `colab download` / `colab ls` answered
"File or directory not found" for every path on session v4q). The cell prints the file as base64 between markers,
this script decodes it and checks the sha256 the VM computed. Fine for a few MB.

    python scripts/colab/cx_get.py -s v4q /content/jev-v4/xfer/gguf_scores.tgz runs/2026-10-28-formats/xfer/gguf_scores.tgz
"""
import os
import argparse
import base64
import hashlib
import subprocess
import sys
from pathlib import Path

CPY = os.environ.get("COLAB_PY", "python3")  # python of the google-colab-cli tool
ap = argparse.ArgumentParser()
ap.add_argument("-s", "--session", required=True)
ap.add_argument("remote")
ap.add_argument("local")
a = ap.parse_args()
cell = (f"import base64, hashlib\nd = open({a.remote!r}, 'rb').read()\n"
        "print('SHA256', hashlib.sha256(d).hexdigest(), len(d))\nprint('B64BEGIN')\n"
        "e = base64.b64encode(d).decode()\nprint('\\n'.join(e[i:i + 4096] for i in range(0, len(e), 4096)))\n"
        "print('B64END')")
root = Path(__file__).resolve().parents[2]
p = subprocess.run([CPY, str(root / "scripts/colab/cx.py"), "-s", a.session, "--retry", "2", "--timeout", "300", "-c", cell],
                   capture_output=True, text=True)
out = p.stdout
if "B64END" not in out:
    sys.exit(f"transfer failed (rc {p.returncode}): {p.stderr[-500:]}")
sha_line = next(l for l in out.splitlines() if l.startswith("SHA256 "))
_, sha, n = sha_line.split()
body = out.split("B64BEGIN\n", 1)[1].split("B64END", 1)[0]
data = base64.b64decode("".join(body.split()))
if hashlib.sha256(data).hexdigest() != sha or len(data) != int(n):
    sys.exit("SHA MISMATCH")
Path(a.local).parent.mkdir(parents=True, exist_ok=True)
Path(a.local).write_bytes(data)
print("GET_OK", a.local, len(data), sha)
