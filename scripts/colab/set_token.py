# Cell for scripts/colab/cx.py --hf-token: the token arrives as the getpass() reply (not in this source) and is kept in
# the kernel's environment only, so detached jobs started from this kernel inherit it. Never print it.
import getpass
import os

os.environ["HF_TOKEN"] = getpass.getpass("hf token: ").strip()
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"      # Colab: never fall back to a notebook-secret lookup
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
print("HF_TOKEN set in kernel env:", bool(os.environ["HF_TOKEN"]), "len", len(os.environ["HF_TOKEN"]))
