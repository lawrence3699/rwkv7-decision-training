"""Import the vendored Laya package (third_party/laya, Apache-2.0) without touching it.

The vendored copy is laya 0.3.5, but every published Laya number (T4 notebook, CPU sweep,
bench_apps) was produced with laya 0.2.0 on 2026-09-19. Where the two differ in a way that
changes the evaluated *input*, this module reproduces the 0.2.0 behaviour:

* ``email_state`` / ``clean_email_body``: laya commit 4c2c6f9 (2026-09-22, "keep the request
  when a disclaimer footer shares its paragraph") changed the disclaimer rule. laya 0.2.0 drops
  every paragraph that matches the disclaimer pattern (e.g. any paragraph containing
  "confidential"); 0.3.5 drops only the matching sentences. On the bench_apps email_spam suite
  (enron test, first 400) 10 states differ; with the 0.2.0 rule all three checkpoints reproduce
  the published spam accuracies exactly (0.993 / 0.993 / 0.958), with the 0.3.5 rule they do not.
  The regexes are taken from the vendored module (unchanged since v0.2.0); only the paragraph
  rule is the 0.2.0 one (``git show v0.2.0:laya/email.py`` in third_party/laya).

``build_sequence`` / ``render_options`` differ between 0.2.0 and 0.3.5 only for non-string
criterion values (0.3.5 JSON-encodes them); every sealed suite uses string or null criteria,
so the vendored functions are used unchanged.
"""
from __future__ import annotations

import re
import sys
from typing import Optional

from ..paths import ROOT

LAYA_DIR = ROOT / "third_party" / "laya"
LAYA_BENCHMARK_VERSION = "0.2.0"


def laya_module():
    if str(LAYA_DIR) not in sys.path:
        sys.path.insert(0, str(LAYA_DIR))
    import laya  # noqa: F401
    return laya


def common():
    laya_module()
    from laya import common as c
    return c


def clean_email_body(body: str, max_chars: int = 3000) -> str:
    """laya 0.2.0 ``clean_email_body`` (whole-paragraph disclaimer drop)."""
    laya_module()
    from laya import email as E
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n").replace("\\n", "\n")
    lines = []
    for line in text.split("\n"):
        if any(p.match(line) for p in E._QUOTE_HEADERS) and lines:
            break
        if line.lstrip().startswith(">"):
            continue
        lines.append(line.rstrip())
    cut = len(lines)
    for i in range(max(1, min(int(len(lines) * 0.6), len(lines) - 8)), len(lines)):
        if len(lines[i].strip()) <= 40 and any(p.match(lines[i]) for p in E._SIGNATURE_MARKERS):
            cut = i
            break
    lines = lines[:cut]
    paragraphs = [p for p in re.split(r"\n\s*\n", "\n".join(lines)) if not E._DISCLAIMER.search(p)]
    text = re.sub(r"[ \t]+", " ", "\n\n".join(p.strip() for p in paragraphs if p.strip()))
    return text[:max_chars]


def email_state(subject: str, body: str, sender: Optional[str] = None, clean: bool = True, **extra) -> dict:
    """laya 0.2.0 ``email_state`` (as used by bench_apps.py for the published numbers)."""
    state = {"subject": (subject or "").strip(), "body": clean_email_body(body) if clean else (body or "")}
    if sender:
        state["from"] = sender
    state.update({k: v for k, v in extra.items() if v is not None})
    return state


def email_state_vendored(subject: str, body: str):
    """The vendored laya 0.3.5 ``email_state`` (NOT the published protocol; kept for comparison)."""
    laya_module()
    from laya.email import email_state as f
    return f(subject, body)
