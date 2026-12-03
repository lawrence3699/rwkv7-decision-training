"""Option codes: every code is ONE token in the RWKV World vocabulary, with and without a leading space.

Order: A..Z, then two-letter codes AA, AB, ... keeping only those that are single tokens in both forms.
The list is frozen in `option_codes.json` once it has been checked against the official tokenizer.
"""
from __future__ import annotations
import string

MAX_OPTIONS = 255


def build_codes(encode, n: int = MAX_OPTIONS) -> list[str]:
    """`encode(str) -> list[int]`. Returns the first `n` usable codes."""
    def ok(s: str) -> bool:
        return len(encode(s)) == 1 and len(encode(" " + s)) == 1
    letters = string.ascii_uppercase
    out = [c for c in letters if ok(c)]
    for a in letters:
        for b in letters:
            if len(out) >= n:
                return out
            if ok(a + b):
                out.append(a + b)
    if len(out) < n:
        raise ValueError(f"only {len(out)} single-token codes, need {n}")
    return out


def code_token_ids(encode, codes: list[str]) -> list[int]:
    """Token id of ' ' + code: what the stock LM head would emit after 'Answer:'."""
    return [encode(" " + c)[0] for c in codes]
