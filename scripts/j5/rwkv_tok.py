"""RWKV "World" tokenizer (vocab v20230424, 65,536 ids) written from the published rule: greedy longest match over
UTF-8 bytes. Own implementation: the vocabulary file is read as data (``ast.literal_eval``), no downloaded code runs.

Used here for token COUNTS (length filters, quotas). The training renderer on Colab uses the tokenizer bundled with
the checkpoint; S0 compares the two on a sample.

    tok = RwkvWorldTokenizer(path)
    ids = tok.encode("text")          # list[int]
    n = tok.count("text")             # len(encode) without building the list
    tok.decode(ids)                   # str
"""
from __future__ import annotations

import ast
from pathlib import Path

DEFAULT_VOCAB = Path(__file__).resolve().parents[2] / "data" / "_dl" / "rwkv_vocab" / "rwkv_vocab_v20230424.txt"
VOCAB_SHA256 = "8324476023347dec2964625ccb2075c864d250a9c6d9a74f36daba628de8c008"


class RwkvWorldTokenizer:
    def __init__(self, vocab_path: str | Path = DEFAULT_VOCAB):
        self.idx2token: dict[int, bytes] = {}
        with open(vocab_path, "r", encoding="utf-8", newline="") as f:
            for line in f.read().split("\n"):
                line = line.rstrip("\r")
                if not line:
                    continue
                a, b = line.index(" "), line.rindex(" ")
                idx, tok, n = int(line[:a]), ast.literal_eval(line[a + 1:b]), int(line[b + 1:])
                tok = tok.encode("utf-8") if isinstance(tok, str) else tok
                if not isinstance(tok, bytes) or len(tok) != n:
                    raise ValueError(f"bad vocabulary line {idx}")
                self.idx2token[idx] = tok
        self.token2idx = {t: i for i, t in self.idx2token.items()}
        if len(self.token2idx) != len(self.idx2token):
            raise ValueError("duplicate tokens in vocabulary")
        for b in range(256):
            if bytes([b]) not in self.token2idx:
                raise ValueError(f"byte {b} has no single-byte token")
        # byte trie: node = {byte: child}; key -1 holds the id of the token that ends at this node
        self._root: dict = {}
        for idx, t in self.idx2token.items():
            node = self._root
            for b in t:
                node = node.setdefault(b, {})
            node[-1] = idx

    def _walk(self, src: bytes):
        """Yield (token id, token length) by greedy longest match."""
        root, n, i = self._root, len(src), 0
        while i < n:
            node, j, best, best_j = root, i, None, i
            while j < n:
                node = node.get(src[j])
                if node is None:
                    break
                j += 1
                hit = node.get(-1)
                if hit is not None:
                    best, best_j = hit, j
            yield best, best_j - i          # every single byte is a token, so best is never None
            i = best_j

    def encode(self, text: str | bytes) -> list[int]:
        src = text.encode("utf-8") if isinstance(text, str) else text
        return [i for i, _ in self._walk(src)]

    def count(self, text: str | bytes) -> int:
        src = text.encode("utf-8") if isinstance(text, str) else text
        return sum(1 for _ in self._walk(src))

    def decode(self, ids) -> str:
        return b"".join(self.idx2token[i] for i in ids).decode("utf-8", errors="replace")


def _brute_force(tok: RwkvWorldTokenizer, src: bytes) -> list[int]:
    """Independent longest-match (set lookups, no table) for self-checks."""
    t2i, longest = tok.token2idx, max(len(t) for t in tok.token2idx)
    out, i = [], 0
    while i < len(src):
        for n in range(min(longest, len(src) - i), 0, -1):
            hit = t2i.get(src[i:i + n])
            if hit is not None:
                out.append(hit)
                i += n
                break
    return out


if __name__ == "__main__":
    import hashlib
    import sys
    import time

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_VOCAB
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    tok = RwkvWorldTokenizer(path)
    print("vocab", path.name, "sha256 ok" if digest == VOCAB_SHA256 else f"sha256 DIFFERENT {digest}",
          "| tokens", len(tok.idx2token), "| max id", max(tok.idx2token), "| longest", max(map(len, tok.token2idx)))
    samples = [
        "Hello world! The quick brown fox jumps over the lazy dog.\n\nUser: hi\n\nAssistant:",
        'State:\n{"passage": "On numerous occasions…", "n": [1, 2.5, -3], "ok": true}\n\n',
        "中文测试：元始智能的 RWKV 是纯 RNN 架构。日本語のテスト。한국어 테스트。",
        "def f(x):\n\treturn x ** 2  # comment\n" * 3,
        "🙂 emoji and \x00 control \t tabs    spaces",
        "",
    ]
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == s, "round trip failed"
        assert ids == _brute_force(tok, s.encode("utf-8")), "table and brute-force disagree"
        assert tok.count(s) == len(ids)
        print(f"  {len(s):4d} chars -> {len(ids):4d} tokens | {ids[:10]}")
    print("known ids:", {k: tok.token2idx.get(k.encode()) for k in ["\n\n", "\n", " ", "A", "User", "Assistant", ":"]})
    big = ("The committee reviewed 14 proposals and approved the third one after a long debate. " * 4000)
    t = time.time()
    n = tok.count(big)
    dt = time.time() - t
    print(f"speed: {len(big) / 1e6 / dt:.2f} MB/s, {n / dt / 1e6:.2f} M tokens/s (single core, English)")
