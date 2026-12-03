"""Feature cache: what the frozen backbone produced for each question, stored once, reused for every head run.

A cache directory holds numbered shards:
    meta-00000.jsonl     one line per question (ids, labels, family, permutation, ...)
    z0-00000.npy         float32 [N, n_codes]     stock option-code logits (unused columns = -1e4)
    final-00000.npy      float16 [N, Tf, C]       tapped hidden states at the final position
    opts-00000.npy       float16 [M, To, C]       tapped hidden states at option ends, all questions concatenated
    optoff-00000.npy     int64   [N + 1]          question i owns rows optoff[i]:optoff[i+1] of opts
    stats-00000.json     values clipped when stored as float16, largest magnitude seen
    setup.json / info.json   settings of the run / its totals (taps, layout, cue, model commit, throughput)

`mirror` is a second directory on storage that outlives the VM (a mounted Drive, a bucket mount): every finished
shard is copied there, and a fresh VM pulls the shards back before it resumes.
"""
from __future__ import annotations
import json, shutil
from pathlib import Path

import numpy as np

PAD = -1e4
F16_MAX = 6.5e4                          # largest magnitude float16 can hold


def _copy(src: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp); tmp.rename(dst)


def pull(mirror: str | Path | None, out_dir: str | Path) -> int:
    """Copy what the mirror has and the local directory lacks. A shard's meta file goes last: it marks the shard complete."""
    if not mirror or not Path(mirror).is_dir():
        return 0
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    names = sorted((p.name for p in Path(mirror).iterdir() if p.is_file() and not p.name.endswith(".part")),
                   key=lambda n: (n.startswith("meta-"), n))
    todo = [n for n in names if not (out / n).exists()]
    for n in todo:
        _copy(Path(mirror) / n, out / n)
    return len(todo)


def push(out_dir: str | Path, mirror: str | Path | None, names: list[str]):
    if not mirror:
        return
    Path(mirror).mkdir(parents=True, exist_ok=True)
    for n in sorted(names, key=lambda n: (n.startswith("meta-"), n)):
        if (Path(out_dir) / n).exists():
            _copy(Path(out_dir) / n, Path(mirror) / n)


class ShardWriter:
    def __init__(self, out_dir: str | Path, n_codes: int, shard_size: int = 20000, mirror: str | Path | None = None):
        self.dir = Path(out_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.n_codes, self.shard_size, self.mirror = n_codes, shard_size, mirror
        pull(mirror, self.dir)
        self.k = len(list(self.dir.glob("meta-*.jsonl")))          # resume after the last complete shard
        self._reset()

    def _reset(self):
        self.meta, self.z0, self.final, self.opts, self.off = [], [], [], [], [0]
        self.clipped, self.abs_max = 0, 0.0

    @property
    def done_questions(self) -> int:
        return sum(sum(1 for _ in open(p, encoding="utf-8")) for p in sorted(self.dir.glob("meta-*.jsonl")))

    def _f16(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if not np.isfinite(x).all():
            raise FloatingPointError(f"non-finite hidden state for question {self.meta[-1].get('id')}: the backbone pass is broken")
        m = float(np.abs(x).max()) if x.size else 0.0
        self.abs_max = max(self.abs_max, m)
        if m > F16_MAX:                                             # counted, never silent: see stats-*.json
            self.clipped += int((np.abs(x) > F16_MAX).sum())
            x = x.clip(-F16_MAX, F16_MAX)
        return x.astype(np.float16)                                 # bf16 values below 65,000 fit float16 exactly

    def add(self, meta: dict, z0, final=None, opts=None):
        z = np.full(self.n_codes, PAD, dtype=np.float32)            # logits stay fp32: fp16 would round them by up to 0.016
        z[:len(z0)] = np.asarray(z0, dtype=np.float32)
        if not np.isfinite(z).all():
            raise FloatingPointError(f"non-finite option logits for question {meta.get('id')}")
        self.meta.append(meta); self.z0.append(z)
        if final is not None:
            self.final.append(self._f16(final))
        if opts is not None:
            self.opts.append(self._f16(opts)); self.off.append(self.off[-1] + len(opts))
        if len(self.meta) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.meta:
            return
        tag = f"{self.k:05d}"
        names = [f"z0-{tag}.npy", f"stats-{tag}.json"]
        np.save(self.dir / names[0], np.stack(self.z0))
        if self.final:
            np.save(self.dir / f"final-{tag}.npy", np.stack(self.final)); names.append(f"final-{tag}.npy")
        if self.opts:
            np.save(self.dir / f"opts-{tag}.npy", np.concatenate(self.opts))
            np.save(self.dir / f"optoff-{tag}.npy", np.asarray(self.off, dtype=np.int64))
            names += [f"opts-{tag}.npy", f"optoff-{tag}.npy"]
        json.dump({"questions": len(self.meta), "clipped_values": self.clipped, "abs_max": self.abs_max},
                  open(self.dir / names[1], "w"))
        tmp = self.dir / f"meta-{tag}.jsonl.tmp"                   # meta is written last: its presence marks the shard complete
        with open(tmp, "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        tmp.rename(self.dir / f"meta-{tag}.jsonl")
        push(self.dir, self.mirror, names + [f"meta-{tag}.jsonl"])
        self.k += 1
        self._reset()

    def stats(self) -> dict:
        """Totals over all finished shards (also those of earlier sessions)."""
        tot = {"clipped_values": 0, "abs_max": 0.0}
        for p in self.dir.glob("stats-*.json"):
            s = json.load(open(p))
            tot["clipped_values"] += s["clipped_values"]; tot["abs_max"] = max(tot["abs_max"], s["abs_max"])
        return tot


class Cache:
    """Read-only, memory-mapped view over all shards of a cache directory.
    `final_taps` / `opt_taps` (tap numbers) select a subset of the stored taps, in the given order."""

    def __init__(self, cache_dir: str | Path, load_opts: bool = True, final_taps: list[int] | None = None,
                 opt_taps: list[int] | None = None):
        self.dir = Path(cache_dir)
        self.meta, self.shards, self.index = [], [], []
        for mp in sorted(self.dir.glob("meta-*.jsonl")):
            tag = mp.stem.split("-")[1]
            rows = [json.loads(l) for l in open(mp, encoding="utf-8")]
            sh = {"z0": np.load(self.dir / f"z0-{tag}.npy", mmap_mode="r")}
            fp, op = self.dir / f"final-{tag}.npy", self.dir / f"opts-{tag}.npy"
            sh["final"] = np.load(fp, mmap_mode="r") if fp.exists() else None
            if load_opts and op.exists():
                sh["opts"] = np.load(op, mmap_mode="r"); sh["off"] = np.load(self.dir / f"optoff-{tag}.npy")
            else:
                sh["opts"] = None
            self.index += [(len(self.shards), i) for i in range(len(rows))]
            self.shards.append(sh); self.meta += rows
        ip = self.dir / "info.json"
        if not ip.exists():
            ip = self.dir / "setup.json"                             # an extraction that has not finished yet
        self.info = json.load(open(ip)) if ip.exists() else {}
        self.taps, self.opt_taps = self.info.get("taps"), self.info.get("opt_taps")
        self.fi = self.oi = None
        if final_taps is not None and final_taps != self.taps:
            self.fi = [self.taps.index(t) for t in final_taps]; self.taps = list(final_taps)
        if opt_taps is not None and opt_taps != self.opt_taps:
            self.oi = [self.opt_taps.index(t) for t in opt_taps]; self.opt_taps = list(opt_taps)

    def __len__(self):
        return len(self.meta)

    def get(self, i: int) -> dict:
        s, j = self.index[i]
        sh = self.shards[s]
        final = None if sh["final"] is None else sh["final"][j]
        if final is not None and self.fi is not None:
            final = final[self.fi]
        opts = None if sh["opts"] is None else sh["opts"][sh["off"][j]:sh["off"][j + 1]]
        if opts is not None and self.oi is not None:
            opts = opts[:, self.oi]
        return {"meta": self.meta[i], "z0": sh["z0"][j], "final": final, "opts": opts}
