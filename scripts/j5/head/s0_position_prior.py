"""What does a position correction alone buy, on tasks it never saw? Cached S0 probabilities only (no model)."""
import json, glob, collections, numpy as np
B = "runs/2026-11-26-s0/cache/s0/"
def load(arm):
    rows = []
    for mp in sorted(glob.glob(B + arm + "/meta-*.jsonl")):
        z = np.load(mp.replace("meta-", "z0-").replace(".jsonl", ".npy"))
        for i, l in enumerate(open(mp)):
            m = json.loads(l); n = m["n_opt"]
            if not m.get("gold"): continue
            gold = [m["perm"].index(g) for g in m["gold"]]
            lp = z[i, :n].astype(np.float64); lp = lp - np.log(np.exp(lp - lp.max()).sum()) - lp.max()
            rows.append({"lp": lp, "gold": gold, "n": n, "qtype": m["qtype"], "key": (m["rid"].split("#")[0], m["id"]), "cat": (m.get("set"), m.get("category"))})
    return rows
def acc(rows, bias=None, T=None):
    ok = []
    for r in rows:
        x = r["lp"] / (T or 1.0)
        if bias is not None and (r["qtype"], r["n"]) in bias: x = x - bias[(r["qtype"], r["n"])]
        ok.append(int(np.argmax(x)) in r["gold"])
    return np.array(ok, dtype=float)
def prior(rows, min_n=40):
    """Unsupervised: mean log-probability per display position, per (question type, number of options)."""
    g = collections.defaultdict(list)
    for r in rows: g[(r["qtype"], r["n"])].append(r["lp"])
    return {k: np.mean(v, 0) - np.mean(v) for k, v in g.items() if len(v) >= min_n and k[0] != "score"}
def boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return 100 * d.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975)
probe, sel = load("probe.qfirst.paren.v3"), load("sel.qfirst.paren.v3")
for fit_name, fit, test_name, test in (("probe", probe, "held-out sel", sel), ("held-out sel", sel, "probe", probe)):
    b = prior(fit)
    a0, a1 = acc(test), acc(test, b)
    two = np.array([r["n"] == 2 and r["qtype"] != "score" for r in test]); multi = np.array([r["n"] > 2 and r["qtype"] != "score" for r in test])
    d, lo, hi = boot(a1 - a0)
    print(f"fit position prior on {fit_name} ({len(b)} buckets), test on {test_name}: {100*a0.mean():.1f} -> {100*a1.mean():.1f}  ({d:+.1f}, {lo:+.1f} .. {hi:+.1f}) | two options {100*a0[two].mean():.1f} -> {100*a1[two].mean():.1f} | 3+ options {100*a0[multi].mean():.1f} -> {100*a1[multi].mean():.1f}")
    cats = collections.defaultdict(lambda: [[], []])
    for r, x, y in zip(test, a0, a1): cats[r["cat"]][0].append(x); cats[r["cat"]][1].append(y)
    print(f"   by task (macro): {100*np.mean([np.mean(v[0]) for v in cats.values()]):.1f} -> {100*np.mean([np.mean(v[1]) for v in cats.values()]):.1f} over {len(cats)} tasks")
    first = np.mean([np.argmax(r['lp'] - b.get((r['qtype'], r['n']), 0)) == 0 for r in test if r['n'] == 2 and r['qtype'] != 'score'])
    print(f"   two-option questions picking the first option after correction: {100*first:.1f}%")
# per-task prior (what a head that knows the task could do): fit the position prior inside each task on half its questions, test on the other half
rng = np.random.default_rng(0)
for name, rows in (("probe", probe), ("held-out sel", sel)):
    by = collections.defaultdict(list)
    for r in rows: by[r["cat"]].append(r)
    a0s, a1s = [], []
    for cat, rs in by.items():
        idx = rng.permutation(len(rs)); h = len(rs) // 2
        for fit_i, test_i in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
            b = prior([rs[i] for i in fit_i], min_n=8); t = [rs[i] for i in test_i]
            a0s += list(acc(t)); a1s += list(acc(t, b))
    d, lo, hi = boot(np.array(a1s) - np.array(a0s))
    print(f"per-task position prior (fit on half of each task, test on the other half), {name}: {100*np.mean(a0s):.1f} -> {100*np.mean(a1s):.1f} ({d:+.1f}, {lo:+.1f} .. {hi:+.1f})")
# reference: averaging two orders on the same questions
rev = {r["key"]: r for r in load("probe.qfirst.paren.v3.rev")}
