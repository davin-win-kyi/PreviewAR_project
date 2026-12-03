"""Paired comparison of variants (same seed, same products) and GT-free ensembles."""
import json, math, statistics as st, collections, itertools, random, sys
from score import load, rrmse, TRUTH, SEEDS
from ensemble import medoid

OUTS = ["runs/e1.out.jsonl", "runs/e3a.out.jsonl", "runs/e3b.out.jsonl", "runs/e4a.out.jsonl", "runs/e4b.out.jsonl", "runs/e5.out.jsonl"]

def table(res):
    by = collections.defaultdict(dict)   # (var, seed) -> {name: rrmse}
    for (n, var, s), e in res.items():
        by[(var, s)][n] = rrmse(e, TRUTH[n])
    return by

def paired(by, a, b):
    """Mean RRMSE of a and b over products both have; bootstrap 95% CI of the difference."""
    common = sorted(set(by.get(a, {})) & set(by.get(b, {})))
    if not common: return None
    da = [by[a][n] for n in common]; db = [by[b][n] for n in common]
    diffs = [y - x for x, y in zip(da, db)]
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(diffs) for _ in diffs) for _ in range(2000))
    return len(common), st.mean(da), st.mean(db), st.mean(diffs), boots[50], boots[1949], sum(d < -0.25 for d in diffs), sum(d > 0.25 for d in diffs)

if __name__ == "__main__":
    res = load(*OUTS)
    by = table(res)
    print("runs per (variant, seed):", {f"{k[0]}@{k[1]}": len(v) for k, v in sorted(by.items(), key=lambda kv: str(kv[0]))})
    base = ("prep", 11)
    print(f"\npaired vs {base[0]}@{base[1]} (negative = better):")
    for key in sorted(by, key=str):
        if key == base: continue
        p = paired(by, base, key)
        if p and p[0] >= 10:
            n, ma, mb, d, lo, hi, nb, nw = p
            print(f"  {key[0]:10s}@{key[1]:<8} n={n:2d}  base {ma:5.2f}  this {mb:5.2f}  diff {d:+.2f}  [{lo:+.2f}, {hi:+.2f}]  better {nb:2d} worse {nw:2d}")
