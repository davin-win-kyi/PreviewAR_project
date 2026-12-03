"""Score the run 6 shape arms with stage 3's metric (extents give the same numbers as Blender's
bounding box; checked against run 5) and compare each arm with the control at the same seed."""
import json, random, statistics as st
from pathlib import Path
from common import NAMES, TRUTH, MISMATCH, rrmse

def arm(variant, seed):
    if variant in ("orig", "origf") and seed == 6007071:  # control at run 5's seed = run 5's meshes (reproduced exactly; no floors)
        return {r["name"]: r["ext"] for r in json.load(open("noise_check.json"))}
    p = Path(f"jobs/{variant}_s{seed}.out.jsonl")
    if not p.exists(): return {}
    out = {}
    for l in open(p):
        r = json.loads(l)
        if "ext" in r: out[r["id"].split("|")[0]] = r["ext"]
    return out

def boot_ci(d, n=20000, seed=0):
    rnd = random.Random(seed); m = len(d)
    means = sorted(st.mean(rnd.choices(d, k=m)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]

def compare(a, b, names=None):
    """Paired: mean RRMSE of a and b on the products both have, diff a-b with a bootstrap 95% CI."""
    names = [n for n in (names or NAMES) if n in a and n in b]
    ra = [rrmse(a[n], TRUTH[n]) for n in names]; rb = [rrmse(b[n], TRUTH[n]) for n in names]
    d = [x - y for x, y in zip(ra, rb)]
    lo, hi = boot_ci(d)
    return dict(n=len(names), a=st.mean(ra), b=st.mean(rb), diff=st.mean(d), lo=lo, hi=hi,
                better=sum(x < -0.25 for x in d), worse=sum(x > 0.25 for x in d))

def mean_dims(*arms):
    """Per product, average the normalized (sorted, max=1) dims over arms: the seed-averaged mesh."""
    out = {}
    for n in NAMES:
        ds = [a[n] for a in arms if n in a]
        if len(ds) != len(arms): continue
        rs = [[x / max(d) for x in sorted(d, reverse=True)] for d in ds]
        out[n] = [st.mean(c) for c in zip(*rs)]
    return out

if __name__ == "__main__":
    S = (6007071, 22)
    A = {(v, s): arm(v, s) for v in ("orig", "scunet", "nlm", "v21", "v21f", "origf") for s in S}
    print("arm sizes:", {f"{v}@{s}": len(x) for (v, s), x in A.items() if x})
    for v in ("scunet", "nlm", "v21", "v21f"):
        for s in S:
            if len(A[(v, s)]) == 0: continue
            ctl = A[("origf", s)] if v == "v21f" and A[("origf", s)] else A[("orig", s)]
            c = compare(A[(v, s)], ctl)
            print(f"{v:6s} vs control, seed {s:>7}: n={c['n']:2d}  {c['a']:.3f} vs {c['b']:.3f}  diff {c['diff']:+.3f} "
                  f"[{c['lo']:+.3f}, {c['hi']:+.3f}]  better {c['better']} worse {c['worse']}")
    if A[("orig", 22)]:
        c = compare(A[("orig", 22)], A[("orig", 6007071)])
        print(f"seed noise (control s22 vs s6007071): diff {c['diff']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]  better {c['better']} worse {c['worse']}")
