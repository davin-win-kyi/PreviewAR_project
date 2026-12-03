"""GT-free selection among candidate meshes of one product: medoid / median in proportion space."""
import math, statistics as st, itertools

def prop(ext):
    """Sorted, max-normalized dims (what the benchmark compares)."""
    s = sorted(ext, reverse=True)
    return [x / s[0] for x in s]

def dist(a, b):
    pa, pb = prop(a), prop(b)
    return math.sqrt(sum((math.log(x) - math.log(y)) ** 2 for x, y in zip(pa[1:], pb[1:])))

def medoid(cands):
    """cands: list of ext; returns index of the candidate closest (sum of log distances) to the others."""
    if len(cands) <= 2: return 0
    costs = [sum(dist(c, d) for d in cands) for c in cands]
    return min(range(len(cands)), key=costs.__getitem__)

def median_props(cands):
    ps = [prop(c) for c in cands]
    return [1.0] + [st.median(p[i] for p in ps) for i in (1, 2)]
