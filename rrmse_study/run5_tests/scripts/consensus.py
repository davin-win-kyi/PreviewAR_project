"""Dims-blind consensus over several generations of the same product: pick the mesh whose proportions
are closest to the median of all candidates (log-ratio distance), or report the median itself.

usage: consensus.py variant:seed[,variant:seed...]   e.g.  prep:11,base:22,mirror:11,mirror:22
"""
import math, sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, NAMES, rrmse, rel, load_old, load

R5 = Path(__file__).resolve().parent
res = load(sorted((R5 / "runs").glob("*.out.jsonl")))
res.update({k: v for k, v in load_old().items() if k[1] == "prep"})
spec = [(s.split(":")[0], int(s.split(":")[1])) for s in sys.argv[1].split(",")]


def lr(e):
    r = rel(e)
    return [math.log(r[1]), math.log(r[2])]


rows = []
for n in NAMES:
    cands = [(v, s, res[(n, v, s)]) for v, s in spec if (n, v, s) in res]
    if len(cands) < len(spec):
        continue
    L = [lr(e) for _, _, e in cands]
    med = [st.median(x[i] for x in L) for i in (0, 1)]
    d = [math.hypot(x[0] - med[0], x[1] - med[1]) for x in L]
    pick = cands[min(range(len(cands)), key=lambda i: d[i])]
    single = [rrmse(e, TRUTH[n]) for _, _, e in cands]
    rows.append({"name": n, "single_mean": st.mean(single), "first": single[0], "medoid": rrmse(pick[2], TRUTH[n]),
                 "median": rrmse([1, math.exp(med[0]), math.exp(med[1])], TRUTH[n]), "oracle": min(single)})
print(f"{len(rows)} products with all {len(spec)} candidates")
for k in ("first", "single_mean", "medoid", "median", "oracle"):
    print(f"  {k:12s} {st.mean(r[k] for r in rows):.2f}%")
