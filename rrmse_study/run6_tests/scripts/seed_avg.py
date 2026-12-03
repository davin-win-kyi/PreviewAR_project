"""'Denoising' the generation by averaging over the sampling noise: per product, average the
normalized dims of meshes made from the same image with different seeds, then score the average."""
import json, sys, itertools, statistics as st
sys.path.insert(0, "../r5")
from score5 import load, load_old, rel, rrmse, TRUTH, NAMES
from pathlib import Path
R = Path("/home/davin123/PreviewAR_project/rrmse_study/run5_tests/results")
res = load(sorted(R.glob("*.out.jsonl"))); res.update(load_old())
def prep3(n):  # the three v2.0 seeds on the same prepared image
    a = res.get((n, "prep", 11)); b = res.get((n, "base", 22))
    c = [v for k, v in res.items() if k[0] == n and k[1] == "prep" and k[2] not in (11,)]
    return [x for x in (a, b, c[0] if c else None) if x]
singles, avg2, avg3, med3, spread = [], [], [], [], []
for n in NAMES:
    ds = prep3(n)
    if len(ds) < 3: print("missing", n, len(ds)); continue
    rs = [rel(d) for d in ds]
    singles.append(st.mean(rrmse(d, TRUTH[n]) for d in ds))
    m3 = [st.mean(x) for x in zip(*rs)]; avg3.append(rrmse(m3, TRUTH[n]))
    avg2.append(st.mean(rrmse([st.mean(x) for x in zip(rs[i], rs[j])], TRUTH[n]) for i, j in itertools.combinations(range(3), 2)))
    med3.append(rrmse([st.median(x) for x in zip(*rs)], TRUTH[n]))
    spread.append(100 * max(max(x) - min(x) for x in zip(*rs)))
print(f"n={len(singles)}  one seed {st.mean(singles):.3f}  avg of 2 {st.mean(avg2):.3f}  avg of 3 {st.mean(avg3):.3f}  median of 3 {st.mean(med3):.3f}")
print(f"seed-to-seed spread of a normalized dim: median {st.median(spread):.2f} pts, mean {st.mean(spread):.2f}, max {max(spread):.2f}")
