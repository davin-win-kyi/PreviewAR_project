"""Two-image average: per product, the mean of the sorted, max-normalised proportions of run 6's 2.1 mesh
(current input) and the run 7 mesh (new input), compared with each alone. No dimensions are used to combine.
usage: score_avg.py ARM   (e.g. d2f)"""
import statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, TRUTH, MISMATCH, rrmse, rel
from score7 import arm, boot_ci, T6, SEEDS
v = sys.argv[1]
for s in SEEDS:
    a6, a7 = arm("v21f", s, T6), arm(v, s)
    rows = []
    for n in NAMES:
        p6, p7 = rel(a6[n]), rel(a7[n])
        avg = [(x + y) / 2 for x, y in zip(p6, p7)]
        rows.append((n, rrmse(a6[n], TRUTH[n]), rrmse(a7[n], TRUTH[n]), rrmse(avg, TRUTH[n])))
    m = lambda i, keep=lambda n: True: st.mean(r[i] for r in rows if keep(r[0]))
    d = [r[3] - r[1] for r in rows]; lo, hi = boot_ci(d)
    nm = lambda n: n not in MISMATCH
    print(f"seed {s}: run 6 {m(1):.3f}%  {v} {m(2):.3f}%  average of both {m(3):.3f}%  (average vs run 6 {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}])"
          f" | w/o mismatches: {m(1, nm):.3f} / {m(2, nm):.3f} / {m(3, nm):.3f}")
