"""How much do noise-like artifacts change run 5's measured dims?  Per mesh: AABB (stage 3),
components, trimmed extents from surface samples, Taubin-smoothed extents, best yaw."""
import json, sys
import numpy as np, trimesh
from common import *

rows = []
for n in NAMES:
    m = load_mesh(RUN5_GLB[n])
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)  # weld UV-seam duplicates
    ext = m.extents.tolist()
    comps = m.split(only_watertight=False)
    areas = np.array([c.area for c in comps]); big = comps[int(areas.argmax())]
    pts, _ = trimesh.sample.sample_surface(m, 300000, seed=0)
    trims = {}
    for q in (0.1, 0.5, 1.0):
        lo, hi = np.percentile(pts, [q, 100 - q], axis=0); trims[q] = (hi - lo).tolist()
    sm = m.copy(); trimesh.smoothing.filter_taubin(sm, lamb=0.5, nu=-0.53, iterations=20)
    # yaw about Y (up): min footprint area
    best = None
    for a in np.radians(np.arange(-45, 45, 0.5)):
        c, s_ = np.cos(a), np.sin(a)
        x = pts[:, 0] * c - pts[:, 2] * s_; z = pts[:, 0] * s_ + pts[:, 2] * c
        area = (x.max() - x.min()) * (z.max() - z.min())
        if best is None or area < best[0]: best = (area, np.degrees(a), [x.max() - x.min(), pts[:, 1].max() - pts[:, 1].min(), z.max() - z.min()])
    r = dict(name=n, ext=ext, rr=rrmse(ext, TRUTH[n]), ncomp=len(comps), big_share=float(areas.max() / areas.sum()),
             rr_big=rrmse(big.extents, TRUTH[n]), rr_sm=rrmse(sm.extents, TRUTH[n]),
             **{f"rr_trim{q}": rrmse(trims[q], TRUTH[n]) for q in trims},
             trim_shrink={str(q): [round(1 - a / b, 4) for a, b in zip(trims[q], ext)] for q in trims},
             yaw=best[1], rr_yaw=rrmse(best[2], TRUTH[n]), faces=len(m.faces))
    rows.append(r)
    print(f"{n:10s} rr {r['rr']:5.2f} big {r['rr_big']:5.2f} taubin {r['rr_sm']:5.2f} trim.5 {r['rr_trim0.5']:5.2f} trim1 {r['rr_trim1.0']:5.2f} "
          f"yaw {r['yaw']:+5.1f} -> {r['rr_yaw']:5.2f}  comps {r['ncomp']} share {r['big_share']:.3f}", flush=True)
json.dump(rows, open("noise_check.json", "w"), indent=1)
ok = [r for r in rows if r["name"] not in MISMATCH]
for k in ("rr", "rr_big", "rr_sm", "rr_trim0.1", "rr_trim0.5", "rr_trim1.0", "rr_yaw"):
    print(f"{k:11s} all50 {mean(r[k] for r in rows):5.3f}  w/o mismatches {mean(r[k] for r in ok):5.3f}")
