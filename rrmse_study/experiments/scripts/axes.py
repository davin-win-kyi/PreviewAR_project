"""Per-axis analysis of run 3 meshes: AABB in the GLB frame, best yaw-aligned box, image aspect."""
import json, math
from pathlib import Path
import numpy as np, trimesh
ROOT = Path("/home/davin123/PreviewAR_project")
SP = Path(__file__).resolve().parent.parent
ev = json.load(open(ROOT / "paper_benchmarks/run#3/scale_eval.json"))["items"]
items2d = {r["name"]: r for r in json.load(open(SP / "viewer/items_2d.json"))}
meshes = json.load(open(ROOT / "cache/mesh_outputs/meshes.json"))
meshes = meshes["meshes"] if isinstance(meshes, dict) else meshes

def rrmse(g, t):
    g = sorted(g, reverse=True); t = sorted(t, reverse=True)
    g = [x / g[0] for x in g]; t = [x / t[0] for x in t]
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)

out = {}
for n, e in ev.items():
    glb = ROOT / "backblaze_glbs/Run#3/glbs" / f"{e['description'] if False else ''}"
    p = Path(e["path_to_glb"])
    if not p.exists():
        cand = list((ROOT / "backblaze_glbs/Run#3/glbs").glob(f"*__{n}.glb"))
        p = cand[0]
    m = trimesh.load(p, force="mesh")
    v = np.asarray(m.vertices)
    ext = v.max(0) - v.min(0)  # x, y(up), z
    # best yaw: minimise footprint area over x-z
    xz = v[:, [0, 2]]
    hull = xz[trimesh.convex.convex_hull(np.c_[xz, np.zeros(len(xz))], qhull_options="QJ").vertices][:, :2] if False else xz
    best = None
    for a in np.arange(-45, 45.01, 0.5):
        r = math.radians(a)
        R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]])
        q = xz @ R.T
        d = q.max(0) - q.min(0)
        area = d[0] * d[1]
        if best is None or area < best[0]:
            best = (area, a, d)
    _, ang, dxz = best
    truth = list(e["actual_absolute"].values())
    obb = [dxz[0], ext[1], dxz[1]]
    asp_img = items2d[n]["aspect_in"]  # cutout width / height
    out[n] = dict(ext=ext.round(4).tolist(), yaw=ang, obb=[round(x, 4) for x in obb],
                  rr_aabb=rrmse(ext, truth), rr_obb=rrmse(obb, truth), rr_bench=e["metrics"]["relative_rmse_percent"],
                  img_aspect=asp_img, mesh_front_aspect=ext[0] / ext[1], truth=truth)
json.dump(out, open("axes.json", "w"), indent=1)
rows = sorted(out.items(), key=lambda kv: -kv[1]["rr_bench"])
print(f"{'name':11s} {'bench':>6s} {'aabb':>6s} {'obb':>6s} {'yaw':>5s}  ext(x,y,z)                 imgW/H meshX/Y  truth")
for n, o in rows:
    print(f"{n:11s} {o['rr_bench']:6.2f} {o['rr_aabb']:6.2f} {o['rr_obb']:6.2f} {o['yaw']:5.1f}  {str([round(x,3) for x in o['ext']]):26s} {o['img_aspect']:6.3f} {o['mesh_front_aspect']:6.3f}  {[round(t,1) for t in o['truth']]}")
import statistics as st
print("mean bench", st.mean(o["rr_bench"] for o in out.values()), "aabb", st.mean(o["rr_aabb"] for o in out.values()), "obb", st.mean(o["rr_obb"] for o in out.values()))
