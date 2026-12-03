"""Per-axis errors of Hunyuan's meshes for the lens/viewpoint renders (true dims known)."""
import json, math, statistics as st, collections
from pathlib import Path
D = Path(__file__).resolve().parent
meta = json.loads((D / "out/meta.json").read_text())
def rrmse(g, t):
    g = sorted(g, reverse=True); t = sorted(t, reverse=True)
    g = [x / g[0] for x in g]; t = [x / t[0] for x in t]
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)
rows = collections.defaultdict(list)
for ln in [l for f in ("jobs.out.jsonl", "jobs_elev.out.jsonl") if (D / f).exists() for l in (D / f).read_text().splitlines() if l.strip()]:
    r = json.loads(ln); key, _, seed = r["id"].split("|")
    m = meta[key]; W, Dp, H = m["dims_in"]            # Blender: x = width, y = depth, z = height
    x, y, z = r["ext"]                                 # Hunyuan: x = width, y = up, z = depth
    rows[(m["object"], m["view"], m["lens"])].append(dict(
        rr=rrmse([x, y, z], [W, Dp, H]), wh=(x / y) / (W / H) - 1, dh=(z / y) / (Dp / H) - 1))
print(f"{'object':9s} {'view':7s} {'lens':>4s}  {'RRMSE':>6s}  {'W:H err':>8s} {'D:H err':>8s}  n")
for k in sorted(rows):
    v = rows[k]
    print(f"{k[0]:9s} {k[1]:7s} {k[2]:4d}  {st.mean(r['rr'] for r in v):6.2f}  {100*st.mean(r['wh'] for r in v):+7.1f}% {100*st.mean(r['dh'] for r in v):+7.1f}%  {len(v)}")
for f, name in ((lambda k: k[2], "lens"), (lambda k: k[1], "view")):
    g = collections.defaultdict(list)
    for k, v in rows.items(): g[f(k)] += v
    print(name, {kk: (round(st.mean(r['rr'] for r in vv), 2), f"|D:H| {100*st.mean(abs(r['dh']) for r in vv):.1f}%", f"|W:H| {100*st.mean(abs(r['wh']) for r in vv):.1f}%", len(vv)) for kk, vv in sorted(g.items())})
