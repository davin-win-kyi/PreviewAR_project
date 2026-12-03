"""Split each run 3 product's error into visible (width:height) and hidden (depth) parts."""
import json, math, statistics as st, itertools
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project")
ax = json.load(open("axes.json"))
idx = json.load(open(ROOT / "cache/outputs_preprocessing/impainted_images.json"))["impainted_images"]
dims = {r["name"]: r["standardized_dimensions"] for r in idx}

def rr(g, t):
    g = sorted(g, reverse=True); t = sorted(t, reverse=True)
    g = [x / g[0] for x in g]; t = [x / t[0] for x in t]
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)

rows = []
for n, o in ax.items():
    x, y, z = o["ext"]
    d = dims[n]
    # physical assignment: h -> y (height); l/w -> x/z by smallest per-axis log error
    W, D = min([(d["l"], d["w"]), (d["w"], d["l"])],
               key=lambda wd: abs(math.log((x / y) / (wd[0] / d["h"]))) + abs(math.log((z / y) / (wd[1] / d["h"]))))
    H = d["h"]
    base = rr([x, y, z], [W, H, D])
    depth_ok = rr([x, y, y * D / H], [W, H, D])
    vis_ok = rr([y * W / H, y, z], [W, H, D])
    rows.append((n, base, depth_ok, vis_ok, x / y, W / H, z / y, D / H, (W, H, D)))
rows.sort(key=lambda r: -r[1])
print(f"{'name':11s} {'now':>6s} {'depthOK':>7s} {'visOK':>6s}   W/H mesh vs list        D/H mesh vs list     listing W,H,D")
for r in rows:
    print(f"{r[0]:11s} {r[1]:6.2f} {r[2]:7.2f} {r[3]:6.2f}   {r[4]:5.2f} {r[5]:5.2f} ({100*(r[4]/r[5]-1):+4.0f}%)   {r[6]:5.2f} {r[7]:5.2f} ({100*(r[6]/r[7]-1):+4.0f}%)  {[round(v,1) for v in r[8]]}")
print("mean now %.2f | depth right %.2f | W:H right %.2f" % (st.mean(r[1] for r in rows), st.mean(r[2] for r in rows), st.mean(r[3] for r in rows)))
print("median |W:H err| %.1f%%  median |D:H err| %.1f%%" % (st.median(abs(r[4]/r[5]-1)*100 for r in rows), st.median(abs(r[6]/r[7]-1)*100 for r in rows)))
print("mean signed log D err %.3f (pos = too deep)" % st.mean(math.log(r[6]/r[7]) for r in rows))
json.dump({r[0]: {"W": r[8][0], "H": r[8][1], "D": r[8][2]} for r in rows}, open("assign.json", "w"), indent=1)
