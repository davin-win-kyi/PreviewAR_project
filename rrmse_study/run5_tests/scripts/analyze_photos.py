"""RRMSE of meshes generated from each usable listing photo vs run 3's Gemini image, and simple
dims-blind ways to choose or combine them (by the camera angle each photo was taken from).

usage: analyze_photos.py prep.json photo_results.jsonl views.jsonl [out.json]
"""
import json, math, sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, rrmse, rel, load_old

prep = json.load(open(sys.argv[1]))
res = {}
for l in open(sys.argv[2]):
    if l.strip():
        r = json.loads(l)
        if "ext" in r:
            n, v, s = r["id"].split("|"); res[(n, v, int(s))] = r["ext"]
views = {}
for l in open(sys.argv[3]):
    if l.strip():
        r = json.loads(l); views[r["id"]] = r
old = load_old()


def informativeness(elev, azim):
    """How much of the depth a view shows: best at 45 degrees round and 15-45 degrees up (Blender test)."""
    a = abs(((azim + 45) % 90) - 45)  # 0 = square-on to a side, 45 = diagonal
    side = math.sin(math.radians(2 * a))
    up = 1.0 if 15 <= elev <= 45 else (0.7 if elev >= 5 else 0.5)
    return round(0.25 + side * up, 3)


rows = []
for name, photos in prep.items():
    cands = []
    g = old.get((name, "prep", 11))
    if g is not None:
        vw = views.get(f"{name}|gemini")
        cands.append({"src": "gemini", "ext": g, "info": informativeness(vw["elev"], vw["azim"]) if vw else None,
                      "pose": (vw["elev"], vw["azim"]) if vw else None})
    for r in photos:
        if not r.get("usable"): continue
        e = res.get((name, f"photo{r['k']}", 11))
        if e is None: continue
        vw = views.get(f"{name}|photo{r['k']}")
        cands.append({"src": f"photo{r['k']}", "ext": e, "info": informativeness(vw["elev"], vw["azim"]) if vw else None,
                      "pose": (vw["elev"], vw["azim"]) if vw else None})
    if not cands: continue
    for c in cands:
        c["rrmse"] = round(rrmse(c["ext"], TRUTH[name]), 2)
    best_view = max(cands, key=lambda c: c["info"] or 0)
    med = [1.0] + [st.median(rel(c["ext"])[i] for c in cands) for i in (1, 2)]
    w = [c["info"] or 0.1 for c in cands]
    wmean = [1.0] + [sum(wi * rel(c["ext"])[i] for wi, c in zip(w, cands)) / sum(w) for i in (1, 2)]
    rows.append({"name": name, "n": len(cands), "cands": cands,
                 "gemini": cands[0]["rrmse"] if cands[0]["src"] == "gemini" else None,
                 "best_view": best_view["rrmse"], "best_view_src": best_view["src"],
                 "median": round(rrmse(med, TRUTH[name]), 2), "wmean": round(rrmse(wmean, TRUTH[name]), 2),
                 "oracle": min(c["rrmse"] for c in cands)})

multi = [r for r in rows if r["n"] > 1 and r["gemini"] is not None]
print(f"{len(rows)} products with candidates, {len(multi)} with a usable listing photo besides Gemini's image")
for r in rows:
    cs = "  ".join(f"{c['src']}:{c['rrmse']}" + (f"(e{c['pose'][0]:.0f},a{c['pose'][1]:.0f},i{c['info']})" if c['pose'] else "") for c in r["cands"])
    print(f"{r['name']:11s} gem {r['gemini']}  best-view {r['best_view']} [{r['best_view_src']}]  median {r['median']}  wmean {r['wmean']} | {cs}")
if multi:
    for k in ("gemini", "best_view", "median", "wmean", "oracle"):
        print(f"  mean over {len(multi)} multi-photo products, {k:9s}: {st.mean(r[k] for r in multi):.2f}%")
if len(sys.argv) > 4:
    json.dump(rows, open(sys.argv[4], "w"), indent=1)
