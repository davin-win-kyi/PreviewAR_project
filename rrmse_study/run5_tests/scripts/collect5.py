"""Gather every run 5 result into report5.json for the page (numbers only; prose is added by build5.py)."""
import json, math, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, NAMES, rrmse, rel, load_old, load

R5 = Path(__file__).resolve().parent
RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
old = load_old()
new = load(sorted((R5 / "runs").glob("*.out.jsonl")))
out = {}


def mean_over(v, s, names=NAMES):
    vals = [rrmse(new.get((n, v, s)) or old.get((n, v, s)), TRUTH[n]) for n in names if (n, v, s) in new or (n, v, s) in old]
    return (st.mean(vals), len(vals)) if vals else (None, 0)


# ---- camera angle of run 3's images (outline fit on the seed-11 mesh) vs that mesh's RRMSE
views = {json.loads(l)["id"].split("|")[0]: json.loads(l) for l in open(R5 / "runs/views_gemini.out.jsonl")}
fold = lambda a: abs(((a + 45) % 90) - 45)
items = []
for n in NAMES:
    v = views.get(n); e = old.get((n, "prep", 11))
    if v is None or e is None:
        continue
    f = fold(v["azim"])
    g = 0 if f < 15 else (1 if f < 30 else 2)
    items.append({"name": n, "fold": f, "elev": v["elev"], "iou": v["iou"], "rrmse": round(rrmse(e, TRUTH[n]), 3), "group": g})
labels = ["Square-on (under 15° off a side)", "Angled 15–30°", "Diagonal 30–45°"]
out["views"] = {"items": items, "groups": [{"label": labels[g], "n": len([i for i in items if i["group"] == g]),
                                            "mean": st.mean(i["rrmse"] for i in items if i["group"] == g)} for g in range(3)]}

# ---- listing photo vs Gemini image (two seeds each)
pvg = json.load(open(R5 / "photo_vs_gemini.json"))
choice = json.load(open(R5 / "photo_choice.json"))
by = {}
for r in pvg:
    by.setdefault(r["name"], []).append(r)
rows = []
for n, rs in by.items():
    a = st.mean(r["gemini"] for r in rs); b = st.mean(r["photo"] for r in rs)
    note = "listing photo passes the clean-shot check: used in run 5" if n in choice else "listing photo isn't a clean shot (stage 1 keeps Gemini's image)"
    rows.append({"name": n, "a": round(a, 3), "b": round(b, 3), "used": n in choice, "note": note})
extra = load([R5 / "runs/photo_extra.out.jsonl"])
diag = {}
for (n, v, s), e in extra.items():
    diag.setdefault(n, {})[s] = rrmse(e, TRUTH[n])
out["photo_vs_gemini"] = {"rows": rows,
                          "mean_gemini": st.mean(r["a"] for r in rows), "mean_photo": st.mean(r["b"] for r in rows),
                          "rule_rows": [r for r in rows if r["used"]],
                          "diagrams": {n: {"diagram": d, "gemini": {11: rrmse(old[(n, "prep", 11)], TRUTH[n]), 22: rrmse(new[(n, "base", 22)], TRUTH[n])}} for n, d in diag.items()}}

# ---- models and settings (mean over the 50 products)
model_rows = []
for label, v, s, note in [("DiT v2.0, the app's model (seed 11)", "prep", 11, "prepared images, as run 4"),
                          ("DiT v2.0 (seed 22)", "base", 22, ""),
                          ("DiT v2.0 (run 3's seed)", "prep", 6007071, "47 products ran with this seed"),
                          ("DiT v2.0-fast (seed 11)", "fast", 11, "guidance-distilled"),
                          ("DiT v2.0-turbo, 5 steps (seed 11)", "turbo", 11, "step-distilled, FlashVDM decoder"),
                          ("Hunyuan3D-2mini turbo (seed 11)", "mini", 11, ""),
                          ("Hunyuan3D-2mini turbo (seed 22)", "mini", 22, ""),
                          ("Mirrored input image (seed 11)", "mirror", 11, "photo flipped left to right")]:
    m, k = mean_over(v, s)
    if m is not None:
        model_rows.append({"label": label, "mean": round(m, 3), "n": k, "note": note})
out["models"] = model_rows

# most typical of three meshes (two seeds and the mirrored image): the one nearest the median proportions
def _lr(e):
    r = rel(e); return [math.log(r[1]), math.log(r[2])]
picks = []
for n in NAMES:
    c = [new.get((n, "base", 22)), old.get((n, "prep", 11)), new.get((n, "mirror", 11))]
    if any(x is None for x in c):
        continue
    L = [_lr(e) for e in c]
    med = [st.median(x[i] for x in L) for i in (0, 1)]
    k = min(range(3), key=lambda i: math.hypot(L[i][0] - med[0], L[i][1] - med[1]))
    picks.append(rrmse(c[k], TRUTH[n]))
out["consensus"] = st.mean(picks) if len(picks) == 50 else None

# floater removal: how many meshes it changed
nf = []
for f in (R5 / "runs").glob("*.out.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if "ext_nf" in r and "ext" in r:
            d = max(abs(a - b) / b for a, b in zip(r["ext_nf"], r["ext"]))
            nf.append((r["id"], d))
chg = []
for f in (R5 / "runs").glob("*.out.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if "ext_nf" in r and "ext" in r and max(abs(a - b) / b for a, b in zip(r["ext_nf"], r["ext"])) > 0.005:
            n = r["id"].split("|")[0]
            chg.append({"id": r["id"], "before": round(rrmse(r["ext"], TRUTH[n]), 2), "after": round(rrmse(r["ext_nf"], TRUTH[n]), 2)})
out["floaters"] = {"meshes": len(nf), "changed": chg}

# ---- multi-view test
mv = {}
for p in (R5 / "mv/mv.out.jsonl", R5 / "runs/mvfront_single.out.jsonl"):
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            if "ext" in r:
                o, sname, s = r["id"].split("|")
                mv.setdefault((o, sname), []).append(r["ext"])
scenes = json.load(open(R5 / "mv/renders/meta_mv.json")) if (R5 / "mv/renders/meta_mv.json").exists() else {}
dims = {v["object"]: v["dims_in"] for v in scenes.values()}
cells = []
for (o, sname), exts in mv.items():
    if o in dims:
        cells.append({"object": o, "set": sname, "v": round(st.mean(rrmse(e, dims[o]) for e in exts), 3), "n": len(exts)})
out["mv"] = {"cells": cells, "dims": dims}

# ---- geometry and texture fidelity
if (R5 / "runs/geo_scores.jsonl").exists():
    out["geo"] = [json.loads(l) for l in open(R5 / "runs/geo_scores.jsonl")]
if (R5 / "runs/tex_scores.jsonl").exists():
    out["tex"] = [json.loads(l) for l in open(R5 / "runs/tex_scores.jsonl")]
if (R5 / "runs/tex_sharp.jsonl").exists():
    out["tex_sharp"] = [json.loads(l) for l in open(R5 / "runs/tex_sharp.jsonl")]

# ---- run 5 (stage 3) vs run 4
def stage3(p):
    d = json.load(open(p))
    return {n: {"rrmse": v["metrics"]["relative_rmse_percent"], "rel": list(v["glb_relative"].values()), "glb": v["path_to_glb"]}
            for n, v in d["items"].items() if "metrics" in v}, d["summary"]
if (RS / "run5/scale_eval.json").exists():
    r4, s4 = stage3(RS / "run4_prepared/scale_eval.json")
    r5, s5 = stage3(RS / "run5/scale_eval.json")
    out["run5"] = {"run4": r4, "run5": r5, "summary4": s4, "summary5": s5}
    mism = ("bed#2", "lamp#4", "shelf#3")
    out["run5"]["mean_wo_mismatch"] = st.mean(v["rrmse"] for n, v in r5.items() if n not in mism)
    out["run5"]["mean4_wo_mismatch"] = st.mean(v["rrmse"] for n, v in r4.items() if n not in mism)
    out["run5"]["n_wo_mismatch"] = len([n for n in r5 if n not in mism])

json.dump(out, open(R5 / "report5.json", "w"), indent=1)
print("wrote report5.json:", list(out))
