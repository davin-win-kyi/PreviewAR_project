"""Gather every result of the proportion study into report_data.json for the page."""
import json, math, statistics as st, collections, random
from pathlib import Path
from score import load, rrmse, TRUTH, SEEDS, AX
from ensemble import medoid, median_props, prop
from analyze import OUTS, paired, table

RR = Path(__file__).resolve().parent
ROOT = Path("/home/davin123/PreviewAR_project")
res = load(*[RR / o for o in OUTS])
by = table(res)

def rel(ext):
    return [round(x, 4) for x in prop(ext)]

names = sorted(TRUTH)
idx = {r["name"]: r for r in json.load(open(ROOT / "cache/outputs_preprocessing/impainted_images.json"))["impainted_images"]}
ev3 = json.load(open(ROOT / "paper_benchmarks/run#3/scale_eval.json"))["items"]
sil = json.load(open(RR / "sil_test.json"))

# ---- variants (all at seed 11, paired with the prepared image at seed 11)
VARIANTS = [
    ("raw", "Run 3's input", "Gemini's image with Hunyuan3D-2's own background removal, as in runs 1 to 3."),
    ("up2x", "2x upscale", "Lanczos 2x upscale plus a light unsharp mask. Hunyuan3D-2 then shrinks it 4x with cubic resampling."),
    ("aa512", "Resample to 512 px", "Area-averaged downsample to the 512 px size the model works at, so its own cubic resize does nothing."),
    ("sharp", "Sharpen", "The 512 px image plus an unsharp mask (sigma 1 px, amount 0.8)."),
    ("clahe", "Local contrast", "CLAHE on the lightness channel of the product (clip 2.0, 8 x 8 tiles)."),
    ("tone", "Tone stretch", "The product's 1st to 99th percentile brightness stretched to 3% to 94%, so white surfaces stand apart from the white background."),
    ("bilateral", "Smooth texture", "Bilateral filter (9 px, color sigma 35): flattens wood grain and fabric while keeping edges and shading."),
    ("soft", "Soft matte edge", "Alpha edge blurred by 1.5 px, closer to the soft edges of Hunyuan3D-2's own cutouts."),
    ("g75s50", "Guidance 7.5, 50 steps", "Generation setting, not an image change: the library defaults instead of the app's 5 and 30."),
]
base = ("prep", 11)
variants = []
for vid, label, desc in VARIANTS:
    p = paired(by, base, (vid, 11))
    if not p: continue
    n, ma, mb, d, lo, hi, nb, nw = p
    variants.append(dict(id=vid, label=label, desc=desc, n=n, base=round(ma, 3), mean=round(mb, 3), diff=round(d, 3),
                         lo=round(lo, 3), hi=round(hi, 3), better=nb, worse=nw))

# seed effect and cutout effect (same seed)
s0 = {n: SEEDS[n]["seed"] for n in names}
def mean_of(var, seedmap):
    v = [by[(var, seedmap[n])][n] for n in names if n in by.get((var, seedmap[n]), {})]
    return (round(st.mean(v), 3), len(v)) if v else (None, 0)
by_s0 = collections.defaultdict(dict)
for (n, var, s), e in res.items():
    if s == s0[n]: by_s0[var][n] = rrmse(e, TRUTH[n])
common = sorted(set(by_s0["raw"]) & set(by_s0["prep"]) & set(by[("prep", 11)]) & set(by.get(("raw", 11), {})))
seed_stats = dict(
    n=len(common),
    raw_s0=round(st.mean(by_s0["raw"][n] for n in common), 3), prep_s0=round(st.mean(by_s0["prep"][n] for n in common), 3),
    raw_s11=round(st.mean(by[("raw", 11)][n] for n in common), 3), prep_s11=round(st.mean(by[("prep", 11)][n] for n in common), 3),
    mean_abs_seed_diff_prep=round(st.mean(abs(by_s0["prep"][n] - by[("prep", 11)][n]) for n in common), 3),
    mean_abs_seed_diff_raw=round(st.mean(abs(by_s0["raw"][n] - by[("raw", 11)][n]) for n in common), 3),
)

# ---- consensus over every candidate mesh of a product (all variants and seeds)
cands = collections.defaultdict(list)
for (n, var, s), e in res.items():
    cands[n].append(e)
cons = []
for n in names:
    c = cands[n]
    errs = [rrmse(e, TRUTH[n]) for e in c]
    cons.append(dict(name=n, k=len(c), single=st.mean(errs), medoid=errs[medoid(c)], median=rrmse(median_props(c), TRUTH[n]), oracle=min(errs), worst=max(errs)))
consensus = dict(k=round(st.mean(c["k"] for c in cons), 1), single=round(st.mean(c["single"] for c in cons), 3),
                 medoid=round(st.mean(c["medoid"] for c in cons), 3), median=round(st.mean(c["median"] for c in cons), 3),
                 oracle=round(st.mean(c["oracle"] for c in cons), 3))

# ---- runs 1-3 matched by listed dimensions
def key(d): return tuple(sorted(round(float(x), 1) for x in d))
runs = {}
for r in (1, 2, 3):
    d = json.load(open(ROOT / f"paper_benchmarks/run#{r}/scale_eval.json"))["items"]
    runs[r] = {key(v["actual_absolute"].values()): v["metrics"]["relative_rmse_percent"] for v in d.values() if "metrics" in v}
runs123 = {}
for n in names:
    k = key(ev3[n]["actual_absolute"].values())
    vals = [runs[r].get(k) for r in (1, 2, 3)]
    runs123[n] = [round(v, 2) if v is not None else None for v in vals]

# ---- run 4 (stage 2 + stage 3 end to end), if present
run4 = {}
r4 = ROOT / "rrmse_study/run4_prepared/scale_eval.json"
if r4.exists():
    import struct
    for v in json.load(open(r4))["items"].values():
        if "metrics" in v:
            b = Path(v["path_to_glb"]).read_bytes(); hn = struct.unpack("<I", b[12:16])[0]
            prm = json.loads(b[20:20 + hn])["meshes"][0]["extras"]["extras"]["params"]
            run4[v["name"]] = dict(rrmse=round(v["metrics"]["relative_rmse_percent"], 3), rel=[round(x, 4) for x in v["glb_relative"].values()],
                                   seed=prm["seed"], rembg=prm["check_box_rembg"])

products = []
for n in names:
    d = idx[n]["standardized_dimensions"]
    t = sorted(TRUTH[n], reverse=True)
    row = dict(name=n, type=idx[n]["object_type"], slug=n.replace("#", "-"),
               listing={k: d[k] for k in ("l", "w", "h")}, truth_rel=[round(x / t[0], 4) for x in t],
               run3=dict(rrmse=round(ev3[n]["metrics"]["relative_rmse_percent"], 3), rel=[round(x, 4) for x in ev3[n]["glb_relative"].values()]),
               runs123=runs123[n], outline=dict(gen=round(sil[n]["iou_gen"], 3), listing=round(sil[n]["iou_listing"], 3)),
               seeds={})
    for (var, s), m in by.items():
        if n in m:
            row["seeds"][f"{var}@{s}"] = round(m[n], 3)
    if n in run4: row["run4"] = run4[n]
    products.append(row)

# ---- camera test
meta = json.loads((RR / "persp/out/meta.json").read_text())
cam = collections.defaultdict(list)
for f in ("jobs.out.jsonl", "jobs_elev.out.jsonl"):
    p = RR / "persp" / f
    if not p.exists(): continue
    for ln in p.read_text().splitlines():
        if not ln.strip(): continue
        r = json.loads(ln); k, _, s = r["id"].split("|"); m = meta[k]
        W, Dp, H = m["dims_in"]; x, y, z = r["ext"]
        cam[k].append(dict(rr=rrmse([x, y, z], [W, Dp, H]), wh=(x / y) / (W / H) - 1, dh=(z / y) / (Dp / H) - 1))
camera = [dict(key=k, object=meta[k]["object"], view=meta[k]["view"], lens=meta[k]["lens"], az=meta[k]["az"], el=meta[k]["el"],
               dims=meta[k]["dims_in"], n=len(v), rrmse=round(st.mean(x["rr"] for x in v), 3),
               dh=round(st.mean(x["dh"] for x in v), 4), wh=round(st.mean(x["wh"] for x in v), 4)) for k, v in sorted(cam.items())]

out = dict(products=products, variants=variants, seed=seed_stats, consensus=consensus, camera=camera,
           run3_mean=round(st.mean(p["run3"]["rrmse"] for p in products), 3),
           run4_mean=round(st.mean(v["rrmse"] for v in run4.values()), 3) if len(run4) == 50 else None,
           outline_listing_better=sum(1 for p in products if p["outline"]["listing"] > p["outline"]["gen"] + 0.005))
(RR / "report_data.json").write_text(json.dumps(out, indent=1))
print("variants:", [(v["id"], v["n"], v["diff"]) for v in variants])
print("seed:", seed_stats); print("consensus:", consensus); print("camera rows:", len(camera), "run4:", len(run4))
