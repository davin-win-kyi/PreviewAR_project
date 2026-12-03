"""Gather every run 6 number for the write-up -> report6.json (also copied to run6_tests/results)."""
import json, statistics as st, shutil
from pathlib import Path
from common import *
from score6 import arm, compare, mean_dims

T6 = ROOT / "rrmse_study/run6_tests"
S1, S2 = 6007071, 22
A = {(v, s): arm(v, s) for v in ("orig", "origf", "scunet", "nlm", "v21", "v21f") for s in (S1, S2)}
full = lambda a: len(a) == 50
mean_rr = lambda a, names=NAMES: st.mean(rrmse(a[n], TRUTH[n]) for n in names if n in a)
OK = [n for n in NAMES if n not in MISMATCH]
R = {}

# ---- arms vs control (paired, same seed)
LAB = {"scunet": "SCUNet-denoised images", "nlm": "Non-local-means-denoised images", "v21": "Hunyuan3D-2.1 (shape)", "v21f": "Hunyuan3D-2.1, floors removed"}
R["arms"] = []
for v in ("scunet", "nlm", "v21", "v21f"):
    for s in (S1, S2):
        ctl = A[("origf", s)] if v == "v21f" and full(A[("origf", s)]) else A[("orig", s)]
        if not full(A[(v, s)]) or not full(ctl): continue
        c = compare(A[(v, s)], ctl); c47 = compare(A[(v, s)], ctl, OK)
        R["arms"].append(dict(key=v, label=LAB[v], seed=s, **{k: round(x, 4) if isinstance(x, float) else x for k, x in c.items()},
                              mean_ok=round(c47["a"], 4), control_ok=round(c47["b"], 4)))
if full(A[("orig", S2)]):
    c = compare(A[("orig", S2)], A[("orig", S1)])
    R["seed_noise"] = {k: round(x, 4) if isinstance(x, float) else x for k, x in c.items()}
R["control"] = {str(s): round(mean_rr(A[("orig", s)]), 4) for s in (S1, S2) if full(A[("orig", s)])}
R["control_ok"] = {str(s): round(mean_rr(A[("orig", s)], OK), 4) for s in (S1, S2) if full(A[("orig", s)])}
# seed-averaged (two seeds) for each model
for v in ("orig", "origf", "v21", "v21f", "scunet"):
    if full(A[(v, S1)]) and full(A[(v, S2)]):
        m = mean_dims(A[(v, S1)], A[(v, S2)])
        R.setdefault("two_seed_avg", {})[v] = round(mean_rr(m), 4)
        R.setdefault("two_seed_mean", {})[v] = round(st.mean([mean_rr(A[(v, S1)]), mean_rr(A[(v, S2)])]), 4)
        R.setdefault("two_seed_mean_ok", {})[v] = round(st.mean([mean_rr(A[(v, S1)], OK), mean_rr(A[(v, S2)], OK)]), 4)

# ---- floors found by the clean-up pass
R["floors"] = {}
for f in sorted(Path("jobs").glob("*f_s*.out.jsonl")):
    rs = [json.loads(l) for l in open(f)]
    R["floors"][f.name.replace(".out.jsonl", "")] = [r["id"].split("|")[0] for r in rs if r["floor"]["removed"]]

# ---- stage 3 (Blender) numbers where run
R["stage3"] = {}
for p in sorted((T6 / "results").glob("stage3_*.json")):
    R["stage3"][p.stem.replace("stage3_", "")] = round(json.load(open(p))["summary"]["mean_relative_rmse_percent"], 4)

# ---- mesh clean-up ("3D denoising") on run 5's meshes
nc = json.load(open("noise_check.json"))
lab = [("rr", "Run 5 as generated (stage 3's box)"), ("rr_sm", "Taubin smoothing, 20 passes"),
       ("rr_trim0.1", "Ignore the outermost 0.1% of the surface"), ("rr_trim0.5", "Ignore the outermost 0.5%"),
       ("rr_trim1.0", "Ignore the outermost 1%"), ("rr_yaw", "Straighten (rotate to the tightest box)"),
       ("rr_big", "Keep only the largest piece")]
R["cleanup"] = [dict(key=k, label=l, all=round(mean(r[k] for r in nc), 3), ok=round(mean(r[k] for r in nc if r["name"] not in MISMATCH), 3)) for k, l in lab]
R["cleanup_rotated"] = [r["name"] for r in nc if abs(r["yaw"]) > 1]
R["cleanup_multi"] = {r["name"]: [r["ncomp"], round(r["big_share"], 3)] for r in nc if r["ncomp"] > 1}
R["seed_avg"] = json.load(open("seed_avg.json")) if Path("seed_avg.json").exists() else None

# ---- image noise and denoising
R["psnr"] = json.load(open(T6 / "results/denoise_psnr.json"))

# ---- depth probe
dp = json.load(open("depthpro_dims.json"))
cats = sorted({n.split("#")[0] for n in NAMES})
R["depth"] = dict(all=round(mean(dp[n]["rr"] for n in NAMES), 3), run5=round(mean_rr(A[("orig", S1)]), 3),
                  cats=[dict(cat=c, run5=round(mean(rrmse(A[("orig", S1)][n], TRUTH[n]) for n in NAMES if n.startswith(c + "#")), 3),
                             depth=round(mean(dp[n]["rr"] for n in NAMES if n.startswith(c + "#")), 3)) for c in cats],
                  beds={n: dict(truth=rel(TRUTH[n]), run5=rel(A[("orig", S1)][n]), depth=rel(dp[n]["dims"])) for n in NAMES if n.startswith("bed")})

# ---- categories and products
def catmeans(a):
    return {c: round(mean(rrmse(a[n], TRUTH[n]) for n in NAMES if n.startswith(c + "#")), 3) for c in cats} if full(a) else None
R["cats"] = {"run5": catmeans(A[("orig", S1)]), "v21": catmeans(A[("v21", S1)]), "v21f": catmeans(A[("v21f", S1)]),
             "v21_s22": catmeans(A[("v21", S2)]), "v21f_s22": catmeans(A[("v21f", S2)]), "orig_s22": catmeans(A[("orig", S2)])}
idx = {r["name"]: r for r in json.load(open(RUN5 / "impainted_images.json"))["impainted_images"]}
R["products"] = []
for n in NAMES:
    p = dict(name=n, slug=n.replace("#", "-"), listing=TRUTH[n], truth_rel=[round(x, 4) for x in rel(TRUTH[n])],
             input=idx[n].get("run5_input", {}).get("source", ""), mismatch=n in MISMATCH)
    for key, (v, s) in {"run5": ("orig", S1), "v21": ("v21", S1), "v21_s22": ("v21", S2), "orig_s22": ("orig", S2),
                        "scunet": ("scunet", S1), "scunet_s22": ("scunet", S2), "nlm": ("nlm", S1),
                        "v21f": ("v21f", S1), "v21f_s22": ("v21f", S2)}.items():
        if n in A[(v, s)]:
            p[key] = dict(rel=[round(x, 4) for x in rel(A[(v, s)][n])], rr=round(rrmse(A[(v, s)][n], TRUTH[n]), 3))
    R["products"].append(p)

# ---- textures
tex = [json.loads(l) for l in open(T6 / "results/tex_scores6.jsonl")]
sharp = {(json.loads(l)["product"], json.loads(l)["variant"]): json.loads(l)["far_side_gradient"] for l in open(T6 / "results/tex_sharp.jsonl")}
TL = {"T0": "The app (turbo paint model)", "T1": "Full (non-turbo) 2.0 paint model", "T2": "T0 + views upscaled 4x",
      "T3": "T0 + photo baked in", "T4": "T2 + T3, 4096 px texture", "T5": "T4 with the photo's own colours",
      "T6": "Hunyuan3D-2.1 PBR paint model"}
R["tex"] = [dict(v=v, label=TL[v], lpips=round(mean(r["lpips"] for r in tex if r["variant"] == v), 4),
                 ssim=round(mean(r["ssim"] for r in tex if r["variant"] == v), 4), psnr=round(mean(r["psnr"] for r in tex if r["variant"] == v), 3),
                 sharp=round(mean(sharp[(r["product"], v)] for r in tex if r["variant"] == v), 3)) for v in TL]
R["tex_products"] = {p: {r["variant"]: round(r["lpips"], 4) for r in tex if r["product"] == p} for p in sorted({r["product"] for r in tex})}
pt = [json.loads(l) for l in open("jobs/paint_T6.out.jsonl")]
R["paint21"] = dict(sec=round(mean(r["sec"] for r in pt), 1), peak_gb=round(max(r["peak_gb"] for r in pt), 2))
sh = [json.loads(l) for l in open(f"jobs/v21_s{S1}.out.jsonl") if "sec" in l]
R["shape21"] = dict(sec=round(mean(r["sec"] for r in sh), 1), peak_gb=round(max(r["peak_gb"] for r in sh), 2), n=len(sh))
json.dump(R, open("report6.json", "w"), indent=1)
shutil.copy("report6.json", T6 / "results/report6.json")
print(json.dumps({k: R[k] for k in ("arms", "control", "two_seed_avg", "two_seed_mean", "stage3", "cats", "shape21", "paint21") if k in R}, indent=1)[:3000])
