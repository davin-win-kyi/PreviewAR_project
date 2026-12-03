"""Collect every number for the final report from the study's saved results.

Writes rrmse_study/final_report/report_final.json. Reads only files under rrmse_study/
(each run's report and stage 3 output); nothing is regenerated.

Seeds: A = 6007071 (the pipeline's), B = 22. Paired changes are per-product differences
with a 95% bootstrap interval over the 50 products (20,000 resamples, random.Random(0)),
as on the earlier pages.
"""
import json, math, random, statistics
from pathlib import Path

S = Path(__file__).resolve().parents[2]          # rrmse_study/
OUT = S / "final_report/report_final.json"
load = lambda p: json.load(open(S / p))
mean = lambda xs: sum(xs) / len(xs)


def boot(d, n=20000):
    r = random.Random(0)
    m = len(d)
    s = sorted(mean([d[r.randrange(m)] for _ in range(m)]) for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]


def rel(e):
    s = sorted(e, reverse=True)
    return [x / s[0] for x in s]


rr = lambda a, b: 100 * math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / 3)

E = load("experiments/results.json")
R5 = load("run5_tests/results/report5.json")
R6 = load("run6_tests/results/report6.json")
R7 = load("run7_tests/results/report7.json")
R8 = load("run8_tests/results/report8.json")
C8 = load("run8_tests/results/choose8.json")
SE7 = load("run7/scale_eval.json")["items"]
IDX7 = load("run7/impainted_images.json")["impainted_images"]

e_by = {p["name"]: p for p in E["products"]}
r6_by = {p["name"]: p for p in R6["products"]}
idx_by = {r["name"]: r for r in IDX7}

# ---------------------------------------------------------------- products
products = []
for p in R7["products"]:
    n = p["name"]
    src7 = (idx_by[n].get("run7_input") or {}).get("source", "")
    src5 = (idx_by[n].get("run5_input") or {}).get("source", "")
    if src7.startswith("listing drawing"):
        kind = "drawing"
    elif src5.startswith("listing photo"):
        kind = "photo"
    else:
        kind = "gemini"
    se = SE7[n]
    products.append(dict(
        name=n, slug=p["slug"], cat=n.split("#")[0], mismatch=p["mismatch"], listing=p["listing"],
        truth_rel=[round(x, 4) for x in p["truth_rel"]], kind=kind,
        run3=e_by[n]["run3"]["rrmse"], run4=R5["run5"]["run4"][n]["rrmse"],
        run5A=R5["run5"]["run5"][n]["rrmse"], run5B=r6_by[n]["orig_s22"]["rr"],
        run6A=p["run6_6007071"], run6B=p["run6_22"], run7A=p["beds_6007071"], run7B=p["beds_22"],
        run7_pipeline=se["metrics"]["relative_rmse_percent"],
        rel7=[round(se["glb_relative"][k], 4) for k in "abc"],
        mesh_in=[round(se["glb_absolute"][k], 1) for k in "abc"],
    ))
P = {p["name"]: p for p in products}
names = [p["name"] for p in products]
ok = [n for n in names if not P[n]["mismatch"]]
pipeline_gap = max(abs(P[n]["run7_pipeline"] - P[n]["run7A"]) for n in names)

# ---------------------------------------------------------------- runs
RUNS = [
    ("run3", "Run 3", "The paper's last run: Gemini's redraw of the chosen photo, Hunyuan3D-2's own background removal, the Hunyuan3D-2 app.", "run3", None),
    ("run4", "Run 4", "The repository's pipeline as it stood: stage 1's own cutout of Gemini's redraw, the Hunyuan3D-2 app, Blender measurement.", "run4", None),
    ("run5", "Run 5", "The listing photo instead of Gemini's redraw for 12 clean product shots, and stage 2's direct backend with floater removal, a finer grid and 100,000 faces.", "run5A", "run5B"),
    ("run6", "Run 6", "Hunyuan3D-2.1's shape model, with floor slabs removed.", "run6A", "run6B"),
    ("run7", "Run 7 (final)", "Depth-first photo choice for beds: three beds use their listing's dimension drawing.", "run7A", "run7B"),
]
runs = []
for key, label, what, a, b in RUNS:
    row = dict(key=key, label=label, what=what, A=mean([P[n][a] for n in names]), A_nm=mean([P[n][a] for n in ok]))
    if b:
        row.update(B=mean([P[n][b] for n in names]), B_nm=mean([P[n][b] for n in ok]))
    runs.append(row)


def paired(a, b, subset=names):
    d = [P[n][a] - P[n][b] for n in subset]
    lo, hi = boot(d)
    return dict(diff=mean(d), lo=lo, hi=hi, better=sum(x < -0.25 for x in d), worse=sum(x > 0.25 for x in d), n=len(d))


steps = [
    dict(frm="run3", to="run4", seed="A", **paired("run4", "run3")),
    dict(frm="run4", to="run5", seed="A", **paired("run5A", "run4")),
    dict(frm="run5", to="run6", seed="A", **paired("run6A", "run5A")),
    dict(frm="run5", to="run6", seed="B", **paired("run6B", "run5B")),
    dict(frm="run6", to="run7", seed="A", **paired("run7A", "run6A")),
    dict(frm="run6", to="run7", seed="B", **paired("run7B", "run6B")),
]
overall = dict(
    run3_to_run7=paired("run7A", "run3"),
    run4_to_run7=paired("run7A", "run4"),
    seedB_vs_A_run7=paired("run7B", "run7A"),
)


def dist(key):
    v = [P[n][key] for n in names]
    tot = sum(v)
    return dict(
        under3=sum(x < 3 for x in v), b3_5=sum(3 <= x < 5 for x in v), b5_10=sum(5 <= x < 10 for x in v),
        over10=sum(x >= 10 for x in v), median=statistics.median(v),
        worst10_share=sum(sorted(v, reverse=True)[:10]) / tot,
        mismatch_share=sum(P[n][key] for n in names if P[n]["mismatch"]) / tot,
    )


distribution = {k: dist(k) for k in ("run3", "run4", "run7A", "run7B")}

cats = {}
for c in sorted({p["cat"] for p in products}):
    m = [n for n in names if P[n]["cat"] == c]
    cats[c] = {k: mean([P[n][k] for n in m]) for k in ("run3", "run4", "run5A", "run6A", "run7A", "run7B")}
    cats[c]["n"] = len(m)

# ---------------------------------------------------------------- every test
T = {p["name"]: p["truth_rel"] for p in E["products"]}
prep11 = {p["name"]: p["seeds"]["prep@11"] for p in E["products"]}


def variant_file(fname, tag):
    out = {}
    for line in open(S / "run5_tests/results" / fname):
        r = json.loads(line)
        n, kind, seed = r["id"].split("|")
        if f"{kind}|{seed}" == tag:
            out[n] = rr(rel(r["ext"]), T[n])
    d = [out[n] - prep11[n] for n in sorted(out)]
    lo, hi = boot(d)
    return dict(mean=mean(list(out.values())), base=mean(list(prep11.values())), diff=mean(d), lo=lo, hi=hi)


V = {v["id"]: v for v in E["variants"]}
r6a = {(a["key"], a["seed"]): a for a in R6["arms"]}
r7a = {(a["key"], a["seed"]): a for a in R7["arms"]}
r8a = {(a["arm"], a["seed"]): a for a in R8["vs_run7"]}
st8 = {s["key"]: s for s in R8["steps"]}
c8 = C8["rows"]


def mk(group, label, verdict, note, A=None, B=None, base_label="", src=""):
    return dict(group=group, label=label, verdict=verdict, note=note, A=A, B=B, base_label=base_label, src=src)


def ci(mean, base, diff, lo, hi):
    return dict(mean=mean, base=base, diff=diff, lo=lo, hi=hi)


def from_variant(vid):
    v = V[vid]
    return ci(v["mean"], v["base"], v["diff"], v["lo"], v["hi"])


def from_arm(a):
    return ci(a["a"], a["b"], a["diff"], a["lo"], a["hi"])


raw = V["raw"]
ledger = [
    # stage 1: the input image
    mk("Input image", "Stage 1 cuts the product out itself, instead of Hunyuan3D-2's background removal", "adopted",
       "Within noise on the mean, but Hunyuan3D-2's own cutout drops white legs and headboards. Kept as stage 1's step 5.",
       A=ci(raw["base"], raw["mean"], -raw["diff"], -raw["hi"], -raw["lo"]), base_label="Hunyuan3D-2's cutout, seed 11", src="experiments"),
    mk("Input image", "Listing photo instead of Gemini's redraw, for clean product shots", "adopted",
       "12 products. couch#5 went from 8.00% to 1.07%: Gemini's redraw had made it about 19% wider. Stage 1's --skip-inpaint-if-clean.",
       src="run5_tests"),
    mk("Input image", "Depth-first photo choice, every category", "worse",
       "Helped beds; tables, stools, cabinets and a desk got worse. A lamp's photo kept its cord on the floor.",
       A=from_arm(r7a[("d2", 6007071)]), B=from_arm(r7a[("d2", 22)]), base_label="Run 6", src="run7_tests"),
    mk("Input image", "Depth-first photo choice, beds only", "adopted",
       "bed#1 12.8% to 2.2% and bed#3 7.4% to 2.7% with their listings' dimension drawings; bed#4 got worse. Stage 1's --depth-first-ranking bed.",
       A=from_arm(r7a[("beds", 6007071)]), B=from_arm(r7a[("beds", 22)]), base_label="Run 6", src="run7_tests"),
    mk("Input image", "2x upscale", "none", "", A=from_variant("up2x"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Resample to 512 px", "none", "", A=from_variant("aa512"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Sharpen", "none", "", A=from_variant("sharp"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Local contrast (CLAHE)", "none", "", A=from_variant("clahe"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Tone stretch", "none", "", A=from_variant("tone"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Smooth texture (bilateral)", "none", "", A=from_variant("bilateral"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Soft matte edge", "none", "", A=from_variant("soft"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Input image", "Denoise (SCUNet)", "none", "", A=from_arm(r6a[("scunet", 6007071)]), B=from_arm(r6a[("scunet", 22)]),
       base_label="Run 5", src="run6_tests"),
    mk("Input image", "Denoise (non-local means)", "none", "", A=from_arm(r6a[("nlm", 6007071)]), base_label="Run 5", src="run6_tests"),
    mk("Input image", "Mirror the image", "none", "A check that the model treats both sides alike.",
       A=ci(**variant_file("mirror_s11.out.jsonl", "mirror|11")), base_label="Prepared image, seed 11", src="run5_tests"),
    # stage 2: model and settings
    mk("Shape model and settings", "Hunyuan3D-2.1's shape model, floor slabs removed", "adopted",
       "The largest single gain, mostly on beds (14.6% to about 8%). Stage 2's --shape_model 2.1 --remove_floor 1.",
       A=from_arm(r6a[("v21f", 6007071)]), B=from_arm(r6a[("v21f", 22)]), base_label="Run 5", src="run6_tests"),
    mk("Shape model and settings", "Hunyuan3D-2.1's shape model, floors left in", "none",
       "Replaced by the row above: a floor slab under couch#3 took it from 0.9% to 31.5%, and the floor clean-up brings it back to 5.3%.",
       A=from_arm(r6a[("v21", 6007071)]), base_label="Run 5", src="run6_tests"),
    mk("Shape model and settings", "Guidance 7.5, 50 steps", "none", "", A=from_variant("g75s50"), base_label="Prepared image, seed 11", src="experiments"),
    mk("Shape model and settings", "DiT v2.0-fast", "none", "", A=ci(**variant_file("fast_s11.out.jsonl", "fast|11")),
       base_label="Prepared image, seed 11", src="run5_tests"),
    mk("Shape model and settings", "DiT v2.0-turbo, 5 steps", "none", "", A=ci(**variant_file("turbo_s11.out.jsonl", "turbo|11")),
       base_label="Prepared image, seed 11", src="run5_tests"),
    mk("Shape model and settings", "Hunyuan3D-2mini turbo", "none", "", A=ci(**variant_file("mini.out.jsonl", "mini|11")),
       base_label="Prepared image, seed 11", src="run5_tests"),
    mk("Shape model and settings", "Finer grid (octree 384) and 100,000 faces", "adopted",
       "More surface detail; the bounding box, and so the RRMSE, barely moves.", src="run5_tests"),
    mk("Shape model and settings", "Floater removal", "adopted",
       "Changed 3 of 363 test meshes; one mirrored lamp went from 7.5% to 0.8%.", src="run5_tests"),
    # after stage 2: the mesh
    mk("Mesh clean-up", "Smoothing (Taubin, 20 passes)", "none", "On run 5's meshes: 4.34% to 4.29%.", src="run6_tests"),
    mk("Mesh clean-up", "Ignore the outermost 0.1% of the surface", "none", "4.34% to 4.24%.", src="run6_tests"),
    mk("Mesh clean-up", "Straighten to the tightest box", "none", "4.34% to 4.32%.", src="run6_tests"),
    mk("Mesh clean-up", "Keep only the largest piece", "worse", "4.34% to 5.10%: it drops real parts.", src="run6_tests"),
    mk("Mesh clean-up", "Average three seeds' proportions", "none", "4.36% to 4.31%.", src="run6_tests"),
    mk("Mesh clean-up", "Average two images' proportions", "none", "",
       A=ci(R7["avg"]["d2_6007071"]["mean"], R7["means"]["run6_6007071"], R7["avg"]["d2_6007071"]["diff"], R7["avg"]["d2_6007071"]["lo"], R7["avg"]["d2_6007071"]["hi"]),
       B=ci(R7["avg"]["d2_22"]["mean"], R7["means"]["run6_22"], R7["avg"]["d2_22"]["diff"], R7["avg"]["d2_22"]["lo"], R7["avg"]["d2_22"]["hi"]),
       base_label="Run 6", src="run7_tests"),
    mk("Mesh clean-up", "Depth Pro's 3D points instead of the mesh", "worse", "10.04% against 4.34%.", src="run6_tests"),
    # more views
    mk("More views", "Gemini's front and side views, Hunyuan3D-2mv", "worse",
       "Hunyuan3D-2mv needs a straight-on front view, which hides depth. Beds went from 6.15% to 16.83%.",
       A=from_arm(r8a[("gmv", 6007071)]), B=from_arm(r8a[("gmv", 22)]), base_label="Run 7", src="run8_tests"),
    mk("More views", "Gemini's straight-on front view alone, Hunyuan3D-2.1", "worse",
       "Isolates the front view's cost.", A=from_arm(r8a[("g21", 6007071)]), base_label="Run 7", src="run8_tests"),
    mk("More views", "Adding Gemini's side view (Hunyuan3D-2mv, same front view)", "helps",
       "The side view itself helps; it just can't make up for the front view.",
       A=ci(st8["side_view"]["a"], st8["side_view"]["b"], st8["side_view"]["diff"], st8["side_view"]["lo"], st8["side_view"]["hi"]),
       base_label="Front view only, Hunyuan3D-2mv", src="run8_tests"),
    # choosing between meshes
    mk("Choosing between meshes", "Keep the mesh closer to its category's typical proportions", "worse",
       f"Run 7's mesh or the second-view mesh. Picked the better one for {c8[4]['picks_better']} of 50 products.",
       A=ci(c8[4]["mean"], c8[4]["base"], c8[4]["diff"], c8[4]["lo"], c8[4]["hi"]),
       B=ci(c8[5]["mean"], c8[5]["base"], c8[5]["diff"], c8[5]["lo"], c8[5]["hi"]), base_label="Run 7", src="run8_tests"),
    mk("Choosing between meshes", "Keep the mesh that agrees most with the others", "none",
       "Among run 7's two seeds and the second-view mesh.",
       A=ci(c8[7]["mean"], c8[7]["base"], c8[7]["diff"], c8[7]["lo"], c8[7]["hi"]), base_label="Run 7", src="run8_tests"),
    mk("Choosing between meshes", "Keep the better mesh, checked against the listing's dimensions", "answer_key",
       "2.91% at seed A and 2.76% at seed B, but only by using the dimensions RRMSE is scored against.",
       A=ci(c8[0]["mean"], c8[0]["base"], c8[0]["diff"], c8[0]["lo"], c8[0]["hi"]),
       B=ci(c8[1]["mean"], c8[1]["base"], c8[1]["diff"], c8[1]["lo"], c8[1]["hi"]), base_label="Run 7", src="run8_tests"),
]

seed_noise = [
    dict(label="Run 5's setup", **{k: R6["seed_noise"][k] for k in ("diff", "lo", "hi")}),
    dict(label="Run 6", **{k: R7["seed_noise"][k] for k in ("diff", "lo", "hi")}),
    dict(label="Run 7", **{k: R8["seed_noise"][k] for k in ("diff", "lo", "hi")}),
]

mv = {}
for c in R5["mv"]["cells"]:
    mv.setdefault(c["set"], []).append(c["v"])
mv_blender = {k: mean(v) for k, v in mv.items()}
cam = E["camera"]
camera = dict(threeq=mean([c["rrmse"] for c in cam if c["view"] == "threeq"]), front=mean([c["rrmse"] for c in cam if c["view"] == "front"]),
              n=sum(c["view"] == "threeq" for c in cam))

rt7 = [r for r in load("run7/runtimes.json")["runtimes"] if r["status"] == "ok"]
rt5 = [r for r in load("run5/runtimes.json")["runtimes"] if r.get("status", "ok") == "ok"]
paper = load("../paper_benchmarks/benchmark_summary.json")
runtime = dict(
    run7=mean([r["runtime_sec"] for r in rt7]), run7_shape=mean([r["shape_sec"] for r in rt7]), run7_texture=mean([r["texture_sec"] for r in rt7]),
    run5=mean([r["runtime_sec"] for r in rt5]), paper_stage2=paper["overall_averages"]["runtimes_avg_sec_across_runs"],
    paper_stage1=paper["overall_averages"]["preprocessing_runtime_avg_sec_across_runs"],
)

report = dict(
    runs=runs, steps=steps, overall=overall, distribution=distribution, cats=cats, products=products,
    ledger=ledger, seed_noise=seed_noise, choosers=C8, mv_blender=mv_blender, camera=camera, consensus=E["consensus"],
    tex=R6["tex"], runtime=runtime, pipeline_gap=pipeline_gap, mismatches=[n for n in names if P[n]["mismatch"]],
    paper_runs=[r["scale_eval_mean_rrmse_percent"] for r in paper["per_run"]],
    photosets=R7["photosets"], gemini_views=R8["gemini"],
    kinds={k: sum(P[n]["kind"] == k for n in names) for k in ("gemini", "photo", "drawing")},
)
json.dump(report, open(OUT, "w"), indent=1)

for r in runs:
    print(f"{r['label']:14s} A {r['A']:.2f}  B {r.get('B', float('nan')):.2f}   w/o mismatches A {r['A_nm']:.2f} B {r.get('B_nm', float('nan')):.2f}")
for s in steps:
    print(f"{s['frm']} -> {s['to']} {s['seed']}: {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] better {s['better']} worse {s['worse']}")
for k, v in overall.items():
    print(k, f"{v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] better {v['better']} worse {v['worse']}")
print("distribution", json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in distribution.items()}))
print("cats", json.dumps({k: {a: round(b, 2) for a, b in v.items()} for k, v in cats.items()}))
print("pipeline gap", pipeline_gap, "kinds", report["kinds"], "runtime", {k: round(v, 1) for k, v in runtime.items()})
print("mv", {k: round(v, 2) for k, v in mv_blender.items()}, "camera", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in camera.items()})
for L in ledger:
    a = L["A"]
    print(f"[{L['verdict']:10s}] {L['label'][:60]:60s}", (f"{a['mean']:.2f} vs {a['base']:.2f} {a['diff']:+.2f} [{a['lo']:+.2f},{a['hi']:+.2f}]" if a else ""))
