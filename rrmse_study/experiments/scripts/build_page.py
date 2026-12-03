"""Assemble page/index.html from report_data.json, the template, and the assets."""
import json, statistics as st
from pathlib import Path

RR = Path(__file__).resolve().parent
P = RR / "page"
R = json.loads((RR / "report_data.json").read_text())
products = R["products"]
names = [p["name"] for p in products]
mean = lambda xs: sum(xs) / len(xs)

def pts(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.2f}"

# ---- current pipeline per product: mean over every prepared-image run (seeds) plus run 4 when present
for p in products:
    by_seed = {int(k.split("@")[1]): v for k, v in p["seeds"].items() if k.startswith("prep@")}
    if "run4" in p: by_seed[int(p["run4"]["seed"])] = p["run4"]["rrmse"]   # same seed as a test run -> same mesh, count once
    p["cur"] = round(mean(list(by_seed.values())), 3) if by_seed else None
    p["cur_n"] = len(by_seed)
    p["cur_note"] = f"(mean of {len(by_seed)} seeds)"
cur_mean = mean([p["cur"] for p in products])
n_cur = round(mean([p["cur_n"] for p in products]), 1)
run3_mean = R["run3_mean"]

# top-10 share of run 3's error
r3 = sorted((p["run3"]["rrmse"] for p in products), reverse=True)
top10 = sum(r3[:10]) / sum(r3)

V = {v["id"]: v for v in R["variants"]}
img_variants = [v for v in R["variants"] if v["id"] not in ("raw", "g75s50")]
best = min(img_variants, key=lambda v: v["diff"]) if img_variants else None
seed = R["seed"]
seed_gap = abs(seed["prep_s0"] - seed["prep_s11"])

# ---- camera test
cam_rows = R["camera"]
VIEW_LABEL = {"front": "Front, 25° up", "threeq": "Three-quarter, 35° turn, 20° up", "threeq_low": "Three-quarter, 5° up",
              "threeq_high": "Three-quarter, 40° up", "front_low": "Front, 5° up"}
def cmean(f, key="rrmse"):
    xs = [r[key] for r in cam_rows if f(r)]
    return mean(xs) if xs else None
cam = dict(
    lens=[24, 50, 135],
    views=[dict(id="front", label="Front view, 25° up", color="var(--s2)"), dict(id="threeq", label="Three-quarter view, 20° up", color="var(--s1)")],
    means={v: {l: round(cmean(lambda r, v=v, l=l: r["view"] == v and r["lens"] == l), 3) for l in (24, 50, 135)} for v in ("front", "threeq")},
    rows=[dict(r, view_label=VIEW_LABEL.get(r["view"], r["view"])) for r in sorted(cam_rows, key=lambda r: (r["object"], r["view"], r["lens"]))],
)
for r in cam_rows: r["adh"] = abs(r["dh"])
cam["dh"] = {v: {l: round(mean([r["adh"] for r in cam_rows if r["view"] == v and r["lens"] == l]), 3) for l in (24, 50, 135)} for v in ("front", "threeq")}
elev_views = [("front_low", "Front, 5° up"), ("front", "Front, 25° up"), ("threeq_low", "Three-quarter, 5° up"),
              ("threeq", "Three-quarter, 20° up"), ("threeq_high", "Three-quarter, 40° up")]
cam["elev"] = [dict(label=lab, rrmse=round(mean([r["rrmse"] for r in cam_rows if r["view"] == v and r["lens"] == 50]), 3),
                    adh=round(mean([r["adh"] for r in cam_rows if r["view"] == v and r["lens"] == 50]), 3))
               for v, lab in elev_views if any(r["view"] == v and r["lens"] == 50 for r in cam_rows)]
strip_keys = [("front_24", "Front, 24 mm"), ("front_50", "Front, 50 mm"), ("front_135", "Front, 135 mm"),
              ("threeq_24", "Three-quarter, 24 mm"), ("threeq_50", "Three-quarter, 50 mm"), ("threeq_135", "Three-quarter, 135 mm"),
              ("front_low_50", "Front, 5° up"), ("threeq_low_50", "Three-quarter, 5° up"), ("threeq_high_50", "Three-quarter, 40° up")]
cam["strip"] = {}
for k, lab in strip_keys:
    items = [dict(src=f"assets/cam/{r['key']}.jpg", object=r["object"], rrmse=r["rrmse"]) for r in cam["rows"] if r["key"].split("_", 1)[1] == k]
    if items: cam["strip"][k] = items
cam["strip_keys"] = [dict(id=k, label=lab) for k, lab in strip_keys if k in cam["strip"]]
view_front = mean([r["rrmse"] for r in cam_rows if r["view"] == "front"])
view_3q = mean([r["rrmse"] for r in cam_rows if r["view"] == "threeq"])
dh_front = mean([r["adh"] for r in cam_rows if r["view"] == "front"])
dh_3q = mean([r["adh"] for r in cam_rows if r["view"] == "threeq"])
lens_m = {l: mean([r["rrmse"] for r in cam_rows if r["lens"] == l and r["view"] in ("front", "threeq")]) for l in (24, 50, 135)}

# ---- variant strip
VL = {"raw": "Run 3 (Hunyuan cutout)", "prep": "Prepared", "up2x": "2x upscale", "aa512": "512 px", "sharp": "Sharpen",
      "clahe": "Local contrast", "tone": "Tone stretch", "bilateral": "Smooth texture", "soft": "Soft edge"}
var_strip = dict(products=["wardrobe#4", "bed#3", "desk#2"], variants=[dict(id=k, label=v) for k, v in VL.items()],
                 src={n: {k: f"assets/var/{n.replace('#', '-')}-{k}.jpg" for k in VL} for n in ["wardrobe#4", "bed#3", "desk#2"]})

# ---- runs 1-3 shots (matched by listing)
shots = []
byname = {p["name"]: p for p in products}
for n in ("bed#1", "bed#4", "bed#5"):
    for run in (1, 2, 3):
        shots.append(dict(src=f"assets/runs/bed__{n.replace('#', '-')}_Run{run}.jpg", alt=f"{n} mesh from run {run}", name=n, run=run,
                          rrmse=byname[n]["runs123"][run - 1]))

# ---- run 4 workbench
run4 = None
have4 = [p for p in products if "run4" in p]
if have4:
    order = sorted(have4, key=lambda p: -p["run3"]["rrmse"])
    meshed = [p for p in order if (P / "assets/mesh" / f"{p['slug']}-run4.json").exists() and (P / "assets/mesh" / f"{p['slug']}-run3.json").exists()]
    run4 = dict(label_a="Run 3", label_b="Run 4",
                items=[dict(name=p["name"], slug=p["slug"], listing=p["listing"], truth_rel=p["truth_rel"], photo=f"assets/img/{p['slug']}-gemini.jpg",
                            a=dict(rrmse=p["run3"]["rrmse"], rel=p["run3"]["rel"], mesh=f"assets/mesh/{p['slug']}-run3.json"),
                            b=dict(rrmse=p["run4"]["rrmse"], rel=p["run4"]["rel"], mesh=f"assets/mesh/{p['slug']}-run4.json")) for p in meshed],
                table=[dict(name=p["name"], truth_rel=p["truth_rel"], a=p["run3"]["rrmse"], b=p["run4"]["rrmse"], seed=p["run4"].get("seed")) for p in order])
    if not run4["items"]: run4 = None
run4_mean = R.get("run4_mean")

# ---- words
_mm = ["stool#4", "lamp#4", "shelf#3", "bed#2"]
_cur = {p["name"]: p["cur"] for p in products}
_med = sorted(_cur.values())[len(_cur) // 2]
mismatch_pts = (sum(_cur[n] for n in _mm) - len(_mm) * _med) / len(products)
_e = {r["view"]: [] for r in cam_rows}
for r in cam_rows:
    if r["lens"] == 50: _e[r["view"]].append(r["rrmse"])
el = {k: mean(v) for k, v in _e.items() if v}
f2 = lambda x: f"{x:.2f}"
cons = R["consensus"]
lede = (f"Run 3's mean RRMSE on these 50 products is <strong>{f2(run3_mean)}%</strong>. "
        f"I tested seven non-generative image changes (resolution, sharpening, contrast, tone, smoothing, matte edges), "
        f"a generation setting, and picking the most typical of several meshes, on all 50 products. "
        f"None moved the mean by more than the run-to-run noise of about ±0.3 points. "
        f"The error comes from depth that a straight-on photo doesn't show and from photos that disagree with their listings, "
        f"and no image filter can add that information. A controlled Blender test shows the lever that does work: "
        f"a three-quarter view roughly halves the error.")
facts = [
    dict(label="Run 3, 50 products", value=f"{f2(run3_mean)}%", note=f"Mean RRMSE from paper_benchmarks/run#3. The worst 10 products carry {top10 * 100:.0f}% of the total."),
    dict(label="Current pipeline, mean of 2 seeds", value=f"{f2(cur_mean)}%", note="Prepared cutouts (stage 1 step 5), Remove Background off. Run 3's seed and seed 11, averaged per product."),
    dict(label="Best image technique", value=(f"{pts(best['diff'])} pts" if best else "–"), note=(f"{best['label']}, 95% interval {pts(best['lo'])} to {pts(best['hi'])} points. Seed noise alone is about ±{seed_gap:.2f}." if best else "")),
    dict(label="Three-quarter vs front view", value=f"{f2(view_3q)}%<span class='arrow'>vs</span>{f2(view_front)}%", note=f"Blender test with known sizes: depth error {dh_3q * 100:.0f}% vs {dh_front * 100:.0f}%."),
    dict(label="Photo agrees with the mesh", value=f"{50 - R['outline_listing_better']} of 50", note="Products whose photo outline fits Hunyuan's proportions at least as well as the listing's."),
]

where = [
    f"RRMSE compares the generated mesh's bounding box with the listing after sorting both sets of dimensions and dividing by the largest. "
    f"Two kinds of error dominate. <b>Hidden depth</b>: a straight-on photo of a wardrobe or the foot of a bed shows width and height but not depth, so Hunyuan3D-2 guesses it. "
    f"Wardrobes and cabinets come out too deep, and beds come out too short. <b>Photo against listing</b>: for several products the image shows different proportions from the listing. "
    f"bed#2's listing is a 39.8 in wide twin, but its photo shows a much wider bed.",
    f"To separate the two, I fitted each run 3 mesh to its photo's outline from the best camera angle, then did the same with the mesh stretched to the listing's proportions. "
    f"For {50 - R['outline_listing_better']} of 50 products the generated proportions fit the photo at least as well as the listing's do, and for the worst products clearly better "
    f"(bed#2 0.93 vs 0.89 overlap, table#1 0.82 vs 0.58). Hunyuan3D-2 reproduces what it is shown; the gap is between the photo and the listing.",
    f"Some listings also measure something other than the bounding box. stool#4's 11.8 in is its seat, but its splayed legs are wider. lamp#4's swing arm reaches past its 13 in base. shelf#3 is listed as 8 × 6 in, while the photo shows roughly 13 in cubes.",
]
products_note = (f"Each row is one product, sorted by run 3's error. Orange is run 3; blue is the current pipeline (prepared cutouts) averaged over "
                 f"two seeds. Hover a row for the listing and the runs 1 to 3 errors.")
tech = [
    f"Hunyuan3D-2 crops every input to its alpha mask, pads it to a square with a 15% margin, and resizes it to 512 px with cubic interpolation before the shape model sees it. "
    f"Gemini's images are already 700 to 1,700 px, so <b>more resolution never reaches the model</b>. A 2x upscale is shrunk 4x by that cubic resize, which aliases a little.",
    f"I applied each technique to the prepared cutout of all 50 products and generated once with seed 11, then compared each with the prepared image at seed 11. "
    + (f"The best was {best['label'].lower()} at {pts(best['diff'])} points, " if best else "")
    + f"inside the ±{seed_gap:.2f} points that changing the seed alone moves the mean. "
    f"Contrast and tone changes also alter the colors that stage 2's texturing copies from the same image, so they would need a separate image for texturing even if they helped.",
    f"Hunyuan3D-2's own cutout (run 3's input) and the prepared cutout also score the same within noise: "
    f"{f2(seed['raw_s0'])}% vs {f2(seed['prep_s0'])}% with run 3's seed and {f2(seed['raw_s11'])}% vs {f2(seed['prep_s11'])}% with seed 11, on {seed['n']} products. "
    f"The prepared cutout is still the better input: it keeps legs and white parts that Hunyuan3D-2's cutout drops, and the floor seen through bed frames.",
]
cam_p = [
    f"To see what does move the proportions, I modelled six pieces of furniture at real sizes in Blender (bed 60 × 80 × 40 in, wardrobe 32 × 20 × 68, dresser 39 × 12 × 21, "
    f"bookcase 24 × 10 × 70, table 40 × 24 × 30, sofa 84 × 35 × 33), rendered each from several cameras, and generated two meshes per render.",
    f"<b>The view matters most.</b> Three-quarter views average {f2(view_3q)}% RRMSE against {f2(view_front)}% for front views, because depth is visible: "
    f"the depth error drops from {dh_front * 100:.0f}% to {dh_3q * 100:.0f}%. "
    f"<b>A normal lens works best</b>: {f2(lens_m[50])}% at 50 mm against {f2(lens_m[24])}% at 24 mm and {f2(lens_m[135])}% at 135 mm. "
    f"A telephoto front view of the bed loses its length cues completely (22%), and a wide-angle front view of the wardrobe exaggerates its depth (+74%). "
    f"<b>A raised camera helps</b>: with a 50 mm lens, three-quarter views from 20° and 40° up average {f2(el['threeq'])}% and {f2(el['threeq_high'])}%, "
    f"from 5° up {f2(el['threeq_low'])}%, and a front view from 5° up {f2(el['front_low'])}%.",
]
seed_p = [
    f"Hunyuan3D-2 is sensitive to tiny input changes. The same prepared image with two seeds differs by {seed['mean_abs_seed_diff_prep']:.2f} points per product on average, "
    f"and by about 3 points for beds. The 50-product mean moved by {seed_gap:.2f} points between the two seeds, so a single run per configuration "
    f"can't separate effects smaller than about half a point. The paper's runs 1 to 3 (4.90%, 5.13%, 4.61%) differ for the same reason, and because their input images differed.",
    f"Since the meshes vary, I tried generating several per product (different seeds and image variants, {cons['k']:g} on average) and keeping the most typical one, "
    f"the candidate closest to the others in proportions. That gives {f2(cons['medoid'])}% against {f2(cons['single'])}% for a single mesh. "
    f"Even knowing the answer and picking the best candidate each time would only reach {f2(cons['oracle'])}%. "
    f"The variation is real, but the errors are mostly systematic, so averaging doesn't remove them.",
]
run4_p = []
if run4_mean:
    _r4 = [p for p in products if "run4" in p]
    _seeds = [p["run4"]["seed"] for p in _r4]
    _common = max(set(_seeds), key=_seeds.count)
    _match = [abs(p["run4"]["rrmse"] - p["seeds"][f"prep@{p['run4']['seed']}"]) for p in _r4 if f"prep@{p['run4']['seed']}" in p["seeds"]]
    run4_p = [
        f"Run 4 is the full pipeline as it stands in the repository: stage 1's prepared cutouts, stage 2 through the Hunyuan3D-2 app with "
        f"Remove Background off, and stage 3's Blender measurement. Its mean RRMSE is <b>{f2(run4_mean)}%</b>, against {f2(run3_mean)}% for run 3 "
        f"on the same 50 products. Pick a product to compare the two textured meshes; the gray box is the bounding box stage 3 measures.",
        f"Stage 2 left the app's seed at {_common} for {_seeds.count(_common)} of the 50 products, the same seed run 3 used for 47. "
        f"The app is meant to pick a random seed each time, so stage 2's browser automation probably unticks Randomize seed and moves the seed slider "
        f"while it sets the other options. For those products run 4's meshes are identical to the test runs with that seed"
        + (f" (largest RRMSE difference {max(_match):.3f} points), which confirms the test setup matches the pipeline exactly. " if _match else ". ")
        + "It also means runs 3 and 4 are not independent samples of the seed.",
    ]
else:
    run4_p = ["Run 4 is in progress."]
recs = [
    f"<b>Choose three-quarter photos in stage 1.</b> Ask Gemini's ranking step to prefer a photo that shows the front and one side from 20 to 40° above, taken with a normal lens, over a straight-on, low, or close-up wide-angle shot. In the Blender test that roughly halves the error ({f2(view_3q)}% against {f2(view_front)}%), and it costs nothing at run time.",
    "<b>Redraw straight-on photos as a three-quarter view.</b> When only a front view exists, Gemini could redraw the product turned about 35°. That is generative, and its depth would be Gemini's guess, so it needs testing on the 50 products. It needs GEMINI_API_KEY, which isn't in this machine's .env.",
    f"<b>Check the listings.</b> stool#4, lamp#4 and shelf#3 are scored against numbers that don't describe their bounding boxes, and bed#2's photo shows a wider bed than its listing. Those four add about {mismatch_pts:.1f} points to the mean compared with a typical product, without any mesh being wrong for its photo.",
    "<b>Report the mean over several seeds.</b> One run per configuration moves by about ±0.3 points, so differences smaller than that between runs or settings aren't meaningful.",
    "<b>Don't rescale meshes to the listing for the benchmark.</b> Stretching each mesh to the listed dimensions would make RRMSE zero by construction, since the score compares against those same numbers. It's a reasonable final step for the AR preview itself, but RRMSE would then stop measuring the generator.",
]
files = [
    "<code>rrmse_study/run4_prepared/glbs/</code>: run 4's 50 textured GLBs. Next to them: <code>meshes.json</code>, <code>runtimes.json</code>, <code>scale_eval.json</code> (stage 3's report), the prepared images in <code>hunyuan_ready/</code>, and the stage 1 index they came from.",
    "<code>rrmse_study/experiments/meshes/&lt;technique&gt;/&lt;product&gt;_&lt;seed&gt;.glb</code>: the 550 untextured test meshes, one folder per technique (<code>prep</code> is the prepared image with run 3's seed and seed 11, <code>raw</code> is Hunyuan3D-2's own cutout with seed 11). Run 3's own meshes are in <code>backblaze_glbs/Run#3/glbs/</code>.",
    "<code>rrmse_study/experiments/images/</code>: the image each technique produced, which is what was uploaded.",
    "<code>rrmse_study/experiments/camera_test/</code>: the 54 Blender renders, the true sizes (<code>scenes.json</code>), and the measured bounding boxes.",
    "<code>rrmse_study/experiments/results.json</code> has every number on this page; <code>raw_results/</code> has each generation's bounding box, and <code>scripts/</code> has the code that produced them.",
    "None of <code>rrmse_study/</code> is committed to git. It's about 1 GB, so tell me if you want any of it in the repository.",
]
footer = [
    "Model: tencent/Hunyuan3D-2, hunyuan3d-dit-v2-0, 30 steps, guidance 5, octree 256, as in run 3. The test meshes were generated with the hy3dgen library using the app's exact code path "
    "(same image handling, seed, and 40,000-face reduction); it reproduced run 3's bounding boxes to within 0.1% on four products. Texturing doesn't move vertices, so it was skipped for the tests.",
    "RRMSE as in benchmarking_rrmse.py: sort both sets of three dimensions, divide each by its largest, and take the root mean square of the differences. Run 3's own summary reports 4.61% because it averages 53 records, three of them duplicates; this page uses the 50 unique products.",
    "Runs 1 to 3 are matched by listing, because run 1 numbered some beds differently.",
]

D = dict(text=dict(title="Why the proportions drift, and what moves them", lede=lede, where=where, tech=tech, cam=cam_p, seed=seed_p, run4=run4_p,
                   recs=recs, files=files, footer=footer, products_note=products_note),
         facts=facts, products=products, series_a=dict(label="Run 3"), series_b=dict(key="cur", label="Current pipeline"),
         seed_gap=f"{seed_gap:.2f}", variants=R["variants"], var_strip=var_strip, runs_shots=shots, cam=cam, run4=run4, ref_line=None)
text = json.dumps(D, separators=(",", ":")).replace("</", "<\\/")
html = (P / "template.html").read_text().replace("__DATA__", text)
(P / "index.html").write_text(html)
print(f"index.html {len(html) / 1e3:.0f} KB | current {cur_mean:.2f} | best {best['id'] if best else None} | run4 items {len(run4['items']) if run4 else 0}")
