"""Assemble the "PreviewAR Final Report" page: report_final.json + the prose below -> <page>/index.html.

Usage: python build_final.py <page_dir>
<page_dir> holds head.part and body.part (copies in page_template/); index.html is written there.
Run 7's meshes and input images are published from the Run 7 page's assets (see publish_final.py).
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "page_template"
R = json.load(open(HERE.parent / "report_final.json"))

f2 = lambda v: f"{v:.2f}%"
pts = lambda v: ("+" if v > 0 else "−") + f"{abs(v):.2f}"
runs = {r["key"]: r for r in R["runs"]}
r3, r4, r5, r6, r7 = (runs[k] for k in ("run3", "run4", "run5", "run6", "run7"))
steps = {(s["frm"], s["to"], s["seed"]): s for s in R["steps"]}
ov = R["overall"]
dist3, dist7, dist7b = R["distribution"]["run3"], R["distribution"]["run7A"], R["distribution"]["run7B"]
cats = R["cats"]
P = {p["name"]: p for p in R["products"]}
led = R["ledger"]
rt = R["runtime"]
ch = R["choosers"]["rows"]
sn = {s["label"]: s for s in R["seed_noise"]}
sn5 = sn["Run 5's setup"]
tex = {t["v"]: t for t in R["tex"]}
mv = R["mv_blender"]
cam = R["camera"]
nm = ", ".join(R["mismatches"])
n_tests = len(led)
slug = lambda n: n.replace("#", "-")
worst_cat = max(cats, key=lambda c: cats[c]["run7A"])
under3_cats = sum(v["run7A"] < 3 for v in cats.values())
bt_share = sum(cats[c]["run7A"] for c in ("bed", "table")) * 5 / (r7["A"] * 50)


def ci(s):
    return dict(mean=None, base=None, diff=s["diff"], lo=s["lo"], hi=s["hi"], better=s.get("better"), worse=s.get("worse"))


def step(frm, to, seed, mean_key):
    s = dict(steps[(frm, to, seed)])
    a = ci(s)
    a["base"], a["mean"] = runs[frm][seed], runs[to][seed]
    return a


D = {}
arrow = "<span class='arrow'>→</span>"
D["facts"] = [
    dict(label="Run 7, the final setup", value=f2(r7["A"]),
         note=f"Mean RRMSE over the 50 products at the pipeline's seed. {f2(r7['B'])} at a second seed."),
    dict(label="Since the paper's run 3", value=f"{f2(r3['A'])}{arrow}{f2(r7['A'])}",
         note=f"{pts(ov['run3_to_run7']['diff'])} points, 95% interval {pts(ov['run3_to_run7']['lo'])} to {pts(ov['run3_to_run7']['hi'])}: "
              f"about {abs(ov['run3_to_run7']['diff']) / r3['A'] * 100:.0f}% less error."),
    dict(label="Products under 3%", value=f"{dist3['under3']}{arrow}{dist7['under3']} of 50",
         note=f"{dist7b['under3']} at the second seed. Products at 10% or more: {dist3['over10']} in run 3, {dist7['over10']} in run 7."),
    dict(label="Without 3 mismatched listings", value=f2(r7["A_nm"]),
         note=f"{f2(r7['B_nm'])} at the second seed. The listed dimensions of {nm} don't match their photos."),
]

SHORT = {"run3": ("Run 3", "paper"), "run4": ("Run 4", ""), "run5": ("Run 5", ""), "run6": ("Run 6", ""), "run7": ("Run 7", "final")}
D["runs"] = [dict(r, short=SHORT[r["key"]][0], sub=SHORT[r["key"]][1]) for r in R["runs"]]

D["steps"] = [
    dict(short="Run 3 → 4: own cutout", label="Run 3 → run 4: stage 1 cuts the product out itself", verdict="pipeline",
         A=step("run3", "run4", "A", "run4"), base_label="run 3"),
    dict(short="Run 4 → 5: photos, settings", label="Run 4 → run 5: listing photos for clean shots, stage 2's direct backend and settings", verdict="pipeline",
         A=step("run4", "run5", "A", "run5"), base_label="run 4"),
    dict(short="Run 5 → 6: Hunyuan3D-2.1", label="Run 5 → run 6: Hunyuan3D-2.1's shape model, floors removed", verdict="pipeline",
         A=step("run5", "run6", "A", "run6"), B=step("run5", "run6", "B", "run6"), base_label="run 5"),
    dict(short="Run 6 → 7: drawings for beds", label="Run 6 → run 7: depth-first photo choice for beds", verdict="pipeline",
         A=step("run6", "run7", "A", "run7"), B=step("run6", "run7", "B", "run7"), base_label="run 6"),
    dict(short="Run 3 → 7: all of it", label="Run 3 → run 7: everything above", verdict="pipeline",
         A=dict(ci(ov["run3_to_run7"]), base=r3["A"], mean=r7["A"]), base_label="run 3"),
    dict(short="Second seed only", label="Run 7 at the second seed instead of the pipeline's, nothing else changed", verdict="notused",
         A=dict(ci(ov["seedB_vs_A_run7"]), base=r7["A"], mean=r7["B"]), base_label="run 7 at the pipeline's seed", seedA="Second seed vs the pipeline's"),
]

D["cats"] = [dict(name=c, **v) for c, v in cats.items()]
D["prods"] = [dict(name=p["name"], kind=p["kind"], mismatch=p["mismatch"], run3=p["run3"], run4=p["run4"], run5A=p["run5A"], run6A=p["run6A"],
                   run7A=p["run7A"], run7B=p["run7B"]) for p in R["products"]]

SHORTL = {
    "Stage 1 cuts the product out itself, instead of Hunyuan3D-2's background removal": "Stage 1's own cutout",
    "Depth-first photo choice, every category": "Depth-first photos, every category",
    "Depth-first photo choice, beds only": "Depth-first photos, beds only",
    "Hunyuan3D-2.1's shape model, floor slabs removed": "Hunyuan3D-2.1, floor slabs removed",
    "Hunyuan3D-2.1's shape model, floors left in": "Hunyuan3D-2.1, floors left in",
    "Average two images' proportions": "Average two images' proportions",
    "Gemini's front and side views, Hunyuan3D-2mv": "Gemini front + side views, 2mv",
    "Gemini's straight-on front view alone, Hunyuan3D-2.1": "Gemini front view alone, 2.1",
    "Adding Gemini's side view (Hunyuan3D-2mv, same front view)": "Adding the side view (2mv)",
    "Keep the mesh closer to its category's typical proportions": "Closer to the category's typical shape",
    "Keep the mesh that agrees most with the others": "Most agreement with the other meshes",
    "Keep the better mesh, checked against the listing's dimensions": "Checked against the listing's dimensions",
}
ledger = []
for r in led:
    v = r["verdict"]
    if v == "adopted":
        verdict = "pipeline"
    elif v in ("answer_key", "helps"):
        verdict = "cant"
    elif r["A"] and (r["A"]["lo"] > 0 or (r["B"] and r["B"]["lo"] > 0)):
        verdict = "worse"
    elif not r["A"] and v == "worse":
        verdict = "worse"
    else:
        verdict = "notused"
    s11 = "seed 11" in (r["base_label"] or "")
    ledger.append(dict(r, verdict=verdict, short=SHORTL.get(r["label"], r["label"]),
                       seedA="Seed 11" if s11 else "Pipeline's seed", seedA_short="11" if s11 else "pipeline's"))
D["ledger"] = ledger

no_ci = {r["label"]: r for r in ledger if not r["A"]}
other = []
for lab, res in [
    ("Listing photo instead of Gemini's redraw, for clean product shots", "12 products. couch#5 went from 8.00% to 1.07%. Part of run 4 → run 5, so it has no separate interval."),
    ("Finer grid (octree 384) and 100,000 faces", "Surface detail only; the bounding box barely moves."),
    ("Floater removal", "Changed 3 of 363 test meshes; a mirrored lamp went from 7.49% to 0.80%."),
    ("Smoothing (Taubin, 20 passes)", "4.34% → 4.29% on run 5's meshes."),
    ("Ignore the outermost 0.1% of the surface", "4.34% → 4.24%."),
    ("Straighten to the tightest box", "4.34% → 4.32%."),
    ("Keep only the largest piece", "4.34% → 5.10%: it drops real parts."),
    ("Average three seeds' proportions", "4.36% → 4.31%."),
    ("Depth Pro's 3D points instead of the mesh", "10.04% against the mesh's 4.34%."),
]:
    other.append(dict(label=lab, result=res, verdict=no_ci[lab]["verdict"]))
other += [
    dict(label="Texture: paint views upscaled 4x, the product photo baked in, a 4096 px texture",
         result=f"On ten products, LPIPS against the photo {tex['T4']['lpips']:.3f}, against the app's {tex['T0']['lpips']:.3f} (lower is closer).", verdict="pipeline"),
    dict(label="Texture: Hunyuan3D-2.1's PBR paint model",
         result=f"LPIPS {tex['T6']['lpips']:.3f}, and it painted a dark cabinet solid black.", verdict="notused"),
    dict(label="Keep the middle mesh of 12 image variants per product",
         result=f"{R['consensus']['single']:.2f}% → {R['consensus']['medoid']:.2f}% in the first study.", verdict="notused"),
    dict(label="The listing's real side views (chair#2, chair#3) with Hunyuan3D-2mv",
         result="Only these 2 listings have one. Adding the side view lowered the error every time, but beat run 7 once in four.", verdict="notused"),
]
D["other"] = other

D["items"] = [dict(name=p["name"], slug=p["slug"], listing=p["listing"], truth_rel=p["truth_rel"], rel7=p["rel7"], run3=p["run3"], run7A=p["run7A"],
                   run7B=p["run7B"], kind=p["kind"], mismatch=p["mismatch"], input=f"assets/input/{p['slug']}.jpg", mesh=f"assets/mesh/{p['slug']}-r7.json")
              for p in R["products"]]
D["start"] = "bed-1"

ok = [n for n in P if not P[n]['mismatch']]
whatif = {s: sum(P[n]['run6' + s] if n == 'bed#4' else P[n]['run7' + s] for n in ok) / len(ok) for s in ('A', 'B')}
s56A, s56B, s67A, s67B = steps[("run5", "run6", "A")], steps[("run5", "run6", "B")], steps[("run6", "run7", "A")], steps[("run6", "run7", "B")]
s45 = steps[("run4", "run5", "A")]
cl = ch[4]
T = dict(
    title="Run 7 is the final setup, at 3.32% mean RRMSE",
    lede=(f"From the paper's run 3 to run 7, the mean RRMSE on run 3's 50 products fell from <strong>{f2(r3['A'])}</strong> to "
          f"<strong>{f2(r7['A'])}</strong> at the pipeline's seed, and to {f2(r7['B'])} at a second seed. Hunyuan3D-2.1's shape model did most "
          f"of that, and better input images did the rest. Most of the other changes tested stayed within seed noise or made the error worse, "
          f"so the pipeline keeps run 7's settings."),
    h_runs=f"Where the {abs(ov['run3_to_run7']['diff']):.2f} points came from",
    runs=[
        f"Each run kept the changes before it and was measured the same way: stage 3's Blender bounding box against the listing's dimensions, "
        f"on the same 50 products. Run 4 ran the repository's pipeline as it stood, with stage 1's new cutout step ({f2(r4['A'])} against run 3's "
        f"{f2(r3['A'])}, within noise).",
        f"<b>Hunyuan3D-2.1's shape model</b> made the largest single change: {pts(s56A['diff'])} points at the pipeline's seed and {pts(s56B['diff'])} "
        f"at the second, mostly on beds ({f2(cats['bed']['run5A'])} → {f2(cats['bed']['run6A'])}). It needs stage 2's floor clean-up, because it sometimes builds a slab under the product. "
        f"<b>Better input images</b> made the rest: the listing photo instead of Gemini's redraw for the 12 products with a clean product shot "
        f"(run 5; couch#5 went from {f2(P['couch#5']['run4'])} to {f2(P['couch#5']['run5A'])}), and the listing's dimension drawing for three beds "
        f"(run 7; bed#1 went from {f2(P['bed#1']['run6A'])} to {f2(P['bed#1']['run7A'])}).",
        f"Changing only the seed moves the mean by {abs(sn['Run 6']['diff']):.2f} to {abs(sn5['diff']):.2f} points. "
        f"Runs 5 and 7 each moved it by about 0.2 points, so neither is clearly beyond noise by itself. Run 6's change is, and so is the total: "
        f"{pts(ov['run3_to_run7']['diff'])} points from run 3 to run 7 (95% interval {pts(ov['run3_to_run7']['lo'])} to {pts(ov['run3_to_run7']['hi'])}).",
    ],
    runs_note="Stage 3 in Blender. Runs 3 and 4 were measured at the pipeline's seed only. The dashed line marks 3%. Hover a run for what it changed "
              "and its mean without the three mismatched listings.",
    steps_note="Each dot is the change in the mean over the 50 products from the run before, paired by product; lines are 95% intervals from "
               "resampling the products. The gray row changes only the seed.",
    h_cats=f"Beds and tables are still the weakest categories",
    cats=[
        f"Beds improved the most, from {f2(cats['bed']['run3'])} in run 3 to {f2(cats['bed']['run7A'])}, but they are still the weakest category, "
        f"followed by tables ({f2(cats['table']['run3'])} → {f2(cats['table']['run7A'])}). Together they carry {bt_share * 100:.0f}% of run 7's total error. "
        f"{["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "All ten"][under3_cats]} of the 10 categories are under 3%. Stools and desks are a little worse than in run 3 at both seeds "
        f"({f2(cats['stool']['run3'])} → {f2(cats['stool']['run7A'])} and {f2(cats['desk']['run3'])} → {f2(cats['desk']['run7A'])}).",
        f"Three listings give dimensions that don't match their photos: {nm}. They carry {dist7['mismatch_share'] * 100:.0f}% of run 7's total error, "
        f"and without them the mean is {f2(r7['A_nm'])}. The ten worst products carry {dist7['worst10_share'] * 100:.0f}% of the total. "
        f"The median product is at {dist7['median']:.2f}% ({dist3['median']:.2f}% in run 3).",
    ],
    prods_note="* The listing's dimensions don't match its photo. Hover a product for its input image type and second-seed result.",
    tests=[
        f"The study measured {n_tests + 4} changes, almost all on the full 50 products and each against the setup it was meant to improve. "
        f"Two kinds of change made a real difference. The shape model lowered the mean beyond seed noise. The input image changed single "
        f"products by up to {P['bed#1']['run6A'] - P['bed#1']['run7A']:.0f} points (bed#1), although only a few products changed. Gemini-drawn "
        f"second views made a real difference too, in the wrong direction.",
        f"Processing the image (upscaling, resampling, sharpening, contrast, tone, smoothing, soft edges, denoising), other Hunyuan3D-2 models and "
        f"sampler settings, and cleaning up the finished mesh all stayed within about ±0.3 points. The first study's Blender test, with furniture "
        f"of known size, shows why the input image matters: from a raised three-quarter view the error averaged {cam['threeq']:.2f}%, from straight "
        f"ahead {cam['front']:.2f}%. With true rendered views, adding a side view helped Hunyuan3D-2mv a lot ({mv['front']:.2f}% → {mv['front+left']:.2f}%), "
        f"but on the real products Gemini's drawn views cost more than they gave, because Hunyuan3D-2mv needs a straight-on front view.",
        f"Choosing between two meshes for each product reached {f2(ch[0]['mean'])}, but only by checking them against the listing's dimensions, "
        f"the numbers RRMSE is scored against. Choosers that don't use them did no better than run 7: the one using each category's typical "
        f"proportions picked the better mesh for {cl['picks_better']} of 50 products.",
    ],
    tests_note="Negative is lower error. Each test is compared, product by product, with the setup named when you hover it. The early tests "
               "(the first study and run 5's) used seed 11 against the prepared image (4.26%); the later ones used the pipeline's seed and seed 22.",
    other_note="These were measured without a paired interval: on part of the products, on the texture, or as context for the tests above.",
    bench=[
        "Run 7's textured meshes, as the pipeline wrote them, with each product's input image. The box around the mesh is the one stage 3 "
        "measures. The list shows each product's RRMSE at the pipeline's seed, run 3's, and the second seed's.",
    ],
    bench_note=f"The end-to-end pipeline run scored within {R['pipeline_gap']:.3f} points of the test meshes on every product. "
               "* The listing's dimensions don't match its photo.",
    setup=[
        f"Run 7 is stage 1 with depth-first photo choice for beds, and stage 2's direct backend with Hunyuan3D-2.1's shape model. Its input images "
        f"are {R['kinds']['gemini']} Gemini redraws, {R['kinds']['photo']} listing photos and {R['kinds']['drawing']} listing drawings. The README's "
        f"Results section records it as the final setup.",
    ],
    cmd=("python preprocess_main.py --clear-uploads-between-items \\\n"
         "    --sam2-checkpoint grounded_sam2/checkpoints/sam2.1_hiera_large.pt \\\n"
         "    --skip-inpaint-if-clean --depth-first-ranking bed\n\n"
         "python mesh_generation_main.py --backend direct --seed 6007071 --remove_floaters 1 \\\n"
         "    --octree 384 --max_faces 100000 --view_upscale 1 --photo_projection 1 --texture_size 4096 \\\n"
         "    --shape_model 2.1 --remove_floor 1\n\n"
         "python benchmarking_rrmse.py"),
    cmd_note="From the repository root. Stage 3 reads stage 2's output and writes benchmarks/scale_eval.json.",
    kv=[
        ["Stage 2 time", f"{rt['run7']:.0f} s per product on this machine: {rt['run7_shape']:.0f} s shape, {rt['run7_texture']:.0f} s texture"],
        ["Before", f"{rt['run5']:.0f} s in run 5; about {rt['paper_stage2']:.0f} s in the paper's runs through the app"],
        ["Models", "Hunyuan3D-2.1's shape model (its code at commit 82920d6, about 7.5 GB of weights) and Hunyuan3D-2's paint model"],
        ["Gemini", "Stage 1's calls as before; the three beds with drawings skip the redraw"],
        ["Seed", "6007071, the pipeline's; seed 22 gave 3.15%, a difference within noise"],
    ],
    limits=[
        "<b>One view per product.</b> Listings rarely show a product from the side (2 of the 42 listings checked), so each mesh comes from one "
        "image and its depth is estimated. Drawing the missing views with Gemini made the error worse (5.62% against 3.32%).",
        f"<b>The listing data.</b> The benchmark scores each mesh against its listing, and three of the 50 listings ({nm}) give dimensions "
        f"that don't match their photos. Fixing those would put run 7 at {f2(r7['A_nm'])}.",
        f"<b>Beds.</b> Still the weakest category at {f2(cats['bed']['run7A'])}. bed#4's drawing looks along the bed from the foot corner, and "
        f"Hunyuan made it too short ({f2(P['bed#4']['run7A'])}).",
        f"<b>A small benchmark.</b> With 50 products, a change has to be about half a point to be told apart from noise. A different seed alone "
        f"moved the mean by {abs(sn['Run 6']['diff']):.2f} to {abs(sn5['diff']):.2f} points.",
        "<b>Proportions only.</b> RRMSE compares the bounding box's proportions with the listing's. It doesn't measure size, the shape inside "
        "the box, or the texture.",
        f"<b>Time.</b> Stage 2 takes about {rt['run7'] / rt['paper_stage2']:.0f} times as long as the paper's runs through the app "
        f"({rt['run7']:.0f} s against {rt['paper_stage2']:.0f} s per product), mostly texturing.",
    ],
    further=[
        f"Fix the three mismatched listings in the benchmark data, and keep bed#4 on its earlier image: about {f2(whatif['A'])} at the pipeline's "
        f"seed and {f2(whatif['B'])} at the second, from run 7's and run 6's meshes.",
        "Try more views again only with a model that accepts a raised three-quarter view, with real listing views first.",
        "Test stage 1's depth-first prompt with Gemini running it, since run 7's photo choices were made by hand under the same rule.",
    ],
    files=[
        "<code>README.md</code>: the Results section (this summary) and the Limitations section.",
        "<code>rrmse_study/README.md</code>: every run, with its numbers; <code>rrmse_study/final_report/</code>: <code>report_final.json</code> "
        "(every number on this page) and the scripts that built it.",
        "<code>rrmse_study/run7/</code>: run 7 end to end, with stage 1's index, the 50 input images, the textured meshes, and stage 2's and 3's output.",
        "<code>rrmse_study/experiments/</code>, <code>run5_tests/</code>, <code>run6_tests/</code>, <code>run7_tests/</code> and "
        "<code>run8_tests/</code>: the tests, each with a README.",
        "Nothing in <code>rrmse_study/</code> is tracked by git, and nothing is committed yet.",
    ],
    footer=[
        "RRMSE is stage 3's: each bounding box's sides sorted and divided by the longest, then the root mean square difference from the listing's, "
        "as a percentage, averaged over the 50 products.",
        "The pipeline's seed is 6007071 and the second seed is 22. Paired changes are per-product differences with 95% intervals from 20,000 "
        "bootstrap resamples of the 50 products.",
        f"Run 3's mean counts the 50 products once. The paper's own summary reports {R['paper_runs'][2]:.2f}% for run 3 because it counts three "
        f"products twice; its three runs averaged {sum(R['paper_runs']) / 3:.2f}% that way.",
        "Earlier pages have each step in detail: PreviewAR Proportion Study, PreviewAR Run 5, Run 6, Run 7 and Second View.",
    ],
)
D["text"] = T

head = (PAGE / "head.part").read_text()
body = (PAGE / "body.part").read_text()
data = json.dumps(D, ensure_ascii=False).replace("</", "<\\/")
(PAGE / "index.html").write_text(head + "\n" + body.replace("__DATA__", data))
print("wrote", PAGE / "index.html", len(head) + len(body) + len(data), "bytes;", n_tests, "tests")
