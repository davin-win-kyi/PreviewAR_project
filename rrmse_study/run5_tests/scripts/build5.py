"""Build page/index.html for the run 5 report from report5.json, the assets folder and the prose below."""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, rel

R5 = Path(__file__).resolve().parent
P = R5 / "page"
R = json.load(open(R5 / "report5.json"))
A = json.load(open(P / "assets/assets.json"))  # written by assets5.py: image paths, mesh paths
f2 = lambda v: f"{v:.2f}"


def pct(v):
    return f"{v:.2f}%"


# ---------------- numbers
views = R["views"]
g0, g1, g2 = views["groups"]
pvg = R["photo_vs_gemini"]
rule = pvg["rule_rows"]
d_b3 = pvg["diagrams"]["bed#3"]; d_s4 = pvg["diagrams"]["stool#4"]
b3_diag = st.mean(d_b3["diagram"].values()); b3_gem = st.mean(d_b3["gemini"].values())
s4_diag = st.mean(d_s4["diagram"].values()); s4_gem = st.mean(d_s4["gemini"].values())
c5 = next(r for r in pvg["rows"] if r["name"] == "couch#5")
models = {m["label"]: m for m in R["models"]}
run5 = R.get("run5")
m4 = run5["summary4"]["mean_relative_rmse_percent"] if run5 else 4.521
m5 = run5["summary5"]["mean_relative_rmse_percent"] if run5 else None

mv = R["mv"]
mv_sets = [("front", "Front view only"), ("front+left", "Front and side"), ("front+left+back", "Front, side and back")]
objs = ["bed", "wardrobe", "dresser", "bookcase", "table", "sofa"]
cells = [c for c in mv["cells"] if c["set"] in dict(mv_sets)]
mv_mean = {s: st.mean(c["v"] for c in cells if c["set"] == s) for s, _ in mv_sets if any(c["set"] == s for c in cells)}
single = [c for c in mv["cells"] if c["set"] == "single_front0"]
single_mean = st.mean(c["v"] for c in single) if single else None

geo = A.get("geo_table")
tex = A.get("tex_table")

# ---------------- page data
D = {"text": {}, "facts": []}
T = D["text"]
T["title"] = "Run 5: what moves the proportion error"
lede = (f"Run 5 puts the changes that held up in testing through the repository's pipeline. Its mean RRMSE is <strong>{pct(m5)}</strong>, "
        f"against {pct(m4)} for run 4. " if m5 is not None else "")
T["lede"] = lede + (
    "That's not the 1–2% you asked for, and the tests below show why changing Hunyuan3D-2's settings or model can't get there from run 3's images: "
    "most of the remaining error comes from the image Hunyuan3D-2 is given. Where a listing had a better image, the error fell to about 1%: "
    f"bed#3 went from {pct(b3_gem)} to {pct(b3_diag)} when Hunyuan saw the listing's drawing of the bare frame instead of Gemini's redraw. "
    "Reaching 1–2% across all 50 products needs a good image for every product, or more than one view of each.")
D["facts"] = [
    {"label": "Run 5 mean RRMSE", "value": f"{pct(m4)}<span class='arrow'>→</span>{pct(m5)}" if m5 else "pending",
     "note": "Stage 3's metric over the 50 products, run 4 then run 5."},
    {"label": "Straight-on vs angled photos", "value": f"{pct(g0['mean'])} vs {pct(st.mean([g1['mean'], g2['mean']]))}",
     "note": f"Run 3's images: {g0['n']} taken square-on to a side, {g1['n'] + g2['n']} at an angle."},
    {"label": "bed#3, better image", "value": f"{pct(b3_gem)}<span class='arrow'>→</span>{pct(b3_diag)}",
     "note": "The listing's measured drawing of the bare frame instead of Gemini's redraw of a made bed (two seeds)."},
]
if mv_mean.get("front+left+back") is not None and single_mean is not None:
    D["facts"].append({"label": "Three views instead of one", "value": f"{pct(single_mean)}<span class='arrow'>→</span>{pct(mv_mean['front+left+back'])}",
                       "note": "Six Blender objects of known size: one eye-level front view vs front, side and back with Hunyuan3D-2mv."})

T["answer"] = [
    "<b>Settings and models don't move it.</b> The app's model on two more seeds, the mini, fast and turbo models, mirrored input images and averaging several meshes all land "
    "within about 0.3 points of 4.3% on the same images. The error is systematic: it comes from what the image shows, not from noise in generation.",
    "<b>The input image does.</b> Three things in it matter. A straight-on photo hides the product's depth, and those products average about twice the error. "
    f"Gemini's redraw sometimes changes the product: couch#5 came back 19% wider than its listing photo, and its error fell from {pct(c5['a'])} to {pct(c5['b'])} with the photo itself. "
    f"And a raised three-quarter view of the bare product is close to ideal: bed#3's measured drawing gave {pct(b3_diag)}.",
    "<b>So 1–2% needs better images, not a better setting.</b> Run 5 applies the one image change I could make for real: for the 12 products whose listing photo I have "
    "and which is already a clean product shot, stage 1 now skips Gemini's redraw. For the rest, I don't have the listing photos, and "
    "picking angled photos or redrawing straight-on ones needs your scraper output and a Gemini key.",
]
if mv_mean and single_mean:
    T["answer"].append(
        f"<b>More views help, but don't reach 1–2% either.</b> On the Blender furniture with known sizes, one eye-level front view gave {pct(single_mean)}; "
        f"front, side and back views through Hunyuan3D-2mv gave {pct(mv_mean['front+left+back'])}. One raised three-quarter view did better still (about 2.3% in the earlier camera test). "
        "Even with ideal images of synthetic furniture, Hunyuan3D-2 averages about 2–4%. Below 2% across the board probably needs a stronger model than Hunyuan3D-2, "
        "or using the listed dimensions, which would make RRMSE measure nothing.")

T["views"] = [
    "For each of run 3's 50 images, I found the camera angle by turning Hunyuan's mesh until its outline matched the image's best, then measured how far that angle is from "
    "straight-on to a side (0° = square-on, 45° = diagonal) and how far above the product it sits.",
    f"The {g0['n']} square-on images average {pct(g0['mean'])}; the {g1['n']} angled and {g2['n']} diagonal ones average {pct(g1['mean'])} and {pct(g2['mean'])}. "
    "This is the same pattern the Blender test showed with known sizes, now on the real images. A few bad products dominate the square-on group "
    "(bed#2, table#4, bed#5), and two of the worst angled ones are beds whose Gemini image was a redraw (bed#1, bed#3).",
]
T["views_note"] = "Each dot is one product's mesh at seed 11 from its prepared image. Hover for the product and angle. The fit can't tell 0° from 90° on a symmetric product, so the angle is folded to 0–45°."

T["input"] = [
    "I have listing photos for 19 of the 50 products: the image links in your scraper's April output (<code>~/PreviewAR-Scraping/urls_out.json</code>), "
    "which overlaps run 3 on 19 listings. Each photo was cut out with stage 1's own Hunyuan_Prep step and given to Hunyuan3D-2 with the same settings and seeds as run 3's Gemini image.",
    f"For 14 of them, one photo matches the outline of run 3's Gemini image, so it's the photo stage 1 chose. Across those 14, the photo averaged {pct(pvg['mean_photo'])} "
    f"and Gemini's image {pct(pvg['mean_gemini'])}. Most of the gap is couch#5, where Gemini widened the sofa. For the rest, Gemini's image and the photo give the same proportions within seed noise.",
    "Stage 1 can now check for this itself. With <code>--skip-inpaint-if-clean</code>, if the photo its ranking picks is already a clean product shot "
    "(plain light background, fully in frame, one object, no text near it), it uses the photo and skips Gemini's prompt and inpainting calls. "
    "12 of the 14 pass that check; run 5 uses their photos.",
    f"Measured drawings can be even better inputs. bed#3's listing has a drawing of the bare frame from a raised three-quarter angle, with dimension labels around it. "
    f"With the labels cut away, it gave {pct(b3_diag)} against {pct(b3_gem)} for Gemini's redraw of the made bed. stool#4's drawing didn't help ({pct(s4_diag)} vs {pct(s4_gem)}): "
    "Hunyuan reads that stool's splayed legs as about a third wider than they are from either image. Run 5 doesn't use drawings, because stage 1's check rejects any image with text near the product; "
    "it's a ranking-prompt change to test with Gemini (below).",
]
T["input_note"] = "Mean of seeds 11 and 22 for each image. Hover for detail."

mrows = []
for m in R["models"]:
    mrows.append([m["label"], pct(m["mean"]), str(m["n"]), m["note"]])
if R.get("consensus"):
    mrows.append(["Most typical of three meshes (two seeds and the mirrored image)", pct(R["consensus"]), "50", "picks the mesh closest to the median proportions"])
D["models"] = {"head": ["Model or setting", "Mean RRMSE", "Products", "Note"], "rows": mrows, "num": [False, True, True, False]}
fl = R["floaters"]
T["models"] = [
    "All on the same 50 prepared images, with the app's settings (30 steps, guidance 5, octree 256, 40,000 faces) unless noted.",
    f"Floater removal, which the app has commented out, changed the bounding box of {len(fl['changed'])} of the {fl['meshes']} test meshes: "
    + ", ".join(f"{c['id'].split('|')[0]} ({c['id'].split('|')[1]}) {pct(c['before'])} → {pct(c['after'])}" for c in fl["changed"])
    + ". It never made one worse and costs a second, so run 5 turns it on.",
    "Hunyuan3D-2.1, Tencent's newer shape model, isn't in this table. Its weights are downloaded, but running it means running code freshly cloned from Tencent's GitHub, "
    "and the safety check here blocked that without your say-so.",
]
T["models_note"] = "Seed-to-seed differences on the same images are about ±0.3 points on the mean."

T["mv"] = [
    "Hunyuan3D-2mv takes up to four views (front, left, back, right) instead of one image. To see what that buys without the noise of real listings, "
    "I rendered the six Blender objects from the earlier camera test (true sizes known) from those four sides at eye level with a 135 mm lens, and gave the model different subsets.",
]
if mv_mean and single_mean:
    T["mv"].append(f"From one eye-level front view, stage 2's model averaged {pct(single_mean)}: that view shows nothing of the depth. "
                   f"The multi-view model with a side view as well averaged {pct(mv_mean['front+left'])}, and with the back too {pct(mv_mean['front+left+back'])}. "
                   f"So extra views more than halve the error of a straight-on photo. But in the earlier camera test, one raised three-quarter view (50 mm lens, 20–40° up) averaged about 2.3%, "
                   "better than three eye-level views here. The bed stays the hardest case either way.")

T["geo"] = [
    "Hunyuan3D-2 draws the surface on a grid (octree resolution, 256 in the app) and then reduces it to 40,000 faces. Both limit how much fine detail survives: thin legs, slats, panel edges. "
    "The tests decode the same generated shape at finer grids and keep more faces, then compare the mesh's outline with the photo from the photo's own camera angle.",
]
if geo:
    T["geo"].append(f"Over the {len(geo.get('common', []))} products tested at every setting, the outline scores barely move: a product's outline comes from the shape the model generates, not from how finely it's meshed. "
                    "The difference is inside the outline. Keeping more faces smooths faceted surfaces and keeps small holes and edges crisp (the close-ups below). "
                    "A finer grid helps only if the extra faces are kept; reduced back to 40,000, it looks like the app's mesh. Run 5 uses octree 384 and 100,000 faces.")
T["geo_note"] = "Outline IoU and edge F-score compare the mesh's outline with the photo's, from the photo's camera angle (1 = identical). GLB size is the untextured mesh."
T["tex"] = [
    "Hunyuan3D-2's paint model generates six 512 px views of the object and bakes them onto a 2048 px texture; the app stretches each view to 2048 px first. "
    "Two upgrades target that: a 4x Real-ESRGAN upscale of each view before baking, and baking the product photo itself onto the surfaces it shows, from the camera angle it was taken at.",
    "Baking the photo in needs the photo's camera angle on the mesh. Matching the outline alone isn't enough: a bookcase's back has the same outline as its front, and in testing it put the photo of the shelves on the plain back panel. "
    "So the angle is searched only on the mesh's front half (Hunyuan3D-2 turns every mesh's front the same way), the mirror-image angle is ruled out by comparing the photo with the generated texture, "
    "and the photo is used only when the mesh matches its outline well (IoU 0.85 or more). Five of the ten test products passed; the other five keep the generated texture.",
    "On those five, the photo brought LPIPS at the photo's angle from 0.35 to 0.26. That comparison favours the photo variants, since they contain the photo they're compared with, so the renders below matter as much. "
    "Upscaling alone didn't improve any score: it sharpens edges but smooths the fine grain of the generated views, so it's a matter of taste. "
    "The delight model makes dark products lighter (the black dresser comes out gray). T5 keeps the photo's own colours, which matches the photo better but leaves a colour step where the photo meets the generated sides. "
    "Run 5 uses T4: upscaled views, the delit photo baked in, and a 4096 px texture.",
]
T["tex_note"] = "Scores compare each render with the product photo from the photo's camera angle (PSNR and SSIM: higher is closer; LPIPS: lower is closer). Far-side detail is the mean image gradient of the side the photo doesn't show."


files = [
    "<code>rrmse_study/run5/</code>: run 5. <code>impainted_images.json</code> (stage 1 index), <code>hunyuan_ready/</code> (the 50 input images), "
    "<code>glbs/</code> (textured meshes), <code>meshes.json</code>, <code>runtimes.json</code>, <code>scale_eval.json</code> (stage 3).",
    "<code>rrmse_study/run5_tests/</code>: every test on this page, with its meshes, images, results and scripts.",
    "<code>mesh_generation_main.py --backend direct</code> and <code>Mesh_Processing/direct_generation.py</code>: stage 2 in-process, with the new options.",
    "<code>preprocess_main.py --skip-inpaint-if-clean</code> and <code>check_clean_product_shot()</code> in <code>Hunyuan_Prep/prepare_for_hunyuan.py</code>: stage 1's clean-shot check.",
]
T["files"] = files
T["footer"] = ["Generated November 2026 from the files above. RRMSE is stage 3's relative-dimension RMSE (each box's three sides divided by its longest), as in runs 1–4."]
T["recs"] = [
    "<b>Pick a raised three-quarter view in stage 1.</b> The ranking prompt puts “most visible faces” fourth, behind obstruction, so a clean square-on photo beats a slightly cluttered angled one. "
    "Move it up and name the target: a view about 20–45° round from straight-on and 15–40° above, showing the top, front and one side. Allow measured drawings when the product is drawn whole "
    "(bed#3's drawing gave 0.1–1.7%), and let inpainting remove the labels. Needs a Gemini key to test; I can write the prompt change.",
    "<b>Tell Gemini not to change the product.</b> The inpainting prompt asks Gemini to keep the object “centered and fully visible” but says nothing about its shape. Add: keep the camera angle, "
    "the framing and the product's proportions exactly; only fill hidden or masked parts and replace the background. Also needs the key to test.",
    "<b>Skip the redraw when it isn't needed.</b> Run stage 1 with <code>--skip-inpaint-if-clean</code> (added in this round). It avoids redraw distortions like couch#5's and saves two Gemini calls per clean product.",
    "<b>Give me run 3's scraper output.</b> I have listing photos for only 19 of the 50 products. With all 50, I can apply the image choices above to every product, including bed#1, bed#2 and bed#5, which add about 1.1 points to the mean between them.",
    "<b>Fix or flag the listings that don't match their photos</b> (bed#2, lamp#4, shelf#3, and probably chair#3). Without them, run 5's mean is " + (pct(R["run5"]["mean_wo_mismatch"]) if run5 and R["run5"].get("mean_wo_mismatch") else "lower") + ".",
    "<b>Let me test Hunyuan3D-2.1.</b> Its weights are downloaded; running its code needs your OK. It's the one model change left that might shift the depth guesses.",
    "<b>Use the multi-view model only with real side views.</b> Hunyuan3D-2mv more than halves the error of an eye-level front-only input, but a single raised three-quarter view did better still in the Blender tests, "
    "so it's worth it only for products whose listing has straight-on front and side photos and no angled one.",
]
D["views"] = views
D["photo_vs_gemini"] = {"rows": pvg["rows"], "pairs": A.get("input_pairs", [])}
if cells or single:
    allc = [c for c in cells if c["set"] in ("front+left", "front+left+back")] + [dict(c, set="front0_single") for c in single]
    sets = [{"key": "front0_single", "label": "One front view (stage 2's model)"},
            {"key": "front+left+back", "label": "Front, side and back (multi-view model)"},
            {"key": "front+left", "label": "Front and side (multi-view model)", "table_only": True}]
    sets = [x for x in sets if any(c["set"] == x["key"] for c in allc)]
    out_cells = [{"object": c["object"], "set": c["set"], "v": c["v"]} for c in allc]
    for x in sets:
        vals = [c["v"] for c in out_cells if c["set"] == x["key"]]
        out_cells.append({"object": "mean", "set": x["key"], "v": st.mean(vals)})
    D["mv"] = {"objects": [o for o in objs if any(c["object"] == o for c in out_cells)], "sets": sets,
               "cells": out_cells, "images": A.get("mv_images", [])}
if geo:
    D["geo"] = geo
if tex:
    D["tex"] = tex
if A.get("run5"):
    D["run5"] = A["run5"]
D["data_checks"] = A.get("data_checks", [])
extra = json.load(open(R5 / "page_text_extra.json")) if (R5 / "page_text_extra.json").exists() else {}
for k, v in extra.items():
    T[k] = v
html = (P / "head.part").read_text() + (P / "body.part").read_text().replace("__DATA__", json.dumps(D).replace("</", "<\\/"))
(P / "index.html").write_text(html)
print("page written", len(html))
