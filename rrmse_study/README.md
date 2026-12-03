# rrmse_study

Tests of what changes the RRMSE of the generated meshes, run on the 50 run 3 products (November 2026). The first write-up, with charts and 3D views, is the "PreviewAR Proportion Study" page, and the "PreviewAR Final Report" page sums up every run. Only the scripts, notes and result files are tracked by git (this folder's `.gitignore` lists the file types). The meshes and images, about 4.5 GB, stay on the machine that ran the study, so folders such as `glbs/`, `hunyuan_ready/` and `experiments/meshes/` aren't in the repository.

## Folders

| Path | Contents |
|---|---|
| `run5/` | Run 5: the pipeline end to end with this round's changes. `impainted_images.json` is run 4's stage 1 index with stage 1's new clean-shot rule applied to the 12 products whose listing photo is a clean product shot (`run5_input` says which image each product used), `hunyuan_ready/` holds the 50 input images, `glbs/` the 50 textured meshes from `mesh_generation_main.py --backend direct`, and `meshes.json`, `runtimes.json` and `scale_eval.json` the stage 2 and stage 3 outputs. |
| `run5_tests/` | The tests behind run 5; see its README. |
| `run6_tests/` | Run 6's tests: denoising, Hunyuan3D-2.1 and its floor clean-up; see its README. |
| `run7/` | Run 7: the pipeline end to end with Hunyuan3D-2.1 (`--shape_model 2.1 --remove_floor 1`) and depth-first photo choice for beds. `impainted_images.json` is run 5's stage 1 index with `bed#1`, `bed#3` and `bed#4` switched to their listing's dimension drawing (`run7_input` says why for every product; `paint/` holds the images those three are textured from), `hunyuan_ready/` the 50 input images, `glbs/` the 50 textured meshes, and `meshes.json`, `runtimes.json` and `scale_eval.json` the stage 2 and stage 3 outputs. |
| `run7_tests/` | Run 7's tests: depth-first photo choice for every category and for beds, drawings with and without their annotation strokes erased; see its README. |
| `run8_tests/` | The second-view test: Gemini's front and side views of every product through Hunyuan3D-2mv, with single-view controls and the two listings that have a real side view; see its README. |
| `final_report/` | The final report: `report_final.json` holds every number on the "PreviewAR Final Report" page, collected from the runs' saved results by `scripts/report_final.py`, and `scripts/` also has the page's build scripts. |
| `webscrape_run3/` | Listing photos re-downloaded for run 7 (23 products; the other 19 with photos are in `run5_tests/listing_photos/`); see its README. |
| `run4_prepared/` | Run 4: the repository's pipeline end to end. `impainted_images.json` is the stage 1 index for run 3's cached Gemini images, `hunyuan_ready/` holds the prepared images that stage 1's last step made from them, `glbs/` holds the 50 textured meshes from stage 2, and `meshes.json`, `runtimes.json` and `scale_eval.json` are the stage 2 and stage 3 outputs. |
| `experiments/meshes/<technique>/<product>_<seed>.glb` | Untextured meshes from the shape model, generated the way the app does (same image handling, settings and 40,000-face reduction), without texturing. `prep` is the prepared image, `raw` is Gemini's image with Hunyuan3D-2's own background removal, `g75s50` is the prepared image with guidance 7.5 and 50 steps, and the rest are the image techniques below. |
| `experiments/images/<technique>/` | The images those meshes were generated from. |
| `experiments/camera_test/` | Furniture modelled at known sizes in Blender and rendered from several cameras: `renders/`, `scenes.json` (true sizes and cameras), and the measured bounding boxes for two seeds each. |
| `experiments/raw_results/` | One JSON line per generation with its bounding box, plus run 3's seeds and the outline-fit test. |
| `experiments/results.json` | Every number in the write-up. |
| `experiments/scripts/` | The scripts that produced all of the above. |

## Image techniques tested

Each was applied to the prepared image and generated with seed 11 for all 50 products.

| Folder | Technique |
|---|---|
| `up2x` | 2x Lanczos upscale plus a light unsharp mask |
| `aa512` | Area-averaged downsample to the 512 px the model uses |
| `sharp` | 512 px plus an unsharp mask |
| `clahe` | Local contrast (CLAHE) on the product |
| `tone` | Brightness stretched so white surfaces separate from the white background |
| `bilateral` | Edge-preserving smoothing of wood grain and fabric |
| `soft` | Feathered alpha edge |

## Results

RRMSE as stage 3 computes it, mean over the 50 products.

| | Mean RRMSE |
|---|---|
| Run 3 (paper) | 4.41% |
| Run 4 (this folder: prepared images, stage 2 through the app, stage 3 in Blender) | 4.52% |
| Prepared images, run 3's seed / seed 11 | 4.54% / 4.26% |
| Hunyuan3D-2's own cutout, run 3's seed / seed 11 | 4.41% / 4.51% |

Each technique against the prepared image at seed 11 (4.26%), same products. Negative is better; changing only the seed moves the mean by 0.27 points.

| Technique | Mean RRMSE | Change (points) | 95% interval |
|---|---|---|---|
| 2x upscale | 4.21% | −0.05 | −0.17 to +0.07 |
| Resample to 512 px | 4.23% | −0.03 | −0.13 to +0.09 |
| Sharpen | 4.23% | −0.03 | −0.16 to +0.10 |
| Local contrast | 4.34% | +0.08 | −0.04 to +0.22 |
| Tone stretch | 4.31% | +0.04 | −0.10 to +0.22 |
| Smooth texture | 4.27% | +0.00 | −0.08 to +0.09 |
| Soft matte edge | 4.26% | −0.01 | −0.16 to +0.14 |
| Guidance 7.5, 50 steps | 4.34% | +0.07 | −0.04 to +0.20 |
| Hunyuan3D-2's own cutout | 4.51% | +0.24 | −0.04 to +0.57 |

Blender test, six objects with known sizes, two seeds each: three-quarter views average 2.65% and front views 5.21%. With a 50 mm lens, three-quarter views from 20° and 40° up score best.

Run 4's stage 2 kept the app's seed at 6007071 for 49 of the 50 products, as run 3 did for 47, so for those products its meshes are identical to the `prep` meshes with that seed.

## Run 5

| | Mean RRMSE |
|---|---|
| Run 4 | 4.52% |
| Run 5 | 4.34% |
| Run 5 without bed#2, lamp#4 and shelf#3, whose listings don't match their photos | 3.69% |

Run 5 used the listing photo instead of Gemini's redraw for 12 products (couch#5: 8.00% → 1.07%), and stage 2's new in-process backend with seed 6007071, floater removal, octree 384, 100,000 faces, 4x-upscaled paint views, the product photo baked into the texture where the mesh matches its outline (23 products), and a 4096 px texture. The tests in `run5_tests/` showed that model and setting changes stay within ±0.3 points of the same mean. Better input images move it: bed#3 went from about 13% to about 1% with its listing's drawing of the bare frame.

## Run 6

| | Seed A (run 5's) | Seed B |
|---|---|---|
| Hunyuan3D-2 (run 5's setup) | 4.34% | 4.05% |
| Hunyuan3D-2.1, floors removed | 3.50% | 3.37% |
| Hunyuan3D-2.1, without the 3 listing mismatches | 3.23% | 3.10% |

Run 6 tested denoising and Hunyuan3D-2.1 on run 5's input images and settings; see `run6_tests/`. Denoising the images (SCUNet, non-local means) and cleaning up Hunyuan3D-2's meshes (smoothing, trimming, straightening, seed averaging) stayed within seed noise. Hunyuan3D-2.1's shape model lowered the mean at both seeds (two-seed mean 4.20% → 3.44%), mostly on beds (14.6% → about 8%), once a floor slab it built under couch#3 was cut off. Stage 2 has `--shape_model 2.1 --remove_floor 1` for it. Its PBR paint model was no better than Hunyuan3D-2's on the texture tests and painted a dark cabinet solid black.

## Run 7

| | Seed A (the pipeline's) | Seed B |
|---|---|---|
| Run 6: Hunyuan3D-2.1, floors removed, run 5's images | 3.50% | 3.37% |
| Depth-first photo choice for every category | 4.06% | 3.37% |
| Depth-first photo choice for beds (run 7) | 3.32% | 3.15% |
| Run 7 without the 3 listing mismatches | 3.04% | 2.87% |

Run 7 re-downloaded the listing photos (343 for 42 products; eBay blocked the other 8) and tested stage 1's new depth-first ranking, which prefers a raised three-quarter view, including the listing's own dimension drawings, over a less obstructed square-on photo; see `run7_tests/`. For every category it raised the mean at seed A and left it unchanged at seed B: beds improved, while tables, stools, cabinets and a desk got worse, and two products' listing photos did worse than Gemini's cleaned-up redraws (a lamp's cord lying on the floor, a squat stool). For beds alone it lowered the mean at both seeds: `bed#1` went from 12.8% to 2.2% and `bed#3` from 7.4% to 2.7%, while `bed#4` got worse (5.0% → 11.3%). Run 7 is the pipeline end to end with depth-first ranking for beds and Hunyuan3D-2.1: stage 1's `--depth-first-ranking bed` and stage 2's `--shape_model 2.1 --remove_floor 1`. Its textured end-to-end run measured within 0.001 points of the test meshes on every product and took 206 s per product on average (run 5: 186 s). The floor clean-up now also removes the raised slabs Hunyuan3D-2.1 built under two meshes from drawings.

## Second view

| | Seed A (the pipeline's) | Seed B |
|---|---|---|
| Run 7 | 3.32% | 3.15% |
| Gemini's front and side views, Hunyuan3D-2mv | 5.62% | 5.59% |
| Gemini's front view only, Hunyuan3D-2mv | 6.88% | |
| Gemini's front view only, Hunyuan3D-2.1 | 6.42% | |

After run 7, a second view of each product was tested; see `run8_tests/`. Only 2 of the 50 listings show their product from the side, so Gemini (`gemini-3-pro-image`, about $14 for 100 images) drew every product straight from the front and from the side, from run 7's input image alone, and Hunyuan3D-2mv, Hunyuan's multi-view model, built the mesh from both. That made the mean worse at both seeds (+2.30 and +2.44 points). The side view itself helped, lowering the mean by 1.26 points given the same model and front view. But Hunyuan3D-2mv's fixed view angles require a straight-on front view, and that view alone cost 3.09 points with Hunyuan3D-2.1, because it hides the depth that run 7's raised three-quarter images show. Beds failed worst (6.15% → 16.83% at seed A). The pipeline doesn't use a second view, and no pipeline code changed for this test.

## Choosing between meshes

Keeping the better of run 7's mesh and the second-view mesh for each product gives 2.91% (2.76% at seed B), but only when the choice is made with the listing's dimensions, which are the numbers RRMSE is scored against (`run8_tests/results/choose8.json`). Choosers that don't use a product's own dimensions didn't get there. Keeping the mesh closer to its category's typical proportions, taken from the other products' listings, gave 4.14%: it picked the better mesh for only 25 of the 50 products. Keeping the mesh that agrees most with the others (run 7 at both seeds and the second-view mesh) gave 3.17%, within noise of run 7.

## Final setup

Run 7 is the final setup: 3.32% at seed A and 3.15% at seed B, against 4.41% for run 3 (a paired change of −1.08 points, 95% interval −2.08 to −0.21). Most of the gain came from Hunyuan3D-2.1's shape model, and the rest from better input images. Every number is in `final_report/report_final.json`.
