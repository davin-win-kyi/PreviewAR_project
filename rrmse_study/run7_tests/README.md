# run7_tests

The tests behind run 7 (November 2026), on run 3's 50 products: choosing each product's input image depth first, on top of run 6's best settings (Hunyuan3D-2.1's shape model with the floor clean-up). The write-up, with charts and 3D views, is the "PreviewAR Run 7" page. Run 7 itself is in [`../run7/`](../run7/). Only the scripts, notes and results here are in git; the meshes and images stay local.

## What was tested

Every arm uses Hunyuan3D-2.1's shape model with run 5's settings and the floor clean-up, at seed A (6007071, the pipeline's) and seed B (22). Each arm is compared with run 6's `v21f` meshes at the same seed: the same model and settings, with run 5's input images. Products whose image doesn't change reuse run 6's mesh, since the same image and seed give the same mesh.

| Arm | Input images |
|---|---|
| `df` | Stage 1's depth-first photo choice for every category: 22 products change (12 to a listing drawing, 10 to a listing photo). Drawings are cut out and only the largest piece is kept. |
| `d2f` | As `df`, but the drawings are prepared with `Hunyuan_Prep`'s drawing mode, which also erases dimension lines and labels touching the product. |
| `bedsf` | `d2f`'s choice for beds only (`bed#1`, `bed#3` and `bed#4` change); every other product keeps run 6's mesh. This is run 7's setup. |

Mean RRMSE from stage 3 (Blender):

| | Seed A | Seed B |
|---|---|---|
| Run 6 (run 5's images) | 3.50% | 3.37% |
| `df` | 4.42% | 3.74% |
| `d2f` | 4.06% | 3.37% |
| `bedsf` (run 7) | 3.32% | 3.15% |
| `bedsf` without bed#2, lamp#4 and shelf#3 (listing mismatches) | 3.04% | 2.87% |

Changing only the seed moves run 6's mean by −0.13 points (95% interval −0.38 to +0.11).

## How each product's image was chosen

1. **Photo sets.** Run 3's scraped photos aren't on this machine, so each listing's photos were downloaded again (see [`../webscrape_run3/`](../webscrape_run3/)): 343 photos for 42 products. eBay blocked the scraper, so its 8 products have none and keep their image.
2. **Cutouts** (`scripts/prep7.py` → `cutouts/`, `results/prep7.json`). Every photo was cut out with stage 1's `Hunyuan_Prep` step, keeping the largest piece, and checked without looking at any dimensions: a plain light background (71 photos fail: room scenes, coloured infographics, grey studio shots), the product not cut off by the frame, Grounding DINO finding its category, not a repeat.
3. **Camera angle by outline fit** (`scripts/pose7.py` → `results/pose7.json`). This fits each cutout's outline to run 6's mesh. It read drawings of bare bed frames as eye-level and square-on, because the meshes it fits to came from Gemini's redraws, which differ from the drawings. So it wasn't used to choose.
4. **Depth-first ranking** (`scripts/picks7.py` → `results/select7_manual.json`). Stage 1's new ranking rule (`WebScrape_Processing/rank_images_from_local_paths.py`: whole product, normal configuration, then depth, then obstruction) was applied by hand to every listing photo, as Gemini would apply it in the pipeline. Every pick and its reason was written down before any run 7 mesh was generated. A pick is used only if it can be prepared without Gemini: a clean product shot, or a drawing on a plain background whose cutout doesn't touch the frame. Otherwise the product keeps its image.
5. **Drawings with strokes erased** (`scripts/prep_d2.py` → `cutouts_strokes_erased/`, `results/select7_d2.json`). The 12 drawings were prepared again with the repository's `prepare_for_hunyuan(..., drawing=True)`.
6. **Beds only** (`results/select7_final.json`). Run 7 applies the depth-first choice to beds alone, the category it helped.

## What the results show

- **Beds:** the three beds that changed went from a combined 25.2 points of RRMSE to 16.2 at seed A and 14.3 at seed B. `bed#1` went from 12.8% to 2.2% and `bed#3` from 7.4% to 2.7% (seed A). Their drawings show the bare frame from above a corner, while Gemini's redraws had lowered the camera and added footboards the beds don't have. `bed#4` got worse (5.0% → 11.3%): its drawing looks along the bed from the foot corner, and Hunyuan made it too short again.
- **Other categories:** tables, stools, cabinets and the desk got worse at both seeds. Chairs and shelves got slightly better. For `table#1`, the clean drawing (8.9%) is no better than Gemini's stretched redraw (8.9%): Hunyuan makes the desk too low from either.
- **Listing photos instead of redraws:** at seed A, `lamp#5` (0.3% → 21.3%) kept the power cord lying on the floor, which Gemini's redraw had removed, and `stool#5` came out squat (3.9% → 10.0%). At seed B both were fine.
- **Floors:** Hunyuan3D-2.1 built a floor slab under 7 of the 48 meshes made from drawings (`d` and `d2`), against 1 of 100 from run 5's images and none of the 20 from listing photos. Two were raised, with the legs poking through (`couch#1` at seed B, 28.8% before removal and 2.8% after, in `d`), which the first floor clean-up missed. The clean-up now finds those too, and the version in `Mesh_Processing/direct_generation.py` gives the same result on all 144 meshes tested.
- **Averaging two images:** the mean of the run 6 mesh's and the `d2f` mesh's proportions gave 3.66% / 3.24%, within noise of run 6.

## Folders

| Path | Contents |
|---|---|
| `meshes/<arm>/<product>_<seed>.glb` | Shape-only meshes. `d` and `d2` are as generated; `df`, `d2f` and `bedsf` are the full 50-product arms after the floor clean-up, with links to run 6's meshes for products that didn't change. |
| `cutouts/<product>/NN.png` | Every listing photo cut out and prepared, with its full-size mask (`NN.mask.png`). `NN` is the photo's number in its listing. |
| `cutouts_strokes_erased/` | The 12 drawings prepared with the drawing mode. |
| `sheets/` | Contact sheets: each product's current input (C) and listing photos, by category. |
| `results/` | `photosets.json`, `prep7.json`, `pose7.json`, the three `select7_*.json` choices, stage 3's output for each arm (`stage3_<arm>_s<seed>.json` and its input `meshes_<arm>_s<seed>.json`), `report7.json` (every number on the page), and `jobs/` (one JSON line per generated mesh). |
| `scripts/` | The scripts that produced all of the above. `queue7.sh` and `queue_d2.sh` ran the arms, `run7.sh` ran run 7, `report7.py` computed the page's numbers, and `build7.py` (with `text7.py` and the HTML in `page_template/`) built the page. Paths in them point at the session's scratch folder, where they ran. |
