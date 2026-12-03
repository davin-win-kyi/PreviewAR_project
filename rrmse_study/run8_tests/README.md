# run8_tests

The second-view test (November 2026), on run 3's 50 products: does Hunyuan get better proportions from a front view and a side view of each product than run 7 gets from one image? The write-up, with charts and 3D views, is the "PreviewAR Second View" page. Only the scripts, notes and results here are in git (the meshes and images stay local), and no pipeline code changed for this test.

## What was tested

Hunyuan3D-2mv, the multi-view version of Hunyuan3D-2, builds a mesh from up to four views at fixed angles: front, left, back and right, all at eye level. Listings almost never have those views: of the 42 listings with photos, only `chair#2` and `chair#3` show the product straight from the side, both inside a dimension graphic. So Gemini drew them for every product, from run 7's input image and the product category only, never the listing's dimensions:

1. `gemini-3-pro-image` (the model stage 1 already uses) drew the product straight from the front, at eye level, as an orthographic view.
2. A second call got the input and that front view and drew the product turned 90°.
3. Both views were cut out with stage 1's `prepare_for_hunyuan` (SAM2), and side views showing the product's front to the right went into Hunyuan3D-2mv's right-side slot instead of the left (6 of 50).

Every mesh uses run 5's settings (30 steps, guidance 5, octree 384, floaters removed, 100,000 faces) and stage 2's floor clean-up, shape only. Each arm is compared with run 7's meshes at the same seed (`run7_tests/meshes/bedsf`, identical to the run 7 pipeline's), paired over the 50 products.

| Arm | Model | Input | Seeds |
|---|---|---|---|
| `gmv` | Hunyuan3D-2mv | Gemini's front and side views | A (6007071) and B (22) |
| `gmv1` | Hunyuan3D-2mv | Gemini's front view only | A |
| `g21` | Hunyuan3D-2.1 | Gemini's front view only | A |
| `lmv` | Hunyuan3D-2mv | `chair#2` and `chair#3`: the real front and side views from the listing | A and B |
| `lmv1` | Hunyuan3D-2mv | the real front view only | A and B |
| `l21` | Hunyuan3D-2.1 | the real front view only | A and B |

Mean RRMSE from stage 3 (Blender):

| | Seed A | Seed B |
|---|---|---|
| Run 7 (Hunyuan3D-2.1, run 7's image) | 3.32% | 3.15% |
| `gmv`: front and side views, Hunyuan3D-2mv | 5.62% | 5.59% |
| `gmv1`: front view only, Hunyuan3D-2mv | 6.88% | |
| `g21`: front view only, Hunyuan3D-2.1 | 6.42% | |

The front and side views made the proportions worse at both seeds: +2.30 points at seed A (95% interval +1.10 to +3.65, 29 products worse and 15 better) and +2.44 at seed B (+1.31 to +3.67). Taking the changes one at a time at seed A: Gemini's straight-on front view instead of run 7's image costs +3.09 points with Hunyuan3D-2.1 (+1.25 to +5.24); Hunyuan3D-2mv instead of 2.1 changes the mean by +0.46, within noise; and adding the side view gives back 1.26 (−2.43 to −0.13). So the side view helps the multi-view model, but Hunyuan3D-2mv's fixed view angles force a straight-on front view, which hides the depth that run 7's raised three-quarter images show. Beds failed worst (seed A 6.15% → 16.83%): Hunyuan3D-2mv made them far too wide for their length. With the real views, adding the side view lowered `chair#2`'s and `chair#3`'s error every time, but beat run 7 only for `chair#3` at seed B. Gemini returned all 100 images, for about $14 at list price. The pipeline doesn't use any of this.

Keeping the better of run 7's mesh and the second-view mesh for each product would give 2.91% (2.76% at seed B), but only by choosing with the listing's dimensions, which RRMSE is scored against. Without them, keeping the mesh closer to its category's typical proportions gave 4.14%, and keeping the mesh that agrees most with the others gave 3.17%, within noise of run 7 (`scripts/choose8.py`, `results/choose8.json`).

## Folders

| Path | Contents |
|---|---|
| `gemini_views/` | Gemini's images as returned, `<product>_front.png` and `<product>_left.png` (the side view, whichever way it faces), and `calls.jsonl`: one line per call with its token counts and time. |
| `views_prepared/` | The same views cut out for Hunyuan (`<product>_front.png`, `<product>_side.png`). |
| `real_views/` | `chair#2` and `chair#3`: the crops from their listings' dimension graphics, `chair-2_*_w.png` with the cream background whitened so the cutout step accepts it, and `*_prepared.png` as given to Hunyuan. |
| `meshes/<arm>/<product>_<seed>.glb` | The meshes, after floor clean-up. |
| `results/` | `side_views.json` (which slot each side view went into, and which are partly three-quarter views), stage 3's output for each arm (`stage3_<arm>_s<seed>.json`, with its input `meshes_<arm>_s<seed>.json`), `report8.json` (every number on the page), `choose8.json` (choosing between run 7's mesh and the second-view mesh; see above) and `jobs/` (the generation jobs and one JSON line per mesh). |
| `scripts/` | `gemini_views.py` made the views, `prep8.py` cut them out, `shape8.py` made the meshes, `queue8.sh` ran the arms, `stage3_8.py` measured them, `report8.py` computed the page's numbers, `choose8.py` tested ways of choosing between meshes, and `build8.py` (with `text8.py` and the HTML in `page_template/`) built the page. Paths in them point at the session's scratch folder, where they ran. |
