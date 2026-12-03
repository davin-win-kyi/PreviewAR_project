# run5_tests

The tests behind run 5 (November 2026), on run 3's 50 products. The write-up, with charts and 3D views, is the "PreviewAR Run 5" page. Run 5 itself is in [`../run5/`](../run5/). Only the scripts, notes and results here are in git; the meshes and images stay local.

| Path | Contents |
|---|---|
| `listing_photos/` | Listing photos for the 19 run 3 products that are also in your scraper's April output (`~/PreviewAR-Scraping/urls_out.json`), downloaded from the image links recorded there. `bed-5_ikea/` has IKEA's photos for `bed#5`. |
| `photo_cutouts/<product>/` | Those photos cut out with stage 1's Hunyuan_Prep step (`NN.png`, plus the full-size mask). `prep.json` records each photo's checks; `02_clean.png` files are drawings with their labels removed. |
| `meshes/` | Untextured meshes from the shape tests, one folder per test, named `<product>_<seed>.glb` (or `<product>_<photo>_<seed>.glb` in `photo/`, `<product>_<setting>.glb` in `geo/`). |
| `textures/` | The texture tests on 10 products: `T0` (the app), `T1` (the full, non-turbo paint model), `T2` (views upscaled 4x), `T3` (photo baked in), `T4` (both, 4096 px texture), `T5` (as T4 with the photo's own colours). `strips/` has side-by-side renders. |
| `multiview/` | Hunyuan3D-2mv on the six Blender objects from the earlier camera test: the eye-level renders (`renders/`) and the meshes. |
| `results/` | One JSON line per generation or score, plus `report5.json`, the numbers on the page. |
| `scripts/` | The scripts that produced all of the above (`run5.sh` ran run 5). |

## Tests

| Test | Where | What changed |
|---|---|---|
| Second seed | `meshes/base` | DiT v2.0 with seed 22 on run 4's prepared images |
| Model variants | `meshes/fast`, `meshes/turbo`, `meshes/mini` | DiT v2.0-fast (guidance-distilled), v2.0-turbo (5 steps) and Hunyuan3D-2mini turbo |
| Mirrored input | `meshes/mirror` | The prepared image flipped left to right |
| Listing photo vs Gemini image | `meshes/photo` | The listing photo stage 1 chose, cut out directly instead of redrawn by Gemini (14 products, plus drawings for bed#3 and stool#4) |
| Geometry detail | `meshes/geo` | Octree 256/384/512 and 40,000/200,000 faces, same seed |
| Texture | `textures/` | See above |
| More views | `multiview/` | One eye-level front view vs front + side (+ back) with Hunyuan3D-2mv |

