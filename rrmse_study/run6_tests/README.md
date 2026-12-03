# run6_tests

The tests behind run 6 (November 2026), on run 3's 50 products with run 5's input images and settings. The write-up, with charts and 3D views, is the "PreviewAR Run 6" page. Only the scripts, notes and results here are in git; the meshes and images stay local.

Every shape test uses run 5's stage 2 shape step (30 steps, guidance 5, octree 384, floater removal, 100,000 faces) and the same seeds, so a test can be compared product by product with run 5's setup. Seed A is 6007071 (run 5's), seed B is 22.

| Path | Contents |
|---|---|
| `inputs/scunet/`, `inputs/nlm/` | Run 5's 50 Hunyuan inputs denoised with SCUNet (`scunet_color_real_psnr`, in `~/.cache/scunet/`) and OpenCV non-local means (h=5), alpha kept |
| `meshes/<test>/<product>_<seed>.glb` | Untextured shapes, one folder per test: `orig` (run 5's images, seed B; seed A is run 5 itself), `scunet`, `nlm` (denoised images), `v21` (Hunyuan3D-2.1 as generated), and each with an `f` suffix after the floor clean-up (`v21f` is the 2.1 result used on the page; for Hunyuan3D-2 the clean-up found nothing, so those folders are copies) |
| `textures/T6/` | Hunyuan3D-2.1's PBR paint model on run 4's meshes for run 5's ten texture-test products (`T0`–`T5` link to run 5's), with the generated views in a folder per product |
| `textures/full21/` | Hunyuan3D-2.1 throughout: its shape (seed A, floors removed) and its PBR paint, for the same ten products |
| `textures/strips/` | Side-by-side renders of T0–T6 from the photo's angle and from behind |
| `results/` | `report6.json` (every number on the page), `stage3_*.json` (stage 3's Blender scores for the main arms), `tex_scores6.jsonl`, `denoise_psnr.json`, `noise_check.json` (mesh clean-up on run 5), `depthpro_dims.json` (the Depth Pro probe), `pose5.json`, and `jobs/` (one JSON line per generation) |
| `pipeline_check/` | bed#5 and couch#3 run through stage 2 (`mesh_generation_main.py --backend direct --shape_model 2.1 --remove_floor 1`, run 5's other settings) and stage 3: textured GLBs, `meshes.json`, `runtimes.json`, `scale_eval.json`. Their RRMSE matches the shape-only test meshes exactly. |
| `scripts/` | The code. `shape6.py` generates shapes with either model (`HY_VER=20` or `21`), `floor_all.py` and `ground.py` remove floors, `paint21.py` runs 2.1's paint model, `score6.py`/`collect6.py` score, `stage3_arm.py` runs stage 3, `build6.py`/`text6.py` build the page, `queue6c.sh` ran the GPU queue |

## Results

Mean RRMSE (stage 3), 50 products. Changes are paired against run 5's setup with the same seed; intervals are 95% bootstrap intervals over products.

| Test | Seed | Mean RRMSE | Run 5's setup, same seed | Change (points) | 95% interval |
|---|---|---|---|---|---|
| A different seed only | B vs A | 4.05% | 4.34% | -0.29 | -0.61 to -0.01 |
| SCUNet-denoised images | A | 4.33% | 4.34% | -0.02 | -0.12 to +0.08 |
| SCUNet-denoised images | B | 4.08% | 4.05% | +0.03 | -0.08 to +0.15 |
| Non-local-means images | A | 4.30% | 4.34% | -0.04 | -0.15 to +0.07 |
| Hunyuan3D-2.1, as generated | A | 4.03% | 4.34% | -0.32 | -1.70 to +1.34 |
| Hunyuan3D-2.1, as generated | B | 3.37% | 4.05% | -0.68 | -1.49 to -0.05 |
| Hunyuan3D-2.1, floors removed | A | 3.50% | 4.34% | -0.84 | -1.86 to -0.09 |
| Hunyuan3D-2.1, floors removed | B | 3.37% | 4.05% | -0.68 | -1.49 to -0.05 |

Mesh clean-up on run 5's 50 meshes (no regeneration): as generated 4.34%; Taubin smoothing 4.29%; ignoring the outermost 0.1% of the surface 4.24%; straightening 4.32%; keeping only the largest piece 5.10%. Averaging the proportions of three seeds: 4.36% → 4.31%.

Depth Pro probe (a box around Depth Pro's 3D points for the product's pixels): 10.04% against Hunyuan's 4.34%.

Texture, ten products, LPIPS against the photo from its angle (lower is closer): T0 0.328, T1 0.295, T2 0.341, T3 0.283, T4 0.290, T5 0.290, T6 0.326. T6 is Hunyuan3D-2.1's PBR paint model.

Stage 3 (Blender) on the main arms: orig_s22 4.05%, scunet_s6007071 4.33%, v21_s6007071 4.03%, v21f_s22 3.37%, v21f_s6007071 3.50%.

Hunyuan3D-2.1's code was cloned from https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 (commit 82920d6) into a temporary scratch folder; only `hy3dshape/` and `hy3dpaint/` were used. Extra packages (timm, pytorch_lightning, spandrel) were installed into a private folder, not into the conda environments. Stage 2 now has `--shape_model 2.1 --remove_floor 1` (see `Mesh_Processing/README.md`).
