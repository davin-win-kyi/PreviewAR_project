# PreviewAR

PreviewAR turns online furniture listings into textured 3D models (`.glb`) for previewing products in AR. For each product, the pipeline picks the best listing photo, removes anything resting on or covering the product, generates a clean image of the product alone on a white background, cuts the product out and centers it, and converts that image into a textured mesh with [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2). An evaluation step then compares each mesh's proportions with the dimensions given in the listing.

## Pipeline overview

```mermaid
flowchart TD
    IN["webscrape_output/all_products.json<br/>category, listed dimensions, photos"]

    subgraph S1["Stage 1: preprocess_main.py"]
        direction TB
        RANK["Rank photos<br/>Gemini picks the clearest full view"]
        PROMPT["Write prompts<br/>Gemini names the product and what covers it"]
        SEG["Segment<br/>Grounding DINO + SAM 2"]
        INPAINT["Inpaint<br/>Gemini completes the product on white"]
        PREP["Prepare for Hunyuan3D-2<br/>cut out and center, proportions kept"]
        RANK --> PROMPT --> SEG --> INPAINT --> PREP
    end

    IN --> RANK
    PREP --> PRE["outputs_preprocessing/<br/>clean and prepared product images"]
    PRE --> S2["Stage 2: mesh_generation_main.py<br/>Hunyuan3D-2 app, driven by Selenium"]
    S2 --> MESH["mesh_outputs/<br/>GLB meshes"]
    MESH --> S3["Stage 3: benchmarking_rrmse.py<br/>Blender bounding box vs. listed dimensions"]
    S3 --> EVAL["benchmarks/scale_eval.json"]
    EVAL -.->|copied per run| S4["Stage 4: finalize_benchmarks.py<br/>averages runs in paper_benchmarks/"]
```

| Stage | Command | Reads | Writes |
|---|---|---|---|
| 1. Preprocess | `python preprocess_main.py` | `webscrape_output/all_products.json` | `outputs_preprocessing/` |
| 2. Generate meshes | `python mesh_generation_main.py` | `outputs_preprocessing/impainted_images.json` | `mesh_outputs/` |
| 3. Evaluate scale | `python benchmarking_rrmse.py` | `mesh_outputs/meshes.json` | `benchmarks/scale_eval.json` |
| 4. Summarize runs | `python finalize_benchmarks.py` | `paper_benchmarks/run#*/` | `paper_benchmarks/benchmark_summary.json` |

The input, `webscrape_output/all_products.json`, lists each product's category, listed dimensions in inches, and downloaded photos. The web scraper that builds it isn't included in this repository. **If you'd like to use it, email [davinkyi@gmail.com](mailto:davinkyi@gmail.com).** Otherwise, [webscrape_output/](webscrape_output/) documents the format so you can produce the file with your own scraper.

### Stage 1: Preprocess

`preprocess_main.py` loads Grounding DINO and SAM 2 once, then for each product:

1. **Rank photos.** Gemini (`gemini-3.1-pro-preview`) compares all of the product's photos and picks the one that best shows the whole object in its normal configuration, with the least obstruction and the most visible faces.
2. **Write prompts.** Gemini (`gemini-3.1-flash-lite-preview`) returns a positive prompt naming the product (e.g. `couch.`) and a negative prompt listing objects resting on or covering it (e.g. `pillow. blanket.`).
3. **Segment.** Grounding DINO and SAM 2 locate the product and the covering objects. The photo is cropped to the product, and a composite is built with the product's pixels kept, the covering objects' boxes painted white, and the background black.
4. **Inpaint.** Gemini's image model (`gemini-3-pro-image-preview`) fills in the hidden parts of the product and places it alone on a white background.
5. **Prepare for Hunyuan3D-2.** The product is cut out of Gemini's white background (by background color, refined with SAM 2 to drop floor shadows) and centered on a square transparent canvas, scaled uniformly so its proportions don't change. This replaces Hunyuan3D-2's own background removal, which drops light and thin parts on these images, such as white table legs or a bed's headboard.

With `--skip-inpaint-if-clean`, stage 1 first checks whether the photo from step 1 is already a clean product shot: a plain light background, the product fully in frame, one object, and no text near it. If it is, steps 2–4 are skipped and step 5 prepares the photo itself. Gemini's redraw can change a product's proportions (run 3's `couch#5` came back about 19% wider than its listing photo); see [Hunyuan_Prep/](Hunyuan_Prep/#skipping-the-gemini-redraw).

With `--depth-first-ranking bed`, step 1 ranks a bed's photos depth first: a raised three-quarter view that shows the front, a side and the top beats a less obstructed photo from the foot end or at eye level, and the listing's own product drawings and dimension diagrams count. If the winner is a drawing, its dimension lines and labels are erased and it's used without a Gemini redraw, and the best photo is prepared as well to texture the mesh from. Clean product shots are used as they are. The option takes a comma-separated list of categories, or `all`. In run 7's tests it lowered the error for beds (the three beds it changed went from a combined 25.2 points of RRMSE to 16.2 at one seed and 14.3 at the other) and raised it for most other categories; see [rrmse_study/](rrmse_study/#run-7).

Steps 1–2 live in [WebScrape_Processing/](WebScrape_Processing/), step 3 in [Image_Processing/](Image_Processing/), step 4 in [Impaint_Processing/](Impaint_Processing/), and step 5 in [Hunyuan_Prep/](Hunyuan_Prep/). Each product's inpainted image is saved as `outputs_preprocessing/impainted_images/<name>.png`, and its prepared image as `outputs_preprocessing/hunyuan_ready/<name>.png`.

### Stage 2: Generate meshes

`mesh_generation_main.py` drives the Hunyuan3D-2 Gradio app with Selenium. For each product, it uploads the prepared image and turns off the app's **Remove Background** option, since the image is already cut out. If a product has no prepared image, it uploads the inpainted image with **Remove Background** on. It then clicks **Gen Textured Shape** and waits for the app to write `textured_mesh.glb` to its cache folder. Once that file is complete and valid, it's copied to `mesh_outputs/glbs/<object_type>__<name>.glb`.

The app reduces every mesh to at most 40,000 faces before texturing it. Stage 2 also fills in the app's *Target Face Number* field (`--target_faces`, default 1,000,000), but the app only uses that field on its Export tab, so it doesn't change the generated meshes.

With `--backend direct`, stage 2 runs Hunyuan3D-2 in its own process instead, with no app or browser. It matches the app's settings by default and sets the seed for every product (`--seed`). It also has fidelity options the app doesn't expose: floater removal, a finer marching-cubes grid (`--octree`), more faces (`--max_faces`), 4x upscaling of the paint model's views, baking the product photo onto the surfaces it shows, and a larger texture. It can also generate the shape with Hunyuan3D-2.1 (`--shape_model 2.1 --remove_floor 1`), which lowered the mean RRMSE in testing, and texture a mesh from a different image than its shape (`paint_image_path` in the stage 1 record, which depth-first ranking sets for drawings). See [Mesh_Processing/](Mesh_Processing/#stage-2-without-the-gradio-app).

### Stage 3: Evaluate scale

`benchmarking_rrmse.py` runs Blender headless with [`utils/blender_bbox.py`](utils/) to measure each mesh's bounding box, and compares it with the listed dimensions. The meshes aren't generated at real-world scale, so the headline metric compares proportions: each set of dimensions is sorted largest-first and divided by its largest value, and the relative RMSE (RRMSE) between the two is reported as a percentage. See [benchmarks/](benchmarks/).

### Stage 4: Summarize runs

`finalize_benchmarks.py` averages the per-product runtimes of stages 1 and 2, and the RRMSE, for each `paper_benchmarks/run#N/` folder and across all runs. See [paper_benchmarks/](paper_benchmarks/).

### Names and re-runs

- Products are named `<object_type>#<n>`, numbered in input order within each category (`bed#1`, `bed#2`, …). Stage 1 recomputes these names from the order of `all_products.json` on every run, so append new products rather than reordering or removing existing ones.
- Meshes are saved as `<object_type>__<name>.glb`, e.g. `bed__bed#1.glb`.
- Stages 1 and 2 skip products whose output file already exists, so an interrupted run can simply be restarted. Delete an output to regenerate it.
- Stage 1 rewrites its JSON files on each run. Stage 2 appends to its JSON files, so regenerating a mesh leaves an extra record for that product in `meshes.json`; see [mesh_outputs/](mesh_outputs/).

## Repository layout

### Code

| Path | Purpose |
|---|---|
| `preprocess_main.py` | Stage 1 entry point |
| `mesh_generation_main.py` | Stage 2 entry point |
| `benchmarking_rrmse.py` | Stage 3 entry point |
| `finalize_benchmarks.py` | Stage 4 entry point |
| [WebScrape_Processing/](WebScrape_Processing/) | Photo ranking and prompt writing (Gemini), plus a single-URL product scraper (Selenium + GPT-5) |
| [Image_Processing/](Image_Processing/) | Grounding DINO + SAM 2 segmentation and inpainting composites |
| [Impaint_Processing/](Impaint_Processing/) | Gemini inpainting |
| [Hunyuan_Prep/](Hunyuan_Prep/) | Cuts out and centers each inpainted image for Hunyuan3D-2 |
| [Mesh_Processing/](Mesh_Processing/) | Hunyuan3D-2 run in-process (stage 2's `--backend direct`, and `main.py`) |
| [utils/](utils/) | Blender scripts (bounding box, GLB grid viewer) and small helpers |
| `grounded_sam2/` | [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2), third-party; empty in a fresh clone (see [Setup](#setup)) |
| `hunyuan/` | [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), third-party; empty in a fresh clone (see [Setup](#setup)) |

### Data and results

| Path | Contents |
|---|---|
| [webscrape_output/](webscrape_output/) | Pipeline input: products and their photos |
| [outputs_preprocessing/](outputs_preprocessing/) | Stage 1 output: clean product images, their prepared versions for Hunyuan3D-2, and runtimes |
| [sam_outputs/](sam_outputs/) | Stage 1 scratch: segmentation results for the most recent photo |
| `uploads/` | Stage 1 scratch: Gemini saves each result here as `inpainted_result.png`. Keep other files out of this folder, because stage 1 takes the newest file in it as the result. |
| [mesh_outputs/](mesh_outputs/) | Stage 2 output: GLBs and runtimes |
| [benchmarks/](benchmarks/) | Stage 3 output |
| [paper_benchmarks/](paper_benchmarks/) | Three full runs on the same 50 products, and their summary |
| [backblaze_glbs/](backblaze_glbs/) | The GLBs from those three runs |
| [cache/](cache/) | Stage 1 and stage 2 outputs from run 3, ready to reuse |

The checked-in contents of `webscrape_output/`, `outputs_preprocessing/`, `sam_outputs/`, and `mesh_outputs/` come from small test runs.

## Setup

You'll need Linux with an NVIDIA GPU (SAM 2 and Hunyuan3D-2 run on CUDA), Python 3.10 or newer, Google Chrome for Selenium (which downloads a matching driver itself), and Blender on your `PATH` for stage 3.

**1. Python packages.** Install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -r requirements.txt -r Image_Processing/requirements.txt -r WebScrape_Processing/requirements.txt
```

**2. Third-party repositories.** `grounded_sam2/` and `hunyuan/` are recorded as plain gitlinks with no `.gitmodules` file, so cloning this repository (even with `--recursive`) leaves them empty. Clone them at the pinned commits:

```bash
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git grounded_sam2
git -C grounded_sam2 checkout b7a9c29f196edff0eb54dbe14588d7ae5e3dde28

git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git hunyuan
git -C hunyuan checkout f8db63096c8282cb27354314d896feba5ba6ff8a
```

- **Grounded-SAM-2:** install SAM 2 (`pip install -e grounded_sam2`) and download its checkpoints (`cd grounded_sam2/checkpoints && bash download_ckpts.sh`); the pipeline uses `sam2.1_hiera_large.pt`. Grounding DINO is loaded through Hugging Face `transformers` (`IDEA-Research/grounding-dino-tiny`) and downloads on first use.
- **Hunyuan3D-2:** follow its README to install its requirements, the `hy3dgen` package, and the two texture extensions under `hy3dgen/texgen/`.
- **Hunyuan3D-2.1** (only for stage 2's `--shape_model 2.1`): clone it into the repository root and install `timm`. Only its shape code is used, so its own requirements and extensions aren't needed. Its shape weights (about 7.5 GB) download to `~/.cache/hy3dgen/` on first use.

  ```bash
  git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git
  git -C Hunyuan3D-2.1 checkout 82920d6
  pip install timm
  ```

The copies used to produce the results in this repository have local edits on top of those commits:

- `grounded_sam2`: SAM 2's internal imports are changed from `sam2.…` to `grounded_sam2.sam2.…` so it can be imported as `grounded_sam2.sam2`, as `Image_Processing/` does. `sam2/build_sam.py` also aliases `sam2` to `grounded_sam2.sam2` before Hydra builds the model, so config targets such as `sam2.modeling.sam2_base.SAM2Base` still resolve. An empty `grounded_sam2/__init__.py` is added.
- `hunyuan`: in `hy3dgen/texgen/differentiable_renderer/mesh_render.py`, `MeshRender` casts vertex positions to `float` and face indices to `int` before rasterizing.

**3. API keys.** Create a `.env` file in the repository root (it's git-ignored):

```bash
GEMINI_API_KEY=...   # stage 1: photo ranking, prompts, inpainting
OPENAI_API_KEY=...   # only for the single-URL scraper, main.py, and rag_products.py
```

Modules load it with python-dotenv, which searches upward from each module's own folder. A `.env` inside a subfolder is therefore used instead of the root one by the modules in that folder. If `GOOGLE_API_KEY` is also set in your environment, Google's client uses it instead of `GEMINI_API_KEY`.

## Running

Run everything from the repository root.

```bash
# Stage 1 -> outputs_preprocessing/
python preprocess_main.py --clear-uploads-between-items \
    --sam2-checkpoint grounded_sam2/checkpoints/sam2.1_hiera_large.pt

# Stage 2: in a second terminal, start the Hunyuan3D-2 app from inside hunyuan/.
# It serves http://127.0.0.1:8080 and writes to hunyuan/gradio_cache/,
# which are mesh_generation_main.py's defaults.
cd hunyuan && python gradio_app.py --model_path tencent/Hunyuan3D-2 \
    --subfolder hunyuan3d-dit-v2-0 --low_vram_mode

# Then, back in the repository root -> mesh_outputs/
python mesh_generation_main.py

# Stage 3 -> benchmarks/scale_eval.json
python benchmarking_rrmse.py
```

- **Run 7's settings are the final setup,** with the lowest RRMSE measured: 3.32% on run 3's 50 products, against 4.41% for the paper's run 3 (see [Results](#results)). They use stage 2's direct backend, so no app is needed:

  ```bash
  python preprocess_main.py --clear-uploads-between-items \
      --sam2-checkpoint grounded_sam2/checkpoints/sam2.1_hiera_large.pt \
      --skip-inpaint-if-clean --depth-first-ranking bed
  python mesh_generation_main.py --backend direct --seed 6007071 --remove_floaters 1 \
      --octree 384 --max_faces 100000 --view_upscale 1 --photo_projection 1 --texture_size 4096 \
      --shape_model 2.1 --remove_floor 1
  ```
- **Always pass `--clear-uploads-between-items`.** Stage 1 takes the newest file in `uploads/` as each product's inpainting result. Without this flag, if Gemini returns no image, the previous product's result is still the newest file and gets saved under the current product's name.
- `--sam2-checkpoint` defaults to an absolute path on the original development machine.
- `--model_path` and `--subfolder` select the model the paper runs used; each of their GLBs records it in its metadata. Without these options, the app loads the smaller Hunyuan3D-2mini model instead.
- `--low_vram_mode` keeps texture generation within a 16 GB GPU. Without it, texture generation runs out of memory on an RTX 4080. Texture generation must be available, because the app hides **Gen Textured Shape** without it. See `hunyuan/README.md` for the app's other options.
- `mesh_generation_main.py --headless 1` hides the browser window. `--target_faces` doesn't change the generated meshes; see [Stage 2](#stage-2-generate-meshes).
- The runs in [paper_benchmarks/](paper_benchmarks/) predate the step 5 preparation. To reproduce them, run stage 1 with `--skip-hunyuan-prep` and stage 2 with `--use_raw_inpainted 1`, which uploads the inpainted images and leaves background removal to Hunyuan3D-2.
- To prepare images from an earlier stage 1 run without re-running it, use `python -m Hunyuan_Prep.prepare_for_hunyuan`; see [Hunyuan_Prep/](Hunyuan_Prep/). Stage 2 skips products whose GLB already exists, so set a new `--out_dir` to generate meshes from the prepared images.
- `benchmarking_rrmse.py` has no command-line options. To change its input or output paths, edit the defaults of `evaluate()`.
- To record a benchmark run, copy `outputs_preprocessing/preprocessing_runtime.json`, `mesh_outputs/runtimes.json`, and `benchmarks/scale_eval.json` into a new `paper_benchmarks/run#N/` folder, then run `python finalize_benchmarks.py`.

## Results

Mean RRMSE over run 3's 50 products, from stage 3. Seed A is 6007071, the pipeline's seed, and seed B is 22. Each run keeps the changes of the runs before it.

| Run | What changed | Seed A | Seed B |
|---|---|---|---|
| Run 3 (paper) | Gemini's redraw of the chosen photo, Hunyuan3D-2's own background removal, the Hunyuan3D-2 app | 4.41% | |
| Run 4 | Stage 1 cuts the product out itself (step 5) | 4.52% | |
| Run 5 | The listing photo instead of Gemini's redraw for clean product shots (`--skip-inpaint-if-clean`), and stage 2's direct backend with floater removal, a finer grid and 100,000 faces | 4.34% | 4.05% |
| Run 6 | Hunyuan3D-2.1's shape model with floor removal (`--shape_model 2.1 --remove_floor 1`) | 3.50% | 3.37% |
| **Run 7 (final)** | Depth-first photo choice for beds (`--depth-first-ranking bed`) | **3.32%** | **3.15%** |

Run 7 is the final setup. Its meshes' proportions are off by about 3% on average, 1.08 points less than run 3's (95% interval 0.21 to 2.08 points), and 27 of the 50 products are under 3%, against 22 in run 3. Three listings give dimensions that don't match their photos (`bed#2`, `lamp#4` and `shelf#3`); without them, run 7's mean is 3.04% (2.87% at seed B). Beds are still the hardest category, at 6.15%. The paper's own summary reports 4.61% for run 3 because it counts three products twice; this table counts the 50 products once.

Most of the gain came from Hunyuan3D-2.1's shape model (−0.84 points at seed A and −0.68 at seed B). The rest came from better input images: the listing photo instead of Gemini's redraw for clean product shots, and the listing's dimension drawings for beds. Image processing (upscaling, sharpening, contrast, denoising), other Hunyuan3D-2 models and settings, and mesh clean-up all stayed within seed noise. A second view drawn by Gemini made the proportions worse (see [Limitations](#limitations)). Choosing between two candidate meshes per product only helped when the choice used the listing's dimensions, which are the numbers RRMSE is scored against, so the pipeline doesn't do it. Run 7's stage 2 takes about 206 s per product including texturing, against about 67 s for the paper's runs through the app. Every test, with its numbers and scripts, is in [rrmse_study/](rrmse_study/).

## Limitations

- **One view per product.** Stage 2 builds each mesh from a single image, because listings rarely show a product from the other angles a multi-view model needs: of the 42 benchmark listings whose photos could be checked, only 2 show the product straight from the side. The shape model has to estimate the product's depth and the sides that image doesn't show.

  Generating the missing views is an option, for example having Gemini draw each product from the front and the side for Hunyuan3D-2mv, Hunyuan's multi-view model. But generated views are only estimates of what the listing doesn't show and can be inaccurate, so they can raise the RRMSE instead of lowering it. In testing, this raised the mean RRMSE on the 50 benchmark products from 3.32% to 5.62% (from 3.15% to 5.59% at a second seed), so the pipeline doesn't use it. The largest cost was the straight-on front view that Hunyuan3D-2mv requires, which hides depth that a raised three-quarter photo shows. See [rrmse_study/](rrmse_study/#second-view).

## Other scripts and files

| Path | What it is |
|---|---|
| `main.py` | The original single-URL pipeline: scrape a product page, pick a photo, segment, inpaint, generate the mesh with `Mesh_Processing/`, and save metadata to `outputs/metadata/dimensions.json`. **Doesn't run as-is:** importing `WebScrape_Processing/webscrape_processing.py` fails (see [WebScrape_Processing/](WebScrape_Processing/)), and the mesh step uses an older `generate_glb_from_image()` signature. |
| `rag_products.py` | Embeds the products that `main.py` saved to `outputs/metadata/dimensions.json` with OpenAI embeddings (stored in `index.json`), then finds GLBs that match a text query within maximum dimensions and writes them to `outputs/relevant_glbs.json`. When run as a script, it opens the matches in Blender with `utils/view_glbs.py`. |
| `run_blender.py` | Converts a GLB to a `.blend` file and opens it in Blender. Paths are hard-coded. |
| `get_counts.py` | Counts `mesh_outputs/meshes.json` records by `description` and `site`. Current records don't have these fields, so every record is counted as `UNKNOWN`. |
| `update_script.py` | Prints the number of meshes per object type. Its default input, `mesh_outputs/meshes_minimal.json`, isn't in the repository; pass `--input-json mesh_outputs/meshes.json`. |
| `index.json` | Embedding index written by `rag_products.py`. |
| `backblaze_glbs.json` | A `meshes.json`-style list of 40 GLBs, referenced by file name; see [backblaze_glbs/](backblaze_glbs/). |
| `page.html`, `page_filtered.html` | Product-page HTML saved by the single-URL scraper. |
| `image.png` | Sample input for the demo in `Impaint_Processing/nano_banana.py`. |
