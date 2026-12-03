# Mesh_Processing

Runs Hunyuan3D-2 in-process to turn an image into a textured GLB. By default stage 2 (`mesh_generation_main.py`) drives Hunyuan3D-2's Gradio app instead; `--backend direct` uses `direct_generation.py` from this folder (below). `get_mesh.py` is used by the older `main.py` and for timing generation directly. See the [main README](../README.md) for the full pipeline.

## Usage

```python
from Mesh_Processing.get_mesh import get_pipelines, generate_glb_from_image

shape_pipe, paint_pipe = get_pipelines()  # load once

glb_path, shape_sec, paint_sec, export_sec = generate_glb_from_image(
    image_path="outputs_preprocessing/impainted_images/couch#1.png",
    out_glb="outputs/couch#1.glb",
    shape_pipeline=shape_pipe,
    paint_pipeline=paint_pipe,
)
```

- `get_pipelines()` loads `Hunyuan3DDiTFlowMatchingPipeline` (shape) and `Hunyuan3DPaintPipeline` (texture) from `tencent/Hunyuan3D-2`, with attention slicing and xFormers memory-efficient attention enabled on the paint pipeline.
- `generate_glb_from_image()` generates the shape, paints it, exports the GLB, and returns the path plus the seconds spent on each of the three steps. It synchronizes CUDA around each step so the timings are accurate.

`main.py` still calls an older two-argument version of `generate_glb_from_image()` and needs updating to this signature.

Running `python -m Mesh_Processing.get_mesh` from the repository root generates a mesh from a demo image and prints the timings. Its paths are absolute, so edit them in the `__main__` block first.

## Stage 2 without the Gradio app

`direct_generation.py` runs Hunyuan3D-2's shape and paint pipelines in-process for stage 2, as an alternative to driving the Gradio app with Selenium:

```bash
python mesh_generation_main.py --backend direct --seed 11
```

With no other options it matches what stage 2 gets from the app's **Gen Textured Shape** button: DiT v2.0, 30 steps, guidance 5, octree 256, 40,000 faces, the turbo paint model, a 2048 px texture, and the app's low-VRAM model offloading. Unlike the app, the seed is set for every product, so a run can be repeated exactly.

| Option | Default | Effect |
|---|---|---|
| `--seed` | 1234 | Seed for every product |
| `--remove_floaters` | 0 | 1 = drop small disconnected pieces before face reduction (the app has this step commented out) |
| `--octree` | 256 | Marching-cubes resolution; higher keeps finer detail |
| `--max_faces` | 40000 | Faces kept after reduction |
| `--view_upscale` | 0 | 1 = 4x Real-ESRGAN on each 512 px view the paint model generates, before baking. The app stretches them to 2048 px instead. The weights (64 MB) download to `~/.cache/realesrgan/` on first use. |
| `--photo_projection` | 0 | 1 = also bake the product photo onto the surfaces it shows. The photo's camera angle is found by fitting the mesh's outline to the photo's, and its shading is matched to the delit views first. |
| `--texture_size` | 2048 | Texture map size |
| `--paint_model` | `turbo` | `full` uses the non-turbo paint model (`hunyuan3d-paint-v2-0`), which matched product photos better in testing (LPIPS 0.295 vs 0.328 on 10 products). It fails with CPU offloading, so it runs without it and needs the GPU to itself; it fits on a 16 GB card. |
| `--shape_model` | `2.0` | `2.1` generates the shape with Hunyuan3D-2.1's DiT (3.3B parameters) instead of Hunyuan3D-2's v2.0; texturing still uses Hunyuan3D-2's paint pipeline. On run 3's 50 products with run 5's settings and `--remove_floor 1` it lowered the mean RRMSE from 4.34% to 3.50% at run 5's seed and from 4.05% to 3.37% at a second seed, mostly by fixing beds that Hunyuan3D-2 made too square. It takes about 60 s and 11.5 GB of GPU memory per shape, and moves to the CPU while the paint models run. |
| `--hy21_path` | `Hunyuan3D-2.1/` in the repository | Where the Hunyuan3D-2.1 checkout is (see Requirements) |
| `--remove_floor` | 0 | 1 = cut off a floor slab the shape model built under the product: a thin layer at the bottom much wider than the product above it, or, failing that, a thin band in the lower half of the mesh that the legs poke through, at least 1.5 times as wide as both what's above it and what's below it (only the band's faces outside the product's footprint are dropped). Hunyuan3D-2.1 sometimes builds one and joins it to the legs, so floater removal can't catch it: once in 100 meshes from run 5's images, and 7 times in 48 from listing drawings, 2 of them raised. Hunyuan3D-2 didn't in testing, so there it changes nothing. |

The meshes and records go to the same places as with the app. `meshes.json` also records each product's seed, and `runtimes.json` splits the time into shape and texture.

If a stage 1 record has `paint_image_path`, the direct backend builds the shape from the record's prepared image as usual but textures the mesh from that image (and bakes that photo with `--photo_projection`). Stage 1's depth-first ranking sets it when the shape image is a product drawing, whose flat colors and printed labels shouldn't end up in the texture. `meshes.json` then records `paint_image_path` too. The Gradio backend ignores it.

## Requirements

- `hy3dgen`, installed from `hunyuan/` together with its texture extensions (see the [main README's setup section](../README.md#setup)).
- xFormers, for `enable_xformers_memory_efficient_attention()`.
- A CUDA GPU.
- For `--shape_model 2.1` only: a checkout of [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) (`git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1` in the repository root, or anywhere with `--hy21_path`; tested at commit `82920d6`) and the `timm` package (`pip install timm`; tested with 1.0.15). Its shape weights (7.5 GB) download to `~/.cache/hy3dgen/tencent/Hunyuan3D-2.1` on first use. Only its `hy3dshape` folder is used; nothing in it needs compiling.

`outputs/` holds two sample GLBs from standalone runs.
