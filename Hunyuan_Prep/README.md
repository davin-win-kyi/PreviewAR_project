# Hunyuan_Prep

The last step of stage 1. It cuts each inpainted product image out of its background and centers it on a square, transparent canvas, so that Hunyuan3D-2 gets a complete, consistently framed product with its proportions unchanged. See the [main README](../README.md) for the full pipeline.

## Why

Without this step, stage 2 uploads Gemini's image and Hunyuan3D-2 removes the background itself, with `rembg`'s u2net model. On Gemini's white backgrounds, that model often loses light or thin parts of the product. On run 3's 50 images ([cache/](../cache/)) it erased `bed#1`'s headboard, `table#3`'s white legs, three of `desk#5`'s legs and most of `table#4`'s, and left `shelf#5` and `desk#3` faint, so the shape model saw incomplete products.

Its masks also leave faint, nearly transparent pixels across most of the background. Hunyuan3D-2 frames its input around every pixel that isn't fully transparent, so for most images it framed the whole picture rather than the product.

## How it works

`prepare_for_hunyuan(image_path, out_path, sam2_predictor=...)` in `prepare_for_hunyuan.py`:

1. **Background color.** Takes the median of the light, gray pixels along the image border. Gemini's "white" ranges from about 243 to 255.
2. **Keying.** Pixels that differ from the background color by more than 10 in any channel are the candidate product. Background-colored regions connected to the border are background. Enclosed regions that match the background closely look see-through, such as the gaps between shelves. Keying keeps thin and light-colored parts, but it also keeps the soft floor shadows that Gemini sometimes draws, and it can't tell a surface lit to pure white from the background.
3. **SAM 2.** SAM 2 draws the product's outline, which drops shadows and keeps white surfaces.
   - The image is first padded with background color. SAM 2 can't separate an object that fills the whole frame, and Gemini's output usually does.
   - SAM 2 is prompted with the keyed bounding box. If none of its masks passes the checks below, it's prompted again with points inside u2net's mask.
   - u2net is the background-removal model Hunyuan3D-2 uses (through `rembg`). It misses light and thin parts, but it leaves out shadows, which makes it a good check on SAM 2.
   - A mask passes if at most 5% of its area is certain background, and it covers at least 80% of u2net's mask. Certain background means pixels that are background-colored, more than 2% of the image away from the keyed product, and outside u2net's mask. The u2net check is skipped when u2net found less than 20% of the keyed area.
   - The highest-scoring mask that passes is used, minus any certain background and any see-through-looking regions that u2net also leaves out. If no mask passes, the keyed mask is used.
4. **Cleanup.** Drops specks and fills pinholes.
5. **Framing.** Crops to the product and pastes it in the middle of a 1024×1024 transparent canvas, scaled uniformly so that its longer side fills 85% of the canvas. That's the margin Hunyuan3D-2's shape model uses, so its own framing step leaves these images essentially unchanged. Transparent pixels are white, as in Hunyuan3D-2's own cutouts.

The output is an RGBA PNG. Stage 2 uploads it with the app's **Remove Background** option turned off, so Hunyuan3D-2 uses its alpha channel as the mask.

On run 3's 50 images:

- Every product got a SAM 2 mask.
- The product's width-to-height ratio changed by at most 0.2% during framing, from pixel rounding.
- Each image took 0.7–1.0 s on an RTX 4080.

## Tests

Six furniture scenes were rendered in Blender at known sizes, in Gemini's style: a plain background, soft floor shadows, and white surfaces that clip to pure white. The share of each object's true outline matched (intersection over union) was:

| Scene | This step | Hunyuan3D-2's own background removal |
|---|---|---|
| White table, thin white legs | 95% | 2% |
| Floor lamp, thin pole, bright shade | 98% | 95% |
| Bench running off both image edges | 99% | 8% |
| Dark stool with a floor shadow | 98% | 97% |
| Gray sofa on a light gray background | 99% | 99% |
| White open bookcase | 65% | 66% |

Both methods fill in the white bookcase's see-through gaps, because they look the same as its white surfaces. The bookcase's outline, and so its proportions, stay within 2.3% of the truth.

On run 3's 50 products, the prepared images and Hunyuan3D-2's own cutouts give the same mean RRMSE within seed noise: 4.40% and 4.46%, each averaged over run 3's seed and seed 11. The prepared images fix products whose cutout lost parts (wardrobe#4 5.1% → 0.7%, table#3 6.4% → 2.5%), and do slightly worse on some beds, whose length Hunyuan3D-2 underestimates with either input. Sharpening, upscaling, contrast and tone changes to the prepared image don't move the mean either, because Hunyuan3D-2 shrinks every input to 512 px and most of the remaining error is depth that a straight-on photo doesn't show.

## Usage

Stage 1 runs this step after inpainting, using the SAM 2 model it has already loaded. On re-runs it also prepares any product that doesn't have a prepared image yet. Pass `--skip-hunyuan-prep` to turn it off.

The step uses `rembg`, which Hunyuan3D-2 already depends on. If its u2net weights (about 170 MB) aren't on the machine yet, `rembg` downloads them on the first run, to `$U2NET_HOME` if set, otherwise to `.u2net` inside `$XDG_DATA_HOME` or your home folder. VS Code's snap terminal sets `$XDG_DATA_HOME`, so weights downloaded from there end up under `~/snap/code/`.

To prepare images that stage 1 already produced, without re-running stage 1, run this from the repository root:

```bash
# Prepare every product in outputs_preprocessing/impainted_images.json, and update that file
python -m Hunyuan_Prep.prepare_for_hunyuan

# Prepare a single image
python -m Hunyuan_Prep.prepare_for_hunyuan --image in.png --output out.png
```

| Option | Default | Effect |
|---|---|---|
| `--index` | `outputs_preprocessing/impainted_images.json` | Stage 1 index to prepare images for |
| `--out-dir` | `outputs_preprocessing/hunyuan_ready/` | Where to write prepared images |
| `--force` | off | Redo products that already have a prepared image |
| `--no-sam` | off | Use keying only: faster and needs no GPU, but keeps shadows |
| `--sam2-checkpoint` | `grounded_sam2/checkpoints/sam2.1_hiera_large.pt` | SAM 2 weights |
| `--size`, `--border-ratio` | `1024`, `0.15` | Canvas size, and the margin around the product |

## Skipping the Gemini redraw

Gemini can change a product's proportions while it redraws it. Run 3's `couch#5` came back about 19% wider than its IKEA listing photo, which was already a clean white-background shot. Hunyuan3D-2's mesh from the photo itself had an RRMSE of 1.9% on average over two seeds, against 7.7% from Gemini's image.

`check_clean_product_shot(image_path, sam2_predictor=...)` decides whether a photo can go to Hunyuan3D-2 as it is. It needs:

- a plain light background,
- the product fully inside the frame,
- one object,
- no text or drawing near the product (at most four strong marks within six margins of it).

With `preprocess_main.py --skip-inpaint-if-clean`, stage 1 runs this check on the photo its ranking picks. If the photo passes, stage 1 skips the Gemini prompt and inpainting calls and prepares the photo directly. The record then has `"inpainting": {"skipped": true, ...}`. Off by default.

## Product drawings

Many listings include a dimension drawing: a render of the bare product, often from a raised three-quarter view that shows all three of its dimensions, with dimension lines, arrows and labels around it. Stage 1's depth-first ranking (`preprocess_main.py --depth-first-ranking`) can pick one, and this step prepares it without a Gemini redraw:

- `check_clean_product_shot(image_path, sam2_predictor=..., allow_drawing=True)` counts marks around the product only to set `"drawing"`, not against the image. For a drawing, the rest of the check runs on the cutout prepared below.
- `prepare_for_hunyuan(..., drawing=True)` first erases the annotation strokes with `erase_thin_strokes`. These are the non-background pixels that an opening with a 5 px disc (`STROKE_WIDTH_PX`) removes and that lie more than 2 px from what survives it, so dimension lines and label text touching the product go, and its edges and thicker parts stay. The step then cuts the product out and keeps only the largest piece (`cut_out_object(..., keep_largest_piece=True)`), which drops labels, badges and side panels. Labels printed on the product itself, inside its outline, stay.

Run 3's photos are about 500 px, where dimension lines are 1–2 px wide and legs and rails at least 5 px. On the 12 drawings run 7 tested, the strokes were 0–11% of the non-background pixels. Without erasing them, the leftover lines turned into thin plates in the meshes: at one seed `table#1` went from 8.9% to 20.3% RRMSE and `desk#3` from 1.1% to 10.0%. With them erased, the two came out at 8.9% and 3.5%. See [rrmse_study/](../rrmse_study/#run-7).

## Output record

The step adds two fields to the product's record in `impainted_images.json`:

- `hunyuan_ready_image_path`: the prepared image.
- `hunyuan_prep`: how the image was made.

| `hunyuan_prep` field | Meaning |
|---|---|
| `mask_source` | `"sam"` or `"key"` |
| `object_aspect_wh`, `output_aspect_wh` | The product's width-to-height ratio before and after framing |
| `touches_edge` | Sides where the product reaches the edge of Gemini's image and may be cut off |
| `keyed_pixels_dropped` | Share of the keyed pixels that SAM 2 left out, mostly shadows |
| `drawing`, `strokes_erased_share`, `dropped_pieces_share` | Only for a product drawing: the share of non-background pixels erased as annotation strokes, and the share of the cutout dropped as separate pieces |

If the step fails, `hunyuan_prep` is `{"status": "fail", "error": ...}` and there's no prepared image. Stage 2 then falls back to the inpainted image.

## Limits

- It can't restore parts that Gemini's image cuts off at the frame edge. `touches_edge` flags those products; 11 of run 3's 50 touch at least one edge.
- It doesn't change the camera angle. Showing the product from another angle would mean generating new image content, which can change its proportions.
- It doesn't undo proportion changes Gemini makes while redrawing the product.
- On a white background, see-through gaps in white furniture can be filled in, as with the test bookcase above.
- It needs a plain, light background, as the inpainting prompt requests. If the image border has none, the step fails and stage 2 falls back to Hunyuan3D-2's own background removal.
