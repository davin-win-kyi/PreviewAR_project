# outputs_preprocessing

Stage 1 output, written by `preprocess_main.py`; pass `--output-dir` to write elsewhere. Stage 2 reads `impainted_images.json`. See the [main README](../README.md) for the full pipeline.

The checked-in contents come from a single test product (`bed#1`) and predate `hunyuan_ready/`.

| Path | Contents |
|---|---|
| `impainted_images/<name>.png` | The clean product image from Gemini, one per product |
| `hunyuan_ready/<name>.png` | The product cut out and centered on a transparent 1024×1024 canvas, which stage 2 uploads; see [Hunyuan_Prep/](../Hunyuan_Prep/) |
| `impainted_images.json` | One record per input product (below) |
| `preprocessing_runtime.json` | Per-product wall-clock time for photo ranking, prompts, segmentation, inpainting, and preparing the image for Hunyuan3D-2, plus the average over successful products |

## `impainted_images.json`

```json
{
  "impainted_images": [
    {
      "url": "https://www.example.com/products/123",
      "object_type": "couch",
      "site": "amazon",
      "name": "couch#1",
      "standardized_dimensions": { "l": 84.0, "w": 35.0, "h": 33.5 },
      "impainted_image_path": "/absolute/path/to/outputs_preprocessing/impainted_images/couch#1.png",
      "status": "ok",
      "hunyuan_ready_image_path": "/absolute/path/to/outputs_preprocessing/hunyuan_ready/couch#1.png",
      "hunyuan_prep": {
        "status": "ok",
        "mask_source": "sam",
        "object_aspect_wh": 1.83,
        "output_aspect_wh": 1.8277,
        "touches_edge": [],
        "keyed_pixels_dropped": 0.165,
        "...": "..."
      }
    }
  ]
}
```

`status` is `"ok"` or `"fail"`. Failed products have an empty `impainted_image_path`.

Records of products whose chosen photo was used without a Gemini redraw (`--skip-inpaint-if-clean`, `--depth-first-ranking`) also have:

| Field | Meaning |
|---|---|
| `inpainting` | `{"skipped": true, "reason": ..., "drawing": ..., "check": ...}`: why the redraw was skipped, whether the image is a product drawing (prepared with its dimension lines and labels erased), and the clean-shot check's details |
| `ranking` | With `--depth-first-ranking`: Gemini's reasoning and the `selection` entry (the depth-first pick, Gemini's own pick, the winner's view and whether it's a drawing) |
| `paint_image_path`, `paint_image_source` | For a drawing: the prepared photo stage 2's direct backend textures the mesh from, and the listing photo it came from (cleaned by Gemini unless it was already a clean shot) |

`hunyuan_ready_image_path` and `hunyuan_prep` describe the image prepared for Hunyuan3D-2; [Hunyuan_Prep/](../Hunyuan_Prep/#output-record) explains the fields. If that step fails, `hunyuan_prep` holds the error, `hunyuan_ready_image_path` is absent, and stage 2 uses the inpainted image instead. Stage 1 doesn't add the fields when run with `--skip-hunyuan-prep`, but records that already have them keep them; stage 2's `--use_raw_inpainted 1` ignores them.

## `preprocessing_runtime.json`

```json
{
  "runtimes": [
    { "url": "https://www.example.com/products/123", "object_type": "couch", "runtime_sec": 42.7, "status": "ok" }
  ],
  "average_runtime_sec": 42.7
}
```

Failed products also have an `error` message.

## Re-running

- Both JSON files are rewritten on every run and list only the products in the current input.
- A product is skipped if its record in `impainted_images.json` points to an image that exists (its old records are kept unchanged), or if `impainted_images/<name>.png` exists. Delete the image to process the product again.
- A skipped product is still prepared for Hunyuan3D-2 if it has no prepared image yet, and the two fields are added to its record. Delete the prepared image to prepare it again.
- Paths in the JSON files are absolute.
