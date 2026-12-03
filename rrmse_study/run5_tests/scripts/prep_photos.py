"""Cut out every listing photo with stage 1's Hunyuan_Prep step (SAM 2 + keying) and decide, without
looking at any dimensions, whether it can be a Hunyuan3D-2 input.

usage (PreviewAR env, cwd = repo root): python prep_photos.py photosets.json out_dir
Writes out_dir/<slug>/<k>.png (the prepared image, as stage 1 makes it) and out_dir/prep.json.

A photo is usable when:
  - its border is a plain light background (room scenes fail here),
  - the product doesn't touch the frame edge (so it isn't cropped),
  - there is no text or drawing around it (dimension diagrams, infographics),
  - it shows one object.
Near-identical photos (the same shot at two sizes) are kept once.
"""
import json, sys, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np, cv2
from PIL import Image

ROOT = Path("/home/davin123/PreviewAR_project")
sys.path.insert(0, str(ROOT))
import torch
from Hunyuan_Prep import prepare_for_hunyuan as hp

sets = json.loads(Path(sys.argv[1]).read_text())
CLS = {"couch": "sofa", "cabinet": "cabinet", "shelf": "shelf", "wardrobe": "wardrobe", "lamp": "lamp",
       "stool": "stool", "desk": "desk", "table": "table", "chair": "chair", "bed": "bed"}
CLS = {n: CLS.get(n.split("#")[0], n.split("#")[0]) for n in sets}
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
res_path = out / "prep.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").cuda().eval()


@torch.no_grad()
def class_score(rgb, mask, cls):
    """Best Grounding DINO score for the product's category among boxes that overlap the cutout."""
    img = Image.fromarray(rgb)
    inp = gd_proc(images=img, text=f"{cls}.", return_tensors="pt").to("cuda")
    out = gd(**inp)
    r = gd_proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.15, text_threshold=0.15,
                                                       target_sizes=[img.size[::-1]])[0]
    ys, xs = np.nonzero(mask)
    mb = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    best = 0.0
    for b, sc in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy()):
        ix = max(0, min(b[2], mb[2]) - max(b[0], mb[0])) * max(0, min(b[3], mb[3]) - max(b[1], mb[1]))
        ua = (b[2] - b[0]) * (b[3] - b[1]) + (mb[2] - mb[0]) * (mb[3] - mb[1]) - ix
        if ua > 0 and ix / ua > 0.5:
            best = max(best, float(sc))
    return round(best, 3)


pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml")
ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()


def features(rgb, mask):
    H, W = mask.shape
    bg = hp.estimate_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    r = max(3, int(0.01 * max(H, W)))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    extra = ((diff > 60) & ~near).astype(np.uint8)  # strong marks only: soft floor shadows don't count
    n, lab, st, _ = cv2.connectedComponentsWithStats(extra, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    min_a = 0.00002 * H * W
    clutter = areas[areas >= min_a]
    m = mask.astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    comp = np.sort(st2[1:, cv2.CC_STAT_AREA])[::-1]
    return {"clutter_n": int(len(clutter)), "clutter_frac": round(float(clutter.sum() / (H * W)), 5),
            "mask_frac": round(float(mask.mean()), 4),
            "main_comp_frac": round(float(comp[0] / comp.sum()), 4) if len(comp) else 0.0}


def signature(canvas: Image.Image):
    a = np.asarray(canvas)
    sm = cv2.resize(a, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return sm


for name, v in sets.items():
    if name in res and len(res[name]) == len(v["photos"]):
        continue
    slug = name.replace("#", "-")
    rows, sigs = [], []
    for k, src in enumerate(v["photos"]):
        dst = out / slug / f"{k:02d}.png"
        t0 = time.time()
        row = {"k": k, "src": src, "png": None}
        try:
            rgb = np.asarray(Image.open(src).convert("RGB"))
            row["size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
            with ctx:
                mask, info = hp.cut_out_object(rgb, pred)
            canvas, frame = hp.frame_on_square(rgb, mask)
            dst.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(dst)
            Image.fromarray(mask.astype(np.uint8) * 255).save(dst.with_suffix(".mask.png"))
            row["class_score"] = class_score(rgb, mask, CLS.get(name, name.split("#")[0]))
            row.update(png=str(dst), mask_source=info.get("mask_source"), touches_edge=frame["touches_edge"],
                       aspect_wh=frame["object_aspect_wh"], bbox=frame["object_bbox_xyxy"], **features(rgb, mask))
            sig = signature(canvas)
            dup = None
            for j, s in sigs:
                if np.abs(sig - s).mean() < 6:  # same shot (0-255 scale)
                    dup = j; break
            row["dup_of"] = dup
            if dup is None:
                sigs.append((k, sig))
            row["usable"] = bool(not frame["touches_edge"] and row["clutter_n"] <= 6 and row["clutter_frac"] < 0.002
                                 and row["main_comp_frac"] >= 0.9 and row["mask_frac"] >= 0.03 and dup is None
                                 and row["class_score"] >= 0.3)
        except Exception as e:
            row.update(error=str(e)[:200], usable=False)
        row["sec"] = round(time.time() - t0, 2)
        rows.append(row)
    res[name] = rows
    res_path.write_text(json.dumps(res, indent=1))
    print(name, "usable", [r["k"] for r in rows if r.get("usable")], "of", len(rows), flush=True)
