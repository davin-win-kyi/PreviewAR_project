"""Cut out every listing photo with stage 1's Hunyuan_Prep step (SAM 2 + keying), keep only the largest
piece (drops a drawing's labels, arrows and side panels), and record checks that don't look at any
dimensions. usage (PreviewAR env, cwd = repo root): python prep7.py
Writes r7/prep/<slug>/<k>.png (prepared like stage 1's hunyuan_ready images), <k>.mask.png, and
r7/results/prep7.json.

A photo can be an input when:
  - its border is a plain light background (room scenes fail the cutout),
  - the product doesn't touch the frame edge (not cropped),
  - Grounding DINO finds the product's category on the cutout (score >= 0.3),
  - after dropping separate pieces (labels), at most 15% of the cutout is lost (one object),
  - it isn't a repeat of an earlier photo.
Unlike run 5, text and drawing marks around the product are allowed: they are dropped with the
separate pieces, so dimension drawings of the bare product count."""
import json, sys, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np, cv2
from PIL import Image

ROOT = Path("/home/davin123/PreviewAR_project")
R7 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from Hunyuan_Prep import prepare_for_hunyuan as hp

sets = json.load(open(R7 / "results/photosets.json"))
CLS = {"couch": "sofa"}
out = R7 / "prep"; out.mkdir(exist_ok=True)
res_path = R7 / "results/prep7.json"
res = json.loads(res_path.read_text()) if res_path.exists() else {}

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").cuda().eval()


@torch.no_grad()
def class_score(rgb, mask, cls):
    img = Image.fromarray(rgb)
    inp = gd_proc(images=img, text=f"{cls}.", return_tensors="pt").to("cuda")
    o = gd(**inp)
    r = gd_proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=0.15, text_threshold=0.15,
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


def largest_piece(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask, 0.0
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return lab == keep, round(float(1 - areas.max() / areas.sum()), 4)


def clutter(rgb, mask):
    H, W = mask.shape
    bg = hp.estimate_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    r = max(3, int(0.01 * max(H, W)))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
    extra = ((diff > 60) & ~near).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(extra, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas[areas >= 0.00002 * H * W]
    return int(len(big)), round(float(big.sum() / (H * W)), 5)


pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml")
ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()

for name, v in sets.items():
    if not v["photos"] or (name in res and len(res[name]) == len(v["photos"])):
        continue
    slug = name.replace("#", "-"); cls = CLS.get(name.split("#")[0], name.split("#")[0])
    rows, sigs = [], []
    for k, src in enumerate(v["photos"], start=1):
        dst = out / slug / f"{k:02d}.png"
        t0 = time.time(); row = {"k": k, "src": src, "png": None}
        try:
            rgb = np.asarray(Image.open(src).convert("RGB"))
            row["size"] = [int(rgb.shape[1]), int(rgb.shape[0])]
            with ctx:
                mask, info = hp.cut_out_object(rgb, pred)
            row["clutter_n"], row["clutter_frac"] = clutter(rgb, mask)
            mask, dropped = largest_piece(mask)
            canvas, frame = hp.frame_on_square(rgb, mask)
            dst.parent.mkdir(parents=True, exist_ok=True); canvas.save(dst)
            Image.fromarray(mask.astype(np.uint8) * 255).save(dst.with_suffix(".mask.png"))
            row.update(png=str(dst), mask_source=info.get("mask_source"), touches_edge=frame["touches_edge"],
                       aspect_wh=frame["object_aspect_wh"], dropped_frac=dropped, mask_frac=round(float(mask.mean()), 4),
                       class_score=class_score(rgb, mask, cls))
            sig = cv2.resize(np.asarray(canvas), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            row["dup_of"] = next((j for j, s in sigs if np.abs(sig - s).mean() < 6), None)
            if row["dup_of"] is None: sigs.append((k, sig))
            row["usable"] = bool(not frame["touches_edge"] and row["mask_frac"] >= 0.03 and row["class_score"] >= 0.3
                                 and dropped <= 0.15 and row["dup_of"] is None)
        except Exception as e:
            row.update(error=str(e)[:160], usable=False)
        row["sec"] = round(time.time() - t0, 2); rows.append(row)
    res[name] = rows
    res_path.write_text(json.dumps(res, indent=1))
    print(name, "usable", [r["k"] for r in rows if r.get("usable")], "of", len(rows), flush=True)
