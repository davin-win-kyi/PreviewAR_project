"""Re-decide which cutouts are usable from the saved full-size masks, without re-running SAM 2.

Labels and lines far from the product (dimension diagrams) are fine: only the product's mask is used.
Marks close to the product are not, since they may have merged into or cut the mask.
usage: rescreen.py prep.json
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/home/davin123/PreviewAR_project")
from Hunyuan_Prep import prepare_for_hunyuan as hp

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
gd_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
gd = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny").cuda().eval()
CLS = {"couch": "sofa"}
DISTRACT = ["pillow", "cushion", "blanket", "tray", "rug", "plant", "basket", "box", "vase", "book"]


@torch.no_grad()
def class_check(rgb, mask, target):
    """Label Grounding DINO gives the cutout when the product's category competes with accessories
    (a one-word prompt labels a cushion "sofa" at 0.85). Returns (label, score)."""
    img = Image.fromarray(rgb)
    text = " . ".join([target] + DISTRACT) + " ."
    inp = gd_proc(images=img, text=text, return_tensors="pt").to("cuda")
    out = gd(**inp)
    r = gd_proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.2, text_threshold=0.2,
                                                       target_sizes=[img.size[::-1]])[0]
    ys, xs = np.nonzero(mask)
    mb = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    best = ("none", 0.0)
    labels = r.get("text_labels", r.get("labels"))
    for b, sc, lab in zip(r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(), labels):
        ix = max(0, min(b[2], mb[2]) - max(b[0], mb[0])) * max(0, min(b[3], mb[3]) - max(b[1], mb[1]))
        ua = (b[2] - b[0]) * (b[3] - b[1]) + (mb[2] - mb[0]) * (mb[3] - mb[1]) - ix
        if ua > 0 and ix / ua > 0.5 and float(sc) > best[1]:
            best = (str(lab), float(sc))
    return best[0], round(best[1], 3)


p = Path(sys.argv[1]); prep = json.loads(p.read_text())
for name, rows in prep.items():
    for r in rows:
        if not r.get("png"):
            continue
        mpath = Path(r["png"]).with_suffix(".mask.png")
        if not mpath.exists():
            continue
        mask = np.asarray(Image.open(mpath)) > 127
        rgb = np.asarray(Image.open(r["src"]).convert("RGB"))
        H, W = mask.shape
        bg = hp.estimate_background(rgb)
        diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
        rr = max(3, int(0.01 * max(H, W)))
        k = lambda n: np.ones((2 * n + 1, 2 * n + 1), np.uint8)
        inner = cv2.dilate(mask.astype(np.uint8), k(rr)) > 0
        outer = cv2.dilate(mask.astype(np.uint8), k(4 * rr)) > 0
        near = (diff > 60) & outer & ~inner
        r["near_marks_frac"] = round(float(near.sum() / (H * W)), 5)
        target = CLS.get(name.split("#")[0], name.split("#")[0])
        r["class_label"], r["class_label_score"] = class_check(rgb, mask, target)
        r["usable"] = bool(not r["touches_edge"] and r["near_marks_frac"] < 0.0005 and r["main_comp_frac"] >= 0.9
                           and r["mask_frac"] >= 0.03 and r.get("dup_of") is None
                           and target in r["class_label"] and r["class_label_score"] >= 0.3)
    print(name, "usable", [r["k"] for r in rows if r.get("usable")], "of", len(rows))
p.write_text(json.dumps(prep, indent=1))
