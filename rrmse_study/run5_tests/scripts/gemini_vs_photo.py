"""Which listing photo did run 3's Gemini image come from, and did Gemini change the product's proportions?
Compares the outline of run 3's prepared image with each listing-photo cutout.
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
ROOT = Path("/home/davin123/PreviewAR_project")
prep = json.load(open(sys.argv[1]))

def mask_of(png):
    a = np.asarray(Image.open(png).convert("RGBA"))[..., 3] > 127
    ys, xs = np.nonzero(a)
    return a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

def shape_iou(a, b, n=128):
    # outlines compared after stretching both bboxes to the same square: ignores the aspect ratio
    A = cv2.resize(a.astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA) > 0
    B = cv2.resize(b.astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA) > 0
    return (A & B).sum() / max(1, (A | B).sum())

out = {}
for name, rows in prep.items():
    g = mask_of(ROOT / "rrmse_study/run4_prepared/hunyuan_ready" / f"{name}.png")
    g_asp = g.shape[1] / g.shape[0]
    best = None
    for r in rows:
        if not r.get("png"): continue
        m = mask_of(r["png"])
        for flip in (False, True):
            mm = m[:, ::-1] if flip else m
            s = shape_iou(g, mm)
            if best is None or s > best[0]:
                best = (s, r["k"], flip, m.shape[1] / m.shape[0])
    if best:
        s, k, flip, p_asp = best
        out[name] = {"photo": k, "flipped": flip, "shape_iou": round(float(s), 3), "gemini_aspect": round(g_asp, 3),
                     "photo_aspect": round(p_asp, 3), "aspect_change_pct": round(100 * (g_asp / p_asp - 1), 1)}
        print(f"{name:11s} photo {k:2d}{' (mirrored)' if flip else ''}  match {s:.2f}  aspect gemini {g_asp:.3f} photo {p_asp:.3f}  change {100*(g_asp/p_asp-1):+.1f}%")
json.dump(out, open(sys.argv[2], "w"), indent=1)
