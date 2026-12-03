"""Noise level of run 5's Hunyuan inputs (object pixels only), by source (Gemini redraw vs listing photo)."""
import json, numpy as np
from PIL import Image
from scipy import ndimage
def estimate_sigma(rgb, obj):
    # Donoho's MAD estimate on the finest Haar diagonal band (what skimage does with db2), object pixels only
    g = rgb.mean(-1); H, W = (g.shape[0] // 2) * 2, (g.shape[1] // 2) * 2
    g = g[:H, :W]; m = ndimage.binary_erosion(obj, iterations=3)[:H, :W]
    hh = (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2]) / 2
    mm = m[0::2, 0::2] & m[0::2, 1::2] & m[1::2, 0::2] & m[1::2, 1::2]
    return float(np.median(np.abs(hh[mm])) / 0.6745)
from common import *
idx = {r["name"]: r for r in json.load(open(RUN5 / "impainted_images.json"))["impainted_images"]}
rows = []
for n in NAMES:
    im = Image.open(RUN5_IMG[n]); a = np.asarray(im)
    if n == NAMES[0]: print("mode", im.mode, im.size)
    rgb = a[..., :3].astype(np.float32)
    if a.shape[-1] == 4: obj = a[..., 3] > 250
    else: obj = np.abs(rgb - 254).max(-1) > 6
    sig = estimate_sigma(rgb, obj)
    src = idx[n].get("run5_input", {}).get("source", "?")
    rows.append((n, sig, "photo" if "listing photo" in src.lower() or "photo" in src.lower() and "gemini" not in src.lower() else "gemini", src))
for n, s, k, src in rows: print(f"{n:10s} sigma {s:5.2f}  {k:6s} {src[:60]}")
for k in ("gemini", "photo"):
    v = [s for _, s, kk, _ in rows if kk == k]; print(k, len(v), "median sigma %.2f, max %.2f (0-255 scale)" % (np.median(v), max(v)))
