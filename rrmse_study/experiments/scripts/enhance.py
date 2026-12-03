"""Non-generative image variants of the prepared cutouts (RGBA, product centered at 85%).

up2x      2x Lanczos upscale + light unsharp mask (a "resolution improvement"; Hunyuan then cubic-downsamples 4x)
aa512     area-downsample to Hunyuan's 512 px working size, so its cubic resize does nothing (no aliasing)
sharp     aa512 + unsharp mask (sigma 1 px, amount 0.8)
clahe     local contrast (CLAHE on L of Lab, clip 2.0, 8x8 tiles), product pixels only
tone      auto-levels on the product's luminance (p1 -> 3%, p99 -> 94%), so white surfaces separate from the white background
bilateral edge-preserving smoothing (flattens wood grain / fabric texture, keeps shading and edges)
soft      feathered matte edge (alpha blurred, sigma 1.5 px at 1024)
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def load(p):
    a = np.asarray(Image.open(p).convert("RGBA"))
    return a[..., :3].astype(np.float32) / 255, a[..., 3].astype(np.float32) / 255

def save(p, rgb, alpha):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(rgb, 0, 1); alpha = np.clip(alpha, 0, 1)
    rgb = rgb * (alpha[..., None] > 0) + (alpha[..., None] == 0)  # transparent pixels white, as in the prep step
    out = np.dstack([rgb, alpha]) * 255 + 0.5
    Image.fromarray(out.astype(np.uint8)).save(p)

def unsharp(rgb, sigma, amount):
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    return rgb + amount * (rgb - blur)

def lum(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]

def v_up2x(rgb, a):
    rgb2 = cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    a2 = cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    return unsharp(rgb2, 1.5, 0.5), a2

def v_aa512(rgb, a):
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA), cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)

def v_sharp(rgb, a):
    r, al = v_aa512(rgb, a)
    return unsharp(r, 1.0, 0.8), al

def v_clahe(rgb, a):
    m = a > 0.5
    lab = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    L = lab[..., 0].copy()
    L[~m] = int(np.median(L[m]))           # neutral fill so the background doesn't drive the tiles
    L2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(L)
    lab[..., 0] = np.where(m, L2, lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255, a

def v_tone(rgb, a):
    m = a > 0.5
    Y = lum(rgb)
    lo, hi = np.percentile(Y[m], 1), np.percentile(Y[m], 99)
    Y2 = 0.03 + (Y - lo) * (0.94 - 0.03) / max(hi - lo, 1e-3)
    gain = Y2 / np.maximum(Y, 1e-3)
    return rgb * np.clip(gain, 0, 4)[..., None], a

def v_bilateral(rgb, a):
    out = cv2.bilateralFilter((rgb * 255).astype(np.uint8), d=9, sigmaColor=35, sigmaSpace=9)
    return out.astype(np.float32) / 255, a

def v_soft(rgb, a):
    return rgb, cv2.GaussianBlur(a, (0, 0), 1.5)

VARIANTS = {k[2:]: v for k, v in globals().items() if k.startswith("v_")}

if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    names = sys.argv[3:]
    for var, f in VARIANTS.items():
        for n in names:
            rgb, a = load(src / f"{n}.png")
            r2, a2 = f(rgb, a)
            save(dst / var / f"{n}.png", r2, a2)
        print(var, "done", flush=True)
