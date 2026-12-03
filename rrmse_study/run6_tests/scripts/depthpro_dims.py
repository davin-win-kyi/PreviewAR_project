"""Probe: can a monocular depth model see the dimension Hunyuan gets wrong?
Depth Pro (metric depth + focal length) on each run 5 input -> 3D points of the visible surface ->
the box that fits them (camera roll assumed 0: search camera pitch and object yaw for the
smallest-volume upright box, 1-99% trimmed) -> dims -> RRMSE against the listing.
Runs on the CPU so it can share the machine with the GPU queue. -> depthpro_dims.json"""
import json, math, time, sys
from pathlib import Path
import numpy as np, torch, cv2
from PIL import Image
from scipy import ndimage
from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
from common import NAMES, RUN5_IMG, TRUTH, rrmse
torch.set_num_threads(max(4, (__import__("os").cpu_count() or 8) - 4))
proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").eval()
names = sys.argv[1].split(",") if len(sys.argv) > 1 else NAMES

def box_dims(P):
    b = _box(P, np.radians(np.arange(-10, 61, 3.0)), np.radians(np.arange(-45, 45, 3.0)))
    p0, y0 = math.radians(b[1]), math.radians(b[2])
    return _box(P, np.radians(np.arange(-3, 3.01, 0.5)) + p0, np.radians(np.arange(-3, 3.01, 0.5)) + y0)

def _box(P, pitches, yaws):
    """P: (N,3) camera coords (x right, y down, z forward). Upright frame: up = (0,-cos p,-sin p)."""
    best = None
    for p in pitches:
        up = np.array([0, -math.cos(p), -math.sin(p)]); fw = np.array([0, -math.sin(p), math.cos(p)])  # horizontal forward
        h = P @ up; x = P[:, 0]; z = P @ fw
        hlo, hhi = np.percentile(h, [1, 99])
        for y in yaws:
            c, s = math.cos(y), math.sin(y)
            u = x * c - z * s; v = x * s + z * c
            ulo, uhi = np.percentile(u, [1, 99]); vlo, vhi = np.percentile(v, [1, 99])
            vol = (uhi - ulo) * (vhi - vlo) * (hhi - hlo)
            if best is None or vol < best[0]:
                best = (vol, math.degrees(p), math.degrees(y), [uhi - ulo, vhi - vlo, hhi - hlo])
    return best

out = {}
for n in names:
    t0 = time.time()
    im = Image.open(RUN5_IMG[n]).convert("RGBA"); a = np.asarray(im)
    rgb = Image.new("RGB", im.size, "white"); rgb.paste(im, mask=im.split()[3])
    cache = Path("depth_cache") / f"{n}.npz"
    if cache.exists():
        z = np.load(cache); D, f, fov = z["D"], float(z["f"]), float(z["fov"])
    else:
        with torch.no_grad():
            o = model(**proc(images=rgb, return_tensors="pt"))
        post = proc.post_process_depth_estimation(o, target_sizes=[(im.height, im.width)])[0]
        D = post["predicted_depth"].float().numpy(); f = float(post["focal_length"]); fov = float(post["field_of_view"])
        cache.parent.mkdir(exist_ok=True); np.savez_compressed(cache, D=D.astype(np.float32), f=f, fov=fov)
    # object pixels, away from the outline (depth at silhouettes blends into the background)
    m = ndimage.binary_erosion(a[..., 3] > 250, iterations=4)
    gy, gx = np.gradient(D); edge = np.hypot(gx, gy) / np.maximum(D, 1e-6) > 0.02  # flying pixels
    m &= ~edge
    ys, xs = np.nonzero(m)
    sel = np.random.default_rng(0).choice(len(xs), size=min(6000, len(xs)), replace=False)
    ys, xs = ys[sel], xs[sel]; Z = D[ys, xs]
    P = np.stack([(xs - im.width / 2) * Z / f, (ys - im.height / 2) * Z / f, Z], 1)
    vol, pitch, yaw, dims = box_dims(P)
    out[n] = dict(dims=[round(float(d), 4) for d in dims], pitch=pitch, yaw=yaw, fov=round(fov, 2),
                  focal_px=round(f, 1), depth_m=round(float(np.median(Z)), 3), rr=round(rrmse(dims, TRUTH[n]), 3),
                  sec=round(time.time() - t0, 1))
    print(n, out[n], flush=True)
    json.dump(out, open("depthpro_dims.json" if len(names) == len(NAMES) else "depthpro_dims_part.json", "w"), indent=0)
