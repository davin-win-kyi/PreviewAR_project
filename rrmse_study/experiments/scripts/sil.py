"""Silhouette consistency: how well can a mesh reproduce the photo's outline from some camera?"""
import math, time
import numpy as np, cv2, trimesh
from PIL import Image

RES = 128

def norm_mask(mask, res=RES, margin=4):
    """Crop to the mask's bbox, scale uniformly to fit res x res (minus margin), center."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0: return np.zeros((res, res), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = (res - 2 * margin) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((res, res), np.uint8)
    y0, x0 = (res - nh) // 2, (res - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = crop
    return out >= 128

def load_mesh(path, max_faces=12000):
    m = trimesh.load(path, force="mesh")
    if len(m.faces) > max_faces:
        try:
            m = m.simplify_quadric_decimation(face_count=max_faces)
        except Exception:
            pass
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    V = V - (V.max(0) + V.min(0)) / 2
    return V, F

def project(V, yaw, elev, dist):
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    ce, se = math.cos(math.radians(elev)), math.sin(math.radians(elev))
    # yaw about y (up), then tilt the camera down by elev (rotate the object about x)
    x = cy * V[:, 0] + sy * V[:, 2]
    z = -sy * V[:, 0] + cy * V[:, 2]
    y = V[:, 1]
    y2 = ce * y - se * z
    z2 = se * y + ce * z
    if dist is None:
        return np.stack([x, -y2], 1)
    d = dist - z2
    return np.stack([x / d, -y2 / d], 1)

def render(V, F, yaw, elev, dist, res=RES, margin=4):
    P = project(V, yaw, elev, dist)
    lo, hi = P.min(0), P.max(0)
    s = (res - 2 * margin) / max(hi - lo)
    off = (res - (hi - lo) * s) / 2
    Q = ((P - lo) * s + off) * 16  # 4 bits of subpixel precision
    tris = Q[F].astype(np.int32)
    img = np.zeros((res, res), np.uint8)
    cv2.fillPoly(img, list(tris), 255, lineType=cv2.LINE_8, shift=4)
    return img > 0

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0

DISTS = (3.0, 6.0, None)

def best_fit(V, F, target, yaws=range(0, 360, 15), elevs=(-10, 0, 10, 20, 30, 40, 50), dists=DISTS, refine=True):
    best = (-1, None)
    for d in dists:
        for e in elevs:
            for y in yaws:
                s = iou(render(V, F, y, e, d), target)
                if s > best[0]: best = (s, (y, e, d))
    if refine:
        y0, e0, d0 = best[1]
        for y in np.arange(y0 - 10, y0 + 10.1, 2.5):
            for e in np.arange(e0 - 7.5, e0 + 7.6, 2.5):
                s = iou(render(V, F, y, e, d0), target)
                if s > best[0]: best = (s, (float(y), float(e), d0))
    return best

def target_mask(png):
    a = np.asarray(Image.open(png).convert("RGBA"))[..., 3] > 127
    return norm_mask(a)

if __name__ == "__main__":
    import sys
    V, F = load_mesh(sys.argv[1])
    T = target_mask(sys.argv[2])
    t0 = time.time(); r = render(V, F, 30, 20, 3.0); print("one render %.1f ms" % ((time.time() - t0) * 1000), len(F))
    t0 = time.time(); b = best_fit(V, F, T); print("best", b, "%.1fs" % (time.time() - t0))
    y, e, d = b[1]
    R = render(V, F, y, e, d)
    vis = np.zeros((RES, RES, 3), np.uint8); vis[..., 0] = T * 255; vis[..., 1] = R * 255
    Image.fromarray(vis).resize((RES * 3, RES * 3), Image.NEAREST).save(sys.argv[3])
