"""Detect and remove a generated floor: a thin slab at the bottom of the mesh (Y up) whose footprint is
much larger than the object's footprint above it. Returns (mesh, info)."""
import numpy as np, trimesh

def footprint(v):
    if len(v) == 0: return np.zeros(2)
    return v[:, [0, 2]].max(0) - v[:, [0, 2]].min(0)

def find_floor(mesh, slice_frac=0.005, obj_from=0.15, ratio=1.5):
    v = np.asarray(mesh.vertices); y = v[:, 1]; ymin, ymax = y.min(), y.max(); H = ymax - ymin
    s = slice_frac * float(np.ptp(v, axis=0).max())
    obj = footprint(v[y > ymin + obj_from * H]); A_obj = float(np.prod(obj))
    base = footprint(v[y < ymin + s]); A_base = float(np.prod(base))
    info = dict(A_base=round(A_base, 4), A_obj=round(A_obj, 4), base=base.round(3).tolist(), obj=obj.round(3).tolist())
    if A_obj <= 0 or A_base < ratio * A_obj or not (base > 1.15 * obj).any():
        return None, info
    # slab top: first slice above which the footprint shrinks back to (about) the object's
    h = ymin
    while h < ymin + obj_from * H:
        if np.prod(footprint(v[(y >= h) & (y < h + s)])) < 1.1 * A_obj: break
        h += s / 2
    info["slab_top"] = round(float(h - ymin), 4); info["slab_frac"] = round(float((h - ymin) / H), 4)
    return h, info

def remove_floor(mesh, **kw):
    h, info = find_floor(mesh, **kw)
    if h is None:
        return mesh, dict(info, removed=False)
    fy = np.asarray(mesh.vertices)[mesh.faces][:, :, 1]
    keep = fy.max(1) > h + 1e-6          # drop faces lying entirely in the slab
    m = mesh.copy(); m.update_faces(keep); m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:                   # leftover bits of the slab come off as separate pieces
        areas = np.array([p.area for p in parts]); m = trimesh.util.concatenate([p for p, a in zip(parts, areas) if a > 0.01 * areas.max()])
    return m, dict(info, removed=True)


def find_raised_floor(mesh, slice_frac=0.005, search=0.5, max_thick=0.04, ratio=1.5):
    """A floor slab that isn't at the very bottom (legs poke through it): a band at most max_thick of the
    height thick, in the lower `search` of the mesh, whose footprint is >= ratio x the footprint of everything
    above it and of everything below it, and > 15% wider than both on some axis. Returns ((y0, y1), info) or (None, info)."""
    v = np.asarray(mesh.vertices); y = v[:, 1]; ymin = y.min(); H = float(np.ptp(y))
    s = slice_frac * H
    best = None
    for i in range(int(search / slice_frac)):
        y0 = ymin + i * s
        for k in range(1, int(max_thick / slice_frac) + 1):
            y1 = y0 + k * s
            band = v[(y >= y0) & (y < y1)]
            if len(band) < 20: continue
            fb = footprint(band); A = float(np.prod(fb))
            above, below = v[y >= y1 + s], v[y < y0 - 1e-9]
            fa = footprint(above); Aa = float(np.prod(fa))
            if Aa <= 0 or A < ratio * Aa or not (fb > 1.15 * fa).any(): continue
            if len(below):
                fbl = footprint(below); Ab = float(np.prod(fbl))
                if A < ratio * Ab or not (fb > 1.15 * fbl).any(): continue
            r = A / Aa
            if best is None or r > best[0]: best = (r, y0, y1, fb, fa)
            break
    if best is None:
        return None, {}
    r, y0, y1, fb, fa = best
    return (y0, y1), dict(raised=True, band=[round(float(y0 - ymin) / H, 4), round(float(y1 - ymin) / H, 4)],
                          band_footprint=fb.round(3).tolist(), above_footprint=fa.round(3).tolist(), ratio=round(r, 2))


def remove_floor2(mesh, **kw):
    """remove_floor, then, if no bottom slab was found, a raised slab: drop the faces whose centre lies in
    the band and outside the product's footprint (above and below the band, 3% margin), and leftover bits."""
    m, info = remove_floor(mesh, **kw)
    if info.get("removed"):
        return m, info
    band, info2 = find_raised_floor(mesh)
    if band is None:
        return mesh, info
    y0, y1 = band
    v = np.asarray(mesh.vertices); y = v[:, 1]
    m3 = 3 * 0.005 * float(np.ptp(y))  # the slab's vertices can spill a little past the detected band
    y0, y1 = y0 - m3, y1 + m3
    rest = v[(y < y0) | (y >= y1)]
    lo, hi = rest[:, [0, 2]].min(0), rest[:, [0, 2]].max(0); pad = 0.03 * (hi - lo)
    c = v[mesh.faces].mean(1)
    inband = (c[:, 1] >= y0) & (c[:, 1] < y1)
    outside = ((c[:, [0, 2]] < lo - pad) | (c[:, [0, 2]] > hi + pad)).any(1)
    m = mesh.copy(); m.update_faces(~(inband & outside)); m.remove_unreferenced_vertices()
    parts = m.split(only_watertight=False)
    if len(parts) > 1:
        areas = np.array([p.area for p in parts]); m = trimesh.util.concatenate([p for p, a in zip(parts, areas) if a > 0.01 * areas.max()])
    return m, dict(info, **info2, removed=True)
