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
