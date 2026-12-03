"""Fidelity of a generated mesh to a product photo.

Finds the orthographic camera (azimuth, elevation) whose render of the mesh best matches the photo's
outline, aligns the render to the photo, and scores:
  geometry: silhouette IoU and boundary F-score (outline within 1% of the object's size)
  texture:  PSNR / SSIM / LPIPS of the render against the photo, both composited on white,
            over the area where both are opaque (LPIPS over the whole object crop)
Uses Hunyuan3D-2's own MeshRender, so the camera matches the texture baker's.
"""
import math, os, sys
from pathlib import Path
import numpy as np, cv2, torch, trimesh
from PIL import Image

sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan/hy3dgen/texgen/custom_rasterizer")
from hy3dgen.texgen.differentiable_renderer.mesh_render import MeshRender

_LP = None


def lpips_model():
    global _LP
    if _LP is None:
        sys.path.insert(0, str(Path(__file__).parent / "pylib"))
        import lpips
        _LP = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    return _LP


def load_glb(path):
    """Mesh plus its base-color texture (or None)."""
    m = trimesh.load(path, force="mesh", process=False)
    tex = None
    vis = m.visual
    if isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None:
        mat = vis.material
        img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if img is not None:
            tex = img.convert("RGB")
    return m, tex


class Scorer:
    def __init__(self, res=1024):
        self.r = MeshRender(default_resolution=res, texture_size=2048)

    def set(self, mesh, tex):
        uv = mesh.visual.uv if tex is not None else np.zeros((len(mesh.vertices), 2))
        self.r.set_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), vtx_uv=np.asarray(uv, np.float64),
                        uv_idx=np.asarray(mesh.faces))
        self.r.set_texture(tex if tex is not None else Image.new("RGB", (8, 8), (200, 200, 200)))
        self.textured = tex is not None

    def _rast(self, elev, azim, res):
        _, pos_clip = self.r.get_pos_from_mvp(elev, azim, None, None)
        rast, _ = self.r.raster_rasterize(pos_clip, self.r.pos_idx, resolution=[res, res])
        return rast

    def alpha(self, elev, azim, res):
        rast = self._rast(elev, azim, res)
        return (rast[0, ..., -1] > 0).cpu().numpy()

    def rgba(self, elev, azim, res):
        """Unlit base-color render on white, with alpha (H, W, 4) in [0, 1]."""
        rast = self._rast(elev, azim, res)
        vis = (rast[0, ..., -1:] > 0).float()
        uv, _ = self.r.raster_interpolate(self.r.vtx_uv[None, ...], rast, self.r.uv_idx)
        grid = (uv.reshape(1, res, res, 2) * 2 - 1).float()
        tex = self.r.tex.permute(2, 0, 1)[None].float()
        col = torch.nn.functional.grid_sample(tex, grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        col = col * vis + (1 - vis)
        return torch.cat([col, vis], -1).cpu().numpy()


def norm_mask(mask, res=160, margin=4):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((res, res), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    h, w = crop.shape
    s = (res - 2 * margin) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((res, res), np.uint8)
    y0, x0 = (res - nh) // 2, (res - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = crop
    return out >= 128


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def pose_search(sc, ref_mask, res=192):
    T = norm_mask(ref_mask)
    best = (-1, None)
    for e in range(0, 51, 5):  # product photos are taken from level or above
        for a in range(0, 360, 5):
            s = iou(norm_mask(sc.alpha(e, a, res)), T)
            if s > best[0]:
                best = (s, (e, a))
    e0, a0 = best[1]
    for e in np.arange(max(-2, e0 - 4), e0 + 4.1, 1.0):
        for a in np.arange(a0 - 4, a0 + 4.1, 1.0):
            s = iou(norm_mask(sc.alpha(float(e), float(a), res)), T)
            if s > best[0]:
                best = (s, (float(e), float(a)))
    return best


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def align(render_rgba, ref_mask):
    """Warp a render so its outline's bbox matches the photo's (uniform scale + shift)."""
    a = render_rgba[..., 3] > 0.5
    x0, y0, x1, y1 = bbox(a)
    X0, Y0, X1, Y1 = bbox(ref_mask)
    s = math.sqrt(((X1 - X0) * (Y1 - Y0)) / ((x1 - x0) * (y1 - y0)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    CX, CY = (X0 + X1) / 2, (Y0 + Y1) / 2
    M = np.float32([[s, 0, CX - s * cx], [0, s, CY - s * cy]])
    H, W = ref_mask.shape
    out = cv2.warpAffine(render_rgba.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1, 0))
    return out


def boundary_f(a, b, tol):
    ea = cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    eb = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~eb).astype(np.uint8), cv2.DIST_L2, 3)
    p = (db[ea] <= tol).mean() if ea.any() else 0
    r = (da[eb] <= tol).mean() if eb.any() else 0
    return float(2 * p * r / (p + r)) if p + r else 0.0


def score(glb, ref_png, out_png=None, pose=None, work_res=512):
    from skimage.metrics import structural_similarity, peak_signal_noise_ratio
    mesh, tex = load_glb(glb)
    sc = Scorer()
    sc.set(mesh, tex)
    ref = Image.open(ref_png).convert("RGBA")
    ref = ref.resize((work_res, work_res), Image.LANCZOS)
    ref = np.asarray(ref).astype(np.float32) / 255
    ref_mask = ref[..., 3] > 0.5
    if pose is None:
        fit, pose = pose_search(sc, ref_mask)
    e, a = pose
    ren = align(sc.rgba(e, a, 1024), ref_mask) if True else None
    ren = cv2.resize(ren, (work_res, work_res), interpolation=cv2.INTER_AREA) if ren.shape[0] != work_res else ren
    ren_mask = ren[..., 3] > 0.5
    x0, y0, x1, y1 = bbox(ref_mask)
    tol = 0.01 * math.hypot(x1 - x0, y1 - y0)
    res = {"elev": e, "azim": a, "iou": iou(ren_mask, ref_mask), "bf": boundary_f(ren_mask, ref_mask, max(1.0, tol))}
    if sc.textured:
        refc = ref[..., :3] * ref[..., 3:] + (1 - ref[..., 3:])
        renc = ren[..., :3] * ren[..., 3:] + (1 - ren[..., 3:])
        both = cv2.erode((ref_mask & ren_mask).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        res["psnr"] = float(peak_signal_noise_ratio(refc[both], renc[both], data_range=1))
        _, ssim_map = structural_similarity(refc, renc, channel_axis=2, data_range=1, full=True)
        res["ssim"] = float(ssim_map[both].mean())
        X0, Y0, X1, Y1 = bbox(ref_mask | ren_mask)
        pad = 8
        X0, Y0 = max(0, X0 - pad), max(0, Y0 - pad)
        X1, Y1 = min(work_res, X1 + pad), min(work_res, Y1 + pad)
        t = lambda im: torch.from_numpy(cv2.resize(im[Y0:Y1, X0:X1], (256, 256), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].cuda() * 2 - 1
        with torch.no_grad():
            res["lpips"] = float(lpips_model()(t(refc), t(renc)).item())
        if out_png:
            vis = np.concatenate([refc, renc], 1)
            Image.fromarray((vis * 255).clip(0, 255).astype(np.uint8)).save(out_png)
    elif out_png:
        vis = np.zeros(ref_mask.shape + (3,), np.uint8)
        vis[..., 0] = ref_mask * 255
        vis[..., 1] = ren_mask * 255
        Image.fromarray(vis).save(out_png)
    return res


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    r = score(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    r["sec"] = round(time.time() - t0, 1)
    print(json.dumps(r))
