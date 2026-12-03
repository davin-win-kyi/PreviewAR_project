"""
Stage 2 without the Gradio app: Hunyuan3D-2's shape and paint pipelines run in this process.

By default it reproduces the app's "Gen Textured Shape" button (the settings stage 2 uses through
Selenium): DiT v2.0, 30 steps, guidance 5, octree 256, 40,000 faces, turbo paint model, 2048 px
texture. Options add fidelity upgrades:

  remove_floaters   drop small disconnected pieces before face reduction (the app has this step
                    commented out)
  octree, max_faces finer marching-cubes grid and a less aggressive face reduction
  view_upscale      4x Real-ESRGAN on each 512 px view the paint model generates, before baking
                    (the app stretches them to 2048 px)
  photo_projection  also bake the product photo itself onto the surfaces it shows, from the camera
                    angle it was taken at (found by fitting the mesh outline to the photo's, on the
                    product's front half). Skipped when the mesh matches the photo's outline poorly
                    (IoU under 0.85), since the photo would then land in the wrong place.
  texture_size      texture map size
  shape_version     "2.1" generates the shape with Hunyuan3D-2.1's DiT instead of Hunyuan3D-2's v2.0
                    (texturing stays with Hunyuan3D-2's paint pipeline). Needs a checkout of
                    https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 at hy21_path and the timm package.
  remove_floor      cut off a floor slab the shape model sometimes builds under the product (a thin
                    layer at the bottom much wider than the product above it). Hunyuan3D-2.1 does this
                    now and then; Hunyuan3D-2 didn't in run 5's tests, so it is a no-op there.

Unlike the app, the seed is set per product, so runs are reproducible.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

REAL_ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


@dataclass
class DirectSettings:
    shape_model: str = "tencent/Hunyuan3D-2"
    shape_subfolder: str = "hunyuan3d-dit-v2-0"
    paint_subfolder: str = "hunyuan3d-paint-v2-0-turbo"
    steps: int = 30
    guidance: float = 5.0
    octree: int = 256
    num_chunks: int = 64000  # points decoded per batch: affects speed and memory only, not the mesh
    max_faces: int = 40000
    remove_floaters: bool = False
    texture_size: int = 2048
    view_upscale: bool = False
    photo_projection: bool = False
    photo_weight: float = 8.0
    low_vram: bool = True
    upscaler_weights: str = field(default_factory=lambda: str(Path.home() / ".cache/realesrgan/RealESRGAN_x4plus.pth"))
    shape_version: str = "2.0"  # "2.0" (Hunyuan3D-2, DiT v2.0) or "2.1" (Hunyuan3D-2.1)
    hy21_path: str = field(default_factory=lambda: str(Path(__file__).resolve().parents[1] / "Hunyuan3D-2.1"))
    remove_floor: bool = False


# ------------------------------------------------------------
# Real-ESRGAN x4 (RRDBNet), so no extra package is needed
# ------------------------------------------------------------

class _RDB(torch.nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        c = torch.nn.Conv2d
        self.conv1, self.conv2 = c(nf, gc, 3, 1, 1), c(nf + gc, gc, 3, 1, 1)
        self.conv3, self.conv4 = c(nf + 2 * gc, gc, 3, 1, 1), c(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = c(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class _RRDB(torch.nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _RDB(nf, gc), _RDB(nf, gc), _RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(torch.nn.Module):
    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        c = torch.nn.Conv2d
        self.conv_first = c(3, nf, 3, 1, 1)
        self.body = torch.nn.Sequential(*[_RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = c(nf, nf, 3, 1, 1)
        self.conv_up1, self.conv_up2 = c(nf, nf, 3, 1, 1), c(nf, nf, 3, 1, 1)
        self.conv_hr, self.conv_last = c(nf, nf, 3, 1, 1), c(nf, 3, 3, 1, 1)
        self.lrelu = torch.nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        f = self.conv_first(x)
        f = f + self.conv_body(self.body(f))
        up = torch.nn.functional.interpolate
        f = self.lrelu(self.conv_up1(up(f, scale_factor=2, mode="nearest")))
        f = self.lrelu(self.conv_up2(up(f, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(f)))


def load_upscaler(weights: str, device="cuda") -> RRDBNet:
    p = Path(weights)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(REAL_ESRGAN_URL, str(p))
    sd = torch.load(p, map_location="cpu")
    sd = sd.get("params_ema", sd.get("params", sd))
    net = RRDBNet()
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval().half()


@torch.no_grad()
def upscale_x4(net: RRDBNet, img: Image.Image) -> Image.Image:
    x = torch.from_numpy(np.asarray(img.convert("RGB"))).permute(2, 0, 1)[None].half().cuda() / 255
    y = net(x).clamp(0, 1)
    return Image.fromarray((y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8))


# ------------------------------------------------------------
# Camera angle of the photo, by outline fitting (Hunyuan's MeshRender camera)
# ------------------------------------------------------------

def _mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _norm_mask(mask: np.ndarray, res: int = 160, margin: int = 4) -> np.ndarray:
    if not mask.any():
        return np.zeros((res, res), bool)
    x0, y0, x1, y1 = _mask_bbox(mask)
    crop = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    h, w = crop.shape
    s = (res - 2 * margin) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((res, res), np.uint8)
    oy, ox = (res - nh) // 2, (res - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = crop
    return out >= 128


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _render_mask(render, elev: float, azim: float, res: int) -> np.ndarray:
    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=[res, res])
    return (rast[0, ..., -1] > 0).cpu().numpy()


FRONT_AZIMS = list(range(0, 91, 5)) + list(range(270, 360, 5))
# Only bake the photo in when the mesh reproduces the photo's outline at least this well; below it, the
# photo and the mesh disagree too much for the photo to land in the right place.
MIN_PROJECTION_IOU = 0.85


def fit_photo_camera(render, photo_mask: np.ndarray, res: int = 192) -> Tuple[float, Tuple[float, float]]:
    """(outline IoU, (elevation, azimuth)) of the orthographic camera that best reproduces the photo's
    outline. Only the product's front half is searched: Hunyuan3D-2 turns the front of its meshes toward
    azimuth 0, and a symmetric product's back has the same outline as its front, so a full-circle search can
    land behind it. Product photos are taken from level or above, so elevations below 0 aren't searched."""
    target = _norm_mask(photo_mask)
    best = (-1.0, (0.0, 0.0))
    for e in range(0, 51, 5):
        for a in FRONT_AZIMS:
            s = _iou(_norm_mask(_render_mask(render, e, a, res)), target)
            if s > best[0]:
                best = (s, (float(e), float(a)))
    e0, a0 = best[1]
    for e in np.arange(max(-2.0, e0 - 4), e0 + 4.1, 1.0):
        for a in np.arange(a0 - 4, a0 + 4.1, 1.0):
            s = _iou(_norm_mask(_render_mask(render, float(e), float(a) % 360, res)), target)
            if s > best[0]:
                best = (s, (float(e), float(a) % 360))
    return best


def _render_texture(render, tex: torch.Tensor, elev: float, azim: float, res: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unlit render of the loaded mesh with texture `tex` (H, W, 3 in [0, 1]): (rgb, mask)."""
    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=[res, res])
    vis = (rast[0, ..., -1:] > 0).float()
    uv, _ = render.raster_interpolate(render.vtx_uv[None, ...], rast, render.uv_idx)
    grid = (uv.reshape(1, res, res, 2) * 2 - 1).float()
    col = torch.nn.functional.grid_sample(tex.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    col = col * vis + (1 - vis)
    return col.cpu().numpy(), vis[..., 0].cpu().numpy() > 0.5


def pick_mirror(render, tex: torch.Tensor, photo: np.ndarray, elev: float, azim: float, res: int = 256) -> float:
    """azim and -azim give mirror-image outlines, which match equally well for a symmetric product. Keep the
    one whose generated texture correlates better with the photo (luminance, after aligning outlines)."""
    photo_small = cv2.resize(photo, (res, res), interpolation=cv2.INTER_AREA)
    pmask = photo_small[..., 3] > 0.5
    T = _norm_mask(pmask)
    cands = [(a, _iou(_norm_mask(_render_mask(render, elev, a, res)), T)) for a in sorted({azim % 360, (-azim) % 360})]
    best_iou = max(c[1] for c in cands)
    cands = [c for c in cands if c[1] >= best_iou - 0.03]
    if len(cands) == 1:
        return cands[0][0]
    lum = lambda im: cv2.GaussianBlur(im[..., :3] @ np.float32([0.299, 0.587, 0.114]), (0, 0), 2)
    target = lum(photo_small[..., :3] * photo_small[..., 3:] + (1 - photo_small[..., 3:]))
    scores = []
    for a, _ in cands:
        rgb, m = _render_texture(render, tex, elev, a, res)
        x0, y0, x1, y1 = _mask_bbox(m)
        X0, Y0, X1, Y1 = _mask_bbox(pmask)
        sc = math.sqrt(((X1 - X0) * (Y1 - Y0)) / ((x1 - x0) * (y1 - y0)))
        M = np.float32([[sc, 0, (X0 + X1) / 2 - sc * (x0 + x1) / 2], [0, sc, (Y0 + Y1) / 2 - sc * (y0 + y1) / 2]])
        warped = cv2.warpAffine(rgb.astype(np.float32), M, (res, res), borderValue=(1, 1, 1))
        both = (cv2.warpAffine(m.astype(np.uint8), M, (res, res)) > 0) & pmask
        a_, b_ = lum(warped)[both], target[both]
        r = float(np.corrcoef(a_, b_)[0, 1]) if both.sum() > 10 else -1.0
        scores.append((r, a))
    return max(scores)[1]


def _photo_in_view(render, photo: np.ndarray, elev: float, azim: float, res: int) -> np.ndarray:
    """The RGBA photo (floats) warped onto the baker's view at (elev, azim), premultiplied, with alpha
    limited to pixels inside both outlines."""
    mesh_mask = _render_mask(render, elev, azim, res)
    x0, y0, x1, y1 = _mask_bbox(mesh_mask)
    X0, Y0, X1, Y1 = _mask_bbox(photo[..., 3] > 0.5)
    s = math.sqrt(((x1 - x0) * (y1 - y0)) / ((X1 - X0) * (Y1 - Y0)))
    M = np.float32([[s, 0, (x0 + x1) / 2 - s * (X0 + X1) / 2], [0, s, (y0 + y1) / 2 - s * (Y0 + Y1) / 2]])
    out = cv2.warpAffine(photo, M, (res, res), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(1, 1, 1, 0))
    alpha = cv2.erode((out[..., 3] > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8))
    out[..., 3] = alpha * mesh_mask
    out[..., :3] *= out[..., 3:]
    return out


def _delit_full_res(photo: np.ndarray, delit_512: Image.Image, border_ratio: float = 0.2) -> np.ndarray:
    """Apply the colour change Hunyuan's delight model makes (at 512 px) to the full-size photo, so the
    projected photo matches the delit views the paint model generates."""
    H, W = photo.shape[:2]
    ys, xs = np.nonzero(photo[..., 3] > 0)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = x1 - x0, y1 - y0
    bw, bh = int(w * border_ratio), int(h * border_ratio)
    nw, nh = w + 2 * bw, h + 2 * bh
    side = max(nw, nh)
    ox, oy = x0 - ((side - nw) // 2 + bw), y0 - ((side - nh) // 2 + bh)
    d = cv2.resize(np.asarray(delit_512.convert("RGB")).astype(np.float32) / 255, (side, side), interpolation=cv2.INTER_CUBIC)
    canvas = np.ones((H, W, 3), np.float32)
    sx0, sy0, dx0, dy0 = max(0, -ox), max(0, -oy), max(0, ox), max(0, oy)
    cw, ch = min(side - sx0, W - dx0), min(side - sy0, H - dy0)
    canvas[dy0:dy0 + ch, dx0:dx0 + cw] = d[sy0:sy0 + ch, sx0:sx0 + cw]
    a = photo[..., 3:]
    blur = lambda im: cv2.GaussianBlur(im, (0, 0), 6)
    gain = (blur(canvas * a) + 1e-3) / (blur(photo[..., :3] * a) + 1e-3)
    out = photo.copy()
    out[..., :3] = np.clip(photo[..., :3] * gain, 0, 1)
    return out


# ------------------------------------------------------------
# Floor clean-up
# ------------------------------------------------------------

def _footprint(v: np.ndarray) -> np.ndarray:
    """Width and depth (x, z extents) of points in a Y-up mesh."""
    return v[:, [0, 2]].max(0) - v[:, [0, 2]].min(0) if len(v) else np.zeros(2)


def _drop_small_pieces(mesh):
    """Drop disconnected bits with under 1% of the largest piece's area (slab leftovers)."""
    import trimesh
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    areas = np.array([p.area for p in parts])
    return trimesh.util.concatenate([p for p, a in zip(parts, areas) if a > 0.01 * areas.max()])


def _remove_raised_floor(mesh, slice_frac: float = 0.005, search: float = 0.5, max_thick: float = 0.04,
                         ratio: float = 1.5):
    """A floor slab with the legs poking through it: a band at most `max_thick` of the height thick, in the
    lower `search` of the mesh, whose footprint is at least `ratio` times the footprint of everything above
    it and of everything below it, and over 15% wider than both on some axis. The band's faces outside the
    product's footprint are dropped. Returns (mesh, removed)."""
    v = np.asarray(mesh.vertices)
    y = v[:, 1]
    ymin, height = float(y.min()), float(np.ptp(y))
    step = slice_frac * height
    band = None
    for i in range(int(search / slice_frac)):
        y0 = ymin + i * step
        for k in range(1, int(max_thick / slice_frac) + 1):
            y1 = y0 + k * step
            inside = v[(y >= y0) & (y < y1)]
            if len(inside) < 20:
                continue
            fb, fa = _footprint(inside), _footprint(v[y >= y1 + step])
            if np.prod(fa) <= 0 or np.prod(fb) < ratio * np.prod(fa) or not (fb > 1.15 * fa).any():
                continue
            below = v[y < y0 - 1e-9]
            if len(below):
                fl = _footprint(below)
                if np.prod(fb) < ratio * np.prod(fl) or not (fb > 1.15 * fl).any():
                    continue
            r = np.prod(fb) / np.prod(fa)
            if band is None or r > band[0]:
                band = (r, y0, y1)
            break
    if band is None:
        return mesh, False
    y0, y1 = band[1] - 3 * step, band[2] + 3 * step  # the slab's vertices spill a little past the band
    rest = v[(y < y0) | (y >= y1)]
    lo, hi = rest[:, [0, 2]].min(0), rest[:, [0, 2]].max(0)
    pad = 0.03 * (hi - lo)
    c = v[mesh.faces].mean(1)
    in_band = (c[:, 1] >= y0) & (c[:, 1] < y1)
    outside = ((c[:, [0, 2]] < lo - pad) | (c[:, [0, 2]] > hi + pad)).any(1)
    out = mesh.copy()
    out.update_faces(~(in_band & outside))
    out.remove_unreferenced_vertices()
    return _drop_small_pieces(out), True


def remove_floor(mesh, slice_frac: float = 0.005, obj_from: float = 0.15, ratio: float = 1.5):
    """Cut off a floor slab the shape model built under the product: a thin layer at the bottom whose
    footprint is much larger than the footprint of the product above it (15% of the height up), or failing
    that, a raised slab the legs poke through (_remove_raised_floor).
    Returns (mesh, removed). Meshes without such a layer come back unchanged."""
    v = np.asarray(mesh.vertices)
    y = v[:, 1]
    ymin, ymax = float(y.min()), float(y.max())
    height = ymax - ymin
    step = slice_frac * float(np.ptp(v, axis=0).max())
    product = _footprint(v[y > ymin + obj_from * height])
    base = _footprint(v[y < ymin + step])
    if np.prod(product) <= 0 or np.prod(base) < ratio * np.prod(product) or not (base > 1.15 * product).any():
        return _remove_raised_floor(mesh, slice_frac=slice_frac, ratio=ratio)
    # top of the slab: the first thin slice whose footprint is back to (about) the product's
    top = ymin
    while top < ymin + obj_from * height:
        if np.prod(_footprint(v[(y >= top) & (y < top + step)])) < 1.1 * np.prod(product):
            break
        top += step / 2
    keep = v[mesh.faces][:, :, 1].max(1) > top + 1e-6  # drop faces lying entirely in the slab
    out = mesh.copy()
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return _drop_small_pieces(out), True  # bits of the slab left around the legs come off as separate pieces


def _load_shape_21(hy21_path: str):
    """Hunyuan3D-2.1's shape pipeline and its mesh export, from a checkout of its repository."""
    import sys
    pkg = Path(hy21_path) / "hy3dshape"
    if not (pkg / "hy3dshape" / "pipelines.py").exists():
        raise FileNotFoundError(
            f"Hunyuan3D-2.1 isn't at {hy21_path}. Clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1 there, "
            "or pass its location with --hy21_path.")
    if str(pkg) not in sys.path:
        sys.path.append(str(pkg))  # appended, so the repository's own modules keep priority
    try:
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, export_to_trimesh
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(f"{e}. Hunyuan3D-2.1's shape model also needs the timm package (pip install timm).") from e
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1", use_safetensors=False, device="cuda")
    return pipe, export_to_trimesh


# ------------------------------------------------------------
# Generator
# ------------------------------------------------------------

class DirectGenerator:
    def __init__(self, settings: Optional[DirectSettings] = None):
        self.s = settings or DirectSettings()
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover, DegenerateFaceRemover
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        from hy3dgen.texgen import pipelines as tex_pipelines
        from hy3dgen.rembg import BackgroundRemover

        if self.s.shape_version == "2.1":
            self.shape, self._export = _load_shape_21(self.s.hy21_path)
        elif self.s.shape_version == "2.0":
            from hy3dgen.shapegen.pipelines import export_to_trimesh
            self.shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                self.s.shape_model, subfolder=self.s.shape_subfolder, use_safetensors=True, device="cuda")
            self._export = export_to_trimesh
        else:
            raise ValueError(f"shape_version must be '2.0' or '2.1', not {self.s.shape_version!r}")
        if self.s.low_vram:
            # load the paint models on the CPU and move each to the GPU only while it runs, as the
            # app's --low_vram_mode does
            orig_init = tex_pipelines.Hunyuan3DTexGenConfig.__init__

            def cpu_init(cfg, *a, **k):
                orig_init(cfg, *a, **k)
                cfg.device = "cpu"
            tex_pipelines.Hunyuan3DTexGenConfig.__init__ = cpu_init
            try:
                self.paint = Hunyuan3DPaintPipeline.from_pretrained(self.s.shape_model, subfolder=self.s.paint_subfolder)
            finally:
                tex_pipelines.Hunyuan3DTexGenConfig.__init__ = orig_init
            self.paint.enable_model_cpu_offload(device="cuda")
        else:
            self.paint = Hunyuan3DPaintPipeline.from_pretrained(self.s.shape_model, subfolder=self.s.paint_subfolder)
        self.reduce, self.floaters, self.degenerate = FaceReducer(), FloaterRemover(), DegenerateFaceRemover()
        self.rmbg = BackgroundRemover()
        self.upscaler = load_upscaler(self.s.upscaler_weights) if self.s.view_upscale else None

    @torch.no_grad()
    def generate(
        self,
        image_path: str | Path,
        out_glb: str | Path,
        seed: int,
        paint_image_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """
        paint_image_path: texture the mesh from this image instead of image_path
        (the shape still comes from image_path). Use it when the shape image is a
        product drawing, whose flat colors and printed labels shouldn't end up in
        the texture.
        """
        from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap

        s, t = self.s, {}
        img = Image.open(image_path)
        if img.mode != "RGBA":
            img = self.rmbg(img.convert("RGB"))
        paint_img = img
        if paint_image_path is not None:
            paint_img = Image.open(paint_image_path)
            if paint_img.mode != "RGBA":
                paint_img = self.rmbg(paint_img.convert("RGB"))
        t0 = time.time()
        if s.shape_version == "2.1":
            self.shape.to("cuda")  # it waits on the CPU while the paint models run
        out = self.shape(image=img, num_inference_steps=s.steps, guidance_scale=s.guidance,
                         generator=torch.Generator().manual_seed(int(seed)), octree_resolution=s.octree,
                         num_chunks=s.num_chunks, output_type="mesh", enable_pbar=False)
        mesh = self._export(out)[0]
        if mesh is None:
            raise RuntimeError("the shape model returned no surface")
        if s.remove_floaters:
            mesh = self.floaters(mesh)
            mesh = self.degenerate(mesh)
        mesh = self.reduce(mesh, max_facenum=s.max_faces)
        floor_removed = False
        if s.remove_floor:
            mesh, floor_removed = remove_floor(mesh)
        if s.shape_version == "2.1":
            self.shape.to("cpu")  # 3.3B parameters: free the GPU for the paint models
            torch.cuda.empty_cache()
        t["shape"] = time.time() - t0

        t0 = time.time()
        paint, cfg = self.paint, self.paint.config
        paint.render.set_default_texture_resolution(s.texture_size)
        prompt = paint.recenter_image(paint_img)
        delit = paint.models["delight_model"](prompt)
        mesh = mesh_uv_wrap(mesh)
        paint.render.load_mesh(mesh)
        elevs, azims, weights = cfg.candidate_camera_elevs, cfg.candidate_camera_azims, cfg.candidate_view_weights
        normals = paint.render_normal_multiview(elevs, azims, use_abs_coor=True)
        positions = paint.render_position_multiview(elevs, azims)
        cam = [(((a // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[e] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[e]
               for a, e in zip(azims, elevs)]
        views = paint.models["multiview_model"]([delit], normals + positions, cam)
        if self.upscaler is not None:
            views = [upscale_x4(self.upscaler, v) for v in views]
        views = [v.resize((cfg.render_size, cfg.render_size), Image.LANCZOS if self.upscaler else Image.BILINEAR) for v in views]
        info: Dict[str, Any] = {}
        texs, coss = [], []
        gen_texs, gen_coss = [], []
        for v, e, a, w in zip(views, elevs, azims, weights):
            tex, cos, _ = paint.render.back_project(v, e, a)
            gen_texs.append(tex)
            gen_coss.append(w * cos ** cfg.bake_exp)
        if s.photo_projection and paint_img.mode == "RGBA":
            photo = np.asarray(paint_img).astype(np.float32) / 255
            small = cv2.resize(photo, (512, 512), interpolation=cv2.INTER_AREA)
            fit, (e, a) = fit_photo_camera(paint.render, small[..., 3] > 0.5)
            info.update(photo_elev=e, photo_outline_iou=round(fit, 4), photo_projected=fit >= MIN_PROJECTION_IOU)
            if fit >= MIN_PROJECTION_IOU:
                gen_tex, _ = paint.render.fast_bake_texture(gen_texs, gen_coss)
                a = pick_mirror(paint.render, gen_tex, small, e, a)
                del gen_tex
                view = _photo_in_view(paint.render, _delit_full_res(photo, delit), e, a, cfg.render_size)
                tex, cos, _ = paint.render.back_project(view, e, a)
                alpha = tex[..., 3:4].clamp(0, 1)
                # first in the list: fast_bake_texture skips any later view that is already >99% painted
                texs.append(tex[..., :3] / alpha.clamp(min=1e-4))
                coss.append(s.photo_weight * (cos ** cfg.bake_exp) * (alpha > 0.99).float())
            info["photo_azim"] = a
        texs += gen_texs
        coss += gen_coss
        texture, trust = paint.render.fast_bake_texture(texs, coss)
        mask = (trust.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
        texture = paint.texture_inpaint(texture, mask)
        paint.render.set_texture(texture)
        textured = paint.render.save_mesh()
        t["texture"] = time.time() - t0

        out_glb = Path(out_glb)
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        if s.remove_floor:
            info["floor_removed"] = floor_removed
        textured.metadata["extras"] = {"seed": int(seed), "settings": asdict(s), **info}
        textured.export(out_glb)
        torch.cuda.empty_cache()
        return {"seed": int(seed), "faces": int(len(textured.faces)), "time": t, **info}
