"""Hunyuan3D-2 texturing (the app's Hunyuan3DPaintPipeline) with optional fidelity upgrades, for A/B tests.

Jobs JSONL: {"id", "mesh": untextured GLB, "image": prepared RGBA PNG, "out": textured GLB,
             "sr": bool, "refproj": "none"|"orig"|"delit", "ref_weight": float, "texsize": int}
Upgrades:
  sr       4x Real-ESRGAN on each generated 512 px view before baking (the app just resizes them)
  refproj  also bake the product photo itself from the camera angle it was taken at, found by fitting
           the mesh's outline to the photo's, so surfaces the photo shows get the photo's detail.
           "delit" first divides out the shading the delight model removes, so colours match the
           generated views.
  texsize  texture map size (the app uses 2048)
Env: HY_PAINT (hunyuan3d-paint-v2-0-turbo | hunyuan3d-paint-v2-0)
"""
import json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
sys.path.insert(0, str(HERE / "pylib"))
sys.path.insert(0, str(HERE))
import numpy as np, cv2, torch, trimesh
from PIL import Image
from hy3dgen.texgen import Hunyuan3DPaintPipeline
from hy3dgen.texgen.utils.uv_warp_utils import mesh_uv_wrap
import fidelity as fid

jobs_path = Path(sys.argv[1])
out_path = jobs_path.with_suffix(".out.jsonl")
done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"{len(jobs)} jobs, {len(todo)} to do", flush=True)
if not todo:
    sys.exit(0)

OFFLOAD = os.environ.get("HY_OFFLOAD", "1") == "1"
if OFFLOAD:
    # load the diffusion models on the CPU first, so starting up needs no free GPU memory
    from hy3dgen.texgen import pipelines as _tp
    _init = _tp.Hunyuan3DTexGenConfig.__init__
    def _cpu_init(self, *a, **k):
        _init(self, *a, **k); self.device = "cpu"
    _tp.Hunyuan3DTexGenConfig.__init__ = _cpu_init
paint = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2", subfolder=os.environ.get("HY_PAINT", "hunyuan3d-paint-v2-0-turbo"))
if OFFLOAD:
    paint.enable_model_cpu_offload(device="cuda")  # as the app runs it (--low_vram_mode)
_SR = None


def sr_model():
    global _SR
    if _SR is None:
        from spandrel import ModelLoader
        _SR = ModelLoader().load_from_file(str(HERE / "weights/RealESRGAN_x4plus.pth")).cuda().eval().half()
    return _SR


@torch.no_grad()
def upscale(img: Image.Image) -> Image.Image:
    x = torch.from_numpy(np.asarray(img.convert("RGB"))).permute(2, 0, 1)[None].half().cuda() / 255
    y = sr_model()(x).clamp(0, 1)
    return Image.fromarray((y[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8))


def ref_in_view(render, ref_rgba: np.ndarray, elev, azim, res):
    """The photo warped into the baker's camera at (elev, azim): RGBA float (res, res, 4)."""
    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=[res, res])
    mesh_mask = (rast[0, ..., -1] > 0).cpu().numpy()
    ref_mask = ref_rgba[..., 3] > 0.5
    x0, y0, x1, y1 = fid.bbox(mesh_mask)
    X0, Y0, X1, Y1 = fid.bbox(ref_mask)
    s = math.sqrt(((x1 - x0) * (y1 - y0)) / ((X1 - X0) * (Y1 - Y0)))
    M = np.float32([[s, 0, (x0 + x1) / 2 - s * (X0 + X1) / 2], [0, s, (y0 + y1) / 2 - s * (Y0 + Y1) / 2]])
    out = cv2.warpAffine(ref_rgba, M, (res, res), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1, 0))
    a = cv2.erode((out[..., 3] > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8))
    out[..., 3] = a * mesh_mask
    out[..., :3] *= out[..., 3:]  # premultiplied, so the baked colour is an alpha-weighted mean
    return out


def delit_full_res(ref_rgba: np.ndarray, delit_512: Image.Image, recenter_box) -> np.ndarray:
    """Apply the delight model's low-frequency colour change to the full-resolution photo."""
    H, W = ref_rgba.shape[:2]
    d = np.asarray(delit_512.convert("RGB")).astype(np.float32) / 255
    # delit_512 is the photo recentered (border 0.2) then resized to 512: map it back to photo pixels
    (cx0, cy0, side) = recenter_box
    d = cv2.resize(d, (side, side), interpolation=cv2.INTER_CUBIC)
    canvas = np.ones((H, W, 3), np.float32)
    xs0, ys0 = max(0, -cx0), max(0, -cy0)
    xd0, yd0 = max(0, cx0), max(0, cy0)
    w = min(side - xs0, W - xd0); h = min(side - ys0, H - yd0)
    canvas[yd0:yd0 + h, xd0:xd0 + w] = d[ys0:ys0 + h, xs0:xs0 + w]
    rgb = ref_rgba[..., :3]
    blur = lambda im: cv2.GaussianBlur(im, (0, 0), 6)
    a = ref_rgba[..., 3:]
    gain = (blur(canvas * a) + 1e-3) / (blur(rgb * a) + 1e-3)
    out = ref_rgba.copy()
    out[..., :3] = np.clip(rgb * gain, 0, 1)
    return out


def recenter_box(alpha: np.ndarray, border_ratio=0.2):
    """Where Hunyuan3DPaintPipeline.recenter_image puts the photo: (x offset, y offset, square side)."""
    ys, xs = np.nonzero(alpha > 0)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    w, h = x1 - x0, y1 - y0
    bw, bh = int(w * border_ratio), int(h * border_ratio)
    nw, nh = w + 2 * bw, h + 2 * bh
    side = max(nw, nh)
    px, py = (side - nw) // 2 + bw, (side - nh) // 2 + bh
    # photo pixel (x0, y0) lands at (px, py) in the square: square origin is at photo (x0 - px, y0 - py)
    return (x0 - px, y0 - py, side)


def render_rgb(render, tex, elev, azim, res):
    """Unlit render of the loaded mesh with texture `tex` (H, W, 3 tensor in [0, 1]): (rgb, mask) numpy."""
    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=[res, res])
    vis = (rast[0, ..., -1:] > 0).float()
    uv, _ = render.raster_interpolate(render.vtx_uv[None, ...], rast, render.uv_idx)
    grid = (uv.reshape(1, res, res, 2) * 2 - 1).float()
    col = torch.nn.functional.grid_sample(tex.permute(2, 0, 1)[None].float(), grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    col = col * vis + (1 - vis)
    return col.cpu().numpy(), vis[..., 0].cpu().numpy() > 0.5


FRONT_AZIMS = list(range(0, 91, 5)) + list(range(270, 360, 5))
MIN_PROJECTION_IOU = 0.85


def mask_at(render, elev, azim, res):
    _, pos_clip = render.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = render.raster_rasterize(pos_clip, render.pos_idx, resolution=[res, res])
    return (rast[0, ..., -1] > 0).cpu().numpy()


def fit_front_pose(render, photo_mask):
    """Camera angle of the photo, searched only on the product's front half. Hunyuan3D-2 puts the front of
    its meshes toward azimuth 0, and a symmetric product's back has the same outline as its front, so a
    full-circle search can land behind it."""
    T = fid.norm_mask(photo_mask)
    best = (-1.0, (0.0, 0.0))
    for e in range(0, 51, 5):
        for a in FRONT_AZIMS:
            s_ = fid.iou(fid.norm_mask(mask_at(render, e, a, 192)), T)
            if s_ > best[0]:
                best = (s_, (float(e), float(a)))
    e0, a0 = best[1]
    for e in np.arange(max(-2.0, e0 - 4), e0 + 4.1, 1.0):
        for a in np.arange(a0 - 4, a0 + 4.1, 1.0):
            s_ = fid.iou(fid.norm_mask(mask_at(render, float(e), float(a) % 360, 192)), T)
            if s_ > best[0]:
                best = (s_, (float(e), float(a) % 360))
    return best


def pick_photo_pose(render, tex, photo_small, elev, azim, res=384):
    """Left-right mirror angles (azim and -azim) of a symmetric product give the same outline. Pick the one
    where the generated texture looks most like the photo by LPIPS."""
    T = fid.norm_mask(photo_small[..., 3] > 0.5)
    cands = []
    for a in sorted({azim % 360, (-azim) % 360}):
        cands.append((a, fid.iou(fid.norm_mask(mask_at(render, elev, a, 256)), T)))
    best = max(c[1] for c in cands)
    cands = [c for c in cands if c[1] >= best - 0.03]
    if len(cands) == 1:
        return cands[0][0], [(round(cands[0][0], 1), round(cands[0][1], 3), None)]
    ph = cv2.resize(photo_small, (res, res), interpolation=cv2.INTER_AREA)
    pmask = ph[..., 3] > 0.5
    refc = ph[..., :3] * ph[..., 3:] + (1 - ph[..., 3:])
    lp = fid.lpips_model()
    scores = []
    for a, iou_a in cands:
        rgb, m = render_rgb(render, tex, elev, a, 2 * res)
        al = cv2.resize(fid.align(np.dstack([rgb, m.astype(np.float32)]).astype(np.float32), cv2.resize(pmask.astype(np.uint8), (2 * res, 2 * res)) > 0), (res, res))
        X0, Y0, X1, Y1 = fid.bbox(pmask | (al[..., 3] > 0.5))
        tt = lambda im: torch.from_numpy(np.ascontiguousarray(cv2.resize(im[Y0:Y1, X0:X1], (224, 224), interpolation=cv2.INTER_AREA))).permute(2, 0, 1)[None].float().cuda() * 2 - 1
        with torch.no_grad():
            d = float(lp(tt(refc), tt(al[..., :3])).item())
        scores.append((d, a, iou_a))
    scores.sort()
    return scores[0][1], [(round(a, 1), round(i, 3), round(d, 4)) for d, a, i in scores]

for j in todo:
    t0 = time.time()
    cfg = paint.config
    texsize = int(j.get("texsize", 2048))
    paint.render.set_default_texture_resolution(texsize)
    mesh = trimesh.load(j["mesh"], force="mesh")
    ref = Image.open(j["image"]).convert("RGBA")
    prompt = paint.recenter_image(ref)
    delit = paint.models["delight_model"](prompt)
    mesh = mesh_uv_wrap(mesh)
    paint.render.load_mesh(mesh)
    elevs, azims, weights = list(cfg.candidate_camera_elevs), list(cfg.candidate_camera_azims), list(cfg.candidate_view_weights)
    normals = paint.render_normal_multiview(elevs, azims, use_abs_coor=True)
    positions = paint.render_position_multiview(elevs, azims)
    cam = [(((a // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[e] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[e]
           for a, e in zip(azims, elevs)]
    views = paint.models["multiview_model"]([delit], normals + positions, cam)
    t1 = time.time()
    if j.get("sr"):
        views = [upscale(v) for v in views]
    views = [v.resize((cfg.render_size, cfg.render_size), Image.LANCZOS if j.get("sr") else Image.BILINEAR) for v in views]
    t2 = time.time()
    rec = {"id": j["id"]}
    extra_v, extra_e, extra_a, extra_w = [], [], [], []
    if j.get("refproj", "none") != "none":
        # camera angle of the photo: fit the mesh outline on the front half (same camera as the baker) ...
        ref_np = np.asarray(ref).astype(np.float32) / 255
        small = cv2.resize(ref_np, (512, 512), interpolation=cv2.INTER_AREA)
        fit, (e, a) = fit_front_pose(paint.render, small[..., 3] > 0.5)
        rec.update(pose_elev=e, pose_iou=round(fit, 4))
        if fit >= MIN_PROJECTION_IOU:
            # ... then the mirror angle whose generated texture looks more like the photo
            gtex, gco = [], []
            for v, ev, av, w in zip(views, elevs, azims, weights):
                t_, c_, _ = paint.render.back_project(v, ev, av)
                gtex.append(t_); gco.append(w * c_ ** cfg.bake_exp)
            gen_tex, _ = paint.render.fast_bake_texture(gtex, gco)
            del gtex, gco
            a, cands = pick_photo_pose(paint.render, gen_tex, small, e, a)
            del gen_tex
            rec.update(pose_azim=a, pose_candidates=cands, projected=True)
            src = ref_np
            if j["refproj"] == "delit":
                src = delit_full_res(ref_np, delit, recenter_box(np.asarray(ref)[..., 3]))
            img = ref_in_view(paint.render, src, e, a, cfg.render_size)
            extra_v.append(img); extra_e.append(e); extra_a.append(a); extra_w.append(float(j.get("ref_weight", 2.0)))
        else:
            # the mesh doesn't match the photo's outline well enough to place the photo on it
            rec.update(pose_azim=a, projected=False)
    # bake: the app's weighted cos^4 blend, plus the photo view (its alpha limits it to the product)
    # the photo view goes first: fast_bake_texture skips any later view that is >99% already painted
    texs, coss = [], []
    for v, e, a, w in zip(extra_v, extra_e, extra_a, extra_w):
        t, c, _ = paint.render.back_project(v, e, a)
        alpha = t[..., 3:4].clamp(0, 1)
        texs.append(t[..., :3] / alpha.clamp(min=1e-4)); coss.append(w * (c ** cfg.bake_exp) * (alpha > 0.99).float())
    for v, e, a, w in zip(views, elevs, azims, weights):
        t, c, _ = paint.render.back_project(v, e, a)
        texs.append(t); coss.append(w * c ** cfg.bake_exp)
    texture, trust = paint.render.fast_bake_texture(texs, coss)
    mask = ((trust > 1e-8).squeeze(-1).cpu().numpy() * 255).astype(np.uint8)
    texture = paint.texture_inpaint(texture, mask)
    paint.render.set_texture(texture)
    out = paint.render.save_mesh()
    Path(j["out"]).parent.mkdir(parents=True, exist_ok=True)
    out.export(j["out"])
    rec.update(sec_views=round(t1 - t0, 1), sec_sr=round(t2 - t1, 1), sec=round(time.time() - t0, 1))
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
