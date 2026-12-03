"""Geometry detail vs marching-cubes resolution and face count: outline match to the photo (IoU,
boundary F-score) from the photo's camera angle, plus shaded renders for a side-by-side look.

Variants (same seed, same latent): o256f40 (the app), o384f40, o384full, o512f40, o512full.
"""
import json, sys
from pathlib import Path
import numpy as np, cv2, torch, trimesh
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as fid

R5 = Path(__file__).resolve().parent
RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
VARS = ["o256f40", "o384f40", "o384full", "o512f40", "o512full"]  # "full" = 200k faces
out = R5 / "runs/geo_scores.jsonl"
(R5 / "geo_strips").mkdir(exist_ok=True)


def shaded(sc, elev, azim, res):
    """Simple normal-shaded render (no texture) to show surface detail."""
    r = sc.r
    pos_camera, pos_clip = r.get_pos_from_mvp(elev, azim, None, None)
    rast, _ = r.raster_rasterize(pos_clip, r.pos_idx, resolution=[res, res])
    pc = pos_camera[:, :3] / pos_camera[:, 3:4]
    tri = pc[r.pos_idx.long()]
    fn = torch.nn.functional.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    fid_ = rast[0, ..., -1].long() - 1
    vis = fid_ >= 0
    n = torch.zeros(res, res, 3, device=fn.device)
    n[vis] = fn[fid_[vis]]
    light = torch.nn.functional.normalize(torch.tensor([0.4, 0.6, 1.0], device=fn.device), dim=0)
    shade = (n @ light).abs().clamp(0, 1) * 0.8 + 0.15
    img = torch.where(vis[..., None], shade[..., None].expand(-1, -1, 3), torch.ones(res, res, 3, device=fn.device))
    return img.cpu().numpy()


names = sorted({json.loads(l)["id"].split("|")[0] for l in open(R5 / "runs/geo.jsonl")})
done = {json.loads(l)["key"] for l in open(out)} if out.exists() else set()
for n in names:
    slug = n.replace("#", "-")
    ref_png = RS / "run4_prepared/hunyuan_ready" / f"{n}.png"
    ref = np.asarray(Image.open(ref_png).convert("RGBA").resize((512, 512), Image.LANCZOS)).astype(np.float32) / 255
    base = R5 / "meshes/geo" / f"{slug}_o256f40.glb"
    m, _ = fid.load_glb(base)
    sc = fid.Scorer(); sc.set(m, None)
    fit, pose = fid.pose_search(sc, ref[..., 3] > 0.5)
    tiles = []
    for v in VARS:
        p = R5 / "meshes/geo" / f"{slug}_{v}.glb"
        if not p.exists():
            continue
        mm = trimesh.load(p, force="mesh", process=False)
        s2 = fid.Scorer(); s2.set(mm, None)
        if f"{n}|{v}" not in done:
            r = fid.score(str(p), str(ref_png), pose=pose)
            r.update(key=f"{n}|{v}", faces=int(len(mm.faces)), mb=round(p.stat().st_size / 1e6, 2))
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
        tiles.append(shaded(s2, pose[0], pose[1], 768))
    if tiles:
        Image.fromarray((np.concatenate(tiles, 1) * 255).astype(np.uint8)).save(R5 / "geo_strips" / f"{slug}.jpg", quality=90)
