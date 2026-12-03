"""Input image + shaded renders of meshes.  usage (Hunyuan env): look.py OUT.jpg INPUT.png GLB[@elev,azim] [GLB[@elev,azim] ...]"""
import sys, numpy as np
from PIL import Image
sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5")
import fidelity as fid, torch
def shaded(glb, e, a, res=400):
    m, _ = fid.load_glb(glb); sc = fid.Scorer(res); sc.set(m, None); r = sc.r
    pos_camera, pos_clip = r.get_pos_from_mvp(e, a, None, None)
    rast, _ = r.raster_rasterize(pos_clip, r.pos_idx, resolution=[res, res])
    pc = pos_camera[:, :3] / pos_camera[:, 3:4]; tri = pc[r.pos_idx.long()]
    fn = torch.nn.functional.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    f = rast[0, ..., -1].long() - 1; vis = f >= 0
    n = torch.zeros(res, res, 3, device=fn.device); n[vis] = fn[f[vis]]
    light = torch.nn.functional.normalize(torch.tensor([0.4, 0.6, 1.0], device=fn.device), dim=0)
    s = (n @ light).abs().clamp(0, 1) * 0.75 + 0.2
    img = torch.where(vis[..., None], s[..., None].expand(-1, -1, 3), torch.ones(res, res, 3, device=fn.device))
    return Image.fromarray((img.cpu().numpy() * 255).astype(np.uint8))
out, inp = sys.argv[1], sys.argv[2]
ims = []
im = Image.open(inp).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); ims.append(bg.convert("RGB").resize((400, 400)))
for g in sys.argv[3:]:
    path, _, ea = g.partition("@"); e, a = (float(x) for x in (ea or "25,30").split(","))
    ims.append(shaded(path, e, a))
W = Image.new("RGB", (400 * len(ims), 400), "white")
for i, x in enumerate(ims): W.paste(x, (400 * i, 0))
W.save(out, quality=85)
