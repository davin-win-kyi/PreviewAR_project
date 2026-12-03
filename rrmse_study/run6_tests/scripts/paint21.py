"""Hunyuan3D-2.1 PBR texturing (hy3dpaint), following its Hunyuan3DPaintPipeline.__call__ step by step:
UV-unwrap -> pick up to 6 views -> normal + position renders -> PBR multiview diffusion (albedo and
metallic-roughness) -> 4x Real-ESRGAN per view -> bake -> inpaint -> 2048 px textures.
Differences from the official script, none of which change the textures:
  * no remesh (use_remesh=False), so the geometry stays identical to the other texture variants
  * Real-ESRGAN x4plus runs through spandrel (same weights) instead of the realesrgan package
  * the GLB is written with trimesh (PBR material) instead of Blender's bpy
Jobs JSONL: {"id", "mesh", "image", "out"}.  Appends to <jobs>.out.jsonl, skipping done ids."""
import json, os, sys, time, types
from pathlib import Path
HERE = Path(__file__).resolve().parent
HY21 = Path("/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/hy21")
jobs_path = Path(sys.argv[1]).resolve(); out_path = jobs_path.with_suffix(".out.jsonl")
os.chdir(HY21)  # its config path is relative to the repo root
sys.path.insert(0, str(HY21 / "hy3dpaint"))
sys.path.insert(0, str(HERE / "pylib"))
sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5/pylib")
sys.modules["bpy"] = types.ModuleType("bpy")  # only its OBJ->GLB converter uses Blender
import numpy as np, torch, trimesh, cv2
from PIL import Image

import utils.image_super_utils as isu
class SpandrelSR:
    def __init__(self, config):
        from spandrel import ModelLoader
        self.m = ModelLoader(device="cuda").load_from_file(str(Path.home() / ".cache/realesrgan/RealESRGAN_x4plus.pth")).eval().half()
    @torch.no_grad()
    def __call__(self, image):
        t = torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1)[None].half().cuda() / 255
        o = self.m.model(t).clamp(0, 1)[0].permute(1, 2, 0).float().cpu().numpy()
        return Image.fromarray((o * 255).round().astype(np.uint8))
isu.imageSuperNet = SpandrelSR
import textureGenPipeline as tgp
from utils.uvwrap_utils import mesh_uv_wrap

done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"{len(jobs)} jobs, {len(todo)} to do", flush=True)
if not todo: sys.exit(0)

cfg = tgp.Hunyuan3DPaintConfig(max_num_view=int(os.environ.get("HY_VIEWS", 6)), resolution=int(os.environ.get("HY_RES", 512)))
cfg.multiview_cfg_path = str(HY21 / "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
pipe = tgp.Hunyuan3DPaintPipeline(cfg)
R, VP = pipe.render, pipe.view_processor

for j in todo:
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    m = trimesh.load(j["mesh"], force="mesh")
    m = trimesh.Trimesh(m.vertices, m.faces, process=True)  # geometry only, seams welded
    m = mesh_uv_wrap(m)
    R.load_mesh(mesh=m)
    elevs, azims, weights = VP.bake_view_selection(cfg.candidate_camera_elevs, cfg.candidate_camera_azims,
                                                   cfg.candidate_view_weights, cfg.max_selected_view_num)
    normals = VP.render_normal_multiview(elevs, azims, use_abs_coor=True)
    positions = VP.render_position_multiview(elevs, azims)
    img = Image.open(j["image"]).resize((512, 512))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255)); bg.paste(img, mask=img.getchannel("A")); img = bg
    mv = pipe.models["multiview_model"]([img.convert("RGB")], normals + positions, prompt="high quality",
                                        custom_view_size=cfg.resolution, resize_input=True)
    t1 = time.time()
    alb = [pipe.models["super_model"](v).resize((cfg.render_size, cfg.render_size)) for v in mv["albedo"]]
    mr = [pipe.models["super_model"](v).resize((cfg.render_size, cfg.render_size)) for v in mv["mr"]]
    tex, mask = VP.bake_from_multiview(alb, elevs, azims, weights)
    tex_mr, mask_mr = VP.bake_from_multiview(mr, elevs, azims, weights)
    tex = VP.texture_inpaint(tex, (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
    R.set_texture(tex, force_set=True)
    tex_mr = VP.texture_inpaint(tex_mr, (mask_mr.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
    R.set_texture_mr(tex_mr)
    vtx, faces, uv, uv_idx = R.get_mesh(normalize=False)
    assert np.array_equal(faces, uv_idx), "expected UVs aligned with vertices after xatlas"
    half = lambda a: cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)  # as save_mesh(downsample=True)
    albedo = half(R.get_texture()); met, rough = R.get_texture_mr(); met, rough = half(met), half(rough)
    to8 = lambda a: (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
    mr_img = np.dstack([np.zeros_like(rough[..., 0]), rough[..., 0], met[..., 0]])  # glTF: G roughness, B metallic
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(to8(albedo)),
                                              metallicRoughnessTexture=Image.fromarray(to8(mr_img)),
                                              metallicFactor=1.0, roughnessFactor=1.0)
    out = trimesh.Trimesh(vtx, faces, visual=trimesh.visual.TextureVisuals(uv=uv, material=mat), process=False)
    Path(j["out"]).parent.mkdir(parents=True, exist_ok=True); out.export(j["out"])
    views = Path(j["out"]).with_suffix("")  # keep the generated views for the write-up
    views.mkdir(exist_ok=True)
    for i, (a, b) in enumerate(zip(mv["albedo"], mv["mr"])): a.save(views / f"albedo_{i}.jpg", quality=90); b.save(views / f"mr_{i}.jpg", quality=90)
    rec = {"id": j["id"], "sec_mv": round(t1 - t0, 1), "sec": round(time.time() - t0, 1),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "views": len(elevs),
           "metallic_mean": round(float(met.mean()), 3), "roughness_mean": round(float(rough.mean()), 3)}
    with open(out_path, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
