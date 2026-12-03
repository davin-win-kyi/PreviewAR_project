"""Shape-only Hunyuan3D-2 generation with the app's settings, for fast A/B tests.

Reads jobs from a JSONL file: {"id", "image", "seed", "rembg": bool, "save_mesh": optional path}.
Appends results to <jobs>.out.jsonl: {"id", "ext": [x, y, z], "faces", "sec"}; skips ids already there.
Mirrors gradio_app.generation_all's geometry: rembg when asked (or for RGB input), the DiT pipeline
(steps 30, guidance 5, octree 256, num_chunks 8000, CPU generator seeded per job), export_to_trimesh,
then FaceReducer (40,000 faces). Texture generation doesn't move vertices, so it's skipped.
"""
import json, os, sys, time
from pathlib import Path

HY = Path("/home/davin123/PreviewAR_project/hunyuan")
sys.path.insert(0, str(HY))
os.environ.setdefault("U2NET_HOME", "/home/davin123/snap/code/current/.local/share/.u2net")

import torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer
from hy3dgen.shapegen.pipelines import export_to_trimesh
from hy3dgen.rembg import BackgroundRemover

jobs_path = Path(sys.argv[1])
out_path = jobs_path.with_suffix(".out.jsonl")
model_path = os.environ.get("HY_MODEL", "tencent/Hunyuan3D-2")
subfolder = os.environ.get("HY_SUBFOLDER", "hunyuan3d-dit-v2-0")
steps = int(os.environ.get("HY_STEPS", 30))
guidance = float(os.environ.get("HY_GUIDANCE", 5.0))
octree = int(os.environ.get("HY_OCTREE", 256))
chunks = int(os.environ.get("HY_CHUNKS", 8000))

done = set()
if out_path.exists():
    for ln in out_path.read_text().splitlines():
        if ln.strip():
            done.add(json.loads(ln)["id"])

jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"{len(jobs)} jobs, {len(todo)} to do", flush=True)
if not todo:
    sys.exit(0)

rmbg = BackgroundRemover()
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path, subfolder=subfolder, use_safetensors=True, device="cuda")
reducer = FaceReducer()

for j in todo:
    t0 = time.time()
    img = Image.open(j["image"])
    if j.get("rembg") or img.mode == "RGB":
        img = rmbg(img.convert("RGB"))
    gen = torch.Generator().manual_seed(int(j["seed"]))
    out = pipe(image=img, num_inference_steps=steps, guidance_scale=guidance, generator=gen,
               octree_resolution=octree, num_chunks=chunks, output_type="mesh")
    mesh = export_to_trimesh(out)[0]
    if mesh is None:
        rec = {"id": j["id"], "error": "no surface"}
    else:
        mesh = reducer(mesh)
        v = mesh.vertices
        ext = (v.max(0) - v.min(0)).tolist()
        rec = {"id": j["id"], "ext": ext, "faces": int(len(mesh.faces)), "sec": round(time.time() - t0, 1)}
        if j.get("save_mesh"):
            Path(j["save_mesh"]).parent.mkdir(parents=True, exist_ok=True)
            mesh.export(j["save_mesh"])
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
