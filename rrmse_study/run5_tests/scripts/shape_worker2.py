"""Shape-only Hunyuan3D-2 generation for A/B tests of model variants and settings.

Jobs JSONL: {"id", "image", "seed", "save_mesh": optional, "save_hi": optional}.
Results appended to <jobs>.out.jsonl: ext of the raw mesh, after floater removal, and after
face reduction (the app's mesh), plus timings. Skips ids already done.
Env: HY_MODEL, HY_SUBFOLDER, HY_FLASHVDM (0/1), HY_STEPS, HY_GUIDANCE, HY_OCTREE, HY_CHUNKS, HY_FACES.
"""
import json, os, sys, time
from pathlib import Path

HY = Path("/home/davin123/PreviewAR_project/hunyuan")
sys.path.insert(0, str(HY))
import torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer, FloaterRemover
from hy3dgen.shapegen.pipelines import export_to_trimesh

jobs_path = Path(sys.argv[1])
out_path = jobs_path.with_suffix(".out.jsonl")
E = os.environ.get
model_path = E("HY_MODEL", "tencent/Hunyuan3D-2")
subfolder = E("HY_SUBFOLDER", "hunyuan3d-dit-v2-0")
flashvdm = E("HY_FLASHVDM", "0") == "1"
steps = int(E("HY_STEPS", 30)); guidance = float(E("HY_GUIDANCE", 5.0))
octree = int(E("HY_OCTREE", 256)); chunks = int(E("HY_CHUNKS", 200000)); faces = int(E("HY_FACES", 40000))

done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()}
jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"{len(jobs)} jobs, {len(todo)} to do; {model_path}/{subfolder} flashvdm={flashvdm} steps={steps} g={guidance} octree={octree}", flush=True)
if not todo:
    sys.exit(0)

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path, subfolder=subfolder, use_safetensors=E("HY_SAFETENSORS", "1") == "1", device="cuda")
if flashvdm:
    pipe.enable_flashvdm()
reducer, floater = FaceReducer(), FloaterRemover()

def ext(m):
    v = m.vertices
    return [round(float(x), 5) for x in (v.max(0) - v.min(0))]

for j in todo:
    t0 = time.time()
    img = Image.open(j["image"])
    gen = torch.Generator().manual_seed(int(j["seed"]))
    out = pipe(image=img, num_inference_steps=steps, guidance_scale=guidance, generator=gen,
               octree_resolution=octree, num_chunks=chunks, output_type="mesh", enable_pbar=False)
    mesh = export_to_trimesh(out)[0]
    t1 = time.time()
    if mesh is None:
        rec = {"id": j["id"], "error": "no surface"}
    else:
        rec = {"id": j["id"], "ext_raw": ext(mesh), "faces_raw": int(len(mesh.faces))}
        if j.get("save_hi"):  # a high-detail copy, reduced to HY_FACES_HI faces (200k) instead of 40k
            Path(j["save_hi"]).parent.mkdir(parents=True, exist_ok=True)
            hi = reducer(mesh.copy(), max_facenum=int(E("HY_FACES_HI", 200000)))
            rec["faces_hi"] = int(len(hi.faces))
            hi.export(j["save_hi"])
        try:
            rec["ext_nf"] = ext(floater(mesh.copy()))
        except Exception as e:
            rec["nf_error"] = str(e)[:200]
        red = reducer(mesh, max_facenum=faces) if faces > 0 else mesh
        rec.update(ext=ext(red), faces=int(len(red.faces)), sec_gen=round(t1 - t0, 1), sec=round(time.time() - t0, 1))
        if j.get("save_mesh"):
            Path(j["save_mesh"]).parent.mkdir(parents=True, exist_ok=True)
            red.export(j["save_mesh"])
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
