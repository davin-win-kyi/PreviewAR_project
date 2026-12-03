"""Shape-only generation for the run 6 tests, processed exactly like run 5's stage 2 shape step
(DiT -> floater removal -> degenerate-face removal -> reduce to 100k faces).

  python shape6.py jobs.jsonl      jobs: {"id": "name|variant|seed", "image", "seed", "save"}
Env: HY_VER=20 (Hunyuan3D-2, DiT v2.0, the pipeline's model) or 21 (Hunyuan3D-2.1, DiT v2.1),
     HY_STEPS (30), HY_GUIDANCE (5.0), HY_OCTREE (384), HY_CHUNKS (200000), HY_FACES (100000).
Appends one JSON line per job to <jobs>.out.jsonl and skips ids already there."""
import json, os, sys, time
from pathlib import Path
E = os.environ.get
VER = E("HY_VER", "20")
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
if VER == "21":
    sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/hy21/hy3dshape")
    sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r6/pylib")  # timm
import torch
from PIL import Image
from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover

jobs_path = Path(sys.argv[1]); out_path = jobs_path.with_suffix(".out.jsonl")
steps, guidance = int(E("HY_STEPS", 30)), float(E("HY_GUIDANCE", 5.0))
octree, chunks, faces = int(E("HY_OCTREE", 384)), int(E("HY_CHUNKS", 200000)), int(E("HY_FACES", 100000))
done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"HY_VER={VER} {len(jobs)} jobs, {len(todo)} to do; steps={steps} g={guidance} octree={octree} faces={faces}", flush=True)
if not todo: sys.exit(0)

if VER == "21":
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, export_to_trimesh
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1",
                                                            use_safetensors=False, device="cuda")
else:
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2", subfolder="hunyuan3d-dit-v2-0",
                                                            use_safetensors=True, device="cuda")
reduce, floaters, degenerate = FaceReducer(), FloaterRemover(), DegenerateFaceRemover()
ext = lambda m: [round(float(x), 5) for x in (m.vertices.max(0) - m.vertices.min(0))]

for j in todo:
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    out = pipe(image=Image.open(j["image"]), num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.Generator().manual_seed(int(j["seed"])), octree_resolution=octree,
               num_chunks=chunks, output_type="mesh", enable_pbar=False)
    mesh = export_to_trimesh(out)[0]
    t1 = time.time()
    if mesh is None:
        rec = {"id": j["id"], "error": "no surface"}
    else:
        rec = {"id": j["id"], "ext_raw": ext(mesh), "faces_raw": int(len(mesh.faces))}
        mesh = degenerate(floaters(mesh))
        mesh = reduce(mesh, max_facenum=faces)
        rec.update(ext=ext(mesh), faces=int(len(mesh.faces)), sec_gen=round(t1 - t0, 1), sec=round(time.time() - t0, 1),
                   peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        if j.get("save"):
            Path(j["save"]).parent.mkdir(parents=True, exist_ok=True); mesh.export(j["save"])
    with open(out_path, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
