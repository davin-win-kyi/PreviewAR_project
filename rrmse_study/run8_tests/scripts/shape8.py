"""Shape-only generation for the second-view tests, processed like stage 2's direct backend: DiT -> floater removal ->
degenerate-face removal -> 100k faces -> floor clean-up (Mesh_Processing.direct_generation.remove_floor).

  python shape8.py jobs.jsonl   jobs: {"id": "name|arm|seed", "seed", "save", and "image": path (one view)
                                       or "views": {"front": path, "left"/"right"/"back": path}}
Env: HY_VER=mv (Hunyuan3D-2mv, multi-view DiT) or 21 (Hunyuan3D-2.1); HY_STEPS (30), HY_GUIDANCE (5.0), HY_OCTREE (384),
     HY_CHUNKS (200000), HY_FACES (100000). Appends one JSON line per job to <jobs>.out.jsonl, skipping ids already there."""
import json, os, sys, time
from pathlib import Path
E = os.environ.get
VER = E("HY_VER", "mv")
W = "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad"
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
if VER == "21":
    sys.path.insert(0, f"{W}/hy21/hy3dshape")
    sys.path.insert(0, f"{W}/r6/pylib")  # timm
import torch
from PIL import Image
from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover
sys.path.insert(0, "/home/davin123/PreviewAR_project")
from Mesh_Processing.direct_generation import remove_floor

jobs_path = Path(sys.argv[1]); out_path = jobs_path.with_suffix(".out.jsonl")
steps, guidance = int(E("HY_STEPS", 30)), float(E("HY_GUIDANCE", 5.0))
octree, chunks, faces = int(E("HY_OCTREE", 384)), int(E("HY_CHUNKS", 200000)), int(E("HY_FACES", 100000))
done = {json.loads(l)["id"] for l in out_path.read_text().splitlines() if l.strip()} if out_path.exists() else set()
jobs = [json.loads(l) for l in jobs_path.read_text().splitlines() if l.strip()]
todo = [j for j in jobs if j["id"] not in done]
print(f"HY_VER={VER} {len(jobs)} jobs, {len(todo)} to do; steps={steps} g={guidance} octree={octree} faces={faces}", flush=True)
if not todo:
    sys.exit(0)
if VER == "21":
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline, export_to_trimesh
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1",
                                                            use_safetensors=False, device="cuda")
elif VER == "mv":
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv",
                                                            use_safetensors=True, device="cuda")
else:
    raise SystemExit(f"HY_VER must be mv or 21, not {VER}")
reduce, floaters, degenerate = FaceReducer(), FloaterRemover(), DegenerateFaceRemover()
ext = lambda m: [round(float(x), 5) for x in (m.vertices.max(0) - m.vertices.min(0))]

for j in todo:
    t0 = time.time()
    if "views" in j:
        assert VER == "mv", "multi-view jobs need HY_VER=mv"
        image = {k: Image.open(p).convert("RGBA") for k, p in j["views"].items()}
    else:
        image = Image.open(j["image"]).convert("RGBA")
        if VER == "mv":
            image = {"front": image}
    out = pipe(image=image, num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.Generator().manual_seed(int(j["seed"])), octree_resolution=octree,
               num_chunks=chunks, output_type="mesh", enable_pbar=False)
    mesh = export_to_trimesh(out)[0]
    if mesh is None:
        rec = {"id": j["id"], "error": "no surface"}
    else:
        mesh = degenerate(floaters(mesh))
        mesh = reduce(mesh, max_facenum=faces)
        mesh, floor = remove_floor(mesh)
        rec = {"id": j["id"], "ext": ext(mesh), "faces": int(len(mesh.faces)), "floor_removed": bool(floor),
               "sec": round(time.time() - t0, 1)}
        Path(j["save"]).parent.mkdir(parents=True, exist_ok=True)
        mesh.export(j["save"])
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
    torch.cuda.empty_cache()
