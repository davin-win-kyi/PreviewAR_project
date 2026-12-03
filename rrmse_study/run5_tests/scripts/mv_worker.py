"""Hunyuan3D-2mv (multi-view) on the camera-test furniture: does seeing the side as well as the front
fix the proportions? Writes one JSON line per (object, view set, seed) with the mesh extents.

usage: python mv_worker.py renders_dir out.jsonl
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
import torch
from PIL import Image
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FaceReducer
from hy3dgen.shapegen.pipelines import export_to_trimesh

R = Path(sys.argv[1]); out = Path(sys.argv[2])
done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
SETS = {"front+left+back": ("front", "left", "back"), "front+left": ("front", "left"), "front": ("front",)}
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mv", subfolder="hunyuan3d-dit-v2-mv",
                                                        use_safetensors=True, device="cuda")
reducer = FaceReducer()
for obj in ("bed", "wardrobe", "dresser", "bookcase", "table", "sofa"):
    views = {"front": R / f"{obj}_mvfront_135.png", "left": R / f"{obj}_mvleft_135.png",
             "back": R / f"{obj}_mvback_135.png", "right": R / f"{obj}_mvright_135.png"}
    for sname, keys in SETS.items():
        for seed in (11,):
            rid = f"{obj}|{sname}|{seed}"
            if rid in done:
                continue
            t0 = time.time()
            imgs = {k: Image.open(views[k]).convert("RGBA") for k in keys}
            o = pipe(image=imgs, num_inference_steps=30, guidance_scale=5.0, generator=torch.Generator().manual_seed(seed),
                     octree_resolution=256, num_chunks=20000, output_type="mesh", enable_pbar=False)
            mesh = reducer(export_to_trimesh(o)[0])
            v = mesh.vertices
            rec = {"id": rid, "ext": [round(float(x), 5) for x in (v.max(0) - v.min(0))], "sec": round(time.time() - t0, 1)}
            mesh.export(out.parent / f"{obj}_{sname.replace('+', '-')}_{seed}.glb")
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
