"""Run stage 3 (benchmarking_rrmse.evaluate, Blender bounding boxes) on one test arm's meshes.
    python stage3_arm.py <variant> <seed>   -> rrmse_study/run6_tests/results/stage3_<variant>_s<seed>.json"""
import json, sys, os
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from benchmarking_rrmse import evaluate
variant, seed = sys.argv[1], int(sys.argv[2])
T = ROOT / "rrmse_study/run6_tests"
items = json.load(open(ROOT / "rrmse_study/run5/meshes.json"))["meshes"]
for it in items:
    it["path"] = str(T / "meshes" / variant / f"{it['name'].replace('#', '-')}_{seed}.glb"); it["seed"] = seed
meta = T / "results" / f"meshes_{variant}_s{seed}.json"
json.dump({"meshes": items}, open(meta, "w"), indent=1)
r = evaluate(metadata_path=meta, index_out_path=T / "results" / f"stage3_{variant}_s{seed}.json",
             bbox_script=(ROOT / "utils/blender_bbox.py").resolve(), debug_print_parsed_dims=False)
print(variant, seed, json.dumps(r["summary"] if "summary" in r else {k: r[k] for k in list(r)[:3]}))
