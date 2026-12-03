"""Stage 3 (benchmarking_rrmse.evaluate, Blender bounding boxes) on one second-view arm, all 50 products.
Products the arm has no mesh for use run 7's (run7_tests/meshes/bedsf, the same meshes as the run 7 pipeline).
usage: stage3_8.py <arm> <seed>  -> rrmse_study/run8_tests/results/stage3_<arm>_s<seed>.json"""
import json, sys, os
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project"); os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from benchmarking_rrmse import evaluate
arm, seed = sys.argv[1], int(sys.argv[2])
T = ROOT / "rrmse_study/run8_tests"; R7 = ROOT / "rrmse_study/run7_tests/meshes/bedsf"
items = json.load(open(ROOT / "rrmse_study/run5/meshes.json"))["meshes"]
n_new = 0
for it in items:
    slug = it["name"].replace("#", "-")
    p = T / "meshes" / arm / f"{slug}_{seed}.glb"
    if p.exists():
        n_new += 1
    else:
        p = R7 / f"{slug}_{seed}.glb"
    it["path"] = str(p); it["seed"] = seed
(T / "results").mkdir(parents=True, exist_ok=True)
meta = T / "results" / f"meshes_{arm}_s{seed}.json"
json.dump({"meshes": items}, open(meta, "w"), indent=1)
r = evaluate(metadata_path=meta, index_out_path=T / "results" / f"stage3_{arm}_s{seed}.json",
             bbox_script=(ROOT / "utils/blender_bbox.py").resolve(), debug_print_parsed_dims=False)
print(arm, seed, n_new, "new meshes", json.dumps(r.get("summary", {})))
