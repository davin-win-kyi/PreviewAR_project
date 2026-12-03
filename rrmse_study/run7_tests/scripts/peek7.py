"""Preview: score the finished meshes of an arm (floor clean-up applied in memory) against run 6's 2.1 meshes."""
import json, sys
from pathlib import Path
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground import remove_floor2 as remove_floor
from common import TRUTH, rrmse, load_mesh
variant, seed = sys.argv[1], int(sys.argv[2])
T7 = Path("/home/davin123/PreviewAR_project/rrmse_study/run7_tests/meshes") / variant
R6 = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/meshes/v21f")
tot6 = tot7 = 0; n = 0
for p in sorted(T7.glob(f"*_{seed}.glb")):
    name = p.stem.rsplit("_", 1)[0].replace("-", "#")
    m = trimesh.load(p, force="mesh"); m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    m2, info = remove_floor(m)
    r7 = rrmse(list(m2.extents), TRUTH[name]); r6 = rrmse(list(load_mesh(str(R6 / p.name)).extents), TRUTH[name])
    tot6 += r6; tot7 += r7; n += 1
    print(f"{name:11s} run6 {r6:6.2f}  run7 {r7:6.2f}  {'(floor removed)' if info['removed'] else ''}")
print(f"{n} products: run 6 mean {tot6/n:.2f}, run 7 mean {tot7/n:.2f}; change in the 50-product mean {(tot7-tot6)/50:+.2f} points")
