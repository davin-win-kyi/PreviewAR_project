"""Floor clean-up (run 6's) on one run 7 arm, and assemble the full 50-mesh arm:
meshes/<variant>f/<slug>_<seed>.glb = the cleaned new mesh, or run 6's v21f mesh where the input didn't change.
usage: floor7.py <variant> <seed>"""
import json, sys, shutil
from pathlib import Path
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ground import remove_floor2 as remove_floor
from common import NAMES
variant, seed = sys.argv[1], int(sys.argv[2])
T = Path("/home/davin123/PreviewAR_project/rrmse_study/run7_tests/meshes")
R6 = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/meshes/v21f")
n_new = n_floor = 0
for n in NAMES:
    slug = n.replace("#", "-"); src = T / variant / f"{slug}_{seed}.glb"; dst = T / f"{variant}f" / f"{slug}_{seed}.glb"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        shutil.copy(R6 / f"{slug}_{seed}.glb", dst); continue
    n_new += 1
    m = trimesh.load(src, force="mesh"); m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    m2, info = remove_floor(m)
    if info["removed"]:
        m2.export(dst); n_floor += 1; print(n, "floor removed", info, flush=True)
    else:
        shutil.copy(src, dst)
print(f"{variant} s{seed}: {n_new} new meshes, {n_floor} floors removed")
