"""Apply the floor clean-up to every saved mesh of one arm: writes meshes/<variant>f/<slug>_<seed>.glb
(unchanged copies where no floor is found) and jobs/<variant>f_s<seed>.out.jsonl in shape6's format."""
import json, sys, shutil
from pathlib import Path
import trimesh
from ground import remove_floor
from common import NAMES
variant, seed = sys.argv[1], int(sys.argv[2])
M = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/meshes")
out = Path(f"jobs/{variant}f_s{seed}.out.jsonl"); recs = []
for n in NAMES:
    slug = n.replace("#", "-"); src = M / variant / f"{slug}_{seed}.glb"; dst = M / f"{variant}f" / f"{slug}_{seed}.glb"
    if not src.exists(): continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.load(src, force="mesh"); m = trimesh.Trimesh(m.vertices, m.faces, process=True)
    m2, info = remove_floor(m)
    if info["removed"]: m2.export(dst)
    else: shutil.copy(src, dst)
    recs.append({"id": f"{n}|{variant}f|{seed}", "ext": [round(float(x), 5) for x in m2.extents], "floor": info})
    if info["removed"]: print(n, info, flush=True)
out.write_text("".join(json.dumps(r) + "\n" for r in recs))
print(f"{variant} s{seed}: {sum(r['floor']['removed'] for r in recs)} floors removed out of {len(recs)}")
