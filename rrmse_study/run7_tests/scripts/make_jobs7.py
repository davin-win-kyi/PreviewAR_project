"""Shape jobs for one run 7 arm: jobs/<variant>_s<seed>.jsonl, one job per product whose chosen image
differs from the current input (the others reuse run 6's Hunyuan3D-2.1 meshes, same image and seed).
usage: make_jobs7.py <variant> <select json> <seed> [kind]   (kind: only picks of that kind, e.g. drawing)"""
import json, sys
from pathlib import Path
R7 = Path(__file__).resolve().parents[1]
T = Path("/home/davin123/PreviewAR_project/rrmse_study/run7_tests")
variant, sel_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
only = sys.argv[4] if len(sys.argv) > 4 else None
sel = json.load(open(sel_path))
p = R7 / "jobs" / f"{variant}_s{seed}.jsonl"
n_jobs = 0
with open(p, "w") as f:
    for n, o in sel.items():
        if o["pick"] == "C" or (only and o.get("kind") != only): continue
        img = o["cands"][o["pick"]]["png"]
        f.write(json.dumps({"id": f"{n}|{variant}|{seed}", "image": img, "seed": seed,
                            "save": str(T / "meshes" / variant / f"{n.replace('#', '-')}_{seed}.glb")}) + "\n"); n_jobs += 1
print(p, n_jobs)
