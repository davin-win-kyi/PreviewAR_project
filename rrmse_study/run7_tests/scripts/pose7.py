"""Camera angle of each usable listing photo (and the current input, "C") relative to the product's run 6
Hunyuan3D-2.1 mesh, by fitting the mesh outline to the photo's cutout (run 5's pose search: orthographic
camera, elevation 0-50, every azimuth). No dimensions are used.
usage (Hunyuan env): python pose7.py  -> r7/results/pose7.json {name: {key: [iou, elev, azim]}}"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
R7 = Path(__file__).resolve().parents[1]
sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5")
import fidelity as fid
MESH = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/meshes/v21f")
sets = json.load(open(R7 / "results/photosets.json"))
prep = json.load(open(R7 / "results/prep7.json"))
out_p = R7 / "results/pose7.json"
out = json.loads(out_p.read_text()) if out_p.exists() else {}


def candidate(r):
    """Whole product, recognised as its category, not a repeat; how much was dropped as labels is judged
    later by the outline fit (a drawing's labels can be a fifth of the cutout)."""
    return bool(r.get("png") and not r.get("touches_edge") and r.get("mask_frac", 0) >= 0.03
                and r.get("class_score", 0) >= 0.3 and r.get("dup_of") is None)


def mask_of(png):
    a = np.asarray(Image.open(png).convert("RGBA").resize((512, 512), Image.LANCZOS))[..., 3]
    return a > 127


for n, v in sets.items():
    keys = [("C", v["current"])] + [(str(r["k"]), r["png"]) for r in prep.get(n, []) if candidate(r)]
    have = out.get(n, {})
    todo = [(k, p) for k, p in keys if k not in have]
    if not todo:
        continue
    m, _ = fid.load_glb(str(MESH / f"{n.replace('#', '-')}_6007071.glb"))
    sc = fid.Scorer(res=512); sc.set(m, None)
    for k, p in todo:
        fit, (e, a) = fid.pose_search(sc, mask_of(p))
        have[k] = [round(float(fit), 4), float(e), float(a)]
    out[n] = have
    out_p.write_text(json.dumps(out, indent=0))
    print(n, {k: have[k] for k, _ in keys}, flush=True)
    del sc
