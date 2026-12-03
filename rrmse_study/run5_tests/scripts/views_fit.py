"""Camera angle of each listing photo relative to a generated mesh, by outline fitting.

usage: python views_fit.py pairs.jsonl out.jsonl
pairs.jsonl: {"id", "mesh": GLB, "image": prepared RGBA PNG}
out: {"id", "elev", "azim", "iou"} (azim 0 = the mesh's front, positive = camera to the right)
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as fid

pairs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
out = Path(sys.argv[2])
done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
sc = fid.Scorer(res=512)
cur = None
for p in pairs:
    if p["id"] in done:
        continue
    t0 = time.time()
    if p["mesh"] != cur:
        m, _ = fid.load_glb(p["mesh"]); sc.set(m, None); cur = p["mesh"]
    ref = np.asarray(Image.open(p["image"]).convert("RGBA").resize((512, 512), Image.LANCZOS))
    s, (e, a) = fid.pose_search(sc, ref[..., 3] > 127)
    rec = {"id": p["id"], "elev": e, "azim": a, "iou": round(s, 4), "sec": round(time.time() - t0, 1)}
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
