"""Camera angle of each run 5 input image relative to its (upright) run 5 mesh, by fitting the
mesh outline to the image's (same search as the fidelity scorer). -> pose5.json {name: [iou, elev, azim]}"""
import json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r5")
import fidelity as fid
from common import NAMES, RUN5_GLB, RUN5_IMG
out = {}
for n in NAMES:
    m, _ = fid.load_glb(RUN5_GLB[n])
    sc = fid.Scorer(res=512); sc.set(m, None)
    ref = np.asarray(Image.open(RUN5_IMG[n]).convert("RGBA").resize((512, 512), Image.LANCZOS))[..., 3] > 127
    fit, (e, a) = fid.pose_search(sc, ref)
    out[n] = [round(float(fit), 4), e, a]
    print(n, out[n], flush=True)
    del sc
json.dump(out, open("pose5.json", "w"), indent=0)
