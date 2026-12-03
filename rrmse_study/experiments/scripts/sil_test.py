"""Does outline fit prefer the listing's proportions? Run 3 mesh vs the same mesh stretched to the listing."""
import json, sys
import numpy as np, cv2
from multiprocessing import Pool
from pathlib import Path
import sil

SP = Path(__file__).resolve().parent.parent
ROOT = Path("/home/davin123/PreviewAR_project")
ASSIGN = json.load(open(Path(__file__).parent / "assign.json"))

def fill_holes(m):
    m = m.astype(np.uint8)
    h, w = m.shape
    ff = m.copy(); mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    return (m | (1 - ff)).astype(bool)

def fit(V, F, T):
    return sil.best_fit(V, F, T)

def job(n):
    glb = next((ROOT / "backblaze_glbs/Run#3/glbs").glob(f"*__{n}.glb"))
    V, F = sil.load_mesh(glb)
    T = fill_holes(sil.target_mask(SP / "prep/ready_v2" / f"{n}.png"))
    sil_render = sil.render
    def rend(V, F, y, e, d, res=sil.RES, margin=4):
        return fill_holes(sil_render(V, F, y, e, d, res, margin))
    sil.render = rend
    ext = V.max(0) - V.min(0)
    a = ASSIGN[n]; tgt = np.array([a["W"], a["H"], a["D"]], float)
    k = (tgt / tgt.max()) / (ext / ext.max())
    Vt = V * k
    s0, p0 = fit(V, F, T)
    s1, p1 = fit(Vt, F, T)
    return n, float(s0), p0, float(s1), p1

if __name__ == "__main__":
    names = sorted(ASSIGN)
    with Pool(10) as pool:
        res = pool.map(job, names)
    out = {n: dict(iou_gen=s0, cam_gen=p0, iou_listing=s1, cam_listing=p1) for n, s0, p0, s1, p1 in res}
    json.dump(out, open("sil_test.json", "w"), indent=1)
