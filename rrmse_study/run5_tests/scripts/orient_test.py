import sys, numpy as np
from PIL import Image
sys.path.insert(0, '.')
import fidelity as fid
m, tex = fid.load_glb("/home/davin123/PreviewAR_project/rrmse_study/run4_prepared/glbs/bed__bed#1.glb")
sc = fid.Scorer(); sc.set(m, tex)
tiles = []
for e in (-20, 0, 20, 40):
    row = [sc.rgba(e, a, 256)[..., :3] for a in (0, 45, 90, 321)]
    tiles.append(np.concatenate(row, 1))
Image.fromarray((np.concatenate(tiles, 0) * 255).astype(np.uint8)).save("orient_test.png")
print("rows: elev -20,0,20,40; cols: azim 0,45,90,321")
