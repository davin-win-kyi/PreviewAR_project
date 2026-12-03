"""Small JPEGs for the page: what Hunyuan receives per variant, the camera-test renders, and runs 1-3 renders."""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/home/davin123/PreviewAR_project/hunyuan")
os.environ.setdefault("U2NET_HOME", "/home/davin123/snap/code/current/.local/share/.u2net")
from hy3dgen.shapegen.preprocessors import ImageProcessorV2
from hy3dgen.rembg import BackgroundRemover
RR = Path(__file__).resolve().parent; SP = RR.parent; A = RR / "page/assets"
C = Path("/home/davin123/PreviewAR_project/cache/outputs_preprocessing/impainted_images")

def hy_input(rgba):
    rgb, _ = ImageProcessorV2.recenter(rgba, border_ratio=0.15)
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_CUBIC)

# 1) what the shape model receives, cropped to a detail region
crops = {"wardrobe#4": (96, 96, 352, 352), "bed#3": (40, 120, 296, 376), "desk#2": (40, 140, 296, 396)}
rm = BackgroundRemover()
srcs = {"raw": None, "prep": SP / "prep/ready_v2"}
for v in ("up2x", "aa512", "sharp", "clahe", "tone", "bilateral", "soft"): srcs[v] = RR / "img" / v
for n, box in crops.items():
    for v, d in srcs.items():
        rgba = np.asarray(rm(Image.open(C / f"{n}.png").convert("RGB"))) if v == "raw" else np.asarray(Image.open(d / f"{n}.png").convert("RGBA"))
        im = Image.fromarray(hy_input(rgba)).crop(box).resize((256, 256), Image.NEAREST)
        im.save(A / "var" / f"{n.replace('#', '-')}-{v}.jpg", quality=90)
print("variant crops done")

# 2) camera-test renders on white
for p in sorted((RR / "persp/out").glob("*_*_*.png")):
    im = Image.open(p).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    im = bg.convert("RGB"); im.thumbnail((260, 260)); im.save(A / "cam" / (p.stem + ".jpg"), quality=86)
print("camera renders done")

# 3) runs 1-3 renders
for p in sorted((RR / "runs_cmp/out").glob("*.png")):
    im = Image.open(p).convert("RGB"); im.thumbnail((300, 300)); im.save(A / "runs" / (p.stem + ".jpg"), quality=86)
print("runs renders done")
