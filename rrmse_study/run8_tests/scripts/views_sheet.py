"""Contact sheet: run 7 input | Gemini front | Gemini left, one row per product.  usage: views_sheet.py GEM_DIR OUT.jpg name..."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = Path("/home/davin123/PreviewAR_project")
g, outp, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
idx = {r["name"]: r for r in json.load(open(ROOT / "rrmse_study/run7/impainted_images.json"))["impainted_images"]}
if names == ["all"]: names = list(idx)
S = 300
sheet = Image.new("RGB", (3 * S + 120, S * len(names)), "white"); d = ImageDraw.Draw(sheet)
for r, n in enumerate(names):
    slug = n.replace("#", "-")
    ims = [Image.open(idx[n]["hunyuan_ready_image_path"]).convert("RGBA")]
    for v in ("front", "left"):
        p = g / f"{slug}_{v}.png"
        ims.append(Image.open(p).convert("RGBA") if p.exists() else Image.new("RGBA", (S, S), (255, 200, 200, 255)))
    d.text((5, r * S + 5), n, fill="black")
    for k, im in enumerate(ims):
        im.thumbnail((S - 6, S - 6)); bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im)
        sheet.paste(bg.convert("RGB"), (120 + k * S + 3, r * S + 3))
sheet.save(outp, quality=85)
print(outp, sheet.size)
