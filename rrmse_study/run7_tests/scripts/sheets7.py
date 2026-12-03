"""Contact sheets per category: current input (C) then each listing photo (1..n)."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
R7 = Path(__file__).resolve().parents[1]
sets = json.load(open(R7 / "results/photosets.json"))
cats = sys.argv[1:] or sorted({n.split("#")[0] for n in sets})
T = 230
(R7 / "sheets").mkdir(exist_ok=True)
def tile(p):
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB"); im.thumbnail((T - 6, T - 6)); return im
for c in cats:
    names = sorted(n for n in sets if n.startswith(c + "#"))
    W = 90 + T * (1 + max(len(sets[n]["photos"]) for n in names))
    sh = Image.new("RGB", (W, T * len(names)), "white"); d = ImageDraw.Draw(sh)
    for i, n in enumerate(names):
        y = i * T; d.text((4, y + 6), n, fill="black")
        for j, p in enumerate([sets[n]["current"]] + sets[n]["photos"]):
            try: im = tile(p)
            except Exception: continue
            x = 90 + j * T; sh.paste(im, (x, y)); d.rectangle([x, y, x + 18, y + 14], fill="white")
            d.text((x + 3, y + 2), "C" if j == 0 else str(j), fill="red")
    sh.save(R7 / "sheets" / f"{c}.jpg", quality=82)
print("ok")
