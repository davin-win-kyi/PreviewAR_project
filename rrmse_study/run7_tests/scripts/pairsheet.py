"""Current input next to each candidate pick's prepared cutout.  usage: pairsheet.py OUT.jpg NAME:K [NAME:K ...]"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
R7 = Path(__file__).resolve().parents[1]
sets = json.load(open(R7 / "results/photosets.json"))
T = 260; out = sys.argv[1]; pairs = [a.split(":") for a in sys.argv[2:]]
cols = 4
sh = Image.new("RGB", (cols * (2 * T + 20), ((len(pairs) + cols - 1) // cols) * (T + 20)), (225, 225, 225)); d = ImageDraw.Draw(sh)
def tile(p):
    im = Image.open(p).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    im = bg.convert("RGB"); im.thumbnail((T - 6, T - 6)); return im
for i, (n, k) in enumerate(pairs):
    x = (i % cols) * (2 * T + 20); y = (i // cols) * (T + 20)
    slug = n.replace("#", "-")
    sh.paste(tile(sets[n]["current"]), (x, y + 16)); sh.paste(tile(R7 / "prep" / slug / f"{int(k):02d}.png"), (x + T, y + 16))
    d.text((x + 4, y + 2), f"{n}: current | photo {k}", fill="black")
sh.save(out, quality=85)
