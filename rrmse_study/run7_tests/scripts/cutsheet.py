"""Sheet of the candidate cutouts (current input first) for some products. usage: cutsheet.py OUT.jpg NAME [NAME ...]"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
R7 = Path(__file__).resolve().parents[1]
sets = json.load(open(R7 / "results/photosets.json")); prep = json.load(open(R7 / "results/prep7.json"))
def cand(r):
    return bool(r.get("png") and not r.get("touches_edge") and r.get("mask_frac", 0) >= 0.03 and r.get("class_score", 0) >= 0.3 and r.get("dup_of") is None)
T = 200; out, names = sys.argv[1], sys.argv[2:]
rows = [(n, [("C", sets[n]["current"])] + [(str(r["k"]), r["png"]) for r in prep.get(n, []) if cand(r)]) for n in names]
W = 90 + T * max(len(r) for _, r in rows)
sh = Image.new("RGB", (W, T * len(rows)), (235, 235, 235)); d = ImageDraw.Draw(sh)
for i, (n, items) in enumerate(rows):
    d.text((4, i * T + 6), n, fill="black")
    for j, (k, p) in enumerate(items):
        im = Image.open(p).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
        im = bg.convert("RGB"); im.thumbnail((T - 6, T - 6)); x = 90 + j * T
        sh.paste(im, (x, i * T)); d.text((x + 3, i * T + 2), k, fill="red")
sh.save(out, quality=85)
