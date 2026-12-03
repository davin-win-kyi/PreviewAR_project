"""Review sheet: for each product with candidates, every fitted candidate with its fit IoU, elevation,
off-axis angle and depth score; the pick framed in green, rejected ones (fit too poor) greyed.
usage: picksheet.py SELECT_JSON OUT.jpg [NAME ...]"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance
sel = json.load(open(sys.argv[1])); out = sys.argv[2]
names = sys.argv[3:] or [n for n, o in sel.items() if len(o["cands"]) > 1]
T = 190
rows = [(n, sel[n]) for n in names]
W = 100 + T * max(len(o["cands"]) for _, o in rows)
sh = Image.new("RGB", (W, (T + 34) * len(rows)), (240, 240, 240)); d = ImageDraw.Draw(sh)
for i, (n, o) in enumerate(rows):
    y = i * (T + 34); d.text((4, y + 6), n, fill="black"); d.text((4, y + 20), o["pick"], fill="green")
    keys = ["C"] + sorted([k for k in o["cands"] if k != "C"], key=int)
    for j, k in enumerate(keys):
        c = o["cands"][k]; x = 100 + j * T
        im = Image.open(c["png"]).convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
        im = bg.convert("RGB"); im.thumbnail((T - 8, T - 8))
        if not c["ok"]: im = ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(0.1)).enhance(0.6)
        sh.paste(im, (x + 4, y + 4))
        if k == o["pick"]: d.rectangle([x + 1, y + 1, x + T - 2, y + T - 2], outline=(0, 170, 0), width=4)
        d.text((x + 4, y + T + 2), f"{k}  S {c['S']:.2f}  iou {c['iou']:.2f}", fill="black")
        d.text((x + 4, y + T + 16), f"elev {c['elev']:.0f}  off {c['off']:.0f}", fill="black")
sh.save(out, quality=85)
