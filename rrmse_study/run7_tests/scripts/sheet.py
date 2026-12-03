"""Contact sheet of each product's listing photos.  usage: sheet.py OUT.jpg DIR [DIR ...]"""
import sys, glob, os
from PIL import Image, ImageDraw
out, dirs = sys.argv[1], sys.argv[2:]
T = 220
rows = []
for d in dirs:
    ps = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.webp")))
    rows.append((d, ps))
W = 120 + T * max(len(p) for _, p in rows)
sheet = Image.new("RGB", (W, (T + 4) * len(rows)), "white")
dr = ImageDraw.Draw(sheet)
for i, (d, ps) in enumerate(rows):
    y = i * (T + 4)
    lab = d.rstrip("/").split("/")[-2] if d.rstrip("/").endswith("images") else d.rstrip("/").split("/")[-1]
    dr.text((4, y + 4), lab, fill="black")
    for j, p in enumerate(ps):
        try:
            im = Image.open(p).convert("RGB"); im.thumbnail((T - 4, T - 4))
        except Exception:
            continue
        x = 120 + j * T
        sheet.paste(im, (x, y)); dr.text((x + 2, y + 2), str(j + 1), fill="red")
sheet.save(out, quality=85)
