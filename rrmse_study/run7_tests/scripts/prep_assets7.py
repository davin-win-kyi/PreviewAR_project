"""Run 7 page assets: depth-first pick images, depth-first test meshes (web JSON), figures.
usage (PreviewAR env): prep_assets7.py [meshes]"""
import json, subprocess, sys, shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
R7 = Path(__file__).resolve().parents[1]; A = R7 / "page/assets"
T = Path("/home/davin123/PreviewAR_project/rrmse_study")
PA = "/home/davin123/anaconda3/envs/PreviewAR/bin/python"
sel = json.load(open(R7 / "results/select7_d2.json"))
sets = json.load(open(R7 / "results/photosets.json"))


def on_white(p, size=480):
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im); im = bg
    im = im.convert("RGB"); im.thumbnail((size, size), Image.LANCZOS); return im


# 1. the depth-first pick for each changed product: the prepared input, and the listing photo/drawing as scraped
for n, o in sel.items():
    if o["pick"] == "C": continue
    slug = n.replace("#", "-"); c = o["cands"][o["pick"]]
    on_white(c["png"]).save(A / "pick" / f"{slug}.jpg", quality=86, optimize=True)
    on_white(c["src"], 520).save(A / "pick" / f"{slug}-src.jpg", quality=84, optimize=True)

# 2. figures
def row(paths, labels, out, h=300, gap=14, pad=8):
    ims = [on_white(p, 900) for p in paths]
    ims = [im.resize((round(im.size[0] * h / im.size[1]), h), Image.LANCZOS) for im in ims]
    W = sum(i.size[0] for i in ims) + gap * (len(ims) - 1) + 2 * pad
    canvas = Image.new("RGB", (W, h + 2 * pad), (255, 255, 255)); x = pad
    for im in ims:
        canvas.paste(im, (x, pad)); x += im.size[0] + gap
    canvas.save(out, quality=86, optimize=True)

W7 = R7
row([sets["bed#1"]["current"], T / "run7_tests/cutouts_strokes_erased/bed-1_03.png", sets["bed#4"]["current"], T / "run7_tests/cutouts_strokes_erased/bed-4_03.png"],
    None, A / "img/beds_redraw.jpg")
row([sets["table#1"]["current"], T / "run7_tests/cutouts_strokes_erased/table-1_04.png"], None, A / "img/table1.jpg")
row([W7 / "prep/table-1/04.png", W7 / "prep/desk-3/03.png", T / "run7_tests/cutouts_strokes_erased/table-1_04.png", T / "run7_tests/cutouts_strokes_erased/desk-3_03.png"], None, A / "img/strokes.jpg")
for f in ("fails.jpg", "odd1.jpg", "couch1_fixed.jpg", "bed4_check.jpg", "bed1_check.jpg"):
    if (W7 / f).exists():
        im = Image.open(W7 / f); im.thumbnail((1400, 1400)); im.save(A / "img" / f, quality=85, optimize=True)
for c in ("bed", "table"):
    im = Image.open(W7 / "sheets" / f"{c}.jpg"); im.thumbnail((1800, 1800)); im.save(A / "img" / f"sheet_{c}.jpg", quality=80, optimize=True)

# 3. depth-first test meshes (seed A, after the floor clean-up), shape only
if "meshes" in sys.argv:
    tmp = R7 / "web_tmp"; tmp.mkdir(exist_ok=True)
    srcs = [str((T / "run7_tests/meshes/d2f" / f"{n.replace('#', '-')}_6007071.glb").resolve()) for n, o in sel.items() if o["pick"] != "C"]
    subprocess.run([PA, str(R7 / "scripts/glb2web7.py"), str(tmp), "df"] + srcs, check=True)
    for f in tmp.glob("*-df.json"):
        shutil.move(str(f), A / "mesh" / f.name)
print("ok", len(list((A / "pick").glob("*.jpg"))), "pick images;", len(list((A / "mesh").glob("*.json"))), "meshes")
