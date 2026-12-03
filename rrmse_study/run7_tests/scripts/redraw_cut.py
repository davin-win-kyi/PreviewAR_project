"""Re-cut the drawing picks with thin-stroke removal: cutout mask -> morphological opening (k px) -> largest piece.
usage (PreviewAR env, repo root): redraw_cut.py K OUTDIR   -> OUTDIR/<slug>.png (+ sheet.jpg)"""
import json, sys
from contextlib import nullcontext
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image, ImageDraw
ROOT = Path("/home/davin123/PreviewAR_project"); sys.path.insert(0, str(ROOT))
from Hunyuan_Prep import prepare_for_hunyuan as hp
R7 = Path(__file__).resolve().parents[1]
K, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
sel = json.load(open(R7 / "results/select7_manual.json"))
pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml")
ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
tiles = []
for n, o in sel.items():
    if o.get("kind") != "drawing": continue
    src = o["cands"][o["pick"]]["src"]
    rgb = np.asarray(Image.open(src).convert("RGB"))
    with ctx:
        mask, info = hp.cut_out_object(rgb, pred)
    if K > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (K, K))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ker) > 0
    mask, dropped = hp.largest_piece(mask)
    canvas, frame = hp.frame_on_square(rgb, mask)
    p = out / f"{n.replace('#', '-')}.png"; canvas.save(p)
    print(n, "dropped", round(dropped, 3), "touches", frame["touches_edge"], flush=True)
    bg = Image.new("RGBA", canvas.size, (255, 255, 255, 255)); bg.alpha_composite(canvas)
    tiles.append((n, bg.convert("RGB").resize((330, 330))))
sh = Image.new("RGB", (330 * 6, 350 * ((len(tiles) + 5) // 6)), "white"); d = ImageDraw.Draw(sh)
for i, (n, t) in enumerate(tiles):
    x, y = (i % 6) * 330, (i // 6) * 350; sh.paste(t, (x, y + 18)); d.text((x + 4, y + 2), n, fill="black")
sh.save(out / "sheet.jpg", quality=88)
