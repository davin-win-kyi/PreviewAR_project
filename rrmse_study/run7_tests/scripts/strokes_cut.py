"""Re-cut the drawing picks after erasing thin strokes (dimension lines, arrows, label text) from the image:
foreground pixels (differing from the background colour) that an opening with a K px disc removes and that
lie more than 2 px from what survives it are painted with the background colour; then stage 1's cutout
and the largest piece.  usage (PreviewAR env, repo root): strokes_cut.py K OUTDIR"""
import json, sys
from contextlib import nullcontext
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image, ImageDraw
ROOT = Path("/home/davin123/PreviewAR_project"); sys.path.insert(0, str(ROOT))
from Hunyuan_Prep import prepare_for_hunyuan as hp
R7 = Path(__file__).resolve().parents[1]


def erase_thin_strokes(rgb, k):
    bg = hp.estimate_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    fg = (diff > hp.KEY_TOLERANCE).astype(np.uint8)
    core = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    thin = (fg > 0) & (near == 0)
    out = rgb.copy(); out[thin] = bg.astype(np.uint8)
    return out, float(thin.sum() / max(fg.sum(), 1))


if __name__ == "__main__":
    K, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    sel = json.load(open(R7 / "results/select7_manual.json"))
    pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml")
    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
    tiles = []
    for n, o in sel.items():
        if o.get("kind") != "drawing": continue
        rgb = np.asarray(Image.open(o["cands"][o["pick"]]["src"]).convert("RGB"))
        clean, erased = erase_thin_strokes(rgb, K)
        with ctx:
            mask, info = hp.cut_out_object(clean, pred, keep_largest_piece=True)
        canvas, frame = hp.frame_on_square(clean, mask)
        canvas.save(out / f"{n.replace('#', '-')}.png")
        print(n, "erased", round(erased, 3), "dropped", info.get("dropped_pieces_share"), "touches", frame["touches_edge"], flush=True)
        bg = Image.new("RGBA", canvas.size, (255, 255, 255, 255)); bg.alpha_composite(canvas)
        tiles.append((n, bg.convert("RGB").resize((330, 330))))
    sh = Image.new("RGB", (330 * 6, 350 * ((len(tiles) + 5) // 6)), "white"); d = ImageDraw.Draw(sh)
    for i, (n, t) in enumerate(tiles):
        x, y = (i % 6) * 330, (i // 6) * 350; sh.paste(t, (x, y + 18)); d.text((x + 4, y + 2), n, fill="black")
    sh.save(out / "sheet.jpg", quality=88)
