#!/usr/bin/env python3
"""
Prepare an inpainted product image for Hunyuan3D-2.

Gemini's inpainted image shows the product on a (near-)white background, usually
filling the frame edge to edge. This module turns it into the input Hunyuan3D-2
expects:

1. Cut the product out. Pixels that differ from the background color are the
   candidate object ("keying"); this keeps thin and light-colored parts but also
   keeps soft floor shadows, and it misses surfaces lit to pure white. When a
   SAM 2 predictor is given, SAM 2 draws the object's outline instead, which drops
   the shadows and keeps the white surfaces. If rembg is installed, its u2net
   mask (the one Hunyuan3D-2 uses) serves as a check on SAM 2's outline.
2. Crop to the product and paste it in the middle of a square, transparent canvas,
   scaled uniformly so its longer side fills `1 - border_ratio` of the canvas. The
   product's proportions are unchanged.

The result is an RGBA PNG. Hunyuan3D-2 uses its alpha channel directly when the
app's "Remove Background" option is off, which stage 2 does for these images.

Run as a script to prepare images that stage 1 already produced:

    python -m Hunyuan_Prep.prepare_for_hunyuan
    python -m Hunyuan_Prep.prepare_for_hunyuan --image in.png --output out.png
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SIZE = 1024
# Hunyuan3D-2's shape model frames its input with the same margin, so it leaves
# these images as they are.
DEFAULT_BORDER_RATIO = 0.15

# Keying: a pixel is background-colored if no channel differs from the
# background color by more than KEY_TOLERANCE.
KEY_TOLERANCE = 10
# Background-colored regions enclosed by the object (gaps between shelves, the
# inside of a chair frame) are see-through if they are this close to the
# background color and cover at least HOLE_MIN_FRACTION of the image.
HOLE_TOLERANCE = 3
HOLE_MIN_FRACTION = 2e-4
# Pixels further than this from the background color are clearly part of the
# object rather than a soft shadow.
STRONG_TOLERANCE = 40

# SAM 2 can't separate an object that fills the whole frame, so the image is
# padded with background color by this fraction of its longer side first.
SAM_PAD_FRACTION = 0.25
# A SAM 2 mask is accepted if both hold:
# - At most SAM_MAX_FAR_SPILL of its area lies on background-colored pixels more
#   than NEAR_EDGE_FRACTION (of the image's longer side) away from the keyed
#   object. Nearer than that, background-colored pixels can be object surfaces lit
#   to pure white, such as the edge of a white tabletop.
# - It covers at least SAM_MIN_U2NET_RECALL of rembg's u2net mask, which leaves
#   out shadows. This catches SAM picking the floor or a single part. The check is
#   skipped when the u2net mask covers less than U2NET_MIN_SHARE of the keyed
#   area, because u2net then missed most of the object.
SAM_MAX_FAR_SPILL = 0.05
NEAR_EDGE_FRACTION = 0.02
SAM_MIN_U2NET_RECALL = 0.8
U2NET_MIN_SHARE = 0.2

# Cleanup: drop pieces smaller than SPECK_FRACTION of the largest piece, and
# fill enclosed holes smaller than PINHOLE_FRACTION of the image.
SPECK_FRACTION = 0.005
PINHOLE_FRACTION = 2e-4

# The object counts as touching an image edge if it comes within this many pixels.
EDGE_MARGIN_PX = 2


# ------------------------------------------------------------
# Cutout
# ------------------------------------------------------------

def estimate_background(rgb: np.ndarray, band: int = 4) -> np.ndarray:
    """Median color of the light, gray pixels along the image border."""
    border = np.concatenate([
        rgb[:band].reshape(-1, 3),
        rgb[-band:].reshape(-1, 3),
        rgb[:, :band].reshape(-1, 3),
        rgb[:, -band:].reshape(-1, 3),
    ]).astype(np.int16)
    brightness = border.mean(axis=1)
    chroma = border.max(axis=1) - border.min(axis=1)
    candidates = border[(brightness >= 200) & (chroma <= 16)]
    if len(candidates) < 0.1 * len(border):
        raise ValueError("No plain light background found along the image border.")
    return np.median(candidates, axis=0)


def key_foreground(rgb: np.ndarray, bg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (foreground, outer foreground, distance of each pixel from the
    background color).

    Outer foreground removes only the background-colored regions connected to the
    image border. Foreground also removes enclosed regions that look see-through,
    such as gaps between shelves; bright object surfaces can look the same, so
    with SAM 2 those are left to SAM to decide.
    """
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    diff = cv2.medianBlur(diff.clip(0, 255).astype(np.uint8), 3)

    near = (diff <= KEY_TOLERANCE).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]

    outer_bg = np.zeros(n, dtype=bool)
    outer_bg[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = True
    outer_bg[0] = False  # label 0 = pixels that aren't background-colored

    mean_diff = np.bincount(labels.ravel(), weights=diff.ravel(), minlength=n) / np.maximum(areas, 1)
    holes = (areas >= HOLE_MIN_FRACTION * diff.size) & (mean_diff <= HOLE_TOLERANCE)
    holes[0] = False

    return ~(outer_bg | holes)[labels], ~outer_bg[labels], diff


_U2NET_SESSION = None


def u2net_mask(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Object mask from rembg's u2net, the model Hunyuan3D-2 uses; None without rembg."""
    global _U2NET_SESSION
    try:
        from rembg import new_session, remove
    except ImportError:
        return None
    if _U2NET_SESSION is None:
        _U2NET_SESSION = new_session()
    alpha = remove(Image.fromarray(rgb), session=_U2NET_SESSION, only_mask=True)
    return np.asarray(alpha) >= 128


def interior_points(mask: np.ndarray, max_points: int = 3) -> Optional[np.ndarray]:
    """Up to `max_points` (x, y) points deep inside `mask`, spread apart."""
    if not mask.any():
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    radius = int(0.15 * max(mask.shape))
    points: List[List[int]] = []
    for _ in range(max_points):
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        if dist[y, x] < 3:
            break
        points.append([int(x), int(y)])
        cv2.circle(dist, (int(x), int(y)), radius, 0, -1)
    return np.array(points, dtype=np.float32) if points else None


def sam_cutout(
    predictor,
    rgb: np.ndarray,
    bg: np.ndarray,
    key_fg: np.ndarray,
    far_bg: np.ndarray,
    u2: Optional[np.ndarray],
    diff: np.ndarray,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Ask SAM 2 for the object's outline.

    Prompts SAM 2 with the keyed object's bounding box, taking its single and
    multiple outputs; only if none of those passes the checks above, it adds
    points inside the object. Returns the highest-scoring mask that passes, or
    (None, info) if none does.
    """
    H, W = key_fg.shape
    pad = int(round(SAM_PAD_FRACTION * max(H, W)))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT,
                                value=[int(v) for v in bg])
    ys, xs = np.nonzero(key_fg)
    box = np.array([[xs.min() + pad, ys.min() + pad, xs.max() + pad, ys.max() + pad]], dtype=np.float32)

    ref = (u2 & key_fg) if u2 is not None else None
    if ref is not None and ref.sum() < U2NET_MIN_SHARE * key_fg.sum():
        ref = None
    # Points go deep inside the u2net mask, which avoids shadows; without it,
    # inside the clearly colored pixels.
    points = interior_points(ref if ref is not None else key_fg & (diff > STRONG_TOLERANCE))

    prompts: List[Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]] = [("box", None, None)]
    if points is not None:
        prompts.append(("box+points", points + pad, np.ones(len(points), dtype=np.int32)))

    predictor.set_image(padded)
    tried = []
    for prompt_name, coords, labels in prompts:
        candidates = []
        for multi in (False, True):
            masks, scores, _ = predictor.predict(
                point_coords=coords, point_labels=labels, box=box, multimask_output=multi,
            )
            for i, (m, s) in enumerate(zip(masks, scores)):
                m = m[pad:pad + H, pad:pad + W] > 0
                area = int(m.sum())
                if area == 0:
                    continue
                candidates.append({
                    "prompt": f"{prompt_name} ({'multi ' + str(i) if multi else 'single'})",
                    "sam_score": float(s),
                    "far_spill": float((m & far_bg).sum() / area),
                    "u2net_recall": None if ref is None else float((m & ref).sum() / ref.sum()),
                    "mask": m,
                })
        tried += candidates
        for c in sorted(candidates, key=lambda c: -c["sam_score"]):
            if c["far_spill"] <= SAM_MAX_FAR_SPILL and (c["u2net_recall"] is None
                                                        or c["u2net_recall"] >= SAM_MIN_U2NET_RECALL):
                return c["mask"], _summary(c)

    best = min(tried, key=lambda c: c["far_spill"] - (c["u2net_recall"] or 0), default=None)
    return None, {"rejected": True, **(_summary(best) if best else {})}


def _summary(c: Dict[str, Any]) -> Dict[str, Any]:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in c.items() if k != "mask"}


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Drop tiny specks and fill pinholes."""
    m = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        areas = stats[:, cv2.CC_STAT_AREA].copy()
        areas[0] = 0
        keep = areas >= SPECK_FRACTION * areas.max()
        keep[0] = False
        m = keep[labels].astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < PINHOLE_FRACTION * m.size
    small[np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))] = False
    small[0] = False  # label 0 = object pixels
    return (m > 0) | small[labels]


# Product drawings: annotation strokes (dimension lines, arrows, label text) are
# at most this many pixels wide; the product's own parts are wider.
STROKE_WIDTH_PX = 5


def erase_thin_strokes(rgb: np.ndarray, width_px: int = STROKE_WIDTH_PX) -> Tuple[np.ndarray, float]:
    """
    Paint over a drawing's annotation strokes with the background color: the
    non-background pixels that an opening with a `width_px` disc removes and that
    lie more than 2 px from what survives it. Dimension lines and label text
    attached to the product go; its edges and thicker parts stay. Labels printed
    on the product itself (inside its outline) stay too. Returns (image, share of
    the non-background pixels erased).
    """
    bg = estimate_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    fg = (diff > KEY_TOLERANCE).astype(np.uint8)
    disc = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    core = cv2.morphologyEx(fg, cv2.MORPH_OPEN, disc(width_px))
    thin = (fg > 0) & (cv2.dilate(core, disc(5)) == 0)
    out = rgb.copy()
    out[thin] = np.round(bg).astype(np.uint8)
    return out, float(thin.sum() / max(int(fg.sum()), 1))


def largest_piece(mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """The mask's largest connected piece, and the share of the mask's area dropped."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    return labels == keep, float(1 - areas.max() / areas.sum())


def cut_out_object(
    rgb: np.ndarray,
    sam2_predictor=None,
    keep_largest_piece: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Returns (object mask, info).

    keep_largest_piece keeps only the mask's largest connected piece. Use it for
    product drawings and dimension diagrams: their labels, arrows and side panels
    come out of the cutout as separate pieces.
    """
    bg = estimate_background(rgb)
    key_fg, outer_fg, diff = key_foreground(rgb, bg)
    if key_fg.sum() < 0.001 * key_fg.size:
        raise ValueError("No object found: almost the whole image matches the background color.")

    info: Dict[str, Any] = {"background_rgb": [int(round(v)) for v in bg]}
    mask = key_fg
    info["mask_source"] = "key"
    if sam2_predictor is not None:
        # Background for certain: background-colored, away from the keyed object,
        # and outside u2net's mask. Nearer pixels may be object surfaces lit to
        # pure white, and u2net finds bright parts such as a lamp shade.
        u2 = u2net_mask(rgb)
        dist = cv2.distanceTransform((~outer_fg).astype(np.uint8), cv2.DIST_L2, 5)
        far_bg = ~outer_fg & (dist > NEAR_EDGE_FRACTION * max(rgb.shape[:2]))
        if u2 is not None:
            far_bg &= ~u2
        sam_mask, sam_info = sam_cutout(sam2_predictor, rgb, bg, key_fg, far_bg, u2, diff)
        info["sam"] = sam_info
        if sam_mask is not None:
            # Enclosed see-through-looking regions stay open, unless u2net marks
            # them as part of the object (the bright inside of a lamp shade).
            gaps = outer_fg & ~key_fg
            if u2 is not None:
                gaps &= ~u2
            mask = sam_mask & ~far_bg & ~gaps
            info["mask_source"] = "sam"

    mask = clean_mask(mask)
    if not mask.any():
        raise ValueError("Object mask is empty after cleanup.")
    if keep_largest_piece:
        mask, dropped = largest_piece(mask)
        info["dropped_pieces_share"] = round(dropped, 4)
    info["keyed_pixels_dropped"] = round(float((key_fg & ~mask).sum() / key_fg.sum()), 4)
    return mask, info


# ------------------------------------------------------------
# Framing
# ------------------------------------------------------------

def frame_on_square(
    rgb: np.ndarray,
    mask: np.ndarray,
    size: int = DEFAULT_SIZE,
    border_ratio: float = DEFAULT_BORDER_RATIO,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Crop to the object and center it, uniformly scaled, on a transparent square."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0

    rgba = np.dstack([rgb, mask.astype(np.uint8) * 255])
    rgba[~mask, :3] = 255  # transparent pixels are white, as in Hunyuan3D-2's own cutouts

    scale = size * (1 - border_ratio) / max(w, h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    obj = Image.fromarray(np.ascontiguousarray(rgba[y0:y1, x0:x1])).resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(obj, ((size - new_w) // 2, (size - new_h) // 2))

    touches = [side for side, hit in (
        ("left", x0 <= EDGE_MARGIN_PX - 1),
        ("top", y0 <= EDGE_MARGIN_PX - 1),
        ("right", x1 >= W - EDGE_MARGIN_PX + 1),
        ("bottom", y1 >= H - EDGE_MARGIN_PX + 1),
    ) if hit]

    return canvas, {
        "object_bbox_xyxy": [x0, y0, x1, y1],
        "object_aspect_wh": round(w / h, 4),
        "output_object_wh": [new_w, new_h],
        "output_aspect_wh": round(new_w / new_h, 4),
        "scale": round(scale, 4),
        "touches_edge": touches,
    }


def prepare_for_hunyuan(
    image_path: str | Path,
    out_path: str | Path,
    *,
    sam2_predictor=None,
    size: int = DEFAULT_SIZE,
    border_ratio: float = DEFAULT_BORDER_RATIO,
    drawing: bool = False,
) -> Dict[str, Any]:
    """
    Writes the prepared RGBA PNG to `out_path` and returns a summary:
    how the mask was made, where the object was, and its proportions before
    and after (equal up to rounding).

    drawing=True is for product drawings and dimension diagrams: annotation
    strokes are erased first (erase_thin_strokes) and only the cutout's largest
    piece is kept, which drops label text and side panels.
    """
    t0 = time.perf_counter()
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    drawing_info: Dict[str, Any] = {}
    if drawing:
        rgb, erased = erase_thin_strokes(rgb)
        drawing_info = {"drawing": True, "strokes_erased_share": round(erased, 4)}

    mask, cut_info = cut_out_object(rgb, sam2_predictor, keep_largest_piece=drawing)
    canvas, frame_info = frame_on_square(rgb, mask, size=size, border_ratio=border_ratio)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

    return {
        "status": "ok",
        **drawing_info,
        **cut_info,
        **frame_info,
        "output_size": size,
        "border_ratio": border_ratio,
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }


# ------------------------------------------------------------
# Is a listing photo already a clean product shot?
# ------------------------------------------------------------

# Text, dimension lines and other strong marks within this many object-margins
# of the product mean the photo is a diagram or an infographic.
MARK_BAND_MARGINS = 6
MARK_TOLERANCE = 60
MAX_MARKS_NEAR_OBJECT = 4
MIN_MAIN_PIECE_SHARE = 0.9


def check_clean_product_shot(
    image_path: str | Path,
    sam2_predictor=None,
    allow_drawing: bool = False,
) -> Dict[str, Any]:
    """
    Whether a photo can go to Hunyuan3D-2 as it is, without inpainting: a plain
    light background, the product fully inside the frame, one object, and no
    text or drawing near it. Returns {"clean": bool, "reasons": [...], ...}.

    With allow_drawing, a product drawing or dimension diagram also counts as
    clean: marks around the product don't count against it, "drawing" says
    whether there were any, and if there were, the rest of the check runs on the
    cutout that prepare_for_hunyuan(drawing=True) makes (annotation strokes
    erased, largest piece kept). Prepare such an image with drawing=True.
    """
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    try:
        mask, info = cut_out_object(rgb, sam2_predictor)
    except ValueError as e:
        return {"clean": False, "reasons": [str(e)]}
    H, W = mask.shape
    reasons = []

    bg = estimate_background(rgb)
    diff = np.abs(rgb.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    r = max(3, int(0.01 * max(H, W)))
    grow = lambda k: cv2.dilate(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    band = grow(MARK_BAND_MARGINS * r) & ~grow(r)
    n_marks, _, mstats, _ = cv2.connectedComponentsWithStats(((diff > MARK_TOLERANCE) & band).astype(np.uint8), connectivity=8)
    marks = int((mstats[1:, cv2.CC_STAT_AREA] >= 4).sum())
    drawing = marks > MAX_MARKS_NEAR_OBJECT
    if drawing and not allow_drawing:
        reasons.append(f"{marks} marks near the product (text or a diagram)")
    if drawing and allow_drawing:
        try:
            mask, info = cut_out_object(erase_thin_strokes(rgb)[0], sam2_predictor, keep_largest_piece=True)
        except ValueError as e:
            return {"clean": False, "reasons": [str(e)], "drawing": True, "marks_near_product": marks}

    ys, xs = np.nonzero(mask)
    touches = [side for side, hit in (
        ("left", xs.min() <= EDGE_MARGIN_PX - 1), ("top", ys.min() <= EDGE_MARGIN_PX - 1),
        ("right", xs.max() + 1 >= W - EDGE_MARGIN_PX + 1), ("bottom", ys.max() + 1 >= H - EDGE_MARGIN_PX + 1),
    ) if hit]
    if touches:
        reasons.append(f"product touches the image edge ({', '.join(touches)})")

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = np.sort(stats[1:, cv2.CC_STAT_AREA])[::-1]
    main_share = float(areas[0] / areas.sum()) if len(areas) else 0.0
    if main_share < MIN_MAIN_PIECE_SHARE:
        reasons.append("more than one object")

    out = {"clean": not reasons, "reasons": reasons, "touches_edge": touches,
           "main_piece_share": round(main_share, 4), "marks_near_product": marks,
           "mask_source": info.get("mask_source")}
    if allow_drawing:
        out["drawing"] = drawing
        out["dropped_pieces_share"] = info.get("dropped_pieces_share", 0.0)
    return out


# ------------------------------------------------------------
# Standalone use
# ------------------------------------------------------------

def load_sam2_predictor(checkpoint: str, model_config: str, device: Optional[str] = None):
    import torch
    from grounded_sam2.sam2.build_sam import build_sam2
    from grounded_sam2.sam2.sam2_image_predictor import SAM2ImagePredictor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SAM2ImagePredictor(build_sam2(model_config, checkpoint, device=device)), device


def resolve(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--index", default="outputs_preprocessing/impainted_images.json",
                    help="Stage 1 index to prepare images for; it is updated in place")
    ap.add_argument("--out-dir", default="outputs_preprocessing/hunyuan_ready",
                    help="Where to write prepared images (index mode)")
    ap.add_argument("--image", help="Prepare a single image instead of an index")
    ap.add_argument("--output", help="Output path for --image")
    ap.add_argument("--force", action="store_true", help="Redo images that are already prepared")
    ap.add_argument("--no-sam", action="store_true",
                    help="Use keying only (faster, but keeps soft floor shadows)")
    ap.add_argument("--sam2-checkpoint", default="grounded_sam2/checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--sam2-model-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--border-ratio", type=float, default=DEFAULT_BORDER_RATIO)
    args = ap.parse_args()

    predictor, ctx = None, nullcontext()
    if not args.no_sam:
        import torch
        predictor, device = load_sam2_predictor(str(resolve(args.sam2_checkpoint)), args.sam2_model_config)
        if device == "cuda":
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)  # as in stage 1

    def run(src: Path, dst: Path) -> Dict[str, Any]:
        with ctx:
            return prepare_for_hunyuan(src, dst, sam2_predictor=predictor,
                                       size=args.size, border_ratio=args.border_ratio)

    if args.image:
        if not args.output:
            ap.error("--image needs --output")
        print(json.dumps(run(resolve(args.image), resolve(args.output)), indent=2))
        return 0

    index_path = resolve(args.index)
    data = json.loads(index_path.read_text(encoding="utf-8"))
    records = data.get("impainted_images", [])
    out_dir = resolve(args.out_dir)

    for i, rec in enumerate(records, start=1):
        name = str(rec.get("name", "")).strip() or f"item{i}"
        src_raw = str(rec.get("impainted_image_path", "")).strip()
        if not src_raw or not resolve(src_raw).exists():
            print(f"[{i}/{len(records)}] [SKIP] {name}: no inpainted image")
            continue
        src = resolve(src_raw)
        existing = str(rec.get("hunyuan_ready_image_path", "")).strip()
        if existing and resolve(existing).exists() and not args.force:
            print(f"[{i}/{len(records)}] [SKIP] {name}: already prepared")
            continue

        dst = out_dir / f"{src.stem}.png"
        try:
            prep = run(src, dst)
            rec["hunyuan_ready_image_path"] = str(dst)
            rec["hunyuan_prep"] = prep
            note = f" (touches {', '.join(prep['touches_edge'])})" if prep["touches_edge"] else ""
            print(f"[{i}/{len(records)}] [OK] {name}: mask={prep['mask_source']} "
                  f"aspect {prep['object_aspect_wh']} -> {prep['output_aspect_wh']}{note}")
        except Exception as e:
            rec.pop("hunyuan_ready_image_path", None)
            rec["hunyuan_prep"] = {"status": "fail", "error": str(e)}
            print(f"[{i}/{len(records)}] [FAIL] {name}: {e}")

        index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    print(f"Updated {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
