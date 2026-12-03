"""Score textured meshes against the product photo from the photo's camera angle.

usage: score_tex.py tex_dir variants(comma) out.jsonl
For each product, the camera angle is fitted once (on the first variant's mesh; all variants share the
geometry) and reused, so the variants are compared from exactly the same view.
Also renders a strip per product: photo | each variant, from that angle and from a second angle.
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fidelity as fid

tex_dir = Path(sys.argv[1]); variants = sys.argv[2].split(","); out = Path(sys.argv[3])
RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
done = {(json.loads(l)["product"], json.loads(l)["variant"]) for l in open(out)} if out.exists() else set()
strips = tex_dir / "strips"; strips.mkdir(exist_ok=True)
products = sorted({p.stem for p in (tex_dir / variants[0]).glob("*.glb")})
for slug in products:
    name = slug.replace("-", "#", 1)
    ref_png = RS / "run4_prepared/hunyuan_ready" / f"{name}.png"
    first = tex_dir / variants[0] / f"{slug}.glb"
    m, tex = fid.load_glb(first)
    sc = fid.Scorer(); sc.set(m, None)
    ref = np.asarray(Image.open(ref_png).convert("RGBA").resize((512, 512), Image.LANCZOS)).astype(np.float32) / 255
    fit, pose = fid.pose_search(sc, ref[..., 3] > 0.5)
    del sc
    tiles_a, tiles_b = [ref[..., :3] * ref[..., 3:] + (1 - ref[..., 3:])], [np.ones((512, 512, 3), np.float32)]
    for v in variants:
        glb = tex_dir / v / f"{slug}.glb"
        if not glb.exists():
            continue
        if (slug, v) not in done:
            r = fid.score(str(glb), str(ref_png), pose=pose)
            r.update(product=slug, variant=v, pose_iou=round(fit, 4))
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)
        mm, tt = fid.load_glb(glb)
        s2 = fid.Scorer(); s2.set(mm, tt)
        a = fid.align(s2.rgba(pose[0], pose[1], 1024), ref[..., 3] > 0.5)
        tiles_a.append(cv2.resize(a, (512, 512))[..., :3] if a.shape[0] != 512 else a[..., :3])
        b = s2.rgba(20, (pose[1] + 180) % 360, 1024)  # the far side, which the photo doesn't show
        # texture detail there: mean gradient magnitude inside the object (higher = sharper)
        g = cv2.cvtColor((b[..., :3] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gm = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        inner = cv2.erode((b[..., 3] > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        sharp = float(gm[inner].mean()) if inner.any() else 0.0
        with open(out.with_name("tex_sharp.jsonl"), "a") as f:
            f.write(json.dumps({"product": slug, "variant": v, "far_side_gradient": round(sharp, 3)}) + "\n")
        tiles_b.append(cv2.resize(b, (512, 512), interpolation=cv2.INTER_AREA)[..., :3])
    strip = np.concatenate([np.concatenate(tiles_a, 1), np.concatenate(tiles_b, 1)], 0)
    Image.fromarray((strip * 255).clip(0, 255).astype(np.uint8)).save(strips / f"{slug}.jpg", quality=90)
