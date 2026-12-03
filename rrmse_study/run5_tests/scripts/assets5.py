"""Images, mesh files and tables for the run 5 page -> page/assets/ and page/assets/assets.json.
Run with the Hunyuan env (uses Hunyuan's MeshRender for the shaded renders)."""
import json, shutil, subprocess, statistics as st, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, NAMES, rel, rrmse

R5 = Path(__file__).resolve().parent
RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
P = R5 / "page"; AS = P / "assets"; AS.mkdir(parents=True, exist_ok=True)
out = {}


def jpg(src, dst, size=720, bg=(255, 255, 255)):
    im = Image.open(src)
    if im.mode in ("RGBA", "LA"):
        b = Image.new("RGBA", im.size, bg + (255,)); b.alpha_composite(im.convert("RGBA")); im = b
    im = im.convert("RGB"); im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True); im.save(dst, quality=86, optimize=True)
    return str(dst.relative_to(P))


def side_by_side(paths, dst, h=520, gap=12, bg=(255, 255, 255)):
    ims = []
    for p in paths:
        im = Image.open(p)
        if im.mode in ("RGBA", "LA"):
            b = Image.new("RGBA", im.size, bg + (255,)); b.alpha_composite(im.convert("RGBA")); im = b
        im = im.convert("RGB")
        ys, xs = np.nonzero(np.asarray(im).astype(int).sum(2) < 3 * 250)
        if len(xs):
            pad = 20
            im = im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.size[0], xs.max() + pad), min(im.size[1], ys.max() + pad)))
        im = im.resize((round(im.size[0] * h / im.size[1]), h), Image.LANCZOS); ims.append(im)
    W = sum(i.size[0] for i in ims) + gap * (len(ims) - 1)
    s = Image.new("RGB", (W, h), bg); x = 0
    for i in ims:
        s.paste(i, (x, 0)); x += i.size[0] + gap
    dst.parent.mkdir(parents=True, exist_ok=True); s.save(dst, quality=86, optimize=True)
    return str(dst.relative_to(P))


def shaded_render(glb, pose_from_png, dst, res=768):
    import fidelity as fid, torch
    m, _ = fid.load_glb(glb); sc = fid.Scorer(res); sc.set(m, None)
    ref = np.asarray(Image.open(pose_from_png).convert("RGBA").resize((512, 512))).astype(np.float32) / 255
    _, (e, a) = fid.pose_search(sc, ref[..., 3] > 0.5)
    r = sc.r
    pos_camera, pos_clip = r.get_pos_from_mvp(e, a, None, None)
    rast, _ = r.raster_rasterize(pos_clip, r.pos_idx, resolution=[res, res])
    pc = pos_camera[:, :3] / pos_camera[:, 3:4]
    tri = pc[r.pos_idx.long()]
    fn = torch.nn.functional.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    f = rast[0, ..., -1].long() - 1; vis = f >= 0
    n = torch.zeros(res, res, 3, device=fn.device); n[vis] = fn[f[vis]]
    light = torch.nn.functional.normalize(torch.tensor([0.4, 0.6, 1.0], device=fn.device), dim=0)
    shade = (n @ light).abs().clamp(0, 1) * 0.75 + 0.2
    img = torch.where(vis[..., None], shade[..., None].expand(-1, -1, 3) * torch.tensor([0.86, 0.88, 0.92], device=fn.device), torch.ones(res, res, 3, device=fn.device))
    Image.fromarray((img.cpu().numpy() * 255).astype(np.uint8)).save(dst)
    return dst


# ---------------- input pairs
ap = json.load(open(R5 / "april_prep/prep.json"))
pairs = []
c5 = side_by_side([ap["couch#5"][0]["src"], "/home/davin123/PreviewAR_project/cache/outputs_preprocessing/impainted_images/couch#5.png"], AS / "input/couch5.jpg")
pairs.append({"img": c5, "alt": "couch#5: IKEA's listing photo next to run 3's Gemini image",
              "cap": "<b>couch#5.</b> Left: IKEA's listing photo, a clean white-background shot. Right: run 3's Gemini redraw of it, about 19% wider for its height."})
tmp = R5 / "tmp_renders"; tmp.mkdir(exist_ok=True)
b3d = R5 / "april_prep/bed-3/02_clean.png"
r1 = shaded_render(R5 / "meshes/photo/bed-3_2_22.glb", b3d, tmp / "bed3_diag_mesh.png")
r2 = shaded_render(RS / "experiments/meshes/prep/bed-3_11.glb", RS / "run4_prepared/hunyuan_ready/bed#3.png", tmp / "bed3_gem_mesh.png")
b3 = side_by_side([b3d, r1, "/home/davin123/PreviewAR_project/cache/outputs_preprocessing/impainted_images/bed#3.png", r2], AS / "input/bed3.jpg", h=420)
pairs.append({"img": b3, "alt": "bed#3: the listing's drawing and its mesh, then run 3's Gemini image and its mesh",
              "cap": "<b>bed#3.</b> From left: the listing's measured drawing with its labels cut away; Hunyuan3D-2's mesh from it (0.1–1.7%); "
                     "run 3's Gemini image, redrawn from a photo of the made bed; its mesh (12–14%), nearly square in plan."})
out["input_pairs"] = pairs

# ---------------- multi-view images
mvimg = []
for v, cap in (("front", "Front"), ("left", "Side"), ("back", "Back")):
    p = R5 / f"mv/renders/bed_mv{v}_135.png"
    if p.exists():
        mvimg.append({"src": jpg(p, AS / f"mv/bed_{v}.jpg", 360, (233, 237, 241)), "cap": cap})
out["mv_images"] = mvimg

# ---------------- geometry table and strips
gs = R5 / "runs/geo_scores.jsonl"
if gs.exists():
    rows = [json.loads(l) for l in open(gs)]
    VAR = [("o256f40", "Octree 256, 40k faces (the app)"), ("o384f40", "Octree 384, 40k faces"), ("o384full", "Octree 384, 200k faces"),
           ("o512f40", "Octree 512, 40k faces"), ("o512full", "Octree 512, 200k faces")]
    have = {}
    for r in rows:
        have.setdefault(r["key"].split("|")[0], set()).add(r["key"].split("|")[1])
    common = sorted(n for n, vs in have.items() if all(v in vs for v, _ in VAR))
    table = []
    for v, label in VAR:
        rs = [r for r in rows if r["key"].endswith("|" + v) and r["key"].split("|")[0] in common]
        if rs:
            table.append([label, f"{st.mean(r['iou']):.3f}" if False else f"{st.mean(r['iou'] for r in rs):.3f}", f"{st.mean(r['bf'] for r in rs):.3f}",
                          f"{st.mean(r['faces'] for r in rs):,.0f}", f"{st.mean(r['mb'] for r in rs):.1f}", str(len(rs))])
    strips = []
    for f in sorted((R5 / "geo_strips").glob("*.jpg"), key=lambda f: (f.stem != "chair-3", f.stem)):
        name = f.stem.replace("-", "#", 1)
        if name not in common:
            continue
        im = Image.open(f); h = im.size[1]; k = im.size[0] // h
        # zoom on the middle of each panel, where surface detail shows
        tiles = [im.crop((i * h + h // 4, h // 5, i * h + 3 * h // 4, h // 5 + h // 2)) for i in range(k)]
        z = Image.new("RGB", (sum(t.size[0] for t in tiles) + 8 * (k - 1), tiles[0].size[1]), "white"); x = 0
        for t in tiles:
            z.paste(t, (x, 0)); x += t.size[0] + 8
        zp = R5 / "tmp_renders" / f"geo_zoom_{f.stem}.jpg"; z.save(zp, quality=90)
        strips.append({"name": name, "src": jpg(zp, AS / f"geo/{f.stem}.jpg", 2400), "alt": f"Close-up of {name}'s shaded mesh at each setting"})
    out["geo_table"] = {"head": ["Setting", "Outline IoU", "Edge F-score", "Faces", "GLB MB", "Products"], "rows": table, "strips": strips, "common": common,
                        "labels": [l for v, l in VAR if any(r["key"].endswith("|" + v) for r in rows)]}

# ---------------- texture table and strips
ts = R5 / "runs/tex_scores.jsonl"
if ts.exists():
    rows = [json.loads(l) for l in open(ts)]
    sharp = [json.loads(l) for l in open(R5 / "runs/tex_sharp.jsonl")] if (R5 / "runs/tex_sharp.jsonl").exists() else []
    VAR = [("T0", "The app (turbo paint model, views stretched to 2048 px)"), ("T1", "Full paint model"), ("T2", "Views upscaled 4x"),
           ("T3", "Photo baked in"), ("T4", "Upscaled + photo baked in, 4096 px texture"), ("T5", "As T4, photo not delit")]
    table = []
    for v, label in VAR:
        rs = [r for r in rows if r["variant"] == v]
        if rs:
            sh = [s["far_side_gradient"] for s in sharp if s["variant"] == v]
            table.append([f"{v}: {label}", f"{st.mean(r['psnr'] for r in rs):.2f}", f"{st.mean(r['ssim'] for r in rs):.3f}", f"{st.mean(r['lpips'] for r in rs):.3f}",
                          f"{st.mean(sh):.1f}" if sh else "–", str(len(rs))])
    strips = []
    first = ["cabinet-1", "wardrobe-4", "shelf-1", "couch-5", "desk-2"]
    for f in sorted((R5 / "tex/strips").glob("*.jpg"), key=lambda f: (first.index(f.stem) if f.stem in first else 99, f.stem)):
        strips.append({"name": f.stem.replace("-", "#", 1), "src": jpg(f, AS / f"tex/{f.name}", 3000), "alt": f"Textured meshes of {f.stem} for each variant"})
    present = [v for v, _ in VAR if any(r["variant"] == v for r in rows)]
    out["tex_table"] = {"head": ["Texture", "PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓", "Far-side detail ↑", "Products"], "rows": table, "strips": strips,
                        "labels": ["Photo"] + [{"T0": "T0 app", "T1": "T1 full model", "T2": "T2 upscaled", "T3": "T3 photo", "T4": "T4 upscaled + photo", "T5": "T5 photo, own colours"}[v] for v in present]}

# ---------------- run 5 vs run 4: meshes for the viewer, input images, per-product numbers
se5 = RS / "run5/scale_eval.json"
if se5.exists():
    import os
    s4 = json.load(open(RS / "run4_prepared/scale_eval.json"))["items"]
    s5 = json.load(open(se5))["items"]
    idx5 = {r["name"]: r for r in json.load(open(RS / "run5/impainted_images.json"))["impainted_images"]}
    mesh_dir = AS / "mesh"; mesh_dir.mkdir(exist_ok=True)
    g4 = [s4[n]["path_to_glb"] for n in NAMES if n in s4 and n in s5]
    g5 = [s5[n]["path_to_glb"] for n in NAMES if n in s4 and n in s5]
    env = dict(os.environ, TEX=os.environ.get("TEX5", "1024"))
    py = "/home/davin123/anaconda3/envs/Hunyuan/bin/python"
    if not all((mesh_dir / (Path(g).stem.split("__")[-1].replace("#", "-") + "-run4.json")).exists() for g in g4):
        subprocess.run([py, str(R5 / "glb2web5.py"), str(mesh_dir), "run4", *g4], check=True, env=dict(os.environ, TEX="1024"))
    if not all((mesh_dir / (Path(g).stem.split("__")[-1].replace("#", "-") + "-run5.json")).exists() for g in g5):
        subprocess.run([py, str(R5 / "glb2web5.py"), str(mesh_dir), "run5", *g5], check=True, env=env)
    items, table = [], []
    for n in NAMES:
        if n not in s4 or n not in s5:
            continue
        slug = n.replace("#", "-")
        src = idx5[n]["run5_input"]
        photo = jpg(idx5[n]["hunyuan_ready_image_path"], AS / f"input5/{slug}.jpg", 520)
        note = ("Listing photo (clean product shot, so no Gemini redraw)" if src["source"] == "listing photo"
                else "Run 3's Gemini image, as in run 4")
        a = s4[n]; b = s5[n]
        items.append({"name": n, "slug": slug, "listing": idx5[n]["standardized_dimensions"],
                      "truth_rel": list(a["actual_relative"].values()), "photo": photo, "input_note": note,
                      "input_short": "listing photo" if src["source"] == "listing photo" else "Gemini image",
                      "a": {"rrmse": a["metrics"]["relative_rmse_percent"], "rel": list(a["glb_relative"].values()), "mesh": f"assets/mesh/{slug}-run4.json"},
                      "b": {"rrmse": b["metrics"]["relative_rmse_percent"], "rel": list(b["glb_relative"].values()), "mesh": f"assets/mesh/{slug}-run5.json"}})
    out["run5"] = {"label_a": "Run 4", "label_b": "Run 5", "items": items, "start": "bed-3"}
dc = R5 / "data_checks.json"
if dc.exists():
    out["data_checks"] = json.load(open(dc))

json.dump(out, open(AS / "assets.json", "w"), indent=1)
print("assets:", list(out))
