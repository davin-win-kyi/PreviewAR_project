"""rrmse_study/run7/impainted_images.json: run 5's stage 1 index with the run 7 inputs swapped in.
For a product whose chosen image changed: impainted_image_path = the listing photo or drawing,
hunyuan_ready_image_path = its prepared cutout (as stage 1 --depth-first-ranking makes it), and for a drawing,
paint_image_path = the previous input (Gemini's cleaned photo or the listing photo), which stage 1 would make
with add_paint_image. Other products keep run 5's record. All images are copied into rrmse_study/run7/.
usage: make_run7_index.py SELECT_JSON"""
import json, shutil, sys
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project"); OUT = ROOT / "rrmse_study/run7"
sel = json.load(open(sys.argv[1]))
recs = json.load(open(ROOT / "rrmse_study/run5/impainted_images.json"))["impainted_images"]
for d in ("impainted_images", "hunyuan_ready", "paint"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
out = []
for r in recs:
    n = r["name"]; o = sel[n]; r = dict(r)
    old_ready = r["hunyuan_ready_image_path"]
    if o["pick"] == "C":
        dst = OUT / "hunyuan_ready" / f"{n}.png"; shutil.copy(old_ready, dst)
        r["hunyuan_ready_image_path"] = str(dst)
        r["run7_input"] = {"source": "unchanged from run 5", "why": o["reason"]}
    else:
        c = o["cands"][o["pick"]]; src = Path(c["src"])
        imp = OUT / "impainted_images" / f"{n}{src.suffix}"; shutil.copy(src, imp)
        dst = OUT / "hunyuan_ready" / f"{n}.png"; shutil.copy(c["png"], dst)
        r.update(impainted_image_path=str(imp), hunyuan_ready_image_path=str(dst))
        r["inpainting"] = {"skipped": True, "drawing": o["kind"] == "drawing",
                           "reason": "product drawing, dimension lines and labels erased" if o["kind"] == "drawing" else "clean product shot"}
        r.pop("hunyuan_prep", None)
        if o["kind"] == "drawing":
            pnt = OUT / "paint" / f"{n}.png"; shutil.copy(old_ready, pnt)
            r["paint_image_path"] = str(pnt)
        r["run7_input"] = {"source": f"listing {o['kind']} {o['pick']}", "photo": str(src), "depth": o["depth"], "why": o["reason"]}
    out.append(r)
(OUT / "impainted_images.json").write_text(json.dumps({"impainted_images": out}, indent=1))
print(sum(1 for r in out if "paint_image_path" in r), "paint images;", sum(1 for r in out if r["run7_input"]["source"] != "unchanged from run 5"), "changed inputs")
