"""Stage 1 index for run 5: run 4's index (run 3's Gemini images, prepared by Hunyuan_Prep), except that
products whose listing photo is already a clean product shot use that photo's cutout instead of
Gemini's redraw (stage 1 skipping the redraw when it isn't needed).

usage: make_run5_index.py photo_choice.json
photo_choice.json: {name: {"png": prepared cutout of the listing photo, "src": listing photo, "k": index}}
"""
import json, shutil, sys
from pathlib import Path

RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
OUT = RS / "run5"
choice = json.load(open(sys.argv[1]))
d = json.load(open(RS / "run4_prepared/impainted_images.json"))
(OUT / "hunyuan_ready").mkdir(parents=True, exist_ok=True)
for r in d["impainted_images"]:
    n = r["name"]
    dst = OUT / "hunyuan_ready" / f"{n}.png"
    if n in choice:
        shutil.copy2(choice[n]["png"], dst)
        r["run5_input"] = {"source": "listing photo", "photo": choice[n]["src"], "photo_index": choice[n]["k"],
                           "why": "the listing photo is already a clean product shot, so Gemini's redraw is skipped"}
    else:
        shutil.copy2(r["hunyuan_ready_image_path"], dst)
        r["run5_input"] = {"source": "run 3 Gemini image (as run 4)"}
    r["hunyuan_ready_image_path"] = str(dst)
(OUT / "impainted_images.json").write_text(json.dumps(d, indent=1))
print(f"{len(choice)} products use the listing photo; index at {OUT / 'impainted_images.json'}")
