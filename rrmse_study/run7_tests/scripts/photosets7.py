"""Run 7 photo sets: every listing photo per product (fresh scrape, or the April scrape / IKEA set for
the products already on disk), plus the current input. -> results/photosets.json"""
import glob, json, os
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project")
SCR = ROOT / "rrmse_study/webscrape_run3"
L5 = ROOT / "rrmse_study/run5_tests/listing_photos"
OUT = Path(__file__).resolve().parents[1] / "results/photosets.json"
items = json.load(open(ROOT / "rrmse_study/run5/meshes.json"))["meshes"]
sets = {}
for r in items:
    n = r["name"]; slug = n.replace("#", "-")
    fresh = sorted(glob.glob(str(SCR / n / "images" / "*")))
    src = "scrape Nov 28"
    if n == "bed#5":  # IKEA's page changed: April's set has the bed's own photo and line drawing
        fresh = fresh + sorted(glob.glob(str(L5 / "bed-5_ikea" / "*"))); src = "scrape Nov 28 + IKEA set Apr"
    if not fresh and (L5 / slug).exists():
        fresh = sorted(glob.glob(str(L5 / slug / "*"))); src = "scrape Apr 4"
    sets[n] = {"current": r["input_image_path"], "photos": fresh, "source": src if fresh else None}
json.dump(sets, open(OUT, "w"), indent=1)
print(sum(1 for v in sets.values() if v["photos"]), "of", len(sets), "products have photos")
