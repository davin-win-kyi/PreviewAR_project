"""Prepare images for Hunyuan with stage 1's own step (Hunyuan_Prep.prepare_for_hunyuan, SAM2 cutout, as the pipeline
does for its inputs).  usage: prep8.py jobs.json   jobs: [{"src", "dst", "drawing": bool}, ...]
Appends each result to <jobs>.out.json (a dict keyed by dst)."""
import json, sys
from contextlib import nullcontext
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project")
sys.path.insert(0, str(ROOT))
import torch
from Hunyuan_Prep import prepare_for_hunyuan as hp

jobs = json.load(open(sys.argv[1])); out_p = Path(sys.argv[1]).with_suffix(".out.json")
res = json.loads(out_p.read_text()) if out_p.exists() else {}
pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml")
ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
for j in jobs:
    if j["dst"] in res and Path(j["dst"]).exists():
        continue
    try:
        with ctx:
            info = hp.prepare_for_hunyuan(j["src"], j["dst"], sam2_predictor=pred, drawing=bool(j.get("drawing")))
        info = {k: v for k, v in info.items() if k in ("status", "mask_source", "object_aspect_wh", "touches_edge", "drawing",
                                                        "strokes_erased_share", "dropped_pieces_share", "keyed_pixels_dropped")}
    except Exception as e:
        info = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    res[j["dst"]] = info
    print(Path(j["dst"]).name, json.dumps(info), flush=True)
    out_p.write_text(json.dumps(res, indent=1))
