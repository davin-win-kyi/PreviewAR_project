"""D2 inputs: the 12 drawing picks prepared with the repository's own stage 1 code,
Hunyuan_Prep.prepare_for_hunyuan(drawing=True) (thin annotation strokes erased, largest piece kept),
and results/select7_d2.json = select7_manual.json with those images swapped in.
usage (PreviewAR env, repo root): prep_d2.py [cpu|cuda]"""
import json, sys
from contextlib import nullcontext
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project"); sys.path.insert(0, str(ROOT))
import torch
from Hunyuan_Prep import prepare_for_hunyuan as hp
R7 = Path(__file__).resolve().parents[1]
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
pred, dev = hp.load_sam2_predictor(str(ROOT / "grounded_sam2/checkpoints/sam2.1_hiera_large.pt"), "configs/sam2.1/sam2.1_hiera_l.yaml", device=dev)
ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()
sel = json.load(open(R7 / "results/select7_manual.json"))
out = R7 / "prep_d2"; out.mkdir(exist_ok=True)
for n, o in sel.items():
    if o.get("kind") != "drawing": continue
    k = o["pick"]; src = o["cands"][k]["src"]
    dst = out / f"{n.replace('#', '-')}_{int(k):02d}.png"
    with ctx:
        info = hp.prepare_for_hunyuan(src, dst, sam2_predictor=pred, drawing=True)
    o["cands"][k]["png"] = str(dst); o["prep"] = {x: info.get(x) for x in ("strokes_erased_share", "dropped_pieces_share", "touches_edge", "mask_source")}
    print(n, o["prep"], flush=True)
(R7 / "results/select7_d2.json").write_text(json.dumps(sel, indent=1))
