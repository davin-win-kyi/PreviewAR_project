"""Files maps for publishing the final report in batches under the request limit (server-side copies count toward it).
Run 7's textured meshes and input images are copied from the Run 7 page. Usage: python publish_final.py <out_dir> <run7_page_dir>"""
import json, sys
from pathlib import Path
OUT, R7PAGE = Path(sys.argv[1]), Path(sys.argv[2])
RUN7 = "https://claude.ai/artifact/Pu5kDhejiEWkxEg3nBoGMh"
LIMIT = 56e6
SLUGS = [f"{c}-{i}" for c in ("bed", "cabinet", "chair", "couch", "desk", "lamp", "shelf", "stool", "table", "wardrobe") for i in range(1, 6)]
DRAWN = {"bed-1", "bed-3", "bed-4"}  # run 7's input is the listing's drawing (assets/pick/ on the Run 7 page)
copies = []
for s in SLUGS:
    src = f"assets/pick/{s}.jpg" if s in DRAWN else f"assets/input5/{s}.jpg"
    copies.append((f"assets/input/{s}.jpg", src))
    for ext in ("json", "jpg"):
        copies.append((f"assets/mesh/{s}-r7.{ext}",) * 2)
batches, cur, size = [], {}, 0
for dst, src in copies:
    n = (R7PAGE / src).resolve().stat().st_size
    if size + n > LIMIT and cur:
        batches.append(cur); cur, size = {}, 0
    cur[dst] = {"artifact": RUN7, "path": src}; size += n
batches.append(cur)
for i, b in enumerate(batches, 1):
    (OUT / f"pub_{i}.json").write_text(json.dumps(b))
    print(i, len(b), "files")
