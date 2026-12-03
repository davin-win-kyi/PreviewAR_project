"""Files maps for publishing the second-view page in batches under the 64 MB request limit (server-side copies count).
-> pub_<n>.json. Run 7's textured meshes and inputs are copied from the Run 7 artifact."""
import json
from pathlib import Path
R8 = Path(__file__).resolve().parents[1]; PAGE = R8 / "page"
R7PAGE = Path("/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r7/page")
RUN7 = "https://claude.ai/artifact/Pu5kDhejiEWkxEg3nBoGMh"
LIMIT = 56e6
SLUGS = [f"{c}-{i}" for c in ("bed", "cabinet", "chair", "couch", "desk", "lamp", "shelf", "stool", "table", "wardrobe") for i in range(1, 6)]
DRAWN = {"bed-1", "bed-3", "bed-4"}  # run 7's input is the listing drawing (assets/pick/ in the Run 7 artifact)
local = sorted(PAGE.glob("assets/views/*.jpg")) + sorted(PAGE.glob("assets/real/*.jpg")) + sorted(PAGE.glob("assets/img/*.jpg"))
mv = sorted(PAGE.glob("assets/mesh/*-mv.json"))
copies = []
for s in SLUGS:
    src = f"assets/pick/{s}.jpg" if s in DRAWN else f"assets/input5/{s}.jpg"
    copies.append((f"assets/input/{s}.jpg", src, (R7PAGE / src).resolve().stat().st_size))
    for ext in ("json", "jpg"):
        p = f"assets/mesh/{s}-r7.{ext}"
        copies.append((p, p, (R7PAGE / p).resolve().stat().st_size))
batches, cur, size = [], {}, 0


def add(key, val, n):
    global cur, size
    if size + n > LIMIT and cur:
        batches.append(cur); cur, size = {}, 0
    cur[key] = val; size += n


for p in local + mv:
    add(str(p.relative_to(PAGE)), str(p.relative_to(PAGE)), p.stat().st_size)
for dst, src, n in copies:
    add(dst, {"artifact": RUN7, "path": src}, n)
if cur:
    batches.append(cur)
for i, b in enumerate(batches, 1):
    (R8 / f"pub_{i}.json").write_text(json.dumps(b))
    print(i, len(b), "files")
