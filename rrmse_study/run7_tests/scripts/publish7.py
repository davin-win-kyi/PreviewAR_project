"""Files maps for publishing the run 7 page in batches under the 64 MB request limit (server-side copies count).
-> pub_<n>.json. Run 6's meshes and run 5's input images are copied from the run 6 artifact."""
import json
from pathlib import Path
R7 = Path(__file__).resolve().parents[1]; A = R7 / "page/assets"
RUN6 = "https://claude.ai/artifact/CLNTfn8y5ziRMkYhEc7ug5"
LIMIT = 56e6
# run 6's file sizes, from its list_files: meshes ~1.40 MB, the 2.1-textured ones larger; inputs < 41 kB
BIG = {"chair-3": 2.78e6, "lamp-4": 2.78e6, "cabinet-1": 1.92e6, "wardrobe-4": 1.91e6, "bed-1": 1.84e6, "couch-5": 1.82e6,
       "stool-4": 1.81e6, "table-1": 1.81e6, "desk-2": 1.78e6, "shelf-1": 1.74e6}
SLUGS = [f"{c}-{i}" for c in ("bed", "cabinet", "chair", "couch", "desk", "lamp", "shelf", "stool", "table", "wardrobe") for i in range(1, 6)]
run6_sizes = {}
for s_ in SLUGS:
    run6_sizes[f"assets/input5/{s_}.jpg"] = 45e3
    run6_sizes[f"assets/mesh/{s_}-v21.json"] = BIG.get(s_, 1.41e6)
    if s_ in BIG: run6_sizes[f"assets/mesh/{s_}-v21.jpg"] = 0.18e6
local = []
for sub in ("img", "pick"):
    local += sorted((A / sub).glob("*.jpg"))
local += sorted((A / "mesh").glob("*-df.json"))
r7 = sorted((A / "mesh").glob("*-r7.*"))
copies = [p for p in run6_sizes if p.startswith("assets/input5/") or (p.startswith("assets/mesh/") and "-v21." in p)]
batches, cur, size = [], {}, 0
def add(key, val, n):
    global cur, size
    if size + n > LIMIT and cur:
        batches.append(cur); cur, size = {}, 0
    cur[key] = val; size += n
for p in local:
    add(str(p.relative_to(R7 / "page")), str(p), p.stat().st_size)
for p in copies:
    add(p, {"artifact": RUN6, "path": p}, run6_sizes[p])
for p in r7:
    add(str(p.relative_to(R7 / "page")), str(p), p.stat().st_size)
if cur: batches.append(cur)
for i, b in enumerate(batches, 1):
    (R7 / f"pub_{i}.json").write_text(json.dumps(b))
    print(i, len(b), "files")
