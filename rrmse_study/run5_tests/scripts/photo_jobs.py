"""Shape jobs (the app's model and settings) for every usable listing photo. usage: photo_jobs.py prep.json jobs.jsonl [seeds]"""
import json, sys
from pathlib import Path
R5 = Path(__file__).resolve().parent
prep = json.load(open(sys.argv[1]))
seeds = [int(s) for s in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["11"])]
n = 0
with open(sys.argv[2], "w") as f:
    for name, rows in prep.items():
        slug = name.replace("#", "-")
        for r in rows:
            if not r.get("usable"): continue
            for s in seeds:
                f.write(json.dumps({"id": f"{name}|photo{r['k']}|{s}", "image": r["png"], "seed": s,
                                    "save_mesh": str(R5 / "meshes/photo" / f"{slug}_{r['k']}_{s}.glb")}) + "\n"); n += 1
print(n, "jobs")
