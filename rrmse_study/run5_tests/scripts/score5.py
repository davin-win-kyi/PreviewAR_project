"""RRMSE of shape-only runs (stage 3's metric) against listing dims; paired comparisons."""
import json, math, sys, statistics as st
from pathlib import Path
import numpy as np
ROOT = Path("/home/davin123/PreviewAR_project")
idx = json.load(open(ROOT / "cache/outputs_preprocessing/impainted_images.json"))["impainted_images"]
TRUTH = {r["name"]: [r["standardized_dimensions"][k] for k in ("l", "w", "h")] for r in idx}
NAMES = [r["name"] for r in idx]

def rel(d):
    d = sorted(d, reverse=True); return [x / d[0] for x in d]

def rrmse(g, t):
    g, t = rel(g), rel(t)
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)

def load(paths, field="ext"):
    out = {}
    for p in paths:
        for l in open(p):
            if not l.strip(): continue
            r = json.loads(l)
            if field not in r: continue
            n, v, s = r["id"].split("|")
            out[(n, v, int(s))] = r[field]
    return out

OLD = "/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/rr/runs"
def load_old():
    """Earlier harness runs: prep@11 (e1), prep@run3 seed (e3a/b?), keyed by (name,'prep',seed)."""
    out = {}
    for f in Path(OLD).glob("e*.out.jsonl"):
        for l in open(f):
            if not l.strip(): continue
            r = json.loads(l)
            if "ext" not in r: continue
            n, v, s = r["id"].split("|")
            out[(n, v, int(s))] = r["ext"]
    return out

def table(res, variants, seeds):
    rows = {}
    for v in variants:
        for s in seeds:
            vals = [rrmse(res[(n, v, s)], TRUTH[n]) for n in NAMES if (n, v, s) in res]
            if vals: rows[(v, s)] = (len(vals), st.mean(vals))
    return rows

if __name__ == "__main__":
    res = load(sys.argv[1:]) if len(sys.argv) > 1 else load(sorted(Path("runs").glob("*.out.jsonl")))
    res.update({k: v for k, v in load_old().items() if k[1] in ("prep",)})
    vs = sorted({k[1] for k in res}); ss = sorted({k[2] for k in res})
    for (v, s), (n, m) in sorted(table(res, vs, ss).items()):
        print(f"{v:8s} seed {s:>8d}  n={n:2d}  mean RRMSE {m:5.2f}%")
