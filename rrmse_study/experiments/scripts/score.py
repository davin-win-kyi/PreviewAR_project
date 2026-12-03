"""Score shape-only runs against the listed dimensions with the benchmark's RRMSE."""
import json, math, statistics as st, sys, collections
from pathlib import Path
RR = Path(__file__).resolve().parent
ROOT = Path("/home/davin123/PreviewAR_project")
idx = json.load(open(ROOT / "cache/outputs_preprocessing/impainted_images.json"))["impainted_images"]
TRUTH = {r["name"]: [r["standardized_dimensions"][k] for k in ("l", "w", "h")] for r in idx}
AX = json.load(open(RR / "axes.json"))
SEEDS = json.load(open(RR / "run3_seeds.json"))

def rrmse(g, t):
    g = sorted(g, reverse=True); t = sorted(t, reverse=True)
    g = [x / g[0] for x in g]; t = [x / t[0] for x in t]
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)

def load(*paths):
    """{(name, variant, seed): ext}; adds run 3's GLB extents as ('raw', run3 seed)."""
    res = {}
    for n, o in AX.items():
        res[(n, "raw", SEEDS[n]["seed"])] = o["ext"]
    for p in paths:
        p = Path(p)
        if not p.exists(): continue
        for ln in p.read_text().splitlines():
            if not ln.strip(): continue
            r = json.loads(ln)
            if "ext" not in r: continue
            n, var, seed = r["id"].split("|")
            res[(n, var, int(seed))] = r["ext"]
    return res

def table(res, variants=None):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (n, var, seed), ext in res.items():
        by[var][n][seed] = rrmse(ext, TRUTH[n])
    out = {}
    for var, d in by.items():
        if variants and var not in variants: continue
        full = {n: v for n, v in d.items()}
        seeds_all = sorted({s for v in full.values() for s in v})
        per_seed = {}
        for s in seeds_all:
            vals = [v[s] for v in full.values() if s in v]
            if len(vals) == 50: per_seed[s] = st.mean(vals)
        prod_mean = {n: st.mean(v.values()) for n, v in full.items()}
        out[var] = dict(n_products=len(full), n_runs=sum(len(v) for v in full.values()), per_seed=per_seed,
                        mean_over_seeds=st.mean(prod_mean.values()) if len(prod_mean) == 50 else None,
                        per_product=full)
    return out

if __name__ == "__main__":
    res = load(*sys.argv[1:])
    t = table(res)
    for var, o in sorted(t.items()):
        ps = ", ".join(f"seed {s}: {m:.2f}%" for s, m in o["per_seed"].items())
        print(f"{var:10s} products {o['n_products']:2d} runs {o['n_runs']:3d} | {ps} | mean over seeds {o['mean_over_seeds'] if o['mean_over_seeds'] is None else round(o['mean_over_seeds'], 2)}")
