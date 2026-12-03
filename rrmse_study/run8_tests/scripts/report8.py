"""Every number for the second-view page -> rrmse_study/run8_tests/results/report8.json.
All RRMSE values are stage 3's (Blender). Run 7 = run7_tests' bedsf meshes, identical to the run 7 pipeline's.
Paired 95% bootstrap intervals over the 50 products (20,000 resamples, seed 0), as in run 7's report."""
import json, random, statistics as st
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project")
T7 = ROOT / "rrmse_study/run7_tests/results"; T8 = ROOT / "rrmse_study/run8_tests/results"
W8 = Path("/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r8")
MISMATCH = {"bed#2", "lamp#4", "shelf#3"}
A, B = 6007071, 22


def stage3(p):
    d = json.load(open(p))
    return ({k: v["metrics"]["relative_rmse_percent"] for k, v in d["items"].items()},
            {k: [v["glb_relative"][x] for x in ("a", "b", "c")] for k, v in d["items"].items()},
            {k: [v["actual_relative"][x] for x in ("a", "b", "c")] for k, v in d["items"].items()})


def boot_ci(d, n=20000, seed=0):
    rnd = random.Random(seed); m = len(d)
    means = sorted(st.mean(rnd.choices(d, k=m)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


V, REL = {}, {}
for s in (A, B):
    V[("run7", s)], REL[("run7", s)], TRUTH_REL = stage3(T7 / f"stage3_bedsf_s{s}.json")
for arm, s in (("gmv", A), ("gmv", B), ("gmv1", A), ("g21", A), ("lmv", A), ("lmv", B), ("lmv1", A), ("lmv1", B), ("l21", A), ("l21", B)):
    p = T8 / f"stage3_{arm}_s{s}.json"
    if p.exists():
        V[(arm, s)], REL[(arm, s)], _ = stage3(p)
NAMES = sorted(V[("run7", A)])


def comp(x, y, names=None):
    names = names or NAMES
    d = [V[x][n] - V[y][n] for n in names]; lo, hi = boot_ci(d)
    return dict(a=st.mean(V[x][n] for n in names), b=st.mean(V[y][n] for n in names), diff=st.mean(d), lo=lo, hi=hi,
                better=sum(v < -0.25 for v in d), worse=sum(v > 0.25 for v in d), n=len(names))


R = {"means": {f"{k}_{s}": st.mean(v.values()) for (k, s), v in V.items()},
     "means_nm": {f"{k}_{s}": st.mean(v[n] for n in NAMES if n not in MISMATCH) for (k, s), v in V.items()}}
R["vs_run7"] = [dict(arm=k, seed=s, **comp((k, s), ("run7", s))) for (k, s) in V if k in ("gmv", "gmv1", "g21")]
steps = []
if ("g21", A) in V:
    steps.append(dict(key="front_image", **comp(("g21", A), ("run7", A))))
if ("gmv1", A) in V and ("g21", A) in V:
    steps.append(dict(key="model", **comp(("gmv1", A), ("g21", A))))
if ("gmv", A) in V and ("gmv1", A) in V:
    steps.append(dict(key="side_view", **comp(("gmv", A), ("gmv1", A))))
R["steps"] = steps
if ("gmv", A) in V:
    R["hindsight_best"] = st.mean(min(V[("gmv", A)][n], V[("run7", A)][n]) for n in NAMES)
# seed noise for reference: run 7 at seed B vs seed A
d = [V[("run7", B)][n] - V[("run7", A)][n] for n in NAMES]; lo, hi = boot_ci(d)
R["seed_noise"] = dict(a=st.mean(V[("run7", B)].values()), b=st.mean(V[("run7", A)].values()), diff=st.mean(d), lo=lo, hi=hi)
side = json.load(open(W8 / "side_views.json"))
threeq = [n for n in NAMES if side[n]["side_three_quarter"]]
if ("gmv", A) in V:
    R["threeq"] = {f"s{s}": dict(threeq=comp(("gmv", s), ("run7", s), threeq),
                                 clean=comp(("gmv", s), ("run7", s), [n for n in NAMES if n not in threeq]))
                   for s in (A, B) if ("gmv", s) in V}
cats = {}
for n in NAMES:
    cats.setdefault(n.split("#")[0], []).append(n)
R["cats"] = {c: {f"{k}_{s}": st.mean(V[(k, s)][n] for n in v) for (k, s) in V if not k.startswith("l")} for c, v in sorted(cats.items())}
R["products"] = {n: {**{f"{k}_{s}": V[(k, s)][n] for (k, s) in V if not k.startswith("l") or n in ("chair#2", "chair#3")},
                     "rel": {f"{k}_{s}": REL[(k, s)][n] for (k, s) in V if not k.startswith("l")},
                     "truth_rel": TRUTH_REL.get(n), "mismatch": n in MISMATCH,
                     "side_slot": side[n]["side_slot"], "side_three_quarter": side[n]["side_three_quarter"]} for n in NAMES}
calls = [json.loads(l) for l in open(W8 / "gemini/calls.jsonl")]
img = sum(dict(c["out_detail"]).get("IMAGE", 0) for c in calls)
txt = sum((c["out_tokens"] or 0) - dict(c["out_detail"]).get("IMAGE", 0) + (c.get("thoughts") or 0) for c in calls)
R["gemini"] = dict(calls=len(calls), ok=sum("saved" in c for c in calls), sec_mean=st.mean(c["sec"] for c in calls),
                   image_tokens=img, text_tokens=txt, prompt_tokens=sum(c["prompt_tokens"] for c in calls),
                   usd=img * 120e-6 + txt * 12e-6 + sum(c["prompt_tokens"] for c in calls) * 2e-6)
secs = {}
for f in ("gmv_A", "gmv1A_gmvB", "g21_A"):
    for l in (open(W8 / f"jobs/{f}.out.jsonl") if (W8 / f"jobs/{f}.out.jsonl").exists() else []):
        r = json.loads(l); k = r["id"].split("|")[1]
        if "sec" in r:
            secs.setdefault(k, []).append(r["sec"])
R["sec"] = {k: st.mean(v) for k, v in secs.items()}
R["floors"] = {}
for f in ("gmv_A", "gmv1A_gmvB", "g21_A"):
    for l in (open(W8 / f"jobs/{f}.out.jsonl") if (W8 / f"jobs/{f}.out.jsonl").exists() else []):
        r = json.loads(l)
        if r.get("floor_removed"):
            R["floors"].setdefault(r["id"].split("|")[1] + "_" + r["id"].split("|")[2], []).append(r["id"].split("|")[0])
(T8 / "report8.json").write_text(json.dumps(R, indent=1))
for r in R["vs_run7"]:
    print(f"{r['arm']:5s} s{r['seed']}: {r['a']:.3f} vs run 7 {r['b']:.3f}  {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  better {r['better']} worse {r['worse']}")
for r in steps:
    print(f"step {r['key']:12s}: {r['a']:.3f} vs {r['b']:.3f}  {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  better {r['better']} worse {r['worse']}")
print("means_nm", {k: round(v, 3) for k, v in R["means_nm"].items()})
print("gemini", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in R["gemini"].items()}, "sec", R["sec"], "floors", R["floors"])
