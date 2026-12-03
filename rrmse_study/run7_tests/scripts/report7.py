"""Every number for the run 7 page -> results/report7.json. Means are stage 3's (Blender) where an arm has a
stage3 file; per-product values come from the meshes (the same numbers, checked below)."""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, TRUTH, MISMATCH, rrmse, rel
from score7 import arm, boot_ci, T6, SEEDS
R7 = Path(__file__).resolve().parents[1]
T7R = Path("/home/davin123/PreviewAR_project/rrmse_study/run7_tests/results")
T6R = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests/results")
sets = json.load(open(R7 / "results/photosets.json"))
prep = json.load(open(R7 / "results/prep7.json"))
sel1 = json.load(open(R7 / "results/select7_manual.json"))
sel2 = json.load(open(R7 / "results/select7_d2.json"))
selF = json.load(open(R7 / "results/select7_final.json"))
R = {}

def stage3(path):
    d = json.load(open(path)); return d["summary"]["mean_relative_rmse_percent"], {k: v["metrics"]["relative_rmse_percent"] for k, v in d["items"].items()}

ARMS = {"run6": ("v21f", T6), "d": ("df", None), "d2": ("d2f", None), "beds": ("bedsf", None)}
ext = {k: {s: arm(v, s, base) if base else arm(v, s) for s in SEEDS} for k, (v, base) in ARMS.items()}
rr = {k: {s: {n: rrmse(ext[k][s][n], TRUTH[n]) for n in NAMES} for s in SEEDS} for k in ARMS}
s3 = {}
for k, (v, base) in ARMS.items():
    for s in SEEDS:
        p = (T6R if k == "run6" else T7R) / f"stage3_{v}_s{s}.json"
        mean, items = stage3(p)
        assert all(abs(items[n] - rr[k][s][n]) < 1e-3 for n in NAMES), (k, s)  # Blender == mesh extents
        s3[(k, s)] = mean
arms = []
for k in ("d", "d2", "beds"):
    for s in SEEDS:
        d = [rr[k][s][n] - rr["run6"][s][n] for n in NAMES]; lo, hi = boot_ci(d)
        keep = [n for n in NAMES if n not in MISMATCH]
        arms.append(dict(key=k, seed=s, a=s3[(k, s)], b=s3[("run6", s)], diff=st.mean(d), lo=lo, hi=hi,
                         better=sum(x < -0.25 for x in d), worse=sum(x > 0.25 for x in d), n=len(d),
                         a_nm=st.mean(rr[k][s][n] for n in keep), b_nm=st.mean(rr["run6"][s][n] for n in keep)))
R["arms"] = arms
d = [rr["run6"][22][n] - rr["run6"][6007071][n] for n in NAMES]; lo, hi = boot_ci(d)
R["seed_noise"] = dict(a=s3[("run6", 22)], b=s3[("run6", 6007071)], diff=st.mean(d), lo=lo, hi=hi)
R["means"] = {f"{k}_{s}": s3[(k, s)] for k in ARMS for s in SEEDS}
R["means_nm"] = {f"{k}_{s}": st.mean(rr[k][s][n] for n in NAMES if n not in MISMATCH) for k in ARMS for s in SEEDS}
# two-image average (run 6 mesh + depth-first mesh)
avg = {}
for k in ("d", "d2"):
    for s in SEEDS:
        vals = [rrmse([(x + y) / 2 for x, y in zip(rel(ext["run6"][s][n]), rel(ext[k][s][n]))], TRUTH[n]) for n in NAMES]
        dd = [v - rr["run6"][s][n] for v, n in zip(vals, NAMES)]; lo, hi = boot_ci(dd)
        avg[f"{k}_{s}"] = dict(mean=st.mean(vals), diff=st.mean(dd), lo=lo, hi=hi)
R["avg"] = avg
# categories (changed products only) and kinds
cats = {}
for n, o in sel2.items():
    if o["pick"] == "C": continue
    c = n.split("#")[0]; e = cats.setdefault(c, {"n": 0})
    e["n"] += 1
    for k in ("run6", "d", "d2"):
        for s in SEEDS:
            e[f"{k}_{s}"] = e.get(f"{k}_{s}", 0) + rr[k][s][n]
R["cats_changed"] = cats
kinds = {}
for kind in ("drawing", "photo"):
    for k in ("run6", "d", "d2"):
        for s in SEEDS:
            kinds.setdefault(kind, {})[f"{k}_{s}"] = sum(rr[k][s][n] for n, o in sel2.items() if o.get("kind") == kind)
    kinds[kind]["n"] = sum(1 for o in sel2.values() if o.get("kind") == kind)
R["kinds"] = kinds
cats_all = {}
for n in NAMES:
    c = n.split("#")[0]
    for k in ("run6", "beds"):
        for s in SEEDS:
            cats_all.setdefault(c, {}).setdefault(f"{k}_{s}", []).append(rr[k][s][n])
R["cats_all"] = {c: {k: st.mean(v) for k, v in d.items()} for c, d in cats_all.items()}
# products
prods = []
for n in NAMES:
    o1, o2, oF = sel1[n], sel2[n], selF[n]
    prods.append(dict(name=n, slug=n.replace("#", "-"), listing=TRUTH[n], truth_rel=[round(x, 4) for x in rel(TRUTH[n])],
                      mismatch=n in MISMATCH, photos=len(sets[n]["photos"]), source=sets[n]["source"],
                      pick=o1["pick"], kind=o1.get("kind"), depth=o1.get("depth"), reason=o1["reason"], final_pick=oF["pick"],
                      **{f"{k}_{s}": round(rr[k][s][n], 3) for k in ARMS for s in SEEDS},
                      rel={f"{k}_{s}": [round(x, 4) for x in rel(ext[k][s][n])] for k in ARMS for s in SEEDS}))
R["products"] = prods
# photo sets and candidates
R["photosets"] = dict(products=len(NAMES), with_photos=sum(1 for v in sets.values() if v["photos"]),
                      photos=sum(len(v["photos"]) for v in sets.values()),
                      fresh=sum(1 for v in sets.values() if v["source"] and "Nov" in v["source"]),
                      april=sum(1 for v in sets.values() if v["source"] == "scrape Apr 4"),
                      cutouts=sum(1 for rows in prep.values() for r in rows if r.get("png")),
                      no_plain_bg=sum(1 for rows in prep.values() for r in rows if "plain light background" in str(r.get("error", ""))))
R["selection"] = dict(changed=sum(1 for o in sel1.values() if o["pick"] != "C"),
                      drawings=sum(1 for o in sel1.values() if o.get("kind") == "drawing"),
                      photos=sum(1 for o in sel1.values() if o.get("kind") == "photo"),
                      more_depth=sum(1 for o in sel1.values() if o.get("depth") == "more"),
                      kept=sum(1 for o in sel1.values() if o["pick"] == "C"))
json.dump(R, open(T7R / "report7.json", "w"), indent=1)
for a in arms: print(f"{a['key']:5s} s{a['seed']}: {a['a']:.3f} vs {a['b']:.3f}  {a['diff']:+.3f} [{a['lo']:+.3f}, {a['hi']:+.3f}]  better {a['better']} worse {a['worse']}  | nm {a['a_nm']:.3f} vs {a['b_nm']:.3f}")
print("seed noise", R["seed_noise"]); print("avg", {k: round(v['mean'], 3) for k, v in avg.items()}); print(R["photosets"], R["selection"])
