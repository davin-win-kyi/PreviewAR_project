"""Compare second-view arms with run 7 (stage 3, Blender) -> rrmse_study/run8_tests/results/report8.json.
Each arm vs run 7's meshes at the same seed (run7_tests bedsf, identical to the run 7 pipeline's), paired over the
50 products; 95% bootstrap interval over products (20,000 resamples, as run 7's report).
usage: compare8.py arm:seed [arm:seed ...]"""
import json, random, statistics as st, sys
from pathlib import Path
ROOT = Path("/home/davin123/PreviewAR_project")
T7 = ROOT / "rrmse_study/run7_tests/results"; T8 = ROOT / "rrmse_study/run8_tests/results"
MISMATCH = {"bed#2", "lamp#4", "shelf#3"}


def stage3(p):
    d = json.load(open(p))
    return {k: v["metrics"]["relative_rmse_percent"] for k, v in d["items"].items()}, d


def boot_ci(d, n=20000, seed=0):
    rnd = random.Random(seed); m = len(d)
    means = sorted(st.mean(rnd.choices(d, k=m)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


out = {"arms": [], "products": {}}
base = {s: stage3(T7 / f"stage3_bedsf_s{s}.json")[0] for s in (6007071, 22)}
for spec in sys.argv[1:]:
    arm, seed = spec.split(":"); seed = int(seed)
    a, raw = stage3(T8 / f"stage3_{arm}_s{seed}.json")
    b = base[seed]; names = sorted(a)
    assert len(names) == 50 and set(names) == set(b)
    d = [a[n] - b[n] for n in names]; lo, hi = boot_ci(d)
    keep = [n for n in names if n not in MISMATCH]
    changed = [n for n in names if abs(a[n] - b[n]) > 1e-6]
    rec = dict(arm=arm, seed=seed, mean=st.mean(a.values()), run7=st.mean(b.values()), diff=st.mean(d), lo=lo, hi=hi,
               better=sum(x < -0.25 for x in d), worse=sum(x > 0.25 for x in d), n_changed=len(changed),
               mean_nm=st.mean(a[n] for n in keep), run7_nm=st.mean(b[n] for n in keep))
    cats = {}
    for n in names:
        cats.setdefault(n.split("#")[0], []).append(n)
    rec["cats"] = {c: dict(mean=st.mean(a[n] for n in v), run7=st.mean(b[n] for n in v)) for c, v in sorted(cats.items())}
    out["arms"].append(rec)
    for n in names:
        out["products"].setdefault(n, {})[f"{arm}_{seed}"] = a[n]
        out["products"][n][f"run7_{seed}"] = b[n]
        out["products"][n].setdefault("rel", {})[f"{arm}_{seed}"] = raw["items"][n].get("glb_relative")
    print(f"{arm:6s} s{seed}: {rec['mean']:.3f} vs run 7 {rec['run7']:.3f}  {rec['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
          f"better {rec['better']} worse {rec['worse']}  (no mismatches {rec['mean_nm']:.3f} vs {rec['run7_nm']:.3f})")
T8.mkdir(parents=True, exist_ok=True)
(T8 / "report8.json").write_text(json.dumps(out, indent=1))
