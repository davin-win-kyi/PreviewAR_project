"""Can the better of two meshes be chosen without the listing's dimensions?

Reads results/report8.json (per-product RRMSE and sorted proportions for run 7 and the
second-view meshes) and writes results/choose8.json:
  - hindsight: keep whichever mesh has the lower RRMSE, i.e. choose with the listing's
    dimensions (the numbers RRMSE is scored against); an upper bound, not a method
  - category: keep the mesh whose proportions are closer to the mean proportions of the
    OTHER products of its category (leave-one-out, so a product's own dimensions are unused)
  - medoid: keep the mesh that agrees most with the other candidates
Intervals: paired bootstrap over products, 20,000 resamples, random.Random(0).
"""
import json, math, random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
P = json.load(open(HERE / "results/report8.json"))["products"]
names = sorted(P)
mean = lambda xs: sum(xs) / len(xs)
rr = lambda a, b: 100 * math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / 3)
cat = lambda p: p.split("#")[0]


def boot(d, n=20000):
    r = random.Random(0)
    m = len(d)
    s = sorted(mean([d[r.randrange(m)] for _ in range(m)]) for _ in range(n))
    return s[int(0.025 * n)], s[int(0.975 * n)]


def prior(p):
    rows = [P[q]["truth_rel"] for q in names if cat(q) == cat(p) and q != p]
    return [mean(c) for c in zip(*rows)]


def pick(p, keys, how):
    if how == "hindsight":
        return min(keys, key=lambda k: P[p][k])
    if how == "category":
        return min(keys, key=lambda k: rr(P[p]["rel"][k], prior(p)))
    if how == "medoid":
        return min(keys, key=lambda k: sum(rr(P[p]["rel"][k], P[p]["rel"][j]) for j in keys if j != k))


def row(label, keys, how, ref):
    ch = [P[p][pick(p, keys, how)] for p in names]
    base = [mean([P[p][k] for k in ref]) for p in names]
    d = [a - b for a, b in zip(ch, base)]
    lo, hi = boot(d)
    right = sum(pick(p, keys, how) == pick(p, keys, "hindsight") for p in names)
    return dict(label=label, candidates=keys, how=how, baseline=ref, mean=mean(ch), base=mean(base),
                diff=mean(d), lo=lo, hi=hi, picks_better=right, n=len(names))


A, B = "6007071", "22"
out = dict(
    run7={A: mean([P[p]["run7_" + A] for p in names]), B: mean([P[p]["run7_" + B] for p in names])},
    second_view_better={A: sum(P[p]["gmv_" + A] < P[p]["run7_" + A] for p in names),
                        B: sum(P[p]["gmv_" + B] < P[p]["run7_" + B] for p in names)},
    rows=[
        row("Run 7 or second view, with the listing's dimensions (hindsight)", ["run7_" + A, "gmv_" + A], "hindsight", ["run7_" + A]),
        row("Run 7 or second view, with the listing's dimensions (hindsight)", ["run7_" + B, "gmv_" + B], "hindsight", ["run7_" + B]),
        row("Run 7's two seeds, with the listing's dimensions (hindsight)", ["run7_" + A, "run7_" + B], "hindsight", ["run7_" + A]),
        row("All four meshes, with the listing's dimensions (hindsight)", ["run7_" + A, "run7_" + B, "gmv_" + A, "gmv_" + B], "hindsight", ["run7_" + A]),
        row("Run 7 or second view, closer to the category's typical proportions", ["run7_" + A, "gmv_" + A], "category", ["run7_" + A]),
        row("Run 7 or second view, closer to the category's typical proportions", ["run7_" + B, "gmv_" + B], "category", ["run7_" + B]),
        row("Run 7's two seeds, closer to the category's typical proportions", ["run7_" + A, "run7_" + B], "category", ["run7_" + A, "run7_" + B]),
        row("Run 7's two seeds or second view, most agreement", ["run7_" + A, "run7_" + B, "gmv_" + A], "medoid", ["run7_" + A]),
        row("All four meshes, most agreement", ["run7_" + A, "run7_" + B, "gmv_" + A, "gmv_" + B], "medoid", ["run7_" + A]),
    ],
    category_alone=mean([rr(prior(p), P[p]["truth_rel"]) for p in names]),
)
json.dump(out, open(HERE / "results/choose8.json", "w"), indent=1)
for r in out["rows"]:
    print(f"{r['label'][:70]:70s} {r['mean']:.2f} vs {r['base']:.2f}: {r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] right {r['picks_better']}/50")
print("second view better:", out["second_view_better"], " category average alone:", round(out["category_alone"], 2))
