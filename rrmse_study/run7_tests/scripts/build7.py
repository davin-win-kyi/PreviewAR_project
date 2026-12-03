"""Assemble the run 7 page: report7.json + run 7's pipeline outputs + the prose in text7.py -> page/index.html.
Run 7's numbers come from rrmse_study/run7/scale_eval.json when it exists (else the bedsf test arm, flagged)."""
import json, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; R7 = HERE.parent
sys.path.insert(0, str(HERE))
from text7 import make_text
ROOT = Path("/home/davin123/PreviewAR_project")
R = json.load(open(ROOT / "rrmse_study/run7_tests/results/report7.json"))
sel = json.load(open(R7 / "results/select7_d2.json"))
TEXTURED6 = json.load(open("/tmp/claude-1000/-home-davin123-PreviewAR-project/ee4925eb-eca9-41ec-924b-c5df1d052fe8/scratchpad/r6/page/assets/v21_textured.json"))
S_A, S_B = 6007071, 22
prods = {p["name"]: p for p in R["products"]}

# ---- run 7 pipeline
P = {"mean": R["means"]["beds_6007071"], "sec_mean": 0, "shape_mean": 0, "tex_mean": 0, "done": False, "items": {}}
rt5 = json.load(open(ROOT / "rrmse_study/run5/runtimes.json")); rt5 = rt5.get("runtimes", rt5) if isinstance(rt5, dict) else rt5
ok5 = [r for r in rt5 if r.get("status") == "ok"]
P["r5"] = tuple(st.mean(r[k] for r in ok5) for k in ("runtime_sec", "shape_sec", "texture_sec"))
se = ROOT / "rrmse_study/run7/scale_eval.json"
if se.exists():
    d = json.load(open(se))
    P["mean"] = d["summary"]["mean_relative_rmse_percent"]
    P["items"] = {k: v for k, v in d["items"].items()}
    P["done"] = d["summary"]["n_ok"] == 50
    rt = json.load(open(ROOT / "rrmse_study/run7/runtimes.json")); rt = rt.get("runtimes", rt)
    ok = [r for r in rt if r.get("status") == "ok"]
    P.update(sec_mean=st.mean(r["runtime_sec"] for r in ok), shape_mean=st.mean(r["shape_sec"] for r in ok),
             tex_mean=st.mean(r["texture_sec"] for r in ok))
print("run 7 pipeline:", "done" if P["done"] else "NOT DONE (test arm numbers)", round(P["mean"], 4))


def r7_of(n):
    it = P["items"].get(n)
    if it:
        rel = [it["glb_relative"][k] for k in ("a", "b", "c")]
        return rel, it["metrics"]["relative_rmse_percent"]
    p = prods[n]; return p["rel"]["beds_6007071"], p["beds_6007071"]


# ---- data
D = {}
D["text"] = make_text(R, P)
nm = R["means_nm"]; m = R["means"]
D["facts"] = [
    dict(label="Run 7, the pipeline's seed", value=f"{m['run6_6007071']:.2f}%<span class='arrow'>→</span>{P['mean']:.2f}%",
         note="Hunyuan3D-2.1 with depth-first photos for beds, end to end; stage 3 in Blender. Run 6's setup with run 5's images on the left."),
    dict(label="A second seed", value=f"{m['run6_22']:.2f}%<span class='arrow'>→</span>{m['beds_22']:.2f}%",
         note="The same comparison with seed 22, from the test meshes."),
    dict(label="Without the 3 listing mismatches", value=f"{nm['beds_6007071']:.2f}% · {nm['beds_22']:.2f}%",
         note=f"Seed A · seed B, leaving out bed#2, lamp#4 and shelf#3 (run 6: {nm['run6_6007071']:.2f}% · {nm['run6_22']:.2f}%)."),
    dict(label="Depth-first for every category", value=f"{m['d2_6007071']:.2f}% · {m['d2_22']:.2f}%",
         note="Seed A · seed B: worse at one seed, no change at the other. Beds improve; tables, stools and cabinets get worse."),
]
A = {(a["key"], a["seed"]): a for a in R["arms"]}
SL = {S_A: "seed A", S_B: "seed B"}
arms = [dict(label="A different seed only", seed_label="B vs A", ref=True, a=R["seed_noise"]["a"], b=R["seed_noise"]["b"],
             diff=R["seed_noise"]["diff"], lo=R["seed_noise"]["lo"], hi=R["seed_noise"]["hi"], better=None, worse=None)]
for key, label in (("d", "Depth-first photos, every category"), ("d2", "Same, drawings' dimension lines erased"),
                   ("beds", "Depth-first photos for beds only (run 7)")):
    for s in (S_A, S_B):
        a = A[(key, s)]
        arms.append(dict(label=label, seed_label=SL[s], ref=False, **{k: a[k] for k in ("a", "b", "diff", "lo", "hi", "better", "worse")}))
for s in (S_A, S_B):
    v = R["avg"][f"d2_{s}"]
    arms.append(dict(label="Average of the old and new image's proportions", seed_label=SL[s], ref=False, a=v["mean"],
                     b=R["means"][f"run6_{s}"], diff=v["diff"], lo=v["lo"], hi=v["hi"], better=None, worse=None))
D["arms"] = arms

short = lambda s: s.split(";")[0]
picks = []
for n, o in sel.items():
    if o["pick"] == "C": continue
    p = prods[n]; slug = n.replace("#", "-")
    picks.append(dict(name=n, slug=slug, kind=o["kind"], depth=o["depth"], reason=(lambda r: r[:1].upper() + r[1:])(short(o["reason"]).replace("labels dropped", "labels removed")),
                      cur=f"assets/input5/{slug}.jpg", pick=f"assets/pick/{slug}.jpg", mismatch=p["mismatch"],
                      r6A=p["run6_6007071"], r6B=p["run6_22"], d2A=p["d2_6007071"], d2B=p["d2_22"]))
picks.sort(key=lambda q: (not q["name"].startswith("bed#"), q["d2A"] - q["r6A"]))
D["picks"] = picks
cats = []
for c, v in R["cats_changed"].items():
    n = v["n"]
    cats.append(dict(name=c, n=n, r6A=v["run6_6007071"] / n, d2A=v["d2_6007071"] / n, r6B=v["run6_22"] / n, d2B=v["d2_22"] / n))
D["cats"] = sorted(cats, key=lambda c: c["name"])

items = []
for name, p in prods.items():
    slug = p["slug"]; changed = sel[name]["pick"] != "C"
    rel7, rr7 = r7_of(name)
    it = dict(name=name, slug=slug, listing=p["listing"], truth_rel=p["truth_rel"], mismatch=p["mismatch"],
              cur=f"assets/input5/{slug}.jpg", pick=f"assets/pick/{slug}.jpg" if changed else None,
              in_run7=changed and name.startswith("bed#"),
              r6=dict(rel=p["rel"]["run6_6007071"], rrmse=p["run6_6007071"], mesh=f"assets/mesh/{slug}-v21.json", tex=bool(TEXTURED6.get(slug))),
              r7=dict(rel=rel7, rrmse=rr7, mesh=f"assets/mesh/{slug}-r7.json", tex=P["done"]),
              df=dict(rel=p["rel"]["d2_6007071"], rrmse=p["d2_6007071"], mesh=f"assets/mesh/{slug}-df.json") if changed else None)
    items.append(it)
D["items"] = items

cats7 = {}
for it in items:
    cats7.setdefault(it["name"].split("#")[0], []).append(it)
D["run7_cats"] = [dict(name=c, r6=st.mean(i["r6"]["rrmse"] for i in v), r7=st.mean(i["r7"]["rrmse"] for i in v)) for c, v in sorted(cats7.items())]
D["run7_cats"].append(dict(name="All 50", r6=R["means"]["run6_6007071"], r7=P["mean"]))

WHY = {"table#4": "No photos: eBay blocked the scraper; its only image is a square-on front view",
       "bed#4": "Worse with its drawing, which looks along the bed from the foot corner",
       "shelf#3": "Listing's dimensions describe a different variant than the photo",
       "bed#2": "Listing's dimensions describe a different variant than the photo; no photos (eBay)",
       "stool#4": "Base too wide for its height from every image tried",
       "table#1": "Too low for its width from Gemini's redraw and from the listing's drawing",
       "chair#3": "Already the listing's clean photo",
       "bed#5": "Square-on foot-end view; its depth photos are room photos with bedding",
       "couch#2": "Square-on front view; its angled photos have people on the couch",
       "lamp#4": "Listing's dimensions describe a different variant than the photo",
       "couch#3": "Mostly the seed: 1.25% at seed B"}
tot = sum(i["r7"]["rrmse"] for i in items)
left = sorted(items, key=lambda i: -i["r7"]["rrmse"])[:10]
D["left"] = [dict(name=i["name"], a=i["r7"]["rrmse"], b=prods[i["name"]]["beds_22"], share=100 * i["r7"]["rrmse"] / tot, why=WHY.get(i["name"], "")) for i in left]

html = (R7 / "page/head.part").read_text() + (R7 / "page/body.part").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/"))
(R7 / "page/index.html").write_text(html)
print("index.html", len(html) // 1024, "KB;", len(items), "products,", len(picks), "picks")
