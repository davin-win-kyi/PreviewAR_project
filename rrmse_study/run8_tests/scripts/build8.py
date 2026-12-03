"""Assemble the second-view page: report8.json + the prose in text8.py -> page/index.html."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; R8 = HERE.parent
sys.path.insert(0, str(HERE))
from text8 import make_text, FLAGS
ROOT = Path("/home/davin123/PreviewAR_project")
R = json.load(open(ROOT / "rrmse_study/run8_tests/results/report8.json"))
A, B = 6007071, 22
P = R["products"]; NAMES = sorted(P)
DIMS = {r["name"]: [r["standardized_dimensions"][k] for k in ("l", "w", "h")] for r in json.load(open(ROOT / "rrmse_study/run5/meshes.json"))["meshes"]}
slug = lambda n: n.replace("#", "-")
m = R["means"]; nm = R["means_nm"]
V = {(r["arm"], r["seed"]): r for r in R["vs_run7"]}
D = {"text": make_text(R)}

arrow = "<span class='arrow'>→</span>"
D["facts"] = [
    dict(label="Front + side views, the pipeline's seed", value=f"{m['run7_6007071']:.2f}%{arrow}{m['gmv_6007071']:.2f}%",
         note="Run 7 (Hunyuan3D-2.1, one image) on the left; Gemini's front and side views through Hunyuan3D-2mv on the right. Stage 3 in Blender."),
    dict(label="A second seed", value=f"{m['run7_22']:.2f}%{arrow}{m['gmv_22']:.2f}%", note="The same comparison with seed 22."),
    dict(label="What the side view adds", value=f"{m['gmv1_6007071']:.2f}%{arrow}{m['gmv_6007071']:.2f}%",
         note="Hunyuan3D-2mv given Gemini's front view alone, then the front and side views together (pipeline's seed)."),
    dict(label="Gemini, 100 images", value=f"${R['gemini']['usd']:.0f}",
         note=f"About {R['gemini']['usd'] / R['gemini']['calls'] * 100:.0f} cents per image at Google's list price for gemini-3-pro-image, {R['gemini']['sec_mean']:.0f} s each."),
]
LAB = {"gmv": "Gemini front + side, Hunyuan3D-2mv", "gmv1": "Gemini front only, Hunyuan3D-2mv", "g21": "Gemini front only, Hunyuan3D-2.1"}
SL = {A: "seed A", B: "seed B"}
arms = []
for k, s in (("gmv", A), ("gmv", B), ("gmv1", A), ("g21", A)):
    r = V[(k, s)]
    arms.append(dict(label=LAB[k], seed_label=SL[s], a=r["a"], b=r["b"], diff=r["diff"], lo=r["lo"], hi=r["hi"], better=r["better"], worse=r["worse"]))
sn = R["seed_noise"]
arms.append(dict(label="Run 7 at a different seed", seed_label="B vs A", ref=True, a=sn["a"], b=sn["b"], diff=sn["diff"], lo=sn["lo"], hi=sn["hi"],
                 base="for run 7 at seed A", better=None, worse=None))
D["arms"] = arms
SLAB = {"front_image": ("Gemini's front view instead of run 7's image", "Hunyuan3D-2.1, run 7's model"),
        "model": ("Hunyuan3D-2mv instead of 2.1", "both given Gemini's front view"),
        "side_view": ("Adding Gemini's side view", "both Hunyuan3D-2mv")}
D["steps"] = [dict(label=SLAB[r["key"]][0], base="before this step (" + SLAB[r["key"]][1] + ")", seed_label="", a=r["a"], b=r["b"],
                   diff=r["diff"], lo=r["lo"], hi=r["hi"], better=r["better"], worse=r["worse"]) for r in R["steps"]]
D["real"] = [dict(name=n, seed_label=SL[s], run7=P[n][f"run7_{s}"], l21=P[n][f"l21_{s}"], lmv1=P[n][f"lmv1_{s}"], lmv=P[n][f"lmv_{s}"])
             for n in ("chair#2", "chair#3") for s in (A, B)]
D["realimgs"] = [dict(src=f"assets/real/{s}_{v}.jpg", name=s.replace("-", "#"), cap=("front" if v == "front" else "side"),
                      alt=f"{s.replace('-', '#')}'s {v} view from its listing's dimension graphic, cut out")
                 for s in ("chair-2", "chair-3") for v in ("front", "side")]
inp = lambda n: f"assets/input/{slug(n)}.jpg"
view = lambda n, v: f"assets/views/{slug(n)}_{v}.jpg"
D["cards"] = [dict(name=n, input=inp(n), front=view(n, "front"), side=view(n, "side"), r7A=P[n]["run7_6007071"], mvA=P[n]["gmv_6007071"],
                   flag=FLAGS.get(n, "Side view partly three-quarter" if P[n]["side_three_quarter"] else "")) for n in NAMES]
D["cats"] = [dict(name=c, r7A=v["run7_6007071"], mvA=v["gmv_6007071"], r7B=v["run7_22"], mvB=v["gmv_22"], mv1A=v["gmv1_6007071"], g21A=v["g21_6007071"])
             for c, v in R["cats"].items()]
D["prods"] = [dict(name=n, r7A=P[n]["run7_6007071"], mvA=P[n]["gmv_6007071"], r7B=P[n]["run7_22"], mvB=P[n]["gmv_22"],
                   mv1A=P[n]["gmv1_6007071"], g21A=P[n]["g21_6007071"], threeq=P[n]["side_three_quarter"], mismatch=P[n]["mismatch"]) for n in NAMES]
D["items"] = [dict(name=n, slug=slug(n), listing=DIMS[n], truth_rel=P[n]["truth_rel"], mismatch=P[n]["mismatch"], threeq=P[n]["side_three_quarter"],
                   input=inp(n), front=view(n, "front"), side=view(n, "side"),
                   r7=dict(mesh=f"assets/mesh/{slug(n)}-r7.json", rel=P[n]["rel"]["run7_6007071"], rrmse=P[n]["run7_6007071"]),
                   mv=dict(mesh=f"assets/mesh/{slug(n)}-mv.json", rel=P[n]["rel"]["gmv_6007071"], rrmse=P[n]["gmv_6007071"]),
                   mv1=dict(rel=P[n]["rel"]["gmv1_6007071"], rrmse=P[n]["gmv1_6007071"]),
                   g21=dict(rel=P[n]["rel"]["g21_6007071"], rrmse=P[n]["g21_6007071"])) for n in NAMES]
html = (R8 / "page/head.part").read_text() + (R8 / "page/body.part").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")).replace("</", "<\\/"))
(R8 / "page/index.html").write_text(html)
print("index.html", len(html) // 1024, "KB")
