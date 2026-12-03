"""Assemble the run 6 page: data from report6.json + the prose in text6.py -> page/index.html."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "report6.json"))
TEXTURED = json.load(open(HERE / "page/assets/v21_textured.json")) if (HERE / "page/assets/v21_textured.json").exists() else {}
SEED = {6007071: "seed A", 22: "seed B"}
from text6 import make_text  # prose, written against the numbers in R

# ---- change in the mean, with intervals
arms = []
if R.get("seed_noise"):
    s = R["seed_noise"]
    arms.append(dict(label="A different seed only", seed_label="B vs A", kind="ref", ref=True, **{k: s[k] for k in ("a", "b", "diff", "lo", "hi", "better", "worse", "n")}))
ORDER = [("scunet", "SCUNet-denoised images", "img"), ("nlm", "Non-local-means images", "img"),
         ("v21f", "Hunyuan3D-2.1, floors removed", "model")]
for key, label, kind in ORDER:
    for a in R["arms"]:
        if a["key"] == key:
            arms.append(dict(label=label, seed_label=SEED[a["seed"]], kind=kind, ref=False, **{k: a[k] for k in ("a", "b", "diff", "lo", "hi", "better", "worse", "n")}))
raw = [a for a in R["arms"] if a["key"] == "v21"]

# ---- 2.1 by category and product
prods = R["products"]
def b_of(p):  # the 2.1 result shown: floors removed, seed A
    return p.get("v21f") or p.get("v21")
cats = []
for c, a in R["cats"]["run5"].items():
    cats.append(dict(name=c, a=a, b=(R["cats"].get("v21f") or R["cats"].get("v21") or {}).get(c), b2=(R["cats"].get("v21f_s22") or {}).get(c)))
cats = [c for c in cats if c["b"] is not None]
items = []
for p in prods:
    b = b_of(p)
    if not b or "run5" not in p: continue
    b2 = p.get("v21f_s22") or p.get("v21_s22")
    items.append(dict(name=p["name"], slug=p["slug"], listing=p["listing"], truth_rel=p["truth_rel"], mismatch=p["mismatch"],
                      photo=f"assets/input5/{p['slug']}.jpg", input_note=p["input"],
                      a=dict(rel=p["run5"]["rel"], rrmse=p["run5"]["rr"], mesh=f"assets/mesh/{p['slug']}-run5.json"),
                      b=dict(rel=b["rel"], rrmse=b["rr"], mesh=f"assets/mesh/{p['slug']}-v21.json"),
                      b2=b2["rr"] if b2 else None, b_tex=bool(TEXTURED.get(p["slug"]))))

# ---- textures
TL = [t for t in R["tex"]]
tex = dict(head=["Variant", "What it is", "LPIPS (lower is closer)", "SSIM", "PSNR (dB)", "Far-side detail"],
           rows=[[t["v"], t["label"], f"{t['lpips']:.3f}", f"{t['ssim']:.3f}", f"{t['psnr']:.2f}", f"{t['sharp']:.1f}"] for t in TL],
           labels=["Input image"] + [t["v"] for t in TL],
           strips=[dict(name=p.replace("-", "#", 1), src=f"assets/tex/{p}.jpg",
                        alt=f"{p.replace('-', '#', 1)} textured seven ways, seen from the photo's angle and from behind") for p in R["tex_products"]])

D = dict(arms=arms, arms_raw=raw,
         cleanup=R["cleanup"],
         v21=dict(label_a="Run 5 (Hunyuan3D-2)", label_b="Hunyuan3D-2.1", cats=cats, items=items),
         tex=tex, depth=R["depth"]["cats"])
D["seed_avg"] = [dict(label=l, v=R["seed_avg"][k]) for k, l in
                 (("one_seed", "One seed (the mean of three single-seed runs)"), ("avg_of_2", "Average of two seeds"),
                  ("avg_of_3", "Average of three seeds"), ("median_of_3", "Median of three seeds"))]
D["text"], D["facts"] = make_text(R, D)

data = json.dumps(D, separators=(",", ":")).replace("</", "<\\/")
html = (HERE / "page/head.part").read_text() + "\n" + (HERE / "page/body.part").read_text().replace("__DATA__", data)
(HERE / "page/index.html").write_text(html)
print("wrote page/index.html", len(html) // 1024, "KB;", len(items), "products,", len(arms), "arms")
