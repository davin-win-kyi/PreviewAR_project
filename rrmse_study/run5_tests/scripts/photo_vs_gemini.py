"""Original listing photo vs run 3's Gemini redraw of it: RRMSE of the meshes, same seeds, same settings."""
import json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score5 import TRUTH, rrmse, rel, load_old, load

R5 = Path(__file__).resolve().parent
old = load_old()
new = load([R5 / "runs/photo_april.out.jsonl", R5 / "runs/base.out.jsonl"])
rows = []
for (n, v, s), e in new.items():
    if not v.startswith("photo"):
        continue
    g = old.get((n, "prep", 11)) if s == 11 else new.get((n, "base", 22))
    if g is None:
        continue
    rows.append({"name": n, "seed": s, "photo": rrmse(e, TRUTH[n]), "gemini": rrmse(g, TRUTH[n]),
                 "photo_rel": [round(x, 3) for x in rel(e)], "gemini_rel": [round(x, 3) for x in rel(g)],
                 "truth_rel": [round(x, 3) for x in rel(TRUTH[n])]})
by = {}
for r in rows:
    by.setdefault(r["name"], []).append(r)
print(f"{'product':11s} {'gemini':>7s} {'photo':>7s}   truth / gemini mesh / photo mesh (mean of seeds)")
for n, rs in sorted(by.items()):
    g = st.mean(r["gemini"] for r in rs); p = st.mean(r["photo"] for r in rs)
    print(f"{n:11s} {g:7.2f} {p:7.2f}   {rs[0]['truth_rel']} / {rs[0]['gemini_rel']} / {rs[0]['photo_rel']}")
if by:
    G = [st.mean(r["gemini"] for r in rs) for rs in by.values()]
    P = [st.mean(r["photo"] for r in rs) for rs in by.values()]
    print(f"mean over {len(by)} products: gemini {st.mean(G):.2f}%  original photo {st.mean(P):.2f}%  (photo better on {sum(p < g for p, g in zip(P, G))})")
json.dump(rows, open(R5 / "photo_vs_gemini.json", "w"), indent=1)
