"""Depth-first photo choice for run 7 (fixed before any run 7 mesh was generated; no dimensions used).

For every product, the candidates are the current input ("C": the image run 5/6 used, usually Gemini's
redraw) and each listing photo whose cutout is a whole product of the right category (prep7.json) and
whose outline fits the product's shape (pose7.json: IoU >= 0.85 x the current input's fit).
Each candidate's camera comes from that outline fit:
    off  = degrees between the camera's direction and the nearest side of the product (0 = square-on, 45 = corner-on)
    elev = degrees above the product (0 = eye level of the product's middle)
    depth score S = min(off, 30)/30 + min(elev, 20)/20      (0..2; 2 = raised three-quarter view)
Pick: the highest S; candidates within 0.15 of it count as equal, and among those a listing photo beats
the current input (a redraw can change proportions), then the better outline fit wins.
-> results/select7.json"""
import json
from pathlib import Path
R7 = Path(__file__).resolve().parents[1]
sets = json.load(open(R7 / "results/photosets.json"))
prep = json.load(open(R7 / "results/prep7.json"))
pose = json.load(open(R7 / "results/pose7.json"))
FIT_REL, TIE = 0.85, 0.15


def off_axis(a):
    return abs(((a + 45) % 90) - 45)


def score(e, a):
    return min(off_axis(a), 30) / 30 + min(max(e, 0), 20) / 20


out = {}
for n, v in sets.items():
    P = pose.get(n, {})
    if "C" not in P:
        out[n] = {"pick": "C", "reason": "no photo set", "cands": {}}; continue
    rows = {str(r["k"]): r for r in prep.get(n, [])}
    iou_c = P["C"][0]
    cands = {}
    for k, (iou, e, a) in P.items():
        ok = k == "C" or iou >= FIT_REL * iou_c
        cands[k] = {"iou": iou, "elev": e, "azim": a, "off": round(off_axis(a), 1), "S": round(score(e, a), 3), "ok": ok,
                    "png": v["current"] if k == "C" else rows[k]["png"], "src": v["current"] if k == "C" else rows[k]["src"]}
    ok = {k: c for k, c in cands.items() if c["ok"]}
    best = max(c["S"] for c in ok.values())
    near = [k for k, c in ok.items() if c["S"] >= best - TIE]
    pick = sorted(near, key=lambda k: (k == "C", -ok[k]["iou"]))[0]
    sc = cands["C"]["S"]
    if pick == "C":
        reason = "current input already shows the most depth"
    elif cands[pick]["S"] > sc + TIE:
        reason = "listing photo shows more depth than the current input"
    else:
        reason = "listing photo, same depth as the current input (no redraw)"
    out[n] = {"pick": pick, "reason": reason, "cands": cands}
(R7 / "results/select7.json").write_text(json.dumps(out, indent=1))
for n, o in out.items():
    c = o["cands"].get(o["pick"], {})
    print(f"{n:11s} pick {o['pick']:>2s}  S {c.get('S', '-')!s:5s} (C: {o['cands'].get('C', {}).get('S', '-')!s:5s})  {o['reason']}")
print(sum(o["pick"] != "C" for o in out.values()), "products change input")
