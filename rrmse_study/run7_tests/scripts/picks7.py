"""Run 7's photo choices: stage 1's depth-first ranking rule (WebScrape_Processing/rank_images_from_local_paths.py,
_depth_first_instruction + _apply_depth_first) applied by hand to each product's listing photos, written down
before any run 7 mesh was generated. No dimensions were looked at.

Per product: the photo the rule picks among ALL listing photos (gates: whole product, normal configuration,
in frame, not heavily covered; then most depth, then least obstruction). The test can use the pick only if it
can be prepared without Gemini, as stage 1 does with --depth-first-ranking: a clean product shot, or a drawing
on a plain background whose cutout doesn't touch the frame. Otherwise the product keeps its current input.
-> results/select7_manual.json in select7.json's format."""
import json
from pathlib import Path
R7 = Path(__file__).resolve().parents[1]
sets = json.load(open(R7 / "results/photosets.json"))
# name: (photo k, kind, depth vs current input, note)
PICKS = {
    "bed#1": (3, "drawing", "more", "raised three-quarter drawing of the bare frame; current input is Gemini's eye-level redraw with a footboard the bed doesn't have"),
    "bed#3": (3, "drawing", "same", "raised three-quarter drawing of the bare frame; current input is Gemini's redraw from a similar angle"),
    "bed#4": (3, "drawing", "more", "raised three-quarter drawing of the bare frame; current input is Gemini's near-eye-level redraw with a footboard the bed doesn't have"),
    "table#1": (4, "drawing", "more", "drawing of the bare desk from slightly above a front corner; current input is Gemini's redraw, much longer for its height than the listing photos"),
    "table#2": (3, "drawing", "same", "raised three-quarter drawing; current input is Gemini's redraw from a similar angle"),
    "table#3": (3, "drawing", "more", "raised three-quarter drawing; current input is Gemini's redraw from lower"),
    "stool#4": (2, "drawing", "same", "three-quarter drawing; current input is Gemini's redraw from a similar angle"),
    "stool#5": (1, "photo", "same", "the listing's clean shot that Gemini's redraw came from"),
    "chair#1": (1, "photo", "same", "the listing's clean three-quarter shot instead of Gemini's redraw"),
    "chair#2": (5, "photo", "same", "the listing's clean three-quarter shot instead of Gemini's redraw"),
    "chair#5": (1, "photo", "same", "the listing's clean shot that Gemini's redraw came from"),
    "couch#1": (3, "drawing", "more", "raised three-quarter drawing; current input is Gemini's eye-level redraw"),
    "couch#4": (1, "photo", "same", "the listing's clean three-quarter shot that Gemini's redraw came from"),
    "desk#3": (3, "drawing", "same", "raised three-quarter drawing; current input is Gemini's redraw from a similar angle"),
    "lamp#5": (1, "photo", "same", "the listing's clean shot that Gemini's redraw came from"),
    "shelf#1": (4, "drawing", "same", "the listing drawing Gemini's redraw came from (person silhouette and labels dropped)"),
    "shelf#2": (4, "drawing", "same", "the listing drawing Gemini's redraw came from (person silhouette and labels dropped)"),
    "shelf#3": (1, "photo", "same", "the listing's clean three-quarter shot instead of Gemini's redraw"),
    "wardrobe#3": (1, "photo", "more", "the listing's clean shot, a little more to the side than Gemini's near-front redraw"),
    "wardrobe#4": (1, "photo", "same", "the listing's clean shot that Gemini's redraw came from"),
    "cabinet#3": (3, "drawing", "more", "raised three-quarter drawing; current input is a near-front listing photo"),
    "cabinet#5": (1, "photo", "same", "the listing's clean shot that Gemini's redraw came from"),
}
KEEP = {
    "bed#5": "the rule's pick is a room photo with bedding (the clean shot has a drawer pulled out, the line drawing shows the drawers out): needs Gemini",
    "couch#2": "the rule's pick is a room photo (the angled ones have people on the couch): needs Gemini",
    "couch#3": "the rule's pick is a room photo with cushions: needs Gemini",
    "desk#1": "the rule's pick is a drawing whose labels reach the frame edge: stage 1 would send it to Gemini",
    "desk#2": "the rule's pick is a drawing whose labels reach the frame edge: stage 1 would send it to Gemini",
    "lamp#1": "no photo on a plain background: needs Gemini",
    "lamp#2": "the rule's pick is a room photo: needs Gemini",
    "lamp#3": "the rule's pick is a studio shot on grey: needs Gemini",
    "wardrobe#1": "the drawings show the doors open; the rule's pick is a room photo: needs Gemini",
    "wardrobe#2": "the drawings show the doors open; the rule's pick is a room photo: needs Gemini",
    "cabinet#1": "the rule's pick is the listing photo already in use",
    "cabinet#2": "the rule's pick is the listing photo already in use",
    "stool#1": "the rule's pick is the listing photo already in use", "stool#2": "the rule's pick is the listing photo already in use",
    "stool#3": "the rule's pick is the listing photo already in use", "chair#3": "the rule's pick is the listing photo already in use",
    "chair#4": "the rule's pick is the listing photo already in use", "couch#5": "the rule's pick is the listing photo already in use",
    "desk#5": "the rule's pick is the listing photo already in use", "shelf#5": "the rule's pick is the listing photo already in use",
}
out = {}
for n, v in sets.items():
    if n in PICKS:
        k, kind, depth, note = PICKS[n]
        png = str(R7 / "prep" / n.replace("#", "-") / f"{k:02d}.png")
        assert Path(png).exists(), png
        out[n] = {"pick": str(k), "kind": kind, "depth": depth, "reason": note,
                  "cands": {"C": {"png": v["current"]}, str(k): {"png": png, "src": v["photos"][k - 1]}}}
    else:
        why = KEEP.get(n, "no photos (eBay blocked the scraper)")
        out[n] = {"pick": "C", "kind": None, "depth": None, "reason": why, "cands": {"C": {"png": v["current"]}}}
(R7 / "results/select7_manual.json").write_text(json.dumps(out, indent=1))
print(sum(o["pick"] != "C" for o in out.values()), "change;", sum(o.get("depth") == "more" for o in out.values()), "with more depth")
