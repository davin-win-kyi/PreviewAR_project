"""Prose for the second-view page, written against the numbers in report8.json (R)."""

PL = {"bed": "beds", "cabinet": "cabinets", "chair": "chairs", "couch": "couches", "desk": "desks", "lamp": "lamps",
      "shelf": "shelves", "stool": "stools", "table": "tables", "wardrobe": "wardrobes"}

FLAGS = {
    "cabinet#1": "Side view drawn as two separate units",
    "table#1": "Gemini kept the stretch of run 7's input (a Gemini redraw)",
}


def f2(v):
    return f"{v:.2f}%"


def pts(v):
    return "0.00" if abs(v) < 0.005 else ("+" if v > 0 else "−") + f"{abs(v):.2f}"


def make_text(R):
    A, B = 6007071, 22
    m = R["means"]; nm = R["means_nm"]; P = R["products"]
    V = {(r["arm"], r["seed"]): r for r in R["vs_run7"]}
    S = {r["key"]: r for r in R["steps"]}
    gA, gB = V[("gmv", A)], V[("gmv", B)]
    g = R["gemini"]
    side_view, model, front = S["side_view"], S["model"], S["front_image"]
    cats = R["cats"]
    bed_r7 = cats["bed"]["run7_6007071"]; bed_mv = cats["bed"]["gmv_6007071"]
    t = {"title": "PreviewAR Second View"}
    t["lede"] = (f"Can Hunyuan build better proportions from two views of a product than from one? Only 2 of the 50 listings show "
                 f"their product from the side, so Gemini drew every product straight from the front and from the side, and "
                 f"Hunyuan3D-2mv, Hunyuan's multi-view model, built the mesh from both. The proportions got worse: "
                 f"<strong>{f2(m['gmv_6007071'])}</strong> mean RRMSE at the pipeline's seed against run 7's {f2(m['run7_6007071'])}, "
                 f"and {f2(m['gmv_22'])} against {f2(m['run7_22'])} at a second seed. The pipeline stays as run 7 has it.")
    t["answer"] = [
        f"At the pipeline's seed the front and side views raised the mean by {gA['diff']:.2f} points (95% interval {pts(gA['lo'])} to "
        f"{pts(gA['hi'])}): {gA['worse']} products got worse by more than a quarter of a point and {gA['better']} got better. At the second "
        f"seed the change was {pts(gB['diff'])} points ({pts(gB['lo'])} to {pts(gB['hi'])}). Changing only the seed moves run 7's mean by "
        f"{abs(R['seed_noise']['diff']):.2f} points, so this is well beyond noise.",
        f"Beds failed worst: their mean went from {f2(bed_r7)} to {f2(bed_mv)}. Hunyuan3D-2mv made every bed far too wide for its length, "
        f"three of them almost square, although Gemini's side views show the long side rails. Some products did improve, such as couch#3 "
        f"({f2(P['couch#3']['run7_6007071'])} → {f2(P['couch#3']['gmv_6007071'])}) and desk#4 ({f2(P['desk#4']['run7_6007071'])} → "
        f"{f2(P['desk#4']['gmv_6007071'])}). But the gains can't be told apart from the losses without the listing's dimensions. Picking "
        f"the better mesh of the two for every product, with hindsight, would give {f2(R['hindsight_best'])}, about what picking the "
        f"better of two seeds gives (2.98%).",
    ]
    t["arms_note"] = ("Each dot is the change in the mean RRMSE over all 50 products against run 7's meshes at the same seed, from "
                      "stage 3's Blender measurements. Lines are 95% intervals from resampling the products. Seed A is the "
                      "pipeline's seed (6007071), seed B is 22.")
    t["h_why"] = "The straight-on front view costs the most"
    t["why"] = [
        "Three things change at once between run 7 and the front-and-side meshes: the input image (Gemini's front view instead of run 7's "
        "image), the model (Hunyuan3D-2mv instead of Hunyuan3D-2.1) and the extra side view. Two more arms at the pipeline's seed take "
        "them one at a time.",
        f"Giving Hunyuan3D-2.1 Gemini's front view instead of run 7's image raised the mean by {front['diff']:.2f} points "
        f"({f2(front['b'])} → {f2(front['a'])}, 95% interval {pts(front['lo'])} to {pts(front['hi'])}). Switching to Hunyuan3D-2mv "
        f"with that same front view changed it by {pts(model['diff'])}, within noise ({pts(model['lo'])} to {pts(model['hi'])}). "
        f"Adding the side view then lowered it by {abs(side_view['diff']):.2f} ({f2(side_view['b'])} → {f2(side_view['a'])}, "
        f"{pts(side_view['lo'])} to {pts(side_view['hi'])}), with {side_view['better']} products better and {side_view['worse']} worse.",
        "So the side view does help, but it can't make up for the front view. Hunyuan3D-2mv's views have fixed angles, so its front "
        "view has to be straight-on, and a straight-on view hides the product's depth: the reason square-on photos had about twice the "
        "error in run 5's tests. Run 7's images are mostly raised three-quarter views, which show the front, a side and the top at once. "
        "A drawn side view also holds only what Gemini can infer from the same photo Hunyuan sees.",
    ]
    t["steps_note"] = ("Each row compares two arms at the pipeline's seed, paired over the 50 products: run 7 → Gemini's front view "
                       "with Hunyuan3D-2.1 → Gemini's front view with Hunyuan3D-2mv → front and side views with Hunyuan3D-2mv.")
    r2 = {s: P["chair#2"][f"lmv_{s}"] - P["chair#2"][f"lmv1_{s}"] for s in (A, B)}
    r3 = {s: P["chair#3"][f"lmv_{s}"] - P["chair#3"][f"lmv1_{s}"] for s in (A, B)}
    t["real"] = [
        "Listings rarely photograph furniture straight from the side. Of the 42 listings with photos, only chair#2 and chair#3 have a "
        "true side view, both inside a dimension graphic next to a front view. stool#2's graphic looks similar, but its second view "
        "shows the stool folded flat. Even if both chairs became perfect, the 50-product mean would fall by at most 0.16 points.",
        f"Both chairs were cut out of their graphics with stage 1's drawing mode, which erases the dimension lines. With "
        f"Hunyuan3D-2mv, adding the real side view to the real front view lowered the error every time: by {abs(r2[A]):.2f} and "
        f"{abs(r2[B]):.2f} points for chair#2 and by {abs(r3[A]):.2f} and {abs(r3[B]):.2f} for chair#3, at the two seeds. "
        f"But only chair#3 at seed B ended up better than run 7, and Hunyuan3D-2.1 from chair#3's real front view alone did better "
        f"than either.",
    ]
    t["realimgs_note"] = "As prepared for Hunyuan: dimension lines erased. chair#3's labels printed over the chair stay."
    t["real_note"] = ("RRMSE at each seed. Run 7 used each chair's listing photo, a three-quarter view. Both side views face right, "
                      "so they went into Hunyuan3D-2mv's right-side slot. All columns but run 7 use the real views.")
    t["views"] = [
        f"For each product Gemini got run 7's input image and the category, never the listing's dimensions. One call asked for the "
        f"product straight from the front at eye level, as an orthographic product view; a second call got the input and that front "
        f"view and asked for the product turned 90°. That's {g['calls']} images from gemini-3-pro-image, the model stage 1 already "
        f"uses, about {g['sec_mean']:.0f} s each and about ${g['usd']:.0f} in all at Google's list price. Every view was then cut out "
        f"with stage 1's preparation step.",
        "Most views look right: the same product, square to the camera, in plausible proportions. Three kinds of problem showed up. "
        "Eight side views are partly three-quarter views that show some of the front as well, which makes the product look deeper. "
        "Gemini turned the product to the right in six side views, although asked for the left; those went into Hunyuan3D-2mv's "
        "right-side slot. And Gemini copies what the input shows: table#1's input is an older Gemini redraw that stretched the desk, "
        "and the new views keep the stretch.",
    ]
    t["cards_note"] = ("Each card: run 7's input, then Gemini's front and side views as prepared for Hunyuan, and the RRMSE at the "
                       "pipeline's seed, run 7 → front and side views. Green and red mark changes of more than 0.25 points.")
    ch = {c: cats[c]["gmv_6007071"] - cats[c]["run7_6007071"] for c in cats}
    worst = sorted(ch, key=lambda c: -ch[c])[:3]
    flat = [c for c in cats if abs(ch[c]) <= 0.1]
    t["h_cats"] = f"{PL[worst[0]].capitalize()}, {PL[worst[1]]} and {PL[worst[2]]} lost the most; lamps improved a little"
    tq = R["threeq"][f"s{A}"]
    tq_nobed = [n for n in P if P[n]["side_three_quarter"] and not n.startswith("bed#")]
    d_nobed = sum(P[n]["gmv_6007071"] - P[n]["run7_6007071"] for n in tq_nobed) / len(tq_nobed)
    t["cats"] = [
        f"At the pipeline's seed, lamps improved by {abs(ch['lamp']):.2f} points on average, and "
        + " and ".join(PL[c] for c in flat) + " stayed within a tenth of a point. The other "
        + f"{sum(ch[c] > 0.1 for c in cats)} categories got worse: " + ", ".join(
            f"{PL[c]} {f2(cats[c]['run7_6007071'])} → {f2(cats[c]['gmv_6007071'])}" for c in worst) + ".",
        f"The partly three-quarter side views aren't the cause. The {tq['clean']['n']} products with clean side views lost "
        f"{tq['clean']['diff']:.2f} points on average. The {tq['threeq']['n']} with partly three-quarter views lost "
        f"{tq['threeq']['diff']:.2f}, but only because of bed#2 and bed#3; the other {len(tq_nobed)} "
        + (f"improved by {abs(d_nobed):.2f}." if d_nobed < 0 else f"lost {d_nobed:.2f}."),
    ]
    t["prods_note"] = "Hover a row for both seeds. The tables add the two single-view arms at the pipeline's seed."
    t["bench"] = [
        "Pick a product to compare run 7's textured mesh with the mesh Hunyuan3D-2mv built from Gemini's front and side views. The "
        "box around each mesh is the one stage 3 measures. The list starts with the largest improvement.",
    ]
    t["bench_note"] = ("Front-and-side meshes are shape only, at the pipeline's seed, with stage 2's floater removal, 100,000 faces and "
                       "floor clean-up. The table under the meshes adds the two single-view arms.")
    t["recs"] = [
        "<b>Keep run 7's setup.</b> A second view drawn by Gemini made the proportions worse at both seeds, so the pipeline doesn't "
        "use it, and no pipeline code changed for this test.",
        "<b>Don't count on listings for second views.</b> Only 2 of the 50 listings show the product from the side, and Hunyuan3D-2mv "
        "beat run 7 on only one of their four meshes.",
        f"<b>The route under 3% is still run 7's.</b> Fixing the three mismatched listings (bed#2, lamp#4, shelf#3) and keeping "
        f"bed#4 on its previous image would give about 2.91% and 2.76% at the two seeds. Stage 1's ranking prompt could get there for "
        f"bed#4 by asking for a view of the bed's long side. Test that with Gemini running stage 1.",
        "<b>Revisit multiple views only with a model that takes a three-quarter view.</b> Hunyuan3D-2mv's fixed view angles rule out the raised three-quarter view that run 7 relies on, and it is built on Hunyuan3D-2's older shape model. A model that accepts views from any angle, or a multi-view version of Hunyuan3D-2.1, would be worth this test again, with real listing views first.",
        f"<b>Don't use the second view to choose between meshes either.</b> With hindsight the better of the two meshes for each "
        f"product gives {f2(R['hindsight_best'])}, but choosing needs the listing's dimensions, and those are what the benchmark measures.",
    ]
    t["files"] = [
        "<code>rrmse_study/run8_tests/</code>: this test. Gemini's views as returned and as prepared, the real chair views, "
        "the meshes for every arm, stage 3's output for each arm, the numbers on this page (<code>results/report8.json</code>) "
        "and the scripts. Its README explains each.",
        "No repository code changed for this test; the pipeline is run 7's.",
    ]
    t["footer"] = [
        "RRMSE is stage 3's: each bounding box's sides sorted and divided by the longest, then the root mean square difference from "
        "the listing's, as a percentage. Means are over run 3's 50 products. Intervals are 95% bootstrap intervals over products "
        "(20,000 resamples) for the paired change.",
        "Run 7's numbers here are its test meshes (shape only), which measured within 0.001 points of the run 7 pipeline on every "
        "product. All meshes in this test use run 5's settings: 30 steps, guidance 5, octree 384, floaters removed, 100,000 faces, "
        "floor clean-up.",
    ]
    return t
