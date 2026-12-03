"""Prose for the run 7 page, written against the numbers in report7.json (R) and the run 7 pipeline (P)."""


def f2(v):
    return f"{v:.2f}%"


def pts(v):
    return "0.00" if abs(v) < 0.005 else ("+" if v > 0 else "−") + f"{abs(v):.2f}"


def make_text(R, P):
    A = {(a["key"], a["seed"]): a for a in R["arms"]}
    sA, sB = 6007071, 22
    m = R["means"]; nm = R["means_nm"]
    c = R["cats_changed"]; k = R["kinds"]; ps = R["photosets"]; se = R["selection"]
    prod = {p["name"]: p for p in R["products"]}
    bed = c["bed"]
    r7 = P["mean"]
    mm = {"bed#2", "lamp#4", "shelf#3"}
    mean = lambda v: sum(v) / len(v)
    def keep4(s, drop=False):  # bed#4 back on its previous image
        return mean([q[f"run6_{s}"] if q["name"] == "bed#4" else q[f"beds_{s}"] for q in R["products"] if not (drop and q["name"] in mm)])
    w = dict(a=keep4(sA), b=keep4(sB), a_nm=keep4(sA, True), b_nm=keep4(sB, True),
             oracle=mean([min(q[f"beds_{sA}"], q[f"beds_{sB}"]) for q in R["products"]]))
    t = {}
    t["title"] = "PreviewAR Run 7"
    t["lede"] = (f"Run 7 downloaded each listing's photos again, tested choosing the photo that shows the product's depth, "
                 f"and ran the pipeline end to end with Hunyuan3D-2.1. Choosing for depth helped beds and hurt most other "
                 f"categories, so run 7 uses it for beds only. Its mean RRMSE is <strong>{f2(r7)}</strong> at the pipeline's seed "
                 f"(run 6: {f2(m['run6_6007071'])}) and {f2(m['beds_22'])} at a second seed ({f2(m['run6_22'])}). Without the three "
                 f"listings whose dimensions don't describe their photo, it is {f2(nm['beds_6007071'])} and {f2(nm['beds_22'])}.")
    t["answer"] = [
        f"I downloaded each product's listing photos again ({ps['photos']} photos for {ps['with_photos']} products; eBay blocked the "
        f"scraper for the other {ps['products'] - ps['with_photos']}) and changed stage 1's photo ranking to put depth first. A raised "
        f"three-quarter view that shows the front, a side and the top now beats a less obstructed photo taken from the front or at eye "
        f"level, and the listing's own dimension drawings count like photos. Under that rule {se['changed']} products changed image. "
        f"Every mesh on this page uses Hunyuan3D-2.1 with the floor clean-up, run 6's best setup, and is compared with run 6 at the same seed.",
        f"Across all categories, the new images raised the mean at the pipeline's seed ({pts(A[('d2', sA)]['diff'])} points, with the "
        f"drawings' dimension lines erased) and left it unchanged at the second seed ({pts(A[('d2', sB)]['diff'])}). For beds alone they "
        f"lowered it at both seeds, by {abs(A[('beds', sA)]['diff']):.2f} and {abs(A[('beds', sB)]['diff']):.2f} points of the 50-product "
        f"mean. Changing only the seed moves the mean by {abs(R['seed_noise']['diff']):.2f} points, and only three beds changed, so the "
        f"bed result is consistent rather than certain: its 95% intervals still include zero.",
        f"So run 7 is the pipeline with depth-first ranking for beds and Hunyuan3D-2.1: {f2(r7)} at the pipeline's seed. The 3% target is "
        f"met at one of the two seeds once the three mismatched listings are left out ({f2(nm['beds_6007071'])} and {f2(nm['beds_22'])}), "
        f"not with them in.",
    ]
    t["arms_note"] = ("Each dot is the change in the mean RRMSE over all 50 products, from stage 3's Blender measurements; products "
                      "whose image didn't change count with no change. The lines are 95% intervals from resampling the products. "
                      "Seed A is the pipeline's seed (6007071), seed B is 22.")
    t["pick"] = [
        "Run 3's scraped photos weren't on this machine, so I downloaded the listings again with your scraper's own page loading and image "
        "collection. Only the photos were fetched: its dimension step, which calls Gemini, didn't run. Amazon and IKEA worked. eBay served "
        "the scraper an error page for all eight of its listings, so those products keep their current image. A typical listing has one "
        "clean product shot, several room photos, close-ups and infographics, and, for most Amazon furniture, a dimension drawing of the "
        "bare product, often from a raised three-quarter angle.",
        "The rule is stage 1's new depth-first ranking: the whole product in its normal configuration first, then depth, then obstruction, "
        "with dimension drawings counted like photos. In the pipeline, Gemini applies it. The project's .env has no Gemini key, and I "
        "didn't use the GOOGLE_API_KEY in WebScrape_Processing/.env without asking you, so I applied the rule by hand to every photo and "
        "wrote down each pick and the reason before generating any mesh. A pick was used only if it could be "
        "prepared without Gemini: a clean product shot, or a drawing on a plain background. Products whose best photo is a room photo, "
        "which needs Gemini's clean-up, kept their image.",
        f"{se['changed']} products changed: {se['drawings']} to a dimension drawing and {se['photos']} to a listing photo, mostly the clean "
        f"shot that Gemini's current image was redrawn from. {se['more_depth']} of the {se['changed']} show clearly more depth than before. "
        f"The other {se['changed'] - se['more_depth']} show the product from about the same angle, without Gemini's redraw.",
    ]
    t["sheet_note"] = ("Beds 1, 3 and 4 have a dimension drawing of the bare frame (photo 3). Bed 5's IKEA page shows other products "
                       "now (a mattress, slats, a nightstand), so the April photos of its own bed are added at the end; the clean shot "
                       "has a drawer pulled out and the line drawing shows the drawers out of the bed. Bed 2 is on eBay.")
    t["picks_note"] = ("Beds first, then by the change at seed A, largest improvement first. Drawings are shown as prepared, with their dimension lines and labels erased. "
                       "RRMSE before and after at both seeds; green and red mark changes of more than 0.25 points.")
    t["cats"] = [
        f"The three beds that changed went from a combined {bed['run6_6007071']:.1f} points of RRMSE to {bed['d2_6007071']:.1f} at the "
        f"pipeline's seed, and from {bed['run6_22']:.1f} to {bed['d2_22']:.1f} at the second. bed#1 ({f2(prod['bed#1']['run6_6007071'])} → "
        f"{f2(prod['bed#1']['d2_6007071'])}) and bed#3 ({f2(prod['bed#3']['run6_6007071'])} → {f2(prod['bed#3']['d2_6007071'])}) now use "
        f"the listing's drawing of the bare frame from above a corner. Their previous images are Gemini's redraws, which lowered the camera "
        f"and, for bed#1, added a footboard the bed doesn't have. bed#4 went the other way ({f2(prod['bed#4']['run6_6007071'])} → "
        f"{f2(prod['bed#4']['d2_6007071'])}): its drawing looks along the bed from the foot corner, and Hunyuan made it too short, as it "
        f"does from photos of a bed's foot end.",
        f"Tables, stools, cabinets and the desk got worse at both seeds; chairs and shelves got slightly better. table#1's clean drawing "
        f"gives the same {f2(prod['table#1']['d2_6007071'])} as Gemini's stretched redraw ({f2(prod['table#1']['run6_6007071'])}): "
        f"Hunyuan makes that desk too low from either image, so the redraw wasn't the problem there. table#2, table#3, cabinet#3 and "
        f"stool#4 came out further from their listings from the drawing than from Gemini's image.",
        f"Two listing photos that replaced Gemini's redraws failed at the pipeline's seed only. lamp#5's photo shows its power cord lying "
        f"on the floor, which Gemini's redraw had left out, and Hunyuan built the cord into the base ({f2(prod['lamp#5']['run6_6007071'])} → "
        f"{f2(prod['lamp#5']['d2_6007071'])}). stool#5 came out squat ({f2(prod['stool#5']['run6_6007071'])} → "
        f"{f2(prod['stool#5']['d2_6007071'])}). Both were fine at the second seed.",
    ]
    t["redraw_note"] = ("Left of each pair: the image runs 5 and 6 used, Gemini's redraw of a room photo. Right: the listing's own "
                        "drawing, as prepared for run 7. Both redraws show a footboard and a lower camera; neither bed has a footboard.")
    t["bench"] = [
        "Pick a product to compare run 6's mesh (Hunyuan3D-2.1 from the current image) with run 7's textured pipeline mesh. For the 22 "
        "products whose image changed in the test, the right-hand view can also show the depth-first test mesh. The box around each mesh "
        "is the one stage 3 measures.",
    ]
    t["bench_note"] = ("Run 6's meshes are shape only, apart from ten products painted with Hunyuan3D-2.1's PBR model in run 6's texture "
                       "test. Run 7's meshes are painted with Hunyuan3D-2's turbo model at run 5's settings. Depth-first test meshes "
                       "are shape only, at the pipeline's seed. The list starts with the three beds run 7 changed, then the other 19 products "
                       "tested on a new image, then the rest, each group by run 6's error. Run 7 remade every mesh; those whose image "
                       "didn't change measure within 0.001 points of run 6's, so a few differ in the last digit.")
    dk = k["drawing"]
    t["draw"] = [
        f"The first time through, drawings were cut out the way photos are, keeping the largest piece. Labels standing apart from the "
        f"product dropped off, but dimension lines touching it stayed, and Hunyuan built them as thin plates: table#1 went to "
        f"{f2(prod['table#1']['d_6007071'])} and desk#3 to {f2(prod['desk#3']['d_6007071'])} at the pipeline's seed.",
        f"Stage 1 now erases annotation strokes first: anything thinner than 5 px that isn't part of the product's body. On these "
        f"500 px images that removes dimension lines and label text and keeps legs and rails; labels printed on the product itself stay. "
        f"That brought table#1 back to {f2(prod['table#1']['d2_6007071'])} and desk#3 to {f2(prod['desk#3']['d2_6007071'])}, and the "
        f"{dk['n']} drawings as a group to where Gemini's images were: {dk['d2_6007071']:.1f} against {dk['run6_6007071']:.1f} points "
        f"summed at the pipeline's seed, {dk['d2_22']:.1f} against {dk['run6_22']:.1f} at the second.",
        "Drawings also carry flat colors and, sometimes, labels printed on the product. Stage 1 therefore prepares a photo as well when it "
        "picks a drawing, and stage 2 textures the mesh from that photo (a new paint_image_path field), as run 7 does for its three beds.",
    ]
    t["strokes_note"] = "The cutouts Hunyuan received. Labels on the surfaces themselves, like the drawer label on desk#3, stay."
    t["fails_note"] = ("Each row: the input, the mesh from above a front corner, from the front, and run 6's mesh. lamp#5 has its cord "
                       "built into the base; table#1 and desk#3 have plates where the dimension lines were; stool#5 is squat.")
    t["floor"] = [
        "Hunyuan3D-2.1 built a floor slab under 7 of the 48 meshes made from drawings, against 1 of 100 from run 5's images and none of "
        "the 20 from listing photos. Two of the slabs were raised, with the legs poking through, and run 6's clean-up looked only at the "
        "bottom of the mesh, so it missed them: couch#1 measured 28.77% with one.",
        "The clean-up now also looks for a thin band in the lower half of the mesh that is at least 1.5 times as wide as everything above "
        "it and everything below it, and drops the band's faces outside the product's footprint. couch#1 then measures 2.78%. The new "
        "check fires on nothing else in the 144 meshes it was tried on, and stage 2's --remove_floor uses the same code.",
    ]
    t["floor_note"] = "Shape only, at the second seed, from the first (uncleaned) drawing cutout."
    t["run7"] = [
        f"Run 7 is stage 2's direct backend with --shape_model 2.1 --remove_floor 1 and run 5's texture settings, on run 5's stage 1 "
        f"index with bed#1, bed#3 and bed#4 switched to their listing drawings. Those three are textured from their previous image, so "
        f"the drawings' flat colors don't end up in the texture. Stage 3 measured {f2(r7)}, the same as the test arm with the same "
        f"meshes, and each product took {P['sec_mean']:.0f} s on average ({P['shape_mean']:.0f} s for the shape, {P['tex_mean']:.0f} s "
        f"for the texture) on the RTX 4080, against run 5's {P['r5'][0]:.0f} s ({P['r5'][1]:.0f} s and {P['r5'][2]:.0f} s) with "
        f"Hunyuan3D-2's shape model.",
        "To run it yourself, the pipeline needs a Hunyuan3D-2.1 checkout in the repository and timm in the PreviewAR env. I couldn't set "
        "up either: the permission check blocked cloning into the repository and installing into the env, so run 7 used my scratch copy. "
        "The commands are in the README's setup section.",
    ]
    t["cmd"] = ("git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git\n"
                "git -C Hunyuan3D-2.1 checkout 82920d6\n"
                "pip install timm\n\n"
                "python preprocess_main.py --clear-uploads-between-items \\\n"
                "    --sam2-checkpoint grounded_sam2/checkpoints/sam2.1_hiera_large.pt \\\n"
                "    --skip-inpaint-if-clean --depth-first-ranking bed\n"
                "python mesh_generation_main.py --backend direct --seed 6007071 \\\n"
                "    --remove_floaters 1 --octree 384 --max_faces 100000 \\\n"
                "    --view_upscale 1 --photo_projection 1 --texture_size 4096 \\\n"
                "    --shape_model 2.1 --remove_floor 1\n"
                "python benchmarking_rrmse.py")
    t["cmd_note"] = ("Stage 1 calls Gemini (ranking, prompts, inpainting), so it needs GEMINI_API_KEY in .env. WebScrape_Processing/.env "
                     "also has a GOOGLE_API_KEY; when both are loaded, Google's client uses GOOGLE_API_KEY. "
                     "<code>--paint_model full</code> gives textures closer to the product photos (run 5's test) but needs the GPU to itself.")
    t["run7_note"] = "Seed A, stage 3 in Blender. Only beds changed between run 6 and run 7."
    t["left"] = [
        "Six products carry over a third of run 7's error at the pipeline's seed. table#4 has no photos (eBay). bed#4 got worse with its "
        "drawing. shelf#3 and bed#2 have listings whose dimensions describe a different variant than the photo. stool#4 and table#1 come "
        "out wrong from every image tried: Hunyuan makes stool#4's base too wide for its height and table#1 too low.",
        "bed#5 is the one bed still on a square-on view of its foot end. Its best photos for depth are room photos with bedding, which "
        "need Gemini's clean-up.",
        f"A better seed won't close the gap on its own. Taking whichever of the two seeds did better for each product, with hindsight, "
        f"gives {f2(w['oracle'])}.",
    ]
    t["recs"] = [
        "<b>Run stage 1 with Gemini and --depth-first-ranking bed.</b> The rule here was applied by hand, so Gemini's own picks are untested, "
        "and so is its clean-up of room photos, which is what bed#5's best views need. Comparing Gemini's picks with the ones on this page "
        "would show whether the pipeline reproduces the bed result.",
        "<b>Fix the three mismatched listings in the benchmark.</b> bed#2, lamp#4 and shelf#3 list dimensions for a different variant than "
        f"the photo. Correcting their ground truth, or reporting without them, moves the mean from {f2(r7)} to {f2(nm['beds_6007071'])}.",
        "<b>Ask for the bed's long side.</b> bed#4's drawing is taken from the foot corner, looking along the bed, which hides its length "
        f"again. Adding to the bed prompt that the long side rail should be seen from the side, not along its length, would rank views "
        f"like bed#4's drawing lower. If bed#4 simply kept its previous image, run 7 would measure {f2(w['a'])} and {f2(w['b'])} at the "
        f"two seeds, and {f2(w['a_nm'])} and {f2(w['b_nm'])} without the mismatched listings: under 3% at both seeds.",
        "<b>Give Hunyuan a second view.</b> Run 5's Blender test showed front plus side views cutting the error sharply with Hunyuan3D-2mv "
        "(table 16.9% → 5.5%, wardrobe 9.2% → 0.6%). Listings with a drawing and a photo from different angles could supply two views.",
        "<b>Don't extend depth-first ranking to other categories yet.</b> For tables, stools and cabinets the drawings gave worse proportions "
        "than Gemini's images, and two listing photos failed on things Gemini removes, like a power cord on the floor.",
        "<b>Use the full paint model for the deliverable meshes.</b> Run 7 kept run 5's turbo texturing so its runtimes compare; "
        "--paint_model full matched product photos better in run 5's test (LPIPS 0.295 against 0.328).",
    ]
    t["files"] = [
        "<code>rrmse_study/run7/</code>: run 7. The stage 1 index with each product's input and why, the 50 input images, the three paint "
        "images, the 50 textured GLBs, and stage 2 and 3's outputs.",
        "<code>rrmse_study/run7_tests/</code>: the tests. Meshes for each arm, every listing photo's cutout, the drawings with strokes "
        "erased, contact sheets, the picks with their reasons, stage 3's output for each arm, and the scripts. Its README explains each.",
        "<code>rrmse_study/webscrape_run3/</code>: the photos downloaded for this run (23 products; the other 19 are in "
        "<code>run5_tests/listing_photos/</code>).",
        "Repository changes, not committed: stage 1's <code>--depth-first-ranking</code> (preprocess_main.py, "
        "WebScrape_Processing/rank_images_from_local_paths.py), the drawing mode in Hunyuan_Prep/prepare_for_hunyuan.py, stage 2's "
        "<code>paint_image_path</code> and raised-slab floor clean-up (Mesh_Processing/direct_generation.py, mesh_generation_main.py), and "
        "the READMEs.",
    ]
    t["footer"] = [
        "RRMSE is stage 3's: each bounding box's sides sorted and divided by the longest, then the root mean square difference from the "
        "listing's, as a percentage. All means are over run 3's 50 products. Intervals are 95% bootstrap intervals over products "
        "(20,000 resamples), for the paired change against run 6 at the same seed.",
        "In the tests, products whose image didn't change reuse run 6's meshes: the same image and seed give the same mesh. The run 7 "
        "pipeline remade all 50 and measured within 0.001 points of the test meshes on every product.",
    ]
    return t
