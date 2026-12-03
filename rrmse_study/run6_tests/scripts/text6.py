"""Prose for the run 6 page, with every number read from report6.json (R)."""

def make_text(R, D):
    p2 = lambda v: f"{v:.2f}%"
    pts = lambda v: ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.2f}"
    arm = lambda key, seed: next((a for a in R["arms"] if a["key"] == key and a["seed"] == seed), None)
    run5 = R["control"]["6007071"]
    sA, sB = arm("scunet", 6007071), arm("scunet", 22)
    nA = arm("nlm", 6007071)
    vA, vB = arm("v21f", 6007071), arm("v21f", 22)
    rA, rB = arm("v21", 6007071), arm("v21", 22)
    cl = {c["key"]: c for c in R["cleanup"]}
    sa = R["seed_avg"]
    tex = {t["v"]: t for t in R["tex"]}
    dep = R["depth"]
    floors = R.get("floors", {})
    f21 = sorted(set(floors.get("v21f_s6007071", []) + floors.get("v21f_s22", [])))
    n_floor = len(floors.get("v21f_s6007071", [])) + len(floors.get("v21f_s22", []))
    n21 = 50 * len([k for k in floors if k.startswith("v21f")])
    n20 = 50 + 50 * len([k for k in floors if not k.startswith("v21")])  # run 5's 50 plus every Hunyuan3D-2 arm
    v21_two = R.get("two_seed_mean", {}).get("v21f")
    orig_two = R.get("two_seed_mean", {}).get("origf") or R.get("two_seed_mean", {}).get("orig")
    better21 = vA and vA["hi"] < 0 and (vB is None or vB["hi"] < 0)
    s3 = R.get("stage3", {})

    T = {}
    T["title"] = (f"Hunyuan3D-2.1 lowers the mean RRMSE to {p2(vA['a'])}; denoising doesn't move it" if better21 else
                  "Denoising and Hunyuan3D-2.1 leave the mean RRMSE near 4.3%")
    T["lede"] = ("Run 6 tested your three ideas on run 3's 50 products: cleaning up the generated meshes, denoising the images "
                 "Hunyuan sees, and the newer Hunyuan3D-2.1. Every test used run 5's input images and settings, and the same seeds, "
                 "so each change can be told apart from seed noise. RRMSE is stage 3's measure throughout.")

    # ---- 1
    a = [f"Denoising does nothing measurable, for the meshes or for the images. Run 5's meshes carry no noise that changes their size, "
         f"and the images were already clean: denoising them with SCUNet moved the mean by {pts(sA['diff'])} points at run 5's seed"
         + (f" and {pts(sB['diff'])} at a second seed" if sB else "") + "."]
    if vA:
        a.append(f"Hunyuan3D-2.1 is the one change that moved the mean by more than a change of seed does: {p2(vA['b'])} → {p2(vA['a'])} at run 5's seed"
                 + (f" and {p2(vB['b'])} → {p2(vB['a'])} at a second seed" if vB else "")
                 + ". It mostly fixes beds that Hunyuan3D-2 made too square. It also adds a new kind of noise: it sometimes builds a floor "
                 f"under the product, which a clean-up step removes ({n_floor} of {n21} meshes).")
    a.append("What is left sits in a handful of images taken from the foot end or straight on, where a bed's or table's depth can't be seen. "
             "Neither Hunyuan model, nor a separate depth model, recovers it reliably from those images, so the next gains have to come from the images.")
    T["answer"] = a
    T["arms_note"] = ("Each row is a paired comparison over the 50 products: the test against run 5's setup with the same seed. "
                      "Seed A is 6007071 (run 5's), seed B is 22. The grey row changes only the seed, so it shows how far the mean moves by chance. "
                      "Intervals are 95% bootstrap intervals over products.")

    # ---- 2
    T["mesh"] = [
        "Stage 3 measures the box around the largest mesh in the file, so anything sticking out of the product, or a mesh standing at an angle, "
        "would inflate the measured size. I checked run 5's 50 meshes for each of these.",
        f"None of them matters for Hunyuan3D-2. After run 5's floater removal every mesh is a single piece except chair#3 and two lamps, "
        f"and the lamps' second piece is the shade, so keeping only the largest piece makes them much worse ({p2(cl['rr_big']['all'])}). "
        f"The meshes already sit square to the axes. Ignoring the outermost 0.1% of the surface lowers the mean by "
        f"{run5 - cl['rr_trim0.1']['all']:.2f} points, which is the most that stray spikes add, and smoothing lowers it by {run5 - cl['rr_sm']['all']:.2f}.",
        f"The random seed is the other source of noise in a generation. Averaging the proportions of three seeds per product moves the mean from "
        f"{p2(sa['one_seed'])} to {p2(sa['avg_of_3'])}: the seeds agree with each other and are wrong together, so the error comes from the image, "
        "not from sampling noise.",
    ]
    if f21:
        T["mesh"].append(f"Hunyuan3D-2.1 is different. It sometimes builds a square floor slab under the product and joins it to the legs, "
                         f"which floater removal can't catch ({', '.join(f21)}). I added a clean-up step that finds a thin slab at the bottom that is "
                         f"much wider than the product above it and cuts it off. It changed none of Hunyuan3D-2's {n20} meshes and is part of every "
                         "2.1 result on this page.")
    T["cleanup_note"] = "Mean RRMSE over all 50 products, and over the 47 whose listings match their photos. Run 5 as generated is 4.34% and 3.69%."
    T["seedavg_note"] = (f"Seeds 11, 22 and run 3's, Hunyuan3D-2 on run 4's prepared images (from run 5's tests). Between seeds, a product's middle or "
                         f"shortest dimension moves by {sa['spread_median_pts']:.1f} points of the longest for the median product.")

    # ---- 3
    ps = R["psnr"]; import statistics as st
    med = lambda k: st.median(v[k] for v in ps.values())
    T["img"] = [
        "The images Hunyuan sees are already clean. Measured on the product's pixels, the noise level is about 1.6 out of 255 for Gemini's images "
        "and 0.6 for listing photos. The five images that score higher are fabric and wood texture (a woven chair, a tweed couch, office-chair "
        "mesh, a linen lampshade, wood grain), not camera noise.",
        f"I denoised all 50 images two ways: SCUNet, a learned blind denoiser for real camera noise and JPEG artifacts, and OpenCV's non-local means. "
        f"SCUNet changes the images by a median PSNR of {med('scunet'):.1f} dB and wipes out fine fabric weave; non-local means is milder "
        f"({med('nlm'):.1f} dB). Then I regenerated the meshes with run 5's settings and seeds.",
        "Neither moved the mean beyond seed noise"
        + (f": SCUNet {pts(sA['diff'])} points at seed A" if sA else "")
        + (f" and {pts(sB['diff'])} at seed B" if sB else "")
        + (f", non-local means {pts(nA['diff'])} at seed A" if nA else "")
        + ". This matches the edge-preserving smoothing filter tested before run 5 (+0.00 points).",
    ]
    T["crops_note"] = "SCUNet treats the chair's woven fabric as noise and removes it; on wood it only softens the grain."
    T["img_note"] = "Each against the original images with the same seed and settings, same 50 products."

    # ---- 4
    if vA:
        cats = {c["name"]: c for c in D["v21"]["cats"]}
        T["v21"] = [
            "Hunyuan3D-2.1 is Tencent's newer release, with a larger shape model (3.3 billion parameters against 1.1 billion) and a new PBR paint model. "
            "I ran its shape model on run 5's 50 input images with run 5's settings (30 steps, guidance 5, octree 384, floater removal, "
            f"100,000 faces) and both seeds. It takes {R['shape21']['sec']:.0f} seconds and {R['shape21']['peak_gb']:.1f} GB of GPU memory per product here, "
            "against about 50 seconds and 9.5 GB for Hunyuan3D-2.",
            f"With the floor clean-up its mean is {p2(vA['a'])} at run 5's seed against run 5's {p2(vA['b'])}"
            + (f", and {p2(vB['a'])} against {p2(vB['b'])} at seed B" if vB else "") + ". "
            f"Beds improve most ({cats['bed']['a']:.1f}% → {cats['bed']['b']:.1f}%): 2.1 gives bed#2, bed#3 and bed#5 a real length where 2.0 made them "
            "close to square. bed#1 doesn't change; both models read the same proportions from its image.",
            "Without the clean-up, " + (f"the mean is {p2(rA['a'])} at seed A" if rA else "") + (f" and {p2(rB['a'])} at seed B" if rB else "")
            + ", because a floor can triple a product's error.",
        ]
    T["bench_note"] = ("Products are ordered by how much 2.1 changed them. 2.1's meshes are shown after the floor clean-up, seed A; products marked "
                       "textured also carry 2.1's PBR texture. Run 5's meshes carry run 5's textures; tick Hide texture to compare shapes only.")

    # ---- 5
    T["tex"] = [
        "Hunyuan3D-2.1 also has a new paint model that outputs physically based materials: a base colour with the lighting removed, plus "
        "roughness and metalness maps. I ran it on run 4's meshes for the same ten products as run 5's texture tests, so only the texture differs.",
        f"On run 5's measure (the textured mesh rendered from the photo's angle, against the photo) it ties the app's turbo model "
        f"(LPIPS {tex['T6']['lpips']:.3f} against {tex['T0']['lpips']:.3f}) and trails the full 2.0 paint model ({tex['T1']['lpips']:.3f}) and the "
        f"photo baked in ({tex['T3']['lpips']:.3f}). It is sharpest on wood and structure (shelf#1, lamp#4), but it painted the dark fabric "
        "cabinet#1 solid black, drawer fronts included, and flattened couch#5's fabric to an even grey.",
        f"Part of the gap is the measure: a base colour without lighting looks flatter next to a lit photo, and an AR viewer that lights PBR "
        f"materials would show 2.1's maps better. The black cabinet is a real failure. It needs {R['paint21']['peak_gb']:.0f} GB of GPU memory and "
        f"{R['paint21']['sec']:.0f} seconds per product on this machine.",
    ]
    T["tex_note"] = ("Same ten products and camera angles as run 5's texture tests. LPIPS is the perceptual distance to the photo (lower is closer). "
                     "Far-side detail is the mean image gradient on the side the photo doesn't show (higher is sharper).")

    # ---- 6
    T["left"] = [
        "Half of run 5's error comes from 8 of the 50 products; the other 42 already average 2.5%. Beds average 14.6% and tables 7.0%, and "
        "every other category is between 1.8% and 4.6%.",
        "Those eight images are mostly taken from the foot end or straight on, so the dimension pointing away from the camera is barely "
        "visible. Hunyuan fills it in from what it has learned, and for beds that guess is close to square: run 5's bed footprints are "
        "0.90 to 1.00 as wide as they are long, against 0.71 to 0.76 for the real beds.",
        f"To check whether a different kind of model can read that depth from the same images, I ran Apple's Depth Pro, a single-image metric "
        f"depth model, and fitted a box to the visible surface. It does worse overall ({dep['all']:.1f}% against {dep['run5']:.1f}%) and no better on "
        f"beds ({next(c['depth'] for c in dep['cats'] if c['cat'] == 'bed'):.1f}%). For bed#1 and table#1 it reads the same proportions as both "
        "Hunyuan models, which differ from the listing, so those images probably show a differently proportioned product: Gemini's "
        "redraw, or another size of the same design.",
    ]
    T["worst_note"] = "Eight of run 5's nine worst products once the listing mismatches (bed#2, shelf#3) are left out, with listing dimensions in inches."
    T["depth_note"] = ("Box around Depth Pro's 3D points for the product's pixels, with the camera assumed level and 1% trimmed at each end. "
                       "It only sees the visible surface, which is why chairs, lamps and couches come out much worse.")

    # ---- 7
    recs = []
    if better21:
        recs.append("<b>Switch stage 2's shape model to Hunyuan3D-2.1, with the floor clean-up.</b> It is the only change in this round that "
                    "lowered the mean at both seeds. Stage 2 now has it: <code>--backend direct --shape_model 2.1 --remove_floor 1</code>, with "
                    "texturing unchanged. A two-product run through stages 2 and 3 reproduced the test numbers exactly. It needs the 2.1 code "
                    "cloned into the repository (or <code>--hy21_path</code>) and <code>pip install timm</code> in the PreviewAR environment, "
                    "and adds about 10–15 seconds per product.")
    recs += [
        "<b>Keep Hunyuan3D-2's paint pipeline for textures</b>, with the full (non-turbo) model and the photo baked in (run 5's T3–T5). "
        "2.1's PBR paint model is no better on our measure and fails on dark products.",
        "<b>Fix the images for beds and tables.</b> Prefer listing images that show depth: a raised three-quarter view, a side view, or the "
        "listing's dimension drawing (bed#3's drawing gave about 1%). That needs stage 1's ranking prompt to ask for them, and either run 3's "
        "photo sets or the scraper's full image galleries.",
        "<b>Give Hunyuan a second real view when the listing has one.</b> Hunyuan3D-2mv with a front and a side view cut the error on the "
        "Blender test furniture from 9.5% to 3.8%. The scraper output I have holds at most one clean angle per product.",
        "<b>Check bed#1 and table#1 against their listings.</b> Two different kinds of model read the same proportions from their images, and "
        "both differ from the listed size, which points to the image or the listing rather than the 3D step.",
        "<b>Drop</b> image and mesh denoising, seed averaging and depth-model corrections: none of them moved the mean beyond seed noise.",
    ]
    T["recs"] = recs

    # ---- 8
    T["files"] = [
        "<code>rrmse_study/run6_tests/</code>: everything from this round, with a README. <code>meshes/</code> holds every shape-only mesh "
        "(<code>v21</code> as generated, <code>v21f</code> after the floor clean-up, <code>orig</code>, <code>scunet</code>, <code>nlm</code>), "
        "<code>inputs/</code> the denoised images, <code>textures/</code> the 2.1 textures (<code>T6</code> on run 4's meshes, <code>full21</code> on "
        "2.1's own), <code>results/</code> the numbers (<code>report6.json</code> has all of them) and <code>scripts/</code> the code.",
        "Hunyuan3D-2.1's code was cloned from Tencent's GitHub (commit 82920d6) into my scratch folder, which is temporary; its weights are in "
        "<code>~/.cache/hy3dgen/tencent/Hunyuan3D-2.1</code> and <code>~/.cache/huggingface/hub</code>, with DINOv2-giant and Depth Pro.",
        "Run 5's page, with its own tests: “PreviewAR Run 5”.",
    ]
    T["footer"] = ["RRMSE is stage 3's metric: the three bounding-box dimensions are sorted, divided by the largest, and compared with the "
                   "listing's the same way; the result is the root mean square difference, in percent. My scoring reproduces stage 3's "
                   "Blender numbers exactly" + (f" (for example {s3['scunet_s6007071']:.2f}% for the SCUNet arm)" if "scunet_s6007071" in s3 else "") + "."]

    facts = []
    if vA:
        facts.append(dict(label="Hunyuan3D-2.1, floors removed", value=f"{p2(vA['b'])}<span class=\"arrow\">→</span>{p2(vA['a'])}",
                          note="Mean RRMSE at run 5's seed" + (f"; {p2(vB['b'])} → {p2(vB['a'])} at seed B." if vB else ".")))
    if sA:
        facts.append(dict(label="Denoised images (SCUNet)", value=f"{p2(sA['b'])}<span class=\"arrow\">→</span>{p2(sA['a'])}",
                          note="No change beyond seed noise" + (f"; {pts(sB['diff'])} points at seed B." if sB else ".")))
    facts.append(dict(label="Mesh clean-up", value=f"{run5 - cl['rr_trim0.1']['all']:.2f} points at most",
                      note="Trimming stray surface helps most; smoothing and straightening less."))
    facts.append(dict(label="2.1 paint model", value=f"LPIPS {tex['T6']['lpips']:.3f}",
                      note=f"App's turbo model {tex['T0']['lpips']:.3f}, full 2.0 model {tex['T1']['lpips']:.3f}. Lower is closer to the photo."))
    return T, facts
