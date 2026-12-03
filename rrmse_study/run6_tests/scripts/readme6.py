"""Fill the results table in run6_tests/README.md and add a Run 6 section to rrmse_study/README.md."""
import json
from pathlib import Path
RS = Path("/home/davin123/PreviewAR_project/rrmse_study")
R = json.load(open("report6.json"))
S = {6007071: "A", 22: "B"}
LAB = {"scunet": "SCUNet-denoised images", "nlm": "Non-local-means images", "v21": "Hunyuan3D-2.1, as generated",
       "v21f": "Hunyuan3D-2.1, floors removed"}
rows = ["| Test | Seed | Mean RRMSE | Run 5's setup, same seed | Change (points) | 95% interval |", "|---|---|---|---|---|---|"]
sn = R["seed_noise"]
rows.append(f"| A different seed only | B vs A | {sn['a']:.2f}% | {sn['b']:.2f}% | {sn['diff']:+.2f} | {sn['lo']:+.2f} to {sn['hi']:+.2f} |")
for key in ("scunet", "nlm", "v21", "v21f"):
    for a in R["arms"]:
        if a["key"] == key:
            rows.append(f"| {LAB[key]} | {S[a['seed']]} | {a['a']:.2f}% | {a['b']:.2f}% | {a['diff']:+.2f} | {a['lo']:+.2f} to {a['hi']:+.2f} |")
cl = {c["key"]: c for c in R["cleanup"]}
extra = [
    "",
    "Mesh clean-up on run 5's 50 meshes (no regeneration): as generated 4.34%; Taubin smoothing {:.2f}%; ignoring the outermost 0.1% of the surface {:.2f}%; "
    "straightening {:.2f}%; keeping only the largest piece {:.2f}%. Averaging the proportions of three seeds: {:.2f}% → {:.2f}%.".format(
        cl["rr_sm"]["all"], cl["rr_trim0.1"]["all"], cl["rr_yaw"]["all"], cl["rr_big"]["all"], R["seed_avg"]["one_seed"], R["seed_avg"]["avg_of_3"]),
    "",
    f"Depth Pro probe (a box around Depth Pro's 3D points for the product's pixels): {R['depth']['all']:.2f}% against Hunyuan's {R['depth']['run5']:.2f}%.",
    "",
    "Texture, ten products, LPIPS against the photo from its angle (lower is closer): " +
    ", ".join(f"{t['v']} {t['lpips']:.3f}" for t in R["tex"]) + ". T6 is Hunyuan3D-2.1's PBR paint model.",
    "",
    f"Stage 3 (Blender) on the main arms: " + ", ".join(f"{k} {v:.2f}%" for k, v in sorted(R["stage3"].items())) + ".",
]
p = RS / "run6_tests/README.md"; s = p.read_text()
p.write_text(s.replace("__RESULTS_TABLE__", "\n".join(rows + extra)))

two = R["two_seed_mean"]
sec = f"""
## Run 6

| | Seed A (run 5's) | Seed B |
|---|---|---|
| Hunyuan3D-2 (run 5's setup) | {R['control']['6007071']:.2f}% | {R['control']['22']:.2f}% |
| Hunyuan3D-2.1, floors removed | {next(a['a'] for a in R['arms'] if a['key'] == 'v21f' and a['seed'] == 6007071):.2f}% | {next(a['a'] for a in R['arms'] if a['key'] == 'v21f' and a['seed'] == 22):.2f}% |
| Hunyuan3D-2.1, without the 3 listing mismatches | {next(a['mean_ok'] for a in R['arms'] if a['key'] == 'v21f' and a['seed'] == 6007071):.2f}% | {next(a['mean_ok'] for a in R['arms'] if a['key'] == 'v21f' and a['seed'] == 22):.2f}% |

Run 6 tested denoising and Hunyuan3D-2.1 on run 5's input images and settings; see `run6_tests/`. Denoising the images (SCUNet, non-local means) and cleaning up Hunyuan3D-2's meshes (smoothing, trimming, straightening, seed averaging) stayed within seed noise. Hunyuan3D-2.1's shape model lowered the mean at both seeds (two-seed mean {two['origf']:.2f}% → {two['v21f']:.2f}%), mostly on beds (14.6% → about 8%), once a floor slab it built under couch#3 was cut off. Stage 2 has `--shape_model 2.1 --remove_floor 1` for it. Its PBR paint model was no better than Hunyuan3D-2's on the texture tests and painted a dark cabinet solid black.
"""
p = RS / "README.md"; s = p.read_text()
if "## Run 6" not in s:
    s = s.replace("| `run5_tests/` | The tests behind run 5; see its README. |",
                  "| `run5_tests/` | The tests behind run 5; see its README. |\n| `run6_tests/` | Run 6's tests: denoising, Hunyuan3D-2.1 and its floor clean-up; see its README. |")
    p.write_text(s.rstrip("\n") + "\n" + sec)
print("\n".join(rows))
