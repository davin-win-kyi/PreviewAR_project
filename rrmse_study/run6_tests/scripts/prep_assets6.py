"""Page assets: 2.1 meshes (cleaned; textured where the 2.1 paint model ran), texture strips, figures."""
import json, subprocess, sys, shutil
from pathlib import Path
from PIL import Image
from common import NAMES
HERE = Path(__file__).resolve().parent; A = HERE / "page/assets"
T = Path("/home/davin123/PreviewAR_project/rrmse_study/run6_tests")
PA = "/home/davin123/anaconda3/envs/PreviewAR/bin/python"
tex = {}
for n in NAMES:
    slug = n.replace("#", "-")
    textured = T / "textures/full21" / f"{slug}.glb"
    src = textured if textured.exists() else T / "meshes/v21f" / f"{slug}_6007071.glb"
    if not src.exists(): print("missing", n); continue
    tmp = HERE / "web_tmp"; tmp.mkdir(exist_ok=True)
    subprocess.run([PA, str(HERE / "glb2web6.py"), str(tmp), "v21", str(src)], check=True, capture_output=True, env={"TEX": "1024", "PATH": "/usr/bin:/bin"})
    for f in tmp.glob(f"{slug}-v21.*"):
        shutil.move(str(f), A / "mesh" / f.name)
    js = A / "mesh" / f"{slug}-v21.json"
    if js.exists():
        d = json.loads(js.read_text())
        if "tex" in d: d["tex"] = f"assets/mesh/{slug}-v21.jpg"; js.write_text(json.dumps(d, separators=(",", ":")))
        tex[slug] = "tex" in d
json.dump(tex, open(A / "v21_textured.json", "w"))
for p in sorted((T / "textures/strips").glob("*.jpg")):
    im = Image.open(p); im.thumbnail((2400, 2400)); im.save(A / "tex" / p.name, quality=84, optimize=True)
for f in ("denoise_check.jpg", "worst_inputs.jpg"):
    shutil.copy(HERE / f, A / "img" / f)
print("textured:", [k for k, v in tex.items() if v], "| meshes:", len(tex))
