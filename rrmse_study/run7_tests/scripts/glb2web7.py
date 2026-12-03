"""GLB -> quantized JSON + JPEG texture for the page's three.js viewer.
    python glb2web.py OUT_DIR SUFFIX glb1 glb2 ...   (writes OUT_DIR/<slug>-<SUFFIX>.json/.jpg)"""
import base64, io, json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image
COMP = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
import os
TEX = int(os.environ.get("TEX", 1024))
out, suffix = Path(sys.argv[1]), sys.argv[2]; out.mkdir(parents=True, exist_ok=True)
for g in sys.argv[3:]:
    p = Path(g); b = p.read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n])
    off = 20 + n; blen = struct.unpack("<I", b[off:off + 4])[0]; bin_ = b[off + 8: off + 8 + blen]
    def acc(i):
        a = j["accessors"][i]; bv = j["bufferViews"][a["bufferView"]]
        return np.frombuffer(bin_, COMP[a["componentType"]], a["count"] * N[a["type"]], bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], -1)
    prim = j["meshes"][0]["primitives"][0]; at = prim["attributes"]
    pos = acc(at["POSITION"]).astype(np.float64); lo, hi = pos.min(0), pos.max(0)
    q = np.round((pos - lo) / np.where(hi > lo, hi - lo, 1) * 65535).astype("<u2")
    if "NORMAL" in at: nrm = acc(at["NORMAL"]).astype(np.float64)
    else:
        import trimesh
        nrm = trimesh.Trimesh(pos, acc(prim["indices"]).reshape(-1, 3), process=False).vertex_normals
    nrm = np.round(nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9) * 127).astype("<i1")
    idx = acc(prim["indices"]).reshape(-1)
    wide = bool(idx.max() >= 65536)
    slug = p.stem.split("__")[-1].replace("#", "-").split("_")[0]
    data = {"pos": {"min": lo.tolist(), "max": hi.tolist(), "b64": b64(q)}, "nrm": b64(nrm),
            "idx": b64(idx.astype("<u4" if wide else "<u2")), "idx32": wide}
    if "TEXCOORD_0" in at and j.get("images"):
        data["uv"] = b64(np.round(np.clip(acc(at["TEXCOORD_0"]), 0, 1) * 65535).astype("<u2"))
        mat = j["materials"][prim.get("material", 0)] if j.get("materials") else {}
        bct = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        img = j["images"][j["textures"][bct["index"]]["source"]] if bct else j["images"][0]  # the base-colour image
        bv = j["bufferViews"][img["bufferView"]]
        im = Image.open(io.BytesIO(bin_[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]])).convert("RGB")
        im.thumbnail((TEX, TEX)); tex = out / f"{slug}-{suffix}.jpg"; im.save(tex, "JPEG", quality=82, optimize=True)
        data["tex"] = f"assets/mesh/{tex.name}"
    (out / f"{slug}-{suffix}.json").write_text(json.dumps(data, separators=(",", ":")))
print(f"{len(sys.argv) - 3} meshes -> {out}")
