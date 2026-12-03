"""Shared helpers for the run 6 tests: truth dims, stage 3's RRMSE, mesh loading."""
import json, math
from pathlib import Path
import numpy as np, trimesh

ROOT = Path("/home/davin123/PreviewAR_project")
RUN5 = ROOT / "rrmse_study/run5"
_items = json.load(open(RUN5 / "meshes.json"))["meshes"]
NAMES = [r["name"] for r in _items]
TRUTH = {r["name"]: [r["standardized_dimensions"][k] for k in ("l", "w", "h")] for r in _items}
RUN5_GLB = {r["name"]: r["path"] for r in _items}
RUN5_IMG = {r["name"]: r["input_image_path"] for r in _items}
MISMATCH = {"bed#2", "lamp#4", "shelf#3"}  # listing doesn't describe the photo (run 5 study)

def rel(d):
    d = sorted(d, reverse=True); return [x / d[0] for x in d]

def rrmse(g, t):
    g, t = rel(g), rel(t)
    return 100 * math.sqrt(sum((a - b) ** 2 for a, b in zip(g, t)) / 3)

def load_mesh(path):
    """Largest mesh in the file, in the file's own frame (Y up), like stage 3's Blender script."""
    s = trimesh.load(path, force="scene", process=False)
    best = None
    for name, g in s.geometry.items():
        if not isinstance(g, trimesh.Trimesh) or len(g.vertices) == 0: continue
        T = s.graph.get(s.graph.nodes_geometry[[s.graph[n][1] for n in s.graph.nodes_geometry].index(name)])[0]
        m = g.copy(); m.apply_transform(T)
        vol = np.prod(m.extents)
        if best is None or vol > best[0]: best = (vol, m)
    return best[1]

def mean(v): v = list(v); return sum(v) / len(v)
