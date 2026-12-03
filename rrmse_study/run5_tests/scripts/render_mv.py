"""Render the camera-test furniture from front, left, back and right at eye level with a 135 mm lens (near-orthographic), for Hunyuan3D-2mv.

    blender -b --factory-startup -P render_persp.py -- OUT_DIR
"""
import json, math, sys
from pathlib import Path
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

IN = 0.0254
OUT = Path(sys.argv[sys.argv.index("--") + 1:][0]); OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(sys.argv[sys.argv.index("--") + 2:])

def material(name, rgb, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    try: m.use_nodes = True
    except AttributeError: pass
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1); p.inputs["Roughness"].default_value = rough; p.inputs["Metallic"].default_value = metal
    return m

def box(size, center, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=[c * IN for c in center])
    o = bpy.context.active_object; o.scale = [s * IN for s in size]; o.data.materials.append(mat); return o

def legs4(W, D, h, t, inset, m):
    for sx in (-1, 1):
        for sy in (-1, 1):
            box((t, t, h), (sx * (W / 2 - inset - t / 2), sy * (D / 2 - inset - t / 2), h / 2), m)

def bed():  # 60 W x 80 L x 40 H; foot end faces the camera (-y)
    m = material("walnut", (0.20, 0.10, 0.05), 0.5)
    W, L, H = 60, 80, 40
    box((W, 2, H), (0, L / 2 - 1, H / 2), m)                       # headboard
    box((W, 2, 18), (0, -L / 2 + 1, 9), m)                         # footboard
    for sx in (-1, 1):
        box((1.5, L - 4, 8), (sx * (W / 2 - 0.75), 0, 11), m)      # side rails
    for k in range(9):
        box((W - 3, 3, 0.75), (0, -L / 2 + 6 + k * (L - 12) / 8, 12), m)  # slats
    return (W, L, H)

def wardrobe():  # 32 W x 20 D x 68 H
    body = material("oak", (0.45, 0.30, 0.16), 0.5); dark = material("gap", (0.05, 0.03, 0.02), 0.6)
    W, D, H = 32, 20, 68
    box((W, D, H - 3), (0, 0, 3 + (H - 3) / 2), body)
    box((0.3, 0.3, H - 8), (0, -D / 2 - 0.1, 3 + (H - 3) / 2), dark)           # door gap
    for sx in (-1, 1): box((1, 1, 6), (sx * 3, -D / 2 - 0.5, 40), dark)       # handles
    legs4(W, D, 3, 2, 1, body)
    return (W, D, H)

def dresser():  # 39 W x 12 D x 21 H
    body = material("black", (0.06, 0.06, 0.07), 0.6); front = material("gray front", (0.30, 0.30, 0.32), 0.7)
    W, D, H = 39, 12, 21
    box((W, D, H - 3), (0, 0, 3 + (H - 3) / 2), body)
    for r, n in ((0, 3), (1, 2)):
        for k in range(n):
            w = (W - 2) / n - 1
            box((w, 0.6, 7), (-(W - 2) / 2 + (k + 0.5) * (W - 2) / n, -D / 2 - 0.3, 3 + 1 + (1 - r) * 8.5 + 3.5), front)
    legs4(W, D, 3, 1, 0.5, body)
    return (W, D, H)

def bookcase():  # 24 W x 10 D x 70 H, open front
    m = material("light oak", (0.62, 0.46, 0.28), 0.5)
    W, D, H, t = 24, 10, 70, 0.75
    for sx in (-1, 1): box((t, D, H), (sx * (W / 2 - t / 2), 0, H / 2), m)
    box((W - 2 * t, 0.25, H), (0, D / 2 - 0.125, H / 2), m)       # back panel
    for k in range(6):
        z = 2 + k * (H - 2 - t) / 5
        box((W - 2 * t, D, t), (0, 0, z + t / 2), m)
    return (W, D, H)

def table():  # 40 W x 24 D x 30 H
    m = material("teak", (0.55, 0.35, 0.15), 0.5)
    W, D, H, top = 40, 24, 30, 1.25
    box((W, D, top), (0, 0, H - top / 2), m)
    box((W - 4, D - 4, 3), (0, 0, H - top - 1.5), m)              # apron
    legs4(W, D, H - top, 2, 1, m)
    return (W, D, H)

def sofa():  # 84 W x 35 D x 33 H
    f = material("fabric", (0.35, 0.36, 0.38), 0.9); metal = material("metal", (0.02, 0.02, 0.02), 0.3, 0.8)
    W, D, H = 84, 35, 33
    box((W - 12, D - 9, 12), (0, -4.5, 10), f); box((W - 12, D - 9, 5), (0, -4.5, 18.5), f)
    box((W - 12, 9, H - 4), (0, D / 2 - 4.5, 4 + (H - 4) / 2), f)
    for sx in (-1, 1): box((6, D, 21), (sx * (W / 2 - 3), 0, 14.5), f)
    legs4(W, D, 4, 1.2, 3, metal)
    return (W, D, H)

OBJECTS = {"bed": bed, "wardrobe": wardrobe, "dresser": dresser, "bookcase": bookcase, "table": table, "sofa": sofa}
VIEWS = {"mvfront": (0, 0), "mvleft": (90, 0), "mvback": (180, 0), "mvright": (270, 0)}
LENSES = (135,)

def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 24; sc.cycles.use_denoising = True
    sc.render.film_transparent = True; sc.render.resolution_x = sc.render.resolution_y = 768
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w"); sc.world = w
    try: w.use_nodes = True
    except AttributeError: pass
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    for name, loc, energy, size in (("key", (-1.6, -2.2, 3.2), 350, 2.5), ("fill", (2.4, -1.0, 1.6), 150, 3.0)):
        L = bpy.data.lights.new(name, "AREA"); L.energy, L.size = energy, size
        o = bpy.data.objects.new(name, L); bpy.context.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector((0, 0, 0.5)) - o.location).to_track_quat("-Z", "Y").to_euler()
    return sc

def frame(sc, objs, lens, az, el, fill=0.85):
    corners = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(c[i] for c in corners) for i in range(3)]); hi = Vector([max(c[i] for c in corners) for i in range(3)])
    center = (lo + hi) / 2
    cd = bpy.data.cameras.new("cam"); cd.lens = lens; cd.sensor_width = 36; cd.clip_end = 1000
    cam = bpy.data.objects.new("cam", cd); bpy.context.collection.objects.link(cam); sc.camera = cam
    a, e = math.radians(az), math.radians(el)
    direction = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    near, far = 0.2, 200.0
    for _ in range(50):
        dist = (near + far) / 2
        cam.location = center + direction * dist
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        pts = [world_to_camera_view(sc, cam, c) for c in corners]
        span = max(max(p.x for p in pts) - min(p.x for p in pts), max(p.y for p in pts) - min(p.y for p in pts))
        near, far = (dist, far) if span > fill else (near, dist)
    pts = [world_to_camera_view(sc, cam, c) for c in corners]
    cd.shift_x = (max(p.x for p in pts) + min(p.x for p in pts)) / 2 - 0.5
    cd.shift_y = (max(p.y for p in pts) + min(p.y for p in pts)) / 2 - 0.5
    return dist

meta = {}
for oname, build in OBJECTS.items():
    if ONLY and oname not in ONLY: continue
    for vname, (az, el) in VIEWS.items():
        for lens in LENSES:
            sc = setup(); dims = build()
            objs = [o for o in sc.objects if o.type == "MESH"]
            dist = frame(sc, objs, lens, az, el)
            key = f"{oname}_{vname}_{lens}"
            sc.render.filepath = str(OUT / f"{key}.png")
            bpy.ops.render.render(write_still=True)
            meta[key] = {"object": oname, "view": vname, "lens": lens, "az": az, "el": el, "dims_in": dims, "cam_dist_m": dist}
            print(f"[render] {key} dist {dist:.2f} m", flush=True)
(OUT / "meta_mv.json").write_text(json.dumps(meta, indent=1))
