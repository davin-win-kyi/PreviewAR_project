"""Render GLBs from a fixed view: blender -b --factory-startup -P render_glbs.py -- OUT az el glb1 glb2 ..."""
import sys, math
from pathlib import Path
import bpy
from mathutils import Vector
args = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(args[0]); az, el = float(args[1]), float(args[2]); glbs = args[3:]
OUT.mkdir(parents=True, exist_ok=True)
for g in glbs:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 16; sc.cycles.use_denoising = True
    sc.render.resolution_x = sc.render.resolution_y = 384; sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w"); sc.world = w
    try: w.use_nodes = True
    except AttributeError: pass
    w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1.0
    bpy.ops.import_scene.gltf(filepath=g)
    objs = [o for o in sc.objects if o.type == "MESH"]
    cs = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(c[i] for c in cs) for i in range(3)]); hi = Vector([max(c[i] for c in cs) for i in range(3)])
    center = (lo + hi) / 2; r = (hi - lo).length / 2
    cd = bpy.data.cameras.new("c"); cd.type = "ORTHO"; cd.ortho_scale = 2.2 * r
    cam = bpy.data.objects.new("c", cd); bpy.context.collection.objects.link(cam); sc.camera = cam
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = center + d * (4 * r); cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    L = bpy.data.lights.new("sun", "SUN"); L.energy = 2.0; lo_ = bpy.data.objects.new("sun", L); bpy.context.collection.objects.link(lo_)
    lo_.rotation_euler = (math.radians(40), 0, math.radians(-30))
    sc.render.filepath = str(OUT / (Path(g).stem.replace("#", "-") + f"_{Path(g).parent.parent.name.replace('#','')}.png"))
    bpy.ops.render.render(write_still=True)
    print("[ok]", g, [round(x, 3) for x in (hi - lo)], flush=True)
