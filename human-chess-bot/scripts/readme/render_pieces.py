"""Render the 3D chess pieces used in the hero artwork (Blender's Cycles, on the CPU).

Every piece is modelled here from code: five are lathe-turned from a profile curve, the knight
is carved from a side silhouette. Nothing is downloaded.

Setup (Blender ships as a pip package; needs Python 3.13):
    pip install bpy numpy scipy scikit-image
Usage, from human-chess-bot:
    python scripts/readme/render_pieces.py --out build/lineup.png --width 2560 --height 1200
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from scipy.interpolate import splev, splprep
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.draw import polygon2mask
from skimage.measure import marching_cubes

LIGHT, DARK, ACCENT = "#f0d9b5", "#b58863", "#e8502e"

# Shared foot of every piece: (radius, height).
FOOT = [(0, 0), (.40, 0), (.415, .02), (.415, .07), (.39, .10), (.36, .115), (.365, .135),
        (.35, .17), (.29, .215), (.25, .235), (.255, .255), (.235, .275)]


def srgb(hex_colour: str):
    c = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1.0,)


def arc(cz, r, a0, a1, n=14):
    """Points on a circle around (0, cz), angles in degrees from straight down."""
    return [(r * math.sin(math.radians(a)), cz - r * math.cos(math.radians(a)))
            for a in np.linspace(a0, a1, n)]


def stem(r0, z0, r1, z1, waist, n=12):
    """Concave column from (r0, z0) to (r1, z1), narrowing to `waist` near the top."""
    out = []
    for t in np.linspace(0, 1, n):
        r = r0 + (r1 - r0) * t
        dip = math.sin(math.pi * t ** .62)
        out.append((r + (waist - (r0 + r1) / 2) * dip, z0 + (z1 - z0) * t))
    return out


def collar(z, r):
    return [(r * .72, z), (r, z + .018), (r * 1.02, z + .036), (r * .98, z + .052), (r * .66, z + .072)]


PROFILES = {
    "pawn": FOOT + stem(.215, .285, .125, .60, .125) + collar(.61, .215) + arc(.835, .172, 40, 180),
    "rook": FOOT + stem(.235, .285, .20, .74, .185) + collar(.745, .255)
            + [(.21, .83), (.225, .87), (.275, .90), (.285, .92), (.285, 1.08), (.275, 1.09), (.20, 1.09),
               (.195, 1.08), (.195, .99), (0, .985)],
    "bishop": FOOT + stem(.225, .285, .115, .86, .125) + collar(.865, .225) + collar(.935, .165)
              + [(.12, 1.015), (.155, 1.05), (.182, 1.11), (.186, 1.17), (.168, 1.24), (.128, 1.31),
                 (.078, 1.365), (.045, 1.385)] + arc(1.42, .052, 40, 180, 9),
    "queen": FOOT + stem(.235, .285, .125, 1.02, .132) + collar(1.025, .245) + collar(1.095, .18)
             + [(.125, 1.18), (.14, 1.26), (.175, 1.36), (.232, 1.455), (.238, 1.468), (.222, 1.475),
                (.19, 1.455), (.15, 1.50), (.085, 1.535), (.045, 1.545)] + arc(1.59, .058, 40, 180, 9),
    "king": FOOT + stem(.24, .285, .135, 1.14, .14) + collar(1.145, .255) + collar(1.215, .19)
            + [(.135, 1.30), (.15, 1.38), (.185, 1.49), (.222, 1.575), (.225, 1.592), (.205, 1.60),
               (.14, 1.625), (.075, 1.65), (.05, 1.665), (.05, 1.68), (0, 1.685)],
}


def mesh_object(name, verts, faces, material, smooth=True):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(material)
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    return obj


def lathe(name, profile, material, segments=128):
    verts, faces, rings = [], [], []
    for r, z in profile:
        if r < 1e-5:
            rings.append([len(verts)])
            verts.append((0, 0, z))
        else:
            rings.append(list(range(len(verts), len(verts) + segments)))
            verts += [(r * math.cos(2 * math.pi * i / segments), r * math.sin(2 * math.pi * i / segments), z)
                      for i in range(segments)]
    for a, b in zip(rings, rings[1:]):
        for i in range(segments):
            j = (i + 1) % segments
            if len(a) == 1 and len(b) > 1:
                faces.append((a[0], b[j], b[i]))
            elif len(b) == 1 and len(a) > 1:
                faces.append((a[i], a[j], b[0]))
            elif len(a) > 1:
                faces.append((a[i], a[j], b[j], b[i]))
    obj = mesh_object(name, verts, faces, material)
    bevel = obj.modifiers.new("subsurf", "SUBSURF")
    bevel.levels = bevel.render_levels = 1
    return obj


def cut(obj, location, size, rotation=(0, 0, 0)):
    """Boolean a box out of `obj` (rook battlements, bishop's slit, queen's points)."""
    bpy.ops.mesh.primitive_cube_add(size=1, location=location, rotation=rotation)
    box = bpy.context.object
    box.scale = size
    bpy.context.view_layer.update()
    mod = obj.modifiers.new("cut", "BOOLEAN")
    mod.operation, mod.object, mod.solver = "DIFFERENCE", box, "EXACT"
    bpy.context.view_layer.objects.active = obj
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(box)


# Side view of the knight's head, facing left (-x). Hand-placed, then splined.
KNIGHT = [(.235, .27), (.262, .42), (.268, .60), (.245, .78), (.20, .93), (.135, 1.05), (.06, 1.125),
          (.045, 1.215), (-.005, 1.175), (-.045, 1.135), (-.115, 1.075), (-.175, .985), (-.245, .885),
          (-.325, .795), (-.352, .735), (-.335, .675), (-.285, .648), (-.235, .672), (-.165, .705),
          (-.095, .712), (-.045, .675), (-.075, .60), (-.135, .51), (-.18, .41), (-.205, .27)]


def knight(material):
    """Inflate the silhouette into a solid, then carve mane, jaw, eye, nostril and mouth."""
    n = 340
    lo, hi = np.array([-.46, .20]), np.array([.40, 1.30])
    scale = (hi - lo) / n
    corner = np.array(KNIGHT)
    tck, _ = splprep(np.vstack([corner, corner[:1]]).T, s=0.0004, per=True)
    curve = np.array(splev(np.linspace(0, 1, 6000), tck)).T
    x = lo[0] + scale[0] * np.arange(n)[:, None]
    z = lo[1] + scale[1] * np.arange(n)[None, :]
    x, z = np.broadcast_to(x, (n, n)), np.broadcast_to(z, (n, n))
    # Signed distance to the outline: positive inside. Exact, so no stair-steps on the surface.
    d = cKDTree(curve).query(np.stack([x, z], -1))[0]
    d = np.where(polygon2mask((n, n), (curve - lo) / scale), d, -d)
    d = gaussian_filter(d, 5)
    # Thick at the neck, slimmer at the muzzle and the ears.
    thick = np.interp(z, [.27, .55, .80, 1.0, 1.2], [.215, .185, .15, .12, .055])
    thick = thick * np.interp(x, [-.35, -.18, .0], [.66, .86, 1.0])
    round_over = np.interp(z, [.27, .9, 1.2], [.20, .15, .10])
    t = np.minimum(d / round_over, 1)
    h = thick.copy()

    def groove(points, width, depth):
        nonlocal h
        p = np.array(points, float)
        if len(p) > 2:
            k, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
            p = np.array(splev(np.linspace(0, 1, 90), k)).T
        dist = np.min([np.hypot(x - a, z - b) for a, b in p], axis=0)
        h = h - depth * np.exp(-(dist / width) ** 2)

    groove([(.02, 1.09), (.105, .96), (.15, .80), (.165, .62), (.15, .42)], .013, .034)     # mane edge
    for k in range(7):                                                                        # mane locks
        zz = .47 + k * .085
        edge = np.interp(zz, [.42, .62, .80, .96, 1.09], [.15, .165, .15, .105, .02])
        groove([(edge + .01, zz + .045), (edge + .06, zz + .01), (edge + .125, zz - .055)], .010, .026)
    groove([(-.035, .70), (.03, .76), (.045, .85), (.01, .93)], .020, .030)                  # cheek
    groove([(-.345, .715), (-.29, .722), (-.235, .738)], .009, .030)                          # mouth
    groove([(-.300, .785), (-.292, .778)], .015, .030)                                        # nostril
    eye = np.hypot((x + .098) / 1.25, z - .945)
    h = h - .030 * np.exp(-((eye - .036) / .012) ** 2) + .012 * np.exp(-(eye / .022) ** 2)
    h = gaussian_filter(np.maximum(h, .02), 1.0)

    # Elliptical cross-section: 1 = (1 - t)^2 + (y / h)^2 on the surface.
    ys = np.linspace(-.25, .25, 200)
    field = 1 - np.sqrt((1 - t)[:, None, :] ** 2 + (ys[None, :, None] / h[:, None, :]) ** 2)
    verts, faces, _, _ = marching_cubes(field, 0, spacing=(scale[0], ys[1] - ys[0], scale[1]))
    verts = verts + np.array([lo[0], ys[0], lo[1]])
    head = mesh_object("knight_head", verts, faces, material)
    sm = head.modifiers.new("smooth", "SMOOTH")
    sm.factor, sm.iterations = .5, 6
    base = lathe("knight_base", FOOT + [(.262, .285), (.262, .31), (.24, .325), (0, .33)], material)
    head.parent = base
    return base


def make_piece(kind, material):
    if kind == "knight":
        return knight(material)
    obj = lathe(kind, PROFILES[kind], material)
    if kind == "rook":
        for i in range(3):
            cut(obj, (0, 0, 1.09), (.8, .085, .17), (0, 0, math.radians(60 * i + 15)))
    if kind == "bishop":
        cut(obj, (-.13, 0, 1.235), (.26, .5, .026), (0, math.radians(48), 0))
    if kind == "queen":
        for i in range(8):
            a = 2 * math.pi * (i + .5) / 8
            cut(obj, (.235 * math.cos(a), .235 * math.sin(a), 1.485), (.085, .085, .085),
                (math.radians(45), 0, a))
    if kind == "king":
        bars = []
        for size, z in (((.052, .050, .22), 1.775), ((.165, .050, .052), 1.795)):
            bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, z))
            bar = bpy.context.object
            bar.scale = size
            bpy.ops.object.transform_apply(location=False)
            bar.data.materials.append(material)
            b = bar.modifiers.new("bevel", "BEVEL")
            b.width, b.segments = .010, 4
            bars.append(bar)
        for bar in bars:
            bar.parent = obj
    return obj


def material(name, colour, roughness=.32, coat=.35, wood=0.0):
    """Lacquered material; `wood` > 0 adds a faint grain."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = srgb(colour)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = coat
    shader.inputs["Coat Roughness"].default_value = .12
    if wood:
        coords, mapping = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping")
        noise, ramp = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeMix")
        mapping.inputs["Scale"].default_value = (1.2, 16, 16) if name.startswith("board") else (14, 14, 1.4)
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 2.2, 8
        ramp.data_type = "RGBA"
        base = srgb(colour)
        ramp.inputs["A"].default_value = tuple(c * (1 - wood) for c in base[:3]) + (1,)
        ramp.inputs["B"].default_value = base
        links.new(coords.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], ramp.inputs["Factor"])
        links.new(ramp.outputs["Result"], shader.inputs["Base Color"])
    return m


def area_light(name, location, target, energy, size, colour, spread=180):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = energy, size, colour
    data.shape, data.spread = "DISK", math.radians(spread)
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    obj.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    return obj


def build_scene(accent_piece: str):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    wood = material("piece_light", "#ecc793", wood=.32)
    red = material("piece_accent", "#d8330f", roughness=.26, coat=.6)
    light, dark = material("board_light", "#b99a72", .26, .4, .30), material("board_dark", "#4a2c1a", .26, .4, .40)
    # The board runs well past the frame so its edge never shows.
    for f in range(-9, 10):
        for r in range(-3, 12):
            m = light if (f + r) % 2 else dark
            x0, y0, g = f - .5, r - .5, .004
            mesh_object("sq", [(x0 + g, y0 + g, 0), (x0 + 1 - g, y0 + g, 0), (x0 + 1 - g, y0 + 1 - g, 0),
                               (x0 + g, y0 + 1 - g, 0)], [(0, 1, 2, 3)], m, smooth=False)
    for i, kind in enumerate(("pawn", "rook", "knight", "bishop", "queen", "king")):
        obj = make_piece(kind, red if kind == accent_piece else wood)
        obj.location = (i * 1.0 - 2.5 + .5, 0, 0)
        if kind == "knight":
            obj.rotation_euler = (0, 0, math.radians(18))
        elif kind == "bishop":
            obj.rotation_euler = (0, 0, math.radians(38))
        elif kind == "king":
            obj.rotation_euler = (0, 0, math.radians(8))

    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = srgb("#14100c")
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = .35
    bpy.context.scene.world = world


def render(out: Path, width: int, height: int, samples: int, accent: str, look, lens, shift_y, dist, cam_z):
    build_scene(accent)
    scene = bpy.context.scene
    warm, cool = (1.0, .80, .58), (1.0, .70, .45)
    area_light("key", (-6.0, -2.3, 3.6), (.5, 0, .75), 66, 1.1, warm, 62)
    area_light("rim", (4.8, 4.2, 3.0), (0.6, 0, .9), 105, 1.0, cool, 70)
    area_light("rim_left", (-5.4, 3.4, 2.4), (-1, 0, .6), 55, .9, cool, 70)

    cam = bpy.data.cameras.new("cam")
    cam.lens, cam.shift_y = lens, shift_y
    cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, dist, 1.8
    obj = bpy.data.objects.new("cam", cam)
    obj.location = (look[0], -dist, cam_z)
    obj.rotation_euler = (Vector(look) - Vector(obj.location)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)
    scene.camera = obj

    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples = "CPU", samples
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(out.resolve())
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("build/lineup.png"))
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--accent", default="knight")
    ap.add_argument("--look", type=float, nargs=3, default=(.35, 0, .98))
    ap.add_argument("--lens", type=float, default=62)
    ap.add_argument("--shift-y", type=float, default=.045)
    ap.add_argument("--dist", type=float, default=12.6)
    ap.add_argument("--cam-z", type=float, default=1.35)
    a = ap.parse_args()
    render(a.out, a.width, a.height, a.samples, a.accent, a.look, a.lens, a.shift_y, a.dist, a.cam_z)


if __name__ == "__main__":
    main()
