"""
الفانوس تحت الماء — اختبار بصري لمشروع «ورثة الغرقى»
The Lantern Under the Water — visual test shot.

Builds the whole shot procedurally with bpy (no external or paid assets) and
saves drowned_heirs_lantern.blend next to this script.

Run with either:
    blender -b -P build_scene.py -- [options]
    python build_scene.py [options]          # with the `bpy` module installed

Options:
    --no-save                 build only, do not write the .blend
    --frames 24,84,168        render these frames as stills
    --anim                    render the full animation (PNG sequence)
    --res 1920x1080           render resolution (default 1920x1080)
    --samples N               Cycles samples (default 16, OIDN denoised)
    --out DIR                 output folder for renders (default ./renders)
    --check                   print framing checks (head out of frame, directions)

Collections (all editable in the .blend):
    WATER, PIER, CHARACTER, LANTERN, DEBRIS, CAMERA, ENVIRONMENT
Timing: 192 frames, 24 fps, 8 s, 16:9.
"""

import bpy
import bmesh
import math
import os
import random
import sys
from mathutils import Vector, Matrix, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 24
FRAMES = 192
SEED = 7


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    opts = {"save": True, "frames": [], "anim": False, "res": (1920, 1080),
            "samples": 16, "out": os.path.join(HERE, "renders"), "check": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--no-save":
            opts["save"] = False
        elif a == "--frames":
            i += 1
            opts["frames"] = [int(x) for x in argv[i].split(",") if x]
        elif a == "--anim":
            opts["anim"] = True
        elif a == "--res":
            i += 1
            w, h = argv[i].lower().split("x")
            opts["res"] = (int(w), int(h))
        elif a == "--samples":
            i += 1
            opts["samples"] = int(argv[i])
        elif a == "--out":
            i += 1
            opts["out"] = os.path.abspath(argv[i])
        elif a == "--check":
            opts["check"] = True
        i += 1
    return opts


def smooth(x):
    """smootherstep 0..1"""
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6 - 15) + 10)


def hermite(keys, t):
    """keys: list of (t, value, slope). Cubic Hermite (C1 continuous)."""
    if t <= keys[0][0]:
        return keys[0][1]
    if t >= keys[-1][0]:
        return keys[-1][1]
    for (t0, p0, m0), (t1, p1, m1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            h = t1 - t0
            s = (t - t0) / h
            h00 = 2 * s**3 - 3 * s**2 + 1
            h10 = s**3 - 2 * s**2 + s
            h01 = -2 * s**3 + 3 * s**2
            h11 = s**3 - s**2
            return h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1
    return keys[-1][1]


def frame_time(f):
    return (f - 1) / FPS


def new_collection(name):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link(obj, col):
    col.objects.link(obj)
    return obj


def mesh_object(name, bm, col, smooth_shade=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth_shade:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    return link(ob, col)


def bm_box(bm, mat, size):
    r = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=r["verts"])
    bmesh.ops.transform(bm, matrix=mat, verts=r["verts"])
    return r["verts"]


def bm_cyl(bm, mat, r1, r2, depth, segs=10):
    r = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs,
                              radius1=r1, radius2=r2, depth=depth)
    bmesh.ops.transform(bm, matrix=mat, verts=r["verts"])
    return r["verts"]


def bm_sphere(bm, mat, radius, subdiv=2):
    r = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    bmesh.ops.transform(bm, matrix=mat, verts=r["verts"])
    return r["verts"]


def look_dir_matrix(pos, direction, roll=0.0):
    """Matrix placing a primitive's +Z along `direction` at `pos`."""
    d = Vector(direction).normalized()
    q = Vector((0, 0, 1)).rotation_difference(d)
    m = q.to_matrix().to_4x4()
    if roll:
        m = m @ Matrix.Rotation(roll, 4, "Z")
    m.translation = Vector(pos)
    return m


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------

def mat_nodes(name):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes"):
        m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    return m, nt, out


def set_in(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def make_wood(name, base_a, base_b, grain_axis="Z", wet=0.35):
    """Weathered wet wood with a darker, algae-tinted band below the waterline."""
    m, nt, out = mat_nodes(name)
    L = nt.links
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (300, 0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    sc = {"Z": (5, 5, 0.35), "X": (0.35, 5, 5), "Y": (5, 0.35, 5)}[grain_axis]
    mp.inputs["Scale"].default_value = sc
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    grain = nt.nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 6.0
    grain.inputs["Detail"].default_value = 8.0
    set_in(grain, "Distortion", 1.2)
    L.new(mp.outputs["Vector"], grain.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = base_a
    ramp.color_ramp.elements[1].color = base_b
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.7
    L.new(grain.outputs["Fac"], ramp.inputs["Fac"])
    # waterline band: world Z
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = -0.15
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    L.new(mr.outputs["Result"], mix.inputs["Factor"])
    L.new(ramp.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (0.025, 0.04, 0.03, 1)  # algae-dark
    L.new(mix.outputs[2], bsdf.inputs["Base Color"])
    # roughness: wetter near water
    rr = nt.nodes.new("ShaderNodeMapRange")
    rr.inputs["From Min"].default_value = 0.0
    rr.inputs["From Max"].default_value = 1.0
    rr.inputs["To Min"].default_value = 0.62
    rr.inputs["To Max"].default_value = 0.4
    L.new(mr.outputs["Result"], rr.inputs["Value"])
    L.new(rr.outputs["Result"], bsdf.inputs["Roughness"])
    set_in(bsdf, "Coat Weight", wet)
    set_in(bsdf, "Coat Roughness", 0.25)
    # bump
    bn = nt.nodes.new("ShaderNodeTexNoise")
    bn.inputs["Scale"].default_value = 18.0
    bn.inputs["Detail"].default_value = 10.0
    L.new(mp.outputs["Vector"], bn.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.02
    L.new(bn.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def make_simple(name, color, rough=0.5, metallic=0.0, coat=0.0, bump=0.0, bump_scale=30.0):
    m, nt, out = mat_nodes(name)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    set_in(bsdf, "Coat Weight", coat)
    set_in(bsdf, "Coat Roughness", 0.12)
    if bump > 0:
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = bump_scale
        n.inputs["Detail"].default_value = 6.0
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump
        nt.links.new(n.outputs["Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def make_water_material():
    """Water: glass-like surface from above, a soft non-TIR 'ceiling' from below
    (so the camera crossing stays continuous), transparent to shadow rays, and a
    homogeneous teal scattering volume inside."""
    m, nt, out = mat_nodes("M_Water")
    L = nt.links
    # ripples (small, animated by the W coordinate)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.6, 1.0)
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    rip = nt.nodes.new("ShaderNodeTexNoise")
    rip.name = "Ripples"
    rip.noise_dimensions = "4D"
    rip.inputs["Scale"].default_value = 2.2
    rip.inputs["Detail"].default_value = 6.0
    set_in(rip, "Roughness", 0.55)
    L.new(mp.outputs["Vector"], rip.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.05
    L.new(rip.outputs["Fac"], bump.inputs["Height"])

    # above: dark water glass
    glass = nt.nodes.new("ShaderNodeBsdfPrincipled")
    glass.inputs["Base Color"].default_value = (0.75, 0.85, 0.85, 1)
    glass.inputs["Roughness"].default_value = 0.035
    glass.inputs["IOR"].default_value = 1.333
    set_in(glass, "Transmission Weight", 1.0)
    L.new(bump.outputs["Normal"], glass.inputs["Normal"])

    # below: soft refraction ceiling (artistic: avoids a black total-internal-
    # reflection mirror so the surface reads clearly from underneath)
    refr = nt.nodes.new("ShaderNodeBsdfRefraction")
    refr.inputs["IOR"].default_value = 1.0
    refr.inputs["Roughness"].default_value = 0.12
    refr.inputs["Color"].default_value = (0.8, 0.92, 0.9, 1)
    L.new(bump.outputs["Normal"], refr.inputs["Normal"])
    gl_under = nt.nodes.new("ShaderNodeBsdfGlossy")
    gl_under.inputs["Roughness"].default_value = 0.12
    gl_under.inputs["Color"].default_value = (0.55, 0.7, 0.7, 1)
    L.new(bump.outputs["Normal"], gl_under.inputs["Normal"])
    under = nt.nodes.new("ShaderNodeMixShader")
    under.inputs["Fac"].default_value = 0.3
    L.new(refr.outputs["BSDF"], under.inputs[1])
    L.new(gl_under.outputs["BSDF"], under.inputs[2])

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    side = nt.nodes.new("ShaderNodeMixShader")
    L.new(geo.outputs["Backfacing"], side.inputs["Fac"])
    L.new(glass.outputs["BSDF"], side.inputs[1])
    L.new(under.outputs["Shader"], side.inputs[2])

    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (0.82, 0.9, 0.88, 1)
    shadow = nt.nodes.new("ShaderNodeMixShader")
    L.new(lp.outputs["Is Shadow Ray"], shadow.inputs["Fac"])
    L.new(side.outputs["Shader"], shadow.inputs[1])
    L.new(tr.outputs["BSDF"], shadow.inputs[2])
    L.new(shadow.outputs["Shader"], out.inputs["Surface"])

    absn = nt.nodes.new("ShaderNodeVolumeAbsorption")
    absn.inputs["Color"].default_value = (0.46, 0.62, 0.58, 1)
    absn.inputs["Density"].default_value = 0.3
    sca = nt.nodes.new("ShaderNodeVolumeScatter")
    sca.inputs["Color"].default_value = (0.26, 0.46, 0.44, 1)
    sca.inputs["Density"].default_value = 0.16
    sca.inputs["Anisotropy"].default_value = 0.6
    add = nt.nodes.new("ShaderNodeAddShader")
    L.new(absn.outputs["Volume"], add.inputs[0])
    L.new(sca.outputs["Volume"], add.inputs[1])
    L.new(add.outputs["Shader"], out.inputs["Volume"])
    return m, rip


def make_fog_material():
    m, nt, out = mat_nodes("M_Fog")
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = (0.52, 0.66, 0.9, 1)
    vol.inputs["Density"].default_value = 0.075
    vol.inputs["Anisotropy"].default_value = 0.35
    vol.inputs["Absorption Color"].default_value = (0.9, 0.92, 0.95, 1)
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return m


def make_lantern_glass():
    m, nt, out = mat_nodes("M_LanternGlow")
    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "Glow"
    em.inputs["Color"].default_value = (1.0, 0.42, 0.1, 1)
    em.inputs["Strength"].default_value = 30.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m, em


def setup_world():
    w = bpy.data.worlds.new("Dawn")
    bpy.context.scene.world = w
    if hasattr(w, "use_nodes"):
        w.use_nodes = True
    nt = w.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.10, 0.14, 0.21, 1)      # horizon: cold pale grey
    cr.elements[1].position = 0.45
    cr.elements[1].color = (0.035, 0.05, 0.075, 1)      # zenith: deep blue-grey
    e = cr.elements.new(0.06)
    e.color = (0.19, 0.165, 0.16, 1)                   # faint warm dawn band
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return w


# ---------------------------------------------------------------------------
# scene layout (world units = metres, camera looks along +Y, +X = frame right)
# ---------------------------------------------------------------------------

DECK_Z = 0.45
FIG_POS = Vector((0.98, 3.55, DECK_Z))
FIG_YAW = math.radians(20.0)  # facing (-0.34, 0.94): away from camera, toward the light
PIER_START = Vector((4.9, -4.2))
PIER_END = Vector((0.80, 3.95))          # last dry plank
PIER_DIR = (PIER_END - PIER_START).normalized()
PIER_W = 2.0
SUNK_LEN = 9.0


def lantern_state(t):
    """Lantern path: right -> left at depth, ends under the drowned pier."""
    # stays in open water in front of the pier (visible from above), then slips
    # under the drowned section of the deck; screen-x decreases the whole time
    x = hermite([(0.0, 3.9, -0.7), (4.0, 0.9, -0.75), (5.5, -0.3, -0.6), (8.0, -0.95, -0.15)], t)
    y = hermite([(0.0, 6.0, -0.5), (4.0, 3.2, -0.5), (5.5, 3.6, 0.9), (8.0, 6.4, 0.6)], t)
    z = hermite([(0.0, -1.05, 0.05), (3.5, -0.75, 0.05), (5.3, -0.72, -0.1), (6.8, -1.3, -0.3), (8.0, -1.6, -0.1)], t)
    fade = 1.0 - smooth((t - 5.6) / 1.8)  # dims 5.6s -> 7.4s
    return Vector((x, y, z)), fade


def camera_state(t):
    x = hermite([(0.0, 0.12, 0.0), (2.0, 0.08, -0.02), (5.0, 0.0, -0.01), (7.5, 0.0, 0.0)], t)
    y = hermite([(0.0, -1.70, 0.08), (2.0, -1.52, 0.10), (3.4, -1.30, 0.14),
                 (5.0, -1.12, 0.06), (7.5, -1.05, 0.0)], t)
    z = hermite([(0.0, -1.25, 0.04), (2.0, -1.02, 0.30), (3.4, 0.0, 0.32),
                 (5.0, 0.72, 0.22), (7.5, 0.95, 0.0)], t)
    pitch = hermite([(0.0, 7.0, 0.1), (2.0, 7.0, -1.8), (3.4, -1.5, -5.2),
                     (5.0, -8.6, -1.6), (7.5, -10.0, 0.0)], t)
    roll = hermite([(0.0, 0.8, 0.0), (2.0, 0.4, -0.3), (3.4, 0.0, -0.1), (7.5, 0.0, 0.0)], t)
    return Vector((x, y, z)), pitch, roll


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def clear_scene():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for blk in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                bpy.data.cameras, bpy.data.worlds):
        for d in list(blk):
            blk.remove(d)


def build_water(col):
    mat, rip = make_water_material()
    bm = bmesh.new()
    seg = 340
    size = 34.0
    bmesh.ops.create_grid(bm, x_segments=seg, y_segments=seg, size=size / 2)
    ext = bmesh.ops.extrude_face_region(bm, geom=bm.faces[:], use_keep_orig=True)
    new_verts = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0, 0, -5.0), verts=new_verts)
    bottom = [f for f in bm.faces if all(v.co.z < -4.9 for v in f.verts)]
    bmesh.ops.dissolve_faces(bm, faces=bottom)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ob = mesh_object("Water", bm, col, smooth_shade=True)
    ob.location = (0, 6.0, 0)
    ob.data.materials.append(mat)
    oc = ob.modifiers.new("SmallWaves", "OCEAN")
    oc.geometry_mode = "DISPLACE"
    oc.resolution = 12
    oc.spatial_size = 24
    oc.wave_scale = 0.13
    oc.wave_scale_min = 0.02
    oc.wind_velocity = 4.2
    oc.choppiness = 0.55
    oc.wave_alignment = 0.35
    oc.wave_direction = 0.0           # waves/current travel toward +X (left -> right)
    oc.damping = 0.5
    oc.random_seed = 3
    oc.time = 0.0
    oc.keyframe_insert("time", frame=1)
    oc.time = 8.0 * 0.9
    oc.keyframe_insert("time", frame=FRAMES)
    # ripple bump animation (noise W)
    rip.inputs["W"].default_value = 0.0
    rip.inputs["W"].keyframe_insert("default_value", frame=1)
    rip.inputs["W"].default_value = 1.6
    rip.inputs["W"].keyframe_insert("default_value", frame=FRAMES)
    # gentle drift of the ripple pattern with the current (+X)
    mp = [n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeMapping"][0]
    mp.inputs["Location"].default_value = (0, 0, 0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=1)
    mp.inputs["Location"].default_value = (-1.8, 0, 0)
    mp.inputs["Location"].keyframe_insert("default_value", frame=FRAMES)

    # seabed
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=60, y_segments=60, size=17)
    rnd = random.Random(SEED)
    for v in bm.verts:
        v.co.z = 0.12 * math.sin(v.co.x * 0.7) * math.cos(v.co.y * 0.5) + rnd.uniform(-0.04, 0.04)
    sb = mesh_object("Seabed", bm, col, smooth_shade=True)
    sb.location = (0, 6.0, -3.4)
    sb.data.materials.append(make_simple("M_Silt", (0.035, 0.04, 0.035, 1), rough=0.9, bump=0.4, bump_scale=6))

    # suspended particles (underwater depth cue; drift with the current, +X)
    bm = bmesh.new()
    rnd = random.Random(SEED + 1)
    for _ in range(420):
        p = Vector((rnd.uniform(-4, 4), rnd.uniform(-1.0, 9.0), rnd.uniform(-3.0, -0.15)))
        bm_sphere(bm, Matrix.Translation(p), rnd.uniform(0.006, 0.016), subdiv=1)
    motes = mesh_object("Motes", bm, col)
    motes.data.materials.append(make_simple("M_Motes", (0.55, 0.6, 0.55, 1), rough=0.8))
    motes.location = (-0.3, 0, 0)
    motes.keyframe_insert("location", frame=1)
    motes.location = (0.55, 0, 0.05)
    motes.keyframe_insert("location", frame=FRAMES)
    motes.visible_shadow = False
    return ob


def build_pier(col):
    rnd = random.Random(SEED + 2)
    m_post = make_wood("M_WoodPost", (0.05, 0.04, 0.032, 1), (0.13, 0.10, 0.075, 1), "Z", wet=0.3)
    m_plank = make_wood("M_WoodPlank", (0.06, 0.047, 0.035, 1), (0.15, 0.115, 0.085, 1), "X", wet=0.45)
    side = Vector((PIER_DIR.y, -PIER_DIR.x))  # right-hand normal
    yaw = math.atan2(PIER_DIR.y, PIER_DIR.x)

    def deck_z(s):
        # s = distance from PIER_END along PIER_DIR (negative = dry part)
        if s <= 0:
            return DECK_Z
        return DECK_Z - 1.05 * smooth(s / 3.5) - 0.06 * s

    total_dry = (PIER_END - PIER_START).length
    posts = bmesh.new()
    planks = bmesh.new()

    # pilings
    s = -total_dry
    while s < SUNK_LEN:
        base = PIER_END + PIER_DIR * s
        for k in (-1, 1):
            p2 = base + side * (k * (PIER_W / 2 + 0.06))
            if s <= 0:
                top = DECK_Z + rnd.uniform(0.05, 0.55)
            else:
                top = rnd.uniform(-0.25, 1.1) if rnd.random() > 0.25 else rnd.uniform(-1.4, -0.6)
            bottom = -3.6
            h = top - bottom
            tilt = Vector((rnd.uniform(-0.05, 0.05), rnd.uniform(-0.05, 0.05), 1.0))
            if s > 0:
                tilt += Vector((rnd.uniform(-0.12, 0.12), rnd.uniform(-0.12, 0.12), 0))
            r = rnd.uniform(0.11, 0.15)
            c = Vector((p2.x, p2.y, bottom)) + tilt.normalized() * (h / 2)
            bm_cyl(posts, look_dir_matrix(c, tilt), r * 1.05, r * rnd.uniform(0.6, 0.9), h, segs=12)
        s += 1.9

    # stringers + planks
    s = -total_dry
    step = 0.245
    while s < SUNK_LEN - 0.5:
        z = deck_z(s)
        missing = s > 0.3 and rnd.random() < (0.25 + 0.05 * s)
        if not missing:
            base = PIER_END + PIER_DIR * s
            jitter = rnd.uniform(-0.04, 0.04) + (rnd.uniform(-0.25, 0.25) if s > 0 else 0)
            length = PIER_W * rnd.uniform(0.92, 1.05) * (rnd.uniform(0.55, 1.0) if s > 1.5 else 1.0)
            m = (Matrix.Translation((base.x, base.y, z - 0.02)) @
                 Matrix.Rotation(yaw + jitter, 4, "Z") @
                 Matrix.Rotation(rnd.uniform(-0.03, 0.03) + (rnd.uniform(-0.12, 0.12) if s > 0 else 0), 4, "X"))
            bm_box(planks, m, (0.22, length, 0.045))
        s += step
    for k in (-1, 1):
        for a, b in ((-total_dry, 0.0), (0.0, SUNK_LEN - 1.5)):
            n = 10
            for i in range(n):
                s0 = a + (b - a) * i / n
                s1 = a + (b - a) * (i + 1) / n
                p0 = PIER_END + PIER_DIR * s0 + side * (k * PIER_W * 0.38)
                p1 = PIER_END + PIER_DIR * s1 + side * (k * PIER_W * 0.38)
                v0 = Vector((p0.x, p0.y, deck_z(s0) - 0.13))
                v1 = Vector((p1.x, p1.y, deck_z(s1) - 0.13))
                bm_box(planks, look_dir_matrix((v0 + v1) / 2, v1 - v0), (0.12, 0.2, (v1 - v0).length + 0.01))
    po = mesh_object("Pier_Pilings", posts, col)
    po.data.materials.append(m_post)
    pl = mesh_object("Pier_Deck", planks, col)
    pl.data.materials.append(m_plank)

    # lone mooring post next to the underwater camera (foreground anchor)
    bm = bmesh.new()
    bm_cyl(bm, look_dir_matrix((-1.25, 0.75, -1.25), (0.03, -0.02, 1)), 0.13, 0.085, 4.7, segs=16)
    mp = mesh_object("Mooring_Post", bm, col, smooth_shade=True)
    mp.data.materials.append(m_post)

    # distant posts in the fog
    bm = bmesh.new()
    for i in range(16):
        x = rnd.uniform(-9, 7)
        y = rnd.uniform(11, 26)
        top = rnd.uniform(0.3, 2.2)
        tilt = Vector((rnd.uniform(-0.15, 0.15), rnd.uniform(-0.1, 0.1), 1))
        h = top + 3.5
        c = Vector((x, y, -3.5)) + tilt.normalized() * h / 2
        bm_cyl(bm, look_dir_matrix(c, tilt), 0.15, rnd.uniform(0.08, 0.13), h, segs=8)
    fp = mesh_object("Far_Posts", bm, col)
    fp.data.materials.append(m_post)


def bm_lathe(bm, rings, segs=24, cap_top=False, cap_bottom=False):
    """rings: list of (z, rx, ry, cy) -> elliptical loft around Z."""
    loops = []
    for z, rx, ry, cy in rings:
        loops.append([bm.verts.new((rx * math.cos(2 * math.pi * i / segs),
                                    cy + ry * math.sin(2 * math.pi * i / segs), z)) for i in range(segs)])
    for a, b in zip(loops, loops[1:]):
        for i in range(segs):
            bm.faces.new((a[i], a[(i + 1) % segs], b[(i + 1) % segs], b[i]))
    if cap_bottom:
        bm.faces.new(list(reversed(loops[0])))
    if cap_top:
        bm.faces.new(loops[-1])


def bm_tube(bm, pts, radii, segs=12):
    """Tube along a polyline with a radius per point, capped."""
    pts = [Vector(p) for p in pts]
    loops = []
    for i, (p, r) in enumerate(zip(pts, radii)):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        u = d.orthogonal().normalized()
        v = d.cross(u).normalized()
        loops.append([bm.verts.new(p + r * (math.cos(a) * u + math.sin(a) * v))
                      for a in (2 * math.pi * k / segs for k in range(segs))])
    for a, b in zip(loops, loops[1:]):
        for i in range(segs):
            bm.faces.new((a[i], a[(i + 1) % segs], b[(i + 1) % segs], b[i]))
    bm.faces.new(list(reversed(loops[0])))
    bm.faces.new(loops[-1])


def build_character(col):
    """Placeholder figure (no name, no identity): featureless, hooded, long dark
    wet coat, standing with its back to the camera. Face is never framed."""
    m_coat = make_simple("M_WetCoat", (0.03, 0.033, 0.038, 1), rough=0.4, coat=0.6, bump=0.15, bump_scale=9)
    m_trousers = make_simple("M_WetCloth", (0.022, 0.022, 0.025, 1), rough=0.5, coat=0.35, bump=0.1, bump_scale=20)
    m_boot = make_simple("M_Boots", (0.02, 0.017, 0.015, 1), rough=0.3, coat=0.7)
    root = bpy.data.objects.new("Figure_Root", None)
    link(root, col)
    root.location = FIG_POS
    root.rotation_euler = (0, 0, FIG_YAW)

    def part(name, bm, mat, parent, levels=2):
        ob = mesh_object(name, bm, col, True)
        ob.data.materials.append(mat)
        ob.parent = parent
        if levels:
            sub = ob.modifiers.new("Smooth", "SUBSURF")
            sub.levels = levels
            sub.render_levels = levels
        return ob

    # --- static lower body: boots, legs, coat skirt (feet never move)
    bm = bmesh.new()
    for x in (-0.105, 0.105):
        bm_box(bm, Matrix.Translation((x, 0.045, 0.0515)), (0.11, 0.29, 0.12))  # subsurf-rounded sole sits on the plank top
    part("Fig_Boots", bm, m_boot, root, levels=1)
    bm = bmesh.new()
    for x in (-0.1, 0.1):
        bm_tube(bm, [(x, 0.0, 0.10), (x, 0.0, 0.45), (x * 0.95, 0.0, 0.85)], [0.062, 0.07, 0.085])
    part("Fig_Legs", bm, m_trousers, root, levels=1)
    bm = bmesh.new()
    bm_lathe(bm, [(0.40, 0.275, 0.225, -0.02), (0.55, 0.255, 0.205, -0.015), (0.75, 0.225, 0.175, -0.01),
                  (0.92, 0.2, 0.155, 0.0), (1.04, 0.192, 0.148, 0.0)], segs=28)
    part("Fig_CoatSkirt", bm, m_coat, root)

    # --- upper body on a hip pivot -> leans toward the light, feet stay planted
    hip = bpy.data.objects.new("Fig_LeanPivot", None)
    link(hip, col)
    hip.parent = root
    hip.location = (0, 0, 1.0)
    bm = bmesh.new()
    bm_lathe(bm, [(-0.07, 0.19, 0.148, 0.0), (0.10, 0.2, 0.152, 0.0), (0.28, 0.215, 0.16, 0.005),
                  (0.42, 0.225, 0.155, 0.0), (0.50, 0.215, 0.14, -0.005), (0.55, 0.15, 0.11, -0.01),
                  (0.59, 0.085, 0.08, -0.01)], segs=28, cap_top=True)
    part("Fig_Torso", bm, m_coat, hip)
    bm = bmesh.new()
    for x in (-1, 1):
        bm_tube(bm, [(x * 0.205, -0.005, 0.47), (x * 0.245, 0.0, 0.33), (x * 0.25, 0.04, 0.15),
                     (x * 0.235, 0.10, -0.06), (x * 0.228, 0.115, -0.11)],
                [0.07, 0.068, 0.058, 0.055, 0.058])
        bm_sphere(bm, Matrix.Translation((x * 0.226, 0.125, -0.16)) @ Matrix.Diagonal((0.8, 0.9, 1.25, 1)), 0.048, subdiv=2)
    part("Fig_Arms", bm, m_coat, hip, levels=1)
    bm = bmesh.new()
    bm_sphere(bm, Matrix.Translation((0, 0.0, 0.71)), 0.1, subdiv=3)  # featureless head (never framed)
    bm_sphere(bm, Matrix.Translation((0, -0.03, 0.72)) @ Matrix.Diagonal((1.0, 1.05, 1.1, 1)), 0.13, subdiv=3)  # hood
    part("Fig_HeadHood", bm, m_coat, hip, levels=1)

    # lean: 5.1s -> 7.0s, then hold
    for f in range(1, FRAMES + 1, 2):
        t = frame_time(f)
        k = smooth((t - 5.1) / 1.9)
        hip.rotation_euler = (math.radians(-11.0 * k), math.radians(-3.0 * k), math.radians(7.0 * k))
        hip.keyframe_insert("rotation_euler", frame=f)
    hip.keyframe_insert("rotation_euler", frame=FRAMES)
    return root, hip


def build_lantern(col):
    m_metal = make_simple("M_LanternBrass", (0.22, 0.15, 0.07, 1), rough=0.5, metallic=1.0)
    m_glow, glow = make_lantern_glass()
    root = bpy.data.objects.new("Lantern_Root", None)
    link(root, col)
    bm = bmesh.new()
    bm_cyl(bm, Matrix.Translation((0, 0, 0.11)), 0.075, 0.075, 0.02, segs=16)   # top plate
    bm_cyl(bm, Matrix.Translation((0, 0, 0.15)), 0.06, 0.02, 0.07, segs=16)    # cap
    bm_cyl(bm, Matrix.Translation((0, 0, -0.11)), 0.08, 0.08, 0.025, segs=16)  # base
    for i in range(4):
        a = i * math.pi / 2 + math.pi / 4
        bm_cyl(bm, Matrix.Translation((0.066 * math.cos(a), 0.066 * math.sin(a), 0)), 0.008, 0.008, 0.22, segs=6)
    ring = bmesh.ops.create_circle(bm, cap_ends=False, segments=20, radius=0.05)
    bmesh.ops.transform(bm, matrix=Matrix.Translation((0, 0, 0.215)) @ Matrix.Rotation(math.pi / 2, 4, "X"), verts=ring["verts"])
    cage = mesh_object("Lantern_Cage", bm, col)
    cage.data.materials.append(m_metal)
    cage.parent = root
    bm = bmesh.new()
    bm_cyl(bm, Matrix.Identity(4), 0.042, 0.05, 0.17, segs=16)
    core = mesh_object("Lantern_Glass", bm, col, smooth_shade=True)
    core.data.materials.append(m_glow)
    core.parent = root
    core.visible_shadow = False
    ld = bpy.data.lights.new("Lantern_Light", "POINT")
    ld.color = (1.0, 0.48, 0.14)
    ld.shadow_soft_size = 0.035
    lt = bpy.data.objects.new("Lantern_Light", ld)
    link(lt, col)
    lt.parent = root

    E_LIGHT = 140.0
    E_GLOW = 70.0
    for f in range(1, FRAMES + 1):
        t = frame_time(f)
        pos, fade = lantern_state(t)
        root.location = pos
        root.rotation_euler = (0.12 * math.sin(t * 1.3), 0.10 * math.sin(t * 0.9 + 1.0), 0.4 * t)
        root.keyframe_insert("location", frame=f)
        root.keyframe_insert("rotation_euler", frame=f)
        flick = 1.0 + 0.04 * math.sin(t * 17.0) + 0.03 * math.sin(t * 29.0 + 0.5)
        ld.energy = E_LIGHT * fade * flick
        ld.keyframe_insert("energy", frame=f)
        glow.inputs["Strength"].default_value = E_GLOW * fade * flick
        glow.inputs["Strength"].keyframe_insert("default_value", frame=f)
    return root


def build_debris(col):
    """Floating debris drifting with the current: LEFT -> RIGHT (+X)."""
    m = make_wood("M_Debris", (0.16, 0.14, 0.115, 1), (0.30, 0.27, 0.22, 1), "X", wet=0.5)
    rnd = random.Random(SEED + 5)
    specs = [  # (x0, y, kind, size)
        (-2.6, 1.0, "plank", (0.85, 0.14, 0.04)),
        (-4.2, 1.8, "stick", (0.9, 0.025, 0.025)),
        (-1.4, 2.5, "plank", (0.45, 0.14, 0.03)),
        (-3.4, 3.3, "board", (0.35, 0.28, 0.03)),
        (-5.0, 0.6, "stick", (0.55, 0.02, 0.02)),
        (-0.4, 1.4, "chip", (0.18, 0.08, 0.025)),
        (-5.8, 2.9, "plank", (0.9, 0.12, 0.035)),
        (-2.0, 4.1, "chip", (0.22, 0.1, 0.025)),
        (-3.0, 2.1, "plank", (0.6, 0.13, 0.035)),
        (-6.4, 1.3, "board", (0.4, 0.3, 0.03)),
        (-4.6, 3.8, "stick", (0.8, 0.03, 0.03)),
        (-7.2, 2.4, "plank", (0.7, 0.12, 0.035)),
    ]
    objs = []
    for i, (x0, y, kind, size) in enumerate(specs):
        bm = bmesh.new()
        if kind == "stick":
            bm_cyl(bm, look_dir_matrix((0, 0, 0), (1, 0, 0)), size[1], size[1] * 0.7, size[0], segs=8)
        else:
            bm_box(bm, Matrix.Identity(4), size)
        ob = mesh_object(f"Debris_{i:02d}", bm, col)
        ob.data.materials.append(m)
        speed = rnd.uniform(0.62, 0.78)
        yaw0 = rnd.uniform(-0.5, 0.5)
        ph = rnd.uniform(0, 6.28)
        for f in range(1, FRAMES + 1, 2):
            t = frame_time(f)
            ob.location = (x0 + speed * t, y + 0.03 * math.sin(t * 0.7 + ph), 0.004 + 0.018 * math.sin(t * 2.1 + ph + x0))
            ob.rotation_euler = (0.06 * math.sin(t * 1.9 + ph), 0.05 * math.sin(t * 1.4 + ph), yaw0 + 0.05 * t)
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_euler", frame=f)
        objs.append(ob)
    return objs


def float_debris(debris):
    """Re-key each debris piece's height (and tilt) on the evaluated wave surface."""
    from mathutils.kdtree import KDTree
    sc = bpy.context.scene
    water = bpy.data.objects["Water"]
    for f in range(1, FRAMES + 1, 2):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        we = water.evaluated_get(dg)
        mw = we.matrix_world
        pts = [mw @ v.co for v in we.data.vertices]
        pts = [p for p in pts if -9 < p.x < 9 and -2.5 < p.y < 6.5 and p.z > -1.0]
        kd = KDTree(len(pts))
        for i, p in enumerate(pts):
            kd.insert(p.to_2d().to_3d(), i)
        kd.balance()

        def h(x, y):
            near = kd.find_n(Vector((x, y, 0)), 4)
            wsum = sum(1.0 / (d + 1e-4) for _, _, d in near)
            return sum(pts[i].z / (d + 1e-4) for _, i, d in near) / wsum

        for ob in debris:
            x, y = ob.location.x, ob.location.y
            z = h(x, y)
            sx = (h(x + 0.15, y) - h(x - 0.15, y)) / 0.3
            sy = (h(x, y + 0.15) - h(x, y - 0.15)) / 0.3
            ob.location.z = z - 0.008
            ob.rotation_euler.x = math.atan(sy) * 0.8
            ob.rotation_euler.y = -math.atan(sx) * 0.8
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_euler", frame=f)
    sc.frame_set(1)


def build_environment(col):
    # fog box above the water
    bm = bmesh.new()
    bm_box(bm, Matrix.Translation((0, 14, 7.6)), (60, 50, 15))
    fog = mesh_object("Fog_Volume", bm, col)
    fog.data.materials.append(make_fog_material())
    fog.visible_shadow = False
    # dawn sun: low, from behind the scene (backlights the fog), faint warm
    sd = bpy.data.lights.new("Dawn_Sun", "SUN")
    sd.energy = 0.45
    sd.color = (1.0, 0.86, 0.78)
    sd.angle = math.radians(4.0)
    sun = bpy.data.objects.new("Dawn_Sun", sd)
    link(sun, col)
    sun.rotation_euler = Euler((math.radians(84.0), 0.0, math.radians(200.0)), "XYZ")
    sun.visible_transmission = False   # no sun disc through the water ceiling
    # cool soft fill from the camera side keeps the shadows readable
    fd = bpy.data.lights.new("Cool_Fill", "AREA")
    fd.energy = 140.0
    fd.size = 8.0
    fd.color = (0.55, 0.7, 0.95)
    fill = bpy.data.objects.new("Cool_Fill", fd)
    link(fill, col)
    fill.location = (-3.0, -7.0, 5.0)
    fill.visible_volume_scatter = False
    fill.rotation_euler = (math.radians(55), 0, math.radians(-25))
    setup_world()


def build_camera(col):
    cd = bpy.data.cameras.new("ShotCam")
    cd.lens = 28.0
    cd.sensor_width = 36.0
    cd.sensor_fit = "HORIZONTAL"
    cd.clip_start = 0.01
    cd.clip_end = 200.0
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 5.6
    cam = bpy.data.objects.new("ShotCam", cd)
    link(cam, col)
    bpy.context.scene.camera = cam
    for f in range(1, FRAMES + 1):
        t = frame_time(f)
        pos, pitch, roll = camera_state(t)
        cam.location = pos
        cam.rotation_euler = Euler((math.radians(90.0 + pitch), math.radians(roll), 0.0), "XYZ")
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        # focus: lantern depth underwater, the figure once above
        k = smooth((t - 2.6) / 2.2)
        cd.dof.focus_distance = (1 - k) * 6.5 + k * 4.9
        cd.dof.keyframe_insert("focus_distance", frame=f)
    return cam


def setup_render(res, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.05
    sc.cycles.use_light_tree = False     # only 4 lights: ~20% faster without it
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 6
    sc.cycles.volume_bounces = 0
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 4.0
    sc.cycles.blur_glossy = 1.0
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = FRAMES
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = "8"
    vs = sc.view_settings
    try:
        vs.view_transform = "AgX"
        for look in ("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast", "None"):
            try:
                vs.look = look
                break
            except Exception:
                continue
    except Exception:
        pass
    vs.exposure = 0.35
    vs.gamma = 1.0


def build(opts):
    clear_scene()
    random.seed(SEED)
    prefs = bpy.context.preferences.edit
    prefs.keyframe_new_interpolation_type = "LINEAR"
    cols = {n: new_collection(n) for n in ("WATER", "PIER", "CHARACTER", "LANTERN", "DEBRIS", "CAMERA", "ENVIRONMENT")}
    build_water(cols["WATER"])
    build_pier(cols["PIER"])
    build_character(cols["CHARACTER"])
    build_lantern(cols["LANTERN"])
    float_debris(build_debris(cols["DEBRIS"]))
    build_environment(cols["ENVIRONMENT"])
    build_camera(cols["CAMERA"])
    setup_render(opts["res"], opts["samples"])
    bpy.context.scene.frame_set(1)


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def framing_checks():
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    cam = sc.camera
    head = bpy.data.objects["Fig_HeadHood"]
    boots = bpy.data.objects["Fig_Boots"]
    lantern = bpy.data.objects["Lantern_Root"]
    worst = -1.0
    worst_f = None
    boot_z = set()
    lantern_x = []
    debris_x = []
    for f in range(1, FRAMES + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        he = head.evaluated_get(dg)
        mw = he.matrix_world
        lowest = 10.0
        for v in he.data.vertices:
            p = world_to_camera_view(sc, cam, mw @ v.co)
            if 0.0 <= p.x <= 1.0 and p.z > 0:
                lowest = min(lowest, p.y)
        margin = lowest - 1.0  # >0 means every visible-x head vertex is above the frame
        if worst_f is None or margin < worst:
            worst, worst_f = margin, f
        be = boots.evaluated_get(dg)
        boot_z.add(round(min((be.matrix_world @ v.co).z for v in be.data.vertices), 5))
        lantern_x.append(world_to_camera_view(sc, cam, lantern.matrix_world.translation).x)
        d = bpy.data.objects["Debris_00"]
        debris_x.append(world_to_camera_view(sc, cam, d.matrix_world.translation).x)
    print(f"[check] head: min distance above top edge = {worst:+.3f} (frame {worst_f}); must be > 0")
    print(f"[check] boot sole z over all frames: {sorted(boot_z)} (deck top = {DECK_Z})")
    print(f"[check] lantern screen-x f1={lantern_x[0]:.2f} f96={lantern_x[95]:.2f} f160={lantern_x[159]:.2f} (decreasing = right->left)")
    print(f"[check] debris_00 screen-x f1={debris_x[0]:.2f} f96={debris_x[95]:.2f} f160={debris_x[159]:.2f} (increasing = left->right)")
    for f in (1, 48, 72, 78, 84, 96, 120, 168, 180, 192):
        pos, pitch, _ = camera_state(frame_time(f))
        print(f"[check] cam f{f:3d} z={pos.z:+.3f} pitch={pitch:+.2f}")
    sc.frame_set(1)
    return worst > 0


def render(opts):
    sc = bpy.context.scene
    os.makedirs(opts["out"], exist_ok=True)
    for f in opts["frames"]:
        sc.frame_set(f)
        sc.render.filepath = os.path.join(opts["out"], f"test_f{f:03d}.png")
        bpy.ops.render.render(write_still=True)
        print("[render] wrote", sc.render.filepath, flush=True)
    if opts["anim"]:
        sc.render.use_overwrite = False      # resumable: existing frames are skipped
        sc.render.use_placeholder = True
        sc.render.filepath = os.path.join(opts["out"], "frame_")
        bpy.ops.render.render(animation=True)


def main():
    opts = parse_args()
    build(opts)
    if opts["check"]:
        ok = framing_checks()
        print("[check] head out of frame:", "PASS" if ok else "FAIL")
    if opts["save"]:
        path = os.path.join(HERE, "drowned_heirs_lantern.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
        print("[build] saved", path)
    if opts["frames"] or opts["anim"]:
        render(opts)


if __name__ == "__main__":
    main()
