"""Generate canonical .blend test scenes for visual verification."""

from __future__ import annotations

import math
from pathlib import Path
import bpy
from mathutils import Euler, Vector

SCENES_DIR = Path(__file__).resolve().parent / "scenes"


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add_camera(location, target=(0.0, 0.0, 0.0), lens=42.0):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_data.clip_start = 0.1
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = Vector(location)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj
    return cam_obj


def add_sun_light(name: str, energy: float, color, rotation_deg, lightgroup: str = ""):
    ld = bpy.data.lights.new(name, type="SUN")
    ld.energy = energy
    ld.color = color
    obj = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler = Euler([math.radians(a) for a in rotation_deg], "XYZ")
    if lightgroup:
        lg = bpy.context.view_layer.lightgroups.get(lightgroup)
        if lg is None:
            lg = bpy.context.view_layer.lightgroups.add(name=lightgroup)
        obj.lightgroup = lightgroup
    return obj


def build_suzanne_scene() -> None:
    clear_scene()
    bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0.0, 0.0, 0.2))
    suzanne = bpy.context.active_object
    suzanne.name = "Suzanne"
    subsurf = suzanne.modifiers.new("Subsurf", "SUBSURF")
    subsurf.levels = 2
    subsurf.render_levels = 2
    for poly in suzanne.data.polygons:
        poly.use_smooth = True

    mat = bpy.data.materials.new("Suzanne_Mat")
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.52, 0.38, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    suzanne.data.materials.append(mat)

    # Pedestal plane
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, -0.85))
    plane = bpy.context.active_object
    pmat = bpy.data.materials.new("Floor_Mat")
    pbsdf = pmat.node_tree.nodes.get("Principled BSDF")
    pbsdf.inputs["Base Color"].default_value = (0.28, 0.34, 0.45, 1.0)
    plane.data.materials.append(pmat)

    add_sun_light("KeySun", 3.5, (1.0, 0.96, 0.88), (45.0, 15.0, -35.0))
    add_sun_light("RimSun", 1.2, (0.55, 0.78, 1.0), (-55.0, 0.0, 145.0))
    add_camera((0.0, -4.6, 1.15), target=(0.0, 0.0, 0.15))

    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    if scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.38, 0.50, 0.72, 1.0)
            bg.inputs["Strength"].default_value = 1.0
    scene.render.resolution_x = 320
    scene.render.resolution_y = 240
    scene.render.resolution_percentage = 100
    bpy.ops.wm.save_as_mainfile(filepath=str(SCENES_DIR / "suzanne.blend"))


def build_alpha_cards_scene() -> None:
    clear_scene()
    # Create 256x256 smooth SDF leaf cutout RGBA texture
    img = bpy.data.images.new("LeafAlpha", width=256, height=256, alpha=True)
    import numpy as np

    y, x = np.mgrid[0:256, 0:256]
    cx, cy = (x - 127.5) / 110.0, (y - 127.5) / 110.0
    dist = cx * cx * 1.45 + cy * cy
    alpha_mask = np.clip((0.86 - dist) * 16.0 + 0.5, 0.0, 1.0)
    rgba = np.zeros((256, 256, 4), dtype=np.float32)
    rgba[..., 0] = 0.22
    rgba[..., 1] = 0.72
    rgba[..., 2] = 0.24
    rgba[..., 3] = alpha_mask
    img.pixels.foreach_set(rgba.ravel())
    img.pack()

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-0.9, 0.0, 0.2))
    card = bpy.context.active_object
    card.rotation_euler = Euler((math.radians(90.0), 0.0, math.radians(15.0)), "XYZ")
    cmat = bpy.data.materials.new("LeafCardMat")
    nt = cmat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    if hasattr(cmat, "surface_render_method"):
        cmat.surface_render_method = "DITHERED"
    card.data.materials.append(cmat)

    # Semi-transparent glass sphere
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.85, location=(1.0, -0.3, 0.1))
    sphere = bpy.context.active_object
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    gmat = bpy.data.materials.new("GlassSphereMat")
    gbsdf = gmat.node_tree.nodes.get("Principled BSDF")
    gbsdf.inputs["Base Color"].default_value = (0.35, 0.78, 0.96, 1.0)
    gbsdf.inputs["Alpha"].default_value = 0.45
    if hasattr(gmat, "surface_render_method"):
        gmat.surface_render_method = "BLENDED"
    sphere.data.materials.append(gmat)

    # Backdrop cube behind sphere
    bpy.ops.mesh.primitive_cube_add(size=1.8, location=(1.1, 1.8, 0.1))
    back = bpy.context.active_object
    bmat = bpy.data.materials.new("BackdropMat")
    bmat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.9, 0.35, 0.25, 1.0)
    back.data.materials.append(bmat)

    add_sun_light("Sun", 3.0, (1.0, 0.97, 0.9), (45.0, 20.0, -30.0))
    add_camera((0.0, -5.0, 0.6), target=(0.0, 0.0, 0.1))
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    if scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.45, 0.55, 0.70, 1.0)
    scene.render.resolution_x = 320
    scene.render.resolution_y = 240
    bpy.ops.wm.save_as_mainfile(filepath=str(SCENES_DIR / "alpha_cards.blend"))


def build_lights_scene() -> None:
    clear_scene()
    bpy.ops.mesh.primitive_monkey_add(size=1.8, location=(0.0, 0.0, 0.35))
    suzanne = bpy.context.active_object
    subsurf = suzanne.modifiers.new("Subsurf", "SUBSURF")
    subsurf.levels = 2
    subsurf.render_levels = 2
    for poly in suzanne.data.polygons:
        poly.use_smooth = True
    mat = bpy.data.materials.new("HeroMat")
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.85, 0.72, 0.62, 1.0)
    suzanne.data.materials.append(mat)

    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, -0.7))
    plane = bpy.context.active_object
    pmat = bpy.data.materials.new("GroundMat")
    pmat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (0.55, 0.58, 0.62, 1.0)
    plane.data.materials.append(pmat)

    add_sun_light("SunKey", 2.8, (1.0, 0.92, 0.8), (50.0, 25.0, -40.0), lightgroup="KeyGroup")

    # Point light
    pt = bpy.data.lights.new("WarmPoint", type="POINT")
    pt.energy = 120.0
    pt.color = (1.0, 0.55, 0.25)
    pt_obj = bpy.data.objects.new("WarmPoint", pt)
    bpy.context.collection.objects.link(pt_obj)
    pt_obj.location = Vector((-2.2, -1.8, 1.5))

    # Spot light
    sp = bpy.data.lights.new("CoolSpot", type="SPOT")
    sp.energy = 260.0
    sp.color = (0.35, 0.7, 1.0)
    sp.spot_size = math.radians(55.0)
    sp_obj = bpy.data.objects.new("CoolSpot", sp)
    bpy.context.collection.objects.link(sp_obj)
    sp_obj.location = Vector((2.5, -2.2, 2.5))
    sp_obj.rotation_euler = (Vector((0.0, 0.0, 0.35)) - sp_obj.location).to_track_quat("-Z", "Y").to_euler()

    # 120-frame orbit camera
    cam = add_camera((0.0, -4.5, 1.2), target=(0.0, 0.0, 0.2))
    empty = bpy.data.objects.new("OrbitPivot", None)
    bpy.context.collection.objects.link(empty)
    empty.location = Vector((0.0, 0.0, 0.2))
    cam.parent = empty
    empty.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    empty.keyframe_insert(data_path="rotation_euler", frame=1)
    empty.rotation_euler = Euler((0.0, 0.0, math.tau), "XYZ")
    empty.keyframe_insert(data_path="rotation_euler", frame=121)
    if empty.animation_data and empty.animation_data.action:
        for fc in getattr(empty.animation_data.action, "fcurves", []):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    if scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs["Color"].default_value = (0.36, 0.46, 0.65, 1.0)
    scene.frame_start = 1
    scene.frame_end = 120
    scene.render.resolution_x = 320
    scene.render.resolution_y = 240
    bpy.ops.wm.save_as_mainfile(filepath=str(SCENES_DIR / "lights.blend"))


if __name__ == "__main__":
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    build_suzanne_scene()
    build_alpha_cards_scene()
    build_lights_scene()
    print("Generated all test scenes in", SCENES_DIR)
