"""Generate the canonical CuteNPR Lookdev & Visual QA calibration scene (lookdev_studio.blend)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCENES_DIR = REPO_ROOT / "tests" / "scenes"
LOOKDEV_BLEND = SCENES_DIR / "lookdev_studio.blend"


def ensure_lookdev_scene(blender_exe: str, force: bool = False) -> Path:
    """Build tests/scenes/lookdev_studio.blend via headless Blender if missing or forced."""
    if LOOKDEV_BLEND.is_file() and not force:
        return LOOKDEV_BLEND
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            blender_exe,
            "--factory-startup",
            "--background",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to generate lookdev_studio.blend:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return LOOKDEV_BLEND


def _build_in_blender() -> None:
    import bpy
    import numpy as np
    from mathutils import Euler, Vector

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import addon

    addon.register()
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        SCENES_DIR.mkdir(parents=True, exist_ok=True)

        def make_bsdf_mat(
            name: str,
            base_color: tuple[float, float, float, float],
            roughness: float = 0.4,
            metallic: float = 0.0,
            alpha: float = 1.0,
            emission: tuple[float, float, float, float] | None = None,
            emission_strength: float = 0.0,
            blend: bool = False,
        ):
            mat = bpy.data.materials.new(name)
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            bsdf.inputs["Base Color"].default_value = base_color
            bsdf.inputs["Roughness"].default_value = roughness
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Alpha"].default_value = alpha
            if emission is not None and emission_strength > 0.0:
                bsdf.inputs["Emission Color"].default_value = emission
                bsdf.inputs["Emission Strength"].default_value = emission_strength
            if blend and hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            return mat

        # 1. Studio Floor
        bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0.0, 0.0, 0.0))
        floor = bpy.context.active_object
        floor.name = "StudioFloor"
        floor.data.materials.append(
            make_bsdf_mat("Floor_Slate", (0.36, 0.40, 0.48, 1.0), roughness=0.85)
        )

        # 2. Smooth Hero Suzanne (center)
        bpy.ops.mesh.primitive_monkey_add(size=1.85, location=(0.0, 0.0, 1.08))
        suzanne = bpy.context.active_object
        suzanne.name = "HeroSuzanne"
        suzanne.rotation_euler = Euler((0.0, 0.0, math.radians(14.0)), "XYZ")
        sub = suzanne.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 2
        sub.render_levels = 2
        for p in suzanne.data.polygons:
            p.use_smooth = True
        suzanne.data.materials.append(
            make_bsdf_mat("Hero_Terracotta", (0.88, 0.54, 0.42, 1.0), roughness=0.35)
        )

        # 3. Hard-Edge Beveled Cube (left)
        bpy.ops.mesh.primitive_cube_add(size=1.18, location=(-2.0, 0.35, 0.62))
        cube = bpy.context.active_object
        cube.name = "BevelCube"
        cube.rotation_euler = Euler((0.0, 0.0, math.radians(28.0)), "XYZ")
        bev = cube.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.06
        bev.segments = 1
        cube.data.materials.append(
            make_bsdf_mat("Cube_Teal", (0.20, 0.66, 0.78, 1.0), roughness=0.45)
        )

        # 4. Per-Material Override Sphere (right)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=32, ring_count=16, radius=0.72, location=(2.0, 0.35, 0.72)
        )
        ov_sphere = bpy.context.active_object
        ov_sphere.name = "OverrideSphere"
        for p in ov_sphere.data.polygons:
            p.use_smooth = True
        ov_mat = make_bsdf_mat("Override_Coral", (0.92, 0.30, 0.38, 1.0), roughness=0.30)
        ov_mat.cutenpr_material.use_override = True
        ov_mat.cutenpr_material.cel_bands = 4
        ov_mat.cutenpr_material.cel_smoothness = 0.05
        ov_mat.cutenpr_material.shadow_tint = (0.35, 0.18, 0.52, 1.0)
        ov_mat.cutenpr_material.outline_color = (0.16, 0.04, 0.28, 1.0)
        ov_mat.cutenpr_material.rim_color = (1.0, 0.88, 0.62, 1.0)
        ov_mat.cutenpr_material.rim_intensity = 0.55
        ov_sphere.data.materials.append(ov_mat)

        # 5. Roughness / Specular Sweep Row (foreground left-center)
        rough_vals = (0.08, 0.30, 0.60, 0.90)
        xs = (-1.90, -1.30, -0.70, -0.10)
        for idx, (rx, rval) in enumerate(zip(xs, rough_vals)):
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=24, ring_count=12, radius=0.23, location=(rx, -1.65, 0.23)
            )
            sp = bpy.context.active_object
            sp.name = f"RoughnessSwatch_{idx}"
            for p in sp.data.polygons:
                p.use_smooth = True
            sp.data.materials.append(
                make_bsdf_mat(f"RoughCobalt_{int(rval * 100):02d}", (0.24, 0.44, 0.88, 1.0), roughness=rval)
            )

        # 6. Emissive Swatch (foreground center-right)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=24, ring_count=12, radius=0.22, location=(0.55, -1.65, 0.22)
        )
        em_sp = bpy.context.active_object
        em_sp.name = "EmissiveSwatch"
        for p in em_sp.data.polygons:
            p.use_smooth = True
        em_sp.data.materials.append(
            make_bsdf_mat(
                "EmissiveAmber",
                (0.95, 0.65, 0.15, 1.0),
                roughness=0.25,
                emission=(1.0, 0.72, 0.16, 1.0),
                emission_strength=1.6,
            )
        )

        # 7. Alpha-Clipped UV Orientation Card (top-left=Red, top-right=Green, bot-left=Blue, bot-right=Yellow + up arrow)
        img_size = 256
        # Build visually top-down first (row 0 = top), then flipud for Blender's bottom-up image.pixels.
        tex_topdown = np.zeros((img_size, img_size, 4), dtype=np.float32)
        yy, xx = np.mgrid[0:img_size, 0:img_size]
        top = yy < (img_size // 2)
        left = xx < (img_size // 2)
        # Red (TL), Green (TR), Blue (BL), Yellow (BR)
        tex_topdown[top & left, :3] = (0.95, 0.14, 0.14)
        tex_topdown[top & ~left, :3] = (0.14, 0.90, 0.24)
        tex_topdown[~top & left, :3] = (0.14, 0.34, 0.96)
        tex_topdown[~top & ~left, :3] = (0.96, 0.88, 0.12)

        # White upward arrow centered in card
        nx = (xx - (img_size - 1) * 0.5) / (img_size * 0.5)
        ny = (yy - (img_size - 1) * 0.5) / (img_size * 0.5)  # -1 top, +1 bottom
        arrow_head = (ny >= -0.60) & (ny <= -0.05) & (np.abs(nx) <= (ny + 0.60) * 0.68)
        arrow_shaft = (ny > -0.05) & (ny <= 0.50) & (np.abs(nx) <= 0.15)
        tex_topdown[arrow_head | arrow_shaft, :3] = (1.0, 1.0, 1.0)

        # Circular cutout alpha mask
        rad = np.sqrt(nx * nx + ny * ny)
        tex_topdown[..., 3] = np.clip((0.92 - rad) * 28.0 + 0.5, 0.0, 1.0)

        img = bpy.data.images.new("UVOrientationCard", width=img_size, height=img_size, alpha=True)
        img.pixels.foreach_set(np.ascontiguousarray(np.flipud(tex_topdown)).ravel())
        img.pack()

        bpy.ops.mesh.primitive_plane_add(size=0.78, location=(1.25, -1.55, 0.42))
        card = bpy.context.active_object
        card.name = "UVAlphaCard"
        card.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0), "XYZ")
        cmat = bpy.data.materials.new("UVCard_Mat")
        nt = cmat.node_tree
        cbsdf = nt.nodes.get("Principled BSDF")
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        nt.links.new(tex_node.outputs["Color"], cbsdf.inputs["Base Color"])
        nt.links.new(tex_node.outputs["Alpha"], cbsdf.inputs["Alpha"])
        if hasattr(cmat, "surface_render_method"):
            cmat.surface_render_method = "DITHERED"
        card.data.materials.append(cmat)

        # 8. Semi-Transparent Glass Sphere (in front of coral override sphere)
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=28, ring_count=16, radius=0.30, location=(1.95, -1.55, 0.34)
        )
        glass = bpy.context.active_object
        glass.name = "GlassSphere"
        for p in glass.data.polygons:
            p.use_smooth = True
        glass.data.materials.append(
            make_bsdf_mat(
                "Glass_Cyan",
                (0.35, 0.85, 1.0, 1.0),
                roughness=0.10,
                alpha=0.42,
                blend=True,
            )
        )

        # 9. Background Depth Cylinder
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=32, radius=0.42, depth=2.2, location=(-1.0, 2.7, 1.1)
        )
        cyl = bpy.context.active_object
        cyl.name = "DepthCylinder"
        for p in cyl.data.polygons:
            p.use_smooth = True
        cyl.data.materials.append(
            make_bsdf_mat("Cylinder_Sage", (0.42, 0.62, 0.46, 1.0), roughness=0.55)
        )

        # 10. 4-Type Studio Lighting with Light Groups
        def ensure_lg(name: str) -> None:
            if bpy.context.view_layer.lightgroups.get(name) is None:
                bpy.context.view_layer.lightgroups.add(name=name)

        def add_light(
            name: str,
            ltype: str,
            energy: float,
            color: tuple[float, float, float],
            location: tuple[float, float, float],
            lg: str,
            rot_deg: tuple[float, float, float] | None = None,
            target: tuple[float, float, float] | None = None,
            spot_deg: float = 48.0,
            area_size: float = 2.0,
        ):
            ld = bpy.data.lights.new(name, type=ltype)
            ld.energy = energy
            ld.color = color
            if ltype == "SPOT":
                ld.spot_size = math.radians(spot_deg)
                ld.spot_blend = 0.25
            elif ltype == "AREA":
                ld.size = area_size
            obj = bpy.data.objects.new(name, ld)
            bpy.context.collection.objects.link(obj)
            obj.location = Vector(location)
            if target is not None:
                obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
            elif rot_deg is not None:
                obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
            ensure_lg(lg)
            obj.lightgroup = lg
            return obj

        add_light("KeySun", "SUN", 3.2, (1.0, 0.95, 0.88), (0.0, 0.0, 5.0), "KeyGroup", rot_deg=(52.0, 18.0, -38.0))
        add_light("FillPoint", "POINT", 65.0, (0.42, 0.66, 1.0), (-3.2, -2.4, 2.2), "FillGroup")
        add_light("AccentSpot", "SPOT", 220.0, (1.0, 0.46, 0.72), (2.8, -2.5, 2.8), "AccentGroup", target=(0.0, 0.0, 0.75), spot_deg=48.0)
        add_light("TopArea", "AREA", 90.0, (0.95, 0.97, 1.0), (0.0, -1.0, 3.8), "AreaGroup", target=(0.0, 0.0, 0.6), area_size=2.4)

        # 11. Camera + 12-Frame Turntable Rig
        cam_data = bpy.data.cameras.new("StudioCam")
        cam_data.lens = 36.0
        cam_data.clip_start = 0.1
        cam_data.clip_end = 60.0
        cam = bpy.data.objects.new("StudioCam", cam_data)
        bpy.context.collection.objects.link(cam)
        cam.location = Vector((0.0, -7.2, 2.35))
        cam.rotation_euler = (Vector((0.0, 0.0, 0.55)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam

        pivot = bpy.data.objects.new("OrbitPivot", None)
        bpy.context.collection.objects.link(pivot)
        pivot.location = Vector((0.0, 0.0, 0.55))
        cam.parent = pivot
        cam.matrix_parent_inverse = pivot.matrix_world.inverted()
        pivot.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        pivot.keyframe_insert(data_path="rotation_euler", frame=1)
        pivot.rotation_euler = Euler((0.0, 0.0, math.tau), "XYZ")
        pivot.keyframe_insert(data_path="rotation_euler", frame=13)
        if pivot.animation_data and pivot.animation_data.action:
            for fc in getattr(pivot.animation_data.action, "fcurves", []):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

        # 12. World Background
        if scene.world is None:
            scene.world = bpy.data.worlds.new("LookdevWorld")
        if scene.world.node_tree:
            bg = scene.world.node_tree.nodes.get("Background")
            if bg:
                bg.inputs["Color"].default_value = (0.32, 0.44, 0.68, 1.0)
                bg.inputs["Strength"].default_value = 1.0

        scene.frame_start = 1
        scene.frame_end = 12
        scene.frame_set(1)
        scene.render.engine = "CUTE_NPR"
        scene.render.resolution_x = 640
        scene.render.resolution_y = 480
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

        bpy.ops.wm.save_as_mainfile(filepath=str(LOOKDEV_BLEND))
        print(f"Generated lookdev studio scene: {LOOKDEV_BLEND}")
    finally:
        addon.unregister()


if __name__ == "__main__":
    _build_in_blender()
