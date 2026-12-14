"""Thorough edge-case and regression bug test suite for CuteNPR."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if "addon" not in sys.modules:
    pkg = types.ModuleType("addon")
    pkg.__path__ = [str(REPO_ROOT / "addon")]
    sys.modules["addon"] = pkg

sys.path.insert(0, str(REPO_ROOT))
from addon.daemon import CuteNPRDaemonClient  # noqa: E402
from tests.verify import compute_ssim, read_png_rgba  # noqa: E402

BLENDER_EXE = os.environ.get(
    "BLENDER_EXE",
    r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
)


def _run_blender_expr(expr: str, timeout: int = 180) -> str:
    res = subprocess.run(
        [BLENDER_EXE, "--factory-startup", "--background", "--python-exit-code", "1", "--python-expr", expr],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender edge-case script failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def test_daemon_odd_resolutions_cycle_and_resizes() -> None:
    daemon = CuteNPRDaemonClient()
    try:
        # 1. Odd / tiny resolutions testing 256-byte row alignment & Y-flip
        for w, h, fmt in ((1, 1, "rgba8"), (17, 13, "rgba8"), (641, 359, "rgba32f")):
            daemon.ensure_session(w, h, pixel_format=fmt, max_aovs=4)
            resp = daemon.render_frame(1)
            assert not resp["shader_errors"], f"Errors at {w}x{h} ({fmt}): {resp['shader_errors']}"
            off = resp["aov_offsets"]["Combined"]
            bpp = 4 if fmt == "rgba8" else 16
            mv = daemon.read_aov_view(off, w * h * bpp)
            try:
                dtype = np.uint8 if fmt == "rgba8" else "<f4"
                arr = np.frombuffer(mv, dtype=dtype).reshape(h, w, 4).copy()
            finally:
                mv.release()
            assert np.isfinite(arr).all(), f"Non-finite output at {w}x{h}"

        # 2. Cyclic render graph must be rejected cleanly without crashing daemon
        cyclic = {
            "name": "CyclicTest",
            "resources": [
                {"name": "a_out", "format": "Rgba16Float"},
                {"name": "b_out", "format": "Rgba16Float"},
            ],
            "passes": [
                {
                    "id": "a",
                    "kind": "stylize",
                    "inputs": {"color": "b_out"},
                    "outputs": {"color": "a_out"},
                    "params": {},
                },
                {
                    "id": "b",
                    "kind": "stylize",
                    "inputs": {"color": "a_out"},
                    "outputs": {"color": "b_out"},
                    "params": {},
                },
            ],
            "final_output": "b_out",
        }
        ack = daemon.request({"type": "SetRenderGraph", "graph_json": json.dumps(cyclic)})
        assert ack["ok"] is False and "cycle" in ack["message"].lower(), f"Expected cycle rejection: {ack}"
        assert daemon.is_alive, "Daemon died on cyclic graph"

        # 3. Rapid resize & format oscillation stress
        for i in range(10):
            w = 64 + i * 19
            h = 48 + i * 13
            fmt = "rgba8" if i % 2 == 0 else "rgba32f"
            daemon.ensure_session(w, h, pixel_format=fmt, max_aovs=4)
            r = daemon.render_frame(i + 1)
            assert not r["shader_errors"]
        print("[PASS] test_daemon_odd_resolutions_cycle_and_resizes")
    finally:
        daemon.shutdown()


def test_blender_scene_edge_cases() -> None:
    if not os.path.isfile(BLENDER_EXE):
        print("[SKIP] Blender 5.1 not found")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        script = f"""
import sys, math, bpy
from mathutils import Vector, Euler
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()

def setup_cam_and_world(scene, blue_world=True):
    if scene.world is None:
        scene.world = bpy.data.worlds.new('W')
    if scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get('Background')
        if bg:
            bg.inputs['Color'].default_value = (0.12, 0.45, 0.85, 1.0) if blue_world else (0.3, 0.3, 0.3, 1.0)
            bg.inputs['Strength'].default_value = 1.0
    cam_d = bpy.data.cameras.new('Cam')
    cam_o = bpy.data.objects.new('Cam', cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = Vector((0.0, -5.0, 0.0))
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam_o
    scene.render.engine = 'CUTE_NPR'
    scene.render.resolution_x = 160
    scene.render.resolution_y = 120
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    return cam_o

# Case 1: Empty scene renders World background (solid alpha=255, blue sky), then film_transparent (alpha=0)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
setup_cam_and_world(scene, blue_world=True)
scene.render.film_transparent = False
scene.render.filepath = {repr(str(out_dir / 'empty_opaque.png'))}
bpy.ops.render.render(write_still=True)

scene.render.film_transparent = True
scene.render.filepath = {repr(str(out_dir / 'empty_transparent.png'))}
bpy.ops.render.render(write_still=True)
scene.render.film_transparent = False

# Case 2: No camera (direct sync fallback) & No lights (Blender F12 render)
scene.camera = None
bpy.ops.mesh.primitive_cube_add(size=1.5)
from addon.daemon import get_daemon
from addon.sync import SceneSynchronizer
d_nc = get_daemon()
d_nc.ensure_session(160, 120, pixel_format='rgba8', max_aovs=2)
SceneSynchronizer().sync(d_nc, bpy.context.evaluated_depsgraph_get(), 160, 120, region_3d=None)
r_nc = d_nc.render_frame(99, requested_aovs=['Combined'])
assert not r_nc['shader_errors'], f"No-camera fallback failed: {{r_nc['shader_errors']}}"

# Now with camera, 0 lights F12 render
setup_cam_and_world(scene, blue_world=True)
scene.render.filepath = {repr(str(out_dir / 'no_cam_no_light.png'))}
bpy.ops.render.render(write_still=True)

# Case 3: Orthographic camera with shift vs Cycles silhouette
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
cam = setup_cam_and_world(scene)
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 4.0
cam.data.shift_x = 0.15
cam.data.shift_y = -0.10
bpy.ops.mesh.primitive_monkey_add(size=2.0)
scene.render.film_transparent = True
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 1
scene.render.filepath = {repr(str(out_dir / 'ortho_cycles.png'))}
bpy.ops.render.render(write_still=True)
scene.render.engine = 'CUTE_NPR'
scene.render.filepath = {repr(str(out_dir / 'ortho_cutenpr.png'))}
bpy.ops.render.render(write_still=True)
scene.render.film_transparent = False

# Case 4: Blender 5.1 Material Extractor edge cases (ShaderNodeMix RGBA, MixShader+Transparent, Diffuse, Emission, unlinked, no-node_tree, multi-material, no-UV)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
setup_cam_and_world(scene)
ld = bpy.data.lights.new('Sun', 'SUN')
ld.energy = 3.0
lo = bpy.data.objects.new('Sun', ld)
bpy.context.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(40), math.radians(15), math.radians(-25)), 'XYZ')

# ShaderNodeMix RGBA test: mix pure red (1,0,0) and pure blue (0,0,1) with factor 0.5 -> purple!
bpy.ops.mesh.primitive_plane_add(size=2.2, location=(-1.2, 0.0, 0.0))
p_mix = bpy.context.active_object
p_mix.rotation_euler = Euler((math.radians(90), 0, 0), 'XYZ')
while p_mix.data.uv_layers:
    p_mix.data.uv_layers.remove(p_mix.data.uv_layers[0]) # also tests No-UV mesh!
m_mix = bpy.data.materials.new('MixRGBA')
nt = m_mix.node_tree
bsdf = nt.nodes.get('Principled BSDF')
mix_n = nt.nodes.new('ShaderNodeMix')
mix_n.data_type = 'RGBA'
mix_n.inputs[0].default_value = 0.5
mix_n.inputs[6].default_value = (1.0, 0.0, 0.0, 1.0)
mix_n.inputs[7].default_value = (0.0, 0.0, 1.0, 1.0)
nt.links.new(mix_n.outputs[2], bsdf.inputs['Base Color'])
p_mix.data.materials.append(m_mix)

# Multi-material cube (3 distinct materials: Diffuse green, Emission yellow, Unlinked fallback)
bpy.ops.mesh.primitive_cube_add(size=1.5, location=(1.1, 0.0, 0.0))
cube = bpy.context.active_object
m_diff = bpy.data.materials.new('DiffGreen')
d_nt = m_diff.node_tree
d_nt.nodes.clear()
d_out = d_nt.nodes.new('ShaderNodeOutputMaterial')
d_bsdf = d_nt.nodes.new('ShaderNodeBsdfDiffuse')
d_bsdf.inputs['Color'].default_value = (0.1, 0.85, 0.2, 1.0)
d_nt.links.new(d_bsdf.outputs['BSDF'], d_out.inputs['Surface'])

m_em = bpy.data.materials.new('EmYellow')
e_nt = m_em.node_tree
e_nt.nodes.clear()
e_out = e_nt.nodes.new('ShaderNodeOutputMaterial')
e_n = e_nt.nodes.new('ShaderNodeEmission')
e_n.inputs['Color'].default_value = (0.95, 0.85, 0.1, 1.0)
e_n.inputs['Strength'].default_value = 1.5
e_nt.links.new(e_n.outputs['Emission'], e_out.inputs['Surface'])

m_unlinked = bpy.data.materials.new('Unlinked')
m_unlinked.diffuse_color = (0.2, 0.7, 0.9, 1.0)
m_unlinked.node_tree.nodes.clear()

cube.data.materials.append(m_diff)
cube.data.materials.append(m_em)
cube.data.materials.append(m_unlinked)
for idx, poly in enumerate(cube.data.polygons):
    poly.material_index = idx % 3

# Mix Shader + Transparent BSDF test on negative-scale mirrored plane
bpy.ops.mesh.primitive_plane_add(size=1.2, location=(0.0, -1.0, -0.7))
p_tr = bpy.context.active_object
p_tr.rotation_euler = Euler((math.radians(90), 0, 0), 'XYZ')
p_tr.scale = (-1.0, 1.0, 1.0)
m_tr = bpy.data.materials.new('MixTransp')
t_nt = m_tr.node_tree
t_out = t_nt.nodes.get('Material Output')
t_bsdf = t_nt.nodes.get('Principled BSDF')
t_bsdf.inputs['Base Color'].default_value = (0.95, 0.3, 0.6, 1.0)
t_transp = t_nt.nodes.new('ShaderNodeBsdfTransparent')
t_mix = t_nt.nodes.new('ShaderNodeMixShader')
t_mix.inputs['Fac'].default_value = 0.5
t_nt.links.new(t_transp.outputs['BSDF'], t_mix.inputs[1])
t_nt.links.new(t_bsdf.outputs['BSDF'], t_mix.inputs[2])
t_nt.links.new(t_mix.outputs['Shader'], t_out.inputs['Surface'])
p_tr.data.materials.append(m_tr)

# 0-polygon mesh + FONT + CURVE + EMPTY
zero_m = bpy.data.meshes.new('ZeroPoly')
zero_m.from_pydata([(0,0,0), (1,0,0)], [(0,1)], [])
zero_o = bpy.data.objects.new('ZeroPoly', zero_m)
bpy.context.collection.objects.link(zero_o)

bpy.ops.object.text_add(location=(0.0, 0.0, 1.2))
txt = bpy.context.active_object
txt.data.body = 'HI'
txt.data.extrude = 0.05
txt.rotation_euler = Euler((math.radians(90), 0, 0), 'XYZ')

bpy.ops.curve.primitive_bezier_circle_add(radius=0.35, location=(0.0, 0.0, -1.2))
crv = bpy.context.active_object
crv.data.bevel_depth = 0.08

empty = bpy.data.objects.new('EmptyObj', None)
bpy.context.collection.objects.link(empty)

scene.cutenpr_settings.use_taa = False
scene.render.filepath = {repr(str(out_dir / 'materials_and_geo.png'))}
bpy.ops.render.render(write_still=True)

# Case 5: Geometry Nodes instancing
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
setup_cam_and_world(scene)
ld = bpy.data.lights.new('Sun', 'SUN')
ld.energy = 3.0
lo = bpy.data.objects.new('Sun', ld)
bpy.context.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(45), 0, 0), 'XYZ')

bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=3.0)
grid = bpy.context.active_object
grid.rotation_euler = Euler((math.radians(90), 0, 0), 'XYZ')
gn_mod = grid.modifiers.new('GN', 'NODES')
gn_tree = bpy.data.node_groups.new('GNTree', 'GeometryNodeTree')
gn_mod.node_group = gn_tree
gn_tree.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
gn_tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
gi = gn_tree.nodes.new('NodeGroupInput')
go = gn_tree.nodes.new('NodeGroupOutput')
ico = gn_tree.nodes.new('GeometryNodeMeshIcoSphere')
ico.inputs['Radius'].default_value = 0.35
iop = gn_tree.nodes.new('GeometryNodeInstanceOnPoints')
gn_tree.links.new(gi.outputs['Geometry'], iop.inputs['Points'])
gn_tree.links.new(ico.outputs['Mesh'], iop.inputs['Instance'])
gn_tree.links.new(iop.outputs['Instances'], go.inputs['Geometry'])

scene.render.filepath = {repr(str(out_dir / 'geonodes.png'))}
bpy.ops.render.render(write_still=True)

addon.unregister()
"""
        _run_blender_expr(script)

        # Assertions on rendered PNGs
        emp_op = read_png_rgba(out_dir / "empty_opaque.png")
        emp_tr = read_png_rgba(out_dir / "empty_transparent.png")
        assert emp_op[..., 3].min() == 255, f"Expected solid sky alpha 255, got {emp_op[..., 3].min()}"
        assert emp_op[..., 2].mean() > emp_op[..., 0].mean(), "Expected blue World sky color"
        assert emp_tr[..., 3].max() == 0, f"Expected transparent sky alpha 0, got {emp_tr[..., 3].max()}"

        no_cam = read_png_rgba(out_dir / "no_cam_no_light.png")
        assert no_cam.shape == (120, 160, 4)

        o_cyc = read_png_rgba(out_dir / "ortho_cycles.png")
        o_npr = read_png_rgba(out_dir / "ortho_cutenpr.png")
        c_mask = np.repeat(np.where(o_cyc[..., 3:4] > 127, 255, 0).astype(np.uint8), 3, axis=2)
        n_mask = np.repeat(np.where(o_npr[..., 3:4] > 127, 255, 0).astype(np.uint8), 3, axis=2)
        ortho_ssim = compute_ssim(c_mask, n_mask)
        print(f"[EdgeCase] Ortho+shift silhouette SSIM vs Cycles: {ortho_ssim:.5f}")
        assert ortho_ssim > 0.98, f"Ortho camera mismatch: SSIM={ortho_ssim:.5f}"

        mat_geo = read_png_rgba(out_dir / "materials_and_geo.png")
        # Check purple/magenta ShaderNodeMix output on left plane (around x=40, y=60)
        left_px = mat_geo[60, 40, :3]
        assert left_px[0] > 80 and left_px[2] > 80 and left_px[1] < left_px[0], (
            f"Expected mixed red+blue (purple) from ShaderNodeMix RGBA, got {left_px}"
        )
        assert mat_geo[..., :3].std() > 15.0

        gn_img = read_png_rgba(out_dir / "geonodes.png")
        assert gn_img[..., :3].std() > 12.0, "Geometry Nodes instancing render looks empty"
        print("[PASS] test_blender_scene_edge_cases")


if __name__ == "__main__":
    test_daemon_odd_resolutions_cycle_and_resizes()
    test_blender_scene_edge_cases()
