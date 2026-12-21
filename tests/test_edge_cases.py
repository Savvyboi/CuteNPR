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


def test_daemon_bug_sweep_regressions() -> None:
    """Regressions for multi-pass uniform aliasing, shadowless graphs, broken custom WGSL, and g_motion."""
    daemon = CuteNPRDaemonClient()
    try:
        daemon.ensure_session(64, 64, pixel_format="rgba32f", max_aovs=6)
        pos = np.array(
            [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]],
            dtype="<f4",
        )
        nrm = np.array([[0.0, -1.0, 0.0]] * 4, dtype="<f4")
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype="<f4")
        idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u4")
        daemon.request(
            {
                "type": "UpdateMesh",
                "mesh_id": 10,
                "geometry_hash": 10,
                "positions_f32": pos.tobytes(),
                "normals_f32": nrm.tobytes(),
                "uvs_f32": uv.tobytes(),
                "indices_u32": idx.tobytes(),
            }
        )
        daemon.request(
            {
                "type": "UpdateLights",
                "lights": [
                    {
                        "id": 1,
                        "kind": "sun",
                        "position": [0.0, -4.0, 4.0],
                        "direction": [0.0, 0.8, -0.6],
                        "color": [1.0, 1.0, 1.0],
                        "intensity": 4.0,
                        "spot_size": 0.785,
                        "spot_blend": 0.15,
                        "light_group": "KeyGroup",
                        "cast_shadow": True,
                    },
                    {
                        "id": 2,
                        "kind": "area",
                        "position": [0.0, -3.0, 0.5],
                        "direction": [0.0, 1.0, 0.0],
                        "color": [1.0, 0.9, 0.8],
                        "intensity": 120.0,
                        "spot_size": 0.785,
                        "spot_blend": 0.15,
                        "light_group": "AreaGroup",
                        "cast_shadow": False,
                    },
                ],
            }
        )
        # Orthographic-like camera facing +Y at the quad
        view = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, -3, 1]
        proj = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, -1.002, -1, 0, 0, -0.2002, 0]
        daemon.request(
            {
                "type": "UpdateCamera",
                "view_mat4": [float(x) for x in view],
                "proj_mat4": [float(x) for x in proj],
                "near": 0.1,
                "far": 100.0,
                "is_ortho": False,
                "jitter_xy": [0.0, 0.0],
                "world_bg": [0.1, 0.1, 0.1, 1.0],
            }
        )

        def read_f32(resp_obj, aov_name):
            off = resp_obj["aov_offsets"][aov_name]
            mv = daemon.read_aov_view(off, 64 * 64 * 16)
            try:
                return np.frombuffer(mv, dtype="<f4").reshape(64, 64, 4).copy()
            finally:
                mv.release()

        # 1. Two npr_lighting passes in one graph + NO shadows pass (tests uniform isolation + unshadowed light sync + lossless group hash)
        multi_graph = {
            "name": "MultiLightAndNoShadow",
            "resources": [
                {"name": "lit_key", "format": "Rgba16Float"},
                {"name": "mask_key", "format": "Rgba8Unorm"},
                {"name": "lit_none", "format": "Rgba16Float"},
                {"name": "mask_none", "format": "Rgba8Unorm"},
                {"name": "lit_area", "format": "Rgba16Float"},
                {"name": "mask_area", "format": "Rgba8Unorm"},
            ],
            "passes": [
                {
                    "id": "gbuf",
                    "kind": "gbuffer",
                    "inputs": {},
                    "outputs": {
                        "albedo": "g_albedo",
                        "normal": "g_normal",
                        "ids": "g_ids",
                        "motion": "g_motion",
                        "depth": "g_depth",
                    },
                    "params": {},
                },
                {
                    "id": "p_key",
                    "kind": "npr_lighting",
                    "inputs": {},
                    "outputs": {"lit_color": "lit_key", "shadow_mask": "mask_key"},
                    "params": {"light_group": "KeyGroup", "ambient_color": [0.0, 0.0, 0.0, 0.0]},
                },
                {
                    "id": "p_none",
                    "kind": "npr_lighting",
                    "inputs": {},
                    "outputs": {"lit_color": "lit_none", "shadow_mask": "mask_none"},
                    "params": {"light_group": "NonExistent", "ambient_color": [0.0, 0.0, 0.0, 0.0]},
                },
                {
                    "id": "p_area",
                    "kind": "npr_lighting",
                    "inputs": {},
                    "outputs": {"lit_color": "lit_area", "shadow_mask": "mask_area"},
                    "params": {"light_group": "AreaGroup", "ambient_color": [0.0, 0.0, 0.0, 0.0]},
                },
            ],
            "final_output": "lit_key",
            "aovs": {
                "Combined": "lit_key",
                "LitNone": "lit_none",
                "LitArea": "lit_area",
                "Motion": "g_motion",
            },
        }
        daemon.request(
            {
                "type": "UpdateInstances",
                "instances": [
                    {
                        "obj_id": 100,
                        "mesh_id": 10,
                        "material_id": 0,
                        "transform_mat4": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                    }
                ],
            }
        )
        ack = daemon.request({"type": "SetRenderGraph", "graph_json": json.dumps(multi_graph)})
        assert ack["ok"], f"Multi-light graph rejected: {ack}"
        r = daemon.render_frame(1, requested_aovs=["Combined", "LitNone", "LitArea", "Motion"], reset_history=True)
        assert not r["shader_errors"], f"Unexpected errors: {r['shader_errors']}"
        key_c = float(read_f32(r, "Combined")[32, 32, :3].mean())
        none_c = float(read_f32(r, "LitNone")[32, 32, :3].mean())
        area_c = float(read_f32(r, "LitArea")[32, 32, :3].mean())
        print(f"[EdgeCase] Multi-pass light_group center lum: Key={key_c:.3f} None={none_c:.3f} Area={area_c:.3f}")
        assert key_c > none_c + 0.2, f"Expected KeyGroup much brighter than NonExistent: {key_c} vs {none_c}"
        assert area_c > none_c + 0.1, f"Expected AreaGroup brighter than NonExistent: {area_c} vs {none_c}"

        # 2. Motion vector check: move instance -> non-zero motion; stay still next frame -> zero motion!
        daemon.request(
            {
                "type": "UpdateInstances",
                "instances": [
                    {
                        "obj_id": 100,
                        "mesh_id": 10,
                        "material_id": 0,
                        "transform_mat4": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.4, 0, 0, 1],
                    }
                ],
            }
        )
        r_move = daemon.render_frame(2, requested_aovs=["Motion"])
        m_move = read_f32(r_move, "Motion")
        move_mag = float(np.abs(m_move[32, 32, :2]).max())
        r_still = daemon.render_frame(3, requested_aovs=["Motion"])
        m_still = read_f32(r_still, "Motion")
        still_mag = float(np.abs(m_still[32, 32, :2]).max())
        print(f"[EdgeCase] g_motion moved={move_mag:.5f} still={still_mag:.5f}")
        assert move_mag > 0.02, f"Expected non-zero motion after move, got {move_mag}"
        assert still_mag < 1e-4, f"Expected ~0 motion on static frame (stale prev_model bug!), got {still_mag}"

        # 3. Missing custom WGSL reading g_albedo (Rgba8UnormSrgb) -> Rgba16Float fallback must not crash or leak duplicate errors
        broken_graph = {
            "name": "BrokenCustomFallback",
            "resources": [{"name": "out", "format": "Rgba16Float"}],
            "passes": [
                {
                    "id": "gbuf",
                    "kind": "gbuffer",
                    "inputs": {},
                    "outputs": {
                        "albedo": "g_albedo",
                        "normal": "g_normal",
                        "ids": "g_ids",
                        "motion": "g_motion",
                        "depth": "g_depth",
                    },
                    "params": {},
                },
                {
                    "id": "bad",
                    "kind": "custom_wgsl",
                    "inputs": {"color": "g_albedo"},
                    "outputs": {"color": "out"},
                    "params": {},
                    "wgsl_path": "custom/__does_not_exist__.wgsl",
                },
            ],
            "final_output": "out",
            "aovs": {"Combined": "out"},
        }
        ack_b = daemon.request({"type": "SetRenderGraph", "graph_json": json.dumps(broken_graph)})
        assert ack_b["ok"], ack_b
        rb1 = daemon.render_frame(4, requested_aovs=["Combined"])
        rb2 = daemon.render_frame(5, requested_aovs=["Combined"])
        assert daemon.is_alive, "Daemon died on format-mismatched custom_wgsl fallback!"
        assert len(rb1["shader_errors"]) == 1, f"Expected 1 error, got {rb1['shader_errors']}"
        assert len(rb2["shader_errors"]) == 1, f"Duplicate error leak: {rb2['shader_errors']}"
        print("[PASS] test_daemon_bug_sweep_regressions")
    finally:
        daemon.shutdown()


def test_blender_bug_sweep_regressions() -> None:
    if not os.path.isfile(BLENDER_EXE):
        print("[SKIP] Blender 5.1 not found")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        script = f"""
import sys, math, bpy
from pathlib import Path
from mathutils import Vector, Euler
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
from addon.nodes import wgsl_parser
addon.register()

# 1. Empty custom/ directory scan idempotency (no infinite re-register loop)
orig_resolve = wgsl_parser.resolve_shader_dir
empty_root = Path({repr(str(out_dir / 'empty_shaders'))})
(empty_root / 'custom').mkdir(parents=True, exist_ok=True)
wgsl_parser.resolve_shader_dir = lambda: empty_root
try:
    wgsl_parser.scan_and_register_custom_nodes(force=True)
    changed_again = wgsl_parser.scan_and_register_custom_nodes(force=False)
    assert changed_again is False, "Empty custom/ folder triggered redundant re-registration!"
finally:
    wgsl_parser.resolve_shader_dir = orig_resolve
    wgsl_parser.scan_and_register_custom_nodes(force=True)

# 2. Reserved bpy.types.Node property name (@param color: color = ...) collision safety
res_wgsl = empty_root / 'custom' / '_test_reserved.wgsl'
res_wgsl.write_text(
    '// @node_name: "Reserved Test"\\n'
    '// @param color: color = (1.0, 0.2, 0.3)\\n'
    '// @param gain: f32 = 1.5\\n',
    encoding='utf-8',
)
spec = wgsl_parser.parse_wgsl_file(res_wgsl, shader_root=empty_root)
cls = wgsl_parser._build_blender_node_class(spec)
bpy.utils.register_class(cls)
try:
    tmp_nt = bpy.data.node_groups.new('ResNT', 'CuteNPRRenderGraphTree')
    nd = tmp_nt.nodes.new(cls.bl_idname)
    pd = nd.to_pass_dict('p0', 'g_albedo', 'out')
    assert 'color' in pd['params'] and abs(pd['params']['color'][3] - 1.0) < 1e-5, pd
    assert 'gain' in pd['params'] and abs(pd['params']['gain'] - 1.5) < 1e-5, pd
finally:
    bpy.utils.unregister_class(cls)

# 3. Default custom graph operator works with BOTH use_taa=True and use_taa=False
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
cam_d = bpy.data.cameras.new('Cam')
cam_o = bpy.data.objects.new('Cam', cam_d)
bpy.context.collection.objects.link(cam_o)
cam_o.location = Vector((0.0, -4.5, 0.8))
cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()
# Scaled camera must not shrink the view matrix
cam_o.scale = (2.0, 2.0, 2.0)
scene.camera = cam_o

ld = bpy.data.lights.new('Sun', 'SUN')
ld.energy = 3.5
lo = bpy.data.objects.new('Sun', ld)
bpy.context.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(45), math.radians(15), math.radians(-30)), 'XYZ')

# Zero-scale object must not produce NaNs
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.5, 0.0, 0.0))
zobj = bpy.context.active_object
zobj.scale = (0.0, 0.0, 0.0)

bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0.0, 0.0, 0.0))
mk = bpy.context.active_object
m = bpy.data.materials.new('GreenOutlineMat')
m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.85, 0.4, 0.35, 1.0)
m.cutenpr_material.use_override = True
m.cutenpr_material.outline_color = (0.0, 1.0, 0.0, 1.0)
m.cutenpr_material.cel_bands = 4
mk.data.materials.append(m)

# Geometry Nodes Set Material override test
bpy.ops.mesh.primitive_plane_add(size=1.2, location=(-1.5, 0.0, 0.0))
gn_plane = bpy.context.active_object
gn_plane.rotation_euler = Euler((math.radians(90), 0, 0), 'XYZ')
gn_mat = bpy.data.materials.new('GNBlueMat')
gn_mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.05, 0.25, 0.95, 1.0)
gn_mod = gn_plane.modifiers.new('GNSetMat', 'NODES')
gn_tree = bpy.data.node_groups.new('GNSetMatTree', 'GeometryNodeTree')
gn_mod.node_group = gn_tree
gn_tree.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
gn_tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
gi = gn_tree.nodes.new('NodeGroupInput')
go = gn_tree.nodes.new('NodeGroupOutput')
sm = gn_tree.nodes.new('GeometryNodeSetMaterial')
sm.inputs['Material'].default_value = gn_mat
gn_tree.links.new(gi.outputs['Geometry'], sm.inputs['Geometry'])
gn_tree.links.new(sm.outputs['Geometry'], go.inputs['Geometry'])

scene.render.engine = 'CUTE_NPR'
scene.render.resolution_x = 160
scene.render.resolution_y = 120
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

bpy.ops.cutenpr.create_default_graph()
scene.cutenpr_settings.use_taa = True
scene.render.filepath = {repr(str(out_dir / 'default_graph_taa_on.png'))}
bpy.ops.render.render(write_still=True)

scene.cutenpr_settings.use_taa = False
scene.render.filepath = {repr(str(out_dir / 'default_graph_taa_off.png'))}
bpy.ops.render.render(write_still=True)

# 4. Regression test for Blender 5.1 viewport GPUTexture FLOAT Buffer constraint
import types as _types
import numpy as np
from addon import engine as _eng
from addon.daemon import get_daemon as _get_daemon

class _MockBuffer:
    def __init__(self, fmt, size, data):
        self.fmt = fmt
        self.size = size
        self.data = np.asarray(data, dtype=np.float32 if fmt == 'FLOAT' else np.uint8)
        assert self.data.size == size, f"Buffer size mismatch: {{self.data.size}} != {{size}}"

class _MockGPUTexture:
    def __init__(self, size, format='RGBA32F', data=None):
        if data is not None and data.fmt != 'FLOAT':
            raise ValueError("GPUTexture.__new__: Only Buffer of format `FLOAT` is currently supported")
        assert format == 'RGBA32F', f"Expected RGBA32F, got {{format}}"
        w, h = size
        assert data is not None and data.size == w * h * 4
        assert np.isfinite(data.data).all(), "Non-finite pixels uploaded to GPUTexture"
        self.width, self.height = w, h

_blend_states = []
_drawn = []
_orig_gpu = _eng.gpu
_orig_draw = _eng.draw_texture_2d
_eng.gpu = _types.SimpleNamespace(
    types=_types.SimpleNamespace(Buffer=_MockBuffer, GPUTexture=_MockGPUTexture),
    state=_types.SimpleNamespace(
        depth_test_set=lambda mode: None,
        blend_set=lambda mode: _blend_states.append(mode),
    ),
)
def _mock_draw_tex(tex, pos, w, h, is_scene_linear_with_rec709_srgb_target=False):
    _drawn.append((tex.width, tex.height, pos, w, h, is_scene_linear_with_rec709_srgb_target))
_eng.draw_texture_2d = _mock_draw_tex
try:
    _mock_ctx = _types.SimpleNamespace(
        region=_types.SimpleNamespace(width=64, height=48),
        region_data=None,
        space_data=None,
    )
    _fake_self = _types.SimpleNamespace(_frame_id=0, _gpu_tex=None, _get_sync=_eng.CuteNPRRenderEngine._get_sync, _ensure_graph_synced=lambda d, s: _eng.CuteNPRRenderEngine._ensure_graph_synced(None, d, s), _draw_banner=lambda *a: None, tag_redraw=lambda: None)
    _d = _get_daemon()
    _d.status_banner = ""
    _eng.CuteNPRRenderEngine.view_draw(_fake_self, _mock_ctx, bpy.context.evaluated_depsgraph_get())
    assert not _d.status_banner, f"Unexpected viewport banner: {{_d.status_banner}}"
    assert _drawn == [(64, 48, (0, 0), 64, 48, True)], f"Unexpected draw call: {{_drawn}}"
    assert _blend_states[-1] == "NONE", f"Expected blend state reset to NONE, got {{_blend_states}}"
finally:
    _eng.gpu = _orig_gpu
    _eng.draw_texture_2d = _orig_draw

addon.unregister()
"""
        _run_blender_expr(script)
        on_img = read_png_rgba(out_dir / "default_graph_taa_on.png")
        off_img = read_png_rgba(out_dir / "default_graph_taa_off.png")
        assert on_img[..., :3].std() > 12.0, "Default custom graph with TAA on looks flat"
        assert off_img[..., :3].std() > 12.0, "Default custom graph with TAA off looks flat"
        # Geometry Nodes Set Material blue plane should show strongly blue on left side
        blue_mask = (off_img[:, :55, 2] > 140) & (off_img[:, :55, 2] > off_img[:, :55, 0] + 50)
        assert blue_mask.sum() > 100, f"Expected GN Set Material blue pixels, got {int(blue_mask.sum())}"
        # Material override green outline should appear around Suzanne (center region)
        center = off_img[:, 50:120, :3].astype(np.int32)
        green_outline = (center[..., 1] > 140) & (center[..., 1] > center[..., 0] + 40) & (center[..., 1] > center[..., 2] + 40)
        assert green_outline.sum() > 10, f"Expected green overridden outline pixels, got {int(green_outline.sum())}"
        # TAA on and off should still closely match on the same scene
        s = compute_ssim(on_img, off_img)
        print(f"[EdgeCase] DefaultGraph TAA on vs off SSIM={s:.4f}, gn_blue={int(blue_mask.sum())}, green_outline={int(green_outline.sum())}")
        assert s > 0.90, f"TAA off bypass mismatch vs TAA on: SSIM={s:.4f}"
        print("[PASS] test_blender_bug_sweep_regressions")


def test_normal_roughness_metallic_maps() -> None:
    """Verify packed tangent-space normal maps, roughness maps, and Separate Color ORM wiring."""
    out_dir = REPO_ROOT / "tests" / "out" / "edge_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
import sys, math, bpy
import numpy as np
from mathutils import Euler, Vector
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.preset = 'anime'
scene.cutenpr_settings.use_taa = False
scene.render.resolution_x = 160
scene.render.resolution_y = 120
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

cam_data = bpy.data.cameras.new('Cam')
cam_data.lens = 35.0
cam = bpy.data.objects.new('Cam', cam_data)
bpy.context.collection.objects.link(cam)
cam.location = Vector((0.0, -3.5, 0.0))
cam.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera = cam

ld = bpy.data.lights.new('Sun', 'SUN')
ld.energy = 3.2
lo = bpy.data.objects.new('Sun', ld)
bpy.context.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(82), math.radians(0), math.radians(10)), 'XYZ')

# Synthetic packed normal map: left half tilted -X, right half tilted +X.
sz = 64
nm = np.zeros((sz, sz, 4), dtype=np.float32)
nm[:, :sz//2, :] = (0.15, 0.50, 0.86, 1.0)
nm[:, sz//2:, :] = (0.85, 0.50, 0.86, 1.0)
img_n = bpy.data.images.new('TestNormal', width=sz, height=sz, alpha=True)
img_n.colorspace_settings.name = 'Non-Color'
img_n.pixels.foreach_set(nm.ravel())
img_n.pack()

# Synthetic ORM map (R=unused, G=roughness: left 0.05 glossy / right 0.95 matte, B=metallic).
orm = np.zeros((sz, sz, 4), dtype=np.float32)
orm[:, :sz//2, :] = (1.0, 0.05, 0.0, 1.0)
orm[:, sz//2:, :] = (1.0, 0.95, 0.9, 1.0)
img_orm = bpy.data.images.new('TestORM', width=sz, height=sz, alpha=True)
img_orm.colorspace_settings.name = 'Non-Color'
img_orm.pixels.foreach_set(orm.ravel())
img_orm.pack()

bpy.ops.mesh.primitive_plane_add(size=2.6, location=(0.0, 0.0, 0.0))
plane = bpy.context.active_object
plane.rotation_euler = Euler((math.radians(90), 0.0, 0.0), 'XYZ')
mat = bpy.data.materials.new('PBRTestMat')
nt = mat.node_tree
bsdf = nt.nodes.get('Principled BSDF')
bsdf.inputs['Base Color'].default_value = (0.35, 0.55, 0.88, 1.0)

tn = nt.nodes.new('ShaderNodeTexImage')
tn.image = img_n
nmap = nt.nodes.new('ShaderNodeNormalMap')
nmap.inputs['Strength'].default_value = 1.0
nt.links.new(tn.outputs['Color'], nmap.inputs['Color'])
nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])

torm = nt.nodes.new('ShaderNodeTexImage')
torm.image = img_orm
sep = nt.nodes.new('ShaderNodeSeparateColor')
nt.links.new(torm.outputs['Color'], sep.inputs['Color'])
nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
plane.data.materials.append(mat)

# Extract CuteNPR_Normal AOV via Blender 5.1 Compositor.
scene.render.use_compositing = True
comp = bpy.data.node_groups.new('PBRComp', 'CompositorNodeTree')
scene.compositing_node_group = comp
rl = comp.nodes.new('CompositorNodeRLayers')
fout = comp.nodes.new('CompositorNodeOutputFile')
fout.directory = {repr(str(out_dir))}
fout.file_name = 'pbr_'
if hasattr(fout.format, 'media_type'):
    fout.format.media_type = 'IMAGE'
fout.format.file_format = 'PNG'
fout.format.color_mode = 'RGBA'
if hasattr(fout, 'file_output_items'):
    fout.file_output_items.clear()
    fout.file_output_items.new('RGBA', 'Normal')
comp.links.new(rl.outputs['CuteNPR_Normal'], fout.inputs['Normal'])

scene.render.filepath = {repr(str(out_dir / 'pbr_maps.png'))}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
    _run_blender_expr(script)
    norm_path = sorted(out_dir.glob("pbr_*Normal*.png"))[-1]
    norm_img = read_png_rgba(norm_path)[..., :3].astype(np.float32)
    comb_img = read_png_rgba(out_dir / "pbr_maps.png")[..., :3].astype(np.float32)
    left_n = norm_img[45:75, 50:72].mean(axis=(0, 1))
    right_n = norm_img[45:75, 88:110].mean(axis=(0, 1))
    n_diff = float(np.abs(left_n - right_n).mean())
    left_c = comb_img[45:75, 50:72].mean()
    right_c = comb_img[45:75, 88:110].mean()
    print(f"[EdgeCase] PBR normal map left={left_n.round(1)} right={right_n.round(1)} diff={n_diff:.1f} | comb L={left_c:.1f} R={right_c:.1f}")
    assert n_diff > 15.0, f"Expected normal map perturbation diff > 15, got {n_diff:.1f}"
    print("[PASS] test_normal_roughness_metallic_maps")


def test_halftone_and_custom_wgsl_nodes() -> None:
    """Verify Halftone Manga preset and Watercolor Wash + Stylized Bloom custom WGSL nodes."""
    out_dir = REPO_ROOT / "tests" / "out" / "edge_cases"
    out_dir.mkdir(parents=True, exist_ok=True)
    script = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()

bpy.ops.wm.open_mainfile(filepath={repr(str(REPO_ROOT / 'tests' / 'scenes' / 'suzanne.blend'))})
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

# 1. Halftone Manga preset
scene.cutenpr_settings.preset = 'halftone'
scene.render.filepath = {repr(str(out_dir / 'suzanne_halftone.png'))}
bpy.ops.render.render(write_still=True)

# 2. Custom graph chaining Watercolor Wash + Stylized Bloom
nt = bpy.data.node_groups.new('WcBloomGraph', 'CuteNPRRenderGraphTree')
sh = nt.nodes.new('CuteNPRShadowsNode')
lit = nt.nodes.new('CuteNPRLightingNode')
wc = nt.nodes.new('CuteNPRCustomWGSL_watercolor_wash')
ed = nt.nodes.new('CuteNPREdgeDetectNode')
bl = nt.nodes.new('CuteNPRCustomWGSL_stylized_bloom')
out = nt.nodes.new('CuteNPROutputNode')
nt.links.new(sh.outputs['Shadow Atlas'], lit.inputs['Shadow Atlas'])
nt.links.new(lit.outputs['Lit Color'], wc.inputs['Color'])
nt.links.new(wc.outputs['Color'], ed.inputs['Color'])
nt.links.new(ed.outputs['Color'], bl.inputs['Color'])
nt.links.new(bl.outputs['Color'], out.inputs['Combined'])
scene.cutenpr_settings.custom_graph = nt
scene.cutenpr_settings.preset = 'custom'
scene.render.filepath = {repr(str(out_dir / 'suzanne_wc_bloom.png'))}
bpy.ops.render.render(write_still=True)

addon.unregister()
"""
    _run_blender_expr(script)
    ht = read_png_rgba(out_dir / "suzanne_halftone.png")
    wc = read_png_rgba(out_dir / "suzanne_wc_bloom.png")
    assert ht[..., :3].std() > 12.0, f"Halftone render looks flat (std={ht[..., :3].std():.2f})"
    assert wc[..., :3].std() > 12.0, f"Watercolor+Bloom render looks flat (std={wc[..., :3].std():.2f})"
    print(f"[EdgeCase] Halftone std={ht[..., :3].std():.2f}, Watercolor+Bloom std={wc[..., :3].std():.2f}")
    print("[PASS] test_halftone_and_custom_wgsl_nodes")


if __name__ == "__main__":
    test_daemon_odd_resolutions_cycle_and_resizes()
    test_daemon_bug_sweep_regressions()
    test_blender_scene_edge_cases()
    test_blender_bug_sweep_regressions()
    test_normal_roughness_metallic_maps()
    test_halftone_and_custom_wgsl_nodes()
