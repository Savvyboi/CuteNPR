"""Headless Blender runner, PNG decoder, and Wang et al. SSIM verification harness."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BLENDER_EXE = os.environ.get(
    "BLENDER_EXE",
    r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
)


def _import_addon_submodule(modname: str):
    if "addon" not in sys.modules:
        pkg = types.ModuleType("addon")
        pkg.__path__ = [str(REPO_ROOT / "addon")]
        sys.modules["addon"] = pkg
    if "addon.nodes" not in sys.modules:
        npkg = types.ModuleType("addon.nodes")
        npkg.__path__ = [str(REPO_ROOT / "addon" / "nodes")]
        sys.modules["addon.nodes"] = npkg
    import importlib

    return importlib.import_module(modname)


def read_png_rgba(path: Path) -> np.ndarray:
    """Minimal pure-Python + numpy PNG decoder supporting 8/16-bit RGB/RGBA/Grayscale."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG file: {path}"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            assert bit_depth in (8, 16) and comp == 0 and flt == 0 and interlace == 0, (
                f"Unsupported PNG format: bd={bit_depth} ct={color_type} il={interlace}"
            )
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break

    channels = {0: 1, 2: 3, 6: 4}[color_type]
    bpp = channels * (2 if bit_depth == 16 else 1)
    raw = zlib.decompress(bytes(idat))
    stride = width * bpp
    out = np.zeros((height, width, channels), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    idx = 0

    for y in range(height):
        ftype = raw[idx]
        idx += 1
        scan = np.frombuffer(raw[idx : idx + stride], dtype=np.uint8).astype(np.int32)
        idx += stride
        if ftype == 0:
            recon = scan
        elif ftype == 1:
            recon = scan.copy()
            for i in range(bpp, stride):
                recon[i] = (recon[i] + recon[i - bpp]) & 0xFF
        elif ftype == 2:
            recon = (scan + prev.astype(np.int32)) & 0xFF
        elif ftype == 3:
            recon = scan.copy()
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = int(prev[i])
                recon[i] = (recon[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            recon = scan.copy()
            for i in range(stride):
                a = recon[i - bpp] if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter type {ftype}")

        prev = recon.astype(np.uint8)
        if bit_depth == 16:
            out[y] = (
                np.frombuffer(prev.tobytes(), dtype=">u2").reshape(width, channels) >> 8
            ).astype(np.uint8)
        else:
            out[y] = prev.reshape(width, channels)

    if channels == 4:
        return out
    if channels == 3:
        alpha = np.full((height, width, 1), 255, dtype=np.uint8)
        return np.concatenate([out, alpha], axis=2)
    rgb = np.repeat(out, 3, axis=2)
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Wang et al. windowed SSIM over RGB channels in [0, 1]."""
    assert img_a.shape == img_b.shape, f"Shape mismatch: {img_a.shape} vs {img_b.shape}"
    a = img_a[..., :3].astype(np.float64) / 255.0
    b = img_b[..., :3].astype(np.float64) / 255.0

    k = 7
    pad = k // 2

    def box_blur(arr: np.ndarray) -> np.ndarray:
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        cs = np.cumsum(padded, axis=0)
        cs = np.pad(cs, ((1, 0), (0, 0), (0, 0)), mode="constant")
        vert = cs[k:] - cs[:-k]
        cs2 = np.cumsum(vert, axis=1)
        cs2 = np.pad(cs2, ((0, 0), (1, 0), (0, 0)), mode="constant")
        return (cs2[:, k:] - cs2[:, :-k]) / (k * k)

    mu_a = box_blur(a)
    mu_b = box_blur(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(box_blur(a * a) - mu_a2, 0.0)
    sig_b2 = np.maximum(box_blur(b * b) - mu_b2, 0.0)
    sig_ab = box_blur(a * b) - mu_ab

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / den))


def run_blender_script(blend_path: Path | None, python_expr: str, timeout: int = 180) -> str:
    cmd = [BLENDER_EXE, "--factory-startup", "--background", "--python-exit-code", "1"]
    if blend_path is not None:
        cmd.append(str(blend_path))
    cmd.extend(["--python-expr", python_expr])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender command failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def render_scene_preset(scene_name: str, preset: str, out_png: Path) -> np.ndarray:
    scene_path = REPO_ROOT / "tests" / "scenes" / f"{scene_name}.blend"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.preset = {repr(preset)}
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.filepath = {repr(str(out_png))}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
    run_blender_script(scene_path, expr)
    return read_png_rgba(out_png)


def verify_gbuffer_suzanne() -> None:
    scene_path = REPO_ROOT / "tests" / "scenes" / "suzanne.blend"
    out_dir = REPO_ROOT / "tests" / "out" / "gbuffer"
    out_dir.mkdir(parents=True, exist_ok=True)

    expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 1
scene.render.film_transparent = True
scene.render.filepath = {repr(str(out_dir / 'cycles_beauty.png'))}
bpy.ops.render.render(write_still=True)

scene.render.engine = 'CUTE_NPR'
scene.render.use_compositing = True
nt = getattr(scene, 'compositing_node_group', None)
if nt is None:
    nt = bpy.data.node_groups.new('CompRef', 'CompositorNodeTree')
    scene.compositing_node_group = nt
nt.nodes.clear()
rl2 = nt.nodes.new('CompositorNodeRLayers')
out_npr = nt.nodes.new('CompositorNodeOutputFile')
out_npr.directory = {repr(str(out_dir))}
out_npr.file_name = 'npr_'
if hasattr(out_npr.format, 'media_type'):
    out_npr.format.media_type = 'IMAGE'
out_npr.format.file_format = 'PNG'
out_npr.format.color_mode = 'RGBA'
if hasattr(out_npr, 'file_output_items'):
    out_npr.file_output_items.clear()
    out_npr.file_output_items.new('RGBA', 'Albedo')
    out_npr.file_output_items.new('RGBA', 'Normal')
    out_npr.file_output_items.new('RGBA', 'Depth')
nt.links.new(rl2.outputs['CuteNPR_Albedo'], out_npr.inputs['Albedo'])
nt.links.new(rl2.outputs['CuteNPR_Normal'], out_npr.inputs['Normal'])
nt.links.new(rl2.outputs['CuteNPR_Depth'], out_npr.inputs['Depth'])
scene.render.filepath = {repr(str(out_dir / 'npr_combined.png'))}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
    run_blender_script(scene_path, expr)

    cycles_beauty = out_dir / "cycles_beauty.png"
    npr_depth = sorted(out_dir.glob("npr_*Depth*.png"))[-1]
    npr_normal = sorted(out_dir.glob("npr_*Normal*.png"))[-1]
    npr_albedo = sorted(out_dir.glob("npr_*Albedo*.png"))[-1]

    ca_img = read_png_rgba(cycles_beauty)
    nd_img = read_png_rgba(npr_depth)
    nn_img = read_png_rgba(npr_normal)
    na_img = read_png_rgba(npr_albedo)

    ca_mask = np.where(ca_img[..., 3:4] > 127, 255, 0).astype(np.uint8)
    ca_mask = np.repeat(ca_mask, 3, axis=2)
    nd_mask = np.where(nd_img[..., 3:4] > 127, 255, 0).astype(np.uint8)
    nd_mask = np.repeat(nd_mask, 3, axis=2)

    ssim_silhouette = compute_ssim(ca_mask, nd_mask)
    print(f"[GBuffer] Suzanne silhouette SSIM vs Cycles: {ssim_silhouette:.5f}")
    assert ssim_silhouette > 0.98, f"Expected SSIM > 0.98, got {ssim_silhouette:.5f}"
    assert nn_img[..., :3].std() > 10.0, "NPR_Normal looks flat/empty"
    assert na_img[..., :3].std() > 5.0, "NPR_Albedo looks flat/empty"
    print("[PASS] Phase 1 G-Buffer verification passed!")


def verify_phase2(update_golden: bool = False) -> None:
    out_dir = REPO_ROOT / "tests" / "out" / "phase2"
    golden_dir = REPO_ROOT / "tests" / "golden"
    golden_dir.mkdir(parents=True, exist_ok=True)

    imgs = {}
    for preset in ("anime", "ink", "painterly"):
        out_png = out_dir / f"suzanne_{preset}.png"
        imgs[preset] = render_scene_preset("suzanne", preset, out_png)
        assert imgs[preset][..., :3].std() > 12.0, f"{preset} render looks blank"
        golden_png = golden_dir / f"suzanne_{preset}.png"
        if update_golden or not golden_png.is_file():
            shutil.copyfile(out_png, golden_png)
            print(f"[Phase2] Updated golden {golden_png.name}")
        else:
            g_img = read_png_rgba(golden_png)
            g_ssim = compute_ssim(imgs[preset], g_img)
            print(f"[Phase2] Golden SSIM {preset}: {g_ssim:.5f}")
            assert g_ssim > 0.98, f"Golden regression for {preset}: SSIM={g_ssim:.5f}"

    # Determinism check
    anime_2 = render_scene_preset("suzanne", "anime", out_dir / "suzanne_anime_2.png")
    ssim_det = compute_ssim(imgs["anime"], anime_2)
    print(f"[Phase2] Anime rerun determinism SSIM: {ssim_det:.5f}")
    assert ssim_det > 0.99, f"Expected deterministic SSIM > 0.99, got {ssim_det}"

    # Pairwise distinctness check
    for a, b in (("anime", "ink"), ("anime", "painterly"), ("ink", "painterly")):
        s = compute_ssim(imgs[a], imgs[b])
        print(f"[Phase2] Pairwise SSIM {a} vs {b}: {s:.4f}")
        assert s < 0.92, f"Presets {a} and {b} look too similar (SSIM={s:.4f})"

    # Alpha cards + semi-transparent sphere check
    alpha_img = render_scene_preset("alpha_cards", "anime", out_dir / "alpha_cards_anime.png")
    # Check green leaf card pixels exist and red/blue glass region exists
    rgb = alpha_img[..., :3].astype(np.float32)
    green_mask = (rgb[..., 1] > rgb[..., 0] * 1.2) & (rgb[..., 1] > rgb[..., 2] * 1.2)
    assert green_mask.sum() > 200, "Expected green alpha-clipped leaf card pixels"
    blue_glass = (rgb[..., 2] > rgb[..., 0]) & (rgb[..., 2] > 90)
    assert blue_glass.sum() > 200, "Expected blended semi-transparent glass sphere pixels"
    print(f"[Phase2] alpha_cards green_px={int(green_mask.sum())} glass_px={int(blue_glass.sum())}")

    # Lights scene check
    lights_img = render_scene_preset("lights", "anime", out_dir / "lights_anime.png")
    assert lights_img[..., :3].std() > 12.0, "lights.blend render looks flat"

    # Benchmark preset-switch latency directly via daemon (< 100 ms)
    daemon_mod = _import_addon_submodule("addon.daemon")
    daemon = daemon_mod.CuteNPRDaemonClient()
    try:
        daemon.ensure_session(320, 240, pixel_format="rgba8", max_aovs=4)
        # Upload simple quad so RenderGraph executes full pipeline
        pos = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], dtype="<f4")
        nrm = np.array([[0, -1, 0]] * 4, dtype="<f4")
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype="<f4")
        idx = np.array([0, 1, 2, 0, 2, 3], dtype="<u4")
        daemon.request(
            {
                "type": "UpdateMesh",
                "mesh_id": 1,
                "geometry_hash": 1,
                "positions_f32": pos.tobytes(),
                "normals_f32": nrm.tobytes(),
                "uvs_f32": uv.tobytes(),
                "indices_u32": idx.tobytes(),
            }
        )
        daemon.request(
            {
                "type": "UpdateInstances",
                "instances": [
                    {
                        "obj_id": 1,
                        "mesh_id": 1,
                        "material_id": 0,
                        "transform_mat4": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                    }
                ],
            }
        )
        # Warmup frame
        daemon.render_frame(1)

        shader_dir = REPO_ROOT / "addon" / "shaders"
        for preset in ("ink", "painterly", "anime"):
            gjson = (shader_dir / "presets" / f"{preset}.json").read_text(encoding="utf-8")
            t0 = time.perf_counter()
            daemon.request({"type": "SetRenderGraph", "graph_json": gjson})
            daemon.render_frame(2)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[Phase2] Preset switch '{preset}' latency: {dt_ms:.2f} ms")
            assert dt_ms < 100.0, f"Preset switch '{preset}' took {dt_ms:.2f} ms (>= 100 ms)"
    finally:
        daemon.shutdown()

    print("[PASS] Phase 2 verification passed!")


def verify_phase3() -> None:
    # 1. Unit test wgsl_parser
    wgsl_parser = _import_addon_submodule("addon.nodes.wgsl_parser")
    toon_path = REPO_ROOT / "addon" / "shaders" / "custom" / "toon_rim_hatch.wgsl"
    spec = wgsl_parser.parse_wgsl_file(toon_path, shader_root=REPO_ROOT / "addon" / "shaders")
    assert spec.node_name == "Toon Rim & Hatch"
    assert spec.category == "Stylize"
    assert [p.name for p in spec.params] == ["rim_threshold", "rim_color", "hatch_scale"]
    assert abs(spec.params[0].default - 0.65) < 1e-5
    assert spec.params[1].param_type == "color"
    print("[Phase3] wgsl_parser verified on toon_rim_hatch.wgsl")

    # 2. Headless Blender 5.1 custom NodeTree + custom WGSL node + arbitrary AOV
    out_dir = REPO_ROOT / "tests" / "out" / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = REPO_ROOT / "tests" / "scenes" / "suzanne.blend"
    expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()

nt = bpy.data.node_groups.new('CustomTestGraph', 'CuteNPRRenderGraphTree')
sh = nt.nodes.new('CuteNPRShadowsNode')
lit = nt.nodes.new('CuteNPRLightingNode')
custom = nt.nodes.new('CuteNPRCustomWGSL_toon_rim_hatch')
custom.rim_threshold = 0.55
custom.hatch_scale = 16.0
out = nt.nodes.new('CuteNPROutputNode')
out.add_aov_socket('CuteNPR_CustomRim')

nt.links.new(sh.outputs['Shadow Atlas'], lit.inputs['Shadow Atlas'])
nt.links.new(lit.outputs['Lit Color'], custom.inputs['Color'])
nt.links.new(custom.outputs['Color'], out.inputs['Combined'])
nt.links.new(custom.outputs['Color'], out.inputs['CuteNPR_CustomRim'])

scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.custom_graph = nt
scene.cutenpr_settings.preset = 'custom'
scene.render.use_compositing = True

comp = getattr(scene, 'compositing_node_group', None)
if comp is None:
    comp = bpy.data.node_groups.new('CompP3', 'CompositorNodeTree')
    scene.compositing_node_group = comp
comp.nodes.clear()
rl = comp.nodes.new('CompositorNodeRLayers')
assert 'CuteNPR_CustomRim' in rl.outputs, f"Missing custom AOV socket in RLayers: {{[o.name for o in rl.outputs]}}"
fout = comp.nodes.new('CompositorNodeOutputFile')
fout.directory = {repr(str(out_dir))}
fout.file_name = 'p3_'
if hasattr(fout.format, 'media_type'):
    fout.format.media_type = 'IMAGE'
fout.format.file_format = 'PNG'
fout.format.color_mode = 'RGBA'
if hasattr(fout, 'file_output_items'):
    fout.file_output_items.clear()
    fout.file_output_items.new('RGBA', 'CustomRim')
comp.links.new(rl.outputs['CuteNPR_CustomRim'], fout.inputs['CustomRim'])

scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = {repr(str(out_dir / 'custom_combined.png'))}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
    run_blender_script(scene_path, expr)
    comb = read_png_rgba(out_dir / "custom_combined.png")
    rim_png = sorted(out_dir.glob("p3_*CustomRim*.png"))[-1]
    rim_img = read_png_rgba(rim_png)
    assert comb[..., :3].std() > 10.0 and rim_img[..., :3].std() > 10.0
    print("[Phase3] Custom NodeTree + Custom WGSL + Arbitrary AOV render passed!")

    # 3. Live hot-reload (< 200 ms) + syntax error line reporting + clean recovery
    daemon_mod = _import_addon_submodule("addon.daemon")
    custom_dir = REPO_ROOT / "addon" / "shaders" / "custom"
    tmp_wgsl = custom_dir / "_test_hotreload.wgsl"
    try:
        tmp_wgsl.write_text(
            "// @node_name: \"Test Hot\"\n"
            "// @category: \"Test\"\n"
            "@fragment\n"
            "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
            "    return vec4<f32>(1.0, 0.0, 0.0, 1.0);\n"
            "}\n",
            encoding="utf-8",
        )
        daemon = daemon_mod.CuteNPRDaemonClient()
        try:
            daemon.ensure_session(64, 64, pixel_format="rgba8", max_aovs=2)
            pos = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1]], dtype="<f4")
            nrm = np.array([[0, -1, 0]] * 3, dtype="<f4")
            uv = np.array([[0, 0], [1, 0], [1, 1]], dtype="<f4")
            idx = np.array([0, 1, 2], dtype="<u4")
            daemon.request(
                {
                    "type": "UpdateMesh",
                    "mesh_id": 1,
                    "geometry_hash": 1,
                    "positions_f32": pos.tobytes(),
                    "normals_f32": nrm.tobytes(),
                    "uvs_f32": uv.tobytes(),
                    "indices_u32": idx.tobytes(),
                }
            )
            daemon.request(
                {
                    "type": "UpdateInstances",
                    "instances": [
                        {
                            "obj_id": 1,
                            "mesh_id": 1,
                            "material_id": 0,
                            "transform_mat4": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                        }
                    ],
                }
            )
            graph = {
                "name": "HotTest",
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
                        "id": "hot",
                        "kind": "custom_wgsl",
                        "inputs": {"color": "g_albedo"},
                        "outputs": {"color": "out"},
                        "params": {},
                        "wgsl_path": "custom/_test_hotreload.wgsl",
                    },
                ],
                "final_output": "out",
                "aovs": {"Combined": "out"},
            }
            daemon.request({"type": "SetRenderGraph", "graph_json": json.dumps(graph)})
            r1 = daemon.render_frame(1)
            assert not r1["shader_errors"], f"Unexpected error: {r1['shader_errors']}"
            mv1 = daemon.read_aov_view(r1["aov_offsets"]["Combined"], 64 * 64 * 4)
            arr1 = np.frombuffer(mv1, dtype=np.uint8).reshape(64, 64, 4).copy()
            mv1.release()
            assert arr1[0, 0, 0] > 200 and arr1[0, 0, 1] < 20, f"Expected red, got {arr1[0,0]}"

            # Overwrite with green shader and verify hot-reload < 200 ms
            time.sleep(0.05)
            tmp_wgsl.write_text(
                "// @node_name: \"Test Hot\"\n"
                "// @category: \"Test\"\n"
                "@fragment\n"
                "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
                "    return vec4<f32>(0.0, 1.0, 0.0, 1.0);\n"
                "}\n",
                encoding="utf-8",
            )
            # Wait briefly for OS file watcher event then time the recompile+render frame
            t_reload = None
            r2 = None
            for _ in range(15):
                time.sleep(0.025)
                t0 = time.perf_counter()
                resp = daemon.render_frame(2)
                dt = (time.perf_counter() - t0) * 1000.0
                if resp.get("hot_reloaded"):
                    r2 = resp
                    t_reload = dt
                    break
            assert r2 is not None, "Did not receive hot_reloaded=True after modifying WGSL"
            assert t_reload < 200.0, f"Hot-reload render took {t_reload:.2f} ms (>= 200 ms)"
            mv2 = daemon.read_aov_view(r2["aov_offsets"]["Combined"], 64 * 64 * 4)
            arr2 = np.frombuffer(mv2, dtype=np.uint8).reshape(64, 64, 4).copy()
            mv2.release()
            assert arr2[0, 0, 1] > 200 and arr2[0, 0, 0] < 20, f"Expected green, got {arr2[0,0]}"
            print(f"[Phase3] Live WGSL hot-reload verified in {t_reload:.2f} ms")

            # Introduce syntax error on line 5 -> daemon must survive and report exact line
            tmp_wgsl.write_text(
                "// @node_name: \"Test Hot\"\n"
                "// @category: \"Test\"\n"
                "@fragment\n"
                "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
                "    let bad = nonexistent_ident;\n"
                "    return vec4<f32>(0.0, 0.0, 1.0, 1.0);\n"
                "}\n",
                encoding="utf-8",
            )
            r_err = None
            for _ in range(15):
                time.sleep(0.025)
                resp = daemon.render_frame(3)
                if resp.get("shader_errors"):
                    r_err = resp
                    break
            assert r_err is not None, "Expected shader_errors for broken WGSL"
            err0 = r_err["shader_errors"][0]
            assert err0["file"] == "_test_hotreload.wgsl" and err0["line"] == 5, (
                f"Expected error at _test_hotreload.wgsl:5, got {err0}"
            )
            assert daemon.is_alive, "Daemon died on broken WGSL!"
            print(f"[Phase3] Shader error reporting verified: {err0}")

            # Restore valid WGSL -> recovers cleanly
            tmp_wgsl.write_text(
                "// @node_name: \"Test Hot\"\n"
                "// @category: \"Test\"\n"
                "@fragment\n"
                "fn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n"
                "    return vec4<f32>(0.0, 0.0, 1.0, 1.0);\n"
                "}\n",
                encoding="utf-8",
            )
            recovered = False
            for _ in range(15):
                time.sleep(0.025)
                resp = daemon.render_frame(4)
                if resp.get("hot_reloaded") and not resp.get("shader_errors"):
                    recovered = True
                    break
            assert recovered, "Failed to recover after restoring valid WGSL"
            print("[PASS] Phase 3 verification passed!")
        finally:
            daemon.shutdown()
    finally:
        if tmp_wgsl.exists():
            tmp_wgsl.unlink()


def verify_orbit_120() -> None:
    out_dir = REPO_ROOT / "tests" / "out" / "orbit_120"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = REPO_ROOT / "tests" / "scenes" / "lights.blend"

    # Run inside Blender, tracking sidecar PID RSS every 10 frames via Win32 GetProcessMemoryInfo
    expr = f"""
import sys, ctypes, ctypes.wintypes, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
from addon.daemon import get_daemon

if sys.platform == "win32":
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.wintypes.DWORD),
            ("PageFaultCount", ctypes.wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    psapi = ctypes.WinDLL("psapi")
    kernel32 = ctypes.WinDLL("kernel32")

    def get_rss_mb(pid):
        h = kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return 0.0
        try:
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
            return 0.0
        finally:
            kernel32.CloseHandle(h)
else:
    def get_rss_mb(pid):
        try:
            with open(f"/proc/{{pid}}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return float(line.split()[1]) / 1024.0
        except OSError:
            pass
        return 0.0

addon.register()
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.preset = 'anime'
scene.cutenpr_settings.use_taa = True
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'

rss_samples = []
for f in range(1, 121):
    scene.frame_set(f)
    scene.render.filepath = {repr(str(out_dir))} + f"/frame_{{f:04d}}.png"
    bpy.ops.render.render(write_still=True)
    if f in (10, 30, 60, 90, 120):
        d = get_daemon()
        if d._proc is not None:
            rss_samples.append((f, get_rss_mb(d._proc.pid)))

print("RSS_SAMPLES:", rss_samples)
addon.unregister()
"""
    stdout = run_blender_script(scene_path, expr, timeout=300)
    print(stdout)

    frames = sorted(out_dir.glob("frame_*.png"))
    assert len(frames) == 120, f"Expected 120 frames, got {len(frames)}"

    prev_img = read_png_rgba(frames[0])
    frame_ssims = []
    for fpath in frames[1:]:
        cur = read_png_rgba(fpath)
        assert cur[..., :3].std() > 10.0, f"Blank/flat frame detected: {fpath.name}"
        frame_ssims.append(compute_ssim(prev_img, cur))
        prev_img = cur

    min_adj_ssim = min(frame_ssims)
    mean_adj_ssim = float(np.mean(frame_ssims))
    print(f"[Orbit120] Adjacent frame SSIM: min={min_adj_ssim:.4f} mean={mean_adj_ssim:.4f}")
    assert min_adj_ssim > 0.88, f"Severe frame flicker/jump detected: min_ssim={min_adj_ssim:.4f}"

    for line in stdout.splitlines():
        if line.startswith("RSS_SAMPLES:"):
            samples = eval(line.split("RSS_SAMPLES:", 1)[1].strip())
            if len(samples) >= 2:
                rss_10 = samples[0][1]
                rss_120 = samples[-1][1]
                growth = rss_120 - rss_10
                print(f"[Orbit120] Daemon RSS frame 10={rss_10:.1f} MB -> frame 120={rss_120:.1f} MB (delta={growth:+.1f} MB)")
                assert growth < 32.0, f"Memory leak detected: RSS grew by {growth:.1f} MB"
    print("[PASS] 120-frame orbit TAA & memory stability passed!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="suzanne")
    parser.add_argument("--preset", default="anime")
    parser.add_argument("--verify-gbuffer", action="store_true")
    parser.add_argument("--verify-phase2", action="store_true")
    parser.add_argument("--update-golden", action="store_true")
    parser.add_argument("--verify-phase3", action="store_true")
    parser.add_argument("--orbit-120", action="store_true")
    args = parser.parse_args()

    if args.verify_gbuffer:
        verify_gbuffer_suzanne()
        return
    if args.verify_phase2:
        verify_phase2(update_golden=args.update_golden)
        return
    if args.verify_phase3:
        verify_phase3()
        return
    if args.orbit_120:
        verify_orbit_120()
        return

    out_dir = REPO_ROOT / "tests" / "out" / args.scene
    out_png = out_dir / f"{args.preset}.png"
    img = render_scene_preset(args.scene, args.preset, out_png)
    print(f"[RENDERED] {out_png} shape={img.shape} mean_rgb={img[..., :3].mean():.2f}")

    golden = REPO_ROOT / "tests" / "golden" / f"{args.scene}_{args.preset}.png"
    if golden.is_file():
        g_img = read_png_rgba(golden)
        s = compute_ssim(img, g_img)
        print(f"[GOLDEN] SSIM vs {golden.name}: {s:.5f}")
        assert s > 0.98, f"Render regressed vs golden {golden.name}: SSIM={s:.5f}"


if __name__ == "__main__":
    main()
