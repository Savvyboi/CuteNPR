"""Lookdev & Visual QA runner: renders calibration studio, AOVs, diagnostics, turntable, classic scenes, and diff heatmaps."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from .image_utils import (
    analyze_image_health,
    compare_images,
    make_diff_heatmap,
    read_png_rgba,
    write_contact_sheet,
    write_png_rgba,
)
from .lookdev_scenes import ensure_lookdev_scene

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCENES_DIR = REPO_ROOT / "tests" / "scenes"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
LOOKDEV_GOLDEN_DIR = GOLDEN_DIR / "lookdev"


def _run_blender_script(blender_exe: str, blend_path: Path, expr: str, timeout: int = 300) -> str:
    res = subprocess.run(
        [
            blender_exe,
            "--factory-startup",
            "--background",
            str(blend_path),
            "--python-exit-code",
            "1",
            "--python-expr",
            expr,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Blender Lookdev render failed on {blend_path.name} (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def _check_uv_card_orientation(albedo_rgba: np.ndarray) -> tuple[bool, str]:
    """Verify UVAlphaCard quadrants in aov_albedo.png are upright (Red TL, Green TR, Blue BL, Yellow BR)."""
    h, w = albedo_rgba.shape[:2]
    # Search in lower-right foreground area where UVAlphaCard lives.
    sub = albedo_rgba[int(h * 0.45) : int(h * 0.98), int(w * 0.48) : int(w * 0.92), :3].astype(np.int32)
    r, g, b = sub[..., 0], sub[..., 1], sub[..., 2]
    # Ratio-based masks remain robust under AgX/Filmic view transforms.
    red_m = (r > g + 45) & (r > b + 45) & (r > 150)
    green_m = (g > r + 40) & (g > b + 40) & (g > 150)
    blue_m = (b > r + 40) & (b > g + 20) & (b > 150)
    yellow_m = (r > b + 45) & (g > b + 45) & (r > 170) & (g > 160) & (np.abs(r - g) < 50)

    counts = {
        "red": int(red_m.sum()),
        "green": int(green_m.sum()),
        "blue": int(blue_m.sum()),
        "yellow": int(yellow_m.sum()),
    }
    if min(counts.values()) < 4:
        return False, f"UV card quadrants not fully visible in albedo ({counts})"

    def centroid(mask: np.ndarray) -> tuple[float, float]:
        ys, xs = np.nonzero(mask)
        return float(xs.mean()), float(ys.mean())

    rx, ry = centroid(red_m)
    gx, gy = centroid(green_m)
    bx, by = centroid(blue_m)
    yx, yy = centroid(yellow_m)

    top_above_bot = (ry < by) and (gy < yy)
    left_before_right = (rx < gx) and (bx < yx)
    ok = top_above_bot and left_before_right
    detail = (
        f"R=({rx:.0f},{ry:.0f}) G=({gx:.0f},{gy:.0f}) "
        f"B=({bx:.0f},{by:.0f}) Y=({yx:.0f},{yy:.0f}) counts={counts}"
    )
    return ok, detail


def run_lookdev_qa(
    blender_exe: str,
    out_dir: Path,
    width: int = 640,
    height: int = 480,
    quick: bool = False,
    update_golden: bool = False,
) -> dict[str, Any]:
    """Run full Lookdev & Visual QA suite and return structured dashboard data."""
    t_start = time.perf_counter()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    LOOKDEV_GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    lookdev_blend = ensure_lookdev_scene(blender_exe, force=False)
    cycles_samples = 6 if quick else 12
    turntable_frames = [1, 3, 5, 7, 9, 11] if quick else list(range(1, 13))

    # --- Batch 1: Lookdev Studio (Presets, AOVs, Custom WGSL, Diagnostics, Turntable, Cycles Ref) ---
    studio_expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.frame_set(1)
scene.render.resolution_x = {width}
scene.render.resolution_y = {height}
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.film_transparent = False
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.use_taa = True

# 1. Anime preset + full AOV extraction via Blender 5.1 Compositor
scene.cutenpr_settings.preset = 'anime'
scene.render.use_compositing = True
comp = getattr(scene, 'compositing_node_group', None)
if comp is None:
    comp = bpy.data.node_groups.new('QAComp', 'CompositorNodeTree')
    scene.compositing_node_group = comp
comp.nodes.clear()
rl = comp.nodes.new('CompositorNodeRLayers')
fout = comp.nodes.new('CompositorNodeOutputFile')
fout.directory = {repr(str(img_dir))}
fout.file_name = 'aov_raw_'
if hasattr(fout.format, 'media_type'):
    fout.format.media_type = 'IMAGE'
fout.format.file_format = 'PNG'
fout.format.color_mode = 'RGBA'
aov_map = [
    ('CuteNPR_Albedo', 'Albedo'),
    ('CuteNPR_Normal', 'Normal'),
    ('CuteNPR_Depth', 'Depth'),
    ('CuteNPR_Edges', 'Edges'),
    ('CuteNPR_ShadowMask', 'ShadowMask'),
]
if hasattr(fout, 'file_output_items'):
    fout.file_output_items.clear()
    for _, label in aov_map:
        fout.file_output_items.new('RGBA', label)
for sock, label in aov_map:
    if sock in rl.outputs and label in fout.inputs:
        comp.links.new(rl.outputs[sock], fout.inputs[label])

scene.render.filepath = {repr(str(img_dir / 'lookdev_anime.png'))}
bpy.ops.render.render(write_still=True)
scene.render.use_compositing = False

# 2. Ink, Painterly & Halftone presets
for preset in ('ink', 'painterly', 'halftone'):
    scene.cutenpr_settings.preset = preset
    scene.render.filepath = {repr(str(img_dir))} + f'/lookdev_{{preset}}.png'
    bpy.ops.render.render(write_still=True)

# 3. Custom WGSL graph (Shadows -> Lighting -> ToonRimHatch -> Edges -> ForwardAlpha -> Output)
nt = bpy.data.node_groups.new('QACustomGraph', 'CuteNPRRenderGraphTree')
sh = nt.nodes.new('CuteNPRShadowsNode')
lit = nt.nodes.new('CuteNPRLightingNode')
custom = nt.nodes.new('CuteNPRCustomWGSL_toon_rim_hatch')
custom.rim_threshold = 0.58
custom.hatch_scale = 14.0
ed = nt.nodes.new('CuteNPREdgeDetectNode')
fa = nt.nodes.new('CuteNPRForwardAlphaNode')
out = nt.nodes.new('CuteNPROutputNode')
nt.links.new(sh.outputs['Shadow Atlas'], lit.inputs['Shadow Atlas'])
nt.links.new(lit.outputs['Lit Color'], custom.inputs['Color'])
nt.links.new(custom.outputs['Color'], ed.inputs['Color'])
nt.links.new(ed.outputs['Color'], fa.inputs['Color'])
nt.links.new(fa.outputs['Color'], out.inputs['Combined'])
scene.cutenpr_settings.custom_graph = nt
scene.cutenpr_settings.preset = 'custom'
scene.render.filepath = {repr(str(img_dir / 'lookdev_custom_wgsl.png'))}
bpy.ops.render.render(write_still=True)

# 4. Light-group isolation graphs (KeyGroup vs FillGroup)
def render_lg(group_name, out_path):
    lg_nt = bpy.data.node_groups.new(f'LG_{{group_name}}', 'CuteNPRRenderGraphTree')
    l_sh = lg_nt.nodes.new('CuteNPRShadowsNode')
    l_lit = lg_nt.nodes.new('CuteNPRLightingNode')
    l_lit.light_group = group_name
    l_ed = lg_nt.nodes.new('CuteNPREdgeDetectNode')
    l_fa = lg_nt.nodes.new('CuteNPRForwardAlphaNode')
    l_out = lg_nt.nodes.new('CuteNPROutputNode')
    lg_nt.links.new(l_sh.outputs['Shadow Atlas'], l_lit.inputs['Shadow Atlas'])
    lg_nt.links.new(l_lit.outputs['Lit Color'], l_ed.inputs['Color'])
    lg_nt.links.new(l_ed.outputs['Color'], l_fa.inputs['Color'])
    lg_nt.links.new(l_fa.outputs['Color'], l_out.inputs['Combined'])
    scene.cutenpr_settings.custom_graph = lg_nt
    scene.cutenpr_settings.preset = 'custom'
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)

render_lg('KeyGroup', {repr(str(img_dir / 'lookdev_lg_key.png'))})
render_lg('FillGroup', {repr(str(img_dir / 'lookdev_lg_fill.png'))})

# 5. TAA Off & Film Transparent diagnostics
scene.cutenpr_settings.preset = 'anime'
scene.cutenpr_settings.use_taa = False
scene.render.filepath = {repr(str(img_dir / 'lookdev_taa_off.png'))}
bpy.ops.render.render(write_still=True)

scene.cutenpr_settings.use_taa = True
scene.render.film_transparent = True
scene.render.filepath = {repr(str(img_dir / 'lookdev_transparent.png'))}
bpy.ops.render.render(write_still=True)
scene.render.film_transparent = False

# 6. Turntable strip
for idx, f in enumerate({repr(turntable_frames)}):
    scene.frame_set(f)
    scene.render.filepath = {repr(str(img_dir))} + f'/turntable_{{idx:02d}}.png'
    bpy.ops.render.render(write_still=True)

# 7. Cycles CPU Reference (perspective)
scene.frame_set(1)
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = {cycles_samples}
scene.render.filepath = {repr(str(img_dir / 'lookdev_cycles_ref.png'))}
bpy.ops.render.render(write_still=True)

# 8. Ortho + Shift Silhouette Comparison (Cycles vs CuteNPR)
cam = scene.camera
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 7.4
cam.data.shift_x = 0.12
cam.data.shift_y = -0.08
scene.render.film_transparent = True
scene.cycles.samples = 1
scene.render.filepath = {repr(str(img_dir / 'lookdev_ortho_cycles.png'))}
bpy.ops.render.render(write_still=True)

scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.preset = 'anime'
scene.render.filepath = {repr(str(img_dir / 'lookdev_ortho_cutenpr.png'))}
bpy.ops.render.render(write_still=True)

addon.unregister()
"""
    _run_blender_script(blender_exe, lookdev_blend, studio_expr, timeout=300)

    # Normalize compositor AOV output filenames (Blender appends frame/item labels).
    aov_files: dict[str, Path] = {}
    for label, target_name in [
        ("Albedo", "aov_albedo.png"),
        ("Normal", "aov_normal.png"),
        ("Depth", "aov_depth.png"),
        ("Edges", "aov_edges.png"),
        ("ShadowMask", "aov_shadow_mask.png"),
    ]:
        matches = sorted(img_dir.glob(f"aov_raw_*{label}*.png"))
        if matches:
            dst = img_dir / target_name
            shutil.move(str(matches[-1]), str(dst))
            aov_files[label] = dst

    # --- Batch 2: Classic test scenes (suzanne, alpha_cards, lights) ---
    suz_expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
for preset in ('anime', 'ink', 'painterly'):
    scene.cutenpr_settings.preset = preset
    scene.render.filepath = {repr(str(img_dir))} + f'/suzanne_{{preset}}.png'
    bpy.ops.render.render(write_still=True)
addon.unregister()
"""
    _run_blender_script(blender_exe, SCENES_DIR / "suzanne.blend", suz_expr, timeout=120)

    for classic_name in ("alpha_cards", "lights"):
        c_expr = f"""
import sys, bpy
sys.path.insert(0, {repr(str(REPO_ROOT))})
import addon
addon.register()
scene = bpy.context.scene
scene.render.engine = 'CUTE_NPR'
scene.cutenpr_settings.preset = 'anime'
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.filepath = {repr(str(img_dir / (classic_name + '_anime.png')))}
bpy.ops.render.render(write_still=True)
addon.unregister()
"""
        _run_blender_script(blender_exe, SCENES_DIR / f"{classic_name}.blend", c_expr, timeout=120)

    # --- Compute Metrics, Goldens, Diff Heatmaps & Health Checks ---
    imgs: dict[str, np.ndarray] = {}
    for p in sorted(img_dir.glob("*.png")):
        imgs[p.stem] = read_png_rgba(p)

    health_checks: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    gallery: list[dict[str, Any]] = []
    golden_ssims: list[float] = []

    def add_check(cid: str, name: str, passed: bool, summary: str, category: str = "lookdev") -> None:
        health_checks.append(
            {
                "id": cid,
                "name": name,
                "category": category,
                "passed": bool(passed),
                "summary": summary,
            }
        )

    def add_comparison(
        cid: str,
        label: str,
        left_stem: str,
        right_stem: str,
        diff_name: str,
        gain: float = 10.0,
        note: str = "",
    ) -> dict[str, Any]:
        left_arr = imgs[left_stem]
        right_arr = imgs[right_stem]
        metrics = compare_images(left_arr, right_arr)
        hm = make_diff_heatmap(left_arr, right_arr, gain=gain)
        diff_path = img_dir / diff_name
        write_png_rgba(diff_path, hm)
        entry = {
            "id": cid,
            "label": label,
            "left": f"images/{left_stem}.png",
            "right": f"images/{right_stem}.png",
            "diff": f"images/{diff_name}",
            "gain": gain,
            "metrics": metrics,
            "note": note,
        }
        comparisons.append(entry)
        return entry

    # Preset matrix gallery & non-blank checks
    lookdev_cards = [
        ("lookdev_anime", "Anime Cel", "Preset · Studio"),
        ("lookdev_ink", "Ink & Hatch", "Preset · Studio"),
        ("lookdev_painterly", "Painterly", "Preset · Studio"),
        ("lookdev_halftone", "Halftone Manga", "Preset · Studio"),
        ("lookdev_custom_wgsl", "Custom WGSL", "Toon Rim & Hatch"),
        ("lookdev_cycles_ref", "Cycles Reference", f"CPU · {cycles_samples} spp"),
        ("suzanne_anime", "Suzanne Anime", "Classic · 320x240"),
        ("suzanne_ink", "Suzanne Ink", "Classic · 320x240"),
        ("suzanne_painterly", "Suzanne Painterly", "Classic · 320x240"),
        ("alpha_cards_anime", "Alpha & Glass", "Cutout + Forward"),
        ("lights_anime", "Multi-Light", "Sun + Point + Spot"),
    ]
    for stem, title, tag in lookdev_cards:
        if stem not in imgs:
            continue
        h = analyze_image_health(imgs[stem])
        ok = h["std_rgb"] > 12.0
        add_check(f"nonblank_{stem}", f"Contrast: {title}", ok, f"std={h['std_rgb']}, luma={h['luma_mean']}")
        gallery.append(
            {
                "id": stem,
                "title": title,
                "tag": tag,
                "path": f"images/{stem}.png",
                "health": h,
                "golden_ssim": None,
            }
        )

    # Pairwise preset distinctness
    for a, b, label in [
        ("lookdev_anime", "lookdev_ink", "Anime vs Ink & Hatch"),
        ("lookdev_anime", "lookdev_painterly", "Anime vs Painterly"),
        ("lookdev_anime", "lookdev_halftone", "Anime vs Halftone"),
        ("lookdev_ink", "lookdev_painterly", "Ink vs Painterly"),
    ]:
        comp = add_comparison(f"pair_{a}_{b}", f"Lookdev: {label}", a, b, f"diff_{a}_vs_{b}.png", gain=4.0)
        s = float(comp["metrics"]["ssim"])
        add_check(f"distinct_{a}_{b}", f"Distinctness: {label}", s < 0.92, f"SSIM={s:.4f} (target < 0.92)")

    # Lookdev diagnostic comparisons
    add_comparison(
        "anime_vs_cycles",
        "Lookdev: Anime Cel vs Cycles Ref",
        "lookdev_anime",
        "lookdev_cycles_ref",
        "diff_anime_vs_cycles.png",
        gain=3.0,
        note="Stylized shading vs physical Cycles path-traced reference",
    )
    add_comparison(
        "taa_on_vs_off",
        "Diagnostic: TAA On vs TAA Off",
        "lookdev_anime",
        "lookdev_taa_off",
        "diff_taa_on_vs_off.png",
        gain=12.0,
        note="Highlights temporal anti-aliasing softening on outlines",
    )
    add_comparison(
        "lg_key_vs_fill",
        "Diagnostic: LightGroup Key vs Fill",
        "lookdev_lg_key",
        "lookdev_lg_fill",
        "diff_lg_key_vs_fill.png",
        gain=4.0,
        note="Confirms isolated per-light-group NPR shading",
    )

    # Ortho+shift silhouette check vs Cycles
    o_cyc = imgs["lookdev_ortho_cycles"]
    o_npr = imgs["lookdev_ortho_cutenpr"]
    c_mask = np.repeat(np.where(o_cyc[..., 3:4] > 127, 255, 0).astype(np.uint8), 3, axis=2)
    n_mask = np.repeat(np.where(o_npr[..., 3:4] > 127, 255, 0).astype(np.uint8), 3, axis=2)
    ortho_comp = add_comparison(
        "ortho_vs_cycles",
        "Silhouette: Ortho+Shift CuteNPR vs Cycles",
        "lookdev_ortho_cutenpr",
        "lookdev_ortho_cycles",
        "diff_ortho_vs_cycles.png",
        gain=6.0,
        note="Geometric projection alignment test",
    )
    # Compute mask SSIM specifically for silhouette pass/fail
    from .image_utils import compute_ssim

    ortho_sil_ssim = compute_ssim(c_mask, n_mask)
    ortho_comp["metrics"]["silhouette_ssim"] = round(ortho_sil_ssim, 5)
    add_check(
        "ortho_silhouette",
        "Ortho+Shift Silhouette vs Cycles",
        ortho_sil_ssim > 0.97,
        f"silhouette SSIM={ortho_sil_ssim:.5f} (target > 0.97)",
    )

    # Film transparent alpha check
    tr_img = imgs["lookdev_transparent"]
    tr_alpha = tr_img[..., 3]
    tr_ok = int(tr_alpha.min()) == 0 and int(tr_alpha.max()) == 255
    add_check(
        "film_transparent_alpha",
        "Transparent Film Alpha Range",
        tr_ok,
        f"alpha min={int(tr_alpha.min())}, max={int(tr_alpha.max())}",
    )

    # UV Orientation check on aov_albedo.png
    if "aov_albedo" in imgs:
        uv_ok, uv_detail = _check_uv_card_orientation(imgs["aov_albedo"])
        add_check("uv_orientation", "UV Card Orientation (R-TL / G-TR / B-BL / Y-BR)", uv_ok, uv_detail)

    # Golden baseline comparisons (Lookdev studio + Classic Suzanne)
    golden_items = [
        ("lookdev_anime", LOOKDEV_GOLDEN_DIR / "lookdev_anime.png", True),
        ("lookdev_ink", LOOKDEV_GOLDEN_DIR / "lookdev_ink.png", True),
        ("lookdev_painterly", LOOKDEV_GOLDEN_DIR / "lookdev_painterly.png", True),
        ("lookdev_halftone", LOOKDEV_GOLDEN_DIR / "lookdev_halftone.png", True),
        ("lookdev_custom_wgsl", LOOKDEV_GOLDEN_DIR / "lookdev_custom_wgsl.png", True),
        ("suzanne_anime", GOLDEN_DIR / "suzanne_anime.png", False),
        ("suzanne_ink", GOLDEN_DIR / "suzanne_ink.png", False),
        ("suzanne_painterly", GOLDEN_DIR / "suzanne_painterly.png", False),
    ]
    gallery_by_id = {g["id"]: g for g in gallery}
    for stem, gpath, is_lookdev_golden in golden_items:
        if stem not in imgs:
            continue
        was_initialized = False
        if (update_golden and is_lookdev_golden) or not gpath.is_file():
            shutil.copyfile(img_dir / f"{stem}.png", gpath)
            golden_ref_img = imgs[stem]
            was_initialized = True
        else:
            golden_ref_img = read_png_rgba(gpath)
        ref_dst = img_dir / f"golden_{stem}.png"
        write_png_rgba(ref_dst, golden_ref_img)
        imgs[f"golden_{stem}"] = golden_ref_img
        comp = add_comparison(
            f"golden_{stem}",
            f"Golden: {stem} vs Baseline",
            stem,
            f"golden_{stem}",
            f"diff_golden_{stem}.png",
            gain=10.0,
        )
        g_ssim = float(comp["metrics"]["ssim"])
        golden_ssims.append(g_ssim)
        if stem in gallery_by_id:
            gallery_by_id[stem]["golden_ssim"] = g_ssim
        if was_initialized:
            add_check(f"golden_{stem}", f"Golden Baseline: {stem}", True, "Initialized/updated baseline")
        else:
            add_check(
                f"golden_{stem}",
                f"Golden Regression: {stem}",
                g_ssim > 0.98,
                f"SSIM={g_ssim:.5f}, max_diff={comp['metrics']['max_diff']}",
            )

    # Turntable list & adjacent SSIM
    turntable_entries = []
    tt_ssims: list[float] = []
    prev_tt = None
    for idx, f in enumerate(turntable_frames):
        stem = f"turntable_{idx:02d}"
        if stem not in imgs:
            continue
        angle_deg = round((f - 1) * (360.0 / 12.0))
        turntable_entries.append({"path": f"images/{stem}.png", "frame": f, "angle_deg": angle_deg})
        if prev_tt is not None:
            tt_ssims.append(compute_ssim(prev_tt, imgs[stem]))
        prev_tt = imgs[stem]

    # AOV strip
    aovs = []
    for label, stem in [
        ("Combined", "lookdev_anime"),
        ("Albedo", "aov_albedo"),
        ("Normal", "aov_normal"),
        ("Depth", "aov_depth"),
        ("Edges", "aov_edges"),
        ("ShadowMask", "aov_shadow_mask"),
    ]:
        if stem in imgs:
            aovs.append({"label": label, "id": stem, "path": f"images/{stem}.png"})

    diagnostics = []
    for label, stem, checker in [
        ("Film Transparent", "lookdev_transparent", True),
        ("TAA Off", "lookdev_taa_off", False),
        ("Ortho + Shift (CuteNPR)", "lookdev_ortho_cutenpr", True),
        ("Ortho + Shift (Cycles)", "lookdev_ortho_cycles", True),
        ("LightGroup: Key", "lookdev_lg_key", False),
        ("LightGroup: Fill", "lookdev_lg_fill", False),
    ]:
        if stem in imgs:
            diagnostics.append(
                {"label": label, "id": stem, "path": f"images/{stem}.png", "checker": checker}
            )

    # Contact sheet PNG (3x3)
    sheet_tiles = []
    for label, stem in [
        ("ANIME CEL", "lookdev_anime"),
        ("INK & HATCH", "lookdev_ink"),
        ("PAINTERLY", "lookdev_painterly"),
        ("CUSTOM WGSL", "lookdev_custom_wgsl"),
        ("CYCLES REF", "lookdev_cycles_ref"),
        ("AOV: EDGES", "aov_edges"),
        ("AOV: SHADOW MASK", "aov_shadow_mask"),
        ("AOV: NORMAL", "aov_normal"),
        ("ALPHA & GLASS", "alpha_cards_anime"),
    ]:
        if stem in imgs:
            sheet_tiles.append((label, imgs[stem]))
    contact_sheet_path = out_dir / "lookdev_contact_sheet.png"
    write_contact_sheet(contact_sheet_path, sheet_tiles, cols=3)

    # Image selector list for custom workbench comparison
    all_images = [
        {"id": stem, "label": stem, "path": f"images/{stem}.png"}
        for stem in sorted(imgs.keys())
        if not stem.startswith("diff_")
    ]

    passed_count = sum(1 for c in health_checks if c["passed"])
    return {
        "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
        "resolution": f"{width}x{height}",
        "contact_sheet": "lookdev_contact_sheet.png",
        "gallery": gallery,
        "aovs": aovs,
        "diagnostics": diagnostics,
        "turntable": turntable_entries,
        "turntable_min_ssim": round(min(tt_ssims), 4) if tt_ssims else None,
        "comparisons": comparisons,
        "all_images": all_images,
        "checks": health_checks,
        "passed": passed_count == len(health_checks),
        "passed_count": passed_count,
        "total_checks": len(health_checks),
        "min_golden_ssim": round(min(golden_ssims), 5) if golden_ssims else None,
    }
