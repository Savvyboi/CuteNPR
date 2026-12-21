"""AI coding agent diagnostics: magnified close-up crops, perceptual lookdev analyzers, baseline diffing, and compact briefs."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .image_utils import (
    compare_images,
    crop_and_zoom_nearest,
    read_png_rgba,
    write_comparison_sheet,
    write_labeled_grid,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LOOKDEV_GOLDEN_DIR = REPO_ROOT / "tests" / "golden" / "lookdev"

BASELINE_IMAGE_STEMS = (
    "lookdev_anime",
    "lookdev_ink",
    "lookdev_painterly",
    "lookdev_custom_wgsl",
    "aov_edges",
    "aov_shadow_mask",
)

COMPARISON_STEMS = (
    "lookdev_anime",
    "lookdev_ink",
    "lookdev_painterly",
    "lookdev_custom_wgsl",
)

_METRIC_POLARITY: dict[str, str] = {
    "horizon_rows": "lower",
    "painterly_near_diff": "lower",
    "ink_floor_hf_dx": "lower",
    "self_shadow_pct": "higher",
    "cast_luma_drop": "higher",
    "roughness_max_delta": "higher",
    "sat_ratio": "higher",
}


def _load_optional_png(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        return read_png_rgba(path)
    except Exception:
        return None


def _luma(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.float32)
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _hsv_sat(rgba: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    return np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)


def _roi(arr: np.ndarray, u0: float, v0: float, u1: float, v1: float) -> np.ndarray:
    h, w = arr.shape[:2]
    x0 = max(0, min(w - 1, int(round(u0 * w))))
    y0 = max(0, min(h - 1, int(round(v0 * h))))
    x1 = max(x0 + 1, min(w, int(round(u1 * w))))
    y1 = max(y0 + 1, min(h, int(round(v1 * h))))
    return arr[y0:y1, x0:x1]


def build_closeup_sheet(img_dir: Path, out_path: Path) -> Path | None:
    """Build a 2x3 nearest-neighbor zoomed diagnostic crop sheet for AI-agent read_file inspection."""
    anime = _load_optional_png(img_dir / "lookdev_anime.png")
    ink = _load_optional_png(img_dir / "lookdev_ink.png")
    painterly = _load_optional_png(img_dir / "lookdev_painterly.png")
    shadow = _load_optional_png(img_dir / "aov_shadow_mask.png")

    tiles: list[tuple[str, str, np.ndarray]] = []
    if anime is not None:
        tiles.append(
            (
                "1. SUZANNE FACE & CEL",
                "LOOKDEV_ANIME - CEL BANDS, RIM & OUTLINES",
                crop_and_zoom_nearest(anime, 0.30, 0.30, 0.72, 0.74, 558, 399),
            )
        )
        tiles.append(
            (
                "2. BEVEL CUBE & HORIZON",
                "LOOKDEV_ANIME - HARD EDGES & HORIZON LINE",
                crop_and_zoom_nearest(anime, 0.12, 0.36, 0.46, 0.74, 558, 399),
            )
        )
        tiles.append(
            (
                "3. OVERRIDE + UV + GLASS",
                "LOOKDEV_ANIME - PURPLE OVERRIDE, UV, ALPHA",
                crop_and_zoom_nearest(anime, 0.62, 0.38, 0.92, 0.86, 558, 399),
            )
        )
        tiles.append(
            (
                "4. ROUGHNESS 0.08-0.90 + EMISSIVE",
                "LOOKDEV_ANIME - SPECULAR SWEEP & EMISSION",
                crop_and_zoom_nearest(anime, 0.11, 0.68, 0.65, 0.87, 558, 399),
            )
        )
    if shadow is not None:
        tiles.append(
            (
                "5. SHADOW MASK AOV",
                "R=SELF SHADOW  G=CAST SHADOW  B=COMBINED",
                crop_and_zoom_nearest(shadow, 0.12, 0.30, 0.90, 0.86, 558, 399),
            )
        )
    if ink is not None and painterly is not None:
        left_half = crop_and_zoom_nearest(ink, 0.28, 0.30, 0.56, 0.74, 278, 399)
        right_half = crop_and_zoom_nearest(painterly, 0.56, 0.30, 0.84, 0.74, 278, 399)
        divider = np.zeros((399, 2, 4), dtype=np.uint8)
        divider[..., 0] = 80
        divider[..., 1] = 210
        divider[..., 2] = 255
        divider[..., 3] = 255
        split_tile = np.concatenate([left_half, divider, right_half], axis=1)
        tiles.append(
            (
                "6. INK (LEFT) VS PAINTERLY (RIGHT)",
                "HATCHING NOISE & KUWAHARA SILHOUETTE HALO",
                split_tile,
            )
        )

    if not tiles:
        return None
    write_labeled_grid(out_path, tiles, cols=2, tile_w=560, tile_h=400, nearest=True)
    return out_path


def analyze_lookdev_perceptual(img_dir: Path) -> dict[str, Any]:
    """Run 8 region-aware perceptual lookdev analyzers calibrated for AgX-encoded PNGs."""
    anime = _load_optional_png(img_dir / "lookdev_anime.png")
    ink = _load_optional_png(img_dir / "lookdev_ink.png")
    painterly = _load_optional_png(img_dir / "lookdev_painterly.png")
    cycles = _load_optional_png(img_dir / "lookdev_cycles_ref.png")
    albedo = _load_optional_png(img_dir / "aov_albedo.png")
    normal = _load_optional_png(img_dir / "aov_normal.png")
    shadow = _load_optional_png(img_dir / "aov_shadow_mask.png")
    edges = _load_optional_png(img_dir / "aov_edges.png")
    transparent = _load_optional_png(img_dir / "lookdev_transparent.png")

    findings: list[dict[str, Any]] = []
    metrics: dict[str, float | int | None] = {}

    fg: np.ndarray | None = None
    if transparent is not None:
        fg = transparent[..., 3] > 127
    elif anime is not None:
        fg = np.ones((anime.shape[0], anime.shape[1]), dtype=bool)

    # 1. Horizon depth edges (on aov_edges.png)
    if edges is not None:
        depth_edge = edges[..., 0] > 30
        horizon_rows = int((depth_edge.mean(axis=1) > 0.30).sum())
        edge_cov_pct = float((np.max(edges[..., :3], axis=2) > 30).mean() * 100.0)
        if horizon_rows >= 4:
            sev = "issue"
            diag = (
                f"{horizon_rows} horizontal rows exceed 30% depth-edge density across the frame "
                "(likely grazing-angle floor/sky horizon thickening in depth edge detection)."
            )
        elif horizon_rows >= 2:
            sev = "warn"
            diag = f"{horizon_rows} horizontal rows show >30% depth-edge density along the horizon."
        else:
            sev = "ok"
            diag = "No thickened horizon depth-edge band detected."
        metrics["horizon_rows"] = horizon_rows
        metrics["edge_cov_pct"] = round(edge_cov_pct, 2)
        findings.append(
            {
                "id": "horizon_depth_edges",
                "severity": sev,
                "title": "Horizon Depth-Edge Band",
                "metric": "horizon_rows",
                "value": f"{horizon_rows} rows (edge_cov={edge_cov_pct:.2f}%)",
                "target": "<= 1 row with >30% width depth edge",
                "diagnosis": diag,
                "shader_files": ["engine/shaders/edge_detect.wgsl", "engine/src/passes/edge_detect.rs"],
            }
        )

    # 2. Cel shadow contrast & coverage (AgX-safe adaptive percentile on aov_shadow_mask.png)
    if anime is not None and shadow is not None and fg is not None and fg.any():
        luma_a = _luma(anime)
        lit_ref = float(np.percentile(shadow[fg, 2], 85))
        lit_ref = max(lit_ref, 1.0)
        hero = fg
        if normal is not None:
            fl_n = _roi(normal, 0.10, 0.88, 0.90, 0.98)[..., :3].astype(np.float32)
            fl_med = np.median(fl_n.reshape(-1, 3), axis=0)
            n_dist = np.linalg.norm(
                normal[..., :3].astype(np.float32) - fl_med[None, None, :], axis=2
            )
            hero_cand = fg & (n_dist > 10.0)
            if int(hero_cand.sum()) >= 100:
                hero = hero_cand
        self_sh = hero & (shadow[..., 0] < lit_ref * 0.80)
        cast_sh = fg & (shadow[..., 1] < lit_ref * 0.80)
        comb_lit = fg & (shadow[..., 2] >= lit_ref * 0.92)
        fg_count = max(int(fg.sum()), 1)
        hero_count = max(int(hero.sum()), 1)
        self_shadow_pct = float(self_sh.sum()) / hero_count * 100.0
        cast_shadow_pct = float(cast_sh.sum()) / fg_count * 100.0
        lit_luma = float(luma_a[comb_lit].mean()) if comb_lit.any() else float(luma_a[fg].mean())
        cast_luma = float(luma_a[cast_sh].mean()) if cast_sh.any() else lit_luma
        self_luma = float(luma_a[self_sh].mean()) if self_sh.any() else lit_luma
        cast_luma_drop = lit_luma - cast_luma

        if self_shadow_pct < 2.0 or cast_luma_drop < 10.0:
            sev = "issue"
            diag = (
                f"Low cel shading separation (self_shadow={self_shadow_pct:.2f}%, "
                f"cast_luma_drop={cast_luma_drop:.1f}, self_luma={self_luma:.1f} vs lit={lit_luma:.1f}; "
                f"AgX lit_ref={lit_ref:.0f}/255). Fill lights or shadow tint are washing out shadows."
            )
        elif self_shadow_pct < 6.0 or cast_luma_drop < 20.0:
            sev = "warn"
            diag = (
                f"Mild cel shading separation (self_shadow={self_shadow_pct:.2f}%, "
                f"cast_luma_drop={cast_luma_drop:.1f}; AgX lit_ref={lit_ref:.0f}/255)."
            )
        else:
            sev = "ok"
            diag = (
                f"Healthy cel separation (self_shadow={self_shadow_pct:.2f}%, "
                f"cast_luma_drop={cast_luma_drop:.1f})."
            )
        metrics["self_shadow_pct"] = round(self_shadow_pct, 2)
        metrics["cast_shadow_pct"] = round(cast_shadow_pct, 2)
        metrics["cast_luma_drop"] = round(cast_luma_drop, 2)
        findings.append(
            {
                "id": "cel_shadow_contrast",
                "severity": sev,
                "title": "Cel Shadow Coverage & Cast Drop",
                "metric": "self_shadow_pct / cast_luma_drop",
                "value": f"self={self_shadow_pct:.2f}%, cast={cast_shadow_pct:.2f}%, drop={cast_luma_drop:+.1f} luma",
                "target": "self_shadow >= 6%, cast_luma_drop >= 20 luma",
                "diagnosis": diag,
                "shader_files": [
                    "engine/shaders/npr_lighting.wgsl",
                    "engine/shaders/shadows.wgsl",
                    "engine/src/passes/npr_lighting.rs",
                ],
            }
        )

    # 3. Painterly Kuwahara silhouette halo
    if painterly is not None and anime is not None and edges is not None and fg is not None:
        e_any = np.max(edges[..., :3], axis=2) > 30
        h, w = fg.shape
        pad = np.pad(e_any, 2, mode="edge")
        near_edge = np.zeros_like(e_any)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                near_edge |= pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
        sky_near = (~fg) & near_edge
        sky_far = (~fg) & (~near_edge)
        if sky_near.any() and sky_far.any():
            diff_pa = np.abs(
                painterly[..., :3].astype(np.float32) - anime[..., :3].astype(np.float32)
            ).mean(axis=2)
            near_diff = float(diff_pa[sky_near].mean())
            far_diff = float(diff_pa[sky_far].mean())
            halo_ratio = near_diff / max(far_diff, 1.0)
            if near_diff > 15.0 and halo_ratio > 3.0:
                sev = "issue"
                diag = (
                    f"Strong Kuwahara silhouette bleeding onto sky (near_edge diff={near_diff:.1f} vs "
                    f"far_sky={far_diff:.1f}, ratio={halo_ratio:.2f}x)."
                )
            elif near_diff > 8.0:
                sev = "warn"
                diag = (
                    f"Visible Kuwahara silhouette bleed onto sky (near_edge diff={near_diff:.1f}, "
                    f"ratio={halo_ratio:.2f}x)."
                )
            else:
                sev = "ok"
                diag = f"Clean Painterly silhouette boundary (near_edge diff={near_diff:.1f}, ratio={halo_ratio:.2f}x)."
            metrics["painterly_near_diff"] = round(near_diff, 2)
            metrics["painterly_halo_ratio"] = round(halo_ratio, 2)
            findings.append(
                {
                    "id": "painterly_silhouette_halo",
                    "severity": sev,
                    "title": "Painterly Kuwahara Silhouette Halo",
                    "metric": "painterly_near_diff",
                    "value": f"near={near_diff:.1f}, far={far_diff:.1f} ({halo_ratio:.2f}x)",
                    "target": "near_edge sky diff <= 8.0 (ratio <= 2.5x)",
                    "diagnosis": diag,
                    "shader_files": ["engine/shaders/stylize.wgsl", "engine/src/passes/stylize.rs"],
                }
            )

    # 4. Roughness specular sweep across the 4 cobalt spheres
    if anime is not None and albedo is not None:
        swatches = [
            (0.08, 0.130, 0.708, 0.235, 0.846),
            (0.30, 0.234, 0.708, 0.330, 0.846),
            (0.60, 0.338, 0.708, 0.426, 0.846),
            (0.90, 0.443, 0.708, 0.523, 0.846),
        ]
        per_r: list[tuple[float, float, float, float]] = []
        for rval, u0, v0, u1, v1 in swatches:
            alb_roi = _roi(albedo, u0, v0, u1, v1)[..., :3].astype(np.int32)
            mask = (alb_roi[..., 2] - alb_roi[..., 0]) > 25
            a_luma = _luma(_roi(anime, u0, v0, u1, v1))
            if mask.sum() >= 10:
                vals = a_luma[mask]
                p50 = float(np.percentile(vals, 50))
                p95 = float(np.percentile(vals, 95))
                mx = float(vals.max())
                per_r.append((rval, p50, p95, mx))
        if len(per_r) >= 2:
            r0 = per_r[0]
            r3 = per_r[-1]
            spread_08 = r0[2] - r0[1]
            spread_90 = r3[2] - r3[1]
            max_delta = r0[3] - r3[3]
            spread_delta = spread_08 - spread_90
            if max_delta < 5.0 and spread_delta < 4.0:
                sev = "issue"
                diag = (
                    f"Flat roughness specular response across r=0.08..0.90 "
                    f"(max_delta={max_delta:+.1f}, spread_delta={spread_delta:+.1f}). "
                    "Smooth and rough spheres look nearly identical."
                )
            elif spread_delta < 8.0:
                sev = "warn"
                diag = (
                    f"Weak roughness specular differentiation "
                    f"(max_delta={max_delta:+.1f}, spread_delta={spread_delta:+.1f})."
                )
            else:
                sev = "ok"
                diag = (
                    f"Distinct specular progression (max_delta={max_delta:+.1f}, "
                    f"spread_delta={spread_delta:+.1f})."
                )
            metrics["roughness_max_delta"] = round(max_delta, 2)
            metrics["roughness_spread_delta"] = round(spread_delta, 2)
            findings.append(
                {
                    "id": "roughness_specular_sweep",
                    "severity": sev,
                    "title": "Roughness Specular Differentiation",
                    "metric": "roughness_max_delta",
                    "value": f"max_d={max_delta:+.1f}, spread_d={spread_delta:+.1f} (r0.08 max={r0[3]:.0f}, r0.90 max={r3[3]:.0f})",
                    "target": "max_delta >= 10 or spread_delta >= 8",
                    "diagnosis": diag,
                    "shader_files": [
                        "engine/shaders/npr_lighting.wgsl",
                        "addon/sync.py",
                        "addon/materials.py",
                    ],
                }
            )

    # 5. Foreground saturation retention vs Cycles ref
    if anime is not None and cycles is not None and fg is not None and fg.any():
        anime_sat = float(_hsv_sat(anime)[fg].mean())
        cycles_sat = float(_hsv_sat(cycles)[fg].mean())
        albedo_sat = float(_hsv_sat(albedo)[fg].mean()) if albedo is not None else 0.0
        sat_ratio = anime_sat / max(cycles_sat, 1e-4)
        if sat_ratio < 0.85:
            sev = "issue"
            diag = (
                f"Anime foreground is noticeably desaturated vs Cycles "
                f"({anime_sat:.3f} vs {cycles_sat:.3f}, ratio={sat_ratio:.2f}; albedo={albedo_sat:.3f})."
            )
        elif sat_ratio < 0.95:
            sev = "warn"
            diag = (
                f"Slightly lower saturation than Cycles "
                f"({anime_sat:.3f} vs {cycles_sat:.3f}, ratio={sat_ratio:.2f}; albedo={albedo_sat:.3f})."
            )
        else:
            sev = "ok"
            diag = f"Good foreground saturation retention ({anime_sat:.3f} vs Cycles {cycles_sat:.3f}, ratio={sat_ratio:.2f})."
        metrics["anime_sat"] = round(anime_sat, 3)
        metrics["cycles_sat"] = round(cycles_sat, 3)
        metrics["sat_ratio"] = round(sat_ratio, 3)
        findings.append(
            {
                "id": "foreground_saturation",
                "severity": sev,
                "title": "Foreground Saturation vs Cycles",
                "metric": "sat_ratio",
                "value": f"anime={anime_sat:.3f}, cycles={cycles_sat:.3f} (ratio={sat_ratio:.2f})",
                "target": "anime/cycles FG saturation ratio >= 0.95",
                "diagnosis": diag,
                "shader_files": [
                    "engine/shaders/npr_lighting.wgsl",
                    "engine/shaders/presets/anime.json",
                ],
            }
        )

    # 6. Ink cross-hatching noise on lit floor foreground strip
    if ink is not None and anime is not None:
        ink_strip = _luma(_roi(ink, 0.10, 0.85, 0.90, 0.98))
        anime_strip = _luma(_roi(anime, 0.10, 0.85, 0.90, 0.98))
        ink_hf_dx = float(np.abs(np.diff(ink_strip, axis=1)).mean()) if ink_strip.shape[1] > 1 else 0.0
        anime_hf_dx = (
            float(np.abs(np.diff(anime_strip, axis=1)).mean()) if anime_strip.shape[1] > 1 else 0.0
        )
        if ink_hf_dx > 4.0:
            sev = "warn"
            diag = (
                f"Lit floor shows high-frequency hatching noise in Ink preset "
                f"(dx={ink_hf_dx:.2f} vs Anime {anime_hf_dx:.2f})."
            )
        else:
            sev = "ok"
            diag = f"Lit floor stays clean in Ink preset (dx={ink_hf_dx:.2f} vs Anime {anime_hf_dx:.2f})."
        metrics["ink_floor_hf_dx"] = round(ink_hf_dx, 2)
        findings.append(
            {
                "id": "ink_floor_hatching_noise",
                "severity": sev,
                "title": "Ink Lit-Floor Hatching Noise",
                "metric": "ink_floor_hf_dx",
                "value": f"ink_dx={ink_hf_dx:.2f} (anime_dx={anime_hf_dx:.2f})",
                "target": "lit floor high-freq dx <= 4.0",
                "diagnosis": diag,
                "shader_files": ["engine/shaders/stylize.wgsl", "engine/shaders/presets/ink.json"],
            }
        )

    # 7. Material override check (OverrideSphere purple outline & cel tonal span)
    if anime is not None and edges is not None:
        ov_anime = _roi(anime, 0.647, 0.406, 0.890, 0.710)
        ov_edges = _roi(edges, 0.647, 0.406, 0.890, 0.710)
        edge_mask = np.max(ov_edges[..., :3], axis=2) > 40
        purple_bias = (
            float(ov_anime[edge_mask, 2].astype(np.float32).mean() - ov_anime[edge_mask, 1].astype(np.float32).mean())
            if edge_mask.any()
            else 0.0
        )
        ov_luma = _luma(ov_anime)
        tonal_span = float(np.percentile(ov_luma, 90) - np.percentile(ov_luma, 10))
        if purple_bias < 10.0 or tonal_span < 35.0:
            sev = "issue"
            diag = (
                f"OverrideSphere purple outline or cel banding missing/weak "
                f"(B-G={purple_bias:+.1f}, tonal_span={tonal_span:.1f})."
            )
        else:
            sev = "ok"
            diag = f"Purple override outline and cel tonal span verified (B-G={purple_bias:+.1f}, span={tonal_span:.1f})."
        metrics["override_purple_bias"] = round(purple_bias, 2)
        findings.append(
            {
                "id": "material_override_check",
                "severity": sev,
                "title": "Per-Material Override (Purple Outline & Cel)",
                "metric": "override_purple_bias",
                "value": f"B-G={purple_bias:+.1f}, tonal_span={tonal_span:.1f}",
                "target": "B-G >= 10.0 and tonal_span >= 35.0",
                "diagnosis": diag,
                "shader_files": [
                    "addon/materials.py",
                    "engine/shaders/npr_lighting.wgsl",
                    "engine/shaders/edge_detect.wgsl",
                ],
            }
        )

    # 8. Emissive swatch & GlassSphere health
    if anime is not None:
        em_luma = _luma(_roi(anime, 0.552, 0.712, 0.634, 0.845))
        fl_med = float(np.median(_luma(_roi(anime, 0.10, 0.85, 0.90, 0.98))))
        em_p95 = float(np.percentile(em_luma, 95))
        em_boost = em_p95 - fl_med
        glass_roi = _roi(anime, 0.755, 0.658, 0.892, 0.835)
        glass_max_b = float(glass_roi[..., 2].max())
        if em_boost < 25.0 or glass_max_b < 180.0:
            sev = "issue"
            diag = (
                f"Emissive boost or transparent cyan glass weakened "
                f"(em_boost={em_boost:+.1f}, glass_max_B={glass_max_b:.0f})."
            )
        else:
            sev = "ok"
            diag = f"Emissive highlight and glass cyan tint look healthy (em_boost={em_boost:+.1f}, glass_max_B={glass_max_b:.0f})."
        metrics["emissive_boost"] = round(em_boost, 2)
        findings.append(
            {
                "id": "emissive_and_glass_health",
                "severity": sev,
                "title": "Emissive & Forward Glass Health",
                "metric": "emissive_boost",
                "value": f"em_boost={em_boost:+.1f} luma, glass_max_B={glass_max_b:.0f}",
                "target": "em_boost >= +25 luma, glass_max_B >= 180",
                "diagnosis": diag,
                "shader_files": ["engine/shaders/gbuffer.wgsl", "engine/shaders/forward_alpha.wgsl"],
            }
        )

    sev_rank = {"issue": 0, "warn": 1, "ok": 2}
    findings.sort(key=lambda f: sev_rank.get(f["severity"], 99))
    issue_count = sum(1 for f in findings if f["severity"] == "issue")
    warn_count = sum(1 for f in findings if f["severity"] == "warn")
    ok_count = sum(1 for f in findings if f["severity"] == "ok")
    return {
        "findings": findings,
        "metrics": metrics,
        "issue_count": issue_count,
        "warn_count": warn_count,
        "ok_count": ok_count,
    }


def _find_res_entry(perf: dict[str, Any] | None, target_w: int, target_h: int, fmt: str = "rgba32f") -> dict[str, Any] | None:
    if not perf:
        return None
    for r in perf.get("resolutions", []):
        if r.get("width") == target_w and r.get("height") == target_h and r.get("format") == fmt:
            return r
    return None


def _extract_perf_highlights(perf: dict[str, Any] | None) -> dict[str, Any] | None:
    if not perf:
        return None
    r720 = _find_res_entry(perf, 1280, 720, "rgba32f")
    r1080 = _find_res_entry(perf, 1920, 1080, "rgba32f")
    max_switch = max((float(s["latency_ms"]) for s in perf.get("preset_switch", [])), default=None)
    return {
        "adapter": perf.get("adapter"),
        "cold_sync_ms": perf.get("cold_sync_ms"),
        "warm_sync_ms": perf.get("warm_sync_ms"),
        "res_720p": (
            {
                "gpu_ms": r720["gpu"]["mean_ms"],
                "total_ms": r720["total"]["mean_ms"],
                "fps": r720["fps"],
            }
            if r720
            else None
        ),
        "res_1080p": (
            {
                "gpu_ms": r1080["gpu"]["mean_ms"],
                "total_ms": r1080["total"]["mean_ms"],
                "fps": r1080["fps"],
            }
            if r1080
            else None
        ),
        "presets_720p": [
            {"label": p["label"], "gpu_ms": p["gpu"]["mean_ms"], "total_ms": p["total"]["mean_ms"], "fps": p["fps"]}
            for p in perf.get("presets_720p", [])
        ],
        "max_switch_ms": round(max_switch, 2) if max_switch is not None else None,
        "hot_reload_ms": perf.get("hot_reload_ms"),
        "rss_delta_mb": perf.get("rss_delta_mb"),
    }


def save_baseline(report: dict[str, Any], agent_summary: dict[str, Any], out_dir: Path) -> Path:
    """Save current run metrics and key renders to <out_dir>/baseline/."""
    base_dir = out_dir / "baseline"
    base_img_dir = base_dir / "images"
    base_img_dir.mkdir(parents=True, exist_ok=True)

    # Preserve prior perf baseline if this run skipped --suite perf.
    prev_results_path = base_dir / "qa_results.json"
    saved_report = dict(report)
    if saved_report.get("perf") is None and prev_results_path.is_file():
        try:
            prev = json.loads(prev_results_path.read_text(encoding="utf-8"))
            if prev.get("perf") is not None:
                saved_report["perf"] = prev["perf"]
        except Exception:
            pass

    prev_summary_path = base_dir / "agent_summary.json"
    saved_summary = dict(agent_summary)
    if saved_summary.get("perf_highlights") is None and prev_summary_path.is_file():
        try:
            prev_s = json.loads(prev_summary_path.read_text(encoding="utf-8"))
            if prev_s.get("perf_highlights") is not None:
                saved_summary["perf_highlights"] = prev_s["perf_highlights"]
        except Exception:
            pass

    (base_dir / "qa_results.json").write_text(json.dumps(saved_report, indent=2), encoding="utf-8")
    (base_dir / "agent_summary.json").write_text(json.dumps(saved_summary, indent=2), encoding="utf-8")

    curr_img_dir = out_dir / "images"
    for stem in BASELINE_IMAGE_STEMS:
        src = curr_img_dir / f"{stem}.png"
        if src.is_file():
            shutil.copyfile(src, base_img_dir / f"{stem}.png")

    return base_dir


def compare_with_baseline(
    report: dict[str, Any],
    perceptual: dict[str, Any] | None,
    out_dir: Path,
) -> tuple[dict[str, Any], Path | None]:
    """Compare current run against saved baseline (or golden lookdev images for visual diff)."""
    base_dir = out_dir / "baseline"
    base_results_path = base_dir / "qa_results.json"
    base_summary_path = base_dir / "agent_summary.json"
    base_img_dir = base_dir / "images"
    curr_img_dir = out_dir / "images"

    if base_results_path.is_file():
        mode = "baseline"
        ref_img_dir = base_img_dir
    elif LOOKDEV_GOLDEN_DIR.is_dir() and any(LOOKDEV_GOLDEN_DIR.glob("*.png")):
        mode = "golden"
        ref_img_dir = LOOKDEV_GOLDEN_DIR
    else:
        return (
            {
                "mode": "none",
                "visual_deltas": [],
                "perceptual_deltas": [],
                "perf_deltas": [],
                "regressions": [],
            },
            None,
        )

    # Visual comparison rows & sheet
    visual_deltas: list[dict[str, Any]] = []
    sheet_rows: list[tuple[str, np.ndarray, np.ndarray, str]] = []
    if report.get("lookdev") is not None:
        for stem in COMPARISON_STEMS:
            curr_arr = _load_optional_png(curr_img_dir / f"{stem}.png")
            ref_arr = _load_optional_png(ref_img_dir / f"{stem}.png")
            if curr_arr is None or ref_arr is None:
                continue
            m = compare_images(curr_arr, ref_arr)
            visual_deltas.append({"id": stem, **m})
            psnr_str = f"{m['psnr_db']:.1f}DB" if m["psnr_db"] is not None else "INF"
            metric_line = (
                f"SSIM={m['ssim']:.5f}  PSNR={psnr_str}  MAE={m['mae']:.3f}  "
                f"MAX={m['max_diff']}  CHANGED={m['changed_pct']:.2f}%"
            )
            sheet_rows.append((stem.replace("lookdev_", "").upper(), ref_arr, curr_arr, metric_line))

    sheet_path: Path | None = None
    if sheet_rows:
        sheet_path = out_dir / "agent_before_after_sheet.png"
        write_comparison_sheet(sheet_path, sheet_rows, tile_w=360, tile_h=270, diff_gain=10.0)

    perceptual_deltas: list[dict[str, Any]] = []
    perf_deltas: list[dict[str, Any]] = []
    regressions: list[str] = []

    if mode == "baseline":
        # Perceptual metric deltas
        base_metrics: dict[str, Any] = {}
        if base_summary_path.is_file():
            try:
                base_s = json.loads(base_summary_path.read_text(encoding="utf-8"))
                base_metrics = (base_s.get("perceptual") or {}).get("metrics") or {}
            except Exception:
                base_metrics = {}

        curr_metrics = (perceptual or {}).get("metrics") or {}
        for key, polarity in _METRIC_POLARITY.items():
            if key not in base_metrics or key not in curr_metrics:
                continue
            bv = base_metrics[key]
            cv = curr_metrics[key]
            if bv is None or cv is None:
                continue
            delta = round(float(cv) - float(bv), 3)
            if abs(delta) < 1e-3:
                direction = "unchanged"
            elif (polarity == "lower" and delta < 0) or (polarity == "higher" and delta > 0):
                direction = "improved"
            else:
                direction = "regressed"
            perceptual_deltas.append(
                {
                    "metric": key,
                    "before": bv,
                    "after": cv,
                    "delta": delta,
                    "direction": direction,
                }
            )

        # Perf metric deltas
        try:
            base_rep = json.loads(base_results_path.read_text(encoding="utf-8"))
        except Exception:
            base_rep = {}
        base_perf = base_rep.get("perf")
        curr_perf = report.get("perf")
        if base_perf and curr_perf:
            def add_perf_delta(label: str, before: float | None, after: float | None, unit: str, lower_better: bool = True) -> None:
                if before is None or after is None:
                    return
                d = round(float(after) - float(before), 2)
                if abs(d) < 1e-2:
                    direction = "unchanged"
                elif (lower_better and d < 0) or ((not lower_better) and d > 0):
                    direction = "improved"
                else:
                    direction = "regressed"
                perf_deltas.append(
                    {
                        "metric": label,
                        "before": round(float(before), 2),
                        "after": round(float(after), 2),
                        "delta": d,
                        "unit": unit,
                        "direction": direction,
                    }
                )

            add_perf_delta("warm_sync", base_perf.get("warm_sync_ms"), curr_perf.get("warm_sync_ms"), "ms")
            for w, h, tag in ((1280, 720, "720p_rgba32f"), (1920, 1080, "1080p_rgba32f")):
                br = _find_res_entry(base_perf, w, h, "rgba32f")
                cr = _find_res_entry(curr_perf, w, h, "rgba32f")
                if br and cr:
                    b_tot = float(br["total"]["mean_ms"])
                    c_tot = float(cr["total"]["mean_ms"])
                    add_perf_delta(f"{tag}_gpu", br["gpu"]["mean_ms"], cr["gpu"]["mean_ms"], "ms")
                    add_perf_delta(f"{tag}_total", b_tot, c_tot, "ms")
                    add_perf_delta(f"{tag}_fps", br["fps"], cr["fps"], "fps", lower_better=False)
                    if c_tot > b_tot * 1.15 and (c_tot - b_tot) > 0.5:
                        regressions.append(
                            f"{tag} total frame time slowed from {b_tot:.2f} ms to {c_tot:.2f} ms (+{c_tot - b_tot:.2f} ms)"
                        )
            b_sw = max((float(s["latency_ms"]) for s in base_perf.get("preset_switch", [])), default=None)
            c_sw = max((float(s["latency_ms"]) for s in curr_perf.get("preset_switch", [])), default=None)
            add_perf_delta("max_switch", b_sw, c_sw, "ms")
            b_rss = float(base_perf.get("rss_delta_mb", 0.0))
            c_rss = float(curr_perf.get("rss_delta_mb", 0.0))
            add_perf_delta("rss_delta", b_rss, c_rss, "MB")
            if (c_rss - b_rss) > 8.0:
                regressions.append(f"Orbit RSS delta grew from {b_rss:+.2f} MB to {c_rss:+.2f} MB")

        # Visual SSIM drop check
        for vd in visual_deltas:
            if float(vd["ssim"]) < 0.98:
                regressions.append(f"Visual diff on {vd['id']}: SSIM={vd['ssim']:.5f} (< 0.98 vs baseline)")

    return (
        {
            "mode": mode,
            "visual_deltas": visual_deltas,
            "perceptual_deltas": perceptual_deltas,
            "perf_deltas": perf_deltas,
            "regressions": regressions,
        },
        sheet_path,
    )


def _format_agent_brief(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    counts = summary["counts"]
    lines.append(
        f"# CuteNPR Agent QA Brief — {summary['status']} "
        f"({summary['git_branch']}@{summary['git_sha']}, {summary['suite']}, {summary['resolution']})"
    )
    lines.append(
        f"- **Checks:** Bug `{counts['bug']}` | Perf `{counts['perf']}` | Lookdev `{counts['lookdev']}`"
        f" | Perceptual `{counts['perceptual_issues']} issue(s), {counts['perceptual_warns']} warn(s)`"
    )
    if summary.get("baseline_saved_to"):
        lines.append(f"- **Baseline saved:** `{summary['baseline_saved_to']}`")

    lines.append("")
    lines.append("## Multimodal Artifacts (`read_file`)")
    art = summary["artifacts"]
    for key, label in (
        ("closeup_crops", "4x Close-Up Crops"),
        ("before_after_sheet", "Before/After Diff Sheet"),
        ("contact_sheet", "Lookdev Contact Sheet"),
        ("agent_summary", "Structured JSON"),
        ("dashboard_html", "HTML Dashboard"),
    ):
        val = art.get(key)
        if val:
            lines.append(f"- **{label}:** `{val}`")

    failed = summary["failed_checks"]
    if failed:
        lines.append("")
        lines.append("## Failed Checks")
        for fc in failed:
            lines.append(f"- **[{fc['suite'].upper()}] {fc['name']}** (`{fc['id']}`): {fc['summary']}")
            if fc.get("tail_log"):
                lines.append("```text")
                lines.append(fc["tail_log"])
                lines.append("```")

    perc = summary.get("perceptual")
    if perc and perc.get("findings"):
        lines.append("")
        lines.append("## Lookdev Perceptual Findings (Ranked)")
        lines.append("| Sev | Finding | Value | Target | Source Files |")
        lines.append("| --- | --- | --- | --- | --- |")
        for f in perc["findings"]:
            files = ", ".join(f"`{p}`" for p in f["shader_files"])
            lines.append(
                f"| `{f['severity'].upper()}` | **{f['title']}** | {f['value']} | {f['target']} | {files} |"
            )
        actionable = [f for f in perc["findings"] if f["severity"] in ("issue", "warn")]
        if actionable:
            lines.append("")
            lines.append("### Actionable Diagnoses")
            for f in actionable:
                lines.append(f"- **`{f['id']}`** ({f['severity']}): {f['diagnosis']}")

    bdiff = summary.get("baseline_diff") or {}
    if bdiff.get("mode") in ("baseline", "golden"):
        lines.append("")
        lines.append(f"## Comparison vs `{bdiff['mode']}`")
        if bdiff.get("visual_deltas"):
            lines.append("| Image | SSIM | PSNR | MAE | Max Diff | Changed % |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for v in bdiff["visual_deltas"]:
                psnr = f"{v['psnr_db']:.2f} dB" if v["psnr_db"] is not None else "inf"
                lines.append(
                    f"| `{v['id']}` | {v['ssim']:.5f} | {psnr} | {v['mae']:.3f} | {v['max_diff']} | {v['changed_pct']:.2f}% |"
                )
        if bdiff.get("perceptual_deltas"):
            lines.append("")
            lines.append("| Perceptual Metric | Before | After | Delta | Status |")
            lines.append("| --- | --- | --- | --- | --- |")
            for d in bdiff["perceptual_deltas"]:
                lines.append(
                    f"| `{d['metric']}` | {d['before']} | {d['after']} | {d['delta']:+.3f} | `{d['direction']}` |"
                )
        if bdiff.get("perf_deltas"):
            lines.append("")
            lines.append("| Perf Metric | Before | After | Delta | Status |")
            lines.append("| --- | --- | --- | --- | --- |")
            for d in bdiff["perf_deltas"]:
                lines.append(
                    f"| `{d['metric']}` | {d['before']} {d['unit']} | {d['after']} {d['unit']} | {d['delta']:+.2f} {d['unit']} | `{d['direction']}` |"
                )
        if bdiff.get("regressions"):
            lines.append("")
            lines.append("**Regressions Flagged:**")
            for reg in bdiff["regressions"]:
                lines.append(f"- {reg}")

    ph = summary.get("perf_highlights")
    if ph:
        lines.append("")
        lines.append("## Performance Highlights")
        r720 = ph.get("res_720p")
        r1080 = ph.get("res_1080p")
        parts = [f"Adapter: {ph.get('adapter')}", f"Sync: cold={ph.get('cold_sync_ms')} ms / warm={ph.get('warm_sync_ms')} ms"]
        if r720:
            parts.append(f"720p: gpu={r720['gpu_ms']} ms / total={r720['total_ms']} ms ({r720['fps']} fps)")
        if r1080:
            parts.append(f"1080p: gpu={r1080['gpu_ms']} ms / total={r1080['total_ms']} ms ({r1080['fps']} fps)")
        parts.append(
            f"Switch max={ph.get('max_switch_ms')} ms | Hot-reload={ph.get('hot_reload_ms')} ms | RSS={ph.get('rss_delta_mb'):+.2f} MB"
            if ph.get("rss_delta_mb") is not None
            else f"Switch max={ph.get('max_switch_ms')} ms | Hot-reload={ph.get('hot_reload_ms')} ms"
        )
        for p in parts:
            lines.append(f"- {p}")

    return "\n".join(lines) + "\n"


def generate_agent_artifacts(
    report: dict[str, Any],
    out_dir: Path,
    save_baseline_flag: bool = False,
    compare_baseline_flag: bool = False,
) -> dict[str, Any]:
    """Generate closeup crops, perceptual findings, baseline diff sheet, agent_summary.json, and agent_brief.md."""
    img_dir = out_dir / "images"
    closeup_path: Path | None = None
    perceptual: dict[str, Any] | None = None

    if report.get("lookdev") is not None:
        closeup_path = build_closeup_sheet(img_dir, out_dir / "agent_closeup_crops.png")
        perceptual = analyze_lookdev_perceptual(img_dir)

    baseline_diff, before_after_path = compare_with_baseline(report, perceptual, out_dir)
    if compare_baseline_flag and baseline_diff.get("mode") != "baseline":
        baseline_diff.setdefault("regressions", []).append(
            "Requested --compare-baseline, but no baseline snapshot exists yet (run with --save-baseline first)."
        )

    failed_checks: list[dict[str, Any]] = []
    for suite_key in ("bug", "perf", "lookdev"):
        sec = report.get(suite_key)
        if not sec:
            continue
        for c in sec.get("checks", []):
            if not c.get("passed"):
                raw_out = (c.get("output") or "").strip()
                tail_log = "\n".join(raw_out.splitlines()[-20:]) if raw_out else ""
                failed_checks.append(
                    {
                        "suite": suite_key,
                        "id": c.get("id", ""),
                        "name": c.get("name", ""),
                        "summary": c.get("summary", ""),
                        "tail_log": tail_log,
                    }
                )

    def _cnt(key: str) -> str:
        sec = report.get(key)
        if not sec:
            return "skipped"
        checks = sec.get("checks", [])
        return f"{sum(1 for c in checks if c.get('passed'))}/{len(checks)}"

    all_passed = all(
        report[k]["passed"] for k in ("bug", "perf", "lookdev") if report[k] is not None
    )
    resolution = report["lookdev"]["resolution"] if report.get("lookdev") else "n/a"

    brief_path = out_dir / "agent_brief.md"
    summary_path = out_dir / "agent_summary.json"
    contact_path = out_dir / report["lookdev"]["contact_sheet"] if report.get("lookdev") else None
    html_path = out_dir / "index.html"

    summary: dict[str, Any] = {
        "status": "PASS" if all_passed else "FAIL",
        "timestamp": report.get("timestamp"),
        "git_branch": report.get("git_branch"),
        "git_sha": report.get("git_sha"),
        "suite": report.get("suite"),
        "quick": report.get("quick"),
        "resolution": resolution,
        "counts": {
            "bug": _cnt("bug"),
            "perf": _cnt("perf"),
            "lookdev": _cnt("lookdev"),
            "perceptual_issues": perceptual["issue_count"] if perceptual else 0,
            "perceptual_warns": perceptual["warn_count"] if perceptual else 0,
        },
        "failed_checks": failed_checks,
        "perceptual": perceptual,
        "perf_highlights": _extract_perf_highlights(report.get("perf")),
        "baseline_diff": baseline_diff,
        "baseline_saved_to": None,
        "artifacts": {
            "agent_brief": str(brief_path),
            "agent_summary": str(summary_path),
            "closeup_crops": str(closeup_path) if closeup_path else None,
            "before_after_sheet": str(before_after_path) if before_after_path else None,
            "contact_sheet": str(contact_path) if contact_path and contact_path.is_file() else None,
            "dashboard_html": str(html_path),
        },
    }

    if save_baseline_flag:
        base_dir = save_baseline(report, summary, out_dir)
        summary["baseline_saved_to"] = str(base_dir)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief_text = _format_agent_brief(summary)
    brief_path.write_text(brief_text, encoding="utf-8")
    return summary
