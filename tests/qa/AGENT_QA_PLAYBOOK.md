# CuteNPR AI-Agent Visual QA & Self-Iteration Playbook

This playbook defines the tight, multimodal feedback loop for AI coding agents improving **CuteNPR** lookdev quality, fixing bugs, and optimizing performance without relying on interactive HTML sliders.

## 1. The 6-Step Agent Iteration Loop

1. **Snapshot Baseline** (before edits):
   ```powershell
   python tests\qa_suite.py --agent --save-baseline
   ```
2. **Read Structured Diagnostics & Visually Inspect Crops:**
   - Read `tests/out/qa_report/agent_brief.md` for ranked findings, metric deltas, and exact source file pointers.
   - Visually inspect these static PNGs with `read_file`:
     - `tests/out/qa_report/agent_closeup_crops.png` (2×3 nearest-neighbor zoomed crops: Suzanne cel, bevel cube & horizon, override/UV/glass, roughness sweep & emissive, shadow mask AOV, Ink vs Painterly)
     - `tests/out/qa_report/lookdev_contact_sheet.png` (3×3 full-frame preset & AOV overview)
3. **Edit the Targeted Source Files** (WGSL, Rust, or Blender Python — see map below).
4. **Rebuild & Sync Assets** (Windows PowerShell 5.1 — use `;` and check `$LASTEXITCODE`, never `&&`):
   ```powershell
   # Shader-only edit:
   Copy-Item -Recurse -Force engine\shaders\* addon\shaders\

   # Rust or shader edit:
   cargo build --release --manifest-path engine\Cargo.toml; if ($LASTEXITCODE -eq 0) { Copy-Item -Force engine\target\release\cutenpr-engine.exe addon\bin\cutenpr-engine.exe; Copy-Item -Recurse -Force engine\shaders\* addon\shaders\ }
   ```
5. **Re-Run QA & Compare Against Baseline:**
   ```powershell
   # Fast lookdev loop:
   python tests\qa_suite.py --suite lookdev --quick --agent --compare-baseline

   # Full verification before finishing:
   python tests\qa_suite.py --agent --compare-baseline
   ```
   Inspect `tests/out/qa_report/agent_before_after_sheet.png` (`BASELINE | CURRENT | DIFF X10`) and `tests/out/qa_report/agent_closeup_crops.png` with `read_file`, verifying that target perceptual metrics improved without introducing regressions.
6. **Promote Goldens & Package** (only when an intentional visual improvement is approved):
   ```powershell
   python tests\qa_suite.py --suite lookdev --update-golden
   blender --factory-startup --command extension build --source-dir addon --output-dir dist
   ```

## 2. Fast Flags Reference

| Goal | Command |
| --- | --- |
| Full suite + save baseline + brief | `python tests\qa_suite.py --agent --save-baseline` |
| Fast lookdev iteration vs baseline | `python tests\qa_suite.py --suite lookdev --quick --agent --compare-baseline` |
| Full lookdev vs baseline (640×480) | `python tests\qa_suite.py --suite lookdev --agent --compare-baseline` |
| Bug/sync/clippy/tests/validate only | `python tests\qa_suite.py --suite bug --agent` |
| Performance/memory regression check | `python tests\qa_suite.py --suite perf --agent --compare-baseline` |
| Update golden baselines | `python tests\qa_suite.py --suite lookdev --update-golden` |

## 3. Symptom → Metric → Source File Map

| Finding / Symptom | Key Metric in `agent_brief.md` | Primary Files to Edit |
| --- | --- | --- |
| Thickened horizon / grazing depth outlines | `horizon_rows`, `edge_cov_pct` | `engine/shaders/edge_detect.wgsl`, `engine/src/passes/edge_detect.rs` |
| Flat cel shading / washed-out cast shadows | `self_shadow_pct`, `cast_luma_drop` | `engine/shaders/npr_lighting.wgsl`, `engine/shaders/shadows.wgsl`, `engine/src/passes/npr_lighting.rs` |
| Painterly Kuwahara sky halo around silhouettes | `painterly_near_diff`, `painterly_halo_ratio` | `engine/shaders/stylize.wgsl`, `engine/src/passes/stylize.rs` |
| Roughness sweep looks identical (`0.08`–`0.90`) | `roughness_max_delta`, `roughness_spread_delta` | `engine/shaders/npr_lighting.wgsl`, `addon/sync.py`, `addon/materials.py` |
| Desaturated foreground vs Cycles | `sat_ratio`, `anime_sat`, `cycles_sat` | `engine/shaders/npr_lighting.wgsl`, `engine/shaders/presets/anime.json` |
| Ink cross-hatching noise on lit flat floor | `ink_floor_hf_dx` | `engine/shaders/stylize.wgsl`, `engine/shaders/presets/ink.json` |
| Per-material override outline or cel missing | `override_purple_bias` | `addon/materials.py`, `engine/shaders/npr_lighting.wgsl`, `engine/shaders/edge_detect.wgsl` |
| Emissive or glass transparency broken | `emissive_boost`, `glass_max_B` | `engine/shaders/gbuffer.wgsl`, `engine/shaders/forward_alpha.wgsl` |
| TAA ghosting / outline softening | `taa_on_vs_off` comparison | `engine/shaders/taa.wgsl`, `engine/src/passes/taa.rs` |
| Viewport buffer / color management error | `edge_case_suite` | `addon/engine.py` |
| Stale binary or unsynced shaders | `asset_sync_check` | Copy `engine/shaders/*` → `addon/shaders/`, rebuild & copy `cutenpr-engine.exe` → `addon/bin/` |
| Frame time or memory regression | `720p_rgba32f_total`, `1080p_rgba32f_total`, `rss_delta` | `engine/src/passes/*`, `engine/src/ipc.rs`, `addon/daemon.py` |

## 4. Color Management & Image Notes

- Blender saves `aov_shadow_mask.png` through the active AgX view transform, where linear `1.0` encodes near `197/255` (not `255`). The analyzers in `tests/qa/agent_diagnostics.py` therefore compute an adaptive percentile lit baseline (`lit_ref = percentile(shadow[fg, 2], 85)`).
- The entire QA suite uses **pure Python stdlib + NumPy** (no Pillow dependency).
