# CuteNPR — Stylized NPR Render Engine for Blender 5.x

**CuteNPR** is a decoupled **Rust + `wgpu`** sidecar renderer paired with a thin **Blender 5.x** Python `RenderEngine` extension. It delivers immediate plug-and-play stylized rendering on existing `.blend` scenes (auto-translating Principled BSDF materials) alongside deep artistic customization via a visual **CuteNPR Render Graph** node editor and live-reloaded **WGSL** shaders.

## Features

- **Zero-Friction Material Auto-Translation:** Switch the active render engine to `CuteNPR` on any existing `.blend` file—`Principled BSDF`, `Diffuse BSDF`, `Emission`, `Mix Shader`, `ShaderNodeMix` (`RGBA`), and image textures are extracted automatically.
- **Built-In Style Presets:**
  - **Anime Cel:** Crisp 2-band cel shading, specular/rim highlights, cast shadow tinting, and distance-compensated outlines.
  - **Ink & Hatch:** High-contrast ink shadows with triplanar + screen-space-compensated cross-hatching on warm paper.
  - **Painterly:** Depth-aware anisotropic 8-sector Kuwahara brush stylization with contour-aligned bristle grain.
  - **Halftone Manga:** Rotated 45° anti-aliased comic screentone dots on warm newsprint with bold ink outlines.
- **Visual Render Graph Editor (`CuteNPR Render Graph`):** Wire built-in passes (`Shadow Atlas`, `G-Buffer`, `NPR Lighting`, `Edge Detect`, `Stylize`, `Forward Alpha`, `Temporal AA`, `Render Output`) with custom `.wgsl` nodes (`toon_rim_hatch.wgsl`, `watercolor_wash.wgsl`, `stylized_bloom.wgsl`) and arbitrary AOVs routed directly to Blender's Compositor.
- **WGSL Auto-Nodes & Live Hot-Reload:** Drop `.wgsl` files into `addon/shaders/custom/` using `// @node_name`, `// @category`, and `// @param` annotations to generate Blender node UI sliders automatically, with `naga` validation and non-crashing error banners.
- **Hybrid Deferred + Forward Alpha + TAA:** Alpha-clipped cutouts in the G-Buffer, depth-sorted semi-transparent Forward Alpha pass, and YCoCg variance-clamped Temporal Anti-Aliasing driven by per-pixel motion vectors.

## Architecture

```text
CuteNPR/
├── specs/                 # Single source of truth IPC & Render Graph JSON schemas
├── engine/                # Rust + wgpu headless renderer (cutenpr-engine)
│   ├── src/
│   │   ├── main.rs        # CLI, stdin EOF watchdog, local socket loop
│   │   ├── ipc.rs         # u32-LE MessagePack + double-buffered SharedMemory
│   │   ├── gpu_context.rs # wgpu headless device + WARP/Lavapipe fallback
│   │   ├── watcher.rs     # Recursive WGSL file watcher for live hot-reload
│   │   ├── scene/         # Camera (Reversed-Z) & GPU mesh/texture/material caches
│   │   ├── graph/         # DAG topological sort, ResourcePool, naga WGSL compiler
│   │   └── passes/        # Isolated passes: shadows, gbuffer, npr_lighting, edge_detect, stylize, forward_alpha, taa, blit
│   └── shaders/           # Built-in WGSL shaders, presets, and custom/ examples
├── addon/                 # Blender 5.x Extension (blender_manifest.toml)
└── tests/                 # Headless Blender tests, edge-case suite, SSIM harness
```

## Installation (Blender 5.x)

Download `cute_npr-<platform>.zip` from Releases (or build locally into `dist/cute_npr-0.1.0.zip`) and drag-and-drop it into Blender 5.x (**Edit → Preferences → Get Extensions → Install from Disk**), then select **CuteNPR** in Render Properties.

## Custom WGSL Annotation Example

```wgsl
// @node_name: "Toon Rim & Hatch"
// @category: "Stylize"
// @param rim_threshold: float = 0.65 [0.0, 1.0]
// @param rim_color: color = (1.0, 0.95, 0.85, 1.0)
// @param hatch_scale: float = 12.0 [1.0, 64.0]
```

## Building & Running Tests

```powershell
# Build & test Rust sidecar
cd engine
cargo test
cargo build --release
copy target\release\cutenpr-engine.exe ..\addon\bin\cutenpr-engine.exe
xcopy /E /I /Y shaders ..\addon\shaders

# Run Python/Blender verification suites
cd ..
python tests\test_protocol_and_addon.py
python tests\test_edge_cases.py
python tests\verify.py --scene suzanne --verify-gbuffer
python tests\verify.py --verify-phase2
python tests\verify.py --verify-phase3
python tests\verify.py --scene lights --orbit-120

# Run visual Lookdev, Performance & Bug QA dashboard (opens HTML report)
python tests\qa_suite.py --open
python tests\qa_suite.py --suite lookdev --quick --open
python tests\qa_suite.py --suite perf
python tests\qa_suite.py --suite bug
python tests\qa_suite.py --suite lookdev --update-golden

# AI-agent self-iteration mode (compact brief + 4x zoomed crops + baseline diffs)
# See tests/qa/AGENT_QA_PLAYBOOK.md for the full loop
python tests\qa_suite.py --agent --save-baseline
python tests\qa_suite.py --suite lookdev --quick --agent --compare-baseline

# Validate & package Blender 5.x extension
blender --factory-startup --command extension validate addon
blender --factory-startup --command extension build --source-dir addon --output-dir dist
```
