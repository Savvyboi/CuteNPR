# Custom NPR Render Engine for Blender — Master Architecture & Agent Execution Plan

> **Target Audience:** Autonomous coding agents and human maintainers.  
> **Architecture:** Decoupled **Rust + `wgpu` Sidecar Renderer** + **Thin Blender 5.x Python `RenderEngine` Bridge**.  
> **Core Goal:** Maximum artistic customizability (programmable Render Graph + WGSL snippets) with **zero-friction, plug-and-play UX** for Blender artists.

---

## 1. Plug-and-Play Mitigations (Eliminating Weaknesses by Design)

To ensure artists can switch to this engine and get immediate, production-ready results without manual setup, the following architectural rules are **mandatory**:

### 1.1 Mitigating Material Ecosystem Reset -> Auto-Translating Existing Materials
* **Rule:** Switching the active Render Engine to `NPR_ENGINE` on an existing `.blend` file must immediately produce a stylized render without requiring the user to recreate materials.
* **Implementation:**
  * In `addon/sync.py`, inspect every material's standard Blender node tree (`mat.node_tree`).
  * Implement a lightweight **Principled BSDF Extractor** that traces inputs to `Principled BSDF`, `Diffuse BSDF`, `Emission`, and `Mix Shader` nodes:
    * Extracts `Base Color` (constant RGBA or linked `ShaderNodeTexImage`), `Alpha`, `Emission Color/Strength`, and `Roughness`.
  * Feed extracted properties into the engine's default **Uber-NPR Material** (cel ramp + specular highlight + rim light + outline color).
  * Users only opt into custom NPR NodeTrees or `.wgsl` snippets when they want deeper per-material overrides.

### 1.2 Mitigating Binary Distribution Overhead -> Invisible Lifecycle & Blender Extensions
* **Rule:** Users must never install Rust, run a terminal command, or manually start a background server.
* **Implementation:**
  * Package strictly as a **Blender 5.x Extension** (`blender_manifest.toml`) bundling precompiled binaries for `windows-x64`, `linux-x64`, `macos-arm64`, and `macos-x64` via GitHub Actions CI.
  * The Python addon spawns the sidecar binary lazily on first viewport/render call using `subprocess.Popen` with a dedicated pipe.
  * **Crash & Orphan Protection:**
    * The Rust daemon monitors `stdin` for EOF; if Blender crashes or exits, the daemon terminates immediately (no zombie processes).
    * If the Rust daemon crashes (e.g., GPU driver reset), the Python bridge catches the broken pipe, displays a non-blocking status banner in Blender, and auto-restarts the daemon on the next redraw.

### 1.3 Mitigating Complex Geometry Edge Cases -> Evaluated Depsgraph Extraction
* **Rule:** Never re-implement Blender's modifiers, armature skinning, or Geometry Nodes in Rust.
* **Implementation:**
  * Always iterate over `depsgraph.object_instances` (handles Geometry Nodes instances, collections, and arrays natively).
  * Extract evaluated meshes via `obj_eval.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)` followed by `mesh.calc_loop_triangles()` and `obj_eval.to_mesh_clear()`.
  * Use `numpy` bulk reads (`mesh.vertices.foreach_get`, `mesh.loop_triangles.foreach_get`) to pack flat binary vertex/index buffers.
  * Cache uploaded mesh buffers in Rust keyed by `(mesh_id, geometry_hash)` so static meshes are not re-uploaded during camera tumbling or light edits.

### 1.4 Mitigating Anti-Aliasing & Transparency Pain -> Hybrid Deferred + Forward Pipeline
* **Rule:** Thin outlines must stay crisp without shimmering, and hair/foliage/glass must render cleanly.
* **Implementation:**
  * **Alpha-Clipped Geometry (foliage, hair cards):** Handled directly in the G-Buffer pass via alpha-test discard + alpha-to-coverage.
  * **True Semi-Transparency (glass, FX):** Rendered in a dedicated sorted **Forward Alpha Pass** after opaque NPR shading, reading the opaque depth buffer.
  * **Crisp Outlines & Anti-Aliasing:**
    * Use **View-Space Depth + Normal + Object/Material ID** edge detection with distance-compensated line width.
    * Pair with **Temporal Anti-Aliasing (TAA)** driven by per-pixel **Motion Vectors** (current vs. previous clip-space positions) with neighborhood color clamping to eliminate line flicker in animation.

---

## 2. Repository Structure & Module Boundaries

Keep modules strictly isolated so coding agents only need to read 1-3 files per task.

```text
npr-render-engine/
├── PLAN.md                         # This document (master spec)
├── specs/
│   ├── protocol.json               # IPC message schema (single source of truth)
│   └── render_graph.schema.json    # Declarative Render Graph DAG schema
├── engine/                         # Rust + wgpu headless renderer
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs                 # CLI args, stdin watchdog, IPC loop
│       ├── ipc.rs                  # Length-prefixed MessagePack + Shared Memory
│       ├── gpu_context.rs          # wgpu Device, Queue, headless targets
│       ├── watcher.rs              # File watcher for WGSL hot-reload
│       ├── scene/
│       │   ├── mod.rs              # Scene state, mesh/texture/material caches
│       │   └── camera.rs           # View/proj matrices + prev frame for motion vectors
│       ├── graph/
│       │   ├── mod.rs              # DAG topological sort, resource aliasing
│       │   └── compiler.rs         # Compiles JSON graph + WGSL snippets -> wgpu pipelines
│       └── passes/                 # ONE FILE = ONE ISOLATED PASS
│           ├── gbuffer.rs          # Albedo, ViewNormal, Depth, ObjID, MotionVectors
│           ├── shadows.rs          # Directional/Spot shadow map atlas
│           ├── npr_lighting.rs     # Per-light cel/ramp + separated cast/self shadow
│           ├── edge_detect.rs      # Depth/Normal/ID Sobel outlines
│           ├── stylize.rs          # Post-process (Kuwahara, Hatching, Halftone)
│           ├── forward_alpha.rs    # Sorted semi-transparent pass
│           └── taa.rs              # Temporal anti-aliasing & final tone/sRGB blit
└── addon/                          # Blender 5.x Extension
```

---

## 3. Interface Contracts

### 3.1 IPC & Shared-Memory Transport (`specs/protocol.json`)
* **Control Channel:** Length-prefixed (`u32` little-endian) **MessagePack** frames over a local Unix Domain Socket (Linux/macOS) or Named Pipe (Windows).
* **Pixel Channel:** OS Shared Memory (`multiprocessing.shared_memory` in Python <-> `shared_memory` crate in Rust).
  * Buffer format: `RGBA32F` (for F12 / AOVs) or `RGBA8Unorm` (for fast viewport preview), double-buffered (`slot 0` / `slot 1`) to prevent tearing.

### 3.2 G-Buffer Layout (Fixed Contract for All Passes)
* `g_albedo` (`Rgba8UnormSrgb`): Base color RGB + Alpha/Cutout mask.
* `g_normal` (`Rgba16Float`): View-space normal XYZ + Curvature/Cavity W.
* `g_ids` (`Rg32Uint`): `R` = Object ID, `G` = Material ID.
* `g_motion` (`Rg16Float`): Screen-space velocity `(dx, dy)` in UV space for TAA.
* `g_depth` (`Depth32Float`): Reversed-Z depth buffer (`1.0` near, `0.0` far).

### 3.3 WGSL Auto-Node Annotation Format
```wgsl
// @node_name: "Toon Rim & Hatch"
// @category: "Stylize"
// @param rim_threshold: float = 0.65 [0.0, 1.0]
// @param rim_color: color = (1.0, 0.95, 0.85, 1.0)
// @param hatch_scale: float = 12.0 [1.0, 64.0]
```
