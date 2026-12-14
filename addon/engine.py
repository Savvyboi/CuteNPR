"""Blender RenderEngine integration for the decoupled Rust/wgpu NPR sidecar."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from .daemon import get_daemon, resolve_shader_dir
from .nodes.graph_tree import serialize_graph
from .sync import SceneSynchronizer


def build_active_graph_dict(scene) -> dict[str, Any]:
    """Build the active Render Graph dict from preset JSON or custom NodeTree."""
    settings = getattr(scene, "npr_settings", None)
    preset = getattr(settings, "preset", "anime") if settings is not None else "anime"
    use_taa = bool(getattr(settings, "use_taa", True)) if settings is not None else True

    if preset == "custom" and settings is not None and settings.custom_graph is not None:
        graph = serialize_graph(settings.custom_graph, use_taa=use_taa)
        if graph:
            return graph

    shader_dir = resolve_shader_dir()
    preset_file = shader_dir / "presets" / f"{preset}.json"
    if not preset_file.is_file():
        preset_file = shader_dir / "presets" / "anime.json"

    graph = json.loads(preset_file.read_text(encoding="utf-8"))
    for p in graph.get("passes", []):
        if p.get("kind") == "taa":
            p["enabled"] = use_taa
            if not use_taa:
                # Route final_output directly to taa's input if TAA is disabled
                in_col = p.get("inputs", {}).get("color")
                out_col = p.get("outputs", {}).get("color")
                if in_col and out_col and graph.get("final_output") == out_col:
                    graph["final_output"] = in_col
                    for aov_k, aov_v in list(graph.get("aovs", {}).items()):
                        if aov_v == out_col:
                            graph["aovs"][aov_k] = in_col
    return graph


def _aov_pass_info(aov_name: str) -> tuple[int, str, str]:
    if aov_name == "NPR_Normal":
        return (4, "RGBA", "VECTOR")
    return (4, "RGBA", "COLOR")


class NPRRenderEngine(bpy.types.RenderEngine):
    bl_idname = "NPR_ENGINE"
    bl_label = "NPR Render Engine"
    bl_use_preview = False
    bl_use_shading_nodes_custom = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_id = 0
        self._gpu_tex: gpu.types.GPUTexture | None = None
        self._sync = SceneSynchronizer()
        self._last_graph_json: str = ""

    def update_render_passes(self, scene=None, renderlayer=None):
        if scene is None:
            return
        graph = build_active_graph_dict(scene)
        aovs = graph.get("aovs", {})
        self.register_pass(scene, renderlayer, "Combined", 4, "RGBA", "COLOR")
        for aov_name in aovs:
            if aov_name == "Combined":
                continue
            ch, chanid, ptype = _aov_pass_info(aov_name)
            self.register_pass(scene, renderlayer, aov_name, ch, chanid, ptype)

    def _ensure_graph_synced(self, daemon, scene) -> list[str]:
        graph = build_active_graph_dict(scene)
        graph_json = json.dumps(graph, sort_keys=True)
        if daemon.needs_full_sync or graph_json != self._last_graph_json:
            resp = daemon.request({"type": "SetRenderGraph", "graph_json": graph_json})
            if not resp.get("ok", False):
                daemon.status_banner = f"RenderGraph Error: {resp.get('message')}"
            self._last_graph_json = graph_json
        aovs = list(graph.get("aovs", {"Combined": "final"}).keys())
        if "Combined" not in aovs:
            aovs.insert(0, "Combined")
        return aovs

    def update(self, data, depsgraph):
        """Called before final F12 render."""
        pass

    def render(self, depsgraph):
        """Final render (F12 / headless)."""
        scene = depsgraph.scene
        scale = scene.render.resolution_percentage / 100.0
        width = max(1, int(scene.render.resolution_x * scale))
        height = max(1, int(scene.render.resolution_y * scale))
        reset_hist = (not self.is_animation) or (scene.frame_current == scene.frame_start)

        daemon = get_daemon()
        for attempt in range(2):
            try:
                requested_aovs = self._ensure_graph_synced(daemon, scene)
                max_aovs = max(8, len(requested_aovs))
                daemon.ensure_session(
                    width, height, pixel_format="rgba32f", max_aovs=max_aovs
                )
                # Re-push graph if ensure_session started a fresh sidecar
                if daemon.needs_full_sync:
                    requested_aovs = self._ensure_graph_synced(daemon, scene)
                self._sync.sync(daemon, depsgraph, width, height, region_3d=None)
                self._frame_id += 1
                resp = daemon.render_frame(
                    self._frame_id,
                    requested_aovs=requested_aovs,
                    reset_history=reset_hist,
                )
                offsets = resp.get("aov_offsets", {})
                byte_len = width * height * 16

                result = self.begin_result(0, 0, width, height)
                layer = result.layers[0]
                for aov_name in requested_aovs:
                    if aov_name not in offsets:
                        continue
                    rpass = layer.passes.get(aov_name)
                    if rpass is None:
                        continue
                    raw_view = daemon.read_aov_view(int(offsets[aov_name]), byte_len)
                    arr = np.frombuffer(raw_view, dtype="<f4").copy()
                    raw_view.release()
                    rpass.rect.foreach_set(arr)
                self.end_result(result)
                return
            except (BrokenPipeError, EOFError, OSError) as exc:
                self._last_graph_json = ""
                if attempt == 0:
                    continue
                self.report({"ERROR"}, f"NPR Engine render failed: {exc}")
                return

    def view_update(self, context, depsgraph):
        """Called when scene/depsgraph changes in viewport."""
        pass

    def view_draw(self, context, depsgraph):
        """Called on every 3D Viewport redraw."""
        region = context.region
        width = max(1, region.width)
        height = max(1, region.height)
        scene = depsgraph.scene
        daemon = get_daemon()

        try:
            daemon.ensure_session(width, height, pixel_format="rgba8", max_aovs=4)
            self._ensure_graph_synced(daemon, scene)
            self._sync.sync(
                daemon,
                depsgraph,
                width,
                height,
                region_3d=context.region_data,
            )
            self._frame_id += 1
            resp = daemon.render_frame(
                self._frame_id,
                requested_aovs=["Combined"],
                reset_history=False,
            )
            offsets = resp.get("aov_offsets", {})
            combined_offset = int(offsets.get("Combined", 0))
            byte_len = width * height * 4
            raw_view = daemon.read_aov_view(combined_offset, byte_len)

            buf = gpu.types.Buffer("UBYTE", byte_len, raw_view)
            raw_view.release()
            self._gpu_tex = gpu.types.GPUTexture((width, height), format="RGBA8", data=buf)

            shader = gpu.shader.from_builtin("IMAGE")
            batch = batch_for_shader(
                shader,
                "TRI_FAN",
                {
                    "pos": ((0, 0), (width, 0), (width, height), (0, height)),
                    "texCoord": ((0, 0), (1, 0), (1, 1), (0, 1)),
                },
            )
            gpu.state.blend_set("NONE")
            shader.bind()
            shader.uniform_sampler("image", self._gpu_tex)
            batch.draw(shader)
        except (BrokenPipeError, EOFError, OSError):
            self._last_graph_json = ""
            self.tag_redraw()
        except Exception as exc:
            daemon.status_banner = f"NPR Viewport Error: {exc}"

        if daemon.status_banner:
            self._draw_banner(width, height, daemon.status_banner)

    @staticmethod
    def _draw_banner(width: int, height: int, text: str) -> None:
        font_id = 0
        blf.position(font_id, 20, max(20, height - 40), 0)
        blf.size(font_id, 14)
        blf.color(font_id, 1.0, 0.35, 0.25, 1.0)
        blf.draw(font_id, text)
