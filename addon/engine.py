"""Blender RenderEngine integration for the decoupled Rust/wgpu CuteNPR sidecar."""

from __future__ import annotations

import json
from typing import Any

import blf
import bpy
import gpu
from gpu_extras.presets import draw_texture_2d
import numpy as np

from .daemon import get_daemon, resolve_shader_dir
from .nodes.graph_tree import serialize_graph
from .sync import SceneSynchronizer


def build_active_graph_dict(scene) -> dict[str, Any]:
    """Build the active Render Graph dict from preset JSON or custom NodeTree."""
    settings = getattr(scene, "cutenpr_settings", None)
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
                in_col = p.get("inputs", {}).get("color")
                out_col = p.get("outputs", {}).get("color")
                if in_col and out_col and graph.get("final_output") == out_col:
                    graph["final_output"] = in_col
                    for aov_k, aov_v in list(graph.get("aovs", {}).items()):
                        if aov_v == out_col:
                            graph["aovs"][aov_k] = in_col
    return graph


def _aov_pass_info(aov_name: str) -> tuple[int, str, str]:
    if aov_name in {"CuteNPR_Normal", "NPR_Normal"}:
        return (4, "RGBA", "VECTOR")
    return (4, "RGBA", "COLOR")


class CuteNPRRenderEngine(bpy.types.RenderEngine):
    bl_idname = "CUTE_NPR"
    bl_label = "CuteNPR"
    bl_use_preview = False
    bl_use_shading_nodes_custom = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frame_id = 0
        self._gpu_tex: gpu.types.GPUTexture | None = None
        self._pixel_buf: np.ndarray | None = None

    @staticmethod
    def _get_sync(daemon) -> SceneSynchronizer:
        sync = getattr(daemon, "_shared_sync", None)
        if sync is None:
            sync = SceneSynchronizer()
            daemon._shared_sync = sync
        return sync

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
        if daemon.needs_full_sync or graph_json != daemon.last_graph_json:
            resp = daemon.request({"type": "SetRenderGraph", "graph_json": graph_json})
            if not resp.get("ok", False):
                daemon.status_banner = f"RenderGraph Error: {resp.get('message')}"
            elif daemon.status_banner.startswith("RenderGraph Error"):
                daemon.status_banner = ""
            daemon.last_graph_json = graph_json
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
        sync = self._get_sync(daemon)
        for attempt in range(2):
            try:
                copied_aovs: dict[str, np.ndarray] = {}
                with daemon.lock:
                    graph = build_active_graph_dict(scene)
                    max_aovs = max(8, len(graph.get("aovs", {})) + 1)
                    daemon.ensure_session(
                        width, height, pixel_format="rgba32f", max_aovs=max_aovs
                    )
                    requested_aovs = self._ensure_graph_synced(daemon, scene)
                    sync.sync(daemon, depsgraph, width, height, region_3d=None)
                    self._frame_id += 1
                    resp = daemon.render_frame(
                        self._frame_id,
                        requested_aovs=requested_aovs,
                        reset_history=reset_hist,
                    )
                    offsets = resp.get("aov_offsets", {})
                    byte_len = width * height * 16
                    for aov_name in requested_aovs:
                        if aov_name not in offsets:
                            continue
                        raw_view = daemon.read_aov_view(int(offsets[aov_name]), byte_len)
                        try:
                            copied_aovs[aov_name] = np.frombuffer(raw_view, dtype="<f4").copy()
                        finally:
                            raw_view.release()

                result = self.begin_result(0, 0, width, height)
                try:
                    layer = result.layers[0]
                    for aov_name, arr in copied_aovs.items():
                        rpass = layer.passes.get(aov_name)
                        if rpass is not None:
                            rpass.rect.foreach_set(arr)
                finally:
                    self.end_result(result)
                return
            except (BrokenPipeError, EOFError, OSError) as exc:
                daemon.last_graph_json = ""
                if attempt == 0:
                    continue
                self.report({"ERROR"}, f"CuteNPR render failed: {exc}")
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
            sync = self._get_sync(daemon)
            byte_len = width * height * 16
            pixels: np.ndarray | None = None
            with daemon.lock:
                daemon.ensure_session(width, height, pixel_format="rgba32f", max_aovs=4)
                self._ensure_graph_synced(daemon, scene)
                sync.sync(
                    daemon,
                    depsgraph,
                    width,
                    height,
                    region_3d=context.region_data,
                    space_data=getattr(context, "space_data", None),
                )
                self._frame_id += 1
                resp = daemon.render_frame(
                    self._frame_id,
                    requested_aovs=["Combined"],
                    reset_history=False,
                )
                offsets = resp.get("aov_offsets", {})
                if "Combined" in offsets:
                    raw_view = daemon.read_aov_view(int(offsets["Combined"]), byte_len)
                    try:
                        n_floats = width * height * 4
                        buf_arr = getattr(self, "_pixel_buf", None)
                        if buf_arr is None or buf_arr.size != n_floats:
                            buf_arr = np.empty(n_floats, dtype=np.float32)
                            self._pixel_buf = buf_arr
                        np.copyto(buf_arr, np.frombuffer(raw_view, dtype="<f4"))
                        pixels = buf_arr
                    finally:
                        raw_view.release()

            if pixels is not None:
                buf = gpu.types.Buffer("FLOAT", pixels.size, pixels)
                self._gpu_tex = gpu.types.GPUTexture((width, height), format="RGBA32F", data=buf)

                gpu.state.depth_test_set("NONE")
                gpu.state.blend_set(
                    "ALPHA" if getattr(scene.render, "film_transparent", False) else "NONE"
                )
                draw_texture_2d(
                    self._gpu_tex,
                    (0, 0),
                    width,
                    height,
                    is_scene_linear_with_rec709_srgb_target=True,
                )
                gpu.state.blend_set("NONE")
            if daemon.status_banner.startswith("CuteNPR Viewport Error"):
                daemon.status_banner = ""
        except (BrokenPipeError, EOFError, OSError):
            daemon.last_graph_json = ""
            self.tag_redraw()
        except Exception as exc:
            daemon.status_banner = f"CuteNPR Viewport Error: {exc}"

        if daemon.status_banner:
            self._draw_banner(width, height, daemon.status_banner)

    @staticmethod
    def _draw_banner(width: int, height: int, text: str) -> None:
        font_id = 0
        blf.position(font_id, 20, max(20, height - 40), 0)
        blf.size(font_id, 14)
        blf.color(font_id, 1.0, 0.35, 0.25, 1.0)
        blf.draw(font_id, text)
