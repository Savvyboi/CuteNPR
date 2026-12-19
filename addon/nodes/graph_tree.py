"""Custom CuteNPR Render Graph NodeTree, built-in pass nodes, and JSON serializer."""

from __future__ import annotations

import re
from typing import Any

import bpy
import nodeitems_utils
from nodeitems_utils import NodeCategory, NodeItem


class CuteNPRTextureSocket(bpy.types.NodeSocket):
    bl_idname = "CuteNPRTextureSocket"
    bl_label = "Texture"

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return (0.32, 0.72, 0.96, 1.0)


def _tag_view3d_redraw(self=None, context=None) -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


class CuteNPRRenderGraphTree(bpy.types.NodeTree):
    bl_idname = "CuteNPRRenderGraphTree"
    bl_label = "CuteNPR Render Graph"
    bl_icon = "NODETREE"

    def update(self):
        _tag_view3d_redraw()


class _CuteNPRBaseNode(bpy.types.Node):
    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == "CuteNPRRenderGraphTree"


class CuteNPRShadowsNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRShadowsNode"
    bl_label = "Shadow Atlas"
    npr_pass_kind = "shadows"

    def init(self, context):
        self.outputs.new("CuteNPRTextureSocket", "Shadow Atlas")


class CuteNPRGBufferNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRGBufferNode"
    bl_label = "G-Buffer"
    npr_pass_kind = "gbuffer"

    def init(self, context):
        self.outputs.new("CuteNPRTextureSocket", "Albedo")
        self.outputs.new("CuteNPRTextureSocket", "Normal")
        self.outputs.new("CuteNPRTextureSocket", "Depth")
        self.outputs.new("CuteNPRTextureSocket", "Motion")


class CuteNPRLightingNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRLightingNode"
    bl_label = "CuteNPR Lighting"
    npr_pass_kind = "npr_lighting"

    light_group: bpy.props.StringProperty(name="Light Group", default="", update=_tag_view3d_redraw)
    cel_bands: bpy.props.FloatProperty(
        name="Cel Bands", default=2.0, min=1.0, max=8.0, update=_tag_view3d_redraw
    )
    cel_smoothness: bpy.props.FloatProperty(
        name="Smoothness", default=0.03, min=0.0, max=0.5, update=_tag_view3d_redraw
    )
    rim_boost: bpy.props.FloatProperty(
        name="Rim Boost", default=1.1, min=0.0, max=4.0, update=_tag_view3d_redraw
    )
    specular_boost: bpy.props.FloatProperty(
        name="Specular Boost", default=1.0, min=0.0, max=4.0, update=_tag_view3d_redraw
    )
    cast_shadow_strength: bpy.props.FloatProperty(
        name="Cast Shadow", default=0.85, min=0.0, max=1.0, update=_tag_view3d_redraw
    )

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Shadow Atlas")
        self.outputs.new("CuteNPRTextureSocket", "Lit Color")
        self.outputs.new("CuteNPRTextureSocket", "Shadow Mask")

    def draw_buttons(self, context, layout):
        layout.prop(self, "light_group")
        layout.prop(self, "cel_bands")
        layout.prop(self, "cel_smoothness")
        layout.prop(self, "rim_boost")
        layout.prop(self, "specular_boost")
        layout.prop(self, "cast_shadow_strength")

    def to_params(self) -> dict[str, Any]:
        return {
            "light_group": self.light_group,
            "cel_bands": float(self.cel_bands),
            "cel_smoothness": float(self.cel_smoothness),
            "ambient_color": [0.22, 0.25, 0.36, 0.70],
            "cast_shadow_tint": [0.70, 0.72, 0.88, 1.0],
            "rim_boost": float(self.rim_boost),
            "specular_boost": float(self.specular_boost),
            "cast_shadow_strength": float(self.cast_shadow_strength),
        }


class CuteNPREdgeDetectNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPREdgeDetectNode"
    bl_label = "Edge Detect"
    npr_pass_kind = "edge_detect"

    line_thickness: bpy.props.FloatProperty(
        name="Thickness", default=1.1, min=0.5, max=5.0, update=_tag_view3d_redraw
    )
    depth_threshold: bpy.props.FloatProperty(
        name="Depth Threshold", default=0.16, min=0.01, max=2.0, update=_tag_view3d_redraw
    )
    normal_threshold: bpy.props.FloatProperty(
        name="Normal Threshold", default=0.70, min=0.05, max=2.0, update=_tag_view3d_redraw
    )
    id_weight: bpy.props.FloatProperty(
        name="ID Weight", default=0.90, min=0.0, max=2.0, update=_tag_view3d_redraw
    )
    outline_color: bpy.props.FloatVectorProperty(
        name="Outline Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.06, 0.04, 0.09, 0.92),
        update=_tag_view3d_redraw,
    )

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Color")
        self.outputs.new("CuteNPRTextureSocket", "Color")
        self.outputs.new("CuteNPRTextureSocket", "Edge Mask")

    def draw_buttons(self, context, layout):
        layout.prop(self, "line_thickness")
        layout.prop(self, "depth_threshold")
        layout.prop(self, "normal_threshold")
        layout.prop(self, "id_weight")
        layout.prop(self, "outline_color")

    def to_params(self) -> dict[str, Any]:
        return {
            "line_thickness": float(self.line_thickness),
            "depth_threshold": float(self.depth_threshold),
            "normal_threshold": float(self.normal_threshold),
            "id_weight": float(self.id_weight),
            "outline_color": [float(x) for x in self.outline_color],
        }


class CuteNPRStylizeNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRStylizeNode"
    bl_label = "Stylize"
    npr_pass_kind = "stylize"

    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[
            ("passthrough", "Passthrough", "Color grade / paper tint only"),
            ("kuwahara", "Kuwahara", "Painterly brush filter"),
            ("hatching", "Hatching", "Anchored cross-hatching"),
            ("halftone", "Halftone", "Screen-space halftone dots"),
        ],
        default="kuwahara",
        update=_tag_view3d_redraw,
    )
    radius: bpy.props.FloatProperty(
        name="Radius", default=3.0, min=1.0, max=5.0, update=_tag_view3d_redraw
    )
    strength: bpy.props.FloatProperty(
        name="Strength", default=0.9, min=0.0, max=1.0, update=_tag_view3d_redraw
    )
    scale: bpy.props.FloatProperty(
        name="Scale", default=10.0, min=1.0, max=64.0, update=_tag_view3d_redraw
    )
    paper_tint: bpy.props.FloatVectorProperty(
        name="Paper Tint",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=2.0,
        default=(1.0, 0.98, 0.94, 1.0),
        update=_tag_view3d_redraw,
    )

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Color")
        self.inputs.new("CuteNPRTextureSocket", "Shadow Mask")
        self.outputs.new("CuteNPRTextureSocket", "Color")

    def draw_buttons(self, context, layout):
        layout.prop(self, "mode")
        layout.prop(self, "radius")
        layout.prop(self, "strength")
        layout.prop(self, "scale")
        layout.prop(self, "paper_tint")

    def to_params(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "radius": float(self.radius),
            "strength": float(self.strength),
            "scale": float(self.scale),
            "paper_tint": [float(x) for x in self.paper_tint],
        }


class CuteNPRForwardAlphaNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRForwardAlphaNode"
    bl_label = "Forward Alpha"
    npr_pass_kind = "forward_alpha"

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Color")
        self.outputs.new("CuteNPRTextureSocket", "Color")


class CuteNPRTaaNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPRTaaNode"
    bl_label = "Temporal AA"
    npr_pass_kind = "taa"

    blend_factor: bpy.props.FloatProperty(
        name="History Blend", default=0.82, min=0.0, max=0.98, update=_tag_view3d_redraw
    )

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Color")
        self.outputs.new("CuteNPRTextureSocket", "Color")

    def draw_buttons(self, context, layout):
        layout.prop(self, "blend_factor")

    def to_params(self) -> dict[str, Any]:
        return {"blend_factor": float(self.blend_factor)}


class CuteNPROutputNode(_CuteNPRBaseNode):
    bl_idname = "CuteNPROutputNode"
    bl_label = "Render Output"
    npr_pass_kind = "output"

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Combined")
        self.inputs.new("CuteNPRTextureSocket", "CuteNPR_Edges")
        self.inputs.new("CuteNPRTextureSocket", "CuteNPR_ShadowMask")

    def add_aov_socket(self, aov_name: str):
        if aov_name not in self.inputs:
            self.inputs.new("CuteNPRTextureSocket", aov_name)


def _node_res_name(node, socket_name: str, node_to_pid: dict[int, str] | None = None) -> str:
    if node_to_pid is not None and node.as_pointer() in node_to_pid:
        safe_id = node_to_pid[node.as_pointer()]
    else:
        safe_id = re.sub(r"[^A-Za-z0-9_]", "_", node.name)
    safe_sock = re.sub(r"[^A-Za-z0-9_]", "_", socket_name)
    if node.bl_idname == "CuteNPRShadowsNode":
        return "shadow_atlas"
    if node.bl_idname == "CuteNPRGBufferNode":
        return {
            "Albedo": "g_albedo",
            "Normal": "g_normal",
            "Depth": "g_depth",
            "Motion": "g_motion",
        }.get(socket_name, "g_albedo")
    return f"res_{safe_id}_{safe_sock}"


def _resolve_input_res(
    node, socket_name: str, default: str, node_to_pid: dict[int, str] | None = None
) -> str:
    inp = node.inputs.get(socket_name)
    if inp is not None and inp.is_linked:
        link = inp.links[0]
        return _node_res_name(link.from_node, link.from_socket.name, node_to_pid)
    return default


def _resolve_bypass(name: str, bypass_map: dict[str, str]) -> str:
    seen: set[str] = set()
    cur = name
    while cur in bypass_map and cur not in seen:
        seen.add(cur)
        cur = bypass_map[cur]
    return cur


def serialize_graph(node_tree: CuteNPRRenderGraphTree | None, use_taa: bool = True) -> dict[str, Any]:
    """Compile a CuteNPRRenderGraphTree into render_graph.schema.json dict."""
    if node_tree is None:
        return {}

    passes: list[dict[str, Any]] = []
    resources: list[dict[str, str]] = []
    seen_res: set[str] = set()
    bypass_map: dict[str, str] = {}

    def add_res(name: str, fmt: str = "Rgba16Float"):
        if name not in seen_res and name not in {
            "g_albedo",
            "g_normal",
            "g_ids",
            "g_motion",
            "g_depth",
            "shadow_atlas",
        }:
            seen_res.add(name)
            resources.append({"name": name, "format": fmt})

    used_pids: set[str] = set()
    node_to_pid: dict[int, str] = {}
    for idx, node in enumerate(node_tree.nodes):
        kind = getattr(node, "npr_pass_kind", None)
        if kind is None or kind == "output":
            continue
        base_pid = re.sub(r"[^A-Za-z0-9_]", "_", node.name) or f"pass_{idx}"
        pid = base_pid if base_pid not in used_pids else f"{base_pid}_{idx}"
        used_pids.add(pid)
        node_to_pid[node.as_pointer()] = pid

    has_shadows = any(n.bl_idname == "CuteNPRShadowsNode" for n in node_tree.nodes)
    has_gbuffer = any(n.bl_idname == "CuteNPRGBufferNode" for n in node_tree.nodes)

    if not has_shadows:
        passes.append(
            {
                "id": "auto_shadows",
                "kind": "shadows",
                "enabled": True,
                "inputs": {},
                "outputs": {"shadow_atlas": "shadow_atlas"},
                "params": {},
            }
        )
    if not has_gbuffer:
        passes.append(
            {
                "id": "auto_gbuffer",
                "kind": "gbuffer",
                "enabled": True,
                "inputs": {},
                "outputs": {
                    "albedo": "g_albedo",
                    "normal": "g_normal",
                    "ids": "g_ids",
                    "motion": "g_motion",
                    "depth": "g_depth",
                },
                "params": {},
            }
        )

    out_node = None
    for idx, node in enumerate(node_tree.nodes):
        kind = getattr(node, "npr_pass_kind", None)
        if kind is None:
            continue
        if kind == "output":
            out_node = node
            continue
        pid = node_to_pid[node.as_pointer()]

        if kind == "shadows":
            passes.append(
                {
                    "id": pid,
                    "kind": "shadows",
                    "enabled": True,
                    "inputs": {},
                    "outputs": {"shadow_atlas": "shadow_atlas"},
                    "params": {},
                }
            )
        elif kind == "gbuffer":
            passes.append(
                {
                    "id": pid,
                    "kind": "gbuffer",
                    "enabled": True,
                    "inputs": {},
                    "outputs": {
                        "albedo": "g_albedo",
                        "normal": "g_normal",
                        "ids": "g_ids",
                        "motion": "g_motion",
                        "depth": "g_depth",
                    },
                    "params": {},
                }
            )
        elif kind == "npr_lighting":
            lit_out = _node_res_name(node, "Lit Color", node_to_pid)
            mask_out = _node_res_name(node, "Shadow Mask", node_to_pid)
            add_res(lit_out, "Rgba16Float")
            add_res(mask_out, "Rgba8Unorm")
            passes.append(
                {
                    "id": pid,
                    "kind": "npr_lighting",
                    "enabled": True,
                    "inputs": {"shadow_atlas": "shadow_atlas"},
                    "outputs": {"lit_color": lit_out, "shadow_mask": mask_out},
                    "params": node.to_params(),
                }
            )
        elif kind == "edge_detect":
            in_col = _resolve_input_res(node, "Color", "g_albedo", node_to_pid)
            out_col = _node_res_name(node, "Color", node_to_pid)
            out_edge = _node_res_name(node, "Edge Mask", node_to_pid)
            add_res(out_col, "Rgba16Float")
            add_res(out_edge, "Rgba8Unorm")
            passes.append(
                {
                    "id": pid,
                    "kind": "edge_detect",
                    "enabled": True,
                    "inputs": {"color": in_col},
                    "outputs": {"color": out_col, "edge_mask": out_edge},
                    "params": node.to_params(),
                }
            )
        elif kind == "stylize":
            in_col = _resolve_input_res(node, "Color", "g_albedo", node_to_pid)
            in_mask = _resolve_input_res(node, "Shadow Mask", "g_albedo", node_to_pid)
            out_col = _node_res_name(node, "Color", node_to_pid)
            add_res(out_col, "Rgba16Float")
            passes.append(
                {
                    "id": pid,
                    "kind": "stylize",
                    "enabled": True,
                    "inputs": {"color": in_col, "shadow_mask": in_mask},
                    "outputs": {"color": out_col},
                    "params": node.to_params(),
                }
            )
        elif kind == "forward_alpha":
            in_col = _resolve_input_res(node, "Color", "g_albedo", node_to_pid)
            out_col = _node_res_name(node, "Color", node_to_pid)
            add_res(out_col, "Rgba16Float")
            passes.append(
                {
                    "id": pid,
                    "kind": "forward_alpha",
                    "enabled": True,
                    "inputs": {"color": in_col},
                    "outputs": {"color": out_col},
                    "params": {},
                }
            )
        elif kind == "taa":
            in_col = _resolve_input_res(node, "Color", "g_albedo", node_to_pid)
            out_col = _node_res_name(node, "Color", node_to_pid)
            add_res(out_col, "Rgba16Float")
            if not use_taa:
                bypass_map[out_col] = in_col
            passes.append(
                {
                    "id": pid,
                    "kind": "taa",
                    "enabled": bool(use_taa),
                    "inputs": {"color": in_col, "motion": "g_motion"},
                    "outputs": {"color": out_col},
                    "params": node.to_params(),
                }
            )
        elif kind == "custom_wgsl":
            in_col = _resolve_input_res(node, "Color", "g_albedo", node_to_pid)
            out_col = _node_res_name(node, "Color", node_to_pid)
            add_res(out_col, "Rgba16Float")
            passes.append(node.to_pass_dict(pid, in_col, out_col))

    final_output = "g_albedo"
    aovs: dict[str, str] = {
        "CuteNPR_Albedo": "g_albedo",
        "CuteNPR_Normal": "g_normal",
        "CuteNPR_Depth": "g_depth",
    }
    if out_node is not None:
        comb_inp = out_node.inputs.get("Combined")
        if comb_inp is not None and comb_inp.is_linked:
            final_output = _node_res_name(
                comb_inp.links[0].from_node, comb_inp.links[0].from_socket.name, node_to_pid
            )
        for inp in out_node.inputs:
            if inp.is_linked:
                aovs[inp.name] = _node_res_name(
                    inp.links[0].from_node, inp.links[0].from_socket.name, node_to_pid
                )
    aovs["Combined"] = final_output

    if bypass_map:
        for p in passes:
            if p.get("enabled"):
                p["inputs"] = {
                    k: _resolve_bypass(v, bypass_map) for k, v in p.get("inputs", {}).items()
                }
        final_output = _resolve_bypass(final_output, bypass_map)
        aovs = {k: _resolve_bypass(v, bypass_map) for k, v in aovs.items()}

    return {
        "name": node_tree.name,
        "resources": resources,
        "passes": passes,
        "final_output": final_output,
        "aovs": aovs,
    }


_BUILTIN_NODES = (
    CuteNPRTextureSocket,
    CuteNPRRenderGraphTree,
    CuteNPRShadowsNode,
    CuteNPRGBufferNode,
    CuteNPRLightingNode,
    CuteNPREdgeDetectNode,
    CuteNPRStylizeNode,
    CuteNPRForwardAlphaNode,
    CuteNPRTaaNode,
    CuteNPROutputNode,
)

_CATEGORY_ID = "CUTENPR_GRAPH_CATEGORIES"
_CATEGORIES_REGISTERED = False


class CuteNPRNodeCategory(NodeCategory):
    @classmethod
    def poll(cls, context):
        return (
            getattr(getattr(context, "space_data", None), "tree_type", None)
            == "CuteNPRRenderGraphTree"
        )


def refresh_node_categories(custom_node_classes: list[type]) -> None:
    global _CATEGORIES_REGISTERED
    if _CATEGORIES_REGISTERED:
        try:
            nodeitems_utils.unregister_node_categories(_CATEGORY_ID)
        except Exception:
            pass
        _CATEGORIES_REGISTERED = False

    core_items = [
        NodeItem("CuteNPRShadowsNode"),
        NodeItem("CuteNPRGBufferNode"),
        NodeItem("CuteNPRLightingNode"),
        NodeItem("CuteNPREdgeDetectNode"),
        NodeItem("CuteNPRStylizeNode"),
        NodeItem("CuteNPRForwardAlphaNode"),
        NodeItem("CuteNPRTaaNode"),
        NodeItem("CuteNPROutputNode"),
    ]
    cat_map: dict[str, list[NodeItem]] = {}
    for cls in custom_node_classes:
        cat = getattr(cls, "wgsl_category", "Custom WGSL")
        cat_map.setdefault(cat, []).append(NodeItem(cls.bl_idname))

    categories = [CuteNPRNodeCategory("CUTENPR_CORE", "CuteNPR Passes", items=core_items)]
    for idx, (cat_name, items) in enumerate(sorted(cat_map.items())):
        categories.append(CuteNPRNodeCategory(f"CUTENPR_CUSTOM_{idx}", cat_name, items=items))

    nodeitems_utils.register_node_categories(_CATEGORY_ID, categories)
    _CATEGORIES_REGISTERED = True


def register() -> None:
    for cls in _BUILTIN_NODES:
        bpy.utils.register_class(cls)
    refresh_node_categories([])


def unregister() -> None:
    global _CATEGORIES_REGISTERED
    if _CATEGORIES_REGISTERED:
        try:
            nodeitems_utils.unregister_node_categories(_CATEGORY_ID)
        except Exception:
            pass
        _CATEGORIES_REGISTERED = False
    for cls in reversed(_BUILTIN_NODES):
        bpy.utils.unregister_class(cls)
