"""Parses // @param WGSL header annotations and generates Blender Node classes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from ..daemon import resolve_shader_dir

_NODE_NAME_RE = re.compile(r'^\s*//\s*@node_name:\s*"([^"]+)"')
_CATEGORY_RE = re.compile(r'^\s*//\s*@category:\s*"([^"]+)"')
_PARAM_RE = re.compile(
    r'^\s*//\s*@param\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\s*=\s*([^\[\r\n]+?)(?:\s*\[\s*([^\]]+)\s*\])?\s*$'
)


@dataclass
class WgslParamSpec:
    name: str
    param_type: str
    default: Any
    min_val: float | None = None
    max_val: float | None = None


@dataclass
class WgslNodeSpec:
    wgsl_path: Path
    rel_path: str
    node_name: str
    category: str
    params: list[WgslParamSpec] = field(default_factory=list)


_TYPE_ALIASES = {
    "f32": "float",
    "i32": "int",
}

_RESERVED_NODE_PROPS = frozenset(
    {
        "bl_description",
        "bl_height_default",
        "bl_height_max",
        "bl_height_min",
        "bl_icon",
        "bl_idname",
        "bl_label",
        "bl_static_type",
        "bl_width_default",
        "bl_width_max",
        "bl_width_min",
        "color",
        "color_tag",
        "dimensions",
        "height",
        "hide",
        "inputs",
        "internal_links",
        "label",
        "location",
        "location_absolute",
        "mute",
        "name",
        "outputs",
        "parent",
        "rna_type",
        "select",
        "show_options",
        "show_preview",
        "show_texture",
        "type",
        "use_custom_color",
        "warning_propagation",
        "width",
    }
)


def _parse_default(raw: str, ptype: str) -> Any:
    raw = raw.strip()
    if ptype == "bool":
        return raw.lower() in {"true", "1", "yes"}
    if ptype == "int":
        try:
            return int(float(raw))
        except ValueError:
            return 0
    if ptype == "float":
        try:
            return float(raw)
        except ValueError:
            return 0.0
    if ptype in {"vec2", "vec3", "vec4", "color"}:
        inner = raw.strip("()")
        parts: list[float] = []
        for x in inner.split(","):
            xs = x.strip()
            if not xs:
                continue
            try:
                parts.append(float(xs))
            except ValueError:
                parts.append(0.0)
        size = 2 if ptype == "vec2" else (3 if ptype == "vec3" else 4)
        while len(parts) < size:
            parts.append(1.0 if (ptype == "color" and len(parts) == 3) else 0.0)
        return tuple(parts[:size])
    return 0.0


def parse_wgsl_file(path: Path, shader_root: Path | None = None) -> WgslNodeSpec:
    text = path.read_text(encoding="utf-8", errors="replace")
    node_name = path.stem.replace("_", " ").title()
    category = "Custom WGSL"
    params: list[WgslParamSpec] = []

    for line in text.splitlines():
        m_name = _NODE_NAME_RE.match(line)
        if m_name:
            node_name = m_name.group(1)
            continue
        m_cat = _CATEGORY_RE.match(line)
        if m_cat:
            category = m_cat.group(1)
            continue
        m_param = _PARAM_RE.match(line)
        if m_param:
            pname, ptype, raw_def, raw_bounds = m_param.groups()
            ptype = _TYPE_ALIASES.get(ptype.lower(), ptype.lower())
            default_val = _parse_default(raw_def, ptype)
            min_v = max_v = None
            if raw_bounds:
                bounds: list[float] = []
                for x in raw_bounds.split(","):
                    xs = x.strip()
                    if not xs:
                        continue
                    try:
                        bounds.append(float(xs))
                    except ValueError:
                        pass
                if len(bounds) >= 2:
                    min_v, max_v = bounds[0], bounds[1]
            params.append(
                WgslParamSpec(
                    name=pname,
                    param_type=ptype,
                    default=default_val,
                    min_val=min_v,
                    max_val=max_v,
                )
            )

    rel_path = path.name
    if shader_root is not None:
        try:
            rel_path = path.relative_to(shader_root).as_posix()
        except ValueError:
            rel_path = str(path)

    return WgslNodeSpec(
        wgsl_path=path,
        rel_path=rel_path,
        node_name=node_name,
        category=category,
        params=params,
    )


_REGISTERED_CUSTOM_NODES: list[type] = []
_CUSTOM_NODE_MTIMES: dict[Path, float] = {}
_HAS_SCANNED: bool = False


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)[:40]


def _prop_attr_name(param_name: str) -> str:
    if param_name in _RESERVED_NODE_PROPS:
        return f"param_{param_name}"
    return param_name


def _build_blender_node_class(spec: WgslNodeSpec):
    import bpy
    from .graph_tree import _tag_view3d_redraw

    bl_idname = f"CuteNPRCustomWGSL_{_slug(spec.wgsl_path.stem)}"
    annotations: dict[str, Any] = {}
    prop_map: list[tuple[str, str, str]] = []  # (wgsl_name, attr_name, param_type)

    for p in spec.params:
        label = p.name.replace("_", " ").title()
        attr_name = _prop_attr_name(p.name)
        prop_map.append((p.name, attr_name, p.param_type))
        if p.param_type == "float":
            kw: dict[str, Any] = {
                "name": label,
                "default": float(p.default),
                "update": _tag_view3d_redraw,
            }
            if p.min_val is not None:
                kw["min"] = p.min_val
            if p.max_val is not None:
                kw["max"] = p.max_val
            annotations[attr_name] = bpy.props.FloatProperty(**kw)
        elif p.param_type == "int":
            kw = {
                "name": label,
                "default": int(p.default),
                "update": _tag_view3d_redraw,
            }
            if p.min_val is not None:
                kw["min"] = int(p.min_val)
            if p.max_val is not None:
                kw["max"] = int(p.max_val)
            annotations[attr_name] = bpy.props.IntProperty(**kw)
        elif p.param_type == "bool":
            annotations[attr_name] = bpy.props.BoolProperty(
                name=label, default=bool(p.default), update=_tag_view3d_redraw
            )
        elif p.param_type == "color":
            annotations[attr_name] = bpy.props.FloatVectorProperty(
                name=label,
                subtype="COLOR",
                size=4,
                min=0.0,
                max=1.0,
                default=tuple(p.default),
                update=_tag_view3d_redraw,
            )
        elif p.param_type in {"vec2", "vec3", "vec4"}:
            sz = int(p.param_type[-1])
            annotations[attr_name] = bpy.props.FloatVectorProperty(
                name=label,
                size=sz,
                default=tuple(p.default),
                update=_tag_view3d_redraw,
            )

    rel_path = spec.rel_path

    def init(self, context):
        self.inputs.new("CuteNPRTextureSocket", "Color")
        self.outputs.new("CuteNPRTextureSocket", "Color")

    def draw_buttons(self, context, layout):
        for _, attr_name, _ in prop_map:
            layout.prop(self, attr_name)

    def to_pass_dict(self, pass_id: str, in_res: str, out_res: str) -> dict[str, Any]:
        params_dict: dict[str, Any] = {}
        for wgsl_name, attr_name, ptype in prop_map:
            val = getattr(self, attr_name)
            if ptype in {"color", "vec2", "vec3", "vec4"}:
                params_dict[wgsl_name] = [float(x) for x in val]
            elif ptype == "bool":
                params_dict[wgsl_name] = bool(val)
            elif ptype == "int":
                params_dict[wgsl_name] = int(val)
            else:
                params_dict[wgsl_name] = float(val)
        return {
            "id": pass_id,
            "kind": "custom_wgsl",
            "enabled": True,
            "inputs": {"color": in_res},
            "outputs": {"color": out_res},
            "params": params_dict,
            "wgsl_path": rel_path,
        }

    cls_dict = {
        "__annotations__": annotations,
        "bl_idname": bl_idname,
        "bl_label": spec.node_name,
        "npr_pass_kind": "custom_wgsl",
        "wgsl_rel_path": rel_path,
        "wgsl_category": spec.category,
        "init": init,
        "draw_buttons": draw_buttons,
        "to_pass_dict": to_pass_dict,
        "poll": classmethod(lambda cls, ntree: ntree.bl_idname == "CuteNPRRenderGraphTree"),
    }
    return type(bl_idname, (bpy.types.Node,), cls_dict)


def scan_and_register_custom_nodes(force: bool = False) -> bool:
    """Scan shaders/custom/*.wgsl and register/reload Blender Node classes if changed."""
    global _HAS_SCANNED
    import bpy
    from . import graph_tree

    shader_root = resolve_shader_dir()
    custom_dir = shader_root / "custom"
    wgsl_files = sorted(custom_dir.glob("*.wgsl")) if custom_dir.is_dir() else []

    current_mtimes = {p: p.stat().st_mtime for p in wgsl_files}
    if not force and _HAS_SCANNED and current_mtimes == _CUSTOM_NODE_MTIMES:
        return False

    unregister_custom_nodes()
    _CUSTOM_NODE_MTIMES.clear()
    _CUSTOM_NODE_MTIMES.update(current_mtimes)
    _HAS_SCANNED = True

    for p in wgsl_files:
        try:
            spec = parse_wgsl_file(p, shader_root=shader_root)
            cls = _build_blender_node_class(spec)
            bpy.utils.register_class(cls)
            _REGISTERED_CUSTOM_NODES.append(cls)
        except Exception as exc:
            print(f"[npr-addon] Failed to register WGSL node {p}: {exc}")

    graph_tree.refresh_node_categories(_REGISTERED_CUSTOM_NODES)
    return True


def unregister_custom_nodes() -> None:
    import bpy

    for cls in reversed(_REGISTERED_CUSTOM_NODES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _REGISTERED_CUSTOM_NODES.clear()


def register() -> None:
    scan_and_register_custom_nodes(force=True)


def unregister() -> None:
    global _HAS_SCANNED
    unregister_custom_nodes()
    _CUSTOM_NODE_MTIMES.clear()
    _HAS_SCANNED = False
