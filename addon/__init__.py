"""NPR Render Engine — Blender 5.x Extension Entrypoint."""

from __future__ import annotations

import atexit
import json
import bpy

from . import nodes
from .daemon import get_daemon, resolve_shader_dir, shutdown_daemon
from .engine import NPRRenderEngine
from .nodes.wgsl_parser import scan_and_register_custom_nodes


def _on_npr_setting_changed(self, context):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _poll_custom_wgsl_timer() -> float | None:
    try:
        scene = bpy.context.scene
        if scene is not None and scene.render.engine == "NPR_ENGINE":
            changed = scan_and_register_custom_nodes(force=False)
            if changed:
                _on_npr_setting_changed(None, bpy.context)
    except Exception:
        pass
    return 0.15


class NPRSceneSettings(bpy.types.PropertyGroup):
    preset: bpy.props.EnumProperty(
        name="Style Preset",
        description="Plug-and-play stylized look preset",
        items=[
            ("anime", "Anime Cel", "Crisp cel shading with fine dark outlines"),
            ("ink", "Ink & Hatch", "High-contrast ink shadows with cross-hatching"),
            ("painterly", "Painterly", "Kuwahara brush strokes with warm paper finish"),
            ("custom", "Custom Node Graph", "Evaluate an NPR Render Graph node tree"),
        ],
        default="anime",
        update=_on_npr_setting_changed,
    )
    use_taa: bpy.props.BoolProperty(
        name="Temporal AA",
        description="Enable motion-vector Temporal Anti-Aliasing",
        default=True,
        update=_on_npr_setting_changed,
    )
    custom_graph: bpy.props.PointerProperty(
        name="Render Graph",
        description="Custom NPR Render Graph NodeTree",
        type=bpy.types.NodeTree,
        poll=lambda self, nt: nt.bl_idname == "NPRRenderGraphTree",
        update=_on_npr_setting_changed,
    )


class NPRMaterialSettings(bpy.types.PropertyGroup):
    use_override: bpy.props.BoolProperty(
        name="Override NPR Shading",
        description="Override auto-translated Principled BSDF NPR shading parameters",
        default=False,
    )
    shadow_tint: bpy.props.FloatVectorProperty(
        name="Shadow Tint", subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.42, 0.45, 0.58, 1.0)
    )
    rim_color: bpy.props.FloatVectorProperty(
        name="Rim Color", subtype="COLOR", size=4, min=0.0, max=1.0, default=(1.0, 0.96, 0.88, 1.0)
    )
    rim_threshold: bpy.props.FloatProperty(name="Rim Threshold", default=0.65, min=0.0, max=1.0)
    rim_intensity: bpy.props.FloatProperty(name="Rim Intensity", default=0.35, min=0.0, max=2.0)
    specular_threshold: bpy.props.FloatProperty(name="Spec Threshold", default=0.92, min=0.0, max=1.0)
    specular_intensity: bpy.props.FloatProperty(name="Spec Intensity", default=0.45, min=0.0, max=2.0)
    cel_bands: bpy.props.IntProperty(name="Cel Bands", default=2, min=1, max=8)
    cel_smoothness: bpy.props.FloatProperty(name="Cel Smoothness", default=0.04, min=0.0, max=0.5)
    outline_color: bpy.props.FloatVectorProperty(
        name="Outline Color", subtype="COLOR", size=4, min=0.0, max=1.0, default=(0.06, 0.05, 0.08, 1.0)
    )
    custom_wgsl_path: bpy.props.StringProperty(name="Custom WGSL", default="")


class NPR_OT_reload_shaders(bpy.types.Operator):
    bl_idname = "npr.reload_shaders"
    bl_label = "Reload WGSL Shaders"
    bl_description = "Rescan custom WGSL files and refresh auto-generated nodes"

    def execute(self, context):
        scan_and_register_custom_nodes(force=True)
        _on_npr_setting_changed(None, context)
        return {"FINISHED"}


class NPR_OT_create_default_graph(bpy.types.Operator):
    bl_idname = "npr.create_default_graph"
    bl_label = "Create Editable Graph From Preset"
    bl_description = "Create an NPRRenderGraphTree initialized with a standard NPR pipeline"

    def execute(self, context):
        nt = bpy.data.node_groups.new("NPR_Graph", "NPRRenderGraphTree")
        sh = nt.nodes.new("NPRShadowsNode")
        sh.location = (-500, 150)
        gb = nt.nodes.new("NPRGBufferNode")
        gb.location = (-500, -100)
        lit = nt.nodes.new("NPRLightingNode")
        lit.location = (-220, 100)
        ed = nt.nodes.new("NPREdgeDetectNode")
        ed.location = (40, 100)
        fa = nt.nodes.new("NPRForwardAlphaNode")
        fa.location = (280, 100)
        taa = nt.nodes.new("NPRTaaNode")
        taa.location = (500, 100)
        out = nt.nodes.new("NPROutputNode")
        out.location = (740, 100)

        nt.links.new(sh.outputs["Shadow Atlas"], lit.inputs["Shadow Atlas"])
        nt.links.new(lit.outputs["Lit Color"], ed.inputs["Color"])
        nt.links.new(ed.outputs["Color"], fa.inputs["Color"])
        nt.links.new(fa.outputs["Color"], taa.inputs["Color"])
        nt.links.new(taa.outputs["Color"], out.inputs["Combined"])
        nt.links.new(ed.outputs["Edge Mask"], out.inputs["NPR_Edges"])
        nt.links.new(lit.outputs["Shadow Mask"], out.inputs["NPR_ShadowMask"])

        context.scene.npr_settings.custom_graph = nt
        context.scene.npr_settings.preset = "custom"
        return {"FINISHED"}


class NPR_PT_render_settings(bpy.types.Panel):
    bl_label = "NPR Render Engine"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {"NPR_ENGINE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        settings = context.scene.npr_settings
        layout.prop(settings, "preset")
        layout.prop(settings, "use_taa")
        if settings.preset == "custom":
            layout.prop(settings, "custom_graph")
            layout.operator("npr.create_default_graph")
        layout.operator("npr.reload_shaders")


class NPR_PT_material_settings(bpy.types.Panel):
    bl_label = "NPR Material Override"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"
    COMPAT_ENGINES = {"NPR_ENGINE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES and context.material is not None

    def draw(self, context):
        layout = self.layout
        npr_mat = context.material.npr_material
        layout.prop(npr_mat, "use_override")
        col = layout.column()
        col.enabled = npr_mat.use_override
        col.prop(npr_mat, "shadow_tint")
        col.prop(npr_mat, "rim_color")
        col.prop(npr_mat, "rim_threshold")
        col.prop(npr_mat, "rim_intensity")
        col.prop(npr_mat, "specular_threshold")
        col.prop(npr_mat, "specular_intensity")
        col.prop(npr_mat, "cel_bands")
        col.prop(npr_mat, "cel_smoothness")
        col.prop(npr_mat, "outline_color")


def _get_compatible_panels():
    from bl_ui import properties_render, properties_output, properties_view_layer, properties_material

    panels = []
    for mod in (properties_render, properties_output, properties_view_layer, properties_material):
        for name in dir(mod):
            cls = getattr(mod, name)
            if isinstance(cls, type) and issubclass(cls, bpy.types.Panel):
                if hasattr(cls, "COMPAT_ENGINES") and "CYCLES" in cls.COMPAT_ENGINES:
                    panels.append(cls)
    return panels


_CLASSES = (
    NPRSceneSettings,
    NPRMaterialSettings,
    NPR_OT_reload_shaders,
    NPR_OT_create_default_graph,
    NPRRenderEngine,
    NPR_PT_render_settings,
    NPR_PT_material_settings,
)


def register():
    nodes.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.npr_settings = bpy.props.PointerProperty(type=NPRSceneSettings)
    bpy.types.Material.npr_material = bpy.props.PointerProperty(type=NPRMaterialSettings)
    for panel in _get_compatible_panels():
        panel.COMPAT_ENGINES.add("NPR_ENGINE")
    if not bpy.app.timers.is_registered(_poll_custom_wgsl_timer):
        bpy.app.timers.register(_poll_custom_wgsl_timer, first_interval=0.15)
    atexit.register(shutdown_daemon)


def unregister():
    if bpy.app.timers.is_registered(_poll_custom_wgsl_timer):
        bpy.app.timers.unregister(_poll_custom_wgsl_timer)
    shutdown_daemon()
    for panel in _get_compatible_panels():
        panel.COMPAT_ENGINES.discard("NPR_ENGINE")
    if hasattr(bpy.types.Material, "npr_material"):
        del bpy.types.Material.npr_material
    if hasattr(bpy.types.Scene, "npr_settings"):
        del bpy.types.Scene.npr_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    nodes.unregister()
