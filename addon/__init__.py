"""CuteNPR — Blender 5.x Extension Entrypoint."""

from __future__ import annotations

import atexit
import bpy

from . import nodes
from .daemon import shutdown_daemon
from .engine import CuteNPRRenderEngine
from .nodes.wgsl_parser import scan_and_register_custom_nodes


def _on_npr_setting_changed(self, context):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _poll_custom_wgsl_timer() -> float | None:
    try:
        scene = bpy.context.scene
        if scene is not None and scene.render.engine == "CUTE_NPR":
            changed = scan_and_register_custom_nodes(force=False)
            if changed:
                _on_npr_setting_changed(None, bpy.context)
    except Exception:
        pass
    return 0.15


class CuteNPRSceneSettings(bpy.types.PropertyGroup):
    preset: bpy.props.EnumProperty(
        name="Style Preset",
        description="Plug-and-play stylized look preset",
        items=[
            ("anime", "Anime Cel", "Crisp cel shading with fine dark outlines"),
            ("ink", "Ink & Hatch", "High-contrast ink shadows with cross-hatching"),
            ("painterly", "Painterly", "Kuwahara brush strokes with warm paper finish"),
            ("halftone", "Halftone Manga", "Rotated comic screentone dots with bold ink outlines"),
            ("custom", "Custom Node Graph", "Evaluate a CuteNPR Render Graph node tree"),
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
        description="Custom CuteNPR Render Graph NodeTree",
        type=bpy.types.NodeTree,
        poll=lambda self, nt: nt.bl_idname == "CuteNPRRenderGraphTree",
        update=_on_npr_setting_changed,
    )


class CuteNPRMaterialSettings(bpy.types.PropertyGroup):
    use_override: bpy.props.BoolProperty(
        name="Override CuteNPR Shading",
        description="Override auto-translated Principled BSDF NPR shading parameters",
        default=False,
        update=_on_npr_setting_changed,
    )
    shadow_tint: bpy.props.FloatVectorProperty(
        name="Shadow Tint",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.44, 0.48, 0.64, 1.0),
        update=_on_npr_setting_changed,
    )
    rim_color: bpy.props.FloatVectorProperty(
        name="Rim Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(1.0, 0.96, 0.88, 1.0),
        update=_on_npr_setting_changed,
    )
    rim_threshold: bpy.props.FloatProperty(
        name="Rim Threshold", default=0.68, min=0.0, max=1.0, update=_on_npr_setting_changed
    )
    rim_intensity: bpy.props.FloatProperty(
        name="Rim Intensity", default=0.32, min=0.0, max=2.0, update=_on_npr_setting_changed
    )
    specular_threshold: bpy.props.FloatProperty(
        name="Spec Threshold", default=0.92, min=0.0, max=1.0, update=_on_npr_setting_changed
    )
    specular_intensity: bpy.props.FloatProperty(
        name="Spec Intensity", default=0.40, min=0.0, max=2.0, update=_on_npr_setting_changed
    )
    cel_bands: bpy.props.IntProperty(
        name="Cel Bands", default=2, min=1, max=8, update=_on_npr_setting_changed
    )
    cel_smoothness: bpy.props.FloatProperty(
        name="Cel Smoothness", default=0.03, min=0.0, max=0.5, update=_on_npr_setting_changed
    )
    outline_color: bpy.props.FloatVectorProperty(
        name="Outline Color",
        subtype="COLOR",
        size=4,
        min=0.0,
        max=1.0,
        default=(0.06, 0.05, 0.08, 1.0),
        update=_on_npr_setting_changed,
    )
    custom_wgsl_path: bpy.props.StringProperty(
        name="Custom WGSL", default="", update=_on_npr_setting_changed
    )


class CUTENPR_OT_reload_shaders(bpy.types.Operator):
    bl_idname = "cutenpr.reload_shaders"
    bl_label = "Reload WGSL Shaders"
    bl_description = "Rescan custom WGSL files and refresh auto-generated nodes"

    def execute(self, context):
        scan_and_register_custom_nodes(force=True)
        _on_npr_setting_changed(None, context)
        return {"FINISHED"}


class CUTENPR_OT_create_default_graph(bpy.types.Operator):
    bl_idname = "cutenpr.create_default_graph"
    bl_label = "Create Editable Graph From Preset"
    bl_description = "Create a CuteNPRRenderGraphTree initialized with a standard NPR pipeline"

    def execute(self, context):
        nt = bpy.data.node_groups.new("CuteNPR_Graph", "CuteNPRRenderGraphTree")
        sh = nt.nodes.new("CuteNPRShadowsNode")
        sh.location = (-500, 150)
        gb = nt.nodes.new("CuteNPRGBufferNode")
        gb.location = (-500, -100)
        lit = nt.nodes.new("CuteNPRLightingNode")
        lit.location = (-220, 100)
        ed = nt.nodes.new("CuteNPREdgeDetectNode")
        ed.location = (40, 100)
        fa = nt.nodes.new("CuteNPRForwardAlphaNode")
        fa.location = (280, 100)
        taa = nt.nodes.new("CuteNPRTaaNode")
        taa.location = (500, 100)
        out = nt.nodes.new("CuteNPROutputNode")
        out.location = (740, 100)

        nt.links.new(sh.outputs["Shadow Atlas"], lit.inputs["Shadow Atlas"])
        nt.links.new(lit.outputs["Lit Color"], ed.inputs["Color"])
        nt.links.new(ed.outputs["Color"], fa.inputs["Color"])
        nt.links.new(fa.outputs["Color"], taa.inputs["Color"])
        nt.links.new(taa.outputs["Color"], out.inputs["Combined"])
        nt.links.new(ed.outputs["Edge Mask"], out.inputs["CuteNPR_Edges"])
        nt.links.new(lit.outputs["Shadow Mask"], out.inputs["CuteNPR_ShadowMask"])

        context.scene.cutenpr_settings.custom_graph = nt
        context.scene.cutenpr_settings.preset = "custom"
        _on_npr_setting_changed(None, context)
        return {"FINISHED"}


class CUTENPR_PT_render_settings(bpy.types.Panel):
    bl_label = "CuteNPR"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"
    COMPAT_ENGINES = {"CUTE_NPR"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES

    def draw(self, context):
        layout = self.layout
        settings = context.scene.cutenpr_settings
        layout.prop(settings, "preset")
        layout.prop(settings, "use_taa")
        layout.prop(context.scene.render, "film_transparent", text="Transparent Film")
        if settings.preset == "custom":
            layout.prop(settings, "custom_graph")
            layout.operator("cutenpr.create_default_graph")
        layout.operator("cutenpr.reload_shaders")


class CUTENPR_PT_material_settings(bpy.types.Panel):
    bl_label = "CuteNPR Material Override"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"
    COMPAT_ENGINES = {"CUTE_NPR"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES and context.material is not None

    def draw(self, context):
        layout = self.layout
        npr_mat = context.material.cutenpr_material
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
    from bl_ui import (
        properties_data_light,
        properties_material,
        properties_output,
        properties_render,
        properties_view_layer,
        properties_world,
    )

    panels = []
    seen = set()
    for mod in (properties_render, properties_output, properties_view_layer, properties_material):
        for name in dir(mod):
            cls = getattr(mod, name)
            if isinstance(cls, type) and issubclass(cls, bpy.types.Panel):
                if hasattr(cls, "COMPAT_ENGINES") and "CYCLES" in cls.COMPAT_ENGINES:
                    if cls not in seen:
                        seen.add(cls)
                        panels.append(cls)

    extra = (
        (properties_world, "WORLD_PT_context_world"),
        (properties_world, "EEVEE_WORLD_PT_surface"),
        (properties_data_light, "DATA_PT_context_light"),
        (properties_data_light, "DATA_PT_EEVEE_light"),
        (properties_data_light, "DATA_PT_EEVEE_light_shadow"),
        (properties_data_light, "DATA_PT_spot"),
        (properties_material, "EEVEE_MATERIAL_PT_context_material"),
        (properties_material, "EEVEE_MATERIAL_PT_surface"),
        (properties_material, "EEVEE_MATERIAL_PT_settings"),
        (properties_material, "EEVEE_MATERIAL_PT_settings_surface"),
    )
    for mod, name in extra:
        cls = getattr(mod, name, None)
        if cls is not None and hasattr(cls, "COMPAT_ENGINES") and cls not in seen:
            seen.add(cls)
            panels.append(cls)
    return panels


_CLASSES = (
    CuteNPRSceneSettings,
    CuteNPRMaterialSettings,
    CUTENPR_OT_reload_shaders,
    CUTENPR_OT_create_default_graph,
    CuteNPRRenderEngine,
    CUTENPR_PT_render_settings,
    CUTENPR_PT_material_settings,
)


def register():
    nodes.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cutenpr_settings = bpy.props.PointerProperty(type=CuteNPRSceneSettings)
    bpy.types.Material.cutenpr_material = bpy.props.PointerProperty(type=CuteNPRMaterialSettings)
    for panel in _get_compatible_panels():
        panel.COMPAT_ENGINES.add("CUTE_NPR")
    if not bpy.app.timers.is_registered(_poll_custom_wgsl_timer):
        bpy.app.timers.register(_poll_custom_wgsl_timer, first_interval=0.15)
    atexit.unregister(shutdown_daemon)
    atexit.register(shutdown_daemon)


def unregister():
    if bpy.app.timers.is_registered(_poll_custom_wgsl_timer):
        bpy.app.timers.unregister(_poll_custom_wgsl_timer)
    atexit.unregister(shutdown_daemon)
    shutdown_daemon()
    for panel in _get_compatible_panels():
        panel.COMPAT_ENGINES.discard("CUTE_NPR")
    if hasattr(bpy.types.Material, "cutenpr_material"):
        del bpy.types.Material.cutenpr_material
    if hasattr(bpy.types.Scene, "cutenpr_settings"):
        del bpy.types.Scene.cutenpr_settings
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    nodes.unregister()
