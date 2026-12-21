"""Scene synchronization, evaluated depsgraph extraction, and Principled BSDF extractor."""

from __future__ import annotations

import hashlib
import zlib
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

from .daemon import CuteNPRDaemonClient


def _mat4_col_major(mat) -> list[float]:
    """Convert Blender row-major Matrix to column-major 16-float list."""
    return np.array(mat, dtype=np.float32).T.ravel().tolist()


def _fast_hash64(data: bytes) -> int:
    h1 = zlib.crc32(data) & 0xFFFFFFFF
    h2 = zlib.adler32(data) & 0xFFFFFFFF
    return (h1 << 32) | h2


class SceneSynchronizer:
    """Packs depsgraph deltas and auto-translates Blender materials for the sidecar."""

    def __init__(self) -> None:
        self._mesh_hashes: dict[int, int] = {}
        self._texture_hashes: dict[int, int] = {}
        self._material_hashes: dict[int, bytes] = {}
        self._last_lights_hash: bytes = b""
        self._last_instances_hash: bytes = b""
        self._synced_generation: int = -1

    def clear_caches(self) -> None:
        self._mesh_hashes.clear()
        self._texture_hashes.clear()
        self._material_hashes.clear()
        self._last_lights_hash = b""
        self._last_instances_hash = b""

    def sync(
        self,
        daemon: CuteNPRDaemonClient,
        depsgraph,
        width: int,
        height: int,
        region_3d=None,
        space_data=None,
        jitter_xy: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if (
            daemon.needs_full_sync
            or self._synced_generation != daemon.generation
            or daemon.last_sync_owner != id(self)
        ):
            self.clear_caches()
            self._synced_generation = daemon.generation
            daemon.last_sync_owner = id(self)
            daemon.needs_full_sync = False

        self._sync_camera(
            daemon, depsgraph, width, height, region_3d, space_data, jitter_xy
        )
        self._sync_lights(daemon, depsgraph)
        self._sync_objects_and_materials(daemon, depsgraph)

    def _extract_world_bg(self, scene) -> list[float]:
        rgb = [0.22, 0.28, 0.38]
        world = getattr(scene, "world", None)
        if world is not None:
            nt = getattr(world, "node_tree", None)
            found = False
            if nt is not None:
                for node in nt.nodes:
                    if node.type == "OUTPUT_WORLD":
                        bg_sock = node.inputs.get("Surface")
                        if bg_sock is not None and bg_sock.is_linked:
                            src = bg_sock.links[0].from_node
                            if src.type == "BACKGROUND":
                                col_inp = src.inputs.get("Color")
                                str_inp = src.inputs.get("Strength")
                                strength = float(str_inp.default_value) if str_inp is not None else 1.0
                                if col_inp is not None:
                                    if not col_inp.is_linked:
                                        c = col_inp.default_value
                                        rgb = [
                                            float(c[0]) * strength,
                                            float(c[1]) * strength,
                                            float(c[2]) * strength,
                                        ]
                                        found = True
                                        break
                                    traced, _ = self._trace_color_input(col_inp)
                                    if traced is not None:
                                        rgb = [
                                            float(traced[0]) * strength,
                                            float(traced[1]) * strength,
                                            float(traced[2]) * strength,
                                        ]
                                        found = True
                                        break
            if not found:
                wc = getattr(world, "color", None)
                if wc is not None:
                    rgb = [float(wc[0]), float(wc[1]), float(wc[2])]

        alpha = 0.0 if getattr(scene.render, "film_transparent", False) else 1.0
        return [rgb[0], rgb[1], rgb[2], alpha]

    def _sync_camera(
        self,
        daemon: CuteNPRDaemonClient,
        depsgraph,
        width: int,
        height: int,
        region_3d,
        space_data,
        jitter_xy: tuple[float, float],
    ) -> None:
        scene = depsgraph.scene
        if region_3d is not None:
            view_mat = region_3d.view_matrix
            proj_mat = region_3d.window_matrix
            is_ortho = region_3d.view_perspective == "ORTHO"
            near = float(getattr(space_data, "clip_start", 0.05))
            far = float(getattr(space_data, "clip_end", 1000.0))
            if scene.camera and region_3d.view_perspective == "CAMERA":
                cam_data = scene.camera.data
                near = float(cam_data.clip_start)
                far = float(cam_data.clip_end)
                is_ortho = cam_data.type == "ORTHO"
        elif scene.camera is not None:
            from mathutils import Matrix

            cam_obj = scene.camera.evaluated_get(depsgraph)
            cam_data = cam_obj.data
            loc, rot, _ = cam_obj.matrix_world.decompose()
            view_mat = Matrix.LocRotScale(loc, rot, Vector((1.0, 1.0, 1.0))).inverted()
            proj_mat = cam_obj.calc_matrix_camera(
                depsgraph,
                x=width,
                y=height,
                scale_x=scene.render.pixel_aspect_x,
                scale_y=scene.render.pixel_aspect_y,
            )
            near = float(cam_data.clip_start)
            far = float(cam_data.clip_end)
            is_ortho = cam_data.type == "ORTHO"
        else:
            from mathutils import Matrix

            view_mat = Matrix.Translation((0.0, 0.0, -5.0))
            proj_mat = Matrix.Identity(4)
            near, far, is_ortho = 0.1, 100.0, False

        daemon.request(
            {
                "type": "UpdateCamera",
                "view_mat4": _mat4_col_major(view_mat),
                "proj_mat4": _mat4_col_major(proj_mat),
                "near": near,
                "far": far,
                "is_ortho": bool(is_ortho),
                "jitter_xy": [float(jitter_xy[0]), float(jitter_xy[1])],
                "world_bg": self._extract_world_bg(scene),
            }
        )

    def _sync_lights(self, daemon: CuteNPRDaemonClient, depsgraph) -> None:
        lights_payload: list[dict[str, Any]] = []
        for inst in depsgraph.object_instances:
            obj = inst.object
            if obj.type != "LIGHT":
                continue
            if not getattr(inst, "show_self", True):
                continue
            ld = obj.data
            ltype = ld.type
            kind = {
                "SUN": "sun",
                "POINT": "point",
                "SPOT": "spot",
                "AREA": "area",
            }.get(ltype, "point")

            mw = inst.matrix_world
            pos = mw.translation
            raw_fwd = mw.to_3x3() @ Vector((0.0, 0.0, -1.0))
            fwd = raw_fwd.normalized() if raw_fwd.length > 1e-6 else Vector((0.0, 0.0, -1.0))
            lg_obj = getattr(obj, "lightgroup", "")
            lg_name = lg_obj.name if hasattr(lg_obj, "name") else str(lg_obj or "")
            cast_shadow = bool(getattr(ld, "use_shadow", True))

            lights_payload.append(
                {
                    "id": int(obj.as_pointer()) & 0x7FFFFFFFFFFFFFFF,
                    "kind": kind,
                    "position": [float(pos.x), float(pos.y), float(pos.z)],
                    "direction": [float(fwd.x), float(fwd.y), float(fwd.z)],
                    "color": [float(ld.color[0]), float(ld.color[1]), float(ld.color[2])],
                    "intensity": float(ld.energy),
                    "spot_size": float(getattr(ld, "spot_size", 0.785398)),
                    "spot_blend": float(getattr(ld, "spot_blend", 0.15)),
                    "light_group": lg_name,
                    "cast_shadow": cast_shadow,
                }
            )

        digest = hashlib.blake2b(repr(lights_payload).encode("utf-8"), digest_size=16).digest()
        if digest != self._last_lights_hash:
            daemon.request({"type": "UpdateLights", "lights": lights_payload})
            self._last_lights_hash = digest

    def _sync_objects_and_materials(self, daemon: CuteNPRDaemonClient, depsgraph) -> None:
        instances_payload: list[dict[str, Any]] = []
        seen_materials: set[int] = set()
        seen_meshes: set[int] = set()

        for inst_idx, inst in enumerate(depsgraph.object_instances):
            obj = inst.object
            if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META"}:
                continue
            if not getattr(inst, "show_self", True):
                continue
            if getattr(obj, "display_type", "TEXTURED") in {"BOUNDS", "WIRE"}:
                continue

            obj_eval = obj.evaluated_get(depsgraph)
            mesh = None
            try:
                try:
                    mesh = obj_eval.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
                except RuntimeError:
                    mesh = None
                if mesh is None or len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
                    continue
                mesh.calc_loop_triangles()
                n_tris = len(mesh.loop_triangles)
                if n_tris == 0:
                    continue

                n_verts = len(mesh.vertices)
                n_loops = len(mesh.loops)

                tri_loops = np.empty(n_tris * 3, dtype=np.int32)
                mesh.loop_triangles.foreach_get("loops", tri_loops)

                tri_mat_idx = np.empty(n_tris, dtype=np.int32)
                mesh.loop_triangles.foreach_get("material_index", tri_mat_idx)

                loop_verts = np.empty(n_loops, dtype=np.int32)
                mesh.loops.foreach_get("vertex_index", loop_verts)

                vert_co = np.empty(n_verts * 3, dtype=np.float32)
                mesh.vertices.foreach_get("co", vert_co)
                vert_co = vert_co.reshape(n_verts, 3)

                corner_normals = np.empty(n_loops * 3, dtype=np.float32)
                mesh.corner_normals.foreach_get("vector", corner_normals)
                corner_normals = corner_normals.reshape(n_loops, 3)

                uv_layer = mesh.uv_layers.active
                if uv_layer is not None and len(uv_layer.uv) == n_loops:
                    uv_data = np.empty(n_loops * 2, dtype=np.float32)
                    uv_layer.uv.foreach_get("vector", uv_data)
                    uv_data = uv_data.reshape(n_loops, 2)
                else:
                    uv_data = np.zeros((n_loops, 2), dtype=np.float32)

                base_ptr = (
                    obj_eval.data.as_pointer()
                    if (obj.type == "MESH" and obj_eval.data is not None)
                    else obj_eval.as_pointer()
                )
                unique_mats = np.unique(tri_mat_idx)
                tri_loops_2d = tri_loops.reshape(n_tris, 3)
                mw_col = _mat4_col_major(inst.matrix_world)

                is_inst = bool(getattr(inst, "is_instance", False))
                if is_inst:
                    pid = tuple(getattr(inst, "persistent_id", ()))
                    if pid:
                        inst_key = hash(pid) & 0x7FFFFFFFFFFFFFFF
                    else:
                        inst_key = int(getattr(inst, "random_id", 0) or ((inst_idx + 1) * 2654435761))
                    base_obj_id = ((obj.as_pointer() ^ inst_key) & 0xFFFFFFFF) or 1
                else:
                    base_obj_id = (obj.as_pointer() & 0xFFFFFFFF) or 1

                for m_idx in unique_mats:
                    m_idx_int = int(m_idx)
                    sub_mesh_id = (
                        (base_ptr ^ ((m_idx_int + 1) * 0x9E3779B97F4A7C15))
                        & 0x7FFFFFFFFFFFFFFF
                    )

                    mat = None
                    if 0 <= m_idx_int < len(mesh.materials):
                        mat = mesh.materials[m_idx_int]
                    if mat is None and 0 <= m_idx_int < len(obj.material_slots):
                        mat = obj.material_slots[m_idx_int].material
                    mat_id = (
                        (mat.as_pointer() & 0x7FFFFFFFFFFFFFFF) if mat is not None else 0
                    )
                    if mat_id not in seen_materials:
                        seen_materials.add(mat_id)
                        self._sync_material(daemon, mat, mat_id)

                    if sub_mesh_id not in seen_meshes:
                        seen_meshes.add(sub_mesh_id)
                        mask = tri_mat_idx == m_idx_int
                        sub_loops = tri_loops_2d[mask].ravel()

                        pos_arr = np.ascontiguousarray(vert_co[loop_verts[sub_loops]], dtype="<f4")
                        norm_arr = np.ascontiguousarray(corner_normals[sub_loops], dtype="<f4")
                        uv_arr = np.ascontiguousarray(uv_data[sub_loops], dtype="<f4")
                        idx_arr = np.arange(len(sub_loops), dtype="<u4")

                        pos_bytes = pos_arr.tobytes()
                        norm_bytes = norm_arr.tobytes()
                        uv_bytes = uv_arr.tobytes()
                        geo_hash = (
                            _fast_hash64(pos_bytes)
                            ^ (_fast_hash64(norm_bytes) << 1)
                            ^ _fast_hash64(uv_bytes)
                        ) & 0x7FFFFFFFFFFFFFFF

                        if self._mesh_hashes.get(sub_mesh_id) != geo_hash:
                            daemon.request(
                                {
                                    "type": "UpdateMesh",
                                    "mesh_id": sub_mesh_id,
                                    "geometry_hash": geo_hash,
                                    "positions_f32": pos_bytes,
                                    "normals_f32": norm_bytes,
                                    "uvs_f32": uv_bytes,
                                    "indices_u32": idx_arr.tobytes(),
                                }
                            )
                            self._mesh_hashes[sub_mesh_id] = geo_hash

                    instances_payload.append(
                        {
                            "obj_id": int(base_obj_id),
                            "mesh_id": sub_mesh_id,
                            "material_id": mat_id,
                            "transform_mat4": mw_col,
                        }
                    )
            finally:
                if mesh is not None:
                    obj_eval.to_mesh_clear()

        inst_digest = hashlib.blake2b(
            repr(instances_payload).encode("utf-8"), digest_size=16
        ).digest()
        if inst_digest != self._last_instances_hash:
            daemon.request({"type": "UpdateInstances", "instances": instances_payload})
            self._last_instances_hash = inst_digest

    def _sync_material(self, daemon: CuteNPRDaemonClient, mat, mat_id: int) -> None:
        extracted = self._extract_principled_material(mat)
        tex_id = None
        img = extracted.pop("image", None)
        if img is not None:
            tex_id = self._sync_image_texture(daemon, img, is_srgb=True, channel=None)

        norm_img = extracted.pop("normal_image", None)
        norm_strength = float(extracted.pop("normal_strength", 1.0))
        norm_tex_id = (
            self._sync_image_texture(daemon, norm_img, is_srgb=False, channel=None)
            if norm_img is not None
            else None
        )

        rough_img = extracted.pop("roughness_image", None)
        rough_ch = extracted.pop("roughness_channel", None)
        rough_tex_id = (
            self._sync_image_texture(daemon, rough_img, is_srgb=False, channel=rough_ch)
            if rough_img is not None
            else None
        )

        metal_img = extracted.pop("metallic_image", None)
        metal_ch = extracted.pop("metallic_channel", None)
        metal_tex_id = (
            self._sync_image_texture(daemon, metal_img, is_srgb=False, channel=metal_ch)
            if metal_img is not None
            else None
        )

        payload = {
            "type": "UpdateMaterial",
            "material_id": mat_id,
            "texture_id": tex_id,
            "normal_texture_id": norm_tex_id,
            "normal_strength": norm_strength,
            "roughness_texture_id": rough_tex_id,
            "metallic_texture_id": metal_tex_id,
            **extracted,
        }
        digest = hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=16).digest()
        if self._material_hashes.get(mat_id) != digest:
            daemon.request(payload)
            self._material_hashes[mat_id] = digest

    def _sync_image_texture(
        self,
        daemon: CuteNPRDaemonClient,
        image,
        is_srgb: bool = True,
        channel: int | None = None,
    ) -> int | None:
        if not getattr(image, "has_data", True):
            try:
                image.update()
            except Exception:
                return None
        w, h = int(image.size[0]), int(image.size[1])
        if w <= 0 or h <= 0:
            return None
        base_id = int(image.as_pointer()) & 0x7FFFFFFFFFFFFFFF
        if is_srgb and channel is None:
            tex_id = base_id
        else:
            ch_salt = 0 if channel is None else ((channel + 1) * 0x9E3779B97F4A7C15)
            sr_salt = 0 if is_srgb else 0x517CC1B727220A95
            tex_id = (base_id ^ sr_salt ^ ch_salt) & 0x7FFFFFFFFFFFFFFF
        channels = int(getattr(image, "channels", 4) or 4)
        n_expected = w * h * channels
        n_actual = len(image.pixels)
        if n_actual == 0 or (n_actual != n_expected and n_actual != w * h * 4):
            return None
        pixels = np.empty(n_actual, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        if n_actual == w * h * 4:
            arr = pixels.reshape(h, w, 4)
        elif channels == 3:
            rgb = pixels.reshape(h, w, 3)
            arr = np.concatenate([rgb, np.ones((h, w, 1), dtype=np.float32)], axis=2)
        elif channels == 1:
            g = pixels.reshape(h, w, 1)
            arr = np.concatenate([g, g, g, np.ones((h, w, 1), dtype=np.float32)], axis=2)
        else:
            return None

        if channel is not None and 0 <= channel < 4:
            ch = arr[..., channel : channel + 1]
            arr = np.concatenate([ch, ch, ch, np.ones((h, w, 1), dtype=np.float32)], axis=2)

        # Blender Image.pixels is bottom-up; flip vertically to standard top-down GPU texture.
        rgba_u8 = np.clip(np.flipud(arr) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        raw_bytes = np.ascontiguousarray(rgba_u8).tobytes()
        tex_hash = _fast_hash64(raw_bytes) ^ ((w << 16) | h) ^ (0 if is_srgb else 1)
        if self._texture_hashes.get(tex_id) != tex_hash:
            daemon.request(
                {
                    "type": "UpdateTexture",
                    "texture_id": tex_id,
                    "hash": tex_hash,
                    "width": w,
                    "height": h,
                    "rgba8": raw_bytes,
                    "is_srgb": bool(is_srgb),
                }
            )
            self._texture_hashes[tex_id] = tex_hash
        return tex_id

    def _extract_principled_material(self, mat) -> dict[str, Any]:
        """Auto-translate standard Blender Principled/Diffuse/Emission/Mix Shader trees."""
        base_color = [0.8, 0.8, 0.8, 1.0]
        emission_color = [0.0, 0.0, 0.0]
        emission_strength = 0.0
        roughness = 0.5
        metallic = 0.0
        alpha = 1.0
        alpha_mode = "opaque"
        alpha_clip_threshold = 0.5
        image = None
        normal_image = None
        normal_strength = 1.0
        roughness_image = None
        roughness_channel = None
        metallic_image = None
        metallic_channel = None

        if mat is not None:
            dc = getattr(mat, "diffuse_color", (0.8, 0.8, 0.8, 1.0))
            base_color = [float(dc[0]), float(dc[1]), float(dc[2]), float(dc[3])]
            alpha = float(dc[3])

            nt = getattr(mat, "node_tree", None)
            if nt is not None:
                shader_node, has_transparent_mix, mix_alpha_img = self._find_primary_shader_node(nt)
                if has_transparent_mix:
                    alpha_mode = "clip"
                    if mix_alpha_img is not None:
                        image = mix_alpha_img
                if shader_node is not None:
                    stype = shader_node.type
                    if stype == "BSDF_PRINCIPLED":
                        bc_inp = shader_node.inputs.get("Base Color")
                        if bc_inp is not None:
                            col, img = self._trace_color_input(bc_inp)
                            if col is not None:
                                base_color = col
                            if img is not None:
                                image = img
                        r_inp = shader_node.inputs.get("Roughness")
                        if r_inp is not None:
                            roughness = float(r_inp.default_value)
                            if r_inp.is_linked:
                                roughness_image, roughness_channel = self._trace_scalar_texture_input(r_inp)
                        m_inp = shader_node.inputs.get("Metallic")
                        if m_inp is not None:
                            metallic = float(m_inp.default_value)
                            if m_inp.is_linked:
                                metallic_image, metallic_channel = self._trace_scalar_texture_input(m_inp)
                        n_inp = shader_node.inputs.get("Normal")
                        if n_inp is not None and n_inp.is_linked:
                            normal_image, normal_strength = self._trace_normal_input(n_inp)
                        a_inp = shader_node.inputs.get("Alpha")
                        if a_inp is not None:
                            alpha = float(a_inp.default_value)
                            if a_inp.is_linked:
                                _, a_img = self._trace_color_input(a_inp)
                                if a_img is not None and image is None:
                                    image = a_img
                                alpha_mode = "clip"
                        ec_inp = shader_node.inputs.get("Emission Color")
                        if ec_inp is not None:
                            ecol, _ = self._trace_color_input(ec_inp)
                            if ecol is not None:
                                emission_color = ecol[:3]
                        es_inp = shader_node.inputs.get("Emission Strength")
                        if es_inp is not None:
                            emission_strength = float(es_inp.default_value)
                    elif stype == "BSDF_DIFFUSE":
                        c_inp = shader_node.inputs.get("Color")
                        if c_inp is not None:
                            col, img = self._trace_color_input(c_inp)
                            if col is not None:
                                base_color = col
                            if img is not None:
                                image = img
                        r_inp = shader_node.inputs.get("Roughness")
                        if r_inp is not None:
                            roughness = float(r_inp.default_value)
                    elif stype == "EMISSION":
                        c_inp = shader_node.inputs.get("Color")
                        if c_inp is not None:
                            col, img = self._trace_color_input(c_inp)
                            if col is not None:
                                emission_color = col[:3]
                                base_color = col
                            if img is not None:
                                image = img
                        s_inp = shader_node.inputs.get("Strength")
                        if s_inp is not None:
                            emission_strength = float(s_inp.default_value)

            surface_method = getattr(mat, "surface_render_method", None)
            blend_method = getattr(mat, "blend_method", None)
            if alpha < 0.995:
                if surface_method == "BLENDED" or blend_method == "BLEND":
                    alpha_mode = "blend"
                elif alpha_mode == "opaque":
                    alpha_mode = "blend"
            elif surface_method == "BLENDED" or blend_method == "BLEND":
                alpha_mode = "blend"
            elif blend_method == "CLIP":
                alpha_mode = "clip"
                alpha_clip_threshold = float(getattr(mat, "alpha_threshold", 0.5))

        # Optional per-material CuteNPR overrides
        npr_mat = getattr(mat, "cutenpr_material", None) if mat is not None else None
        ramp_params = {
            "shadow_tint": [0.44, 0.48, 0.64, 1.0],
            "rim_color": [1.0, 0.96, 0.88, 1.0],
            "rim_threshold": 0.68,
            "rim_intensity": 0.32,
            "specular_threshold": 0.92,
            "specular_intensity": 0.40,
            "cel_bands": 2,
            "cel_smoothness": 0.03,
            "outline_color": [0.06, 0.05, 0.08, 1.0],
            "use_override": False,
        }
        custom_wgsl_path = None
        if npr_mat is not None and getattr(npr_mat, "use_override", False):
            ramp_params = {
                "shadow_tint": list(npr_mat.shadow_tint),
                "rim_color": list(npr_mat.rim_color),
                "rim_threshold": float(npr_mat.rim_threshold),
                "rim_intensity": float(npr_mat.rim_intensity),
                "specular_threshold": float(npr_mat.specular_threshold),
                "specular_intensity": float(npr_mat.specular_intensity),
                "cel_bands": int(npr_mat.cel_bands),
                "cel_smoothness": float(npr_mat.cel_smoothness),
                "outline_color": list(npr_mat.outline_color),
                "use_override": True,
            }
            if npr_mat.custom_wgsl_path:
                custom_wgsl_path = npr_mat.custom_wgsl_path

        return {
            "base_color": base_color,
            "emission_color": emission_color,
            "emission_strength": emission_strength,
            "roughness": roughness,
            "metallic": metallic,
            "alpha": alpha,
            "alpha_mode": alpha_mode,
            "alpha_clip_threshold": alpha_clip_threshold,
            "ramp_params": ramp_params,
            "custom_wgsl_path": custom_wgsl_path,
            "image": image,
            "normal_image": normal_image,
            "normal_strength": normal_strength,
            "roughness_image": roughness_image,
            "roughness_channel": roughness_channel,
            "metallic_image": metallic_image,
            "metallic_channel": metallic_channel,
        }

    def _find_primary_shader_node(self, node_tree) -> tuple[Any, bool, Any]:
        out_node = None
        for n in node_tree.nodes:
            if n.type == "OUTPUT_MATERIAL":
                if getattr(n, "is_active_output", False):
                    out_node = n
                    break
                if out_node is None:
                    out_node = n
        if out_node is None:
            return None, False, None
        surf = out_node.inputs.get("Surface")
        if surf is None or not surf.is_linked:
            return None, False, None
        return self._unwrap_mix_shader(surf.links[0].from_node, depth=0)

    def _unwrap_mix_shader(self, node, depth: int) -> tuple[Any, bool, Any]:
        if node is None or depth > 6:
            return None, False, None
        if node.type == "MIX_SHADER":
            in1 = node.inputs[1].links[0].from_node if node.inputs[1].is_linked else None
            in2 = node.inputs[2].links[0].from_node if node.inputs[2].is_linked else None
            t1 = in1.type if in1 is not None else None
            t2 = in2.type if in2 is not None else None
            fac_inp = node.inputs[0]
            fac_img = None
            if fac_inp.is_linked:
                _, fac_img = self._trace_color_input(fac_inp, depth + 1)
            if t1 == "BSDF_TRANSPARENT" and in2 is not None:
                res, _, sub_img = self._unwrap_mix_shader(in2, depth + 1)
                return res, True, (sub_img if sub_img is not None else fac_img)
            if t2 == "BSDF_TRANSPARENT" and in1 is not None:
                res, _, sub_img = self._unwrap_mix_shader(in1, depth + 1)
                return res, True, (sub_img if sub_img is not None else fac_img)
            fac = float(fac_inp.default_value) if not fac_inp.is_linked else 0.5
            primary = in2 if fac >= 0.5 else in1
            fallback = in1 if fac >= 0.5 else in2
            if primary is not None:
                return self._unwrap_mix_shader(primary, depth + 1)
            if fallback is not None:
                return self._unwrap_mix_shader(fallback, depth + 1)
            return None, False, None
        return node, False, None

    def _trace_scalar_texture_input(self, socket, depth: int = 0) -> tuple[Any, int | None]:
        if socket is None or not socket.is_linked or depth > 6:
            return None, None
        link = socket.links[0]
        node = link.from_node
        if node.type == "TEX_IMAGE":
            return getattr(node, "image", None), 0
        if node.type in {"SEPARATE_COLOR", "SEPRGB", "SEPXYZ"}:
            out_name = link.from_socket.name.lower()
            ch_map = {"red": 0, "r": 0, "x": 0, "green": 1, "g": 1, "y": 1, "blue": 2, "b": 2, "z": 2}
            ch = ch_map.get(out_name, 0)
            for inp in node.inputs:
                if inp.is_linked:
                    img, _ = self._trace_scalar_texture_input(inp, depth + 1)
                    if img is not None:
                        return img, ch
            return None, None
        if node.type in {"INVERT", "MAP_RANGE", "VALTORGB", "MATH", "GAMMA", "CLAMP"}:
            for inp in node.inputs:
                if inp.is_linked:
                    img, ch = self._trace_scalar_texture_input(inp, depth + 1)
                    if img is not None:
                        return img, ch
        return None, None

    def _trace_normal_input(self, socket, depth: int = 0) -> tuple[Any, float]:
        if socket is None or not socket.is_linked or depth > 6:
            return None, 1.0
        node = socket.links[0].from_node
        if node.type == "NORMAL_MAP":
            s_inp = node.inputs.get("Strength")
            strength = float(s_inp.default_value) if s_inp is not None else 1.0
            c_inp = node.inputs.get("Color")
            if c_inp is not None and c_inp.is_linked:
                _, img = self._trace_color_input(c_inp, depth + 1)
                return img, strength
            return None, strength
        if node.type == "TEX_IMAGE":
            return getattr(node, "image", None), 1.0
        return None, 1.0

    def _trace_color_input(self, socket, depth: int = 0) -> tuple[list[float] | None, Any]:
        if socket is None:
            return None, None
        if not socket.is_linked:
            val = getattr(socket, "default_value", None)
            if val is not None:
                try:
                    c = list(val)
                    if len(c) == 4:
                        return [float(c[0]), float(c[1]), float(c[2]), float(c[3])], None
                    if len(c) == 3:
                        return [float(c[0]), float(c[1]), float(c[2]), 1.0], None
                except TypeError:
                    pass
            return None, None

        if depth > 6:
            return None, None
        node = socket.links[0].from_node
        if node.type == "TEX_IMAGE":
            return [1.0, 1.0, 1.0, 1.0], getattr(node, "image", None)
        if node.type == "RGB":
            out_col = node.outputs[0].default_value
            return [float(out_col[0]), float(out_col[1]), float(out_col[2]), float(out_col[3])], None
        if node.type in {"MIX", "MIX_RGB"}:
            # Blender 4+/5.x Mix node shares names 'A'/'B' across disabled VALUE/VECTOR/RGBA sockets;
            # filter explicitly to enabled RGBA inputs!
            rgba_inputs = [inp for inp in node.inputs if inp.type == "RGBA" and inp.enabled]
            if not rgba_inputs:
                rgba_inputs = [inp for inp in node.inputs if inp.name in {"Color1", "Color2"}]
            if len(rgba_inputs) >= 2:
                fac_inp = next(
                    (
                        inp
                        for inp in node.inputs
                        if inp.name in {"Factor", "Fac"} and inp.enabled and inp.type == "VALUE"
                    ),
                    None,
                )
                fac = float(fac_inp.default_value) if (fac_inp is not None and not fac_inp.is_linked) else 0.5
                c_a, img_a = self._trace_color_input(rgba_inputs[0], depth + 1)
                c_b, img_b = self._trace_color_input(rgba_inputs[1], depth + 1)
                if img_a is not None or img_b is not None:
                    return (c_a or c_b), (img_a if img_a is not None else img_b)
                if c_a is not None and c_b is not None:
                    mixed = [c_a[i] * (1.0 - fac) + c_b[i] * fac for i in range(4)]
                    return mixed, None
                if c_a is not None or c_b is not None:
                    return (c_a or c_b), None
        for inp in node.inputs:
            if inp.enabled and inp.type in {"RGBA", "VECTOR", "VALUE"} and inp.is_linked:
                col, img = self._trace_color_input(inp, depth + 1)
                if img is not None or col is not None:
                    return col, img
        return None, None
