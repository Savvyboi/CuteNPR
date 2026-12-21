pub mod camera;

use std::collections::HashMap;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use wgpu::util::DeviceExt;

use crate::ipc::{AlphaMode, InstanceData, LightData, LightKind, RampParams};
use camera::CameraState;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl MeshVertex {
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 12,
                shader_location: 1,
                format: wgpu::VertexFormat::Float32x3,
            },
            wgpu::VertexAttribute {
                offset: 24,
                shader_location: 2,
                format: wgpu::VertexFormat::Float32x2,
            },
        ],
    };
}

pub struct GpuMesh {
    pub geometry_hash: u64,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_count: u32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

pub struct GpuTexture {
    pub hash: u64,
    pub is_srgb: bool,
    #[allow(dead_code)]
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MaterialGpu {
    pub base_color: [f32; 4],
    pub emission_color_strength: [f32; 4],
    pub shadow_tint: [f32; 4],
    pub rim_color: [f32; 4],
    pub outline_color: [f32; 4],
    /// roughness, metallic, alpha, alpha_clip_threshold
    pub surface_params: [f32; 4],
    /// rim_threshold, rim_intensity, specular_threshold, specular_intensity
    pub npr_params: [f32; 4],
    /// cel_bands (f32), cel_smoothness, alpha_mode (0=opaque,1=clip,2=blend), has_texture (0/1)
    pub flags: [f32; 4],
    /// use_override (0/1), reserved...
    pub override_flags: [f32; 4],
}

impl Default for MaterialGpu {
    fn default() -> Self {
        let ramp = RampParams::default();
        Self {
            base_color: [0.8, 0.8, 0.8, 1.0],
            emission_color_strength: [0.0, 0.0, 0.0, 0.0],
            shadow_tint: ramp.shadow_tint,
            rim_color: ramp.rim_color,
            outline_color: ramp.outline_color,
            surface_params: [0.5, 0.0, 1.0, 0.5],
            npr_params: [
                ramp.rim_threshold,
                ramp.rim_intensity,
                ramp.specular_threshold,
                ramp.specular_intensity,
            ],
            flags: [ramp.cel_bands as f32, ramp.cel_smoothness, 0.0, 0.0],
            override_flags: [0.0; 4],
        }
    }
}

pub struct MaterialEntry {
    pub gpu: MaterialGpu,
    pub alpha_mode: AlphaMode,
    pub texture_id: Option<u64>,
    pub normal_texture_id: Option<u64>,
    pub roughness_texture_id: Option<u64>,
    pub metallic_texture_id: Option<u64>,
    #[allow(dead_code)]
    pub custom_wgsl_path: Option<String>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct InstanceUniform {
    pub model: [[f32; 4]; 4],
    pub prev_model: [[f32; 4]; 4],
    pub normal_mat: [[f32; 4]; 4],
    pub ids: [u32; 4], // obj_id, mat_slot, mat_id_low, alpha_mode
}

pub struct SceneInstance {
    pub obj_id: u64,
    pub mesh_id: u64,
    pub material_id: u64,
    pub model: Mat4,
    pub prev_model: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LightGpu {
    pub position_kind: [f32; 4], // xyz, kind (0=sun, 1=point, 2=spot, 3=area)
    pub direction_intensity: [f32; 4],
    pub color_spot_size: [f32; 4],
    /// spot_blend, cast_shadow (0/1), shadow_tile_idx (-1 if none), group_hash_f32
    pub extra: [f32; 4],
    pub light_view_proj: [[f32; 4]; 4],
}

pub struct SceneState {
    pub meshes: HashMap<u64, GpuMesh>,
    pub textures: HashMap<u64, GpuTexture>,
    pub materials: HashMap<u64, MaterialEntry>,
    pub material_slot_map: HashMap<u64, u32>,
    pub material_gpu_list: Vec<MaterialGpu>,
    pub instances: Vec<SceneInstance>,
    pub prev_transforms: HashMap<u64, Mat4>,
    pub lights: Vec<LightData>,
    pub light_gpu_list: Vec<LightGpu>,
    pub camera: CameraState,
    pub default_white_tex: GpuTexture,
    pub default_linear_white_tex: GpuTexture,
    pub default_flat_normal_tex: GpuTexture,
    pub default_sampler: wgpu::Sampler,
    pub camera_buffer: wgpu::Buffer,
    pub material_buffer: wgpu::Buffer,
    pub light_buffer: wgpu::Buffer,
    pub scene_bounds_min: [f32; 3],
    pub scene_bounds_max: [f32; 3],
    pub materials_dirty: bool,
    pub lights_dirty: bool,
}

impl SceneState {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let make_1x1 = |label: &str, format: wgpu::TextureFormat, rgba: [u8; 4], is_srgb: bool| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            GpuTexture {
                hash: 0,
                is_srgb,
                texture: tex,
                view,
            }
        };
        let default_white_tex = make_1x1(
            "default_white_tex",
            wgpu::TextureFormat::Rgba8UnormSrgb,
            [255, 255, 255, 255],
            true,
        );
        let default_linear_white_tex = make_1x1(
            "default_linear_white_tex",
            wgpu::TextureFormat::Rgba8Unorm,
            [255, 255, 255, 255],
            false,
        );
        let default_flat_normal_tex = make_1x1(
            "default_flat_normal_tex",
            wgpu::TextureFormat::Rgba8Unorm,
            [128, 128, 255, 255],
            false,
        );

        let default_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("default_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let camera = CameraState::default();
        let cam_uniform = camera.build_uniform(128, 128, [0.0, 0.0]);
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera_uniform_buffer"),
            contents: bytemuck::bytes_of(&cam_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let default_mat = MaterialGpu::default();
        let material_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material_storage_buffer"),
            contents: bytemuck::bytes_of(&default_mat),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let dummy_light = LightGpu {
            position_kind: [4.0, -4.0, 6.0, 0.0],
            direction_intensity: [-0.5, 0.5, -0.7, 3.0],
            color_spot_size: [1.0, 0.98, 0.95, 0.785],
            extra: [0.15, 0.0, -1.0, 0.0],
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        };
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light_storage_buffer"),
            contents: bytemuck::bytes_of(&dummy_light),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            meshes: HashMap::new(),
            textures: HashMap::new(),
            materials: HashMap::new(),
            material_slot_map: HashMap::new(),
            material_gpu_list: vec![default_mat],
            instances: Vec::new(),
            prev_transforms: HashMap::new(),
            lights: Vec::new(),
            light_gpu_list: Vec::new(),
            camera,
            default_white_tex,
            default_linear_white_tex,
            default_flat_normal_tex,
            default_sampler,
            camera_buffer,
            material_buffer,
            light_buffer,
            scene_bounds_min: [-2.0, -2.0, -2.0],
            scene_bounds_max: [2.0, 2.0, 2.0],
            materials_dirty: true,
            lights_dirty: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_mesh(
        &mut self,
        device: &wgpu::Device,
        mesh_id: u64,
        geometry_hash: u64,
        positions_f32: &[u8],
        normals_f32: &[u8],
        uvs_f32: &[u8],
        indices_u32: &[u8],
    ) -> Result<(), String> {
        if let Some(existing) = self.meshes.get(&mesh_id) {
            if existing.geometry_hash == geometry_hash {
                return Ok(());
            }
        }

        if !positions_f32.len().is_multiple_of(12)
            || !normals_f32.len().is_multiple_of(12)
            || !uvs_f32.len().is_multiple_of(8)
            || !indices_u32.len().is_multiple_of(4)
        {
            return Err("Mesh buffer byte length misaligned".to_string());
        }

        let vert_count = positions_f32.len() / 12;
        if normals_f32.len() / 12 != vert_count || uvs_f32.len() / 8 != vert_count {
            return Err(format!(
                "Mesh attribute count mismatch: pos={}, norm={}, uv={}",
                vert_count,
                normals_f32.len() / 12,
                uvs_f32.len() / 8
            ));
        }

        let mut vertices = Vec::with_capacity(vert_count.max(1));
        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];

        for i in 0..vert_count {
            let p_off = i * 12;
            let px = f32::from_le_bytes(positions_f32[p_off..p_off + 4].try_into().unwrap());
            let py = f32::from_le_bytes(positions_f32[p_off + 4..p_off + 8].try_into().unwrap());
            let pz = f32::from_le_bytes(positions_f32[p_off + 8..p_off + 12].try_into().unwrap());

            let nx = f32::from_le_bytes(normals_f32[p_off..p_off + 4].try_into().unwrap());
            let ny = f32::from_le_bytes(normals_f32[p_off + 4..p_off + 8].try_into().unwrap());
            let nz = f32::from_le_bytes(normals_f32[p_off + 8..p_off + 12].try_into().unwrap());

            let uv_off = i * 8;
            let u = f32::from_le_bytes(uvs_f32[uv_off..uv_off + 4].try_into().unwrap());
            let v = f32::from_le_bytes(uvs_f32[uv_off + 4..uv_off + 8].try_into().unwrap());

            bmin[0] = bmin[0].min(px);
            bmin[1] = bmin[1].min(py);
            bmin[2] = bmin[2].min(pz);
            bmax[0] = bmax[0].max(px);
            bmax[1] = bmax[1].max(py);
            bmax[2] = bmax[2].max(pz);

            vertices.push(MeshVertex {
                pos: [px, py, pz],
                normal: [nx, ny, nz],
                uv: [u, v],
            });
        }

        if vert_count == 0 {
            bmin = [0.0; 3];
            bmax = [0.0; 3];
            vertices.push(MeshVertex {
                pos: [0.0; 3],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0; 2],
            });
        }

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_vb"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let index_data = if indices_u32.is_empty() {
            &[0u8; 4][..]
        } else {
            indices_u32
        };
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh_ib"),
            contents: index_data,
            usage: wgpu::BufferUsages::INDEX,
        });

        self.meshes.insert(
            mesh_id,
            GpuMesh {
                geometry_hash,
                vertex_buffer,
                index_buffer,
                index_count: (indices_u32.len() / 4) as u32,
                bounds_min: bmin,
                bounds_max: bmax,
            },
        );
        if self.instances.iter().any(|inst| inst.mesh_id == mesh_id) {
            self.recompute_bounds();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture_id: u64,
        hash: u64,
        width: u32,
        height: u32,
        rgba8: &[u8],
        is_srgb: bool,
    ) -> Result<(), String> {
        if let Some(existing) = self.textures.get(&texture_id) {
            if existing.hash == hash && existing.is_srgb == is_srgb {
                return Ok(());
            }
        }
        let w = width.max(1);
        let h = height.max(1);
        let expected = (w as usize) * (h as usize) * 4;
        if rgba8.len() != expected {
            return Err(format!(
                "Texture byte size mismatch: got {}, expected {}",
                rgba8.len(),
                expected
            ));
        }

        let format = if is_srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba8,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.textures
            .insert(texture_id, GpuTexture { hash, is_srgb, texture, view });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_material(
        &mut self,
        material_id: u64,
        base_color: [f32; 4],
        emission_color: [f32; 3],
        emission_strength: f32,
        roughness: f32,
        metallic: f32,
        alpha: f32,
        alpha_mode: AlphaMode,
        alpha_clip_threshold: f32,
        texture_id: Option<u64>,
        normal_texture_id: Option<u64>,
        normal_strength: f32,
        roughness_texture_id: Option<u64>,
        metallic_texture_id: Option<u64>,
        ramp_params: RampParams,
        custom_wgsl_path: Option<String>,
    ) {
        let mode_f = match alpha_mode {
            AlphaMode::Opaque => 0.0,
            AlphaMode::Clip => 1.0,
            AlphaMode::Blend => 2.0,
        };
        let has_tex = if texture_id.is_some() { 1.0 } else { 0.0 };
        let gpu = MaterialGpu {
            base_color,
            emission_color_strength: [
                emission_color[0],
                emission_color[1],
                emission_color[2],
                emission_strength,
            ],
            shadow_tint: ramp_params.shadow_tint,
            rim_color: ramp_params.rim_color,
            outline_color: ramp_params.outline_color,
            surface_params: [roughness, metallic, alpha, alpha_clip_threshold],
            npr_params: [
                ramp_params.rim_threshold,
                ramp_params.rim_intensity,
                ramp_params.specular_threshold,
                ramp_params.specular_intensity,
            ],
            flags: [
                ramp_params.cel_bands.max(1) as f32,
                ramp_params.cel_smoothness,
                mode_f,
                has_tex,
            ],
            override_flags: [
                if ramp_params.use_override { 1.0 } else { 0.0 },
                if normal_texture_id.is_some() {
                    normal_strength.clamp(0.0, 4.0)
                } else {
                    0.0
                },
                if roughness_texture_id.is_some() { 1.0 } else { 0.0 },
                if metallic_texture_id.is_some() { 1.0 } else { 0.0 },
            ],
        };
        self.materials.insert(
            material_id,
            MaterialEntry {
                gpu,
                alpha_mode,
                texture_id,
                normal_texture_id,
                roughness_texture_id,
                metallic_texture_id,
                custom_wgsl_path,
            },
        );
        self.materials_dirty = true;
    }

    pub fn set_instances(&mut self, instances: Vec<InstanceData>) {
        let mut next = Vec::with_capacity(instances.len());
        let mut new_prev = HashMap::with_capacity(instances.len());

        for inst in instances {
            let model = Mat4::from_cols_array(&inst.transform_mat4);
            let prev_model = self
                .prev_transforms
                .get(&inst.obj_id)
                .copied()
                .unwrap_or(model);
            new_prev.insert(inst.obj_id, model);

            next.push(SceneInstance {
                obj_id: inst.obj_id,
                mesh_id: inst.mesh_id,
                material_id: inst.material_id,
                model,
                prev_model,
            });
        }

        self.prev_transforms = new_prev;
        self.instances = next;
        self.recompute_bounds();
    }

    pub fn recompute_bounds(&mut self) {
        let mut smin = [f32::INFINITY; 3];
        let mut smax = [f32::NEG_INFINITY; 3];
        for inst in &self.instances {
            if let Some(mesh) = self.meshes.get(&inst.mesh_id) {
                let mn = glam::Vec3::from_array(mesh.bounds_min);
                let mx = glam::Vec3::from_array(mesh.bounds_max);
                for &x in &[mn.x, mx.x] {
                    for &y in &[mn.y, mx.y] {
                        for &z in &[mn.z, mx.z] {
                            let wp = inst.model.transform_point3(glam::Vec3::new(x, y, z));
                            smin[0] = smin[0].min(wp.x);
                            smin[1] = smin[1].min(wp.y);
                            smin[2] = smin[2].min(wp.z);
                            smax[0] = smax[0].max(wp.x);
                            smax[1] = smax[1].max(wp.y);
                            smax[2] = smax[2].max(wp.z);
                        }
                    }
                }
            }
        }
        if smin[0].is_finite() {
            self.scene_bounds_min = smin;
            self.scene_bounds_max = smax;
        }
    }

    pub fn advance_history(&mut self) {
        self.camera.advance_history();
        for inst in &mut self.instances {
            inst.prev_model = inst.model;
            self.prev_transforms.insert(inst.obj_id, inst.model);
        }
    }

    pub fn reset_history(&mut self) {
        self.camera.prev_unjittered_view_proj = None;
        for inst in &mut self.instances {
            inst.prev_model = inst.model;
            self.prev_transforms.insert(inst.obj_id, inst.model);
        }
    }

    pub fn set_lights(&mut self, lights: Vec<LightData>) {
        self.lights = lights;
        self.lights_dirty = true;
    }

    pub fn texture_view_for_material(&self, material_id: u64) -> &wgpu::TextureView {
        if let Some(mat) = self.materials.get(&material_id) {
            if let Some(tex_id) = mat.texture_id {
                if let Some(tex) = self.textures.get(&tex_id) {
                    return &tex.view;
                }
            }
        }
        &self.default_white_tex.view
    }

    pub fn normal_texture_view_for_material(&self, material_id: u64) -> &wgpu::TextureView {
        if let Some(mat) = self.materials.get(&material_id) {
            if let Some(tex_id) = mat.normal_texture_id {
                if let Some(tex) = self.textures.get(&tex_id) {
                    return &tex.view;
                }
            }
        }
        &self.default_flat_normal_tex.view
    }

    pub fn roughness_texture_view_for_material(&self, material_id: u64) -> &wgpu::TextureView {
        if let Some(mat) = self.materials.get(&material_id) {
            if let Some(tex_id) = mat.roughness_texture_id {
                if let Some(tex) = self.textures.get(&tex_id) {
                    return &tex.view;
                }
            }
        }
        &self.default_linear_white_tex.view
    }

    pub fn metallic_texture_view_for_material(&self, material_id: u64) -> &wgpu::TextureView {
        if let Some(mat) = self.materials.get(&material_id) {
            if let Some(tex_id) = mat.metallic_texture_id {
                if let Some(tex) = self.textures.get(&tex_id) {
                    return &tex.view;
                }
            }
        }
        &self.default_linear_white_tex.view
    }

    pub fn sync_gpu_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        jitter_ndc: [f32; 2],
    ) {
        let cam_u = self.camera.build_uniform(width, height, jitter_ndc);
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_u));

        if self.materials_dirty {
            self.material_slot_map.clear();
            self.material_gpu_list.clear();
            self.material_gpu_list.push(MaterialGpu::default()); // slot 0 = fallback
            let mut ids: Vec<u64> = self.materials.keys().copied().collect();
            ids.sort_unstable();
            for (idx, id) in ids.into_iter().enumerate() {
                let slot = (idx + 1) as u32;
                self.material_slot_map.insert(id, slot);
                self.material_gpu_list.push(self.materials[&id].gpu);
            }
            let bytes = bytemuck::cast_slice(&self.material_gpu_list);
            if self.material_buffer.size() < bytes.len() as u64 {
                self.material_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("material_storage_buffer"),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            } else {
                queue.write_buffer(&self.material_buffer, 0, bytes);
            }
            self.materials_dirty = false;
        }
    }

    pub fn update_light_buffer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, light_gpus: Vec<LightGpu>) {
        self.light_gpu_list = light_gpus;
        let fallback = [LightGpu {
            position_kind: [4.0, -4.0, 6.0, 0.0],
            direction_intensity: [-0.5, 0.5, -0.7, 0.0],
            color_spot_size: [1.0, 1.0, 1.0, 0.785],
            extra: [0.15, 0.0, -1.0, 0.0],
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        }];
        let slice = if self.light_gpu_list.is_empty() {
            &fallback[..]
        } else {
            &self.light_gpu_list[..]
        };
        let bytes = bytemuck::cast_slice(slice);
        if self.light_buffer.size() < bytes.len() as u64 {
            self.light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("light_storage_buffer"),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        } else {
            queue.write_buffer(&self.light_buffer, 0, bytes);
        }
        self.lights_dirty = false;
    }

    pub fn material_slot(&self, material_id: u64) -> u32 {
        *self.material_slot_map.get(&material_id).unwrap_or(&0)
    }

    pub fn material_alpha_mode(&self, material_id: u64) -> AlphaMode {
        self.materials
            .get(&material_id)
            .map(|m| m.alpha_mode)
            .unwrap_or(AlphaMode::Opaque)
    }
}

pub fn light_kind_to_f32(kind: LightKind) -> f32 {
    match kind {
        LightKind::Sun => 0.0,
        LightKind::Point => 1.0,
        LightKind::Spot => 2.0,
        LightKind::Area => 3.0,
    }
}

pub fn hash_light_group(name: &str) -> u32 {
    if name.is_empty() {
        return 0;
    }
    let mut h: u32 = 2166136261;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    // Fold into 24 bits so the hash roundtrips losslessly through f32 in LightGpu.extra[3].
    ((h ^ (h >> 24)) & 0x00FF_FFFF).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_light_group_lossless_f32_roundtrip() {
        assert_eq!(hash_light_group(""), 0);
        for name in ["KeyGroup", "RimGroup", "FillLight", "A"] {
            let h = hash_light_group(name);
            assert!(h > 0 && h <= 0x00FF_FFFF);
            assert_eq!((h as f32) as u32, h, "Lossy f32 roundtrip for '{name}'");
        }
    }
}
