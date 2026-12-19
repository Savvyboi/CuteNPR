use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::ipc::{AlphaMode, LightData, LightKind};
use crate::scene::{hash_light_group, light_kind_to_f32, LightGpu, MeshVertex, SceneState};

pub const SHADOW_ATLAS_SIZE: u32 = 2048;
pub const SHADOW_TILE_SIZE: u32 = 1024;
pub const MAX_SHADOW_LIGHTS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowCamUniform {
    light_view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ShadowInstanceUniform {
    model: [[f32; 4]; 4],
}

pub struct ShadowsPass {
    pipeline: wgpu::RenderPipeline,
    cam_bgl: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    pub atlas_tex: wgpu::Texture,
    pub atlas_view: wgpu::TextureView,
    pub cmp_sampler: wgpu::Sampler,
}

impl ShadowsPass {
    pub fn new(device: &wgpu::Device, shader_src: &str) -> Result<Self, String> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadows_wgsl"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_cam_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadows_layout"),
            bind_group_layouts: &[&cam_bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadows_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[MeshVertex::LAYOUT],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_atlas"),
            size: wgpu::Extent3d {
                width: SHADOW_ATLAS_SIZE,
                height: SHADOW_ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        Ok(Self {
            pipeline,
            cam_bgl,
            atlas_tex,
            atlas_view,
            cmp_sampler,
        })
    }

    pub fn build_unshadowed_lights(lights: &[LightData]) -> Vec<LightGpu> {
        lights
            .iter()
            .map(|l| LightGpu {
                position_kind: [
                    l.position[0],
                    l.position[1],
                    l.position[2],
                    light_kind_to_f32(l.kind),
                ],
                direction_intensity: [
                    l.direction[0],
                    l.direction[1],
                    l.direction[2],
                    l.intensity,
                ],
                color_spot_size: [l.color[0], l.color[1], l.color[2], l.spot_size],
                extra: [
                    l.spot_blend,
                    0.0,
                    -1.0,
                    hash_light_group(&l.light_group) as f32,
                ],
                light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            })
            .collect()
    }

    pub fn prepare_and_execute(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &mut SceneState,
    ) {
        let bmin = Vec3::from_array(scene.scene_bounds_min);
        let bmax = Vec3::from_array(scene.scene_bounds_max);
        let center = (bmin + bmax) * 0.5;
        let radius = ((bmax - bmin).length() * 0.5).max(3.0);

        let mut next_tile = 0usize;
        let mut light_gpus = Vec::with_capacity(scene.lights.len());
        let mut shadow_views: Vec<(usize, Mat4)> = Vec::new();

        for l in &scene.lights {
            let mut tile_idx = -1.0_f32;
            let mut lvp = Mat4::IDENTITY;

            if l.cast_shadow && next_tile < MAX_SHADOW_LIGHTS {
                match l.kind {
                    LightKind::Sun => {
                        let dir = Vec3::from_array(l.direction).normalize_or(Vec3::NEG_Z);
                        let eye = center - dir * (radius * 2.5);
                        let up = if dir.z.abs() > 0.98 { Vec3::Y } else { Vec3::Z };
                        let view = Mat4::look_at_rh(eye, center, up);
                        let proj = Mat4::orthographic_rh(
                            -radius * 1.45,
                            radius * 1.45,
                            -radius * 1.45,
                            radius * 1.45,
                            0.1,
                            radius * 6.0,
                        );
                        lvp = proj * view;
                        tile_idx = next_tile as f32;
                        shadow_views.push((next_tile, lvp));
                        next_tile += 1;
                    }
                    LightKind::Spot => {
                        let pos = Vec3::from_array(l.position);
                        let dir = Vec3::from_array(l.direction).normalize_or(Vec3::NEG_Z);
                        let up = if dir.z.abs() > 0.98 { Vec3::Y } else { Vec3::Z };
                        let view = Mat4::look_at_rh(pos, pos + dir, up);
                        let fov = l.spot_size.clamp(0.15, std::f32::consts::PI - 0.1);
                        let spot_far = (pos.distance(center) + radius * 2.0).max(20.0);
                        let proj = Mat4::perspective_rh(fov, 1.0, 0.1, spot_far);
                        lvp = proj * view;
                        tile_idx = next_tile as f32;
                        shadow_views.push((next_tile, lvp));
                        next_tile += 1;
                    }
                    _ => {}
                }
            }

            light_gpus.push(LightGpu {
                position_kind: [
                    l.position[0],
                    l.position[1],
                    l.position[2],
                    light_kind_to_f32(l.kind),
                ],
                direction_intensity: [
                    l.direction[0],
                    l.direction[1],
                    l.direction[2],
                    l.intensity,
                ],
                color_spot_size: [l.color[0], l.color[1], l.color[2], l.spot_size],
                extra: [
                    l.spot_blend,
                    if l.cast_shadow { 1.0 } else { 0.0 },
                    tile_idx,
                    hash_light_group(&l.light_group) as f32,
                ],
                light_view_proj: lvp.to_cols_array_2d(),
            });
        }
        scene.update_light_buffer(device, queue, light_gpus);

        let mut inst_data: Vec<ShadowInstanceUniform> = Vec::new();
        let mut draw_meshes: Vec<u64> = Vec::new();
        for inst in &scene.instances {
            if scene.material_alpha_mode(inst.material_id) == AlphaMode::Blend {
                continue;
            }
            let Some(mesh) = scene.meshes.get(&inst.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            inst_data.push(ShadowInstanceUniform {
                model: inst.model.to_cols_array_2d(),
            });
            draw_meshes.push(inst.mesh_id);
        }

        if inst_data.is_empty() {
            inst_data.push(ShadowInstanceUniform {
                model: Mat4::IDENTITY.to_cols_array_2d(),
            });
        }
        let inst_storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_instances_storage"),
            contents: bytemuck::cast_slice(&inst_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let num_tiles = shadow_views.iter().map(|(t, _)| *t).max().unwrap_or(0) + 1;
        let mut cams = vec![
            ShadowCamUniform {
                light_view_proj: [[0.0; 4]; 4],
            };
            num_tiles.max(4)
        ];
        for (tile_idx, lvp) in &shadow_views {
            cams[*tile_idx] = ShadowCamUniform {
                light_view_proj: lvp.to_cols_array_2d(),
            };
        }
        let cams_storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shadow_cams_storage"),
            contents: bytemuck::cast_slice(&cams),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_global_bg"),
            layout: &self.cam_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cams_storage.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: inst_storage.as_entire_binding(),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadows_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.atlas_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &global_bg, &[]);
        for (tile_idx, _lvp) in &shadow_views {
            let tx = ((*tile_idx % 2) as u32) * SHADOW_TILE_SIZE;
            let ty = ((*tile_idx / 2) as u32) * SHADOW_TILE_SIZE;
            rpass.set_viewport(
                tx as f32,
                ty as f32,
                SHADOW_TILE_SIZE as f32,
                SHADOW_TILE_SIZE as f32,
                0.0,
                1.0,
            );
            rpass.set_scissor_rect(tx, ty, SHADOW_TILE_SIZE, SHADOW_TILE_SIZE);
            for (idx, mesh_id) in draw_meshes.iter().enumerate() {
                if idx >= 65536 {
                    break;
                }
                let mesh = &scene.meshes[mesh_id];
                let packed = ((*tile_idx as u32) << 16) | (idx as u32);
                rpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                rpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..mesh.index_count, 0, packed..(packed + 1));
            }
        }
    }
}
