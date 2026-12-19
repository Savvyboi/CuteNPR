use wgpu::util::DeviceExt;

use crate::ipc::AlphaMode;
use crate::passes::gbuffer::GBufferTargets;
use crate::scene::{InstanceUniform, MeshVertex, SceneState};

pub struct ForwardAlphaPass {
    pipeline: wgpu::RenderPipeline,
    global_bgl: wgpu::BindGroupLayout,
    instance_bgl: wgpu::BindGroupLayout,
}

impl ForwardAlphaPass {
    pub fn new(device: &wgpu::Device, full_wgsl: &str) -> Result<Self, String> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("forward_alpha_wgsl"),
            source: wgpu::ShaderSource::Wgsl(full_wgsl.into()),
        });

        let global_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fwd_alpha_global_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let instance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fwd_alpha_inst_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fwd_alpha_layout"),
            bind_group_layouts: &[&global_bgl, &instance_bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fwd_alpha_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                buffers: &[MeshVertex::LAYOUT],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok(Self {
            pipeline,
            global_bgl,
            instance_bgl,
        })
    }

    pub fn execute(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneState,
        gbuf: &GBufferTargets,
        target_view: &wgpu::TextureView,
    ) {
        let mut blend_items: Vec<(f32, usize)> = Vec::new();
        for (idx, inst) in scene.instances.iter().enumerate() {
            if scene.material_alpha_mode(inst.material_id) != AlphaMode::Blend {
                continue;
            }
            let Some(mesh) = scene.meshes.get(&inst.mesh_id) else {
                continue;
            };
            if mesh.index_count == 0 {
                continue;
            }
            let local_center = (glam::Vec3::from_array(mesh.bounds_min)
                + glam::Vec3::from_array(mesh.bounds_max))
                * 0.5;
            let world_center = inst.model.transform_point3(local_center);
            let view_pos = scene.camera.view.transform_point3(world_center);
            blend_items.push((view_pos.z, idx));
        }

        if blend_items.is_empty() {
            return;
        }

        // Back-to-front: camera looks down -Z, so most negative Z is farthest
        blend_items.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut instance_data: Vec<InstanceUniform> = Vec::with_capacity(blend_items.len());
        let mut draw_calls: Vec<(u64, wgpu::BindGroup)> = Vec::with_capacity(blend_items.len());
        for (_, idx) in blend_items {
            let inst = &scene.instances[idx];
            let normal_mat = if inst.model.determinant().abs() > 1e-12 {
                inst.model.inverse().transpose()
            } else {
                glam::Mat4::IDENTITY
            };
            instance_data.push(InstanceUniform {
                model: inst.model.to_cols_array_2d(),
                prev_model: inst.prev_model.to_cols_array_2d(),
                normal_mat: normal_mat.to_cols_array_2d(),
                ids: [
                    (inst.obj_id & 0xFFFF_FFFF) as u32,
                    scene.material_slot(inst.material_id),
                    (inst.material_id & 0xFFFF_FFFF) as u32,
                    2,
                ],
            });
            let tex_view = scene.texture_view_for_material(inst.material_id);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fwd_alpha_inst_bg"),
                layout: &self.instance_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&scene.default_sampler),
                    },
                ],
            });
            draw_calls.push((inst.mesh_id, bg));
        }

        let inst_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fwd_alpha_instances_storage"),
            contents: bytemuck::cast_slice(&instance_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let global_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fwd_alpha_global_bg"),
            layout: &self.global_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene.camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: inst_buf.as_entire_binding(),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("forward_alpha_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &gbuf.depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &global_bg, &[]);
        for (idx, (mesh_id, bg)) in draw_calls.iter().enumerate() {
            let mesh = &scene.meshes[mesh_id];
            let i = idx as u32;
            rpass.set_bind_group(1, bg, &[]);
            rpass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            rpass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            rpass.draw_indexed(0..mesh.index_count, 0, i..(i + 1));
        }
    }
}
