use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::ipc::PixelFormat;

const BLIT_WGSL: &str = r#"
struct BlitParams {
    mode: u32,       // 0 = rgba copy (optional linear->srgb), 1 = normal (-1..1 -> 0..1), 2 = depth (rev_z -> normalized silhouette)
    to_srgb: u32,    // 1 if writing linear target into Rgba8Unorm buffer
    near: f32,
    far: f32,
    inv_proj: mat4x4<f32>,
    flip_y: u32,     // 1 to vertically flip in.uv.y during readback (Blender bottom-up order)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0)
var<uniform> params: BlitParams;

@group(0) @binding(1)
var src_tex: texture_2d<f32>;

@group(0) @binding(2)
var src_depth: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = vec2<f32>(in.uv.x, select(in.uv.y, 1.0 - in.uv.y, params.flip_y != 0u));
    let dims = textureDimensions(src_tex);
    let coord = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));

    if params.mode == 2u {
        let d_dims = textureDimensions(src_depth);
        let d_coord = clamp(vec2<i32>(uv * vec2<f32>(d_dims)), vec2<i32>(0), vec2<i32>(d_dims) - vec2<i32>(1));
        let rev_z = textureLoad(src_depth, d_coord, 0);
        if rev_z <= 0.00001 {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        let ndc_x = uv.x * 2.0 - 1.0;
        let ndc_y = 1.0 - uv.y * 2.0;
        let vp = params.inv_proj * vec4<f32>(ndc_x, ndc_y, rev_z, 1.0);
        let lin_z = max(-(vp.z / max(vp.w, 1e-6)), 0.0);
        let norm_d = clamp(1.0 - (lin_z - params.near) / max(params.far - params.near, 1e-3), 0.05, 1.0);
        return vec4<f32>(norm_d, norm_d, norm_d, 1.0);
    }

    let c = textureLoad(src_tex, coord, 0);
    if params.mode == 1u {
        let vis_n = c.xyz * 0.5 + 0.5;
        let a = select(0.0, 1.0, dot(c.xyz, c.xyz) > 0.001);
        return vec4<f32>(vis_n * a, a);
    }

    var rgb = c.rgb;
    if params.to_srgb != 0u {
        rgb = linear_to_srgb(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    return vec4<f32>(rgb, c.a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BlitParams {
    pub mode: u32,
    pub to_srgb: u32,
    pub near: f32,
    pub far: f32,
    pub inv_proj: [[f32; 4]; 4],
    pub flip_y: u32,
    pub _pad: [u32; 3],
}

struct CachedReadbackTarget {
    width: u32,
    height: u32,
    pixel_format: PixelFormat,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

pub struct BlitPass {
    bgl: wgpu::BindGroupLayout,
    pipeline_rgba8: wgpu::RenderPipeline,
    pipeline_rgba16f: wgpu::RenderPipeline,
    pipeline_rgba32f: wgpu::RenderPipeline,
    uniform_bufs: Vec<wgpu::Buffer>,
    readback_target: Option<CachedReadbackTarget>,
    dummy_color: wgpu::TextureView,
    dummy_depth: wgpu::TextureView,
}

impl BlitPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let make_pipe = |format: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let pipeline_rgba8 = make_pipe(wgpu::TextureFormat::Rgba8Unorm, "blit_rgba8");
        let pipeline_rgba16f = make_pipe(wgpu::TextureFormat::Rgba16Float, "blit_rgba16f");
        let pipeline_rgba32f = make_pipe(wgpu::TextureFormat::Rgba32Float, "blit_rgba32f");

        let dummy_color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blit_dummy_color"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_color = dummy_color_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blit_dummy_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth = dummy_depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            bgl,
            pipeline_rgba8,
            pipeline_rgba16f,
            pipeline_rgba32f,
            uniform_bufs: Vec::new(),
            readback_target: None,
            dummy_color,
            dummy_depth,
        }
    }

    pub fn encode_copy_to_rgba16f(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
    ) {
        let params = BlitParams {
            mode: 0,
            to_srgb: 0,
            near: 0.1,
            far: 100.0,
            inv_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            flip_y: 0,
            _pad: [0; 3],
        };
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blit_copy16f_uniform"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_copy16f_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_depth),
                },
            ],
        });
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit_copy16f_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        rpass.set_pipeline(&self.pipeline_rgba16f);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);
    }

    pub fn ensure_readback_target(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        pixel_format: PixelFormat,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let needs_create = match &self.readback_target {
            Some(t) => t.width != w || t.height != h || t.pixel_format != pixel_format,
            None => true,
        };
        if needs_create {
            let out_fmt = match pixel_format {
                PixelFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
                PixelFormat::Rgba32f => wgpu::TextureFormat::Rgba32Float,
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blit_out_cached"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: out_fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.readback_target = Some(CachedReadbackTarget {
                width: w,
                height: h,
                pixel_format,
                texture,
                view,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_readback_blit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        aov_slot: usize,
        color_view: Option<&wgpu::TextureView>,
        depth_view: Option<&wgpu::TextureView>,
        mode: u32,
        to_srgb: bool,
        flip_y: bool,
        near: f32,
        far: f32,
        inv_proj: [[f32; 4]; 4],
        pixel_format: PixelFormat,
    ) -> &wgpu::Texture {
        while self.uniform_bufs.len() <= aov_slot {
            self.uniform_bufs.push(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("blit_uniform_slot"),
                size: std::mem::size_of::<BlitParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        let params = BlitParams {
            mode,
            to_srgb: u32::from(to_srgb),
            near,
            far,
            inv_proj,
            flip_y: u32::from(flip_y),
            _pad: [0; 3],
        };
        let ubuf = &self.uniform_bufs[aov_slot];
        queue.write_buffer(ubuf, 0, bytemuck::bytes_of(&params));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        color_view.unwrap_or(&self.dummy_color),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        depth_view.unwrap_or(&self.dummy_depth),
                    ),
                },
            ],
        });

        let target = self
            .readback_target
            .as_ref()
            .expect("ensure_readback_target must be called before encode_readback_blit");
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let pipeline = match pixel_format {
                PixelFormat::Rgba8 => &self.pipeline_rgba8,
                PixelFormat::Rgba32f => &self.pipeline_rgba32f,
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        &target.texture
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blit_params_size_alignment() {
        assert_eq!(std::mem::size_of::<BlitParams>(), 96);
    }
}
