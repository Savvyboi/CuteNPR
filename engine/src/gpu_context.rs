use std::sync::Arc;
use bytemuck::{Pod, Zeroable};

use crate::ipc::PixelFormat;

const PHASE0_GRADIENT_WGSL: &str = r#"
struct Params {
    resolution: vec2<f32>,
    time: f32,
    is_linear: u32,
};

@group(0) @binding(0)
var<uniform> params: Params;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let wave = 0.5 + 0.5 * sin(params.time + in.uv.x * 3.14159);
    let r = in.uv.x;
    let g = 1.0 - in.uv.y;
    let b = wave * 0.75 + 0.15;
    return vec4<f32>(r, g, b, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GradientParams {
    resolution: [f32; 2],
    time: f32,
    is_linear: u32,
}

pub struct GpuContext {
    #[allow(dead_code)]
    pub instance: wgpu::Instance,
    #[allow(dead_code)]
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    gradient_pipeline_rgba8: wgpu::RenderPipeline,
    gradient_pipeline_rgba32f: wgpu::RenderPipeline,
    gradient_bgl: wgpu::BindGroupLayout,
    gradient_uniform: wgpu::Buffer,
}

impl GpuContext {
    pub fn new() -> Result<Self, String> {
        let force_software = std::env::var("NPR_FORCE_SOFTWARE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let backends = if force_software {
            #[cfg(target_os = "windows")]
            {
                wgpu::Backends::DX12
            }
            #[cfg(not(target_os = "windows"))]
            {
                wgpu::Backends::VULKAN | wgpu::Backends::GL
            }
        } else {
            wgpu::Backends::all()
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = if force_software {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                }))
            })
        }
        .ok_or_else(|| "No suitable wgpu adapter found".to_string())?;

        let info = adapter.get_info();
        eprintln!(
            "[cutenpr-engine] Adapter: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );

        let required_limits = wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits());
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("npr_device"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to request wgpu device: {e}"))?;

        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("phase0_gradient_wgsl"),
            source: wgpu::ShaderSource::Wgsl(PHASE0_GRADIENT_WGSL.into()),
        });

        let gradient_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("phase0_gradient_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("phase0_gradient_layout"),
            bind_group_layouts: &[&gradient_bgl],
            push_constant_ranges: &[],
        });

        let make_pipeline = |format: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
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

        let gradient_pipeline_rgba8 = make_pipeline(wgpu::TextureFormat::Rgba8Unorm, "grad_rgba8");
        let gradient_pipeline_rgba32f =
            make_pipeline(wgpu::TextureFormat::Rgba32Float, "grad_rgba32f");

        let gradient_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phase0_gradient_uniform"),
            size: std::mem::size_of::<GradientParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            gradient_pipeline_rgba8,
            gradient_pipeline_rgba32f,
            gradient_bgl,
            gradient_uniform,
        })
    }

    pub fn render_fallback_gradient(
        &self,
        width: u32,
        height: u32,
        frame_id: u64,
        pixel_format: PixelFormat,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        let tex_format = match pixel_format {
            PixelFormat::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
            PixelFormat::Rgba32f => wgpu::TextureFormat::Rgba32Float,
        };

        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("phase0_target"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: tex_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let params = GradientParams {
            resolution: [w as f32, h as f32],
            time: (frame_id as f32) * 0.08,
            is_linear: u32::from(pixel_format == PixelFormat::Rgba32f),
        };
        self.queue
            .write_buffer(&self.gradient_uniform, 0, bytemuck::bytes_of(&params));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phase0_gradient_bg"),
            layout: &self.gradient_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.gradient_uniform.as_entire_binding(),
            }],
        });

        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phase0_gradient_enc"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("phase0_gradient_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let pipeline = match pixel_format {
                PixelFormat::Rgba8 => &self.gradient_pipeline_rgba8,
                PixelFormat::Rgba32f => &self.gradient_pipeline_rgba32f,
            };
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));

        readback_texture_flipped_y(
            &self.device,
            &self.queue,
            &target,
            w,
            h,
            pixel_format.bytes_per_pixel() as u32,
            dst,
        )
    }
}

pub fn aligned_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    let unaligned = width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unaligned.div_ceil(align) * align
}

pub fn readback_texture_flipped_y(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
    dst: &mut [u8],
) -> Result<(), String> {
    let row_bytes = (width as usize) * (bytes_per_pixel as usize);
    let expected = row_bytes * (height as usize);
    if dst.len() < expected {
        return Err(format!(
            "Readback dst slice too small: {} < {}",
            dst.len(),
            expected
        ));
    }

    let padded_row = aligned_bytes_per_row(width, bytes_per_pixel);
    let buf_size = (padded_row as u64) * (height as u64);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback_staging"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("Readback channel error: {e}"))?
        .map_err(|e| format!("Readback map_async error: {e}"))?;

    {
        let mapped = slice.get_mapped_range();
        let stride = padded_row as usize;
        for src_y in 0..(height as usize) {
            let dst_y = (height as usize) - 1 - src_y;
            let src_off = src_y * stride;
            let dst_off = dst_y * row_bytes;
            dst[dst_off..dst_off + row_bytes]
                .copy_from_slice(&mapped[src_off..src_off + row_bytes]);
        }
    }
    staging.unmap();
    Ok(())
}
