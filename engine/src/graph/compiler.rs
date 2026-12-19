use std::collections::HashMap;
use serde_json::Value;
use wgpu::util::DeviceExt;

use crate::ipc::ShaderError;
use crate::passes::gbuffer::GBufferTargets;
use crate::scene::SceneState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Float,
    Int,
    Bool,
    Vec2,
    Vec3,
    Vec4,
}

impl ParamKind {
    fn wgsl_type(self) -> &'static str {
        match self {
            ParamKind::Float => "f32",
            ParamKind::Int => "i32",
            ParamKind::Bool => "u32",
            ParamKind::Vec2 => "vec2<f32>",
            ParamKind::Vec3 => "vec3<f32>",
            ParamKind::Vec4 => "vec4<f32>",
        }
    }

    fn align_size(self) -> (usize, usize) {
        match self {
            ParamKind::Float | ParamKind::Int | ParamKind::Bool => (4, 4),
            ParamKind::Vec2 => (8, 8),
            ParamKind::Vec3 => (16, 12),
            ParamKind::Vec4 => (16, 16),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WgslParamDecl {
    pub name: String,
    pub kind: ParamKind,
    pub default_nums: Vec<f32>,
}

pub fn parse_wgsl_params(src: &str) -> Vec<WgslParamDecl> {
    let mut out = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("// @param") else {
            continue;
        };
        let rest = rest.trim();
        let Some((name_part, rhs)) = rest.split_once(':') else {
            continue;
        };
        let name = name_part.trim().to_string();
        if name.is_empty() {
            continue;
        }
        // rhs: "<type> = <default> [min, max]"
        let (type_part, after_eq) = match rhs.split_once('=') {
            Some((t, a)) => (t.trim(), a.trim()),
            None => (rhs.trim(), ""),
        };
        let type_lower = type_part.to_ascii_lowercase();
        let is_color = type_lower == "color";
        let kind = match type_lower.as_str() {
            "float" | "f32" => ParamKind::Float,
            "int" | "i32" => ParamKind::Int,
            "bool" => ParamKind::Bool,
            "vec2" => ParamKind::Vec2,
            "vec3" => ParamKind::Vec3,
            "vec4" | "color" => ParamKind::Vec4,
            _ => continue,
        };
        // Strip optional [min, max] suffix
        let def_str = after_eq.split('[').next().unwrap_or("").trim();
        let default_nums = parse_default_nums(def_str, kind, is_color);
        out.push(WgslParamDecl {
            name,
            kind,
            default_nums,
        });
    }
    out
}

fn parse_default_nums(s: &str, kind: ParamKind, is_color: bool) -> Vec<f32> {
    let expected = match kind {
        ParamKind::Float | ParamKind::Int | ParamKind::Bool => 1,
        ParamKind::Vec2 => 2,
        ParamKind::Vec3 => 3,
        ParamKind::Vec4 => 4,
    };
    if s.eq_ignore_ascii_case("true") {
        return vec![1.0];
    }
    if s.eq_ignore_ascii_case("false") {
        return vec![0.0];
    }
    let inner = s.trim_start_matches('(').trim_end_matches(')');
    let mut nums: Vec<f32> = inner
        .split(',')
        .filter_map(|p| p.trim().parse::<f32>().ok())
        .collect();
    while nums.len() < expected {
        let pad = if is_color && nums.len() == 3 { 1.0 } else { 0.0 };
        nums.push(pad);
    }
    nums.truncate(expected);
    nums
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

pub fn pack_params_bytes(decls: &[WgslParamDecl], json_params: &Value) -> Vec<u8> {
    if decls.is_empty() {
        return vec![0u8; 16];
    }
    let mut buf = Vec::new();
    let mut offset = 0usize;
    for d in decls {
        let (align, size) = d.kind.align_size();
        offset = align_up(offset, align);
        if buf.len() < offset {
            buf.resize(offset, 0);
        }
        let val = json_params.get(&d.name);
        match d.kind {
            ParamKind::Float => {
                let f = val
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
                    .unwrap_or(d.default_nums[0]);
                buf.extend_from_slice(&f.to_le_bytes());
            }
            ParamKind::Int => {
                let i = val
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32)
                    .unwrap_or(d.default_nums[0] as i32);
                buf.extend_from_slice(&i.to_le_bytes());
            }
            ParamKind::Bool => {
                let b = val
                    .and_then(|v| v.as_bool())
                    .map(u32::from)
                    .or_else(|| val.and_then(|v| v.as_u64()).map(|n| u32::from(n != 0)))
                    .unwrap_or(u32::from(d.default_nums[0] > 0.5));
                buf.extend_from_slice(&b.to_le_bytes());
            }
            ParamKind::Vec2 | ParamKind::Vec3 | ParamKind::Vec4 => {
                let count = size / 4;
                for (i, &def_v) in d.default_nums.iter().enumerate().take(count) {
                    let f = val
                        .and_then(|v| v.as_array())
                        .and_then(|a| a.get(i))
                        .and_then(|x| x.as_f64())
                        .map(|x| x as f32)
                        .unwrap_or(def_v);
                    buf.extend_from_slice(&f.to_le_bytes());
                }
            }
        }
        offset += size;
    }
    let total = align_up(offset.max(16), 16);
    buf.resize(total, 0);
    buf
}

pub fn validate_wgsl(file: &str, full_src: &str, prelude_lines: u32) -> Result<(), ShaderError> {
    let module = naga::front::wgsl::parse_str(full_src).map_err(|err| {
        let loc = err.location(full_src);
        let raw_line = loc.map(|l| l.line_number).unwrap_or(1);
        let line = raw_line.saturating_sub(prelude_lines).max(1);
        let column = loc.map(|l| l.line_position).unwrap_or(1);
        let msg = err.to_string();
        eprintln!("[cutenpr-engine] WGSL parse error in {file}:{line}:{column}: {msg}");
        ShaderError {
            file: file.to_string(),
            line,
            column,
            message: msg,
        }
    })?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).map_err(|err| {
        let loc = err.spans().next().map(|(span, _)| span.location(full_src));
        let raw_line = loc.map(|l| l.line_number).unwrap_or(1);
        let line = raw_line.saturating_sub(prelude_lines).max(1);
        let column = loc.map(|l| l.line_position).unwrap_or(1);
        let msg = err.as_inner().to_string();
        eprintln!("[cutenpr-engine] WGSL validation error in {file}:{line}:{column}: {msg}");
        ShaderError {
            file: file.to_string(),
            line,
            column,
            message: msg,
        }
    })?;

    Ok(())
}

pub fn create_validated_shader_module(
    device: &wgpu::Device,
    file: &str,
    full_src: &str,
    prelude_lines: u32,
) -> Result<wgpu::ShaderModule, ShaderError> {
    validate_wgsl(file, full_src, prelude_lines)?;
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(file),
        source: wgpu::ShaderSource::Wgsl(full_src.into()),
    });
    if let Some(err) = pollster::block_on(device.pop_error_scope()) {
        let msg = err.to_string();
        eprintln!("[cutenpr-engine] wgpu shader error in {file}: {msg}");
        return Err(ShaderError {
            file: file.to_string(),
            line: 1,
            column: 1,
            message: msg,
        });
    }
    Ok(module)
}

pub struct CustomWgslPass {
    #[allow(dead_code)]
    pub file_label: String,
    pub params_decl: Vec<WgslParamDecl>,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
}

impl CustomWgslPass {
    pub fn compile(
        device: &wgpu::Device,
        common_wgsl: &str,
        file_label: &str,
        user_wgsl: &str,
    ) -> Result<Self, ShaderError> {
        let params_decl = parse_wgsl_params(user_wgsl);
        let (full_src, prelude_lines) = build_custom_wgsl_source(common_wgsl, user_wgsl, &params_decl);
        let module = create_validated_shader_module(device, file_label, &full_src, prelude_lines)?;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("custom_wgsl_bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("custom_wgsl_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(file_label),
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
                    format: wgpu::TextureFormat::Rgba16Float,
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
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            let msg = err.to_string();
            eprintln!("[cutenpr-engine] wgpu pipeline error in {file_label}: {msg}");
            return Err(ShaderError {
                file: file_label.to_string(),
                line: 1,
                column: 1,
                message: msg,
            });
        }

        Ok(Self {
            file_label: file_label.to_string(),
            params_decl,
            pipeline,
            bgl,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneState,
        gbuf: &GBufferTargets,
        input_color: &wgpu::TextureView,
        out_color: &wgpu::TextureView,
        params_json: &Value,
    ) {
        let bytes = pack_params_bytes(&self.params_decl, params_json);
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("custom_wgsl_uniform"),
            contents: &bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom_wgsl_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene.camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(input_color),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&gbuf.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&gbuf.normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&gbuf.ids_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&gbuf.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&gbuf.motion_view),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("custom_wgsl_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: out_color,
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
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &bg, &[]);
        rpass.draw(0..3, 0..1);
    }
}

fn build_custom_wgsl_source(
    common_wgsl: &str,
    user_wgsl: &str,
    params_decl: &[WgslParamDecl],
) -> (String, u32) {
    let mut prelude = String::new();
    prelude.push_str(common_wgsl);
    prelude.push('\n');

    prelude.push_str("struct CustomParams {\n");
    if params_decl.is_empty() {
        prelude.push_str("    _pad: vec4<f32>,\n");
    } else {
        for p in params_decl {
            prelude.push_str(&format!("    {}: {},\n", p.name, p.kind.wgsl_type()));
        }
    }
    prelude.push_str("};\n\n");

    prelude.push_str("@group(0) @binding(0) var<uniform> cam: CameraUniform;\n");
    prelude.push_str("@group(0) @binding(1) var<uniform> params: CustomParams;\n");
    prelude.push_str("@group(0) @binding(2) var input_color: texture_2d<f32>;\n");
    prelude.push_str("@group(0) @binding(3) var g_albedo: texture_2d<f32>;\n");
    prelude.push_str("@group(0) @binding(4) var g_normal: texture_2d<f32>;\n");
    prelude.push_str("@group(0) @binding(5) var g_ids: texture_2d<u32>;\n");
    prelude.push_str("@group(0) @binding(6) var g_depth: texture_depth_2d;\n");
    prelude.push_str("@group(0) @binding(7) var g_motion: texture_2d<f32>;\n\n");

    if !user_wgsl.contains("fn vs_main") {
        prelude.push_str(
            "struct VsOut {\n\
             \x20   @builtin(position) pos: vec4<f32>,\n\
             \x20   @location(0) uv: vec2<f32>,\n\
             };\n\
             @vertex\n\
             fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {\n\
             \x20   let x = f32((vid << 1u) & 2u);\n\
             \x20   let y = f32(vid & 2u);\n\
             \x20   var out: VsOut;\n\
             \x20   out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);\n\
             \x20   out.uv = vec2<f32>(x, y);\n\
             \x20   return out;\n\
             }\n\n",
        );
    }

    let prelude_lines = prelude.lines().count() as u32;
    let mut full = prelude;
    full.push_str(user_wgsl);
    (full, prelude_lines)
}

pub fn compile_builtin_with_common(
    device: &wgpu::Device,
    common_wgsl: &str,
    file_label: &str,
    shader_src: &str,
) -> Result<String, ShaderError> {
    let mut full = String::with_capacity(common_wgsl.len() + shader_src.len() + 2);
    full.push_str(common_wgsl);
    full.push('\n');
    let prelude_lines = common_wgsl.lines().count() as u32 + 1;
    full.push_str(shader_src);
    validate_wgsl(file_label, &full, prelude_lines)?;
    let _ = device;
    Ok(full)
}

#[allow(dead_code)]
pub fn _keep_hashmap(_: &HashMap<String, String>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_toon_rim_hatch_params() {
        let src = include_str!("../../shaders/custom/toon_rim_hatch.wgsl");
        let params = parse_wgsl_params(src);
        assert_eq!(params.len(), 3);
        assert_eq!(params[0].name, "rim_threshold");
        assert_eq!(params[0].kind, ParamKind::Float);
        assert!((params[0].default_nums[0] - 0.65).abs() < 1e-5);
        assert_eq!(params[1].name, "rim_color");
        assert_eq!(params[1].kind, ParamKind::Vec4);
        assert_eq!(params[2].name, "hatch_scale");
        assert_eq!(params[2].kind, ParamKind::Float);
        assert!((params[2].default_nums[0] - 12.0).abs() < 1e-5);

        let common = include_str!("../../shaders/common.wgsl");
        let (full, prelude_lines) = build_custom_wgsl_source(common, src, &params);
        validate_wgsl("toon_rim_hatch.wgsl", &full, prelude_lines).unwrap();
    }

    #[test]
    fn test_invalid_wgsl_reports_exact_line() {
        let common = include_str!("../../shaders/common.wgsl");
        let bad = "// @param foo: float = 1.0 [0.0, 2.0]\n@fragment\nfn fs_main(in: VsOut) -> @location(0) vec4<f32> {\n    let x = undefined_symbol;\n    return vec4<f32>(1.0);\n}\n";
        let params = parse_wgsl_params(bad);
        let (full, prelude_lines) = build_custom_wgsl_source(common, bad, &params);
        let err = validate_wgsl("bad.wgsl", &full, prelude_lines).unwrap_err();
        assert_eq!(err.file, "bad.wgsl");
        assert_eq!(err.line, 4, "Expected error on line 4, got: {err:?}");
    }

    #[test]
    fn test_case_insensitive_types_and_color_alpha_default() {
        let src = "// @param tint: Color = (1.0, 0.2, 0.3)\n\
                   // @param gain: FLOAT = 2.0\n\
                   // @param steps: Int = 3\n\
                   // @param vec_raw: VEC4 = (0.1, 0.2, 0.3)\n";
        let params = parse_wgsl_params(src);
        assert_eq!(params.len(), 4);
        assert_eq!(params[0].kind, ParamKind::Vec4);
        assert_eq!(params[0].default_nums, vec![1.0, 0.2, 0.3, 1.0]);
        assert_eq!(params[1].kind, ParamKind::Float);
        assert_eq!(params[2].kind, ParamKind::Int);
        assert_eq!(params[3].kind, ParamKind::Vec4);
        assert_eq!(params[3].default_nums, vec![0.1, 0.2, 0.3, 0.0]);
    }
}
