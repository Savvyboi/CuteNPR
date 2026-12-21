struct CameraUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    unjittered_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    near_far_ortho_jitter: vec4<f32>,
    resolution_info: vec4<f32>,
    world_bg: vec4<f32>,
};

struct InstanceUniform {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    ids: vec4<u32>, // obj_id, mat_slot, mat_id_low, alpha_mode
};

struct MaterialGpu {
    base_color: vec4<f32>,
    emission_color_strength: vec4<f32>,
    shadow_tint: vec4<f32>,
    rim_color: vec4<f32>,
    outline_color: vec4<f32>,
    surface_params: vec4<f32>, // roughness, metallic, alpha, alpha_clip_threshold
    npr_params: vec4<f32>,
    flags: vec4<f32>,          // cel_bands, cel_smoothness, alpha_mode, has_texture
    override_flags: vec4<f32>, // use_override (0/1), reserved...
};

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), l2 > 1e-10);
}

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(0) @binding(1)
var<storage, read> materials: array<MaterialGpu>;

@group(0) @binding(2)
var<storage, read> instances: array<InstanceUniform>;

@group(1) @binding(0)
var albedo_tex: texture_2d<f32>;

@group(1) @binding(1)
var albedo_sampler: sampler;

@group(1) @binding(2)
var normal_tex: texture_2d<f32>;

@group(1) @binding(3)
var roughness_tex: texture_2d<f32>;

@group(1) @binding(4)
var metallic_tex: texture_2d<f32>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) curr_clip: vec4<f32>,
    @location(3) prev_clip: vec4<f32>,
    @location(4) @interpolate(flat) inst_idx: u32,
    @location(5) view_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) inst_idx: u32) -> VsOut {
    let inst = instances[inst_idx];
    let world_pos = inst.model * vec4<f32>(in.pos, 1.0);
    let prev_world = inst.prev_model * vec4<f32>(in.pos, 1.0);

    let world_n = safe_normalize((inst.normal_mat * vec4<f32>(in.normal, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));
    let view_n = safe_normalize((cam.view * vec4<f32>(world_n, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));

    var out: VsOut;
    out.pos = cam.view_proj * world_pos;
    out.view_normal = view_n;
    out.uv = in.uv;
    out.curr_clip = cam.unjittered_view_proj * world_pos;
    out.prev_clip = cam.prev_view_proj * prev_world;
    out.inst_idx = inst_idx;
    out.view_pos = (cam.view * world_pos).xyz;
    return out;
}

struct GBufferOut {
    @location(0) albedo: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) ids: vec2<u32>,
    @location(3) motion: vec2<f32>,
    @location(4) surface: vec2<f32>,
};

fn perturb_normal(n: vec3<f32>, view_pos: vec3<f32>, uv: vec2<f32>, map_n: vec3<f32>) -> vec3<f32> {
    let dp1 = dpdx(view_pos);
    let dp2 = dpdy(view_pos);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if abs(det) < 1e-10 {
        return n;
    }
    let sgn = select(-1.0, 1.0, det >= 0.0);
    let t_raw = (dp1 * duv2.y - dp2 * duv1.y) * sgn;
    let b_raw = (dp2 * duv1.x - dp1 * duv2.x) * sgn;
    let t = safe_normalize(t_raw - n * dot(n, t_raw), vec3<f32>(1.0, 0.0, 0.0));
    let b = safe_normalize(b_raw - n * dot(n, b_raw), vec3<f32>(0.0, 1.0, 0.0));
    return safe_normalize(t * map_n.x + b * map_n.y + n * map_n.z, n);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> GBufferOut {
    let inst = instances[in.inst_idx];
    let mat = materials[inst.ids.y];
    let tex_uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    // Sample all textures unconditionally in uniform control flow for implicit derivatives.
    let tex_sample = textureSample(albedo_tex, albedo_sampler, tex_uv);
    let norm_sample = textureSample(normal_tex, albedo_sampler, tex_uv);
    let rough_sample = textureSample(roughness_tex, albedo_sampler, tex_uv);
    let metal_sample = textureSample(metallic_tex, albedo_sampler, tex_uv);

    let base_rgb = mat.base_color.rgb * select(vec3<f32>(1.0), tex_sample.rgb, mat.flags.w > 0.5);
    let alpha = mat.surface_params.z * select(1.0, tex_sample.a, mat.flags.w > 0.5);

    var n = safe_normalize(in.view_normal, vec3<f32>(0.0, 0.0, 1.0));
    if !is_front {
        n = -n;
    }
    let nm_raw = vec3<f32>((norm_sample.xy * 2.0 - 1.0) * mat.override_flags.y, norm_sample.z * 2.0 - 1.0);
    let nm_pert = perturb_normal(n, in.view_pos, in.uv, safe_normalize(nm_raw, vec3<f32>(0.0, 0.0, 1.0)));
    n = select(n, nm_pert, mat.override_flags.y > 0.001);

    let dnx = dpdx(n);
    let dny = dpdy(n);
    let curvature = clamp(length(dnx) + length(dny), 0.0, 4.0);

    if inst.ids.w == 1u && alpha < mat.surface_params.w {
        discard;
    }

    var motion = vec2<f32>(2.0, 2.0);
    if in.prev_clip.w > 1e-4 && in.curr_clip.w > 1e-4 {
        let curr_ndc = in.curr_clip.xy / in.curr_clip.w;
        let prev_ndc = in.prev_clip.xy / in.prev_clip.w;
        let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        motion = curr_uv - prev_uv;
    }

    let rough = select(mat.surface_params.x, rough_sample.r, mat.override_flags.z > 0.5);
    let metal = select(mat.surface_params.y, metal_sample.r, mat.override_flags.w > 0.5);

    var out: GBufferOut;
    out.albedo = vec4<f32>(base_rgb, alpha);
    out.normal = vec4<f32>(n, curvature);
    out.ids = vec2<u32>(inst.ids.x, inst.ids.y);
    out.motion = motion;
    out.surface = vec2<f32>(clamp(rough, 0.0, 1.0), clamp(metal, 0.0, 1.0));
    return out;
}
