// Uses structs from common.wgsl

struct InstanceUniform {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    ids: vec4<u32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(2) var<storage, read> instances: array<InstanceUniform>;
@group(1) @binding(0) var albedo_tex: texture_2d<f32>;
@group(1) @binding(1) var albedo_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) view_pos: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) inst_idx: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) inst_idx: u32) -> VsOut {
    let inst = instances[inst_idx];
    let wp = inst.model * vec4<f32>(in.pos, 1.0);
    let vp = cam.view * wp;
    let wn = safe_normalize((inst.normal_mat * vec4<f32>(in.normal, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));
    let vn = safe_normalize((cam.view * vec4<f32>(wn, 0.0)).xyz, vec3<f32>(0.0, 0.0, 1.0));

    var out: VsOut;
    out.pos = cam.view_proj * wp;
    out.view_normal = vn;
    out.view_pos = vp.xyz;
    out.uv = in.uv;
    out.inst_idx = inst_idx;
    return out;
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let inst = instances[in.inst_idx];
    let mat = materials[inst.ids.y];
    let tex_uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let tex_s = textureSample(albedo_tex, albedo_sampler, tex_uv);

    let base_rgb = mat.base_color.rgb * select(vec3<f32>(1.0), tex_s.rgb, mat.flags.w > 0.5);
    let base_alpha = mat.surface_params.z * select(1.0, tex_s.a, mat.flags.w > 0.5);
    if base_alpha <= 0.001 {
        discard;
    }

    var n = safe_normalize(in.view_normal, vec3<f32>(0.0, 0.0, 1.0));
    if !is_front {
        n = -n;
    }
    let v = view_dir_from_pos(in.view_pos, cam.near_far_ortho_jitter.z);
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 2.2);
    let rim = smoothstep(0.32, 0.65, fresnel);
    let glint = smoothstep(0.88, 0.96, max(dot(reflect(-v, n), normalize(vec3<f32>(0.4, 0.7, 0.5))), 0.0));
    let emission = mat.emission_color_strength.rgb * mat.emission_color_strength.w;
    let lit = base_rgb * (0.72 + 0.28 * max(n.y, 0.0)) + mat.rim_color.rgb * (rim * 0.7 + glint * 0.65) + emission;
    let alpha_mask = smoothstep(0.0, 0.1, base_alpha);
    let out_alpha = clamp(base_alpha + (rim * 0.35 + glint * 0.25) * alpha_mask, 0.0, 0.96);
    return vec4<f32>(lit, out_alpha);
}
