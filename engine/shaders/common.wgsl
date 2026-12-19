// Shared WGSL types, math, Reversed-Z helpers, cel ramp, and triplanar stroke anchoring.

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

struct MaterialGpu {
    base_color: vec4<f32>,
    emission_color_strength: vec4<f32>,
    shadow_tint: vec4<f32>,
    rim_color: vec4<f32>,
    outline_color: vec4<f32>,
    surface_params: vec4<f32>, // roughness, metallic, alpha, alpha_clip_threshold
    npr_params: vec4<f32>,     // rim_threshold, rim_intensity, spec_threshold, spec_intensity
    flags: vec4<f32>,          // cel_bands, cel_smoothness, alpha_mode, has_texture
    override_flags: vec4<f32>, // use_override (0/1), reserved...
};

struct LightGpu {
    position_kind: vec4<f32>,       // xyz, kind (0=sun,1=point,2=spot,3=area)
    direction_intensity: vec4<f32>, // xyz, intensity
    color_spot_size: vec4<f32>,     // rgb, spot_size_rad
    extra: vec4<f32>,               // spot_blend, cast_shadow, shadow_tile_idx, group_hash
    light_view_proj: mat4x4<f32>,
};

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), l2 > 1e-10);
}

fn view_dir_from_pos(view_pos: vec3<f32>, is_ortho: f32) -> vec3<f32> {
    return select(
        safe_normalize(-view_pos, vec3<f32>(0.0, 0.0, 1.0)),
        vec3<f32>(0.0, 0.0, 1.0),
        is_ortho > 0.5
    );
}

fn reconstruct_view_pos(uv: vec2<f32>, rev_depth: f32, inv_proj: mat4x4<f32>) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let clip = vec4<f32>(ndc_x, ndc_y, rev_depth, 1.0);
    let view = inv_proj * clip;
    return view.xyz / max(view.w, 1e-6);
}

fn linearize_view_depth(uv: vec2<f32>, rev_depth: f32, inv_proj: mat4x4<f32>) -> f32 {
    if rev_depth <= 0.00001 {
        return 10000.0;
    }
    let vp = reconstruct_view_pos(uv, rev_depth, inv_proj);
    return max(-vp.z, 0.0);
}

fn cel_ramp(ndotl: f32, bands: f32, smoothness: f32) -> f32 {
    let s = max(smoothness, 0.005);
    if bands <= 2.0 {
        return smoothstep(0.08 - s, 0.08 + s, ndotl);
    }
    let t = clamp((ndotl + 0.1) / 1.1, 0.0, 1.0);
    let steps = max(bands - 1.0, 1.0);
    let scaled = t * steps;
    let idx = floor(scaled);
    let frac = scaled - idx;
    let edge = smoothstep(0.5 - s, 0.5 + s, frac);
    return clamp((idx + edge) / steps, 0.0, 1.0);
}

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hatch_pattern(uv: vec2<f32>, lum: f32, scale: f32) -> f32 {
    let p = uv * (scale * 2.2);
    let d1 = abs(fract(p.x + p.y) - 0.5) * 2.0;
    let d2 = abs(fract(p.x - p.y) - 0.5) * 2.0;
    let d3 = abs(fract(p.x * 1.414) - 0.5) * 2.0;

    let s1 = 1.0 - smoothstep(0.18, 0.36, d1);
    let s2 = 1.0 - smoothstep(0.18, 0.36, d2);
    let s3 = 1.0 - smoothstep(0.16, 0.32, d3);

    let w1 = smoothstep(0.84, 0.56, lum);
    let w2 = smoothstep(0.58, 0.30, lum);
    let w3 = smoothstep(0.32, 0.10, lum);

    var ink = 1.0;
    ink = min(ink, 1.0 - s1 * w1 * 0.55);
    ink = min(ink, 1.0 - s2 * w2 * 0.68);
    ink = min(ink, 1.0 - s3 * w3 * 0.78);
    return ink;
}

// Triplanar stroke sampling to anchor hatching / grain onto 3D surfaces without swimming.
fn sample_triplanar_stroke(world_pos: vec3<f32>, world_normal: vec3<f32>, lum: f32, scale: f32) -> f32 {
    let w = pow(abs(world_normal), vec3<f32>(4.0));
    let weights = w / max(w.x + w.y + w.z, 1e-4);
    let sx = hatch_pattern(world_pos.yz, lum, scale);
    let sy = hatch_pattern(world_pos.xz, lum, scale);
    let sz = hatch_pattern(world_pos.xy, lum, scale);
    return sx * weights.x + sy * weights.y + sz * weights.z;
}

// Screen-space-compensated octave-blended stroke anchoring for consistent line density across zoom.
fn screen_compensated_hatch(world_pos: vec3<f32>, world_normal: vec3<f32>, view_depth: f32, lum: f32, base_scale: f32) -> f32 {
    let d = max(view_depth, 0.5);
    let lod = max(0.0, log2(d * 0.35));
    let oct0 = floor(lod);
    let blend = smoothstep(0.15, 0.85, fract(lod));
    let s0 = base_scale / exp2(oct0);
    let s1 = s0 * 0.5;
    let h0 = sample_triplanar_stroke(world_pos, world_normal, lum, s0);
    let h1 = sample_triplanar_stroke(world_pos, world_normal, lum, s1);
    return mix(h0, h1, blend);
}
