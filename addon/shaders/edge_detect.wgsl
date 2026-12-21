// Uses structs and helpers prepended from common.wgsl

struct EdgeParams {
    line_thickness: f32,
    depth_threshold: f32,
    normal_threshold: f32,
    id_weight: f32,
    outline_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> params: EdgeParams;
@group(0) @binding(2) var input_color: texture_2d<f32>;
@group(0) @binding(3) var g_normal: texture_2d<f32>;
@group(0) @binding(4) var g_ids: texture_2d<u32>;
@group(0) @binding(5) var g_depth: texture_depth_2d;
@group(0) @binding(6) var<storage, read> materials: array<MaterialGpu>;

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

struct EdgeOut {
    @location(0) color: vec4<f32>,
    @location(1) edge_mask: vec4<f32>,
};

fn load_rev_depth(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(g_depth, c, 0);
}

fn load_depth_fg(coord: vec2<i32>, dims: vec2<i32>, fallback_d: f32) -> f32 {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    let rz = textureLoad(g_depth, c, 0);
    if rz <= 0.00001 {
        return fallback_d;
    }
    let uv = (vec2<f32>(c) + 0.5) / vec2<f32>(dims);
    return linearize_view_depth(uv, rz, cam.inv_proj);
}

fn load_normal_fg(coord: vec2<i32>, dims: vec2<i32>, fallback_n: vec3<f32>) -> vec3<f32> {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    if textureLoad(g_depth, c, 0) <= 0.00001 {
        return fallback_n;
    }
    return textureLoad(g_normal, c, 0).xyz;
}

fn load_id(coord: vec2<i32>, dims: vec2<i32>) -> vec2<u32> {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(g_ids, c, 0).xy;
}

@fragment
fn fs_main(in: VsOut) -> EdgeOut {
    let dims = vec2<i32>(textureDimensions(input_color));
    let c = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(input_color, c, 0);
    let center_rev = load_rev_depth(c, dims);

    // Leave sky/background pixels untouched so outlines never bleed onto sky or transparent film.
    if center_rev <= 0.00001 {
        var sky_out: EdgeOut;
        sky_out.color = base;
        sky_out.edge_mask = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return sky_out;
    }

    let center_uv = (vec2<f32>(c) + 0.5) / vec2<f32>(dims);
    let center_d = linearize_view_depth(center_uv, center_rev, cam.inv_proj);
    let center_n = safe_normalize(textureLoad(g_normal, c, 0).xyz, vec3<f32>(0.0, 0.0, 1.0));
    let view_pos = reconstruct_view_pos(center_uv, center_rev, cam.inv_proj);
    let view_dir = view_dir_from_pos(view_pos, cam.near_far_ortho_jitter.z);
    let ndotv = clamp(abs(dot(center_n, view_dir)), 0.05, 1.0);
    // Perspective foreshortening inflates dZ/dy by ~1/ndotv on receding flat planes.
    let grazing_comp = pow(ndotv, 1.25);

    // Distance- and resolution-compensated kernel offset
    let res_scale = clamp(cam.resolution_info.y / 480.0, 0.5, 2.5);
    let dist_comp = clamp(4.0 / max(center_d, 1.0), 0.75, 1.5);
    let step_px = max(1, i32(round(params.line_thickness * dist_comp * res_scale)));

    let d_tl = load_depth_fg(c + vec2<i32>(-step_px, -step_px), dims, center_d);
    let d_t  = load_depth_fg(c + vec2<i32>(0, -step_px), dims, center_d);
    let d_tr = load_depth_fg(c + vec2<i32>(step_px, -step_px), dims, center_d);
    let d_l  = load_depth_fg(c + vec2<i32>(-step_px, 0), dims, center_d);
    let d_r  = load_depth_fg(c + vec2<i32>(step_px, 0), dims, center_d);
    let d_bl = load_depth_fg(c + vec2<i32>(-step_px, step_px), dims, center_d);
    let d_b  = load_depth_fg(c + vec2<i32>(0, step_px), dims, center_d);
    let d_br = load_depth_fg(c + vec2<i32>(step_px, step_px), dims, center_d);

    let gx_d = (d_tr + 2.0 * d_r + d_br) - (d_tl + 2.0 * d_l + d_bl);
    let gy_d = (d_bl + 2.0 * d_b + d_br) - (d_tl + 2.0 * d_t + d_tr);
    let edge_d = sqrt(gx_d * gx_d + gy_d * gy_d) * grazing_comp / max(center_d * 0.35, 0.25);

    let n_tl = load_normal_fg(c + vec2<i32>(-step_px, -step_px), dims, center_n);
    let n_tr = load_normal_fg(c + vec2<i32>(step_px, -step_px), dims, center_n);
    let n_bl = load_normal_fg(c + vec2<i32>(-step_px, step_px), dims, center_n);
    let n_br = load_normal_fg(c + vec2<i32>(step_px, step_px), dims, center_n);
    let edge_n = length(n_tr - n_bl) + length(n_tl - n_br);

    // 4-neighbor ID silhouette check keeps foreground outlines balanced 360 degrees.
    let id_c = load_id(c, dims);
    let id_l = load_id(c + vec2<i32>(-step_px, 0), dims);
    let id_r = load_id(c + vec2<i32>(step_px, 0), dims);
    let id_t = load_id(c + vec2<i32>(0, -step_px), dims);
    let id_b = load_id(c + vec2<i32>(0, step_px), dims);
    let id_edge_any = any(id_c != id_l) || any(id_c != id_r) || any(id_c != id_t) || any(id_c != id_b);
    let touches_sky = id_l.x == 0u || id_r.x == 0u || id_t.x == 0u || id_b.x == 0u;
    // Fade distant grazing floor/sky horizon stripe while keeping hero objects crisp.
    let horizon_fade = select(
        1.0,
        clamp(smoothstep(0.18, 0.42, ndotv) + (1.0 - smoothstep(8.0, 12.5, center_d)), 0.0, 1.0),
        touches_sky
    );
    let id_diff = select(0.0, params.id_weight * horizon_fade, id_edge_any);

    let d_mask = smoothstep(params.depth_threshold, params.depth_threshold * 2.0, edge_d);
    let n_mask = smoothstep(params.normal_threshold, params.normal_threshold * 1.8, edge_n);
    let edge = clamp(max(max(d_mask, n_mask), id_diff), 0.0, 1.0);

    var outline_col = params.outline_color;
    if id_c.x != 0u {
        let mat = materials[min(id_c.y, arrayLength(&materials) - 1u)];
        if mat.override_flags.x > 0.5 {
            outline_col = mat.outline_color;
        }
    }

    let out_rgb = mix(base.rgb, outline_col.rgb, edge * outline_col.a);

    var out: EdgeOut;
    out.color = vec4<f32>(out_rgb, base.a);
    out.edge_mask = vec4<f32>(edge, d_mask, n_mask, 1.0);
    return out;
}
