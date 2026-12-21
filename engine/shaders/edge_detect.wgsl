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

// 8-neighbor ID ring returning (anti-aliased coverage, touches_sky).
fn id_ring_coverage(c: vec2<i32>, dims: vec2<i32>, r: i32, id_c: vec2<u32>) -> vec2<f32> {
    let id_l  = load_id(c + vec2<i32>(-r, 0), dims);
    let id_r  = load_id(c + vec2<i32>(r, 0), dims);
    let id_t  = load_id(c + vec2<i32>(0, -r), dims);
    let id_b  = load_id(c + vec2<i32>(0, r), dims);
    let id_tl = load_id(c + vec2<i32>(-r, -r), dims);
    let id_tr = load_id(c + vec2<i32>(r, -r), dims);
    let id_bl = load_id(c + vec2<i32>(-r, r), dims);
    let id_br = load_id(c + vec2<i32>(r, r), dims);

    let card_diff = f32(u32(any(id_c != id_l)) + u32(any(id_c != id_r)) + u32(any(id_c != id_t)) + u32(any(id_c != id_b)));
    let diag_diff = f32(u32(any(id_c != id_tl)) + u32(any(id_c != id_tr)) + u32(any(id_c != id_bl)) + u32(any(id_c != id_br)));
    let raw_w = card_diff + 0.5 * diag_diff;
    let cov = smoothstep(0.25, 1.65, raw_w);

    let touches_sky = select(
        0.0,
        1.0,
        id_l.x == 0u || id_r.x == 0u || id_t.x == 0u || id_b.x == 0u
            || id_tl.x == 0u || id_tr.x == 0u || id_bl.x == 0u || id_br.x == 0u
    );
    return vec2<f32>(cov, touches_sky);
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
    let center_nc = textureLoad(g_normal, c, 0);
    let center_n = safe_normalize(center_nc.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let curvature = center_nc.w;
    let view_pos = reconstruct_view_pos(center_uv, center_rev, cam.inv_proj);
    let view_dir = view_dir_from_pos(view_pos, cam.near_far_ortho_jitter.z);
    let ndotv = clamp(abs(dot(center_n, view_dir)), 0.05, 1.0);
    // Perspective foreshortening inflates dZ/dy by ~1/ndotv on receding flat planes.
    let grazing_comp = pow(ndotv, 1.25);

    // Variable artistic line weight: richer in shadows/creases, tapered on lit highlights.
    let base_lum = clamp(dot(base.rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    let shadow_weight = mix(1.22, 0.88, smoothstep(0.12, 0.72, base_lum));
    let curv_weight = mix(0.92, 1.15, smoothstep(0.05, 0.60, curvature));
    let weight_mod = clamp(shadow_weight * curv_weight, 0.72, 1.28);

    // Distance- and resolution-compensated kernel offset
    let res_scale = clamp(cam.resolution_info.y / 480.0, 0.5, 2.5);
    let dist_comp = clamp(4.0 / max(center_d, 1.0), 0.72, 1.45);
    let eff_thickness = params.line_thickness * dist_comp * res_scale * weight_mod;
    let step_px = max(1, i32(round(clamp(eff_thickness, 0.8, 3.0))));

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

    // Sub-pixel anti-aliased 8-neighbor ID silhouette coverage.
    let id_c = load_id(c, dims);
    let ring1 = id_ring_coverage(c, dims, 1, id_c);
    var cov = ring1.x;
    var touches_sky = ring1.y;
    if eff_thickness > 1.05 {
        let r_outer = max(2, i32(ceil(eff_thickness)));
        let ring2 = id_ring_coverage(c, dims, r_outer, id_c);
        cov = max(cov, ring2.x * clamp(eff_thickness - 1.0, 0.0, 1.0));
        touches_sky = max(touches_sky, ring2.y);
    }
    // Fade distant grazing floor/sky horizon stripe while keeping hero objects crisp.
    let horizon_fade = select(
        1.0,
        clamp(smoothstep(0.18, 0.42, ndotv) + (1.0 - smoothstep(8.0, 12.5, center_d)), 0.0, 1.0),
        touches_sky > 0.5
    );
    let id_diff = cov * params.id_weight * horizon_fade;

    let d_mask = smoothstep(params.depth_threshold, params.depth_threshold * 2.0, edge_d);
    let n_mask = smoothstep(params.normal_threshold, params.normal_threshold * 1.8, edge_n);
    let edge = clamp(max(max(d_mask, n_mask), id_diff), 0.0, 1.0);

    var outline_col = params.outline_color;
    var has_override = false;
    if id_c.x != 0u {
        let mat = materials[min(id_c.y, arrayLength(&materials) - 1u)];
        if mat.override_flags.x > 0.5 {
            outline_col = mat.outline_color;
            has_override = true;
        }
    }
    // Subtly harmonize non-override ink color with local surface hue; keep explicit overrides verbatim.
    let outline_rgb = select(
        mix(outline_col.rgb, base.rgb * 0.14, 0.14),
        outline_col.rgb,
        has_override
    );
    let alpha_taper = select(
        clamp(mix(0.84, 1.05, (weight_mod - 0.72) / 0.56), 0.82, 1.0),
        1.0,
        has_override
    );
    let out_rgb = mix(base.rgb, outline_rgb, clamp(edge * outline_col.a * alpha_taper, 0.0, 1.0));

    var out: EdgeOut;
    out.color = vec4<f32>(out_rgb, base.a);
    out.edge_mask = vec4<f32>(edge, d_mask, n_mask, 1.0);
    return out;
}
