// Uses structs and helpers prepended from common.wgsl

struct StylizeParams {
    mode: u32, // 0=passthrough/grade, 1=kuwahara, 2=hatching, 3=halftone
    radius: f32,
    strength: f32,
    scale: f32,
    paper_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<uniform> params: StylizeParams;
@group(0) @binding(2) var input_color: texture_2d<f32>;
@group(0) @binding(3) var shadow_mask: texture_2d<f32>;
@group(0) @binding(4) var g_normal: texture_2d<f32>;
@group(0) @binding(5) var g_depth: texture_depth_2d;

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

fn load_col(c: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let cl = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(input_color, cl, 0).rgb;
}

fn same_surface(c: vec2<i32>, dims: vec2<i32>, center_d: f32) -> bool {
    let cl = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    let rz = textureLoad(g_depth, cl, 0);
    if rz <= 0.00001 {
        return false;
    }
    let uv = (vec2<f32>(cl) + 0.5) / vec2<f32>(dims);
    let nd = linearize_view_depth(uv, rz, cam.inv_proj);
    return abs(nd - center_d) <= max(center_d * 0.15, 0.30);
}

fn safe_normalize2(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), l2 > 1e-10);
}

fn load_col_same(c: vec2<i32>, dims: vec2<i32>, center_d: f32, fallback: vec3<f32>) -> vec3<f32> {
    if !same_surface(c, dims, center_d) {
        return fallback;
    }
    return load_col(c, dims);
}

// Compute contour-following tangent & anisotropy via a surface-safe luminance structure tensor.
fn compute_brush_frame(
    coord: vec2<i32>,
    dims: vec2<i32>,
    center_d: f32,
    center_col: vec3<f32>,
    view_n: vec3<f32>,
) -> vec4<f32> {
    let luma_w = vec3<f32>(0.299, 0.587, 0.114);
    let l_tl = dot(load_col_same(coord + vec2<i32>(-1, -1), dims, center_d, center_col), luma_w);
    let l_t  = dot(load_col_same(coord + vec2<i32>( 0, -1), dims, center_d, center_col), luma_w);
    let l_tr = dot(load_col_same(coord + vec2<i32>( 1, -1), dims, center_d, center_col), luma_w);
    let l_l  = dot(load_col_same(coord + vec2<i32>(-1,  0), dims, center_d, center_col), luma_w);
    let l_r  = dot(load_col_same(coord + vec2<i32>( 1,  0), dims, center_d, center_col), luma_w);
    let l_bl = dot(load_col_same(coord + vec2<i32>(-1,  1), dims, center_d, center_col), luma_w);
    let l_b  = dot(load_col_same(coord + vec2<i32>( 0,  1), dims, center_d, center_col), luma_w);
    let l_br = dot(load_col_same(coord + vec2<i32>( 1,  1), dims, center_d, center_col), luma_w);

    let gx = (l_tr + 2.0 * l_r + l_br) - (l_tl + 2.0 * l_l + l_bl);
    let gy = (l_bl + 2.0 * l_b + l_br) - (l_tl + 2.0 * l_t + l_tr);
    let e_xx = gx * gx;
    let f_xy = gx * gy;
    let g_yy = gy * gy;

    let disc = sqrt(max((e_xx - g_yy) * (e_xx - g_yy) + 4.0 * f_xy * f_xy, 0.0));
    let l1 = 0.5 * (e_xx + g_yy + disc);
    let l2 = 0.5 * (e_xx + g_yy - disc);
    let energy = l1 + l2;
    let aniso = select(0.0, (l1 - l2) / energy, energy > 1e-6);

    let phi_grad = 0.5 * atan2(2.0 * f_xy, e_xx - g_yy) + 1.5707963;
    let t_grad = vec2<f32>(cos(phi_grad), sin(phi_grad));
    let t_norm = safe_normalize2(vec2<f32>(-view_n.y, view_n.x), vec2<f32>(1.0, 0.0));
    let grad_conf = smoothstep(0.0004, 0.012, energy);
    let t_dir = safe_normalize2(mix(t_norm, t_grad, grad_conf), vec2<f32>(1.0, 0.0));
    let eff_aniso = clamp(mix(0.30, aniso, grad_conf), 0.15, 0.85);
    return vec4<f32>(t_dir.x, t_dir.y, eff_aniso, 0.0);
}

// Single-pass depth-aware 8-sector elliptical Anisotropic Kuwahara filter.
fn kuwahara_anisotropic(
    coord: vec2<i32>,
    dims: vec2<i32>,
    radius: i32,
    center_d: f32,
    center_col: vec3<f32>,
    frame: vec4<f32>,
) -> vec3<f32> {
    let r = clamp(radius, 1, 5);
    let cos_p = frame.x;
    let sin_p = frame.y;
    let aniso = frame.z;
    let major_r = f32(r) * (1.0 + aniso);
    let minor_r = max(1.0, f32(r) / (1.0 + aniso));

    var mean = array<vec3<f32>, 8>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    var sq = array<vec3<f32>, 8>(
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
    );
    var wsum = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            let fdx = f32(dx);
            let fdy = f32(dy);
            let tx = fdx * cos_p + fdy * sin_p;
            let ty = -fdx * sin_p + fdy * cos_p;
            let sx = tx / major_r;
            let sy = ty / minor_r;
            let r2 = sx * sx + sy * sy;
            if r2 > 1.0 {
                continue;
            }
            let p = coord + vec2<i32>(dx, dy);
            if !same_surface(p, dims, center_d) {
                continue;
            }
            let col = load_col(p, dims);
            let col2 = col * col;
            let gw = exp(-1.6 * r2);

            let ang = atan2(sy, sx) + 3.14159265;
            let s0 = clamp(i32(floor(ang * 1.27323954)), 0, 7);
            let s_prev = (s0 + 7) & 7;
            let s_next = (s0 + 1) & 7;
            let ow = gw * 0.28;

            mean[s0] += col * gw;
            sq[s0] += col2 * gw;
            wsum[s0] += gw;

            mean[s_prev] += col * ow;
            sq[s_prev] += col2 * ow;
            wsum[s_prev] += ow;

            mean[s_next] += col * ow;
            sq[s_next] += col2 * ow;
            wsum[s_next] += ow;
        }
    }

    var final_num = vec3<f32>(0.0);
    var final_den = 0.0;
    for (var s: i32 = 0; s < 8; s = s + 1) {
        if wsum[s] > 1e-4 {
            let m = mean[s] / wsum[s];
            let v = max(sq[s] / wsum[s] - m * m, vec3<f32>(0.0));
            let std_dev = sqrt(v.r + v.g + v.b);
            let sw = pow(1.0 / (1.0 + 16.0 * std_dev), 4.0) * min(wsum[s], 1.5);
            final_num += m * sw;
            final_den += sw;
        }
    }
    return select(center_col, final_num / final_den, final_den > 1e-5);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(input_color));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(input_color, coord, 0);
    let rev_z = textureLoad(g_depth, coord, 0);

    var rgb = base.rgb;
    if params.mode == 1u && rev_z > 0.00001 {
        let center_uv = (vec2<f32>(coord) + 0.5) / vec2<f32>(dims);
        let center_d = linearize_view_depth(center_uv, rev_z, cam.inv_proj);
        let view_n = safe_normalize(textureLoad(g_normal, coord, 0).xyz, vec3<f32>(0.0, 0.0, 1.0));
        let frame = compute_brush_frame(coord, dims, center_d, base.rgb, view_n);
        let k_col = kuwahara_anisotropic(coord, dims, i32(round(params.radius)), center_d, base.rgb, frame);
        let fc = vec2<f32>(coord);
        let u_b = fc.x * frame.x + fc.y * frame.y;
        let v_b = -fc.x * frame.y + fc.y * frame.x;
        let grain = (hash21(vec2<f32>(floor(u_b * 0.25), floor(v_b * 0.9))) - 0.5) * 0.035;
        rgb = mix(rgb, k_col, params.strength) * params.paper_tint.rgb + grain;
    } else if params.mode == 2u && rev_z > 0.00001 {
        let view_pos = reconstruct_view_pos(in.uv, rev_z, cam.inv_proj);
        let view_n = safe_normalize(textureLoad(g_normal, coord, 0).xyz, vec3<f32>(0.0, 0.0, 1.0));
        let inv_view = transpose(mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz));
        let world_pos = cam.camera_pos.xyz + inv_view * view_pos;
        let world_n = safe_normalize(inv_view * view_n, vec3<f32>(0.0, 0.0, 1.0));
        let sh = textureLoad(shadow_mask, coord, 0).z;
        let base_lum = clamp(dot(rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
        // Keep lit flat/midtone paper clean; drive crisp cross-hatching into self & cast shadows.
        let tone = clamp(mix(0.10 + base_lum * 0.25, 0.90 + base_lum * 0.10, smoothstep(0.05, 0.48, sh)), 0.0, 1.0);
        let hatch = screen_compensated_hatch(world_pos, world_n, max(-view_pos.z, 0.5), tone, params.scale);
        let paper = params.paper_tint.rgb * (0.985 + 0.015 * hash21(vec2<f32>(coord)));
        let ink_base = mix(paper * 0.92, rgb * 0.95, 0.45);
        rgb = ink_base * mix(1.0, hatch, params.strength);
    } else if params.mode == 3u && rev_z > 0.00001 {
        let sh = textureLoad(shadow_mask, coord, 0).z;
        let base_lum = clamp(dot(rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
        let tone = clamp(mix(base_lum * 0.45, 0.78 + base_lum * 0.22, smoothstep(0.08, 0.72, sh)), 0.0, 1.0);
        let cell_px = max(params.scale, 3.0) * clamp(cam.resolution_info.y / 480.0, 0.75, 2.0);
        let fc = vec2<f32>(coord);
        let rot_p = vec2<f32>(fc.x * 0.70710678 - fc.y * 0.70710678, fc.x * 0.70710678 + fc.y * 0.70710678) / cell_px;
        let dist = length(fract(rot_p) - 0.5);
        let dot_r = clamp((0.82 - tone) * 0.62, 0.0, 0.46);
        let aa = 1.1 / cell_px;
        let dot_cov = (1.0 - smoothstep(dot_r - aa, dot_r + aa, dist)) * step(0.03, dot_r);
        let paper = params.paper_tint.rgb * (0.985 + 0.015 * hash21(fc));
        let base_tint = mix(paper, rgb * 1.05, 0.52);
        let ink_col = vec3<f32>(0.08, 0.07, 0.11);
        rgb = mix(base_tint, ink_col, dot_cov * params.strength * 0.85);
    } else {
        rgb = rgb * params.paper_tint.rgb;
    }

    return vec4<f32>(rgb, base.a);
}
