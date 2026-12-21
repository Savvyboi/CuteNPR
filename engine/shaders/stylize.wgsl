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

fn kuwahara_4q(coord: vec2<i32>, dims: vec2<i32>, radius: i32, center_d: f32) -> vec3<f32> {
    let r = clamp(radius, 1, 5);
    let center_col = load_col(coord, dims);
    var mean = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var sq = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var w = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let max_count = f32((r + 1) * (r + 1));

    for (var dy: i32 = 0; dy <= r; dy = dy + 1) {
        for (var dx: i32 = 0; dx <= r; dx = dx + 1) {
            let p0 = coord + vec2<i32>(-dx, -dy);
            if same_surface(p0, dims, center_d) {
                let c0 = load_col(p0, dims);
                mean[0] += c0; sq[0] += c0 * c0; w[0] += 1.0;
            }
            let p1 = coord + vec2<i32>(dx, -dy);
            if same_surface(p1, dims, center_d) {
                let c1 = load_col(p1, dims);
                mean[1] += c1; sq[1] += c1 * c1; w[1] += 1.0;
            }
            let p2 = coord + vec2<i32>(-dx, dy);
            if same_surface(p2, dims, center_d) {
                let c2 = load_col(p2, dims);
                mean[2] += c2; sq[2] += c2 * c2; w[2] += 1.0;
            }
            let p3 = coord + vec2<i32>(dx, dy);
            if same_surface(p3, dims, center_d) {
                let c3 = load_col(p3, dims);
                mean[3] += c3; sq[3] += c3 * c3; w[3] += 1.0;
            }
        }
    }

    var best_col = center_col;
    var best_var = 1e9;
    for (var q: i32 = 0; q < 4; q = q + 1) {
        if w[q] < 1.0 {
            continue;
        }
        let m = mean[q] / w[q];
        let v = max(sq[q] / w[q] - m * m, vec3<f32>(0.0));
        let variance = v.r + v.g + v.b + (max_count - w[q]) * 0.0005;
        if variance < best_var {
            best_var = variance;
            best_col = m;
        }
    }
    return best_col;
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
        let k_col = kuwahara_4q(coord, dims, i32(round(params.radius)), center_d);
        let grain = (hash21(vec2<f32>(coord) * 0.75) - 0.5) * 0.04;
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
        let lum = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
        let p = vec2<f32>(coord) / max(params.scale, 2.0);
        let cell = fract(p) - 0.5;
        let dot_mask = step(length(cell), (1.0 - lum) * 0.55);
        rgb = mix(rgb, rgb * 0.35, dot_mask * params.strength);
    } else {
        rgb = rgb * params.paper_tint.rgb;
    }

    return vec4<f32>(rgb, base.a);
}
