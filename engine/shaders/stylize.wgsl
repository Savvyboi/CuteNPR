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

fn kuwahara_4q(coord: vec2<i32>, dims: vec2<i32>, radius: i32) -> vec3<f32> {
    let r = clamp(radius, 1, 5);
    var mean = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    var sq = array<vec3<f32>, 4>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    let count = f32((r + 1) * (r + 1));

    for (var dy: i32 = 0; dy <= r; dy = dy + 1) {
        for (var dx: i32 = 0; dx <= r; dx = dx + 1) {
            let c0 = load_col(coord + vec2<i32>(-dx, -dy), dims);
            let c1 = load_col(coord + vec2<i32>(dx, -dy), dims);
            let c2 = load_col(coord + vec2<i32>(-dx, dy), dims);
            let c3 = load_col(coord + vec2<i32>(dx, dy), dims);
            mean[0] += c0; sq[0] += c0 * c0;
            mean[1] += c1; sq[1] += c1 * c1;
            mean[2] += c2; sq[2] += c2 * c2;
            mean[3] += c3; sq[3] += c3 * c3;
        }
    }

    var best_col = load_col(coord, dims);
    var best_var = 1e9;
    for (var q: i32 = 0; q < 4; q = q + 1) {
        let m = mean[q] / count;
        let v = max(sq[q] / count - m * m, vec3<f32>(0.0));
        let variance = v.r + v.g + v.b;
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
        // Painterly Kuwahara + subtle canvas grain
        let k_col = kuwahara_4q(coord, dims, i32(round(params.radius)));
        let grain = (hash21(vec2<f32>(coord) * 0.75) - 0.5) * 0.05;
        rgb = mix(rgb, k_col, params.strength) * params.paper_tint.rgb + grain;
    } else if params.mode == 2u && rev_z > 0.00001 {
        // Ink & Hatch using triplanar + screen-compensated stroke anchoring
        let view_pos = reconstruct_view_pos(in.uv, rev_z, cam.inv_proj);
        let view_n = normalize(textureLoad(g_normal, coord, 0).xyz);
        let inv_view = transpose(mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz));
        let world_pos = cam.camera_pos.xyz + inv_view * view_pos;
        let world_n = normalize(inv_view * view_n);
        let sh = textureLoad(shadow_mask, coord, 0).z;
        let lum = dot(rgb, vec3<f32>(0.299, 0.587, 0.114)) * mix(0.45, 1.0, sh);
        let hatch = screen_compensated_hatch(world_pos, world_n, max(-view_pos.z, 0.2), lum, params.scale);
        let paper = params.paper_tint.rgb * (0.96 + 0.04 * hash21(vec2<f32>(coord)));
        let ink_col = paper * mix(1.0, hatch, params.strength);
        rgb = mix(rgb * hatch, ink_col, 0.65);
    } else if params.mode == 3u && rev_z > 0.00001 {
        // Halftone screen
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
