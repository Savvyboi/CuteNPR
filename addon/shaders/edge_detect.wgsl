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

fn load_depth_lin(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    let rz = textureLoad(g_depth, c, 0);
    let uv = (vec2<f32>(c) + 0.5) / vec2<f32>(dims);
    return linearize_view_depth(uv, rz, cam.inv_proj);
}

fn load_normal(coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let c = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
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
    let center_d = load_depth_lin(c, dims);

    // Distance- and resolution-compensated kernel offset
    let res_scale = clamp(cam.resolution_info.y / 480.0, 0.5, 2.5);
    let dist_comp = clamp(4.0 / max(center_d, 1.0), 0.75, 1.5);
    let step_px = max(1, i32(round(params.line_thickness * dist_comp * res_scale)));

    let d_tl = load_depth_lin(c + vec2<i32>(-step_px, -step_px), dims);
    let d_t  = load_depth_lin(c + vec2<i32>(0, -step_px), dims);
    let d_tr = load_depth_lin(c + vec2<i32>(step_px, -step_px), dims);
    let d_l  = load_depth_lin(c + vec2<i32>(-step_px, 0), dims);
    let d_r  = load_depth_lin(c + vec2<i32>(step_px, 0), dims);
    let d_bl = load_depth_lin(c + vec2<i32>(-step_px, step_px), dims);
    let d_b  = load_depth_lin(c + vec2<i32>(0, step_px), dims);
    let d_br = load_depth_lin(c + vec2<i32>(step_px, step_px), dims);

    let gx_d = (d_tr + 2.0 * d_r + d_br) - (d_tl + 2.0 * d_l + d_bl);
    let gy_d = (d_bl + 2.0 * d_b + d_br) - (d_tl + 2.0 * d_t + d_tr);
    let edge_d = sqrt(gx_d * gx_d + gy_d * gy_d) / max(center_d * 0.35, 0.25);

    let n_tl = load_normal(c + vec2<i32>(-step_px, -step_px), dims);
    let n_tr = load_normal(c + vec2<i32>(step_px, -step_px), dims);
    let n_bl = load_normal(c + vec2<i32>(-step_px, step_px), dims);
    let n_br = load_normal(c + vec2<i32>(step_px, step_px), dims);
    let edge_n = length(n_tr - n_bl) + length(n_tl - n_br);

    let id_c = load_id(c, dims);
    let id_r = load_id(c + vec2<i32>(step_px, 0), dims);
    let id_b = load_id(c + vec2<i32>(0, step_px), dims);
    let id_diff = f32(
        u32(any(id_c != id_r)) + u32(any(id_c != id_b))
    ) * 0.5 * params.id_weight;

    let d_mask = smoothstep(params.depth_threshold, params.depth_threshold * 2.0, edge_d);
    let n_mask = smoothstep(params.normal_threshold, params.normal_threshold * 1.8, edge_n);
    let edge = clamp(max(max(d_mask, n_mask), id_diff), 0.0, 1.0);

    var sample_id = id_c;
    if sample_id.x == 0u {
        if id_r.x != 0u {
            sample_id = id_r;
        } else {
            sample_id = id_b;
        }
    }
    var outline_col = params.outline_color;
    if sample_id.x != 0u {
        let mat = materials[min(sample_id.y, arrayLength(&materials) - 1u)];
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
