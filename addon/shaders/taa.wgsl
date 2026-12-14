// Temporal Anti-Aliasing with YCoCg variance-guided neighborhood clamping.

struct TaaParams {
    blend_factor: f32,
    history_valid: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: TaaParams;
@group(0) @binding(1) var curr_tex: texture_2d<f32>;
@group(0) @binding(2) var history_tex: texture_2d<f32>;
@group(0) @binding(3) var motion_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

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

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    let y = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
    let co = 0.5 * c.r - 0.5 * c.b;
    let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let tmp = c.x - c.z;
    return vec3<f32>(tmp + c.y, c.x + c.z, tmp - c.y);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(curr_tex));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let curr = textureLoad(curr_tex, coord, 0);

    if params.history_valid < 0.5 || params.blend_factor <= 0.001 {
        return curr;
    }

    let vel = textureLoad(motion_tex, coord, 0).xy;
    let prev_uv = in.uv - vel;
    if prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0 {
        return curr;
    }

    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let nc = clamp(coord + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
            let s = rgb_to_ycocg(textureLoad(curr_tex, nc, 0).rgb);
            m1 += s;
            m2 += s * s;
        }
    }
    let mean = m1 / 9.0;
    let std_dev = sqrt(max(m2 / 9.0 - mean * mean, vec3<f32>(0.0)));
    let box_min = mean - 1.15 * std_dev;
    let box_max = mean + 1.15 * std_dev;

    let hist_raw = textureSampleLevel(history_tex, linear_sampler, prev_uv, 0.0);
    let hist_ycocg = clamp(rgb_to_ycocg(hist_raw.rgb), box_min, box_max);
    let hist_clamped = max(ycocg_to_rgb(hist_ycocg), vec3<f32>(0.0));

    let blended = mix(curr.rgb, hist_clamped, params.blend_factor);
    return vec4<f32>(blended, curr.a);
}
