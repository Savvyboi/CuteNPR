// @node_name: "Stylized Bloom"
// @category: "Post"
// @param threshold: float = 0.85 [0.2, 2.0]
// @param intensity: float = 0.65 [0.0, 2.0]
// @param radius: float = 4.0 [1.0, 10.0]
// @param tint: color = (1.0, 0.95, 0.88, 1.0)

fn bloom_sample(c: vec2<i32>, dims: vec2<i32>, thresh: f32) -> vec3<f32> {
    let col = textureLoad(input_color, clamp(c, vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb;
    let lum = max(col.r, max(col.g, col.b));
    let soft = clamp((lum - thresh + 0.15) / 0.30, 0.0, 1.0);
    let knee = soft * soft * 0.15;
    let contrib = max(lum - thresh, 0.0) + knee;
    return col * (contrib / max(lum, 1e-4));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(input_color));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(input_color, coord, 0);

    let res_scale = clamp(cam.resolution_info.y / 480.0, 0.5, 2.5);
    let r = max(1.0, params.radius * res_scale);
    let r_inner = i32(round(r * 0.5));
    let r_outer = i32(round(r));

    // 13-tap dual-ring bloom kernel
    var acc = bloom_sample(coord, dims, params.threshold) * 2.0;
    acc += bloom_sample(coord + vec2<i32>( r_inner, 0), dims, params.threshold);
    acc += bloom_sample(coord + vec2<i32>(-r_inner, 0), dims, params.threshold);
    acc += bloom_sample(coord + vec2<i32>(0,  r_inner), dims, params.threshold);
    acc += bloom_sample(coord + vec2<i32>(0, -r_inner), dims, params.threshold);

    let d_in = max(1, i32(round(f32(r_inner) * 0.7071)));
    acc += bloom_sample(coord + vec2<i32>( d_in,  d_in), dims, params.threshold) * 0.85;
    acc += bloom_sample(coord + vec2<i32>(-d_in,  d_in), dims, params.threshold) * 0.85;
    acc += bloom_sample(coord + vec2<i32>( d_in, -d_in), dims, params.threshold) * 0.85;
    acc += bloom_sample(coord + vec2<i32>(-d_in, -d_in), dims, params.threshold) * 0.85;

    acc += bloom_sample(coord + vec2<i32>( r_outer, 0), dims, params.threshold) * 0.65;
    acc += bloom_sample(coord + vec2<i32>(-r_outer, 0), dims, params.threshold) * 0.65;
    acc += bloom_sample(coord + vec2<i32>(0,  r_outer), dims, params.threshold) * 0.65;
    acc += bloom_sample(coord + vec2<i32>(0, -r_outer), dims, params.threshold) * 0.65;

    let bloom = (acc / 12.0) * params.tint.rgb * (params.intensity * params.tint.a);
    return vec4<f32>(base.rgb + bloom, base.a);
}
