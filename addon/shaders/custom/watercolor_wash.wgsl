// @node_name: "Watercolor Wash"
// @category: "Stylize"
// @param edge_darkening: float = 0.55 [0.0, 1.5]
// @param granulation: float = 0.30 [0.0, 1.0]
// @param paper_color: color = (0.98, 0.96, 0.90, 1.0)

fn wc_load_col(c: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    return textureLoad(input_color, clamp(c, vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(input_color));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(input_color, coord, 0);
    let rev_z = textureLoad(g_depth, coord, 0);

    let fc = vec2<f32>(coord);
    let grain_lo = hash21(floor(fc * 0.25));
    let grain_hi = hash21(fc * 0.85);
    let paper_tex = mix(0.92, 1.04, grain_lo * 0.65 + grain_hi * 0.35);

    if rev_z <= 0.00001 {
        let sky = mix(base.rgb, base.rgb * params.paper_color.rgb * paper_tex, 0.35);
        return vec4<f32>(sky, base.a);
    }

    // Soft 5-tap pigment wash
    let c_l = wc_load_col(coord + vec2<i32>(-2, 0), dims);
    let c_r = wc_load_col(coord + vec2<i32>( 2, 0), dims);
    let c_t = wc_load_col(coord + vec2<i32>( 0,-2), dims);
    let c_b = wc_load_col(coord + vec2<i32>( 0, 2), dims);
    let wash = base.rgb * 0.40 + (c_l + c_r + c_t + c_b) * 0.15;

    // Backrun pigment edge darkening around color/normal boundaries
    let grad = length(c_r - c_l) + length(c_b - c_t);
    let backrun = clamp(1.0 - smoothstep(0.06, 0.45, grad) * params.edge_darkening * 0.55, 0.45, 1.0);

    // Cold-press granulation in mid-tones
    let lum = clamp(dot(wash, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
    let gran_mask = (1.0 - abs(lum * 2.0 - 1.0)) * params.granulation;
    let gran = mix(1.0, paper_tex, gran_mask);

    let rgb = wash * params.paper_color.rgb * backrun * gran;
    return vec4<f32>(rgb, base.a);
}
