// @node_name: "Toon Rim & Hatch"
// @category: "Stylize"
// @param rim_threshold: float = 0.65 [0.0, 1.0]
// @param rim_color: color = (1.0, 0.95, 0.85, 1.0)
// @param hatch_scale: float = 12.0 [1.0, 64.0]

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(input_color));
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let base = textureLoad(input_color, coord, 0);
    let rev_z = textureLoad(g_depth, coord, 0);
    if rev_z <= 0.00001 {
        return base;
    }

    let view_pos = reconstruct_view_pos(in.uv, rev_z, cam.inv_proj);
    let view_n = safe_normalize(textureLoad(g_normal, coord, 0).xyz, vec3<f32>(0.0, 0.0, 1.0));
    let inv_view = transpose(mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz));
    let world_pos = cam.camera_pos.xyz + inv_view * view_pos;
    let world_n = safe_normalize(inv_view * view_n, vec3<f32>(0.0, 0.0, 1.0));

    let v = view_dir_from_pos(view_pos, cam.near_far_ortho_jitter.z);
    let fresnel = 1.0 - max(dot(view_n, v), 0.0);
    let rim = smoothstep(params.rim_threshold - 0.04, params.rim_threshold + 0.04, fresnel);

    let lum = dot(base.rgb, vec3<f32>(0.299, 0.587, 0.114));
    let hatch = screen_compensated_hatch(world_pos, world_n, max(-view_pos.z, 0.25), lum, params.hatch_scale);
    let rgb = mix(base.rgb * mix(0.65, 1.0, hatch), params.rim_color.rgb, rim * params.rim_color.a);
    return vec4<f32>(rgb, base.a);
}
