// Uses structs and helpers prepended from common.wgsl

struct LightingParams {
    light_count: u32,
    light_group_hash: u32,
    cel_bands_override: f32,
    cel_smoothness_override: f32,
    ambient_color: vec4<f32>,
    cast_shadow_tint: vec4<f32>,
    rim_boost: f32,
    specular_boost: f32,
    cast_shadow_strength: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> materials: array<MaterialGpu>;
@group(0) @binding(2) var<storage, read> lights: array<LightGpu>;
@group(0) @binding(3) var<uniform> params: LightingParams;
@group(0) @binding(4) var g_albedo: texture_2d<f32>;
@group(0) @binding(5) var g_normal: texture_2d<f32>;
@group(0) @binding(6) var g_ids: texture_2d<u32>;
@group(0) @binding(7) var g_depth: texture_depth_2d;
@group(0) @binding(8) var shadow_atlas: texture_depth_2d;
@group(0) @binding(9) var shadow_cmp_sampler: sampler_comparison;
@group(0) @binding(10) var g_surface: texture_2d<f32>;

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

struct LightOut {
    @location(0) lit_color: vec4<f32>,
    @location(1) shadow_mask: vec4<f32>,
};

fn sample_shadow_tile(world_pos: vec3<f32>, world_n: vec3<f32>, ndotl: f32, light: LightGpu, pixel_coord: vec2<f32>) -> f32 {
    let tile_idx = i32(light.extra.z);
    if tile_idx < 0 || light.extra.y < 0.5 || ndotl <= 0.0 {
        return 1.0;
    }
    let slope = clamp(1.0 - clamp(ndotl, 0.0, 1.0), 0.0, 1.0);
    let biased_pos = world_pos + world_n * (0.008 + 0.014 * slope);
    let clip = light.light_view_proj * vec4<f32>(biased_pos, 1.0);
    if clip.w <= 1e-5 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if abs(ndc.x) > 0.98 || abs(ndc.y) > 0.98 || ndc.z < 0.0 || ndc.z > 1.0 {
        return 1.0;
    }
    let tile_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let col = f32(tile_idx % 2);
    let row = f32(tile_idx / 2);
    let atlas_uv = (vec2<f32>(col, row) + tile_uv) * 0.5;
    let texel = 1.0 / 2048.0;
    let tile_min = vec2<f32>(col, row) * 0.5 + vec2<f32>(texel * 1.5);
    let tile_max = (vec2<f32>(col, row) + vec2<f32>(1.0)) * 0.5 - vec2<f32>(texel * 1.5);
    let bias = 0.0008 + 0.0022 * slope;
    let ref_d = ndc.z - bias;

    // 12-tap rotated Vogel-disk PCF using deterministic Interleaved Gradient Noise.
    let ign = fract(52.9829189 * fract(dot(pixel_coord, vec2<f32>(0.06711056, 0.00583715))));
    let rot = ign * 6.2831853;
    var sum = 0.0;
    for (var s: i32 = 0; s < 12; s = s + 1) {
        let r = sqrt((f32(s) + 0.5) / 12.0) * 1.65 * texel;
        let theta = f32(s) * 2.39996323 + rot;
        let off = vec2<f32>(cos(theta), sin(theta)) * r;
        let uv_tap = clamp(atlas_uv + off, tile_min, tile_max);
        sum = sum + textureSampleCompareLevel(shadow_atlas, shadow_cmp_sampler, uv_tap, ref_d);
    }
    return smoothstep(0.10, 0.90, sum / 12.0);
}

@fragment
fn fs_main(in: VsOut) -> LightOut {
    let dims = textureDimensions(g_albedo);
    let coord = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let rev_z = textureLoad(g_depth, coord, 0);

    var out: LightOut;
    if rev_z <= 0.00001 {
        let sky_lo = cam.world_bg.rgb * 0.78;
        let sky_hi = mix(cam.world_bg.rgb, vec3<f32>(0.55, 0.72, 0.96), 0.35);
        let sky = mix(sky_lo, sky_hi, clamp(1.0 - in.uv.y, 0.0, 1.0));
        out.lit_color = vec4<f32>(sky, cam.world_bg.a);
        out.shadow_mask = vec4<f32>(1.0, 1.0, 1.0, cam.world_bg.a);
        return out;
    }

    let albedo = textureLoad(g_albedo, coord, 0).rgb;
    let normal_curv = textureLoad(g_normal, coord, 0);
    let view_n = safe_normalize(normal_curv.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let ids = textureLoad(g_ids, coord, 0);
    let surf = textureLoad(g_surface, coord, 0);
    let rough = clamp(surf.x, 0.04, 1.0);
    let metal = clamp(surf.y, 0.0, 1.0);

    let view_pos = reconstruct_view_pos(in.uv, rev_z, cam.inv_proj);
    let inv_view = transpose(mat3x3<f32>(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz));
    let cam_world_pos = cam.camera_pos.xyz;
    let world_n = safe_normalize(inv_view * view_n, vec3<f32>(0.0, 0.0, 1.0));
    let view_dir = view_dir_from_pos(view_pos, cam.near_far_ortho_jitter.z);
    let world_pos = cam_world_pos + inv_view * view_pos;

    let mat_idx = min(ids.y, arrayLength(&materials) - 1u);
    let mat = materials[mat_idx];
    let mat_override = mat.override_flags.x > 0.5;
    let pass_bands = select(mat.flags.x, params.cel_bands_override, params.cel_bands_override > 0.5);
    let pass_smooth = select(mat.flags.y, params.cel_smoothness_override, params.cel_smoothness_override >= 0.0);
    let bands = select(pass_bands, mat.flags.x, mat_override);
    let smooth_w = select(pass_smooth, mat.flags.y, mat_override);

    var self_num = 0.0;
    var self_den = 0.0;
    var cast_accum = 1.0;
    var light_accum = vec3<f32>(0.0);
    var spec_accum = vec3<f32>(0.0);

    let count = min(params.light_count, arrayLength(&lights));
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let l = lights[i];
        let ghash = u32(l.extra.w);
        if params.light_group_hash != 0u && ghash != params.light_group_hash {
            continue;
        }

        let kind = u32(l.position_kind.w + 0.5);
        var l_dir_world = -safe_normalize(l.direction_intensity.xyz, vec3<f32>(0.0, 0.0, -1.0));
        var atten = 1.0;

        if kind == 1u || kind == 2u || kind == 3u {
            let to_light = l.position_kind.xyz - world_pos;
            let dist = max(length(to_light), 1e-4);
            l_dir_world = to_light / dist;
            atten = 1.0 / (1.0 + 0.15 * dist + 0.12 * dist * dist);
            if kind == 2u {
                let spot_fwd = safe_normalize(l.direction_intensity.xyz, vec3<f32>(0.0, 0.0, -1.0));
                let cos_a = dot(-l_dir_world, spot_fwd);
                let half_angle = l.color_spot_size.w * 0.5;
                let outer_cos = cos(half_angle);
                let inner_cos = cos(half_angle * (1.0 - clamp(l.extra.x, 0.01, 0.99)));
                atten = atten * smoothstep(outer_cos, inner_cos, cos_a);
            } else if kind == 3u {
                let area_fwd = safe_normalize(l.direction_intensity.xyz, vec3<f32>(0.0, 0.0, -1.0));
                atten = atten * smoothstep(-0.1, 0.25, dot(-l_dir_world, area_fwd));
            }
        }

        let energy_scale = select(
            min(l.direction_intensity.w * 0.28, 1.05),
            min(l.direction_intensity.w * 0.0055, 0.85),
            kind == 1u || kind == 2u || kind == 3u
        );
        let ndotl = dot(world_n, l_dir_world);
        let self_band = cel_ramp(ndotl, bands, smooth_w);
        let cast_vis = mix(1.0, sample_shadow_tile(world_pos, world_n, ndotl, l, vec2<f32>(coord)), params.cast_shadow_strength);
        let combined_vis = min(self_band, cast_vis);

        let lit_col = l.color_spot_size.rgb * energy_scale * atten;
        let l_weight = max(dot(lit_col, vec3<f32>(0.299, 0.587, 0.114)), 0.0);
        let w_self = l_weight * l_weight;
        self_num = self_num + self_band * w_self;
        self_den = self_den + w_self;
        cast_accum = min(cast_accum, cast_vis);

        let cast_tint = mix(params.cast_shadow_tint.rgb, vec3<f32>(1.0), cast_vis);
        light_accum = light_accum + lit_col * combined_vis * cast_tint;

        // Roughness-aware stylized specular
        let l_dir_view = safe_normalize((cam.view * vec4<f32>(l_dir_world, 0.0)).xyz, view_dir);
        let h_view = safe_normalize(l_dir_view + view_dir, view_dir);
        let ndoth = max(dot(view_n, h_view), 0.0);
        let gloss = 1.0 - rough;
        let spec_pow = mix(6.0, 96.0, gloss * gloss);
        let raw_spec = pow(ndoth, spec_pow);
        let spec_thresh = clamp(mat.npr_params.z * 0.58, 0.15, 0.95);
        let spec_edge = mix(0.02, 0.22, rough);
        let spec_step = smoothstep(spec_thresh - spec_edge, spec_thresh + spec_edge, raw_spec);
        let spec_energy = mix(0.03, 2.25, gloss * gloss);
        let spec_col = mix(vec3<f32>(1.0), albedo, metal);
        spec_accum = spec_accum + lit_col * spec_col * spec_step * spec_energy * mat.npr_params.w * params.specular_boost * combined_vis;
    }

    let self_accum = select(1.0, clamp(self_num / self_den, 0.0, 1.0), self_den > 1e-6);

    // Rim light
    let fresnel = 1.0 - max(dot(view_n, view_dir), 0.0);
    let rim = smoothstep(mat.npr_params.x - 0.04, mat.npr_params.x + 0.04, fresnel)
        * mat.npr_params.y * params.rim_boost;

    let emission = mat.emission_color_strength.rgb * mat.emission_color_strength.w;
    // Smooth exposure knee keeps diffuse lighting below AgX's highlight desaturation zone.
    let direct_compressed = light_accum / (vec3<f32>(1.0) + light_accum * 0.40);
    let cast_mod = mix(params.cast_shadow_tint.rgb * 0.36, vec3<f32>(1.0), cast_accum);
    let ambient = params.ambient_color.rgb * params.ambient_color.w;
    let shadow_chroma = mix(vec3<f32>(1.0), albedo * 1.35, 0.40);
    let shadow_base = mat.shadow_tint.rgb * shadow_chroma * (ambient * 0.45 + vec3<f32>(0.10));
    let shaded_light = shadow_base * (1.0 - clamp(min(self_accum, cast_accum), 0.0, 1.0) * 0.72) + direct_compressed * cast_mod;
    let final_rgb = albedo * shaded_light + spec_accum + mat.rim_color.rgb * rim + emission;

    out.lit_color = vec4<f32>(final_rgb, 1.0);
    out.shadow_mask = vec4<f32>(self_accum, cast_accum, min(self_accum, cast_accum), 1.0);
    return out;
}
