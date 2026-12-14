struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
};

struct ShadowInstance {
    model: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> shadow_cam: ShadowUniform;

@group(0) @binding(1)
var<storage, read> shadow_instances: array<ShadowInstance>;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) inst_idx: u32) -> @builtin(position) vec4<f32> {
    return shadow_cam.light_view_proj * shadow_instances[inst_idx].model * vec4<f32>(in.pos, 1.0);
}
