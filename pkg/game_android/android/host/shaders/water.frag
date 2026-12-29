#version 450
precision highp float;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_rest_xz;
layout(location = 2) in vec4 v_light_clip;
layout(location = 3) flat in uint v_flags;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

#include "water_io.glsl"

void main() {
    float shadow = sample_shadow_pcss(v_light_clip, 1.0);
    vec3 N;
    vec2 rough_refl;
    w_surface(v_world_pos, v_rest_xz, ubo.eye_and_flags.xyz, shadow, out_color, N, rough_refl);
    out_nr = vec4(oct_encode(N), rough_refl);
}
