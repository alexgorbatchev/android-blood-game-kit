#version 450
precision highp float;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_rest_xz;
layout(location = 2) flat in uint v_flags;
layout(location = 3) in float v_rim;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

#include "water_io.glsl"

void main() {
    float shadow = w_surface_shadow(v_world_pos);
    vec3 N;
    vec2 rough_refl;
    w_surface(v_world_pos, v_rest_xz, v_rim, ubo.eye_and_flags.xyz, shadow, out_color, N, rough_refl);
    out_nr = vec4(oct_encode(N), rough_refl);
}
