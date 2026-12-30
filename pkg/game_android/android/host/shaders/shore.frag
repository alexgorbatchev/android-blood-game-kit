#version 450
precision highp float;

layout(set = 1, binding = 0) uniform sampler2D u_albedo_tex;

// Written by scene3d.vert.
layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec4 v_base_color;
layout(location = 3) in vec2 v_uv;
layout(location = 5) in vec4 v_light_clip;
layout(location = 6) flat in uint v_flags;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

#include "water_io.glsl"

void main() {
    vec3 N = normalize(v_world_normal);
    vec4 light_clip = v_world_pos.y < w_level() ? ubo.light_vp * vec4(w_light_entry(v_world_pos), 1.0) : v_light_clip;
    float shadow = w_bed_shadow(v_world_pos, sample_shadow_pcss(light_clip, max(N.y, 0.0)));
    vec3 albedo = v_base_color.rgb * texture(u_albedo_tex, v_uv).rgb;
    vec2 rough_refl;
    vec3 lit = w_shore(v_world_pos, N, albedo, ubo.eye_and_flags.xyz, shadow, rough_refl);
    out_color = vec4(lit, 1.0);
    out_nr = vec4(oct_encode(N), rough_refl);
}
