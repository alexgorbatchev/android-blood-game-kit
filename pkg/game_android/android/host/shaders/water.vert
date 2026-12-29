#version 450

#define WATER_VERTEX
#include "water_io.glsl"

// Per-vertex (binding 0). in_uv.x is the distance between neighbouring vertices.
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// Per-instance (binding 1)
layout(location = 3) in vec4 in_inst_pos_shape;
layout(location = 4) in vec4 in_inst_quat;
layout(location = 5) in vec4 in_inst_scale_col;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec2 v_rest_xz;
layout(location = 2) out vec4 v_light_clip;
layout(location = 3) flat out uint v_flags;

void main() {
    vec3 wp = in_inst_pos_shape.xyz + in_pos * in_inst_scale_col.xyz;
    v_rest_xz = wp.xz + w_origin();
    wp.y += w_height(v_rest_xz, in_uv.x * in_inst_scale_col.x);
    v_world_pos = wp;
    v_light_clip = ubo.light_vp * vec4(wp + vec3(0.0, 0.014, 0.0), 1.0);
    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    v_flags = flags & 0xFFu;
    vec4 clip = ubo.view_proj * vec4(wp, 1.0);
    uint rot = flags & 3u;
    if (rot == 1u) {
        clip.xy = vec2(-clip.y, clip.x);
    } else if (rot == 2u) {
        clip.xy = -clip.xy;
    } else if (rot == 3u) {
        clip.xy = vec2(clip.y, -clip.x);
    }
    gl_Position = clip;
}
