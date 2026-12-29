#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 light_vp;
    vec4 eye_and_flags;
    vec4 light_dir_amb;
    vec4 point_pos_radius[4];
    vec4 point_col_int[4];
    vec4 atmo_sun_dir_int;
    vec4 atmo_sun_col_size;
    vec4 atmo_moon_dir_int;
    vec4 atmo_moon_col_stars;
    vec4 atmo_sky_zenith_fog;
    vec4 atmo_sky_horiz_exp;
    vec4 atmo_gnd_amb_bloom;
    vec4 atmo_sky_params;
    vec4 screen_params;
} ubo;

layout(set = 2, binding = 0) uniform WaterUbo {
    vec4 v[32];
} uw;
layout(set = 2, binding = 1) uniform sampler2D u_detail;
layout(set = 2, binding = 2) uniform sampler2D u_map;
layout(set = 2, binding = 3) uniform sampler2D u_field;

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

#define OUT(T) out T
#define WP(i) uw.v[i]
#define FRAME(name) ubo.name
#define DETAIL_GRAD(uv, gx, gy) textureGrad(u_detail, uv, gx, gy)
#define MAP_TEX(uv) textureLod(u_map, uv, 0.0)
#define FIELD_TEX(uv) textureLod(u_field, uv, 0.0)
#define DFDX(v) (v)
#define DFDY(v) (v)
#define SKY_REFLECTION(R, rough) vec3(0.0)
#define SCENERY_REFLECTION(dir, lod) vec3(0.0)

#include "water_shared.glsl"

void main() {
    vec3 wp = in_inst_pos_shape.xyz + in_pos * in_inst_scale_col.xyz;
    v_rest_xz = wp.xz;
    wp.y += w_height(wp.xz, in_uv.x * in_inst_scale_col.x);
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
