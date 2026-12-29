#version 450
precision highp float;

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
layout(set = 0, binding = 1) uniform sampler2D u_shadow_map;
layout(set = 0, binding = 3) uniform samplerCube u_env_cube;

layout(set = 2, binding = 0) uniform WaterUbo {
    vec4 v[32];
} uw;
layout(set = 2, binding = 1) uniform sampler2D u_detail;
layout(set = 2, binding = 2) uniform sampler2D u_map;
layout(set = 2, binding = 3) uniform sampler2D u_field;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec2 v_rest_xz;
layout(location = 2) in vec4 v_light_clip;
layout(location = 3) flat in uint v_flags;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

#define OUT(T) out T
#define WP(i) uw.v[i]
#define FRAME(name) ubo.name
#define DETAIL_GRAD(uv, gx, gy) textureGrad(u_detail, uv, gx, gy)
#define MAP_TEX(uv) textureLod(u_map, uv, 0.0)
#define FIELD_TEX(uv) textureLod(u_field, uv, 0.0)
#define DFDX(v) dFdx(v)
#define DFDY(v) dFdy(v)
#define SKY_REFLECTION(R, rough) sky_reflection(R, rough)
#define SCENERY_REFLECTION(dir, lod) textureLod(u_env_cube, dir, lod).rgb

const float PI = 3.14159265359;
const float GOLDEN_ANGLE = 2.39996322973;

#include "scene3d_common.glsl"

vec3 sky_reflection(vec3 R, float rough) {
    vec3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
    vec3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
    return eval_analytic_sky_refl(R, rough, sun_L, max(ubo.atmo_sun_dir_int.w, 0.0),
                                  moon_L, max(ubo.atmo_moon_dir_int.w, 0.0));
}

#include "water_shared.glsl"

void main() {
    float shadow = sample_shadow_pcss(v_light_clip, 1.0);
    vec3 N;
    vec2 rough_refl;
    w_surface(v_world_pos, v_rest_xz, ubo.eye_and_flags.xyz, shadow, out_color, N, rough_refl);
    out_nr = vec4(oct_encode(N), rough_refl);
}
