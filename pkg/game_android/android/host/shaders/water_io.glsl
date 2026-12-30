// Resources of the water shaders on Vulkan: water.vert, water.frag and shore.frag include this
// before water_shared.glsl. scene3d_mac.m defines the same macros for Metal.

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
    vec4 v[52];
} uw;
layout(set = 2, binding = 1) uniform sampler2D u_detail;
layout(set = 2, binding = 2) uniform sampler2D u_map;
layout(set = 2, binding = 3) uniform sampler2D u_field;

#define OUT(T) out T
#define INOUT(T) inout T
#define WP(i) uw.v[i]
#define FRAME(name) ubo.name
#define DETAIL_GRAD(uv, gx, gy) textureGrad(u_detail, uv, gx, gy)
#define MAP_TEX(uv) textureLod(u_map, uv, 0.0)
#define FIELD_TEX(uv) textureLod(u_field, uv, 0.0)

#ifdef WATER_VERTEX

#define DFDX(v) (v)
#define DFDY(v) (v)
#define SKY_REFLECTION(R, rough) vec3(0.0)
#define SCENERY_REFLECTION(dir, lod) vec3(0.0)
#define FOAM_TEX(uv) vec4(0.0)
#define TRAIL_TEX(uv) vec4(0.0)
#define SCENE_AT(uv) vec4(0.0)
#define SCENE_HERE() vec4(0.0)
#define MIRROR_TEX(uv) vec3(0.0)
#define PROJECT(p) vec2(0.0)
#define PROJECT_FLAT(p) vec2(0.0)
#define SHADOW_DEPTH(uv) 1.0
#define SHADOW_TURN 0.0
#define SHADOWS_ON false
#define SIMPLE_SHADING true

#else

layout(set = 0, binding = 1) uniform sampler2D u_shadow_map;
layout(set = 0, binding = 3) uniform samplerCube u_env_cube;
layout(set = 2, binding = 4) uniform sampler2D u_foam;
layout(set = 2, binding = 5) uniform sampler2D u_trail;
layout(set = 2, binding = 6) uniform sampler2D u_scene;
layout(set = 2, binding = 7) uniform sampler2D u_mirror;

#define DFDX(v) dFdx(v)
#define DFDY(v) dFdy(v)
#define SKY_REFLECTION(R, rough) sky_reflection(R, rough)
#define SCENERY_REFLECTION(dir, lod) textureLod(u_env_cube, dir, lod).rgb
#define FOAM_TEX(uv) textureLod(u_foam, uv, 0.0)
#define TRAIL_TEX(uv) textureLod(u_trail, uv, 0.0)
#define SCENE_AT(uv) scene_at(uv)
#define SCENE_HERE() scene_here()
#define MIRROR_TEX(uv) textureLod(u_mirror, uv, 0.0).rgb
#define PROJECT(p) project_uv(p, floatBitsToUint(ubo.eye_and_flags.w) & 3u)
#define PROJECT_FLAT(p) project_uv(p, 0u)
#define SHADOW_DEPTH(uv) textureLod(u_shadow_map, uv, 0.0).r
#define SHADOW_TURN (ign_noise(gl_FragCoord.xy) * 6.2831853)
#define SHADOWS_ON ((v_flags & 8u) != 0u)
#define SIMPLE_SHADING simple_shading()

const float PI = 3.14159265359;
const float GOLDEN_ANGLE = 2.39996322973;

#include "scene3d_common.glsl"

vec3 sky_reflection(vec3 R, float rough) {
    vec3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
    vec3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
    return eval_analytic_sky_refl(R, rough, sun_L, max(ubo.atmo_sun_dir_int.w, 0.0),
                                  moon_L, max(ubo.atmo_moon_dir_int.w, 0.0));
}

// Where a world position lies on the screen. The swapchain may be turned; the mirror image is not.
vec2 project_uv(vec3 p, uint rot) {
    vec4 clip = ubo.view_proj * vec4(p, 1.0);
    if (rot == 1u) {
        clip.xy = vec2(-clip.y, clip.x);
    } else if (rot == 2u) {
        clip.xy = -clip.xy;
    } else if (rot == 3u) {
        clip.xy = vec2(clip.y, -clip.x);
    }
    return clip.xy / max(clip.w, 1e-3) * 0.5 + 0.5;
}

// One texel: a blend across an outline would invent a height that nothing has.
vec4 scene_at(vec2 uv) {
    ivec2 size = textureSize(u_scene, 0);
    return texelFetch(u_scene, clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1), 0);
}

vec4 scene_here() {
    ivec2 size = textureSize(u_scene, 0);
    return texelFetch(u_scene, clamp(ivec2(gl_FragCoord.xy), ivec2(0), size - 1), 0);
}

#endif

#include "water_shared.glsl"
