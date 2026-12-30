#version 450
precision highp float;

// Copies the lit opaque scene for the water to look through. The alpha channel takes the world
// height of each pixel: it says how far below the surface a thing lies, whatever the view.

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

layout(set = 0, binding = 1) uniform sampler2D u_depth;
layout(set = 0, binding = 3) uniform sampler2D u_hdr;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 hdr = textureLod(u_hdr, v_uv, 0.0).rgb;
    float depth = textureLod(u_depth, v_uv, 0.0).r;
    vec2 ndc = v_uv * 2.0 - 1.0;
    uint rot = floatBitsToUint(ubo.eye_and_flags.w) & 3u;
    if (rot == 1u) {
        ndc = vec2(ndc.y, -ndc.x);
    } else if (rot == 2u) {
        ndc = -ndc;
    } else if (rot == 3u) {
        ndc = vec2(-ndc.y, ndc.x);
    }
    // Only world.y and world.w are needed (saves 50% of mat4*vec4)
    float wy = ubo.inv_view_proj[0].y * ndc.x + ubo.inv_view_proj[1].y * ndc.y
             + ubo.inv_view_proj[2].y * depth + ubo.inv_view_proj[3].y;
    float ww = ubo.inv_view_proj[0].w * ndc.x + ubo.inv_view_proj[1].w * ndc.y
             + ubo.inv_view_proj[2].w * depth + ubo.inv_view_proj[3].w;
    out_color = vec4(hdr, depth >= 0.99999 ? 1000.0 : clamp(wy / ww, -500.0, 500.0));
}
