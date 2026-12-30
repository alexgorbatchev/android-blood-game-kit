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

layout(set = 0, binding = 1) uniform sampler2D u_depth;
layout(set = 0, binding = 2) uniform sampler2D u_gbuf_nr;
layout(set = 0, binding = 3) uniform sampler2D u_hdr_color;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    ivec2 dsz = max(textureSize(u_depth, 0), ivec2(1));
    ivec2 px = min(ivec2(gl_FragCoord.xy) * 2, dsz - ivec2(1));
    float depth = texelFetch(u_depth, px, 0).r;

    float z = 65000.0;
    if (depth < 0.9999) {
        float m23 = ubo.inv_view_proj[2].w;
        float m33 = ubo.inv_view_proj[3].w;
        if (abs(m23) > 1e-6) {
            float w = m23 * depth + m33;
            z = min(1.0 / ((w >= 0.0) ? max(w, 1e-6) : min(w, -1e-6)), 60000.0);
        } else {
            z = min(depth * length(ubo.inv_view_proj[2].xyz), 60000.0);
        }
    }

    vec2 uv_mid = (vec2(px) + vec2(1.0)) / vec2(dsz);
    vec3 hdr_box = min(max(texture(u_hdr_color, uv_mid).rgb, vec3(0.0)), vec3(8.0));
    out_color = vec4(hdr_box, z);
}
