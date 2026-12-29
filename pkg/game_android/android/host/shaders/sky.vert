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

layout(location = 0) out vec2 v_ndc;
layout(location = 1) flat out uint v_flags;

void main() {
    vec2 pos = vec2(
        (gl_VertexIndex == 1) ? 3.0 : -1.0,
        (gl_VertexIndex == 2) ? 3.0 : -1.0
    );
    gl_Position = vec4(pos, 1.0, 1.0);

    uint pc_flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = pc_flags & 3u;
    vec2 unrot = pos;
    if (rot == 1u) {
        unrot = vec2(pos.y, -pos.x);
    } else if (rot == 2u) {
        unrot = -pos;
    } else if (rot == 3u) {
        unrot = vec2(-pos.y, pos.x);
    }
    v_ndc = unrot;
    v_flags = pc_flags;
}
