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

layout(set = 0, binding = 1) uniform sampler2D u_ssgi_raw;
layout(set = 0, binding = 2) uniform sampler2D u_half_hz;
layout(set = 0, binding = 3) uniform sampler2D u_gbuf_nr;

layout(push_constant) uniform SsgiBlurPc {
    vec4 dir_params; // xy = step UV (horizontal or vertical)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
}

vec2 oct_wrap(vec2 v) {
    return (1.0 - abs(v.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(v, vec2(0.0)));
}

vec3 oct_decode(vec2 e) {
    vec3 n = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        n.xy = oct_wrap(n.xy);
    }
    return safe_normalize(n, vec3(0.0, 1.0, 0.0));
}

float fast_view_z(float depth, float m23, float m33, bool is_persp, float ortho_span) {
    if (is_persp) {
        float w = m23 * depth + m33;
        return 1.0 / ((w >= 0.0) ? max(w, 1e-6) : min(w, -1e-6));
    }
    return depth * ortho_span;
}

void main() {
    vec2 uv = v_uv;
    float z_c = texture(u_half_hz, uv).a;
    if (z_c >= 64000.0) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    mediump vec3 N_c = oct_decode(texture(u_gbuf_nr, uv).rg);
    vec2 step_uv = pc.dir_params.xy;

    const mediump float k_sp[3] = float[3](1.0, 0.8025, 0.4148);
    mediump vec3 sum_gi = texture(u_ssgi_raw, uv).rgb;
    mediump float wsum = 1.0;
    for (int k = -2; k <= 2; k++) {
        if (k == 0) continue;
        vec2 suv = clamp(uv + step_uv * float(k), vec2(0.0), vec2(1.0));
        float z_s = texture(u_half_hz, suv).a;
        if (z_s >= 64000.0) continue;
        mediump vec3 N_s = oct_decode(texture(u_gbuf_nr, suv).rg);

        mediump float w_sp = k_sp[abs(k)];
        mediump float w_d = exp(-abs(z_s - z_c) * 2.8);
        mediump float nd = max(dot(N_c, N_s), 0.0);
        mediump float nd2 = nd * nd;
        mediump float w = w_sp * w_d * (nd2 * nd2 * nd2);

        sum_gi += texture(u_ssgi_raw, suv).rgb * w;
        wsum += w;
    }

    out_color = vec4(sum_gi / max(wsum, 1e-4), 1.0);
}
