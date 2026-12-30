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

layout(set = 0, binding = 1) uniform sampler2D u_ssr_raw;
layout(set = 0, binding = 2) uniform sampler2D u_half_hz;
layout(set = 0, binding = 3) uniform sampler2D u_gbuf_nr;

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

vec2 unrotate_ndc(vec2 clip_rot, uint rot) {
    if (rot == 1u) return vec2(clip_rot.y, -clip_rot.x);
    if (rot == 2u) return -clip_rot;
    if (rot == 3u) return vec2(-clip_rot.y, clip_rot.x);
    return clip_rot;
}

vec3 reconstruct_world(vec2 uv, float depth, uint rot) {
    vec2 clip_unrot = unrotate_ndc(uv * 2.0 - 1.0, rot);
    vec4 wp = ubo.inv_view_proj * vec4(clip_unrot, depth, 1.0);
    float w = (wp.w >= 0.0) ? max(wp.w, 1e-6) : min(wp.w, -1e-6);
    return wp.xyz / w;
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
        out_color = vec4(0.0);
        return;
    }

    vec4 nr_c = texture(u_gbuf_nr, uv);
    float rough_c = nr_c.b;
    if (rough_c >= 0.42 || nr_c.a <= 0.02) {
        out_color = vec4(0.0);
        return;
    }

    mediump vec3 N_c = oct_decode(nr_c.rg);
    vec2 texel = 1.0 / vec2(max(textureSize(u_ssr_raw, 0), ivec2(1)));

    float spatial_k = mix(1.35, 0.35, smoothstep(0.03, 0.32, rough_c));
    mediump float e1 = exp(-spatial_k);
    mediump float e2 = e1 * e1;

    mediump vec4 sc = texture(u_ssr_raw, uv);
    mediump vec3 sum_rgb = sc.rgb * sc.a;
    mediump float wsum_rgb = sc.a;
    mediump float sum_a = sc.a;
    mediump float wsum_a = 1.0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            vec2 suv = clamp(uv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
            float z_s = texture(u_half_hz, suv).a;
            if (z_s >= 64000.0) continue;
            mediump vec3 N_s = oct_decode(texture(u_gbuf_nr, suv).rg);

            mediump float w_sp = (dx != 0 && dy != 0) ? e2 : e1;
            mediump float w_d = exp(-abs(z_s - z_c) * 3.5);
            mediump float nd = max(dot(N_c, N_s), 0.0);
            mediump float nd2 = nd * nd;
            mediump float nd4 = nd2 * nd2;
            mediump float w = w_sp * w_d * (nd4 * nd4);

            mediump vec4 s = texture(u_ssr_raw, suv);
            sum_rgb += s.rgb * (w * s.a);
            wsum_rgb += w * s.a;
            sum_a += s.a * w;
            wsum_a += w;
        }
    }

    mediump vec3 out_rgb = (wsum_rgb > 1e-4) ? (sum_rgb / wsum_rgb) : sc.rgb;
    mediump float out_a = (wsum_a > 1e-4) ? (sum_a / wsum_a) : sc.a;
    out_color = vec4(max(out_rgb, vec3(0.0)), clamp(out_a, 0.0, 1.0));
}
