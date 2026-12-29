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
layout(set = 0, binding = 2) uniform sampler2D u_depth;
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

void main() {
    vec2 uv = v_uv;
    float d_c = texture(u_depth, uv).r;
    if (d_c >= 0.9999) {
        out_color = vec4(0.0);
        return;
    }

    vec4 nr_c = texture(u_gbuf_nr, uv);
    float rough_c = nr_c.b;
    if (rough_c >= 0.42 || nr_c.a <= 0.02) {
        out_color = vec4(0.0);
        return;
    }

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec3 N_c = oct_decode(nr_c.rg);
    vec3 P_c = reconstruct_world(uv, d_c, rot);
    float dist_c = length(P_c - ubo.eye_and_flags.xyz);
    vec2 texel = 1.0 / vec2(max(textureSize(u_ssr_raw, 0), ivec2(1)));

    float spatial_k = mix(1.35, 0.35, smoothstep(0.03, 0.32, rough_c));
    vec3 sum_rgb = vec3(0.0);
    float wsum_rgb = 0.0;
    float sum_a = 0.0;
    float wsum_a = 0.0;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 suv = clamp(uv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
            float d_s = texture(u_depth, suv).r;
            if (d_s >= 0.9999) continue;
            vec3 P_s = reconstruct_world(suv, d_s, rot);
            float dist_s = length(P_s - ubo.eye_and_flags.xyz);
            vec4 nr_s = texture(u_gbuf_nr, suv);
            vec3 N_s = oct_decode(nr_s.rg);

            float w_sp = exp(-float(dx * dx + dy * dy) * spatial_k);
            float w_d = exp(-abs(dist_s - dist_c) * 3.5);
            float w_n = pow(max(dot(N_c, N_s), 0.0), 8.0);
            float w = w_sp * w_d * w_n;

            vec4 s = texture(u_ssr_raw, suv);
            sum_rgb += s.rgb * (w * s.a);
            wsum_rgb += w * s.a;
            sum_a += s.a * w;
            wsum_a += w;
        }
    }

    vec4 fb = texture(u_ssr_raw, uv);
    vec3 out_rgb = (wsum_rgb > 1e-4) ? (sum_rgb / wsum_rgb) : fb.rgb;
    float out_a = (wsum_a > 1e-4) ? (sum_a / wsum_a) : fb.a;
    out_color = vec4(max(out_rgb, vec3(0.0)), clamp(out_a, 0.0, 1.0));
}
