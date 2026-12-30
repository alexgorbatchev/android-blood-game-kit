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
layout(set = 0, binding = 3) uniform sampler2D u_half_hz;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;
const float GOLDEN_ANGLE = 2.39996322973;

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

float ign_noise(vec2 xy) {
    return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

vec2 unrotate_ndc(vec2 clip_rot, uint rot) {
    if (rot == 1u) return vec2(clip_rot.y, -clip_rot.x);
    if (rot == 2u) return -clip_rot;
    if (rot == 3u) return vec2(-clip_rot.y, clip_rot.x);
    return clip_rot;
}

vec2 rotate_ndc(vec2 clip_unrot, uint rot) {
    if (rot == 1u) return vec2(-clip_unrot.y, clip_unrot.x);
    if (rot == 2u) return -clip_unrot;
    if (rot == 3u) return vec2(clip_unrot.y, -clip_unrot.x);
    return clip_unrot;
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
    ivec2 dsz = max(textureSize(u_depth, 0), ivec2(1));
    ivec2 px = clamp(ivec2(v_uv * vec2(dsz)), ivec2(0), dsz - ivec2(1));
    vec2 texel = 1.0 / vec2(dsz);
    vec2 uv = (vec2(px) + 0.5) * texel;

    float depth = texelFetch(u_depth, px, 0).r;
    if (depth >= 0.9999) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec4 nr = texelFetch(u_gbuf_nr, px, 0);
    if (nr.a > 0.98) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec3 eye = ubo.eye_and_flags.xyz;
    vec3 P = reconstruct_world(uv, depth, rot);
    float cam_dist = length(eye - P);
    if (cam_dist > 80.0) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    vec3 N = oct_decode(nr.rg);
    vec3 ref_up = (abs(N.y) < 0.95) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 T = normalize(cross(ref_up, N));
    vec3 B = cross(N, T);

    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6;
    float ortho_span = is_persp ? 1.0 : length(ubo.inv_view_proj[2].xyz);
    float z_c = fast_view_z(depth, m23, m33, is_persp, ortho_span);
    float sec_c = is_persp ? (cam_dist / max(z_c, 1e-4)) : 1.0;

    vec4 cs_start = ubo.view_proj * vec4(P + N * 0.04, 1.0);

    float phi0 = ign_noise(gl_FragCoord.xy) * (2.0 * PI);
    float j2 = ign_noise(gl_FragCoord.xy + vec2(31.7, 17.3));
    vec2 dir_rot = vec2(cos(phi0), sin(phi0));
    const float kGaC = -0.73736888;
    const float kGaS =  0.67549029;
    mediump vec3 gi_acc = vec3(0.0);

    // 6 IGN-rotated cosine-weighted hemisphere rays x 8 clip-space steps reading L2-resident half-res HDR+Z
    for (int ray = 0; ray < 6; ray++) {
        float u1 = (float(ray) + j2) * (1.0 / 6.0);
        float sin_th = sqrt(clamp(u1, 0.08, 0.92));
        float cos_th = sqrt(max(1.0 - sin_th * sin_th, 0.0));
        vec3 D = safe_normalize(T * (dir_rot.x * sin_th) + B * (dir_rot.y * sin_th) + N * cos_th, N);
        dir_rot = vec2(dir_rot.x * kGaC - dir_rot.y * kGaS, dir_rot.x * kGaS + dir_rot.y * kGaC);

        vec4 cs_dir = ubo.view_proj * vec4(D, 0.0);
        float step_j = ign_noise(gl_FragCoord.xy + vec2(float(ray) * 7.3, 13.1));
        for (int s = 0; s < 8; s++) {
            float frac_s = (float(s) + 0.35 + 0.55 * step_j) * (1.0 / 8.0);
            float dist_m = mix(0.18, 3.50, frac_s * frac_s);
            vec4 qc = cs_start + cs_dir * dist_m;
            if (qc.w <= 0.05) break;
            vec2 q_uv = rotate_ndc(qc.xy / qc.w, rot) * 0.5 + 0.5;
            if (q_uv.x < 0.0 || q_uv.x > 1.0 || q_uv.y < 0.0 || q_uv.y > 1.0) break;

            vec4 hz = texture(u_half_hz, q_uv);
            if (hz.a >= 64000.0) continue;
            float delta = is_persp
                ? (qc.w - hz.a) * sec_c
                : ((qc.z / qc.w) * ortho_span - hz.a);
            float thick = clamp(0.12 + 0.14 * dist_m, 0.12, 0.65);
            if (delta > 0.015 && delta < thick) {
                mediump float d_att = 1.0 / (1.0 + dist_m * dist_m * 0.32);
                vec2 e2 = min(q_uv, 1.0 - q_uv);
                mediump float ef = smoothstep(0.0, 0.06, min(e2.x, e2.y));
                gi_acc += hz.rgb * (d_att * ef);
                break;
            }
        }
    }

    out_color = vec4(gi_acc * (1.0 / 6.0), 1.0);
}
