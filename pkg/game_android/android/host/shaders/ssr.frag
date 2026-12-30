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
    ivec2 px = min(ivec2(gl_FragCoord.xy) * 2, dsz - ivec2(1));
    vec2 texel = 1.0 / vec2(dsz);
    vec2 uv = (vec2(px) + 0.5) * texel;

    float depth = texelFetch(u_depth, px, 0).r;
    if (depth >= 0.9999) {
        out_color = vec4(0.0);
        return;
    }

    vec4 nr = texelFetch(u_gbuf_nr, px, 0);
    float roughness = nr.b;
    float refl_mask = nr.a;
    if (roughness >= 0.42 || refl_mask <= 0.02) {
        out_color = vec4(0.0);
        return;
    }

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec3 eye = ubo.eye_and_flags.xyz;
    vec3 P = reconstruct_world(uv, depth, rot);
    vec3 to_eye = eye - P;
    float cam_dist = length(to_eye);
    vec3 V = to_eye / max(cam_dist, 1e-4);
    vec3 N = oct_decode(nr.rg);
    vec3 R = reflect(-V, N);

    float cam_fade = 1.0 - smoothstep(0.55, 0.85, dot(R, V));
    if (cam_fade <= 0.01) {
        out_color = vec4(0.0);
        return;
    }

    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6;
    float ortho_span = is_persp ? 1.0 : length(ubo.inv_view_proj[2].xyz);
    float z_c = fast_view_z(depth, m23, m33, is_persp, ortho_span);
    float sec_c = is_persp ? (cam_dist / max(z_c, 1e-4)) : 1.0;

    float ign = ign_noise(gl_FragCoord.xy);
    vec3 origin = P + N * 0.035;
    vec4 cs_orig = ubo.view_proj * vec4(origin, 1.0);
    vec4 cs_dir = ubo.view_proj * vec4(R, 0.0);
    const float max_dist = 14.0;
    float t_prev = 0.04;
    bool hit = false;
    float t_hit = 0.0;
    vec2 hit_uv = vec2(0.0);

    // 24-step clip-space raymarch + 4-step binary refine (0 mat4*vec4 inside loops)
    for (int i = 0; i < 24; i++) {
        float frac_t = (float(i) + ign) * (1.0 / 24.0);
        float t = 0.07 + max_dist * (frac_t * sqrt(frac_t));
        vec4 qc = cs_orig + cs_dir * t;
        if (qc.w <= 0.05) break;
        float inv_w = 1.0 / qc.w;
        vec2 q_uv = rotate_ndc(qc.xy * inv_w, rot) * 0.5 + 0.5;
        if (q_uv.x < 0.0 || q_uv.x > 1.0 || q_uv.y < 0.0 || q_uv.y > 1.0) break;
        float ray_z = qc.z * inv_w;
        if (ray_z <= 0.0 || ray_z >= 1.0) break;

        float scene_d = texture(u_depth, q_uv).r;
        if (scene_d >= 0.9999) {
            t_prev = t;
            continue;
        }
        float delta = is_persp
            ? (qc.w - fast_view_z(scene_d, m23, m33, true, 1.0)) * sec_c
            : (ray_z - scene_d) * ortho_span;
        float thickness = clamp(0.06 + 0.032 * t, 0.06, 0.45);
        float reach = max(thickness, (t - t_prev) * 1.2);
        if (delta > 0.008 && delta < reach) {
            float lo = t_prev;
            float hi = t;
            vec2 best_uv = q_uv;
            float best_t = t;
            float best_delta = delta;
            for (int b = 0; b < 4; b++) {
                float mid = 0.5 * (lo + hi);
                vec4 qcm = cs_orig + cs_dir * mid;
                if (qcm.w <= 0.05) { lo = mid; continue; }
                vec2 m_uv = rotate_ndc(qcm.xy / qcm.w, rot) * 0.5 + 0.5;
                if (m_uv.x < 0.0 || m_uv.x > 1.0 || m_uv.y < 0.0 || m_uv.y > 1.0) { lo = mid; continue; }
                float md = texture(u_depth, m_uv).r;
                if (md < 0.9999) {
                    float dm = is_persp
                        ? (qcm.w - fast_view_z(md, m23, m33, true, 1.0)) * sec_c
                        : (qcm.z / qcm.w - md) * ortho_span;
                    if (dm > 0.004 && dm < reach * 1.15) {
                        hi = mid; best_uv = m_uv; best_t = mid; best_delta = dm;
                    } else {
                        lo = mid;
                    }
                } else {
                    lo = mid;
                }
            }
            if (best_delta > thickness * 1.25) {
                t_prev = t;
                continue;
            }
            hit = true;
            t_hit = best_t;
            hit_uv = best_uv;
            break;
        }
        t_prev = t;
    }

    if (!hit) {
        out_color = vec4(0.0);
        return;
    }

    vec3 hit_N = oct_decode(texture(u_gbuf_nr, hit_uv).rg);
    float bf_ok = smoothstep(-0.35, 0.08, dot(hit_N, -R));
    vec2 edge = min(hit_uv, 1.0 - hit_uv);
    float edge_fade = smoothstep(0.0, 0.10, min(edge.x, edge.y));
    float dist_fade = 1.0 - smoothstep(10.5, max_dist, t_hit);
    float rough_fade = 1.0 - smoothstep(0.24, 0.42, roughness);
    float conf = clamp(edge_fade * dist_fade * rough_fade * bf_ok * cam_fade, 0.0, 1.0);
    if (conf <= 0.005) {
        out_color = vec4(0.0);
        return;
    }

    vec3 hit_rad = min(max(texture(u_hdr_color, hit_uv).rgb, vec3(0.0)), vec3(12.0));
    out_color = vec4(hit_rad, conf);
}
