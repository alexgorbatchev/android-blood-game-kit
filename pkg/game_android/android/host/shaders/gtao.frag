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

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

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
    float w_f = float(dsz.x);
    float h_f = float(dsz.y);
    vec2 texel = vec2(1.0 / w_f, 1.0 / h_f);
    vec2 uv = (vec2(px) + 0.5) * texel;

    float d = texelFetch(u_depth, px, 0).r;
    if (d >= 0.9999) {
        out_color = vec4(1.0, 1.0, 0.0, 1.0);
        return;
    }

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec3 eye = ubo.eye_and_flags.xyz;
    vec3 c0_v = ubo.inv_view_proj[0].xyz;
    vec3 c1_v = ubo.inv_view_proj[1].xyz;
    vec3 c2_v = ubo.inv_view_proj[2].xyz;
    vec3 c3_v = ubo.inv_view_proj[3].xyz;
    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6;
    float ortho_span = is_persp ? 1.0 : length(c2_v);

    vec2 clip_c = unrotate_ndc(uv * 2.0 - 1.0, rot);
    vec3 base_xy = c0_v * clip_c.x + c1_v * clip_c.y + c3_v;
    float wc = m23 * d + m33;
    float inv_wc = 1.0 / ((wc >= 0.0) ? max(wc, 1e-6) : min(wc, -1e-6));
    vec3 P = (base_xy + c2_v * d) * inv_wc;
    vec3 to_eye = eye - P;
    float cam_dist = length(to_eye);
    if (cam_dist >= 140.0) {
        out_color = vec4(1.0, 1.0, cam_dist, 1.0);
        return;
    }
    vec3 V = to_eye / max(cam_dist, 1e-4);

    vec4 nr = texelFetch(u_gbuf_nr, px, 0);
    vec3 N = oct_decode(nr.rg);
    if (dot(N, V) < 0.0) {
        N = safe_normalize(N - V * dot(N, V) + V * 0.05, V);
    }

    const float RADIUS_M = 1.15;
    vec3 up_ref = abs(V.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 side = normalize(cross(up_ref, V));
    vec2 p0 = uv * 2.0 - 1.0;
    vec4 c1 = ubo.view_proj * vec4(P + side * RADIUS_M, 1.0);
    vec2 p1 = rotate_ndc(c1.xy / max(abs(c1.w), 1e-4), rot);
    vec2 px_delta = (p1 - p0) * 0.5 * vec2(w_f, h_f);
    float max_px_r = max(w_f, h_f) * 0.13;
    float px_radius = clamp(length(px_delta), 3.0, max_px_r);
    vec2 rad_uv = px_radius * texel;

    float ign1 = ign_noise(gl_FragCoord.xy);
    float ign2 = ign_noise(gl_FragCoord.xy + vec2(17.3, 29.7));
    float inv_r2 = 1.0 / (RADIUS_M * RADIUS_M);

    bool simple = (flags & 256u) != 0u;
    int dirs = simple ? 4 : 8;
    float phi0 = ign1 * (2.0 * PI / float(dirs));
    vec2 rot_v = vec2(cos(phi0), sin(phi0));
    float step_c = simple ? 0.0 : 0.70710678;
    float step_s = simple ? 1.0 : 0.70710678;

    float occ = 0.0;
    for (int dir = 0; dir < dirs; dir++) {
        vec2 dir_uv = rot_v * rad_uv;
        vec2 d_clip = unrotate_ndc(dir_uv * 2.0, rot);
        vec3 dir_xyz = c0_v * d_clip.x + c1_v * d_clip.y;
        float max_h = 0.0;
        for (int st = 1; st <= 3; st++) {
            float frac_s = (float(st) - 0.55 + ign2 * 0.45) * (1.0 / 3.0);
            float f2 = frac_s * frac_s;
            vec2 suv = uv + dir_uv * f2;
            if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
            float sd = texture(u_depth, suv).r;
            if (sd >= 0.9999) continue;
            float ws = m23 * sd + m33;
            float inv_ws = 1.0 / ((ws >= 0.0) ? max(ws, 1e-6) : min(ws, -1e-6));
            vec3 S = (base_xy + dir_xyz * f2 + c2_v * sd) * inv_ws;
            vec3 delta = S - P;
            float dist2 = dot(delta, delta);
            float falloff = clamp(1.0 - dist2 * inv_r2, 0.0, 1.0);
            if (falloff <= 0.0) continue;
            float h_cos = dot(delta, N) * inversesqrt(max(dist2, 1e-6)) - 0.075;
            max_h = max(max_h, clamp(h_cos, 0.0, 1.0) * falloff);
        }
        occ += max_h;
        rot_v = vec2(rot_v.x * step_c - rot_v.y * step_s, rot_v.x * step_s + rot_v.y * step_c);
    }

    float ao = pow(clamp(1.0 - (occ / float(dirs)) * 1.18, 0.0, 1.0), 1.35);
    ao = mix(ao, 1.0, smoothstep(60.0, 140.0, cam_dist));

    // 6-tap screen-space contact shadow march using clip-space interpolation + fast linear Z
    float contact_vis = 1.0;
    if ((flags & 8u) != 0u && cam_dist < 34.0) {
        vec3 L = ubo.light_dir_amb.xyz;
        if (ubo.atmo_sky_params.x > 0.5) {
            if (ubo.atmo_sun_dir_int.w > 0.05 && ubo.atmo_sun_dir_int.y > 0.02) {
                L = ubo.atmo_sun_dir_int.xyz;
            } else if (ubo.atmo_moon_dir_int.w > 0.02 && ubo.atmo_moon_dir_int.y > 0.02) {
                L = ubo.atmo_moon_dir_int.xyz;
            }
        }
        L = safe_normalize(L, vec3(0.46, 0.82, 0.34));
        float ndl_cs = dot(N, L);
        if (ndl_cs > 0.04) {
            const float CS_LEN = 0.45;
            vec4 cs_start = ubo.view_proj * vec4(P + N * 0.016, 1.0);
            vec4 cs_delta = ubo.view_proj * vec4(L * CS_LEN, 0.0);
            float sec_c = is_persp ? (cam_dist / max(inv_wc, 1e-4)) : 1.0;
            float hit = 0.0;
            for (int k = 1; k <= 6; k++) {
                float t_frac = (float(k) - 0.35 + ign2 * 0.55) * (1.0 / 6.0);
                vec4 c_ray = cs_start + cs_delta * t_frac;
                if (c_ray.w <= 1e-4) break;
                vec2 uv_ray = rotate_ndc(c_ray.xy / c_ray.w, rot) * 0.5 + 0.5;
                if (uv_ray.x < 0.0 || uv_ray.x > 1.0 || uv_ray.y < 0.0 || uv_ray.y > 1.0) break;
                float sd = texture(u_depth, uv_ray).r;
                if (sd >= 0.9999) continue;
                float depth_diff = is_persp
                    ? (c_ray.w - fast_view_z(sd, m23, m33, true, 1.0)) * sec_c
                    : (c_ray.z - sd) * ortho_span;
                if (depth_diff > 0.008 && depth_diff < 0.08) {
                    float fade_t = 1.0 - t_frac * 0.45;
                    float fade_th = 1.0 - smoothstep(0.055, 0.08, depth_diff);
                    hit = max(hit, fade_t * fade_th);
                }
            }
            float dist_att = 1.0 - smoothstep(18.0, 34.0, cam_dist);
            contact_vis = 1.0 - hit * 0.72 * smoothstep(0.04, 0.20, ndl_cs) * dist_att;
        }
    }

    out_color = vec4(ao, contact_vis, cam_dist, 1.0);
}
