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

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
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

void main() {
    float d = texture(u_depth, v_uv).r;
    if (d >= 0.9999) {
        // Sky pixel: ao = 1.0, contact_vis = 1.0, cam_dist = 0.0
        out_color = vec4(1.0, 1.0, 0.0, 1.0);
        return;
    }

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec3 P = reconstruct_world(v_uv, d, rot);
    vec3 eye = ubo.eye_and_flags.xyz;
    vec3 to_eye = eye - P;
    float cam_dist = length(to_eye);
    vec3 V = to_eye / max(cam_dist, 1e-4);

    // Silhouette-safe normal reconstruction from nearest-depth full-res neighbors
    vec2 inv_step = ubo.screen_params.zw;
    vec2 uv_l = clamp(v_uv - vec2(inv_step.x, 0.0), vec2(0.0005), vec2(0.9995));
    vec2 uv_r = clamp(v_uv + vec2(inv_step.x, 0.0), vec2(0.0005), vec2(0.9995));
    vec2 uv_u = clamp(v_uv - vec2(0.0, inv_step.y), vec2(0.0005), vec2(0.9995));
    vec2 uv_d = clamp(v_uv + vec2(0.0, inv_step.y), vec2(0.0005), vec2(0.9995));
    float dL = texture(u_depth, uv_l).r;
    float dR = texture(u_depth, uv_r).r;
    float dU = texture(u_depth, uv_u).r;
    float dD = texture(u_depth, uv_d).r;

    vec3 dPx = (abs(dR - d) < abs(d - dL))
        ? (reconstruct_world(uv_r, dR, rot) - P)
        : (P - reconstruct_world(uv_l, dL, rot));
    vec3 dPy = (abs(dD - d) < abs(d - dU))
        ? (reconstruct_world(uv_d, dD, rot) - P)
        : (P - reconstruct_world(uv_u, dU, rot));

    vec3 N = safe_normalize(cross(dPy, dPx), V);
    if (dot(N, V) < 0.0) N = -N;

    // 1. 8-direction x 3-step Horizon GTAO (~1.15m world-space radius — exact Metal parity)
    const float RADIUS_M = 1.15;
    vec3 up_ref = abs(V.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 side = normalize(cross(up_ref, V));
    vec4 p_off = ubo.view_proj * vec4(P + side * RADIUS_M, 1.0);
    float pw = (p_off.w >= 0.0) ? max(p_off.w, 1e-4) : min(p_off.w, -1e-4);
    vec2 uv_off = rotate_ndc(p_off.xy / pw, rot) * 0.5 + 0.5;
    vec2 px_delta = (uv_off - v_uv) * ubo.screen_params.xy;
    float max_px_r = max(ubo.screen_params.x, ubo.screen_params.y) * 0.13;
    float px_radius = clamp(length(px_delta), 3.0, max_px_r);

    // Interleaved gradient noise per half-res pixel (exact Metal seeds)
    float ign1 = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float ign2 = fract(52.9829189 * fract(dot(gl_FragCoord.xy + vec2(17.3, 29.7), vec2(0.06711056, 0.00583715))));
    float inv_r2 = 1.0 / (RADIUS_M * RADIUS_M);

    float occ = 0.0;
    for (int dir = 0; dir < 8; dir++) {
        float phi = (float(dir) + ign1) * (PI * 0.25);
        vec2 dir_uv = vec2(cos(phi), sin(phi)) * px_radius * ubo.screen_params.zw;
        float max_h = 0.0;
        for (int st = 1; st <= 3; st++) {
            float frac_s = (float(st) - 0.55 + ign2 * 0.45) * (1.0 / 3.0);
            vec2 suv = v_uv + dir_uv * (frac_s * frac_s);
            if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
            float sd = texture(u_depth, suv).r;
            if (sd >= 0.9999) continue;
            vec3 S = reconstruct_world(suv, sd, rot);
            vec3 delta = S - P;
            float dist2 = dot(delta, delta);
            float falloff = clamp(1.0 - dist2 * inv_r2, 0.0, 1.0);
            if (falloff <= 0.0) continue;
            float h_cos = dot(delta, N) * inversesqrt(max(dist2, 1e-6)) - 0.075;
            max_h = max(max_h, clamp(h_cos, 0.0, 1.0) * falloff);
        }
        occ += max_h;
    }

    float ao = pow(clamp(1.0 - (occ * (1.0 / 8.0)) * 1.18, 0.0, 1.0), 1.35);

    // 2. 6-Tap Screen-Space Contact Shadow March (~0.45m along primary directional light — exact Metal parity)
    float contact_vis = 1.0;
    if ((flags & 8u) != 0u) {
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
            float hit = 0.0;
            for (int k = 1; k <= 6; k++) {
                float t_frac = (float(k) - 0.35 + ign2 * 0.55) * (1.0 / 6.0);
                vec3 Q = P + N * 0.016 + L * (t_frac * CS_LEN);
                vec4 c_ray = ubo.view_proj * vec4(Q, 1.0);
                if (c_ray.w <= 1e-4) break;
                vec2 uv_ray = rotate_ndc(c_ray.xy / c_ray.w, rot) * 0.5 + 0.5;
                if (uv_ray.x < 0.0 || uv_ray.x > 1.0 || uv_ray.y < 0.0 || uv_ray.y > 1.0) break;
                float sd = texture(u_depth, uv_ray).r;
                if (sd >= 0.9999) continue;
                vec3 Ps = reconstruct_world(uv_ray, sd, rot);
                float depth_diff = length(Q - eye) - length(Ps - eye);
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

    // Store AO in .r, crisp contact shadow visibility in .g, metric view distance in .b
    out_color = vec4(ao, contact_vis, cam_dist, 1.0);
}
