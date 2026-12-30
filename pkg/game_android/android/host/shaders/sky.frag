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

layout(set = 0, binding = 6) uniform sampler3D u_sky_noise_3d;
layout(set = 0, binding = 7) uniform sampler2D u_sky_noise_2d;

layout(location = 0) in vec2 v_ndc;
layout(location = 1) flat in uint v_flags;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

const float PI = 3.14159265359;

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
}

float ign_noise(vec2 xy) {
    return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float hash31(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 hash33(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i + vec2(0.0, 0.0));
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float vnoise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

float fbm3_2d(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    const mat2 rot = mat2(vec2(0.80, -0.60), vec2(0.60, 0.80));
    for (int i = 0; i < 3; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.03 + vec2(13.7, 29.1);
        amp *= 0.5;
    }
    return v;
}

float fbm4(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    const mat2 rot = mat2(vec2(0.80, -0.60), vec2(0.60, 0.80));
    for (int i = 0; i < 4; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.04 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

float fbm3_3d(vec3 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 3; i++) {
        v += amp * vnoise3(p);
        p = p * 2.05 + vec3(11.3, 23.9, 7.1);
        amp *= 0.5;
    }
    return v;
}

float worley2(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float md = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 cell = n + g;
            vec2 o = vec2(hash21(cell), hash21(cell + vec2(37.2, 17.9)));
            vec2 r = g + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

float worley3(vec3 p) {
    vec3 n = floor(p);
    vec3 f = fract(p);
    float md = 8.0;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                vec3 g = vec3(float(i), float(j), float(k));
                vec3 o = hash33(n + g);
                vec3 r = g + o - f;
                md = min(md, dot(r, r));
            }
        }
    }
    return clamp(sqrt(md), 0.0, 1.0);
}

float remap01(float v, float lo, float hi) {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.008);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// Analytical ray-sphere intersection from origin (0, r0, 0) upward along V.y to shell radius R
float ray_sphere_dist(float r0, float Vy, float R) {
    float b = r0 * Vy;
    float c = r0 * r0 - R * R;
    float disc = max(b * b - c, 0.0);
    return max(-b + sqrt(disc), 0.0);
}

// True 3D Volumetric Cumulus Density Field backed by seamless 64^3 3D + 256^2 2D noise textures.
float eval_cloud_3d_tex(vec3 rel_pos, float h_norm, float cov, vec3 wind, bool high_detail, out float out_weather) {
    out_weather = 0.0;
    float h_prof = smoothstep(0.0, 0.16, h_norm) * (1.0 - smoothstep(0.52, 1.0, h_norm));
    if (h_prof <= 0.002) return 0.0;

    vec2 wp_xz = (rel_pos.xz + wind.xz) * 0.000145;
    float w_base = textureLod(u_sky_noise_2d, wp_xz * 0.125, 0.0).r;
    float w_ridge = textureLod(u_sky_noise_2d, (wp_xz * 2.15 + vec2(7.3, -4.1)) * 0.0625, 0.0).g;
    float weather = w_base * 0.68 + w_ridge * 0.32;
    out_weather = weather;

    float thresh = mix(0.64, 0.32, cov);
    if (weather * 0.56 + 0.385 <= thresh) return 0.0;

    vec3 p3 = (rel_pos + wind) * vec3(0.00038, 0.00052, 0.00038);
    float base_n = textureLod(u_sky_noise_3d, p3 * 0.25, 0.0).r;
    float base_shape = clamp((weather * 0.56 + base_n * 0.44 - thresh) / max(1.0 - thresh, 0.18), 0.0, 1.0);
    base_shape *= h_prof;
    if (base_shape <= 0.01) return 0.0;

    if (!high_detail) {
        return clamp(base_shape * 1.45, 0.0, 1.0);
    }

    vec3 q = p3 * 3.45 + vec3(base_n * 0.40);
    float w0 = textureLod(u_sky_noise_3d, q * 0.125, 0.0).g;
    float d = remap01(base_shape, 0.34 * (1.0 - w0) * (1.0 - base_shape * 0.25), 0.76);
    float wisps = textureLod(u_sky_noise_3d, (p3 * 5.2 + vec3(w0 * 0.55)) * 0.0625, 0.0).b;
    d = clamp((d - (1.0 - wisps) * 0.06 * (1.0 - d)) * 1.38, 0.0, 1.0);
    return d * d * (3.0 - 2.0 * d);
}

// Fast 1-fetch light-march cloud density reusing primary-step weather envelope.
float eval_cloud_light_tex(vec3 rel_pos, float h_norm, float cov, vec3 wind, float weather) {
    float h_prof = smoothstep(0.0, 0.16, h_norm) * (1.0 - smoothstep(0.52, 1.0, h_norm));
    if (h_prof <= 0.002) return 0.0;
    float thresh = mix(0.64, 0.32, cov);
    vec3 p3 = (rel_pos + wind) * vec3(0.00038, 0.00052, 0.00038);
    float base_n = textureLod(u_sky_noise_3d, p3 * 0.25, 0.0).r;
    float base_shape = clamp((weather * 0.56 + base_n * 0.44 - thresh) / max(1.0 - thresh, 0.18), 0.0, 1.0) * h_prof;
    return clamp(base_shape * 1.45, 0.0, 1.0);
}

// Texture-backed 4-cascade distant ocean wave height (identical spatial scales to Metal).
float eval_ocean_wave_h_tex(vec2 p, float t, float detail_fade) {
    const mat2 r0 = mat2(vec2( 0.9205,  0.3907), vec2(-0.3907,  0.9205));
    const mat2 r1 = mat2(vec2( 0.3256,  0.9455), vec2(-0.9455,  0.3256));
    const mat2 r2 = mat2(vec2( 0.6561, -0.7547), vec2( 0.7547,  0.6561));
    const mat2 r3 = mat2(vec2(-0.4695,  0.8829), vec2(-0.8829, -0.4695));

    vec2 p0 = (r0 * p) * vec2(0.85, 1.38) + vec2(t * 0.14, -t * 0.09);
    vec2 p1 = (r1 * p) * vec2(1.48, 2.30) + vec2(-t * 0.19, t * 0.16);
    vec2 p3 = (r3 * p) * vec2(5.60, 8.40) + vec2(-t * 0.44, t * 0.36);

    float c0 = textureLod(u_sky_noise_2d, p0 * 0.125, 0.0).r;
    float c1_cell = textureLod(u_sky_noise_2d, (p1 * 0.92 + vec2(c0 * 0.45, -c0 * 0.35)) * 0.0625, 0.0).b;
    float c1 = c1_cell * 0.55 + textureLod(u_sky_noise_2d, p1 * (1.15 * 0.125), 0.0).a * 0.45;
    float c2 = 0.0;
    if (detail_fade > 0.01) {
        vec2 p2 = (r2 * p) * vec2(2.75, 4.10) + vec2(t * 0.27, t * 0.21);
        c2 = textureLod(u_sky_noise_2d, (p2 + vec2(c1 * 0.35, -c0 * 0.30)) * 0.125, 0.0).a;
    }
    float c3 = textureLod(u_sky_noise_2d, p3 * 0.125, 0.0).a;

    return c0 * 0.50
         + c1 * 0.27 * mix(0.35, 1.0, detail_fade)
         + c2 * 0.14 * detail_fade
         + c3 * 0.09 * mix(0.25, 1.0, detail_fade);
}

float D_GGX(float ndh, float rough) {
    float a = rough * rough;
    float a2 = a * a;
    float denom = (ndh * ndh) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

vec3 eval_stars(vec3 V, float star_vis, float time) {
    if (star_vis <= 0.005 || V.y <= 0.01) return vec3(0.0);
    vec3 acc = vec3(0.0);

    // Subtle tilted Milky Way band (photographic night sky exposure)
    vec3 mw_axis = normalize(vec3(0.42, 0.62, -0.66));
    float mw_lat = abs(dot(V, mw_axis));
    float mw_band = exp(-mw_lat * mw_lat * 14.0);
    float mw_dust = fbm3_3d(V * 7.5 + vec3(2.1, 5.4, 1.3));
    vec3 mw_col = vec3(0.026, 0.036, 0.064) * mw_band * smoothstep(0.30, 0.74, mw_dust);
    acc += mw_col;

    // Layer 1: pinpoint hero diamond stars
    {
        vec3 p = V * 165.0;
        vec3 cell = floor(p);
        vec3 f = fract(p) - 0.5;
        vec3 rnd = hash33(cell);
        if (rnd.x > 0.966) {
            vec3 off = (rnd - 0.5) * 0.62;
            float d = length(f - off);
            float core_s = exp(-d * d * 560.0);
            float halo_s = exp(-d * d * 95.0) * 0.085;
            float mag = mix(0.45, 1.45, pow(fract(rnd.x * 113.7), 2.2));
            float twinkle = 0.80 + 0.20 * sin(time * 1.6 + rnd.y * 62.8318);
            vec3 tint = mix(
                mix(vec3(0.66, 0.82, 1.0), vec3(1.0, 0.98, 0.95), smoothstep(0.0, 0.55, rnd.z)),
                vec3(1.0, 0.82, 0.58),
                smoothstep(0.55, 1.0, rnd.z)
            );
            acc += tint * ((core_s + halo_s) * twinkle * mag * 3.4);
        }
    }
    // Layer 2: medium field stars
    {
        vec3 p = V * 285.0 + vec3(41.3, 19.7, 73.1);
        vec3 cell = floor(p);
        vec3 f = fract(p) - 0.5;
        vec3 rnd = hash33(cell);
        if (rnd.x > 0.946) {
            vec3 off = (rnd - 0.5) * 0.66;
            float d = length(f - off);
            float core_s = exp(-d * d * 615.0);
            float mag = mix(0.35, 1.25, pow(fract(rnd.x * 97.3), 2.4));
            float twinkle = 0.82 + 0.18 * sin(time * 2.2 + rnd.y * 62.8318);
            vec3 tint = mix(vec3(0.72, 0.85, 1.0), vec3(1.0, 0.90, 0.72), rnd.z);
            acc += tint * (core_s * twinkle * mag * 1.25);
        }
    }
    // Layer 3: faint star dust concentrated near Milky Way
    {
        vec3 p = V * 420.0 + vec3(91.7, 11.2, 37.9);
        vec3 cell = floor(p);
        vec3 f = fract(p) - 0.5;
        vec3 rnd = hash33(cell);
        float thresh = mix(0.958, 0.912, mw_band);
        if (rnd.x > thresh) {
            vec3 off = (rnd - 0.5) * 0.68;
            float d = length(f - off);
            float core_s = exp(-d * d * 660.0);
            vec3 tint = mix(vec3(0.78, 0.88, 1.0), vec3(1.0, 0.95, 0.86), rnd.z);
            acc += tint * (core_s * 0.55);
        }
    }
    float horiz_mask = smoothstep(0.02, 0.18, V.y);
    return acc * (star_vis * horiz_mask);
}

// Seamless localized lantern air-scattering halos against night sky
vec3 eval_point_air_scatter(vec3 eye, vec3 view_dir, float max_dist, float sun_int) {
    float night_boost = mix(0.14, 1.0, 1.0 - smoothstep(0.12, 1.3, sun_int));
    vec3 acc = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec4 pr = ubo.point_pos_radius[i];
        vec4 ci = ubo.point_col_int[i];
        if (pr.w <= 0.2 || ci.w <= 0.1) continue;
        vec3 to_l = pr.xyz - eye;
        float t_c = dot(to_l, view_dir);
        float t_clamped = clamp(t_c, 0.0, max_dist);
        vec3 closest = eye + view_dir * t_clamped;
        vec3 diff = pr.xyz - closest;
        float d2 = dot(diff, diff);
        if (d2 > pr.w * pr.w) continue;
        float d_perp = sqrt(d2);
        float s = sqrt(d2 + 0.07);
        float integral = max(atan(max_dist * s, s * s + t_c * (t_c - max_dist)), 0.0) / max(s, 0.14);
        float env = exp(-d_perp * 2.65);
        acc += ci.rgb * (ci.w * integral * env * 0.0072 * night_boost);
    }
    return acc;
}

void main() {
    vec4 p0 = ubo.inv_view_proj * vec4(v_ndc, 0.0, 1.0);
    vec4 p1 = ubo.inv_view_proj * vec4(v_ndc, 0.9, 1.0);
    float w0 = (p0.w >= 0.0) ? max(p0.w, 1e-5) : min(p0.w, -1e-5);
    float w1 = (p1.w >= 0.0) ? max(p1.w, 1e-5) : min(p1.w, -1e-5);
    vec3 V = safe_normalize(p1.xyz / w1 - p0.xyz / w0, vec3(0.0, 0.0, -1.0));

    vec3 sun_dir = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
    float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0);
    vec3 sun_col = ubo.atmo_sun_col_size.rgb;
    float sun_cos = max(ubo.atmo_sun_col_size.w, 0.99980);

    vec3 moon_dir = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_dir);
    float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0);
    vec3 moon_col = ubo.atmo_moon_col_stars.rgb;
    float star_vis = clamp(ubo.atmo_moon_col_stars.w, 0.0, 1.0);

    vec3 sky_zenith = ubo.atmo_sky_zenith_fog.rgb;
    vec3 sky_horizon = ubo.atmo_sky_horiz_exp.rgb;
    vec3 ground_col = ubo.atmo_gnd_amb_bloom.rgb;

    float cloud_cov = clamp(ubo.atmo_sky_params.y, 0.0, 1.0);
    float cloud_time = ubo.atmo_sky_params.z;

    // 1. Physical Rayleigh + harmonized Golden Hour deep twilight indigo zenith & dark photographic Midnight sky
    uint pc_flags = floatBitsToUint(ubo.eye_and_flags.w);
    bool is_cubemap_pass = (pc_flags & 32u) != 0u;
    float elev = max(V.y, 0.0);
    float low_sun = clamp(1.0 - max(sun_dir.y, 0.0) * 2.4, 0.0, 1.0);
    float night_mode = 1.0 - smoothstep(0.02, 0.25, sun_int);
    float night_moon = night_mode * clamp(moon_int * 2.0, 0.0, 1.0);
    vec3 zenith_base = sky_zenith * mix(vec3(1.0), vec3(0.46, 0.54, 0.88), night_moon);
    vec3 horiz_base = sky_horizon * mix(vec3(1.0), vec3(0.50, 0.58, 0.86), night_moon);
    vec3 twilight_zenith = mix(
        zenith_base,
        vec3(0.032, 0.105, 0.340),
        low_sun * (1.0 - night_mode) * smoothstep(0.08, 0.45, elev) * 0.85
    );
    // Harmonize anti-solar Golden Hour sky behind camera so the gazing orb matches the sunset naturally
    float gh_factor = low_sun * (1.0 - night_mode) * smoothstep(0.2, 0.6, sun_int);
    if (gh_factor > 0.01) {
        float anti_solar = clamp(-dot(V, sun_dir) * 0.5 + 0.5, 0.0, 1.0);
        vec3 anti_tint = mix(vec3(0.12, 0.15, 0.28), horiz_base * 0.88, 0.65);
        twilight_zenith = mix(twilight_zenith, anti_tint, (is_cubemap_pass ? 0.68 : 0.22) * gh_factor * anti_solar);
    }
    float horizon_curve = pow(1.0 - elev, mix(3.4, 6.2, low_sun));
    vec3 sky = mix(twilight_zenith, horiz_base, horizon_curve);

    // Directional low-sun warm Rayleigh-Mie horizon band (crisp cerulean -> peach -> golden gradient, reduced milkiness)
    vec2 v_xz = safe_normalize(vec3(V.x, 0.0, V.z), vec3(-1.0, 0.0, 0.0)).xz;
    vec2 s_xz = safe_normalize(vec3(sun_dir.x, 0.0, sun_dir.z), vec3(-1.0, 0.0, 0.0)).xz;
    float az_align = pow(max(dot(v_xz, s_xz) * 0.5 + 0.5, 0.0), 2.8);
    vec3 sky_at_horizon = horiz_base;
    if (sun_int > 0.001) {
        float horiz_band = pow(1.0 - elev, 12.5);
        vec3 warm_band_unit = sun_col * (low_sun * (0.16 + 0.84 * az_align) * clamp(sun_int * 0.42, 0.0, 1.15)) * 0.36;
        sky += warm_band_unit * horiz_band;
        sky_at_horizon += warm_band_unit;
    }

    if (V.y < 0.0) {
        sky = mix(sky_at_horizon, ground_col, smoothstep(0.0, 0.22, -V.y));
    }

    vec3 celestial = vec3(0.0);
    float lunar_halo = 0.0;
    float moon_disc_mask = 0.0;
    vec3 V_horiz = vec3(v_xz.x, 0.0, v_xz.y);

    // 2. Crisp 35mm HDR solar disc + tight dramatic golden Mie corona (less broad horizon milkiness)
    if (sun_int > 0.001) {
        float sdot = dot(V, sun_dir);
        float sdot_pos = max(sdot, 0.0);
        float above = smoothstep(-0.04, 0.03, V.y);
        float mie_hg = hg_phase(sdot, 0.86) * 0.085;
        float mie_corona = (sdot_pos > 0.94 ? pow(sdot_pos, 320.0) * 4.5 : 0.0)
                         + (sdot_pos > 0.90 ? pow(sdot_pos, 160.0) * 0.24 : 0.0);
        float sun_disc = smoothstep(sun_cos - 0.00010, sun_cos + 0.00004, sdot);
        sky += sun_col * (mie_hg + mie_corona) * clamp(sun_int, 0.0, 2.5) * above;
        celestial += sun_col * (sun_disc * 20.0 * clamp(sun_int, 0.45, 2.2)) * above;

        float sdot_h = dot(V_horiz, sun_dir);
        float sdot_h_pos = max(sdot_h, 0.0);
        float mie_h = hg_phase(sdot_h, 0.86) * 0.085
                    + (sdot_h_pos > 0.94 ? pow(sdot_h_pos, 320.0) * 4.5 : 0.0)
                    + (sdot_h_pos > 0.90 ? pow(sdot_h_pos, 160.0) * 0.24 : 0.0);
        sky_at_horizon += sun_col * (mie_h * clamp(sun_int, 0.0, 2.5) * smoothstep(-0.04, 0.03, 0.0));
    }

    // 3. Physically scaled 35mm photographic HDR full moon + tight crisp silver atmospheric aureole
    if (moon_int > 0.01) {
        float mdot = dot(V, moon_dir);
        float mdot_pos = max(mdot, 0.0);
        float above_m = smoothstep(-0.03, 0.03, V.y);
        lunar_halo = ((mdot_pos > 0.97 ? pow(mdot_pos, 900.0) * 0.16 : 0.0)
                    + (mdot_pos > 0.99 ? pow(mdot_pos, 3800.0) * 0.42 : 0.0)) * moon_int;
        sky += moon_col * lunar_halo * above_m;

        float mdot_h = max(dot(V_horiz, moon_dir), 0.0);
        float lhalo_h = ((mdot_h > 0.97 ? pow(mdot_h, 900.0) * 0.16 : 0.0)
                       + (mdot_h > 0.99 ? pow(mdot_h, 3800.0) * 0.42 : 0.0)) * moon_int;
        sky_at_horizon += moon_col * (lhalo_h * smoothstep(-0.03, 0.03, 0.0));

        float moon_cos = 0.999935;
        float disc = smoothstep(moon_cos - 0.000014, moon_cos + 0.000010, mdot);
        moon_disc_mask = disc;
        if (disc > 0.001) {
            vec3 ref_up = abs(moon_dir.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            vec3 m_right = normalize(cross(ref_up, moon_dir));
            vec3 m_up = cross(moon_dir, m_right);
            float m_sin = sqrt(max(1.0 - moon_cos * moon_cos, 1e-6));
            vec2 m_uv = vec2(dot(V, m_right), dot(V, m_up)) / m_sin;
            float r2 = dot(m_uv, m_uv);
            float limb = sqrt(max(1.0 - r2 * 0.84, 0.18));
            float mare_lg = fbm4(m_uv * 2.5 + vec2(3.1, 1.7));
            float mare_sm = fbm3_2d(m_uv * 5.6 - vec2(1.4, 2.7));
            float mare = mare_lg * 0.72 + mare_sm * 0.28;
            float c_dist = worley2(m_uv * 6.4 + vec2(1.4, 2.9));
            float crater_floor = 1.0 - smoothstep(0.14, 0.34, c_dist);
            float crater_rim = smoothstep(0.26, 0.38, c_dist) * (1.0 - smoothstep(0.38, 0.50, c_dist));
            vec2 tycho_v = m_uv - vec2(-0.18, -0.44);
            float tycho_r = length(tycho_v);
            float tycho_ang = (tycho_r > 1e-5) ? atan(tycho_v.y, tycho_v.x) : 0.0;
            float tycho_rays = pow(0.5 + 0.5 * cos(tycho_ang * 7.0 + sin(tycho_ang * 3.0)), 3.0) * exp(-tycho_r * 3.8);
            float tycho_spot = exp(-tycho_r * tycho_r * 140.0) * 0.18 + tycho_rays * 0.12;
            float shade = limb * mix(0.76, 1.08, smoothstep(0.32, 0.68, mare))
                        * (1.0 - crater_floor * 0.14 + crater_rim * 0.08) + tycho_spot * limb;
            celestial += moon_col * (disc * shade * 5.6 * clamp(moon_int * 2.4, 0.65, 1.45)) * above_m;
        }
    }

    // 4. True 3D Raymarched Volumetric Cumulus Cloud Slab (spherical Earth R=6371km, slab 1800m..3800m, 20/12 steps, zero fp32 cancellation)
    float cloud_alpha = 0.0;
    vec3 cloud_col = vec3(0.0);
    if (cloud_cov > 0.01 && V.y > 0.008) {
        const float R_earth = 6371000.0;
        const float inv_2R  = 0.5 / R_earth;
        const float h_base  = 1800.0;
        const float h_top   = 3800.0;
        const float inv_h_span = 1.0 / (h_top - h_base);
        const float r_cam   = R_earth + 10.0;

        float t_start = ray_sphere_dist(r_cam, V.y, R_earth + h_base);
        float t_end   = min(ray_sphere_dist(r_cam, V.y, R_earth + h_top), t_start + 12000.0);
        // Set while the GPU cannot keep up.
        bool simple = (floatBitsToUint(ubo.eye_and_flags.w) & 256u) != 0u;
        int kSteps = (simple || is_cubemap_pass) ? 12 : 20;
        float dt = (t_end - t_start) / float(kSteps);
        // Hash jitter eliminates diagonal IGN hatching stripes in Midnight clouds
        float jitter = hash21(gl_FragCoord.xy + vec2(17.3, 31.7));
        // Fewer steps leave more grain, so they are jittered less.
        if (simple) jitter = 0.25 + 0.5 * jitter;

        bool sun_dom = (sun_int >= moon_int);
        vec3 dom_dir = sun_dom ? sun_dir : moon_dir;
        vec3 dom_col = sun_dom ? sun_col : moon_col;
        float dom_int = max(sun_int, moon_int);
        float cos_th = dot(V, dom_dir);
        float phase = 0.72 * hg_phase(cos_th, 0.78) + 0.28 * hg_phase(cos_th, -0.22);
        float direct_mask = mix(1.0, 0.08 + 0.92 * pow(max(cos_th, 0.0), 2.8), night_mode);
        float moon_ang = pow(max(cos_th * 0.5 + 0.5, 0.0), 3.0);

        vec3 amb_top_day = mix(sky_zenith * 1.45 + sky_horizon * 0.36, horiz_base * 0.78 + sun_col * 0.36, low_sun * 0.70);
        vec3 amb_bot_day = mix(sky_zenith * 0.44 + sky_horizon * 0.28, vec3(0.11, 0.11, 0.18) + sun_col * vec3(0.42, 0.18, 0.14) * clamp(sun_int * 0.28, 0.0, 0.55), low_sun) * 0.72;

        float T = 1.0;
        vec3 L_scat = vec3(0.0);
        float avg_t = 0.0;
        float w_t = 0.0;
        const float l_dists[4] = float[4]( 85.0, 230.0, 510.0, 1020.0 );
        const float l_ws[4]    = float[4]( 110.0, 195.0, 345.0, 590.0 );

        vec3 wind = vec3(cloud_time * 42.0, 0.0, cloud_time * 16.0);
        for (int s = 0; s < kSteps; s++) {
            float t_cur = t_start + (float(s) + jitter) * dt;
            vec3 rel_pos = V * t_cur;
            float alt = 10.0 + rel_pos.y + (t_cur * t_cur) * inv_2R;
            float h_norm = clamp((alt - h_base) * inv_h_span, 0.0, 1.0);
            float weather_s = 0.0;
            float d = eval_cloud_3d_tex(rel_pos, h_norm, cloud_cov, wind, !is_cubemap_pass, weather_s);
            if (d > 0.002) {
                // 4-step directional light march toward sun/moon (reuses primary-step weather envelope)
                float tau = 0.0;
                for (int ls = 0; ls < 4; ls += simple ? 2 : 1) {
                    vec3 l_rel = rel_pos + dom_dir * l_dists[ls];
                    float l_r2 = dot(l_rel, l_rel);
                    float l_alt = 10.0 + l_rel.y + l_r2 * inv_2R;
                    float l_h = clamp((l_alt - h_base) * inv_h_span, 0.0, 1.0);
                    if (l_h < 0.995) {
                        tau += eval_cloud_light_tex(l_rel, l_h, cloud_cov, wind, weather_s) * (l_ws[ls] + (simple ? l_ws[ls + 1] : 0.0)) * 0.0036;
                    }
                }
                // Beer-Powder multiple scattering + multi-scatter octave + dual-lobe HG + 1.45x silver lining
                float beer_powder = exp(-tau) * (1.0 - 0.72 * exp(-2.0 * tau));
                float multi_scat = 0.25 * exp(-tau * 0.28);
                float light_e = beer_powder * (0.58 + 1.55 * min(phase, 2.8)) + multi_scat * (0.52 + 0.48 * h_norm);
                float silver = pow(max(cos_th, 0.0), 11.0) * exp(-tau * 0.78) * (1.25 * 1.45);

                vec3 day_amb = mix(amb_bot_day, amb_top_day, smoothstep(0.06, 0.78, h_norm));
                vec3 night_amb = (twilight_zenith * 0.18 + ground_col * 0.06) * (0.20 + 0.80 * moon_ang) * mix(0.45, 1.0, h_norm);
                vec3 amb = mix(day_amb, night_amb, night_mode);
                vec3 direct = dom_col * (dom_int * direct_mask * (light_e + silver));

                float sigma_t = d * 0.0046;
                float step_T = exp(-sigma_t * dt);
                vec3 S_int = (direct + amb) * (1.0 - step_T);
                L_scat += T * S_int;
                float w_step = T * (1.0 - step_T);
                avg_t += t_cur * w_step;
                w_t += w_step;
                T *= step_T;
                if (T < 0.012) break;
            }
        }

        cloud_alpha = clamp(1.0 - T, 0.0, 0.98);
        if (cloud_alpha > 0.002) {
            float dist_to_cloud = (w_t > 1e-5) ? (avg_t / w_t) : t_start;
            float aerial = exp(-dist_to_cloud * 0.000045);
            cloud_col = L_scat / max(cloud_alpha, 1e-4);
            cloud_col = mix(mix(sky_at_horizon, twilight_zenith * 0.42, night_mode), cloud_col, aerial);
            cloud_alpha *= smoothstep(0.008, 0.062, V.y);
        }
    }

    // 5. 100% cloud-occluded stars (skip evaluation when obscured by clouds or daytime)
    float cloud_clear = 1.0 - smoothstep(0.0, 0.06, cloud_alpha);
    float star_mask = cloud_clear * (1.0 - clamp(lunar_halo * 2.5, 0.0, 1.0)) * (1.0 - moon_disc_mask);
    if (star_vis > 0.005 && star_mask > 0.001 && V.y > 0.01) {
        sky += eval_stars(V, star_vis, cloud_time) * star_mask;
    }
    sky += celestial * (1.0 - cloud_alpha * 0.90);
    sky = mix(sky, cloud_col, cloud_alpha);

    // 6. Procedural distant Mediterranean sea (4-cascade sparkling waves) & seamless 360-deg coastal mountain ridges
    if (V.y < 0.058) {
        vec3 dom_col = (sun_int >= moon_int) ? sun_col : moon_col;
        float dom_int = max(sun_int, moon_int);
        vec3 horizon_haze = sky_at_horizon;

        // 6a. Multi-cascade sparkling Mediterranean ocean + sub-pixel HDR sun/moon glints + Rayleigh/Mie horizon haze
        if (V.y < 0.004) {
            float sea_mask = 1.0 - smoothstep(-0.002, 0.004, V.y);
            float dep = max(-V.y, 0.001);
            float z_sea = clamp(1.0 / (dep + 0.004), 1.0, 220.0);
            float log_d = log2(1.0 + z_sea * 0.85);
            vec2 sea_p = v_xz * (1.8 + log_d * 2.8);

            // GLSL-safe monotonic equivalent of smoothstep(0.075, 0.002, -V.y)
            float grazing_t = 1.0 - smoothstep(0.002, 0.075, -V.y);
            float sea_rough = mix(0.045, 0.38, grazing_t);
            float detail_fade = 1.0 - grazing_t;
            float e_sea = mix(0.028, 0.12, grazing_t);
            float h0 = eval_ocean_wave_h_tex(sea_p, cloud_time, detail_fade);
            float hx = (eval_ocean_wave_h_tex(sea_p + vec2(e_sea, 0.0), cloud_time, detail_fade) - h0) / e_sea;
            float hz = (eval_ocean_wave_h_tex(sea_p + vec2(0.0, e_sea), cloud_time, detail_fade) - h0) / e_sea;

            float slope_damp = 0.29 * (1.0 - 0.70 * grazing_t);
            vec3 sea_N = normalize(vec3(-hx * slope_damp, 1.0, -hz * slope_damp));
            // Fine capillary sparkle normal for thousands of crisp sub-pixel HDR sun/moon glints along reflection path
            vec2 cap_p = (sea_p * 8.5 + vec2(cloud_time * 0.56, -cloud_time * 0.43)) * 0.125;
            float cap_x = (textureLod(u_sky_noise_2d, cap_p + vec2(0.02, 0.0), 0.0).a
                         - textureLod(u_sky_noise_2d, cap_p - vec2(0.02, 0.0), 0.0).a);
            float cap_z = (textureLod(u_sky_noise_2d, cap_p + vec2(0.0, 0.02), 0.0).a
                         - textureLod(u_sky_noise_2d, cap_p - vec2(0.0, 0.02), 0.0).a);
            vec3 cap_N = normalize(sea_N + vec3(-cap_x, 0.0, -cap_z) * (0.28 * (1.0 - 0.52 * grazing_t)));

            vec3 V_sea = safe_normalize(vec3(V.x, min(V.y, -0.002), V.z), vec3(-1.0, -0.02, 0.0));
            vec3 sea_R = reflect(V_sea, sea_N);
            sea_R.y = abs(sea_R.y);
            float sea_ndv = max(dot(-V_sea, sea_N), 0.01);
            float sf_t = clamp(1.0 - sea_ndv, 0.0, 1.0);
            float sf_t2 = sf_t * sf_t;
            float sea_F = 0.02 + 0.98 * (sf_t2 * sf_t2 * sf_t);

            // Desaturated dark photographic slate at Midnight; deep Mediterranean teal-navy by day
            vec3 sea_deep = mix(vec3(0.004, 0.008, 0.015), vec3(0.014, 0.056, 0.094), clamp(sun_int * 0.45, 0.0, 1.0));

            // Evaluate the exact same atmospheric sky + solar/lunar Mie scatter gradient along sea_R
            float sea_elev = clamp(sea_R.y, 0.0, 1.0);
            vec3 sea_zenith = mix(
                zenith_base,
                min(zenith_base, vec3(0.050, 0.105, 0.275)),
                low_sun * (1.0 - night_mode) * smoothstep(0.12, 0.62, sea_elev) * 0.72
            );
            vec3 sea_sky = mix(sea_zenith, horiz_base, pow(1.0 - sea_elev, mix(3.4, 4.6, low_sun)));
            if (sun_int > 0.001) {
                vec2 sr_xz = safe_normalize(vec3(sea_R.x, 0.0, sea_R.z), V_horiz).xz;
                float sr_az = pow(max(dot(sr_xz, s_xz) * 0.5 + 0.5, 0.0), 2.8);
                float sr_hband = pow(1.0 - sea_elev, 9.5);
                sea_sky += sun_col * (sr_hband * low_sun * (0.20 + 0.90 * sr_az) * clamp(sun_int * 0.42, 0.0, 1.15)) * 0.52;
                float sr_sdot = dot(sea_R, sun_dir);
                float sr_sdot_pos = max(sr_sdot, 0.0);
                float sr_mie = hg_phase(sr_sdot, 0.84) * 0.16 + pow(sr_sdot_pos, 48.0) * 0.58;
                sea_sky += sun_col * (sr_mie * clamp(sun_int, 0.0, 2.5));
            }
            if (moon_int > 0.01) {
                float sr_mdot = max(dot(sea_R, moon_dir), 0.0);
                sea_sky += moon_col * (pow(sr_mdot, 220.0) * 0.22 * moon_int);
            }
            if (night_mode > 0.01) {
                float sea_sky_lum = dot(sea_sky, vec3(0.2126, 0.7152, 0.0722));
                sea_sky = mix(sea_sky, vec3(sea_sky_lum) * vec3(0.76, 0.86, 1.06), night_mode * 0.52);
            }
            sea_sky = mix(sea_sky, sky_at_horizon, sea_rough * 0.55);
            vec3 sea_col = mix(sea_deep, sea_sky, smoothstep(0.0, 1.0, sea_F) * mix(0.88, 0.58, night_mode));

            // Subtle wind-driven distant whitecap foam hints on steep daytime wave crests
            float sun_day_w = smoothstep(0.35, 1.50, sun_int);
            float crest_h = clamp(h0 * 0.72 + length(vec2(hx, hz)) * 0.42, 0.0, 1.0);
            float foam_mask = smoothstep(0.62, 0.88, crest_h) * sun_day_w * 0.18 * (1.0 - grazing_t * 0.55);
            vec3 foam_col = mix(vec3(0.84, 0.90, 0.96), sun_col * 1.05, low_sun * 0.70) * clamp(sun_int * 0.22, 0.25, 0.95);
            sea_col = mix(sea_col, foam_col, foam_mask);

            float broad_rough = max(sea_rough, 0.34);
            if (sun_int > 0.001) {
                vec3 H_s = safe_normalize(sun_dir - V_sea, vec3(0.0, 1.0, 0.0));
                float ndh_s = max(dot(sea_N, H_s), 0.0);
                float ndh_cap = max(dot(cap_N, H_s), 0.0);
                float sparkle_s = min(D_GGX(ndh_cap, 0.018) * 0.022, 8.5) * smoothstep(0.003, 0.045, -V.y);
                float glint_s = (min(D_GGX(ndh_s, sea_rough) * 0.055, 4.2) + D_GGX(ndh_s, broad_rough) * 0.045 + sparkle_s) * sea_F;
                sea_col += sun_col * (glint_s * clamp(sun_int, 0.0, 2.2) * smoothstep(-0.02, 0.04, sun_dir.y));
            }
            vec3 moon_shimmer_col = vec3(0.0);
            if (moon_int > 0.01) {
                vec3 H_m = safe_normalize(moon_dir - V_sea, vec3(0.0, 1.0, 0.0));
                float ndh_m = max(dot(sea_N, H_m), 0.0);
                float ndh_cap = max(dot(cap_N, H_m), 0.0);
                float sparkle_m = min(D_GGX(ndh_cap, 0.028) * 0.012, 3.8) * smoothstep(0.0015, 0.032, -V.y);
                float glint_m = (min(D_GGX(ndh_m, max(sea_rough, 0.075)) * 0.042, 2.6) + D_GGX(ndh_m, broad_rough) * 0.032 + sparkle_m) * sea_F;
                vec3 silver_moon = mix(moon_col, vec3(0.88, 0.92, 0.98), 0.45);
                moon_shimmer_col = silver_moon * (glint_m * moon_int * smoothstep(-0.02, 0.04, moon_dir.y));
                sea_col += moon_shimmer_col;
            }

            // Seamless exponential mist dissolution at the horizon (exp(-max(-V.y,0)*62.0), zero ruler seam!)
            float dist_haze = pow(smoothstep(-0.12, 0.0, V.y), 1.65) * 0.36;
            float horiz_mist = exp(-max(-V.y, 0.0) * 62.0);
            float mist_w = clamp(max(horiz_mist, dist_haze), 0.0, 1.0);
            sea_col = mix(sea_col, sky_at_horizon, mist_w);
            // Preserve Midnight silver moonlight shimmer gracefully all the way to the distant sea horizon
            if (moon_int > 0.01) {
                sea_col += moon_shimmer_col * (mist_w * 0.48 * smoothstep(0.0005, 0.012, -V.y));
            }
            sky = mix(sky, sea_col, sea_mask);
        }

        // 6b. Seamless 360-deg coastal mountain ridges (skip below horizon where above_sea == 0)
        if (V.y > -0.003) {
            float bay_dip = 1.0 - 0.58 * exp(-pow(v_xz.y * 2.8, 2.0)) * (1.0 - smoothstep(-0.85, -0.2, v_xz.x));
            float n_far = textureLod(u_sky_noise_2d, (v_xz * 3.1 + vec2(2.3, 1.1)) * 0.125, 0.0).r;
            float h_far = (0.004 + 0.042 * pow(n_far, 1.25)) * mix(0.45, 1.0, bay_dip);
            float m_far = 1.0 - smoothstep(h_far - 0.0016, h_far + 0.0014, V.y);
            if (m_far > 0.001) {
                float n_far2 = textureLod(u_sky_noise_2d, (v_xz * 3.1 + vec2(2.38, 1.14)) * 0.125, 0.0).r;
                float ridge_slope = clamp((n_far2 - n_far) * 6.0, -1.0, 1.0);
                vec3 far_base = mix(ground_col * 0.65, vec3(0.055, 0.075, 0.125) * max(ubo.atmo_sky_params.w, 0.2), 0.55);
                far_base += dom_col * (max(ridge_slope * dot(v_xz, s_xz), 0.0) * dom_int * 0.08);
                vec3 far_col = mix(far_base, horizon_haze, 0.74);
                float above_sea = smoothstep(-0.003, 0.002, V.y);
                sky = mix(sky, far_col, m_far * above_sea);
            }

            float n_near = textureLod(u_sky_noise_2d, (v_xz * 5.4 + vec2(-4.1, 3.7)) * 0.125, 0.0).r;
            float h_near = (-0.004 + 0.028 * pow(n_near, 1.45)) * mix(0.32, 1.0, bay_dip);
            float m_near = 1.0 - smoothstep(h_near - 0.0014, h_near + 0.0012, V.y);
            if (m_near > 0.001) {
                float crest = smoothstep(h_near - 0.005, h_near, V.y);
                vec3 near_base = mix(ground_col * 0.55, vec3(0.050, 0.064, 0.072) * max(ubo.atmo_sky_params.w, 0.18), 0.5);
                near_base += dom_col * (crest * dom_int * 0.09 * (0.35 + 0.65 * az_align));
                vec3 near_col = mix(near_base, horizon_haze, 0.52);
                float above_sea = smoothstep(-0.003, 0.001, V.y);
                sky = mix(sky, near_col, m_near * above_sea);
            }
        }
    }

    // 7. Seamless localized lantern air-scattering halos against night sky (skip when no point lights or in cubemap)
    if (!is_cubemap_pass && (pc_flags & 128u) != 0u) {
        sky += eval_point_air_scatter(ubo.eye_and_flags.xyz, V, 100.0, sun_int);
    }

    out_color = vec4(max(sky, vec3(0.0)), 1.0);
    out_nr = vec4(0.0, 0.0, 1.0, 0.0);
}
