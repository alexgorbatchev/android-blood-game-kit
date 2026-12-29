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

layout(location = 0) in vec2 v_ndc;
layout(location = 1) flat in uint v_flags;

layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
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

float fbm5_2d(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    const mat2 rot = mat2(vec2(0.80, -0.60), vec2(0.60, 0.80));
    for (int i = 0; i < 5; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.04 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

float fbm6_2d(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    const mat2 rot = mat2(vec2(0.80, -0.60), vec2(0.60, 0.80));
    for (int i = 0; i < 6; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

float ridged_fbm6_2d(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    const mat2 rot = mat2(vec2(0.80, -0.60), vec2(0.60, 0.80));
    for (int i = 0; i < 6; i++) {
        float n = 1.0 - abs(vnoise2(p) * 2.0 - 1.0);
        v += amp * (n * sqrt(max(n, 0.0)));
        p = rot * p * 2.05 + vec2(13.3, 27.9);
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

// 6-octave ridged/eroded cumulus FBM (exact Metal v8 parity)
float eval_cloud_density(vec2 p, float cov, float time) {
    vec2 drift = vec2(time * 0.014, time * 0.005);
    vec2 q = p * 2.2 + drift;
    float base_fbm = fbm6_2d(q * 0.72);
    float billow = ridged_fbm6_2d(q * 1.15 + vec2(base_fbm * 0.45, -base_fbm * 0.35));
    float shape = base_fbm * 0.58 + billow * 0.42;
    float fbm_detail = fbm6_2d(q * 2.85 - drift * 1.7 + vec2(base_fbm * 0.50, billow * 0.40));
    float thresh = mix(0.68, 0.32, cov);
    float base_d = clamp((shape - thresh) / max(1.0 - thresh, 0.16), 0.0, 1.0);
    float eroded = base_d - (1.0 - fbm_detail) * 0.32 * (1.0 - base_d * 0.45);
    return smoothstep(0.02, 0.24, eroded);
}

float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.008);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// 3 non-collinear rotated multi-octave FBM + cellular ocean wave cascades (exact Metal v8 parity)
float eval_ocean_wave_h(vec2 p, float t, float detail_fade) {
    const mat2 r0 = mat2(vec2( 0.9205,  0.3907), vec2(-0.3907,  0.9205)); // +23 deg
    const mat2 r1 = mat2(vec2( 0.3256,  0.9455), vec2(-0.9455,  0.3256)); // +71 deg
    const mat2 r2 = mat2(vec2( 0.6561, -0.7547), vec2( 0.7547,  0.6561)); // -49 deg

    vec2 p0 = (r0 * p) * vec2(0.85, 1.35) + vec2(t * 0.14, -t * 0.09);
    vec2 p1 = (r1 * p) * vec2(1.45, 2.25) + vec2(-t * 0.19, t * 0.16);
    vec2 p2 = (r2 * p) * vec2(2.65, 3.85) + vec2(t * 0.27, t * 0.21);

    float c0 = fbm4(p0);
    float c1_cell = 1.0 - worley2(p1 * 0.92 + vec2(c0 * 0.45, -c0 * 0.35));
    float c1 = c1_cell * 0.55 + fbm3_2d(p1 * 1.15) * 0.45;
    float c2 = fbm3_2d(p2 + vec2(c1 * 0.35, -c0 * 0.30));

    return c0 * 0.56 + c1 * 0.30 * mix(0.35, 1.0, detail_fade) + c2 * 0.14 * detail_fade;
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

    // Subtle tilted Milky Way band (photographic night sky exposure — exact Metal v8 parity)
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

// Seamless localized lantern air-scattering halos against night sky (exact parity with scene3d.frag & Metal)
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
        float a0 = atan((0.0 - t_c) / s);
        float a1 = atan((max_dist - t_c) / s);
        float integral = max(a1 - a0, 0.0) / max(s, 0.14);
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
    float elev = max(V.y, 0.0);
    float low_sun = clamp(1.0 - max(sun_dir.y, 0.0) * 2.4, 0.0, 1.0);
    float night_mode = 1.0 - smoothstep(0.02, 0.25, sun_int);
    float night_moon = night_mode * clamp(moon_int * 2.0, 0.0, 1.0);
    vec3 zenith_base = sky_zenith * mix(vec3(1.0), vec3(0.46, 0.54, 0.88), night_moon);
    vec3 horiz_base = sky_horizon * mix(vec3(1.0), vec3(0.50, 0.58, 0.86), night_moon);
    vec3 twilight_zenith = mix(
        zenith_base,
        min(zenith_base, vec3(0.055, 0.115, 0.285)),
        low_sun * (1.0 - night_mode) * smoothstep(0.15, 0.65, elev) * 0.65
    );
    if ((pc_flags & 32u) != 0u) {
        float gh_factor = low_sun * (1.0 - night_mode) * smoothstep(0.2, 0.6, sun_int);
        float anti_solar = clamp(-dot(V, sun_dir) * 0.5 + 0.5, 0.0, 1.0);
        twilight_zenith = mix(twilight_zenith, horiz_base * 0.78, 0.38 * gh_factor * anti_solar);
    }
    float horizon_curve = pow(1.0 - elev, mix(3.4, 4.6, low_sun));
    vec3 sky = mix(twilight_zenith, horiz_base, horizon_curve);

    // Directional low-sun warm Rayleigh-Mie horizon band (confined low so upper dome stays cool indigo)
    vec2 v_xz = safe_normalize(vec3(V.x, 0.0, V.z), vec3(-1.0, 0.0, 0.0)).xz;
    vec2 s_xz = safe_normalize(vec3(sun_dir.x, 0.0, sun_dir.z), vec3(-1.0, 0.0, 0.0)).xz;
    float az_align = pow(max(dot(v_xz, s_xz) * 0.5 + 0.5, 0.0), 2.8);
    vec3 sky_at_horizon = horiz_base;
    if (sun_int > 0.001) {
        float horiz_band = pow(1.0 - elev, 9.5);
        vec3 warm_band_unit = sun_col * (low_sun * (0.20 + 0.90 * az_align) * clamp(sun_int * 0.42, 0.0, 1.15)) * 0.52;
        sky += warm_band_unit * horiz_band;
        sky_at_horizon += warm_band_unit;
    }

    if (V.y < 0.0) {
        sky = mix(sky_at_horizon, ground_col, smoothstep(0.0, 0.22, -V.y));
    }

    vec3 stars = eval_stars(V, star_vis, cloud_time);
    vec3 celestial = vec3(0.0);
    float lunar_halo = 0.0;
    float moon_disc_mask = 0.0;
    vec3 V_horiz = vec3(v_xz.x, 0.0, v_xz.y);

    // 2. Crisp ~1.1 deg HDR solar disc + tight dramatic golden Mie corona
    if (sun_int > 0.001) {
        float sdot = dot(V, sun_dir);
        float sdot_pos = max(sdot, 0.0);
        float above = smoothstep(-0.04, 0.03, V.y);
        float mie_hg = hg_phase(sdot, 0.84) * 0.16;
        float mie_corona = pow(sdot_pos, 320.0) * 4.5 + pow(sdot_pos, 48.0) * 0.65;
        float sun_disc = smoothstep(sun_cos - 0.00010, sun_cos + 0.00004, sdot);
        sky += sun_col * (mie_hg + mie_corona) * clamp(sun_int, 0.0, 2.5) * above;
        celestial += sun_col * (sun_disc * 20.0 * clamp(sun_int, 0.45, 2.2)) * above;

        float sdot_h = dot(V_horiz, sun_dir);
        float sdot_h_pos = max(sdot_h, 0.0);
        float mie_h = hg_phase(sdot_h, 0.84) * 0.16 + pow(sdot_h_pos, 320.0) * 4.5 + pow(sdot_h_pos, 48.0) * 0.65;
        sky_at_horizon += sun_col * (mie_h * clamp(sun_int, 0.0, 2.5) * smoothstep(-0.04, 0.03, 0.0));
    }

    // 3. Crisp ~0.9 deg photographic HDR full moon + tight crisp silver atmospheric aureole
    if (moon_int > 0.01) {
        float mdot = dot(V, moon_dir);
        float mdot_pos = max(mdot, 0.0);
        float above_m = smoothstep(-0.03, 0.03, V.y);
        lunar_halo = (pow(mdot_pos, 260.0) * 0.22 + pow(mdot_pos, 1100.0) * 0.65 + pow(mdot_pos, 4200.0) * 1.10) * moon_int;
        sky += moon_col * lunar_halo * above_m;

        float mdot_h = max(dot(V_horiz, moon_dir), 0.0);
        float lhalo_h = (pow(mdot_h, 260.0) * 0.22 + pow(mdot_h, 1100.0) * 0.65 + pow(mdot_h, 4200.0) * 1.10) * moon_int;
        sky_at_horizon += moon_col * (lhalo_h * smoothstep(-0.03, 0.03, 0.0));

        float moon_cos = 0.99988;
        float disc = smoothstep(moon_cos - 0.000025, moon_cos + 0.000015, mdot);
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
            celestial += moon_col * (disc * shade * 5.4 * clamp(moon_int * 2.4, 0.65, 1.45)) * above_m;
        }
    }

    // 4. 6-Octave perspective ridged/eroded volumetric cumulus clouds with sculpted base depth & crisp silver linings
    float cloud_alpha = 0.0;
    vec3 cloud_col = vec3(0.0);
    if (cloud_cov > 0.01 && V.y > 0.005) {
        float t_cloud = 1.0 / (max(V.y, 0.0) + 0.09);
        vec2 dome_uv = V.xz * t_cloud * 0.42;
        float density = eval_cloud_density(dome_uv, cloud_cov, cloud_time);
        float cirrus = smoothstep(0.62, 0.86, fbm5_2d(dome_uv * 4.2 + vec2(cloud_time * 0.022, -cloud_time * 0.008))) * 0.18 * cloud_cov;
        float total_d = clamp(density + cirrus * (1.0 - density), 0.0, 1.0);
        float horiz_fade = smoothstep(0.015, 0.15, V.y);
        cloud_alpha = clamp(total_d * horiz_fade * 0.94, 0.0, 0.96);

        if (cloud_alpha > 0.002) {
            bool sun_dom = (sun_int >= moon_int);
            vec3 dom_dir = sun_dom ? sun_dir : moon_dir;
            vec3 dom_col = sun_dom ? sun_col : moon_col;
            float dom_int = max(sun_int, moon_int);

            float dom_xz_len = length(dom_dir.xz);
            vec2 dom_xz = (dom_xz_len > 1e-4) ? (dom_dir.xz / dom_xz_len) : vec2(1.0, 0.0);

            const float steps[4] = float[4]( 0.025, 0.065, 0.130, 0.220 );
            const float weights[4] = float[4]( 0.34, 0.30, 0.21, 0.15 );
            float tau = 0.0;
            for (int s = 0; s < 4; s++) {
                float ds = eval_cloud_density(dome_uv + dom_xz * steps[s], cloud_cov, cloud_time);
                tau += ds * weights[s];
            }
            float beer = exp(-tau * 3.10);
            float powder = 1.0 - exp(-total_d * 2.8);
            float light_energy = beer * mix(0.58, 1.45, powder);

            float cos_th = dot(V, dom_dir);
            float dual_hg = 0.70 * hg_phase(cos_th, 0.74) + 0.30 * hg_phase(cos_th, -0.25);
            float silver_rim = pow(max(cos_th, 0.0), 11.0) * beer * (1.15 + 0.85 * (1.0 - density));

            // Volumetric base darkening (0.62..1.0) + cool sky-blue ambient undersides in day; dark silhouettes at Midnight
            float cloud_height_proxy = clamp(beer * 0.65 + (1.0 - density) * 0.35, 0.0, 1.0);
            float base_depth = mix(0.62, 1.0, cloud_height_proxy);
            float base_shade = mix(0.52, 1.0, beer) * mix(1.0, 0.72, smoothstep(0.35, 0.92, density)) * base_depth;
            float moon_ang = pow(max(cos_th * 0.5 + 0.5, 0.0), 3.4);
            float day_fill_mask = smoothstep(0.30, 0.65, sun_int);
            vec3 cool_sky_fill = (sky_zenith * 1.35 + sky_horizon * 0.25) * mix(0.68, 1.0, beer) * base_depth;
            vec3 dusk_amb = mix(twilight_zenith * 0.45 + ground_col * 0.12, horiz_base * 0.52, 0.35) * mix(0.55, 1.0, beer) * base_depth;
            vec3 day_amb = mix(dusk_amb, cool_sky_fill, day_fill_mask);
            vec3 night_amb = (twilight_zenith * 0.22 + ground_col * 0.10) * (0.22 + 0.78 * moon_ang) * base_depth;
            vec3 base_amb = mix(day_amb, night_amb, night_mode);

            float direct_mask = mix(1.0, 0.05 + 0.95 * pow(max(cos_th, 0.0), 3.0), night_mode);
            vec3 direct_lit = dom_col * (dom_int * direct_mask * (
                0.56 * light_energy * base_shade
              + 0.68 * light_energy * min(dual_hg, 3.0) * base_depth
              + 1.15 * silver_rim
            ));
            vec3 golden_under = sun_col * vec3(1.26, 0.62, 0.42) * (low_sun * clamp(sun_int * 0.55, 0.0, 1.0) * (1.0 - beer) * 0.52);

            cloud_col = base_amb + direct_lit + golden_under;
            cloud_col = mix(mix(sky_at_horizon, twilight_zenith * 0.42, night_mode), cloud_col, smoothstep(0.015, 0.14, V.y));
        }
    }

    // 5. 100% cloud-occluded stars (GLSL-safe monotonic equivalent of smoothstep(0.06, 0.0, cloud_alpha))
    float cloud_clear = 1.0 - smoothstep(0.0, 0.06, cloud_alpha);
    float star_mask = cloud_clear * (1.0 - clamp(lunar_halo * 2.5, 0.0, 1.0)) * (1.0 - moon_disc_mask);
    sky += stars * star_mask;
    sky += celestial * (1.0 - cloud_alpha * 0.88);
    sky = mix(sky, cloud_col, cloud_alpha);

    // 6. Procedural distant Mediterranean sea & seamless 360-deg coastal mountain ridges
    if (V.y < 0.058) {
        vec3 dom_col = (sun_int >= moon_int) ? sun_col : moon_col;
        float dom_int = max(sun_int, moon_int);
        vec3 horizon_haze = sky_at_horizon;

        // 6a. Log-distance anisotropic non-collinear cellular/FBM ocean waves + sky-matched reflections + exponential horizon mist
        if (V.y < 0.002) {
            float sea_mask = 1.0 - smoothstep(-0.002, 0.002, V.y);
            float dep = max(-V.y, 0.001);
            float z_sea = clamp(1.0 / (dep + 0.004), 1.0, 220.0);
            float log_d = log2(1.0 + z_sea * 0.85);
            vec2 sea_p = v_xz * (1.8 + log_d * 2.8);

            // GLSL-safe monotonic equivalent of smoothstep(0.07, 0.002, -V.y)
            float grazing_t = 1.0 - smoothstep(0.002, 0.07, -V.y);
            float sea_rough = mix(0.055, 0.44, grazing_t);
            float detail_fade = 1.0 - grazing_t;
            float e_sea = mix(0.035, 0.14, grazing_t);
            float h0 = eval_ocean_wave_h(sea_p, cloud_time, detail_fade);
            float hx = (eval_ocean_wave_h(sea_p + vec2(e_sea, 0.0), cloud_time, detail_fade) - h0) / e_sea;
            float hz = (eval_ocean_wave_h(sea_p + vec2(0.0, e_sea), cloud_time, detail_fade) - h0) / e_sea;

            float slope_damp = 0.28 * (1.0 - 0.72 * grazing_t);
            vec3 sea_N = normalize(vec3(-hx * slope_damp, 1.0, -hz * slope_damp));
            vec3 V_sea = safe_normalize(vec3(V.x, min(V.y, -0.002), V.z), vec3(-1.0, -0.02, 0.0));
            vec3 sea_R = reflect(V_sea, sea_N);
            sea_R.y = abs(sea_R.y);
            float sea_ndv = max(dot(-V_sea, sea_N), 0.01);
            float sea_F = 0.02 + 0.98 * pow(clamp(1.0 - sea_ndv, 0.0, 1.0), 5.0);

            // Desaturated dark photographic slate at Midnight; deep Mediterranean teal-navy by day
            vec3 sea_deep = mix(vec3(0.004, 0.008, 0.015), vec3(0.014, 0.056, 0.094), clamp(sun_int * 0.45, 0.0, 1.0));

            // Evaluate the exact same atmospheric sky + solar/lunar Mie scatter gradient along sea_R
            float sea_elev = clamp(sea_R.y, 0.0, 1.0);
            vec3 sea_zenith = mix(
                zenith_base,
                min(zenith_base, vec3(0.055, 0.115, 0.285)),
                low_sun * (1.0 - night_mode) * smoothstep(0.15, 0.65, sea_elev) * 0.65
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

            float broad_rough = max(sea_rough, 0.34);
            if (sun_int > 0.001) {
                vec3 H_s = safe_normalize(sun_dir - V_sea, vec3(0.0, 1.0, 0.0));
                float ndh_s = max(dot(sea_N, H_s), 0.0);
                float glint_s = (min(D_GGX(ndh_s, sea_rough) * 0.055, 4.2) + D_GGX(ndh_s, broad_rough) * 0.045) * sea_F;
                sea_col += sun_col * (glint_s * clamp(sun_int, 0.0, 2.2) * smoothstep(-0.02, 0.04, sun_dir.y));
            }
            if (moon_int > 0.01) {
                vec3 H_m = safe_normalize(moon_dir - V_sea, vec3(0.0, 1.0, 0.0));
                float ndh_m = max(dot(sea_N, H_m), 0.0);
                float glint_m = (min(D_GGX(ndh_m, max(sea_rough, 0.075)) * 0.042, 2.6) + D_GGX(ndh_m, broad_rough) * 0.030) * sea_F;
                vec3 silver_moon = mix(moon_col, vec3(0.88, 0.92, 0.98), 0.45);
                sea_col += silver_moon * (glint_m * moon_int * smoothstep(-0.02, 0.04, moon_dir.y));
            }

            // Seamless exponential horizon mist dissolved into exact sky_at_horizon (zero ruler seam!)
            float dist_haze = pow(smoothstep(-0.12, 0.0, V.y), 1.65) * 0.36;
            float horiz_mist = exp(-max(-V.y, 0.0) * 85.0);
            sea_col = mix(sea_col, sky_at_horizon, clamp(max(horiz_mist, dist_haze), 0.0, 1.0));
            sky = mix(sky, sea_col, sea_mask);
        }

        // 6b. Seamless 360-deg coastal mountain ridges with open West bay so the ocean gleams through the arches
        float bay_dip = 1.0 - 0.58 * exp(-pow(v_xz.y * 2.8, 2.0)) * (1.0 - smoothstep(-0.85, -0.2, v_xz.x));
        float n_far = fbm4(v_xz * 3.1 + vec2(2.3, 1.1));
        float h_far = (0.004 + 0.042 * pow(n_far, 1.25)) * mix(0.45, 1.0, bay_dip);
        float m_far = 1.0 - smoothstep(h_far - 0.0016, h_far + 0.0014, V.y);
        if (m_far > 0.001) {
            float ridge_slope = clamp((fbm4(v_xz * 3.1 + vec2(2.38, 1.14)) - n_far) * 6.0, -1.0, 1.0);
            vec3 far_base = mix(ground_col * 0.65, vec3(0.055, 0.075, 0.125) * max(ubo.atmo_sky_params.w, 0.2), 0.55);
            far_base += dom_col * (max(ridge_slope * dot(v_xz, s_xz), 0.0) * dom_int * 0.08);
            vec3 far_col = mix(far_base, horizon_haze, 0.74);
            float above_sea = smoothstep(-0.003, 0.002, V.y);
            sky = mix(sky, far_col, m_far * above_sea);
        }

        float n_near = fbm4(v_xz * 5.4 + vec2(-4.1, 3.7));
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

    // 7. Seamless localized lantern air-scattering halos against night sky (skip inside cubemap capture)
    if ((pc_flags & 32u) == 0u) {
        sky += eval_point_air_scatter(ubo.eye_and_flags.xyz, V, 100.0, sun_int);
    }

    out_color = vec4(max(sky, vec3(0.0)), 1.0);
}
