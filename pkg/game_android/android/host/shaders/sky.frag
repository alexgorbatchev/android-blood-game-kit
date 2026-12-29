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
} ubo;

layout(location = 0) in vec2 v_ndc;
layout(location = 1) flat in uint v_flags;

layout(location = 0) out vec4 out_color;

vec3 linear_to_srgb(vec3 l) {
    vec3 c = max(l, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

vec3 aces_tonemap(vec3 x) {
    vec3 v = max(x, vec3(0.0));
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0);
}

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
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

float fbm4(vec2 p) {
    float v = 0.0;
    float amp = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.04 + vec2(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

vec3 eval_stars(vec3 V, float star_vis, float time) {
    if (star_vis <= 0.005 || V.y <= 0.02) return vec3(0.0);
    vec3 acc = vec3(0.0);
    // Layer 1: brighter sparse stars
    {
        vec3 p = V * 115.0;
        vec3 cell = floor(p);
        vec3 f = fract(p) - 0.5;
        vec3 rnd = hash33(cell);
        if (rnd.x > 0.962) {
            vec3 off = (rnd - 0.5) * 0.65;
            float d = length(f - off);
            float core = smoothstep(0.14, 0.0, d);
            float twinkle = 0.72 + 0.28 * sin(time * 1.7 + rnd.y * 62.8318);
            vec3 tint = mix(vec3(0.75, 0.85, 1.0), vec3(1.0, 0.92, 0.78), rnd.z);
            acc += tint * (core * core * twinkle * 2.2);
        }
    }
    // Layer 2: fainter dense stars
    {
        vec3 p = V * 230.0 + vec3(41.3, 19.7, 73.1);
        vec3 cell = floor(p);
        vec3 f = fract(p) - 0.5;
        vec3 rnd = hash33(cell);
        if (rnd.x > 0.945) {
            vec3 off = (rnd - 0.5) * 0.68;
            float d = length(f - off);
            float core = smoothstep(0.13, 0.0, d);
            float twinkle = 0.78 + 0.22 * sin(time * 2.3 + rnd.y * 62.8318);
            vec3 tint = mix(vec3(0.78, 0.86, 1.0), vec3(1.0, 0.96, 0.88), rnd.z);
            acc += tint * (core * core * twinkle * 0.95);
        }
    }
    float horiz_mask = smoothstep(0.02, 0.22, V.y);
    return acc * (star_vis * horiz_mask);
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
    float sun_cos = ubo.atmo_sun_col_size.w;

    vec3 moon_dir = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_dir);
    float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0);
    vec3 moon_col = ubo.atmo_moon_col_stars.rgb;
    float star_vis = clamp(ubo.atmo_moon_col_stars.w, 0.0, 1.0);

    vec3 sky_zenith = ubo.atmo_sky_zenith_fog.rgb;
    vec3 sky_horizon = ubo.atmo_sky_horiz_exp.rgb;
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05);
    vec3 ground_col = ubo.atmo_gnd_amb_bloom.rgb;
    float bloom = max(ubo.atmo_gnd_amb_bloom.w, 0.0);

    float cloud_cov = clamp(ubo.atmo_sky_params.y, 0.0, 1.0);
    float cloud_time = ubo.atmo_sky_params.z;

    // 1. Rayleigh vertical sky gradient + smooth ground hemisphere
    float elev = max(V.y, 0.0);
    vec3 sky = mix(sky_zenith, sky_horizon, pow(1.0 - elev, 3.2));
    float low_sun = clamp(1.0 - abs(sun_dir.y) * 2.5, 0.0, 1.0);
    sky += sun_col * pow(1.0 - elev, 7.0) * low_sun * clamp(sun_int * 0.4, 0.0, 1.0) * 0.35;
    if (V.y < 0.0) {
        sky = mix(sky_horizon, ground_col, smoothstep(0.0, -0.22, V.y));
    }

    // 2. Night starfield (behind clouds)
    vec3 stars = eval_stars(V, star_vis, cloud_time);

    // 3. Mie forward scattering solar glow & crisp solar disc
    vec3 celestial = vec3(0.0);
    if (sun_int > 0.001) {
        float sdot = dot(V, sun_dir);
        float sdot_pos = max(sdot, 0.0);
        float above = smoothstep(-0.04, 0.03, V.y);
        float mie_broad = pow(sdot_pos, 8.0) * 0.28 * sun_int;
        float mie_tight = pow(sdot_pos, 64.0) * 0.85 * sun_int;
        float sun_disc = smoothstep(sun_cos - 0.0008, sun_cos + 0.0003, sdot);
        sky += sun_col * (mie_broad + mie_tight) * above;
        celestial += sun_col * (sun_disc * (5.5 + bloom * 4.0) * sun_int) * above;
    }

    // 4. Moon disc with craters/limb shading & lunar halo
    if (moon_int > 0.01) {
        float mdot = dot(V, moon_dir);
        float mdot_pos = max(mdot, 0.0);
        float above_m = smoothstep(-0.03, 0.03, V.y);
        float lunar_halo = (pow(mdot_pos, 12.0) * 0.22 + pow(mdot_pos, 96.0) * 0.55) * moon_int;
        sky += moon_col * lunar_halo * 1.4 * above_m;

        float moon_cos = 0.9988;
        float disc = smoothstep(moon_cos - 0.0006, moon_cos + 0.0003, mdot);
        if (disc > 0.001) {
            vec3 ref_up = abs(moon_dir.y) < 0.95 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            vec3 m_right = normalize(cross(ref_up, moon_dir));
            vec3 m_up = cross(moon_dir, m_right);
            float m_sin = sqrt(max(1.0 - moon_cos * moon_cos, 1e-5));
            vec2 m_uv = vec2(dot(V, m_right), dot(V, m_up)) / m_sin;
            float r2 = dot(m_uv, m_uv);
            float limb = sqrt(max(1.0 - r2 * 0.82, 0.18));
            float mare = fbm4(m_uv * 2.8 + vec2(3.1, 1.7));
            float shade = limb * mix(0.66, 1.08, smoothstep(0.32, 0.72, mare));
            celestial += moon_col * (disc * shade * (2.0 + moon_int * 2.2)) * above_m;
            // Occlude stars behind moon disc
            stars *= (1.0 - disc);
        }
    }

    // 5. Procedural sun/moon-lit layered clouds on curved dome
    float cloud_alpha = 0.0;
    vec3 cloud_col = vec3(0.0);
    if (cloud_cov > 0.01 && V.y > 0.01) {
        float t = 1.0 / (max(V.y, 0.05) + 0.14);
        vec2 dome_uv = V.xz * t * 0.42 + vec2(cloud_time * 0.015, cloud_time * 0.006);
        float n1 = fbm4(dome_uv);
        float n2 = fbm4(dome_uv * 1.9 + vec2(n1 * 0.45, -cloud_time * 0.009));
        float shape = n1 * 0.72 + n2 * 0.28;

        float thresh = mix(0.76, 0.26, cloud_cov);
        float density = smoothstep(thresh, thresh + 0.30, shape);
        float horiz_fade = smoothstep(0.01, 0.22, V.y);
        cloud_alpha = clamp(density * horiz_fade * 0.90, 0.0, 0.94);

        if (cloud_alpha > 0.002) {
            vec3 dom_dir = (sun_int >= moon_int) ? sun_dir : moon_dir;
            vec3 dom_col = (sun_int >= moon_int) ? sun_col : moon_col;
            float dom_int = max(sun_int, moon_int);

            float dom_xz_len = length(dom_dir.xz);
            vec2 dom_xz = (dom_xz_len > 1e-4) ? (dom_dir.xz / dom_xz_len) : vec2(1.0, 0.0);
            vec2 step_uv = dome_uv + dom_xz * 0.12;
            float n_toward = fbm4(step_uv);
            float lit_edge = clamp((shape - n_toward) * 2.4 + 0.55, 0.0, 1.0);

            float silver = pow(max(dot(V, dom_dir), 0.0), 6.0) * (0.65 + 0.35 * (1.0 - density));
            vec3 amb_cloud = mix(sky_zenith * 0.45 + ground_col * 0.35, sky_horizon * 0.85, 0.55);
            vec3 direct_cloud = dom_col * (dom_int * (0.38 * lit_edge + 0.55 * silver));
            // Warm sunset underside tint
            vec3 sunset_under = sun_col * (low_sun * clamp(sun_int * 0.45, 0.0, 1.0) * (1.0 - lit_edge) * 0.35);
            cloud_col = amb_cloud + direct_cloud + sunset_under;
            // Fade cloud color softly toward horizon haze at low angles
            cloud_col = mix(sky_horizon, cloud_col, smoothstep(0.01, 0.18, V.y));
        }
    }

    sky += stars * (1.0 - cloud_alpha);
    sky += celestial * (1.0 - cloud_alpha * 0.85);
    sky = mix(sky, cloud_col, cloud_alpha);

    vec3 out_rgb = aces_tonemap(sky * exposure);
    if ((v_flags & 4u) != 0u) {
        out_rgb = linear_to_srgb(out_rgb);
    }
    out_color = vec4(out_rgb, 1.0);
}
