// Helpers shared by the scene, water and shore fragment shaders. The including file declares `ubo`,
// `u_shadow_map`, `v_flags`, PI and GOLDEN_ANGLE.

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l = length(v);
    return (l > 1e-5) ? (v / l) : fb;
}

vec2 oct_wrap(vec2 v) {
    return (1.0 - abs(v.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(v, vec2(0.0)));
}

vec2 oct_encode(vec3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
    if (n.z < 0.0) {
        n.xy = oct_wrap(n.xy);
    }
    return n.xy;
}

float ign_noise(vec2 xy) {
    return fract(52.9829189 * fract(dot(xy, vec2(0.06711056, 0.00583715))));
}

// Set while the GPU cannot keep up: fewer samples, a slightly plainer picture.
bool simple_shading() {
    return (floatBitsToUint(ubo.eye_and_flags.w) & 256u) != 0u;
}

const vec2 kVogel8[8] = vec2[8](
    vec2(+0.250000, +0.000000), vec2(-0.319290, +0.292496), vec2(+0.048872, -0.556877), vec2(+0.402444, +0.524918),
    vec2(-0.738535, -0.130636), vec2(+0.699605, -0.445031), vec2(-0.234004, +0.870484), vec2(-0.446271, -0.859268)
);

const vec2 kVogel16[16] = vec2[16](
    vec2(+0.125000, +0.125000), vec2(-0.305893, -0.013397), vec2(+0.302874, -0.254002), vec2(-0.061236, +0.463681),
    vec2(-0.303949, -0.434586), vec2(+0.572318, +0.127287), vec2(-0.552244, +0.318240), vec2(+0.206498, -0.652770),
    vec2(+0.307317, +0.660913), vec2(-0.711537, -0.295745), vec2(+0.761613, -0.276036), vec2(-0.392587, +0.751416),
    vec2(-0.227377, -0.854137), vec2(+0.773834, +0.494905), vec2(-0.937821, +0.163529), vec2(+0.600760, -0.779639)
);

// Pass 1: Contact-Hardening PCSS Directional Shadow (exact Metal v9 parity)
// 8-tap rotated Vogel-disk blocker search -> penumbra [0.70..4.4] texels -> 16-tap Vogel-disk PCF
float sample_shadow_pcss(vec4 lc, float ndl) {
    if ((v_flags & 8u) == 0u) return 1.0;
    vec3 proj = lc.xyz / max(lc.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = 0.00055 + 0.0011 * (1.0 - ndl);
    float receiver_z = proj.z - bias;
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float angle = ign_noise(gl_FragCoord.xy) * (2.0 * PI);
    float ca = cos(angle);
    float sa = sin(angle);

    if (simple_shading()) {
        // Four samples on a ring that turns from pixel to pixel, always equally soft.
        float lit = 0.0;
        vec2 arm = vec2(ca, sa) * 1.4;
        for (int i = 0; i < 4; i++) {
            lit += (receiver_z <= texture(u_shadow_map, uv + arm * texel).r) ? 0.25 : 0.0;
            arm = vec2(-arm.y, arm.x);
        }
        vec2 rim = min(uv, 1.0 - uv);
        return mix(1.0, lit, smoothstep(0.0, 0.03, min(rim.x, rim.y)));
    }

    float blocker_sum = 0.0;
    float blocker_cnt = 0.0;
    vec2 search_rad = texel * 5.5;
    mat2 rot_s = mat2(ca * search_rad.x, sa * search_rad.y, -sa * search_rad.x, ca * search_rad.y);
    for (int i = 0; i < 8; i++) {
        float d = texture(u_shadow_map, uv + rot_s * kVogel8[i]).r;
        if (d < receiver_z) {
            blocker_sum += d;
            blocker_cnt += 1.0;
        }
    }
    if (blocker_cnt < 0.5) {
        return 1.0;
    }

    float avg_blocker = blocker_sum / blocker_cnt;
    float penumbra = clamp(((receiver_z - avg_blocker) / max(avg_blocker, 0.06)) * 18.0, 0.70, 4.4);
    vec2 filter_rad = texel * penumbra;
    mat2 rot_f = mat2(ca * filter_rad.x, sa * filter_rad.y, -sa * filter_rad.x, ca * filter_rad.y);

    float vis = 0.0;
    for (int i = 0; i < 16; i++) {
        float d = texture(u_shadow_map, uv + rot_f * kVogel16[i]).r;
        vis += (receiver_z <= d) ? 1.0 : 0.0;
    }
    float shadow = vis * (1.0 / 16.0);
    vec2 edge = min(uv, 1.0 - uv);
    float edge_fade = smoothstep(0.0, 0.03, min(edge.x, edge.y));
    return mix(1.0, shadow, edge_fade);
}

vec3 eval_analytic_sky_refl(vec3 R, float roughness, vec3 sun_L, float sun_int, vec3 moon_L, float moon_int) {
    float elev = max(R.y, 0.0);
    float low_sun = clamp(1.0 - max(sun_L.y, 0.0) * 2.4, 0.0, 1.0);
    float night_mode = 1.0 - smoothstep(0.02, 0.25, sun_int);
    float night_moon = night_mode * clamp(moon_int * 2.0, 0.0, 1.0);
    vec3 zenith_base = ubo.atmo_sky_zenith_fog.rgb * mix(vec3(1.0), vec3(0.46, 0.54, 0.88), night_moon);
    vec3 horizon = ubo.atmo_sky_horiz_exp.rgb * mix(vec3(1.0), vec3(0.50, 0.58, 0.86), night_moon);
    vec3 zenith = mix(
        zenith_base,
        min(zenith_base, vec3(0.055, 0.115, 0.285)),
        low_sun * (1.0 - night_mode) * smoothstep(0.15, 0.65, elev) * 0.65
    );
    float gh_factor = low_sun * (1.0 - night_mode) * smoothstep(0.2, 0.6, sun_int);
    float anti_solar = clamp(-dot(R, sun_L) * 0.5 + 0.5, 0.0, 1.0);
    zenith = mix(zenith, horizon * 0.78, 0.38 * gh_factor * anti_solar);
    vec3 ground = ubo.atmo_gnd_amb_bloom.rgb;

    vec3 sharp_sky = mix(zenith, horizon, pow(1.0 - elev, mix(3.4, 4.6, low_sun)));
    if (sun_int > 0.001) {
        sharp_sky += ubo.atmo_sun_col_size.rgb * pow(1.0 - elev, 9.5) * low_sun * clamp(sun_int * 0.42, 0.0, 1.15) * 0.45;
    }
    if (R.y < 0.0) {
        sharp_sky = mix(horizon, ground, smoothstep(0.0, 0.22, -R.y));
    }
    vec3 rough_sky = mix(ground, mix(horizon, zenith, 0.45), R.y * 0.5 + 0.5);
    vec3 env = mix(sharp_sky, rough_sky, roughness * roughness);

    float gloss = 1.0 - roughness;
    float sun_pow = mix(4.0, 180.0, gloss * gloss);
    float sun_above = smoothstep(-0.04, 0.04, R.y);
    if (sun_int > 0.001) {
        float sdot = max(dot(R, sun_L), 0.0);
        env += ubo.atmo_sun_col_size.rgb * (pow(sdot, sun_pow) * (0.25 + 1.8 * gloss * gloss) * sun_int) * sun_above;
    }
    if (moon_int > 0.01) {
        float mdot = max(dot(R, moon_L), 0.0);
        env += ubo.atmo_moon_col_stars.rgb * (pow(mdot, sun_pow * 0.5) * (0.2 + 0.8 * gloss) * moon_int) * sun_above;
    }
    return env;
}
