// Stylised water: open surface, breaking surf and the film that runs up the sand.
//
// Ported from Cozywater (MIT, Copyright (c) 2026 Ohad Barzilay (Civax)); see
// LICENSES/cozywater.txt. The per-frame values come from game_water.Water.params.
//
// This file is the only source for both backends. Vulkan includes it as GLSL. For Metal,
// scripts/compile-shaders.sh copies it into scene3d_water_msl.h, where these functions become
// methods of a struct that holds the uniforms and textures. Keep to the shared subset: vecN, matN
// from scalars, OUT() for output parameters, and the macros WP, FRAME, DETAIL_*, MAP_TEX and
// FIELD_TEX for every resource.

#define SURF_S0 1.0
#define SURF_BREAK 0.42
#define SURF_DRAIN 1.3
#define RIPPLE_GAIN 0.32
#define LACE_WIDE 1.9
#define LACE_FINE 0.83

float w_sat(float v) { return clamp(v, 0.0, 1.0); }

vec3 w_unit(vec3 v, vec3 fallback) {
    float l = length(v);
    return l > 1e-5 ? v / l : fallback;
}

// --- Inputs ---

// x: height of the bed above still water (m), y: distance to the waterline (m, positive at sea),
// zw: current (m/s).
vec4 w_map(vec2 p) {
    vec4 open_sea = vec4(-WP(1).w, 1000.0, 0.0, 0.0);
    if (WP(12).x < 0.5) return open_sea;
    vec2 uv = (p - WP(10).xy) * WP(10).zw;
    vec4 m = MAP_TEX(clamp(uv, vec2(0.002), vec2(0.998)));
    if (WP(12).w > 0.5) return m;
    vec2 e = min(uv, 1.0 - uv);
    float inside = smoothstep(0.0, 0.08, min(e.x, e.y));
    m.y = mix(60.0, m.y, inside);
    m.x = mix(open_sea.x, m.x, inside);
    m.z *= inside;
    m.w *= inside;
    return m;
}

// x: height (m), y: foam cover, zw: slope of the height.
vec4 w_field(vec2 p) {
    if (WP(12).y < 0.5) return vec4(0.0);
    vec2 uv = (p - WP(11).xy) * WP(11).zw;
    vec2 e = min(uv, 1.0 - uv);
    float inside = smoothstep(0.0, 0.05, min(e.x, e.y));
    if (inside <= 0.0) return vec4(0.0);
    return FIELD_TEX(uv) * inside;
}

// --- Waves ---

// Sums the waves in slots first..first+count-1. A wave shorter than a few samples fades out.
float w_wave_sum(vec2 p, int first, int count, float amp, float spacing, OUT(vec2) slope) {
    float h = 0.0;
    slope = vec2(0.0);
    if (amp <= 0.0) return 0.0;
    for (int i = first; i < first + count; i++) {
        vec4 w = WP(i);
        float len = 6.2831853 / max(length(w.xy), 1e-4);
        float a = w.z * amp * (1.0 - smoothstep(len * 0.18, len * 0.45, spacing));
        float th = dot(w.xy, p) + w.w;
        h += a * sin(th);
        slope += w.xy * (a * cos(th));
    }
    return h;
}

float w_wind_shelter(float depth) {
    return smoothstep(0.05, 0.5, depth) * mix(1.0, smoothstep(0.2, 3.0, depth), 0.5 * WP(5).x);
}

// x: arrival clock at the waterline (cycles), y: phase of the wave groups, z: patch noise.
vec3 w_surf_clock(vec2 p) {
    float patch_n = sin(dot(p, vec2(0.213, -0.161)) + 0.7 * sin(dot(p, vec2(0.155, 0.31))));
    float along = 0.4 * (dot(p, vec2(0.037, 0.053)) + 0.12 * patch_n);
    float set_phase = dot(p, vec2(0.29, 0.19)) + patch_n;
    float cycles = WP(7).x;
    return vec3(cycles + along * WP(7).z + 0.2 * WP(7).w * sin(WP(7).y * cycles + set_phase),
                set_phase, patch_n);
}

float w_bore_energy(float n, vec3 c) {
    float group = 0.8 + 0.27 * sin(WP(7).y * n + c.y - 1.1) + 0.08 * c.z;
    float single = 0.8 + 0.4 * fract(n * 0.618034);
    return 1.0 + WP(7).w * (group * single - 1.0);
}

// Travelling crests. x: height (m), y: slope towards the sea, z: whitewater, w: nearness.
vec4 w_surf(vec2 p, float sd, float depth) {
    float height = WP(8).x;
    float shoal = 1.0 - smoothstep(0.0, WP(8).y, sd);
    if (height <= 0.0 || shoal <= 0.0 || depth <= 0.0) return vec4(0.0);
    vec3 c = w_surf_clock(p);
    float crowd = WP(8).w;
    float root = sqrt(max(0.0, sd) + SURF_S0);
    float psi = c.x + crowd * (root - sqrt(SURF_S0));
    float n = floor(psi);
    float g = psi - n;
    float a = w_bore_energy(n, c);
    float b = w_bore_energy(n + 1.0, c);
    float local = a + (b - a) * g;
    float raw = height * shoal * local * 0.7;
    float cap = SURF_BREAK * depth;
    float breaking = smoothstep(0.4, 0.9, raw / max(cap, 1e-5));
    float scale = min(1.0, cap / max(1e-5, raw));
    float front = 0.5 - 0.36 * breaking;
    float profile;
    float rise;
    if (g < 1.0 - front) {
        float u = 1.0 - g / (1.0 - front);
        profile = a * u * u * (3.0 - 2.0 * u);
        rise = -6.0 * a * u * (1.0 - u) / (1.0 - front);
    } else {
        float u = (g - 1.0 + front) / front;
        profile = b * u * u * (3.0 - 2.0 * u);
        rise = 6.0 * b * u * (1.0 - u) / front;
    }
    float amp = height * shoal * scale;
    float tail = max(0.0, 1.0 - g / 0.6);
    float foam = breaking * min(1.0, 0.75 * (smoothstep(1.0 - front * 0.7, 1.0, g) * b + tail * tail * a));
    return vec4(amp * (profile - 0.5 * local), amp * rise * crowd / (2.0 * root), foam, shoal * local);
}

// Run-up of a bore that reached the waterline `age` cycles ago.
// x: front (m inland), y: furthest point so far, z: age at the turn.
vec3 w_bore_front(float age, float energy, float run) {
    float reach = run * energy;
    float peak = 2.0 * reach * WP(8).w / (2.0 * sqrt(SURF_S0));
    if (reach <= 0.0 || age < 0.0) return vec3(0.0, 0.0, peak);
    if (age < peak) {
        float u = 1.0 - age / peak;
        float f = reach * (1.0 - u * u);
        return vec3(f, f, peak);
    }
    float u = (age - peak) / (SURF_DRAIN * peak);
    return vec3(u < 1.0 ? reach * (1.0 - u * u) : 0.0, reach, peak);
}

float w_bore_foam(float age, float peak) {
    float p = max(peak, 1e-4);
    return smoothstep(0.0, 0.3 * p, age) * (1.0 - 0.55 * min(1.0, age / p))
         * (1.0 - w_sat((age - p) / (SURF_DRAIN * p)));
}

// Everything that moves the surface, for the vertex stage.
float w_height(vec2 p, float spacing) {
    vec4 m = w_map(p);
    float depth = -m.x;
    vec2 unused;
    float h = w_wave_sum(p, 16, 6, w_wind_shelter(depth), spacing, unused);
    h += w_wave_sum(p, 22, 4, smoothstep(WP(6).x, WP(6).y, depth), spacing, unused);
    h += w_surf(p, m.y, depth).x;
    return h + w_field(p).x;
}

// --- Ripples and foam ---

// One layer of ripples. It runs downwind, is carried by the current, and re-forms every `period`
// seconds by crossfading two phases, so a current never stretches it.
vec2 w_ripple_layer(vec2 p, vec2 flow, vec2 vel, float scale, float period, float salt, vec2 dx, vec2 dy) {
    float c0 = WP(6).w / period + salt;
    float c1 = c0 + 0.5;
    float p0 = fract(c0);
    float p1 = fract(c1);
    vec2 j0 = fract(floor(c0) * vec2(0.618, 0.414) + salt);
    vec2 j1 = fract(floor(c1) * vec2(0.618, 0.414) + salt + 0.5);
    vec2 base = p - vel * WP(6).w;
    vec2 gx = dx / scale;
    vec2 gy = dy / scale;
    vec2 a0 = DETAIL_GRAD((base - flow * (p0 * period)) / scale + j0, gx, gy).xy;
    vec2 a1 = DETAIL_GRAD((base - flow * (p1 * period)) / scale + j1, gx, gy).xy;
    float w = abs(1.0 - 2.0 * p0);
    return mix(a0, a1, w) * inversesqrt(w * w + (1.0 - w) * (1.0 - w));
}

vec2 w_turn(vec2 v) { return vec2(0.8 * v.x - 0.6 * v.y, 0.6 * v.x + 0.8 * v.y); }
vec2 w_unturn(vec2 v) { return vec2(0.8 * v.x + 0.6 * v.y, -0.6 * v.x + 0.8 * v.y); }

vec2 w_ripples(vec2 p, vec2 flow, vec2 dx, vec2 dy) {
    vec2 wind = WP(3).xy;
    float scale = WP(4).x;
    float drift = sqrt(scale);
    vec2 a = w_ripple_layer(p, flow, wind * 0.74 * drift, scale * 2.4, 2.4, 0.0, dx, dy);
    vec2 b = w_ripple_layer(w_turn(p), w_turn(flow), w_turn(wind) * 0.4 * drift, scale * 0.7, 1.3, 0.37,
                            w_turn(dx), w_turn(dy));
    return a + 0.65 * w_unturn(b);
}

// Foam that covers the share d of the surface. x: opacity, y: shade.
vec2 w_lace(vec2 at, vec2 dx, vec2 dy, float d, vec2 sun) {
    float strands = DETAIL_GRAD(at / LACE_WIDE, dx / LACE_WIDE, dy / LACE_WIDE).w;
    float web = DETAIL_GRAD(w_turn(at) / LACE_FINE, w_turn(dx) / LACE_FINE, w_turn(dy) / LACE_FINE).w;
    float h = (strands * 0.6 + web * 0.4 - 0.5) * 1.3 + 0.24 + 0.67 * d - 0.5;
    float blur = smoothstep(0.02, 0.35, max(length(dx), length(dy)));
    float body = smoothstep(mix(-0.05, -0.4, blur), mix(0.28, 0.62, blur), h);
    float rise = strands - DETAIL_GRAD((at + sun * 0.018) / LACE_WIDE, dx / LACE_WIDE, dy / LACE_WIDE).w;
    return vec2(body * 0.95 * smoothstep(0.0, 0.75, d),
                0.84 + 0.16 * body + clamp(rise * 0.5, -0.14, 0.14) * (1.0 - blur));
}

// Light converging on the bed: two drifting copies of the lace pattern, kept where both are bright.
float w_caustics(vec2 p, vec2 dx, vec2 dy) {
    float t = WP(6).w;
    float a = DETAIL_GRAD(p / 2.6 + vec2(0.021, 0.013) * t, dx / 2.6, dy / 2.6).w;
    float b = DETAIL_GRAD(w_turn(p) / 2.1 - vec2(0.017, 0.024) * t, dx / 2.1, dy / 2.1).w;
    float c = smoothstep(0.42, 0.98, min(a, b));
    return c * c;
}

// --- Light ---

// Direction and radiance of whichever of the sun and the moon lights the scene.
vec3 w_key_dir(OUT(vec3) radiance) {
    vec3 sun = w_unit(FRAME(atmo_sun_dir_int).xyz, vec3(0.46, 0.82, 0.34));
    vec3 moon = w_unit(FRAME(atmo_moon_dir_int).xyz, vec3(-0.46, 0.82, -0.34));
    vec3 sun_rad = FRAME(atmo_sun_col_size).rgb * max(FRAME(atmo_sun_dir_int).w, 0.0);
    vec3 moon_rad = FRAME(atmo_moon_col_stars).rgb * max(FRAME(atmo_moon_dir_int).w, 0.0);
    if (FRAME(atmo_sun_dir_int).w >= FRAME(atmo_moon_dir_int).w) {
        radiance = sun_rad;
        return sun;
    }
    radiance = moon_rad;
    return moon;
}

vec3 w_sky_fill() {
    return mix(FRAME(atmo_sky_horiz_exp).rgb, FRAME(atmo_sky_zenith_fog).rgb, 0.45)
         * (0.95 * max(FRAME(atmo_sky_params).w, 0.0));
}

// The part of the sky reflection that the sun itself adds. Seen from above, a smooth wave would show
// it as a white blot.
vec3 w_sun_image(vec3 R, float rough) {
    vec3 sun = w_unit(FRAME(atmo_sun_dir_int).xyz, vec3(0.46, 0.82, 0.34));
    float gloss = (1.0 - rough) * (1.0 - rough);
    return FRAME(atmo_sun_col_size).rgb * (pow(max(dot(R, sun), 0.0), mix(4.0, 180.0, gloss))
        * (0.25 + 1.8 * gloss) * max(FRAME(atmo_sun_dir_int).w, 0.0));
}

// Light that the water scatters back. A coloured light loses most of its tint on the way through,
// or a sunset would turn blue water green.
vec3 w_body_light(vec3 key, float sun_y, float open) {
    vec3 light = w_sky_fill() + key * (0.32 * max(sun_y, 0.0) * open);
    return mix(light, vec3(dot(light, vec3(0.2126, 0.7152, 0.0722))), 0.9);
}

vec3 w_fog(vec3 color, vec3 view_dir, float dist, float y) {
    float density = max(FRAME(atmo_sky_zenith_fog).w, 0.0);
    float f = clamp(1.0 - exp(-max(dist - 4.5, 0.0) * density * 0.55 * exp(-max(y, 0.0) * 0.14)), 0.0, 0.72);
    vec3 fog = mix(FRAME(atmo_sky_horiz_exp).rgb, FRAME(atmo_sky_zenith_fog).rgb,
                   clamp(0.32 + max(view_dir.y, 0.0) * 0.45, 0.0, 0.65));
    vec3 rad;
    vec3 L = w_key_dir(rad);
    fog += rad * (pow(max(dot(view_dir, L), 0.0), 5.0) * 0.22);
    return mix(color, fog, f);
}

// Diffuse light from the point lights at p.
vec3 w_lamp_diffuse(vec3 p, vec3 N) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec4 pr = FRAME(point_pos_radius)[i];
        vec4 ci = FRAME(point_col_int)[i];
        if (pr.w <= 0.2 || ci.w <= 0.05) continue;
        vec3 to_l = pr.xyz - p;
        float d = length(to_l);
        if (d >= pr.w) continue;
        float r = d / pr.w;
        float win = max(1.0 - r * r * r * r, 0.0);
        sum += ci.rgb * (ci.w * 1.4 * win * win / (d * d + 0.28) * max(dot(N, to_l / max(d, 1e-4)), 0.0));
    }
    return sum;
}

// Streaks under the point lights: narrow across the view, long towards the viewer.
vec3 w_lamp_streaks(vec3 p, vec3 V, vec3 R, vec2 ripple, float rough) {
    vec3 sum = vec3(0.0);
    vec2 across = w_unit(vec3(-V.z, 0.0, V.x), vec3(1.0, 0.0, 0.0)).xz;
    float grain = dot(ripple, normalize(V.xz + vec2(1e-5)));
    float facet = mix(1.0, 0.09 + 1.55 * smoothstep(-0.1, 0.17, grain), rough);
    for (int i = 0; i < 4; i++) {
        vec4 pr = FRAME(point_pos_radius)[i];
        vec4 ci = FRAME(point_col_int)[i];
        if (pr.w <= 0.2 || ci.w <= 0.05) continue;
        vec3 ray = pr.xyz - p;
        float d2 = max(0.001, dot(ray, ray));
        vec3 dir = ray * inversesqrt(d2);
        vec3 err = dir - mix(R, vec3(-V.x, V.y, -V.z), 0.59 * rough);
        float spread = mix(0.025, 0.18, rough);
        float off = dot(dir.xz, across);
        float w = facet * exp(-off * off * mix(320.0, 935.0, rough)
                              - dot(err.xz, err.xz) * mix(670.0, 195.0, rough)
                              - err.y * err.y / (spread * spread));
        sum += ci.rgb * (ci.w * 0.9 * w * 18.0 / (8.0 + d2) * smoothstep(0.0, 0.2, ray.y));
    }
    return sum;
}

// --- Surface ---

// Shades the open water. `color` is premultiplied by its alpha.
void w_surface(vec3 wp, vec2 p, vec3 eye, float shadow, OUT(vec4) color, OUT(vec3) out_n, OUT(vec2) rough_refl) {
    vec2 dx = DFDX(p);
    vec2 dy = DFDY(p);
    float fp = max(length(dx), length(dy));
    vec3 to_eye = eye - wp;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-4);
    vec3 key;
    vec3 L = w_key_dir(key);
    key *= smoothstep(-0.02, 0.06, L.y);

    vec4 m = w_map(p);
    float depth = max(-m.x, 0.0);
    float sd = m.y;
    vec2 flow = m.zw;

    // Slope: swell, wind waves, surf, wakes and ripples.
    float shelter = mix(1.0, smoothstep(0.2, 3.0, depth), WP(5).x);
    vec2 swell_slope;
    vec2 wind_slope;
    w_wave_sum(p, 22, 4, smoothstep(WP(6).x, WP(6).y, depth), fp, swell_slope);
    w_wave_sum(p, 16, 6, w_wind_shelter(depth), fp, wind_slope);
    vec4 surf = w_surf(p, sd, depth);
    vec2 seaward = vec2(0.0);
    if (surf.w > 0.0) {
        float e = 0.35;
        vec2 grad = vec2(w_map(p + vec2(e, 0.0)).y - w_map(p - vec2(e, 0.0)).y,
                         w_map(p + vec2(0.0, e)).y - w_map(p - vec2(0.0, e)).y);
        seaward = grad / max(length(grad), 1e-3);
    }
    vec4 field = w_field(p);

    // Cat's paws: patches of ripple that the wind lays on glassy water.
    float paw_mask = 1.0;
    float paws = WP(4).y;
    if (paws > -0.12 && paws < 1.0) {
        vec2 wind = w_unit(vec3(WP(3).x, 0.0, WP(3).y), vec3(1.0, 0.0, 0.0)).xz;
        vec2 q = vec2(dot(p, wind) - WP(3).z * WP(6).w * 0.9, dot(p, vec2(-wind.y, wind.x))) / vec2(65.0, 22.0);
        float paw = DETAIL_GRAD(q, dx / 40.0, dy / 40.0).z * 0.6 + DETAIL_GRAD(q * 3.1 + 0.19, dx / 13.0, dy / 13.0).z * 0.4;
        float thr = paws + 0.12 * (1.0 - smoothstep(10.0, 70.0, dist));
        paw_mask = smoothstep(thr - 0.08, thr + 0.26, 0.5 + (paw - 0.5) * 1.7);
    } else if (paws >= 1.0) {
        paw_mask = 0.0;
    }
    float ripple_amt = WP(3).w * paw_mask * shelter;
    vec2 ripple = w_ripples(p, flow, dx, dy);
    vec2 slope = ripple * ((0.025 + ripple_amt) * RIPPLE_GAIN);
    slope += wind_slope + seaward * surf.y + field.zw;
    vec3 swell_n = normalize(vec3(-swell_slope.x, 1.0, -swell_slope.y));
    vec3 N = normalize(vec3(-slope.x - swell_slope.x, 1.0, -slope.y - swell_slope.y));
    // A slope that faces away from the viewer cannot be seen.
    float back = dot(N, V);
    if (back < 0.02) N = normalize(N + V * (0.02 - back));
    float rough = w_sat(ripple_amt + length(field.zw) * 1.2);

    // Reflection of the sky. Screen-space reflections add the scenery afterwards.
    float ndv = max(dot(N, V), 0.0);
    float F = 0.02 + 0.98 * pow(1.0 - min(1.0, ndv + rough * 0.14), 5.0);
    F = mix(F, 1.0, WP(5).y * WP(5).z * (1.0 - 0.75 * paw_mask * step(0.001, WP(3).w)) * (1.0 - 0.6 * rough));
    F = w_sat(F);
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);
    float sky_rough = 0.12 + 0.3 * rough;
    vec3 refl = min(SKY_REFLECTION(R, sky_rough) - w_sun_image(R, sky_rough) * smoothstep(0.2, 0.6, V.y), vec3(2.5));
    refl = max(refl, vec3(0.0));
    if (WP(27).y > 0.0) {
        // Scenery out of reach of the screen-space pass, seen from the middle of the scene.
        vec3 from_probe = wp - vec3(0.0, 2.25, 0.0) + R * WP(27).z;
        refl = mix(refl, min(SCENERY_REFLECTION(from_probe, 2.0 * rough), vec3(4.0)), WP(27).y);
    }

    // Body: the deeper the water, the more of its own colour and the less of the bed.
    float cos_t = sqrt(1.0 - (1.0 - V.y * V.y) / 1.777);
    float path = depth / max(cos_t, 0.05) + depth;
    float absorb = WP(0).w;
    float T = exp(-absorb * path);
    float deep_k = 1.0 - exp(-absorb * depth * 1.4);
    float open = mix(0.55, 1.0, shadow);
    vec3 light = w_body_light(key, L.y, open);
    vec3 shallow = WP(1).rgb;
    vec3 body = mix(shallow, WP(0).rgb, deep_k) * light;
    // Sun through the wave faces that lean towards the viewer.
    vec2 vh = normalize(V.xz + vec2(1e-5));
    float to_sun = max(dot(vh, -normalize(L.xz + vec2(1e-5))), 0.0);
    float face = clamp(dot(N.xz, vh) * 5.0 + 0.15, 0.0, 1.0);
    body += key * shallow * (WP(5).w * (0.02 + 0.10 * to_sun * to_sun) * face * open);

    float facing = dot(field.zw, L.xz * 2.0 - V.xz * 3.2);
    body *= 1.0 + facing / (1.0 + abs(facing) * 1.65);

    // Glitter: a normalised lobe on the rippled normal that widens where ripples go below a pixel.
    vec3 H = normalize(L + V);
    float sh = mix(WP(4).z, 150.0, rough * smoothstep(0.05, 0.6, fp / max(WP(4).x, 1e-3)));
    float spec = min(pow(max(dot(N, H), 0.0), sh) * (sh + 8.0) / 70.0, 3.0);
    // Seen from above, single facets would show as white blots.
    spec *= mix(1.0, 0.03, smoothstep(0.3, 0.7, V.y));
    vec3 glitter = key * (spec * 0.9 * WP(4).w * smoothstep(0.004, 0.05, 0.025 + ripple_amt) * shadow);
    glitter += w_lamp_streaks(wp, V, R, ripple, max(rough, 0.35));

    float a = F + (1.0 - F) * (1.0 - T);
    vec3 c = (1.0 - F) * (1.0 - T) * body + F * refl;

    // Over the shelf the water keeps a pale sheet of its shallow colour.
    float near_bank = 1.0 - smoothstep(4.5, 9.0, sd);
    float sheet = near_bank * smoothstep(0.07, 0.52, V.y) * WP(12).x * WP(2).w;
    float shelf = smoothstep(WP(9).y - 0.7, WP(9).y + 0.55, depth);
    float veil = sheet * (0.16 + 0.25 * shelf) * smoothstep(0.0, 0.12, depth);
    c = mix(c, mix(WP(2).rgb, WP(0).rgb, shelf) * light, veil);
    a = mix(a, 1.0, veil);
    c += shallow * light * (surf.z * 0.15);

    c += glitter;
    a = w_sat(a + dot(glitter, vec3(0.33)));

    // Foam: breaking crests, the waterline, riffles over shallow beds, and what wakes leave.
    float far = 1.0 - smoothstep(60.0, 140.0, dist);
    float lip = 1.0 - smoothstep(0.0, 0.25 + 0.42 * surf.z, sd);
    float speed = length(flow);
    float riffle = smoothstep(0.08, 0.5, speed) * (1.0 - smoothstep(0.45, 1.5, depth));
    float d = max(lip * (0.24 + 0.36 * surf.w), surf.z * 0.95) * WP(9).x;
    d = max(d, surf.z * 0.55);
    d = max(d, riffle * 0.8 * WP(9).z);
    d = max(d, field.y * WP(9).z);
    d *= far * smoothstep(0.0, 0.03, depth);
    if (d > 0.01) {
        float cyc = WP(6).w / 2.2;
        float p0 = fract(cyc);
        float w0 = 1.0 - abs(1.0 - 2.0 * p0);
        vec2 sun_h = normalize(L.xz + vec2(1e-5));
        vec2 torn;
        if (speed > 0.02) {
            vec2 l0 = w_lace(p - flow * (p0 * 2.2) + floor(cyc) * vec2(0.71, 0.37), dx, dy, d, sun_h);
            vec2 l1 = w_lace(p - flow * (fract(p0 + 0.5) * 2.2) + floor(cyc + 0.5) * vec2(0.71, 0.37) + 0.9, dx, dy, d, sun_h);
            torn = mix(l1, l0, w0);
        } else {
            torn = w_lace(p + ripple * 0.02 + WP(3).xy * (WP(6).w * 0.03), dx, dy, d, sun_h);
        }
        vec3 foam = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * open) + w_lamp_diffuse(wp, N)) * torn.y;
        c = mix(c, foam, torn.x);
        a = mix(a, 1.0, torn.x);
    }

    vec3 fogged = w_fog(c / max(a, 1e-3), -V, dist, 0.0);
    float edge = 1.0 - smoothstep(WP(15).x, WP(15).y, dist);
    a *= edge;
    color = vec4(max(fogged, vec3(0.0)) * a, a);
    // Screen-space reflections use a calmer normal: the full ripple breaks them into dots.
    out_n = normalize(mix(vec3(0.0, 1.0, 0.0), N, 0.35 * exp(-dist * 0.02)));
    float glass = smoothstep(0.86, 0.97, WP(27).x);
    rough_refl = vec2(mix(0.03, 0.2, rough), mix(0.5, 0.86, glass * (1.0 - w_sat(d * 2.0))));
}

// --- Beach ---

// Wets the sand, lays the running film and its foam over it, and lights the bed below the water.
// `albedo` is the dry ground.
vec3 w_shore(vec3 wp, vec3 N, vec3 albedo, vec3 eye, float shadow, OUT(vec2) rough_refl) {
    vec2 p = wp.xz;
    vec2 dx = DFDX(p);
    vec2 dy = DFDY(p);
    vec3 to_eye = eye - wp;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-4);
    vec3 key;
    vec3 L = w_key_dir(key);
    key *= smoothstep(-0.02, 0.06, L.y);
    vec2 sun_h = normalize(L.xz + vec2(1e-5));
    float fine = 1.0 - smoothstep(12.0, 45.0, dist);

    // Dry ground: broad mottling, wind ripples and grain.
    vec4 broad = DETAIL_GRAD(p / 9.0, dx / 9.0, dy / 9.0);
    vec4 grain = DETAIL_GRAD(p / 0.7, dx / 0.7, dy / 0.7);
    vec4 speck = DETAIL_GRAD(w_turn(p) / 0.23, w_turn(dx) / 0.23, w_turn(dy) / 0.23);
    float sandy = WP(13).w;
    albedo *= 0.86 + 0.28 * broad.z;
    albedo *= 1.0 + sandy * fine * (0.22 * (speck.w - 0.5) + 0.10 * grain.x);
    vec2 bump = (grain.xy * 0.10 + broad.xy * 0.10) * sandy * fine;

    vec4 bank = w_map(p);
    float sd = bank.y;
    float height = max(0.0, wp.y);
    float under = max(0.0, -wp.y);
    float cover = 0.0;
    float damp = smoothstep(0.02, 0.0, wp.y);
    float thick = 0.0;
    float lace = 0.0;
    float run = WP(8).z;
    float flatness = smoothstep(0.80, 0.985, N.y);
    vec2 rip = DETAIL_GRAD(p / 4.5 + WP(7).x * vec2(0.16, -0.23), dx / 4.5, dy / 4.5).xy;
    if (run > 0.0 && wp.y > -0.35 && wp.y < 0.3 && WP(12).x > 0.5) {
        vec4 fleck = DETAIL_GRAD(p / 2.8, dx / 2.8, dy / 2.8);
        float limit = max(0.0001, WP(9).w * flatness);
        float dry = max(max(0.0, -sd) * smoothstep(0.0, 0.025, height), height * run / limit);
        float lacy = 0.89 + 0.24 * fleck.z + 0.09 * fleck.w;
        float surf_k = smoothstep(0.6, 1.1, run);
        vec3 c = w_surf_clock(p);
        float n0 = floor(c.x);
        float a0 = c.x - n0;
        float older = -1.0;
        for (int j = 2; j >= 0; j--) {
            float age = a0 + float(j);
            vec3 bf = w_bore_front(age, w_bore_energy(n0 - float(j), c), run);
            float ins = bf.x * lacy - dry + under * 6.0;
            float cv = smoothstep(0.0, 0.065, ins) * min(1.0, step(1e-4, bf.x) + step(1e-4, under));
            float drain = w_sat((age - bf.z) / (SURF_DRAIN * max(bf.z, 1e-4)));
            float up = 1.0 - smoothstep(0.75 * bf.z, 1.2 * bf.z, age);
            float edge = bf.x * lacy - dry + max(0.0, sd);
            float over = up * smoothstep(0.0, 0.06, older) * smoothstep(-0.02, 0.02, edge);
            float width = mix(0.07 + 0.05 * fleck.z, 0.20 + 0.14 * fleck.z + 0.06 * surf_k, up) * (1.0 + 0.8 * over);
            float band = (1.0 - smoothstep(0.01, width, abs(edge - 0.3 * width))) * cv;
            lace = max(lace, band * w_bore_foam(age, bf.z) * (1.0 + 0.5 * over));
            cover = max(cover, cv);
            thick = max(thick, smoothstep(0.0, 0.48, ins) * (1.0 - 0.7 * drain) * cv);
            float mark = bf.y * lacy;
            damp = max(damp, (1.0 - smoothstep(mark - 0.09, mark, dry))
                             * (1.0 - smoothstep(bf.z, bf.z * (1.0 + SURF_DRAIN) + 1.2, age)));
            older = max(older, ins * (1.0 - drain));
        }
        float margin = (1.0 - smoothstep(1.34 * run, 1.55 * run, dry)) * (1.0 - smoothstep(0.78, 1.0, height / limit));
        margin *= 1.0 - smoothstep(36.0, 84.0, dist);
        float above = smoothstep(-0.02, 0.0, wp.y);
        cover *= mix(1.0, margin, above);
        damp *= mix(1.0, margin, above);
        lace *= margin * above;
    }

    // Lit ground, darkened where it is wet.
    float wet = max(damp, cover);
    vec3 n = normalize(vec3(N.x - bump.x * (1.0 - cover), N.y, N.z - bump.y * (1.0 - cover)));
    float ndl = max(dot(n, L), 0.0);
    float caust = under > 0.0 ? w_caustics(p - L.xz * (under / max(L.y, 0.3)), dx, dy)
                                * smoothstep(0.03, 0.35, under) * exp(-under * 0.55) * WP(14).w : 0.0;
    vec3 ambient = mix(FRAME(atmo_gnd_amb_bloom).rgb, w_sky_fill(), n.y * 0.5 + 0.5);
    vec3 sun_lit = key * (ndl * shadow / 3.14159265);
    vec3 lamps = w_lamp_diffuse(wp, n);
    vec3 ground = albedo * (1.0 - 0.42 * wet) * (ambient + sun_lit * (1.0 + 1.5 * caust) + lamps);

    // The film: a thin wedge of shallow water with the sky in it.
    vec3 film_n = normalize(vec3(-0.12 * rip.x, 1.0, -0.12 * rip.y));
    vec3 R = reflect(-V, film_n);
    R.y = abs(R.y);
    vec3 sky = min(SKY_REFLECTION(R, 0.15), vec3(4.0));
    float fres = 0.02 + 0.75 * pow(1.0 - w_sat(dot(V, film_n)), 4.0);
    vec3 light = w_body_light(key, L.y, mix(0.55, 1.0, shadow));
    vec3 film = mix(mix(ground, WP(2).rgb * light, 0.30 * thick), sky, fres);
    float dry_side = smoothstep(-0.02, 0.0, wp.y);
    vec3 c = mix(ground, film, cover * dry_side);
    c = mix(c, sky, wet * (1.0 - cover) * fres * 0.45 * dry_side);
    float align_sun = w_sat(dot(R, L));
    c += key * ((pow(align_sun, 48.0) * 0.05 + pow(align_sun, 340.0) * 0.5 * cover) * wet * shadow * dry_side);
    if (lace > 0.01) {
        vec2 torn = w_lace(p + rip * 0.013, dx, dy, w_sat(lace * 1.1), sun_h);
        vec3 foam = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * shadow) + lamps) * torn.y;
        c = mix(c, foam, torn.x * w_sat(WP(9).x * 1.4));
    }

    rough_refl = vec2(mix(0.9, 0.16, cover * dry_side), 0.40 * cover * dry_side);
    return max(w_fog(c, -V, dist, wp.y), vec3(0.0));
}
