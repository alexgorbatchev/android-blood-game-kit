// Stylised water: open surface, breaking surf and the film that runs up the sand.
//
// Ported from Cozywater (MIT, Copyright (c) 2026 Ohad Barzilay (Civax)); see
// LICENSES/cozywater.txt. The per-frame values come from game_water.Water.params.
//
// This file is the only source for both backends. Vulkan includes it as GLSL. For Metal,
// scripts/compile-shaders.sh copies it into scene3d_water_msl.h, where these functions become
// methods of a struct that holds the uniforms and textures. Keep to the shared subset: vecN, matN
// from scalars, OUT() and INOUT() for output parameters, and the macros of water_io.glsl for every
// resource.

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

// The scene can be drawn around a point other than the origin, so that shadows and reflections
// follow a journey. Maps and waves keep world coordinates: add this to a position in the scene.
vec2 w_origin() { return WP(13).xy; }

// Height of the still water in the scene. Beds are measured from it.
float w_level() { return WP(33).y; }

// Waves of full size per wave of the scene: 1, or more for a model of water.
float w_shrink() { return WP(51).x; }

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

// Unit vector away from the nearest bank.
vec2 w_seaward(vec2 p) {
    float e = 0.35;
    vec2 grad = vec2(w_map(p + vec2(e, 0.0)).y - w_map(p - vec2(e, 0.0)).y,
                     w_map(p + vec2(0.0, e)).y - w_map(p - vec2(0.0, e)).y);
    return grad / max(length(grad), 1e-3);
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

// Sums wave heights only (vertex stage: skips 10 wasted cos() slope evaluations).
float w_wave_height(vec2 p, int first, int count, float amp, float spacing) {
    float h = 0.0;
    if (amp <= 0.0) return 0.0;
    for (int i = first; i < first + count; i++) {
        vec4 w = WP(i);
        if (w.z <= 0.0) continue;
        float len = 6.2831853 * inversesqrt(max(dot(w.xy, w.xy), 1e-8));
        if (spacing >= len * 0.45) continue;
        float a = w.z * amp * (1.0 - smoothstep(len * 0.18, len * 0.45, spacing));
        h += a * sin(dot(w.xy, p) + w.w);
    }
    return h;
}

// Sums wave slopes only (fragment stage: skips 10 wasted sin() height evaluations).
vec2 w_wave_slope(vec2 p, int first, int count, float amp, float spacing) {
    vec2 slope = vec2(0.0);
    if (amp <= 0.0) return slope;
    for (int i = first; i < first + count; i++) {
        vec4 w = WP(i);
        if (w.z <= 0.0) continue;
        float len = 6.2831853 * inversesqrt(max(dot(w.xy, w.xy), 1e-8));
        if (spacing >= len * 0.45) continue;
        float a = w.z * amp * (1.0 - smoothstep(len * 0.18, len * 0.45, spacing));
        slope += w.xy * (a * cos(dot(w.xy, p) + w.w));
    }
    return slope;
}

float w_wind_shelter(float under) {
    float depth = under * w_shrink();
    return smoothstep(0.05, 0.5, depth) * mix(1.0, smoothstep(0.2, 3.0, depth), 0.5 * WP(5).x);
}

// x: arrival clock at the waterline (cycles), y: phase of the wave groups, z: patch noise.
vec3 w_surf_clock(vec2 at) {
    vec2 p = at * w_shrink();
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
    float root = sqrt(max(0.0, sd) * w_shrink() + SURF_S0);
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
    return vec4(amp * (profile - 0.5 * local), amp * rise * crowd * w_shrink() / (2.0 * root), foam, shoal * local);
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

// --- Lapping ---

// Rings that leave a solid body, and the swing of the water at its sides.
struct Lap {
    float way;      // way out from the body, in rings
    float spacing;  // m between rings
    float share;    // strength
    float range;    // how far the rings go, in rings
    float ring;     // a whole number on every ring
    float beat;     // the same at the body
    float come;     // a whole number on every crest coming in
    float force;    // strength of the ring here
    vec2 grad;      // slope of the way out (1/m)
};

float w_hexagon(vec2 p, float r) {
    vec2 q = abs(p);
    float side = r * 0.8660254;
    q -= vec2(-0.8660254, 0.5) * (2.0 * min(dot(vec2(-0.8660254, 0.5), q), 0.0));
    q -= vec2(clamp(q.x, -0.57735027 * side, 0.57735027 * side), side);
    return length(q) * (q.y > 0.0 ? 1.0 : -1.0);
}

// Adds a body. d: distance to its outline, away: direction from there. A body starts rings of its
// own shape, which turn into the circle `oval` metres away, `round_dir` from its middle.
void w_lap_join(INOUT(Lap) lap, float d, vec2 away, float oval, vec2 round_dir, vec3 sea) {
    if (oval < 0.45 * d) {
        oval = 0.45 * d;
        round_dir = 0.45 * away;
    }
    float wide = sea.x * 3.3;
    float h = min(d / wide, 1.0);
    float m = h * h * (3.0 - 2.0 * h);
    float q = mix(d, oval, m) / sea.x;
    vec2 grad = away * (1.0 - m + 6.0 * h * (1.0 - h) / wide * (oval - d)) + round_dir * m;
    float stretch = 1.0 / (1.0 + 0.07 * max(q, 0.0));
    float s = q * stretch;
    float mine = lap.way > 1e8 ? 1.0 : clamp(0.5 + (lap.way - s), 0.0, 1.0);
    lap.way = mine == 1.0 ? s : mix(lap.way, s, mine) - 0.5 * mine * (1.0 - mine);
    lap.grad = mix(lap.grad, grad * (stretch * stretch / sea.x), mine);
    lap.spacing = mix(lap.spacing, sea.x, mine);
    lap.share = mix(lap.share, sea.y, mine);
    lap.range = mix(lap.range, sea.z, mine);
}

// Uneven timing: the ring count and its rate of change.
vec2 w_lap_clock(float u) {
    return vec2(u + 0.07 * sin(2.0943951 * u) + 0.045 * sin(1.2566371 * u),
                1.0 + 0.1466077 * cos(2.0943951 * u) + 0.0565487 * cos(1.2566371 * u));
}

// A narrow crest of height 1 over a mean of 0: subtract LAP_MEAN.
#define LAP_MEAN 0.4461490
float w_lap_ridge(float u) {
    return (1.0 + LAP_MEAN) * exp(2.0 * (cos(6.2831853 * u) - 1.0));
}

// Hull i seen from p. x: distance to its outline (negative inside), y: place along it, 1 at the bow
// and -1 at the stern, zw: direction from the outline.
vec4 w_hull(vec2 p, int i) {
    vec4 at = WP(43 + 2 * i);
    vec4 size = WP(44 + 2 * i);
    // A pointed bow is stored as a negative length.
    float pointed = size.y < 0.0 ? 1.0 : 0.0;
    size.y = abs(size.y);
    vec2 to = p - at.xy;
    vec2 q = vec2(to.x * at.w - to.y * at.z, to.x * at.z + to.y * at.w);
    size.x *= 1.0 - 0.8 * pointed * smoothstep(0.0, 1.0, q.y / size.y);
    float corner = 0.3 * min(size.x, size.y);
    vec2 past = abs(q) - size.xy + corner;
    vec2 over = max(past, vec2(0.0));
    float l = length(over);
    vec2 away = l > 0.0 ? over / l : (past.x > past.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
    away *= vec2(q.x < 0.0 ? -1.0 : 1.0, q.y < 0.0 ? -1.0 : 1.0);
    return vec4(l + min(max(past.x, past.y), 0.0) - corner, clamp(q.y / size.y, -1.0, 1.0),
                away.x * at.w + away.y * at.z, away.y * at.w - away.x * at.z);
}

// x: height (m), yz: slope. grid: distance between samples (m). `hulls` adds the rings round things
// that float. They shape the light only: a hull that rode on its own rings would rock itself.
vec3 w_laps(vec2 p, float depth, float grid, bool hulls, INOUT(Lap) lap) {
    lap.way = 1e9;
    lap.spacing = 1.0;
    lap.share = 0.0;
    lap.range = 1.0;
    lap.ring = 0.0;
    lap.beat = 0.0;
    lap.come = 0.0;
    lap.force = 0.0;
    lap.grad = vec2(0.0);
    int count = int(WP(32).w);
    int afloat = hulls ? int(WP(42).w) : 0;
    if (count <= 0 && afloat <= 0) return vec3(0.0);
    float wide = WP(32).y;
    for (int i = 0; i < count; i++) {
        vec4 body = WP(34 + i);
        float r = abs(body.z);
        vec2 to = p - body.xy;
        float l = length(to);
        float spacing = 0.18 + (clamp(0.42 * sqrt(r), 0.25, 1.5) - 0.18) * wide;
        // The longest range in spacings, 4.6 / (1 - 0.07 * 4.6).
        if (l - r > spacing * 6.8) continue;
        vec2 dir = to / max(l, 1e-4);
        float life = body.z < 0.0 ? WP(33).x : 1.0;
        vec3 sea = vec3(spacing, body.w * WP(32).x, life * (1.6 + 3.0 * wide));
        if (body.z >= 0.0) {
            w_lap_join(lap, max(l - r, 0.0), dir, l - r, dir, sea);
        } else {
            vec2 q = to;
            float d = max(w_hexagon(q, r), 0.0);
            float e = 0.01;
            vec2 away = d > 0.0 ? vec2(w_hexagon(q + vec2(e, 0.0), r) - w_hexagon(q - vec2(e, 0.0), r),
                                       w_hexagon(q + vec2(0.0, e), r) - w_hexagon(q - vec2(0.0, e), r)) / (2.0 * e)
                                : vec2(0.0);
            w_lap_join(lap, d, away, l - 0.9129 * r, dir, sea);
        }
    }
    for (int i = 0; i < afloat; i++) {
        vec4 size = WP(44 + 2 * i);
        // Under way, the rings give way to the wake.
        float rest = size.w * (1.0 - 0.75 * smoothstep(0.2, 1.3, size.z));
        vec4 hull = w_hull(p, i);
        float r = sqrt(size.x * abs(size.y));
        float spacing = 0.18 + (clamp(0.42 * sqrt(r), 0.25, 1.5) - 0.18) * wide;
        if (hull.x > spacing * 6.8) continue;
        vec2 to = p - WP(43 + 2 * i).xy;
        float l = length(to);
        float d = max(hull.x, 0.0);
        w_lap_join(lap, d, hull.zw, l - r, to / max(l, 1e-4), vec3(spacing, 0.5 * rest * WP(32).x, 1.6 + 2.0 * wide));
    }
    lap.share *= smoothstep(0.02, 0.2, depth);
    if (lap.way >= lap.range || lap.share <= 0.0) return vec3(0.0);

    float s = lap.way;
    float t = WP(6).w;
    float beat = -WP(32).z;
    vec2 bend = vec2(0.0);
    float a0 = dot(p, vec2(2.3, 1.1)) + 0.35 * t;
    float a1 = dot(p, vec2(-1.9, 3.1)) - 0.5 * t + 1.7;
    beat += 0.025 * sin(a0) + 0.015 * sin(a1);
    bend += vec2(2.3, 1.1) * (0.025 * cos(a0)) + vec2(-1.9, 3.1) * (0.015 * cos(a1));
    vec2 gone = w_lap_clock(s + beat);
    vec2 come = w_lap_clock(beat - s / 2.2);
    lap.ring = gone.x;
    lap.beat = w_lap_clock(beat).x;
    lap.come = come.x;
    float th = dot(p, vec2(0.83, -1.12)) + 2.1 * (s + beat) + 0.9;
    lap.force = 0.74 + 0.26 * sin(th);
    float fade = 1.0 - s / lap.range;
    float cell = grid * length(lap.grad);
    float fine = fade * fade * (1.0 - smoothstep(0.3, 0.55, cell));
    float leaving = lap.force * fine;
    float decay = 1.2 * exp(-0.55 * s) * (1.0 - smoothstep(0.8, 1.4, cell));
    float left = lap.range - s;
    float swing = decay * min(1.0, left);
    float a = w_lap_ridge(gone.x);
    float b = w_lap_ridge(come.x);
    vec2 stronger = (vec2(0.83, -1.12) + 2.1 * (lap.grad + bend)) * (0.26 * cos(th) * fine)
                  - lap.grad * (2.0 / lap.range * leaving / fade);
    vec2 slope = stronger * (a - LAP_MEAN)
               - (lap.grad + bend) * (12.5663706 * leaving * a * sin(6.2831853 * gone.x) * gone.y)
               - lap.grad * ((left < 1.0 ? decay : 0.0) * (b - LAP_MEAN))
               - (lap.grad * (0.55 * (b - LAP_MEAN))
                  + (bend - lap.grad / 2.2) * (12.5663706 * b * sin(6.2831853 * come.x) * come.y)) * swing;
    float size = 0.23 * lap.spacing * lap.share;
    return vec3(leaving * (a - LAP_MEAN) + swing * (b - LAP_MEAN), slope) * size;
}

// Height-only lapping for the vertex stage (skips 4x hexagon finite-diff & slope trig).
float w_laps_height(vec2 p, float depth, float grid) {
    int count = int(WP(32).w);
    if (count <= 0) return 0.0;
    Lap lap;
    lap.way = 1e9;
    lap.spacing = 1.0;
    lap.share = 0.0;
    lap.range = 1.0;
    lap.ring = 0.0;
    lap.beat = 0.0;
    lap.come = 0.0;
    lap.force = 0.0;
    lap.grad = vec2(0.0);
    float wide = WP(32).y;
    for (int i = 0; i < count; i++) {
        vec4 body = WP(34 + i);
        float r = abs(body.z);
        vec2 to = p - body.xy;
        float l = length(to);
        float spacing = 0.18 + (clamp(0.42 * sqrt(r), 0.25, 1.5) - 0.18) * wide;
        if (l - r > spacing * 6.8) continue;
        vec2 dir = to / max(l, 1e-4);
        float life = body.z < 0.0 ? WP(33).x : 1.0;
        vec3 sea = vec3(spacing, body.w * WP(32).x, life * (1.6 + 3.0 * wide));
        if (body.z >= 0.0) {
            w_lap_join(lap, max(l - r, 0.0), dir, l - r, dir, sea);
        } else {
            float d = max(w_hexagon(to, r), 0.0);
            w_lap_join(lap, d, dir, l - 0.9129 * r, dir, sea);
        }
    }
    lap.share *= smoothstep(0.02, 0.2, depth);
    if (lap.way >= lap.range || lap.share <= 0.0) return 0.0;
    float s = lap.way;
    float t = WP(6).w;
    float beat = -WP(32).z;
    float a0 = dot(p, vec2(2.3, 1.1)) + 0.35 * t;
    float a1 = dot(p, vec2(-1.9, 3.1)) - 0.5 * t + 1.7;
    beat += 0.025 * sin(a0) + 0.015 * sin(a1);
    float gone_x = w_lap_clock(s + beat).x;
    float come_x = w_lap_clock(beat - s / 2.2).x;
    float th = dot(p, vec2(0.83, -1.12)) + 2.1 * (s + beat) + 0.9;
    float force = 0.74 + 0.26 * sin(th);
    float fade = 1.0 - s / lap.range;
    float cell = grid * length(lap.grad);
    float leaving = force * fade * fade * (1.0 - smoothstep(0.3, 0.55, cell));
    float decay = 1.2 * exp(-0.55 * s) * (1.0 - smoothstep(0.8, 1.4, cell));
    float swing = decay * min(1.0, lap.range - s);
    float size = 0.23 * lap.spacing * lap.share;
    return (leaving * (w_lap_ridge(gone_x) - LAP_MEAN) + swing * (w_lap_ridge(come_x) - LAP_MEAN)) * size;
}

// Everything that moves the surface, for the vertex stage.
float w_height(vec2 p, float spacing) {
    vec4 m = w_map(p);
    float depth = -m.x;
    float h = w_wave_height(p, 16, 6, w_wind_shelter(depth), spacing);
    h += w_wave_height(p, 22, 4, smoothstep(WP(6).x, WP(6).y, depth), spacing);
    h += w_surf(p, m.y, depth).x;
    h += w_laps_height(p, depth, spacing);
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
    float inv_scale = 1.0 / scale;
    vec2 base = p - vel * WP(6).w;
    vec2 gx = dx * inv_scale;
    vec2 gy = dy * inv_scale;
    vec2 a0 = DETAIL_GRAD((base - flow * (p0 * period)) * inv_scale + j0, gx, gy).xy;
    vec2 a1 = DETAIL_GRAD((base - flow * (p1 * period)) * inv_scale + j1, gx, gy).xy;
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

// Fine ripples that ride on the rings and run a little ahead of each crest.
vec2 w_lap_fine(vec2 p, Lap lap, float footprint, vec2 dx, vec2 dy) {
    if (lap.way >= lap.range || lap.share <= 0.0) return vec2(0.0);
    float u = lap.ring;
    float fade = 1.0 - lap.way / lap.range;
    float front = 0.35 + 0.65 * (0.5 + 0.5 * cos(6.2831853 * (u - 0.18)));
    float detail = 1.0 - smoothstep(0.05, 0.12, footprint / lap.spacing);
    float broad = DETAIL_GRAD(p / 5.0, dx / 5.0, dy / 5.0).z;
    return lap.grad / max(length(lap.grad), 1e-4) * (lap.share * fade * front * detail
        * (0.16 * sin(6.2831853 * 4.0 * u + 5.0 * broad) + 0.08 * sin(6.2831853 * 7.0 * u - 7.0 * broad)));
}

// What the lapping looks like. x: bright lines on the rings, y: white foam, z: shade near the body.
vec3 w_lap_foam(vec2 p, Lap lap, float footprint, vec2 dx, vec2 dy) {
    if (lap.way >= lap.range || lap.share <= 0.0) return vec3(0.0);
    float s = lap.way;
    float t = WP(6).w;
    float soft = footprint / lap.spacing;
    float amount = lap.share * 2.0;
    // Rings carry foam in larger waves only.
    float white = smoothstep(0.35, 1.0, amount);
    float strong = min(1.0, amount);
    float fade = 1.0 - s / lap.range;
    float broad_a = DETAIL_GRAD(p / 7.0 + vec2(0.013, -0.009) * t, dx / 7.0, dy / 7.0).z;
    float broad_b = DETAIL_GRAD(p / 4.1 + vec2(0.37, 0.61) - vec2(0.008, 0.012) * t, dx / 4.1, dy / 4.1).z;
    float fine = DETAIL_GRAD(p / 1.6 + vec2(0.011, 0.007) * t, dx / 1.6, dy / 1.6).w;
    float lace = DETAIL_GRAD(p / 3.4 + vec2(broad_b, broad_a) * 0.08 - vec2(0.006, 0.01) * t, dx / 3.4, dy / 3.4).w;
    // Two sizes of foam take turns along the ring, so its clumps never fall into step.
    float turns_a = DETAIL_GRAD(p / 13.0 - vec2(0.004, 0.007) * t, dx / 13.0, dy / 13.0).z;
    float turns_b = DETAIL_GRAD(p / 9.0 + vec2(0.71, 0.23), dx / 9.0, dy / 9.0).z;
    float clump = mix(fine, lace, 0.25 + 0.6 * turns_a) + 0.35 * (turns_b - 0.5);

    // Ahead of the crest is positive, the water it has passed negative.
    float off = fract(lap.ring + 0.5) - 0.5;
    float width = max(mix(0.035, 0.12, fade * fade) * (0.4 + 1.2 * broad_a), 0.7 * soft);
    float line = exp(-off * off / (width * width));
    // Whole at the body, then more and more of it is missing.
    float left = 0.06 + 0.64 * broad_b + 0.36 * clump + 0.45 * (lap.force - 0.74);
    float gaps = smoothstep(0.52 - 0.6 * fade, 0.72 - 0.45 * fade, left);
    float rings = line * gaps * (0.25 + 0.75 * fade) * smoothstep(0.0, 0.25, fade);
    // The wave coming in has no foam, only a soft sheen that gathers towards the body.
    float coming = fract(lap.come + 0.5) - 0.5;
    rings = max(rings, (0.14 + 0.16 * broad_b) * exp(-coming * coming * 130.0) * smoothstep(0.22, 0.83, fade));

    // The water's edge on the body: always there, swinging in and out with the lapping.
    float rise = 0.5 + 0.5 * cos(6.2831853 * lap.beat);
    float reach = 0.05 + 0.16 * rise * (0.4 + broad_b);
    float edge = 1.0 - smoothstep(0.35 * reach, reach + 0.06 + soft, s + 0.16 * (0.5 - clump));
    float foam = edge * mix(0.55, 1.0, smoothstep(0.3, 0.6, clump));
    // The crest carries foam off the body and leaves lace behind it that dissolves into specks.
    float young = smoothstep(0.35, 0.95, fade);
    float trail = off < 0.0 ? exp(off * 4.5) : exp(-off * off * 120.0);
    float cover = young * lap.force * max(line, 0.6 * trail);
    foam = max(foam, 0.85 * white * smoothstep(0.78 - 0.62 * cover, 1.08 - 0.62 * cover, clump + 0.12)
        * smoothstep(0.03, 0.25, cover));
    return vec3(min(1.0, rings * amount * white), min(1.0, foam * strong),
                strong * exp(-0.6 * s) * smoothstep(0.0, 0.25, fade));
}

// Foam that the water works up along the outline of whatever floats, 0..1. It breathes at rest, and
// under way it piles up at the bow and streams off the stern.
float w_hull_foam(vec2 p, vec2 dx, vec2 dy) {
    int count = int(WP(42).w);
    if (count <= 0) return 0.0;
    float foam = 0.0;
    float t = WP(6).w;
    bool clump_ready = false;
    float clump = 0.0;
    float wave_p = 0.8 + 0.2 * sin(1.9 * t + 2.3 * dot(p, vec2(0.83, -1.12)));
    for (int i = 0; i < count; i++) {
        vec4 hull = w_hull(p, i);
        if (hull.x > 1.0) continue;
        vec4 size = WP(44 + 2 * i);
        if (!clump_ready) {
            clump = DETAIL_GRAD(p / 1.6 + vec2(0.011, 0.007) * t, dx / 1.6, dy / 1.6).w;
            clump_ready = true;
        }
        float way = smoothstep(0.15, 1.3, size.z);
        float ends = 0.5 * smoothstep(0.2, 0.9, hull.y) + 0.8 * smoothstep(0.3, 1.0, -hull.y);
        float reach = clamp(0.55 * sqrt(size.x * abs(size.y)), 0.2, 0.42);
        reach *= wave_p + way * ends;
        float edge = 1.0 - smoothstep(0.3 * reach, reach, hull.x + reach * 0.8 * (0.5 - clump));
        foam = max(foam, edge * size.w);
    }
    return foam;
}

// --- Rain ---

float w_hash(vec2 p) {
    vec3 q = fract(vec3(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

// Rings under falling drops. xy: slope, z: how strong a ring is here.
vec3 w_rain(vec2 p) {
    vec3 sum = vec3(0.0);
    for (int layer = 0; layer < 2; layer++) {
        float fl = float(layer);
        vec2 g = p / (0.43 + fl * 0.11) + fl * vec2(0.37, 0.61);
        vec2 id = floor(g);
        vec2 f = fract(g) - 0.5;
        float r1 = w_hash(id + fl * 17.0);
        float cycle = WP(6).w * (0.81 + 0.45 * r1) + r1;
        vec2 jump = floor(cycle) * vec2(0.618, 0.414);
        vec2 d = f - (fract(vec2(r1 * 13.7, r1 * 71.3) + jump) - 0.5) * 0.32;
        float r = length(d);
        float ph = fract(cycle);
        float env = smoothstep(0.0, 0.07, ph) * (1.0 - ph * ph) * (1.0 - smoothstep(0.27, 0.34, r));
        float x = (r - ph * 0.36) / 0.15;
        float bump = max(0.0, 1.0 - x * x);
        float ring = sin((r - ph * 0.36) * 74.0) * bump * bump;
        sum.xy += d / max(r, 1e-3) * (ring * env);
        sum.z += abs(ring) * env;
    }
    return sum;
}

// --- Foam that the water carries ---

// x: fresh whitewater, y: what is left of older foam, zw: how far the water has carried it (m).
vec4 w_carried(vec2 p, OUT(float) known) {
    known = 0.0;
    if (WP(14).z <= 0.0) return vec4(0.0);
    vec2 uv = (p - WP(28).xy) * WP(28).z;
    vec2 d = abs(uv - 0.5);
    known = 1.0 - smoothstep(0.42, 0.49, max(d.x, d.y));
    return known > 0.0 ? FOAM_TEX(uv) : vec4(0.0);
}

float w_noise(vec2 q, vec2 stretch, vec2 dx, vec2 dy) {
    return DETAIL_GRAD(q * 0.25, dx * stretch * 0.25, dy * stretch * 0.25).z;
}

// The trail of a boat: two ribbons of foam that leave the hull, and churned water between them.
// x: white, y: pale water with air in it, z: how much of the wake's own foam it replaces.
vec3 w_trail(vec2 p, vec2 dx, vec2 dy) {
    if (WP(29).w < 0.5) return vec3(0.0);
    vec2 uv = (p - WP(29).xy) * WP(29).z;
    if (min(uv.x, uv.y) < 0.01 || max(uv.x, uv.y) > 0.99) return vec3(0.0);
    vec4 t = TRAIL_TEX(uv);
    if (t.w <= 0.003) return vec3(0.0);
    float half_w = WP(31).x;
    float half_l = WP(31).y;
    float old = t.z;
    float age = old * WP(31).z;
    float behind = WP(30).w - t.x;
    float fresh = smoothstep(0.0, 0.2, age);
    float drift = 0.115 * max(0.0, behind) + 0.13 * age;
    float loose = half_w * (0.72 * (0.3 + 0.7 * fresh) + 0.3 * old);
    float left = smoothstep(-0.35 * half_l, max(half_l - 0.45, half_l * 0.5), behind);
    float line = half_w * (0.05 + 0.19 * min(1.0, 1.0 + behind / half_l));
    float at = max(-1.0, -behind / half_l);
    float edge = half_w * 0.94 * (1.0 - pow(clamp((at + 0.4) / 1.4, 0.0, 1.0), 2.6)) + 0.4 * line;
    float wide = max(mix(line, loose, left), 0.01);
    float left4 = left * left * left * left;
    float amount = t.w * mix(1.0, fresh, left4) * step(-half_l, behind);
    float mid = mix(edge, 0.98 * half_w + drift, left);
    float bow = clamp(-min(0.0, behind / half_l), 0.0, 1.0);

    vec3 sum = vec3(0.0);
    float side_churn = t.y / (0.36 + 0.7 * old);
    for (int i = 0; i < 3; i++) {
        float fi = float(i);
        float out_side = fi * 2.0 - 1.0;
        float across = i < 2 ? (t.y - out_side * mid) / wide : side_churn;
        if (i < 2 && abs(across) >= 1.0) continue;
        if (i == 2 && (behind < half_l * 0.8 || abs(across) > 2.4)) continue;
        vec2 q = vec2(t.x, (i < 2 ? across * wide : t.y) + 40.0 * fi);
        float clumps = w_noise(q * vec2(1.7, 2.8) + vec2(0.0, 1.6 * old), vec2(1.7, 2.8), dx, dy);
        float flecks = w_noise(q * vec2(4.2, 8.0) - vec2(1.2 * old, 0.0), vec2(4.2, 8.0), dx, dy);
        float fine = w_noise(q * vec2(9.0, 15.0) + vec2(0.0, 2.0 * old), vec2(9.0, 15.0), dx, dy);
        float torn = 0.7 * (clumps - 0.5) + 0.75 * (flecks - 0.5) + 0.6 * (fine - 0.5);
        if (i == 2) {
            float churn = exp(-across * across) * exp(-8.0 * max(old - 0.13, 0.0)) * (1.0 + 0.9 * torn);
            sum = max(sum, vec3(0.95 * smoothstep(0.1, 1.05, churn), min(churn, 1.0), 1.0 - old) * t.w);
            continue;
        }
        float side = max(abs(across) + (0.5 + 0.5 * bow) * torn, 0.0);
        float rim = smoothstep(1.0, 0.8, abs(across));
        float holes = smoothstep(0.32, 0.8, old) * smoothstep(0.25, 0.7, 0.6 * flecks + 0.4 * clumps);
        holes = max(holes, bow * smoothstep(0.4, 0.66, 0.6 * flecks + 0.4 * fine));
        float whole = (1.0 - 0.9 * holes) * (1.0 - smoothstep(0.34, 0.97, old));
        float white = smoothstep(0.12, 0.85, exp(-(5.5 + 8.0 * old) * side * side) * (1.0 + 0.6 * torn) * whole);
        float outward = across * out_side + 0.25 * torn;
        float peel = 0.55 * exp(-90.0 * (outward - 0.72) * (outward - 0.72)) * smoothstep(0.1, 0.35, old);
        float pale = exp(-3.0 * side * side) * (0.75 + 0.8 * torn) + peel;
        sum = max(sum, vec3(white * rim * (1.0 - 0.3 * old), clamp(pale * rim * sqrt(max(whole, 0.0)), 0.0, 1.0), 0.0) * amount);
    }
    return sum;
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

vec2 w_rot(vec2 v, float ca, float sa) {
    return vec2(v.x * ca - v.y * sa, v.x * sa + v.y * ca);
}

// Where the sunlight or moonlight that reaches a point under water came through the surface. Water
// bends it steeply down, so even a low sun lights the bed of a pool.
vec3 w_light_entry_l(vec3 wp, vec3 L) {
    float under = w_level() - wp.y;
    if (under <= 0.0) return wp;
    vec2 slant = L.xz * (1.0 / 1.333);
    return vec3(wp.xz + slant * (under * inversesqrt(max(1.0 - dot(slant, slant), 0.1))), w_level()).xzy;
}

vec3 w_light_entry(vec3 wp) {
    vec3 unused;
    return w_light_entry_l(wp, w_key_dir(unused));
}

// Where the shadow map holds a point: xy its place on the map, z its depth. The light is parallel,
// so what lies between two points lies between their places too.
vec3 w_shade_place(vec3 at) {
    vec4 clip = FRAME(light_vp) * vec4(at, 1.0);
    return vec3(clip.xy * 0.5 + 0.5, clip.z);
}

// Size of a metre across the light on the shadow map.
float w_shade_scale() {
    return 0.5 * length(vec3(FRAME(light_vp)[0].x, FRAME(light_vp)[1].x, FRAME(light_vp)[2].x));
}

// 1 on the shadow map, fading to 0 at its edge, beyond which nothing casts a shadow.
float w_shade_known(vec3 place) {
    vec2 rim = min(place.xy, 1.0 - place.xy);
    return SHADOWS_ON && place.z >= 0.0 && place.z <= 1.0 ? smoothstep(0.0, 0.03, min(rim.x, rim.y)) : 0.0;
}

// 0 where something hides the sun from a place on the shadow map, 1 where nothing does.
float w_sunlit(vec3 place, vec2 offset, float bias) {
    return place.z - bias <= SHADOW_DEPTH(place.xy + offset) ? 1.0 : 0.0;
}

// How much sun reaches the surface.
float w_surface_shadow(vec3 wp) {
    if (!SHADOWS_ON) return 1.0;
    vec3 place = w_shade_place(wp + vec3(0.0, 0.014, 0.0));
    float known = w_shade_known(place);
    if (known <= 0.0) return 1.0;
    float radius = 0.03 * w_shade_scale();
    float turn = SHADOW_TURN;
    float ca = cos(turn) * radius;
    float sa = sin(turn) * radius;
    float lit = w_sunlit(place, w_rot(vec2(+0.353553, +0.000000), ca, sa), 0.0006)
              + w_sunlit(place, w_rot(vec2(-0.451544, +0.413652), ca, sa), 0.0006)
              + w_sunlit(place, w_rot(vec2(+0.069116, -0.787542), ca, sa), 0.0006)
              + w_sunlit(place, w_rot(vec2(+0.569142, +0.742346), ca, sa), 0.0006);
    return mix(1.0, lit * 0.25, known);
}

// How much sun reaches the bed. Waves spread the light on its way down, so a shadow grows softer and
// fainter with depth, less so in clear water.
float w_bed_shadow(vec3 wp, float ndl) {
    if (!SHADOWS_ON) return 1.0;
    vec3 unused;
    vec3 L = w_key_dir(unused);
    vec3 entry = w_light_entry_l(wp, L);
    vec3 top = w_shade_place(entry);
    float under = max(w_level() - wp.y, 0.0);
    float strength = (1.0 - 0.22 * smoothstep(0.0, 0.3, under))
                   * (1.0 - mix(0.85, 0.4, w_sat(WP(42).x)) * smoothstep(0.3, 2.4, under)) * w_shade_known(top);
    if (strength <= 0.0) return 1.0;
    float bias = 0.00055 + 0.0011 * (1.0 - ndl);
    float scale = w_shade_scale();
    float turn = SHADOW_TURN;
    float ca0 = cos(turn);
    float sa0 = sin(turn);
    float radius = (0.015 + 0.16 * min(under, 2.0)) * scale;
    float ca = ca0 * radius;
    float sa = sa0 * radius;
    float lit_avg;
    if (SIMPLE_SHADING) {
        float lit = w_sunlit(top, w_rot(vec2(+0.353553, +0.000000), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.451544, +0.413652), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.069116, -0.787542), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.569142, +0.742346), ca, sa), bias);
        lit_avg = lit * 0.25;
    } else {
        float lit = w_sunlit(top, w_rot(vec2(+0.213201, +0.000000), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.272292, +0.249441), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.041679, -0.474906), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.343206, +0.447651), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.629825, -0.111407), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.596625, -0.379524), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.199559, +0.742351), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.380581, -0.732786), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.825710, +0.301548), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(-0.859013, +0.354588), ca, sa), bias)
                  + w_sunlit(top, w_rot(vec2(+0.414101, -0.884910), ca, sa), bias);
        lit_avg = lit * (1.0 / 11.0);
    }
    // What stands on the bed also hides the sun with the part of it that is under water.
    float across = length(L.xz);
    float spread = across / max(L.y, 0.05) - across * inversesqrt(1.777 - across * across);
    float share = min(under, 0.5 / max(spread, 0.05)) / max(under, 1e-4);
    vec3 low = w_shade_place(mix(entry, wp, share));
    radius = (0.015 + 0.06 * min(under, 2.0)) * scale;
    ca = ca0 * radius;
    sa = sa0 * radius;
    float foot_avg;
    if (SIMPLE_SHADING) {
        float foot = w_sunlit(mix(low, top, 0.1125), w_rot(vec2(+0.500000, +0.000000), ca, sa), bias)
                   + w_sunlit(mix(low, top, 0.3375), w_rot(vec2(-0.638580, +0.584992), ca, sa), bias);
        foot_avg = foot * 0.5;
    } else {
        float foot = w_sunlit(mix(low, top, 0.045), w_rot(vec2(+0.316228, +0.000000), ca, sa), bias)
                   + w_sunlit(mix(low, top, 0.135), w_rot(vec2(-0.403874, +0.369981), ca, sa), bias)
                   + w_sunlit(mix(low, top, 0.225), w_rot(vec2(+0.061819, -0.704399), ca, sa), bias)
                   + w_sunlit(mix(low, top, 0.315), w_rot(vec2(+0.509056, +0.663974), ca, sa), bias)
                   + w_sunlit(mix(low, top, 0.405), w_rot(vec2(-0.934181, -0.165244), ca, sa), bias);
        foot_avg = foot * 0.2;
    }
    return mix(1.0, min(lit_avg, foot_avg), strength);
}

// How much sun reaches the water that one looks through, down to `deep` metres. This joins the
// shadow on the bed to the thing that floats above it.
float w_column_shadow(vec3 wp, vec3 V, float deep, vec3 L) {
    if (!SHADOWS_ON) return 1.0;
    vec3 still = vec3(wp.x, w_level(), wp.z);
    vec3 top = w_shade_place(still);
    float known = w_shade_known(top);
    if (known <= 0.0) return 1.0;
    vec3 down = refract(-V, vec3(0.0, 1.0, 0.0), 0.75);
    vec3 low = w_shade_place(w_light_entry_l(still + down * (deep / max(0.2, -down.y)), L));
    float scale = w_shade_scale();
    float turn = SHADOW_TURN;
    float ca = cos(turn) * scale;
    float sa = sin(turn) * scale;
    if (SIMPLE_SHADING) {
        float lit = w_sunlit(mix(top, low, 0.166667), w_rot(vec2(+0.408248, +0.000000), ca, sa) * (0.03 + 0.026667 * deep), 0.0006)
                  + w_sunlit(mix(top, low, 0.500000), w_rot(vec2(-0.521399, +0.477644), ca, sa) * (0.03 + 0.080000 * deep), 0.0006)
                  + w_sunlit(mix(top, low, 0.833333), w_rot(vec2(+0.079808, -0.909376), ca, sa) * (0.03 + 0.133333 * deep), 0.0006);
        return mix(1.0, lit * (1.0 / 3.0), known);
    }
    float lit = w_sunlit(mix(top, low, 0.1), w_rot(vec2(+0.316228, +0.000000), ca, sa) * (0.03 + 0.016 * deep), 0.0006)
              + w_sunlit(mix(top, low, 0.3), w_rot(vec2(-0.403874, +0.369981), ca, sa) * (0.03 + 0.048 * deep), 0.0006)
              + w_sunlit(mix(top, low, 0.5), w_rot(vec2(+0.061819, -0.704399), ca, sa) * (0.03 + 0.080 * deep), 0.0006)
              + w_sunlit(mix(top, low, 0.7), w_rot(vec2(+0.509056, +0.663974), ca, sa) * (0.03 + 0.112 * deep), 0.0006)
              + w_sunlit(mix(top, low, 0.9), w_rot(vec2(-0.934181, -0.165244), ca, sa) * (0.03 + 0.144 * deep), 0.0006);
    return mix(1.0, lit * 0.2, known);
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

vec3 w_fog_k(vec3 color, vec3 view_dir, float dist, float y, vec3 L, vec3 rad) {
    float density = max(FRAME(atmo_sky_zenith_fog).w, 0.0);
    if (density <= 0.0) return color;
    float f = clamp(1.0 - exp(-max(dist - 4.5, 0.0) * density * 0.55 * exp(-max(y, 0.0) * 0.14)), 0.0, 0.72);
    vec3 fog = mix(FRAME(atmo_sky_horiz_exp).rgb, FRAME(atmo_sky_zenith_fog).rgb,
                   clamp(0.32 + max(view_dir.y, 0.0) * 0.45, 0.0, 0.65));
    float vl = max(dot(view_dir, L), 0.0);
    float vl2 = vl * vl;
    fog += rad * (vl2 * vl2 * vl * 0.22);
    return mix(color, fog, f);
}

// Diffuse light from the point lights at p.
vec3 w_lamp_diffuse(vec3 p, vec3 N) {
    if (FRAME(point_col_int)[0].w + FRAME(point_col_int)[1].w +
        FRAME(point_col_int)[2].w + FRAME(point_col_int)[3].w <= 0.05) return vec3(0.0);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec4 pr = FRAME(point_pos_radius)[i];
        vec4 ci = FRAME(point_col_int)[i];
        if (pr.w <= 0.2 || ci.w <= 0.05) continue;
        vec3 to_l = pr.xyz - p;
        float d2 = dot(to_l, to_l);
        if (d2 >= pr.w * pr.w) continue;
        float d = sqrt(d2);
        float r = d / pr.w;
        float r2 = r * r;
        float win = max(1.0 - r2 * r2, 0.0);
        sum += ci.rgb * (ci.w * 1.4 * win * win / (d2 + 0.28) * max(dot(N, to_l / max(d, 1e-4)), 0.0));
    }
    return sum;
}

// Streaks under the point lights: narrow across the view, long towards the viewer.
vec3 w_lamp_streaks(vec3 p, vec3 V, vec3 R, vec2 ripple, float rough) {
    if (FRAME(point_col_int)[0].w + FRAME(point_col_int)[1].w +
        FRAME(point_col_int)[2].w + FRAME(point_col_int)[3].w <= 0.05) return vec3(0.0);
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

// What lies behind the surface, bent by the waves. Alpha is unused.
// gap: how far below the surface it lies (m), negative where nothing below water shows.
vec4 w_under(vec3 wp, vec3 V, vec3 N, float dist, vec4 here, OUT(float) gap) {
    gap = wp.y - here.w;
    if (gap < -0.003 || dist > 90.0) {
        gap = -1.0;
        return here;
    }
    // Deep opaque water fully absorbs the refracted bed; skip the second full-res fetch.
    if (gap * WP(0).w > 4.5 && (WP(42).x <= 0.0 || gap >= 2.6)) {
        return here;
    }
    vec3 up = vec3(0.0, 1.0, 0.0);
    vec3 ray = refract(-V, N, 0.75);
    vec3 still = refract(-V, up, 0.75);
    vec3 bent = ray / max(0.2, -ray.y);
    vec3 delta = bent + V / max(0.2, V.y);
    vec3 wobble = bent - still / max(0.2, -still.y);
    // The screen holds little of what a long bent ray would reach, so deep water bends no further.
    float reach = min(gap, 1.5) * WP(13).z;
    vec3 at = wp - V * (gap / max(0.02, V.y)) + (delta * 0.055 + wobble * 1.65) * reach;
    vec2 uv = PROJECT(at);
    if (min(uv.x, uv.y) > 0.0 && max(uv.x, uv.y) < 1.0) {
        vec4 other = SCENE_AT(uv);
        float below = wp.y - other.w;
        // Never borrow something that stands above the water, or that lies at another depth.
        if (below > 0.0 && abs(below - gap) < 0.28 + 0.25 * gap) {
            here = other;
            gap = below;
        }
    }
    return here;
}

// The mirror image of the scene, pushed along the view by the waves and blurred by roughness.
vec3 w_mirror(vec3 wp, vec3 V, vec2 tilt, float blur) {
    vec2 fw = -normalize(V.xz + vec2(1e-5));
    vec2 bend = vec2(dot(tilt, vec2(-fw.y, fw.x)) * (0.25 + 0.75 * V.y), -dot(tilt, fw)) * (WP(15).z * 0.42);
    vec2 uv = PROJECT_FLAT(vec3(wp.x, w_level(), wp.z)) + bend;
    // The image fills the first `scale` of a texture with half the resolution of the scene. Stay
    // clear of what lies beyond, which a linear sampler would blend in.
    float scale = WP(14).x;
    vec2 last = vec2(scale) - 3.0 * FRAME(screen_params).xy;
    // A small image is blurred by at least a pixel or so of its own, or its pixels would show.
    vec2 r = max(vec2(exp2(min(blur, 5.0)) * (1.0 / 1500.0)), 2.6 * FRAME(screen_params).xy / scale);
    vec2 uv_s = uv * scale;
    vec2 rs55 = r * (0.55 * scale);
    vec2 rs71 = r * (0.70710678 * scale);
    vec2 lo = vec2(0.002);
    vec3 sum = MIRROR_TEX(clamp(uv_s, lo, last)) * 2.0;
    sum += MIRROR_TEX(clamp(uv_s + vec2( rs55.x, 0.0), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2( 0.0, rs55.y), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2(-rs55.x, 0.0), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2( 0.0,-rs55.y), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2( rs71.x, rs71.y), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2(-rs71.x, rs71.y), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2(-rs71.x,-rs71.y), lo, last));
    sum += MIRROR_TEX(clamp(uv_s + vec2( rs71.x,-rs71.y), lo, last));
    return min(sum * 0.1, vec3(4.0));
}

// Shades the open water. `rim` rises to 1 at the cut edge of a model. `color` is premultiplied by its alpha.
void w_surface(vec3 wp, vec2 p, float rim, vec3 eye, float shadow, OUT(vec4) color, OUT(vec3) out_n, OUT(vec2) rough_refl) {
    vec2 dx = DFDX(p);
    vec2 dy = DFDY(p);
    float fp = max(length(dx), length(dy));
    vec3 to_eye = eye - wp;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-4);
    vec3 key_raw;
    vec3 L = w_key_dir(key_raw);
    vec3 key = key_raw * smoothstep(-0.02, 0.06, L.y);
    vec2 sun_h = normalize(L.xz + vec2(1e-5));
    float t = WP(6).w;

    vec4 m = w_map(p);
    float depth = max(-m.x, 0.0);
    float sd = m.y;
    vec2 flow = m.zw;

    // Slope: swell, wind waves, surf, wakes, lapping, rain and ripples.
    float shelter = mix(1.0, smoothstep(0.2, 3.0, depth), WP(5).x);
    vec2 swell_slope = w_wave_slope(p, 22, 4, smoothstep(WP(6).x, WP(6).y, depth), fp);
    vec2 wind_slope = w_wave_slope(p, 16, 6, w_wind_shelter(depth), fp);
    vec4 surf = w_surf(p, sd, depth);
    vec2 seaward = surf.w > 0.0 ? w_seaward(p) : vec2(0.0);
    vec4 field = w_field(p);
    vec3 trail = w_trail(p, dx, dy);
    field.y *= 1.0 - trail.z;
    Lap lap;
    vec3 laps = w_laps(p, depth, fp, true, lap);
    laps.yz += w_lap_fine(p, lap, fp, dx, dy);

    // Cat's paws: patches of ripple that the wind lays on glassy water.
    float paw_mask = 1.0;
    float paw_shim = 0.0;
    float paws = WP(4).y;
    if (paws > -0.12 && paws < 1.0) {
        vec2 wind = w_unit(vec3(WP(3).x, 0.0, WP(3).y), vec3(1.0, 0.0, 0.0)).xz;
        vec2 q = vec2(dot(p, wind) - WP(3).z * t * 0.9, dot(p, vec2(-wind.y, wind.x))) / vec2(65.0, 22.0);
        float paw = DETAIL_GRAD(q, dx / 40.0, dy / 40.0).z * 0.6 + DETAIL_GRAD(q * 3.1 + 0.19, dx / 13.0, dy / 13.0).z * 0.4;
        float thr = paws + 0.12 * (1.0 - smoothstep(10.0, 70.0, dist));
        paw_mask = smoothstep(thr - 0.08, thr + 0.26, 0.5 + (paw - 0.5) * 1.7);
        paw_shim = paw_mask * smoothstep(-0.12, 0.15, paws) * step(0.001, WP(3).w) * WP(26).w;
    } else if (paws >= 1.0) {
        paw_mask = 0.0;
    }
    float ripple_amt = max(WP(3).w * paw_mask, WP(27).w) * shelter;
    vec2 ripple = w_ripples(p, flow, dx, dy);
    vec2 slope = ripple * ((0.025 + ripple_amt) * RIPPLE_GAIN);
    float rain = WP(6).z * (1.0 - smoothstep(35.0, 70.0, dist));
    float drops = 0.0;
    if (rain > 0.001) {
        vec3 rings = w_rain(p);
        slope += rings.xy * (rain * 0.19);
        drops = rings.z * rain;
    }
    // The front of a small breaker can stand so steep that all of it would mirror the sky.
    slope += wind_slope + seaward * clamp(surf.y, -0.5, 0.5) + field.zw + laps.yz;
    vec3 swell_n = normalize(vec3(-swell_slope.x, 1.0, -swell_slope.y));
    vec3 N = normalize(vec3(-slope.x - swell_slope.x, 1.0, -slope.y - swell_slope.y));
    if (WP(42).y > 0.0 && fp < 0.06 && ripple_amt > 0.0) {
        // Capillaries, carried about by the longer ripples.
        vec2 dir = vec2(0.866 * WP(3).x - 0.5 * WP(3).y, 0.5 * WP(3).x + 0.866 * WP(3).y);
        vec2 fine = DETAIL_GRAD((p - dir * (0.55 * t)) / 1.7 + ripple * 0.045, dx / 1.7, dy / 1.7).xy;
        N = normalize(N + vec3(fine.x, 0.0, fine.y) * (0.038 * min(1.0, ripple_amt * 2.0)
            * (1.0 - smoothstep(0.008, 0.06, fp)) * WP(42).y));
    }
    // A slope that faces away from the viewer cannot be seen.
    float back = dot(N, V);
    if (back < 0.02) N = normalize(N + V * (0.02 - back));
    float rough = w_sat(ripple_amt + rain * 0.5 + length(field.zw) * 1.2);

    // Reflection of the sky and, with the mirror on, of everything above the water. Without the
    // mirror, screen-space reflections add the scenery afterwards.
    float glassy = WP(5).y;
    float ndv = max(dot(N, V), 0.0);
    float ft = 1.0 - min(1.0, ndv + rough * 0.14);
    float ft2 = ft * ft;
    float F = 0.02 + 0.98 * (ft2 * ft2 * ft);
    F = mix(F, 1.0, w_sat(glassy * (1.0 - 0.75 * paw_mask * step(0.001, WP(3).w) + 0.5 * paw_shim)
                          * (1.0 - 0.6 * rough * (1.0 - 0.7 * paw_shim))));
    F = w_sat(F * WP(5).z);
    vec3 R = reflect(-V, N);
    R.y = abs(R.y);
    vec3 refl;
    // The mirror image belongs to the still level. Water at another height shows the sky.
    bool in_mirror = WP(14).x > 0.0 && abs(wp.y - w_level()) < 0.8;
    if (in_mirror) {
        vec2 tilt = N.xz - swell_n.xz * 0.5;
        // The picture breaks up most where a ring passes. Against the body it keeps still, or the
        // body's own mirror image would show beside it.
        tilt -= laps.yz * mix(-1.0, 1.5, smoothstep(0.1, 1.1, lap.way));
        refl = w_mirror(wp, V, tilt, WP(15).w + 1.6 * paw_mask * WP(5).y * step(0.001, WP(3).w) + 3.0 * rough);
    } else {
        float sky_rough = 0.12 + 0.3 * rough;
        refl = min(SKY_REFLECTION(R, sky_rough) - w_sun_image(R, sky_rough) * smoothstep(0.2, 0.6, V.y), vec3(2.5));
        refl = max(refl, vec3(0.0));
        if (WP(27).y > 0.0) {
            // Scenery out of reach of the screen-space pass, seen from the middle of the scene.
            vec3 from_probe = wp - vec3(0.0, 2.25, 0.0) + R * WP(27).z;
            refl = mix(refl, min(SCENERY_REFLECTION(from_probe, 2.0 * rough), vec3(4.0)), WP(27).y);
        }
    }
    vec3 horizon = FRAME(atmo_sky_horiz_exp).rgb * max(FRAME(atmo_sky_params).w, 0.0);
    vec3 zenith = FRAME(atmo_sky_zenith_fog).rgb * max(FRAME(atmo_sky_params).w, 0.0);
    refl = mix(refl, mix(horizon, zenith, 0.4), 0.3 * paw_shim * (1.0 - 0.65 * smoothstep(80.0, 320.0, dist)));

    // Body: the deeper the water, the more of its own colour and the less of the bed.
    float gap = -1.0;
    float straight = -1.0;
    vec4 under = vec4(0.0);
    if (WP(13).z > 0.0) {
        vec4 here_s = SCENE_HERE();
        straight = wp.y - here_s.w;
        under = w_under(wp, V, N, dist, here_s, gap);
    }
    float cos_t = sqrt(1.0 - (1.0 - V.y * V.y) / 1.777);
    float hit = gap >= 0.0 ? min(max(gap, 0.0), depth) : depth;
    // What stands close behind the water there is the inside of the model's own cut side.
    hit = mix(hit, depth, smoothstep(0.0, 0.4, rim) * smoothstep(0.1, 0.5, depth));
    float path = hit / max(cos_t, 0.05) + hit;
    float absorb = WP(0).w;
    float T = exp(-absorb * path);
    float deep_k = 1.0 - exp(-absorb * depth * 1.4);
    float open = mix(0.55, 1.0, shadow);
    float within = mix(0.55, 1.0, w_column_shadow(wp, V, min(hit, 1.6), L));
    vec3 light = w_body_light(key, L.y, within);
    vec3 shallow = WP(1).rgb;
    vec3 body = mix(shallow, WP(0).rgb, deep_k) * light;
    // Sun through the wave faces that lean towards the viewer.
    vec2 vh = normalize(V.xz + vec2(1e-5));
    float to_sun = max(dot(vh, -sun_h), 0.0);
    float face = clamp(dot(N.xz, vh) * 5.0 + 0.15, 0.0, 1.0);
    body += key * shallow * (WP(5).w * (0.02 + 0.10 * to_sun * to_sun) * face * within);

    // Grazing flanks catch more skylight, opposite flanks face the bed.
    float facing = dot(field.zw + laps.yz, L.xz * 2.0 - V.xz * 3.2);
    body *= 1.0 + facing / (1.0 + abs(facing) * 1.65);
    vec3 crests = vec3(0.0);
    if (WP(33).w > 0.0) {
        // Ripples in the body itself, for eyes too high above the water to catch its reflections.
        float lean = dot(ripple + wind_slope * 4.0, sun_h * 0.75 - vh * 0.65);
        body *= 1.0 + WP(33).w * 0.75 * lean / (1.0 + abs(lean));
        // Rollers show whichever way they run: light comes through a crest and little out of a trough.
        float roll = surf.x / max(WP(8).x, 1e-4);
        body *= 1.0 + WP(33).w * 0.7 * roll;
        crests = light * mix(shallow, vec3(1.0), 0.6)
               * (WP(33).w * (0.4 * smoothstep(0.55, 1.5, lean) + 0.12 * smoothstep(0.1, 0.6, roll + 0.12 * lean)));
    }

    // Glitter: a normalised lobe on the rippled normal that widens where ripples go below a pixel.
    vec3 glitter = vec3(0.0);
    if (WP(4).w > 0.0 && shadow > 0.001) {
        vec3 H = normalize(L + V);
        float nh = max(dot(N, H), 0.0);
        if (WP(42).y < 0.999) {
            float sh = mix(WP(4).z, 150.0, rough * smoothstep(0.05, 0.6, fp / max(WP(4).x, 1e-3)));
            float spec = min(pow(nh, sh) * (sh + 8.0) / 70.0, 3.0);
            // Seen from above, single facets would show as white blots.
            spec *= mix(1.0, 0.03, smoothstep(0.3, 0.7, V.y));
            glitter = key * (spec * 0.9 * WP(4).w * smoothstep(0.004, 0.05, 0.025 + ripple_amt) * shadow);
        }
        if (WP(42).y > 0.0) {
            // The disc of the sun on every facet, widened by how much the normal varies within a pixel.
            vec3 hx = DFDX(N);
            vec3 hy = DFDY(N);
            float width2 = min(0.00024 + 0.45 * (dot(hx, hx) + dot(hy, hy)), 1.0);
            float ggx = 1.0 + (width2 - 1.0) * nh * nh;
            float lobe = width2 / (3.14159265 * ggx * ggx);
            vec3 disc = key * (WP(4).w * shadow * min(6.0, 0.012 * lobe) * smoothstep(0.0, 0.1, L.y));
            glitter = mix(glitter, disc, WP(42).y);
        }
    }
    glitter += w_lamp_streaks(wp, V, R, ripple, max(rough, 0.35));

    float a = F + (1.0 - F) * (1.0 - T);
    vec3 c = (1.0 - F) * (1.0 - T) * body + F * refl;
    float clear = WP(42).x;
    if (clear > 0.0 && gap >= 0.0) {
        // Clear water takes the red out of what lies below before the rest, and glows less over
        // dark things, which throw little light back into it.
        vec3 pass = exp(-vec3(1.48, 0.74, 0.62) * (hit * absorb * (1.0 + 1.0 / cos_t))) * (1.0 - smoothstep(0.65, 2.5, hit));
        vec3 scatter = mix(shallow, WP(0).rgb, smoothstep(0.25, 2.45, hit)) * light;
        scatter = mix(scatter, body, smoothstep(1.6, 2.5, hit));
        float bounce = smoothstep(0.005, 0.23, dot(under.rgb, vec3(0.21, 0.72, 0.07)));
        vec3 seen = mix(scatter * mix(0.48, 1.0, bounce), under.rgb * 1.3, pass);
        // Dark things in the mirror image show strongly, bright sky hardly hides the bed.
        float om = 1.0 - ndv;
        float om2 = om * om;
        float mirror = w_sat(WP(5).z * (0.038 + 0.962 * (om2 * om2 * om)));
        float dark = 1.0 - smoothstep(0.025, 0.25, dot(refl, vec3(0.21, 0.72, 0.07)));
        mirror += dark * (1.0 - mirror) * 0.76 * smoothstep(1.0, 3.0, WP(5).z) * (in_mirror ? 1.0 : 0.0);
        c = mix(c + (1.0 - a) * under.rgb, mix(seen, refl, mirror), clear);
        a = 1.0;
    }
    // Drops catch the sky.
    c = mix(c, horizon * a, min(1.0, drops * 0.30));

    // Over the shelf the water keeps a pale sheet of its shallow colour.
    float near_bank = 1.0 - smoothstep(4.5, 9.0, sd);
    float sheet = near_bank * smoothstep(0.07, 0.52, V.y) * WP(12).x * WP(2).w;
    float shelf = smoothstep(WP(9).y - 0.7, WP(9).y + 0.55, depth);
    float veil = sheet * (0.16 + 0.25 * shelf) * smoothstep(0.0, 0.12, depth);
    c = mix(c, mix(WP(2).rgb, WP(0).rgb, shelf) * light, veil);
    a = mix(a, 1.0, veil);
    c += shallow * light * (surf.z * 0.15);

    // Light at night in the churn of a wake: sparks, not a lit sheet.
    vec3 glow = vec3(0.0);
    if (WP(14).y > 0.0) {
        float ga = DETAIL_GRAD(p / 1.3 + t * 0.05, dx / 1.3, dy / 1.3).z;
        float gb = DETAIL_GRAD(p / 0.47 - t * 0.03, dx / 0.47, dy / 0.47).z;
        glow = WP(30).rgb * (min(field.y, 1.0) * WP(14).y * (0.03 + 0.4 * smoothstep(0.42, 0.8, ga * 0.55 + gb * 0.45)));
    }
    c += glitter + glow + crests;
    a = w_sat(a + dot(glitter + glow, vec3(0.33)));

    // Foam: breaking crests, the waterline, riffles over shallow beds, what wakes leave, and the
    // water's edge on whatever stands in it. Compute foam_light lazily only when foam is present.
    vec3 foam_light = vec3(0.0);
    bool foam_light_ready = false;
    float far = 1.0 - smoothstep(60.0, 140.0, dist);
    float speed = length(flow);
    float contact = 0.0;
    if (WP(28).w > 0.0 && gap >= 0.0) {
        // On a shelving beach the ground itself is close under the surface. Only something that
        // stands clear of the mapped bed is an object.
        float object = max(smoothstep(0.3, 0.9, sd), smoothstep(0.035, 0.12, depth));
        object *= smoothstep(0.06, 0.16, depth + wp.y - w_level() - straight);
        contact = object * 0.68 * WP(28).w * (1.0 - smoothstep(0.015, 0.28, straight / max(V.y, 0.1))) * (1.0 - smoothstep(35.0, 55.0, dist));
        contact *= 0.85 + 0.17 * sin(dot(p, vec2(1.72, 1.16)) + 6.2831853 * WP(7).x) + 0.1 * surf.z;
    }
    float carry = WP(14).z;
    float still_lit = 1.0 - carry;
    if (carry > 0.0 && sd < WP(8).y && dist < 95.0) {
        // Foam that the breaking waves leave and the water carries.
        float known;
        vec4 moved = w_carried(p, known);
        float cover = mix(min(1.0, surf.z * 1.3), moved.x + moved.y * (1.0 - moved.x), known) * (1.0 - smoothstep(30.0, 95.0, dist));
        if (cover > 0.01) {
            foam_light = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * open) + w_lamp_diffuse(wp, N));
            foam_light_ready = true;
            vec2 torn = w_lace(p - moved.zw, dx, dy, cover, sun_h);
            float k = torn.x * carry * smoothstep(0.0, 0.02, depth) * smoothstep(0.0, 0.3, WP(9).x + 0.3 * surf.z);
            c = mix(c, foam_light * torn.y, k);
            a = mix(a, 1.0, k);
        }
    }
    float lip = still_lit * (1.0 - smoothstep(0.0, 0.25 + 0.42 * surf.z, sd));
    float riffle = smoothstep(0.08, 0.5, speed) * (1.0 - smoothstep(0.45, 1.5, depth));
    float d = max(lip * (0.24 + 0.36 * surf.w), still_lit * surf.z * 0.95) * WP(9).x;
    d = max(d, still_lit * surf.z * 0.55);
    d = max(d, riffle * 0.8 * WP(9).z);
    d = max(d, field.y * WP(9).z);
    d = max(d, contact);
    d = max(d, w_hull_foam(p, dx, dy));
    if (WP(51).y > 0.0 && WP(8).x > 0.0) {
        // Whitecaps on the tallest rollers, with a thin tail of foam behind them.
        float top = surf.x / WP(8).x + 0.05 * dot(ripple, vec2(0.7));
        d = max(d, WP(51).y * (0.85 * smoothstep(0.24, 0.52, top) + 0.22 * smoothstep(0.0, 0.3, top) * step(0.0, surf.y)));
    }
    d *= far * smoothstep(0.0, 0.03, depth);
    if (d > 0.01) {
        if (!foam_light_ready) {
            foam_light = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * open) + w_lamp_diffuse(wp, N));
            foam_light_ready = true;
        }
        d = pow(min(d, 1.0), WP(42).z);
        float cyc = t / 2.2;
        float p0 = fract(cyc);
        float w0 = 1.0 - abs(1.0 - 2.0 * p0);
        vec2 torn;
        if (speed > 0.02) {
            vec2 l0 = w_lace(p - flow * (p0 * 2.2) + floor(cyc) * vec2(0.71, 0.37), dx, dy, d, sun_h);
            vec2 l1 = w_lace(p - flow * (fract(p0 + 0.5) * 2.2) + floor(cyc + 0.5) * vec2(0.71, 0.37) + 0.9, dx, dy, d, sun_h);
            torn = mix(l1, l0, w0);
        } else {
            torn = w_lace(p + ripple * 0.02 - WP(3).xy * (t * 0.03), dx, dy, d, sun_h);
        }
        c = mix(c, foam_light * torn.y, torn.x);
        a = mix(a, 1.0, torn.x);
    }
    if (lap.share > 0.0 && lap.way < lap.range) {
        if (!foam_light_ready) {
            foam_light = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * open) + w_lamp_diffuse(wp, N));
            foam_light_ready = true;
        }
        // Light gathers under the crest of a ring and thins out under its trough.
        vec3 marks = w_lap_foam(p, lap, fp, dx, dy);
        c *= 1.0 - 0.36 * marks.z;
        float focus = laps.x * 9.0 - dot(laps.yz, sun_h) * 2.4;
        c *= 1.0 + focus / (1.0 + abs(focus) * 1.65);
        c = mix(c, foam_light * mix(shallow, vec3(0.8, 1.0, 1.0), 0.65) * a, 0.85 * marks.x);
        c = mix(c, foam_light, marks.y);
        a = mix(a, 1.0, marks.y);
    }
    if (trail.x + trail.y > 0.0) {
        if (!foam_light_ready) {
            foam_light = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * open) + w_lamp_diffuse(wp, N));
            foam_light_ready = true;
        }
        a = mix(a, 1.0, 0.62 * trail.y);
        c = mix(c, foam_light * mix(shallow, vec3(0.8, 1.0, 1.0), 0.45) * a, 0.62 * trail.y);
        a = mix(a, 1.0, 0.94 * trail.x);
        c = mix(c, foam_light * vec3(0.96, 1.0, 1.0) * a, 0.94 * trail.x);
    }

    vec3 fogged = max(w_fog_k(c / max(a, 1e-3), -V, dist, 0.0, L, key_raw), vec3(0.0));
    float edge = 1.0 - smoothstep(WP(15).x, WP(15).y, dist);
    a *= edge;
    color = vec4(fogged * a, a);
    // With refraction on, this pixel replaces what lies behind instead of blending over it.
    if (WP(13).z > 0.0) color = vec4(color.rgb + (1.0 - a) * under.rgb, 1.0);
    // Screen-space reflections use a calmer normal: the full ripple breaks them into dots.
    out_n = normalize(mix(vec3(0.0, 1.0, 0.0), N, 0.35 * exp(-dist * 0.02)));
    float glass = smoothstep(0.86, 0.97, WP(27).x);
    float mirrored = in_mirror ? 0.0 : mix(0.5, 0.86, glass * (1.0 - w_sat(d * 2.0)));
    rough_refl = vec2(mix(0.03, 0.2, rough), mirrored);
}

// --- Beach ---

// Wets the sand, lays the running film and its foam over it, and lights the bed below the water.
// `albedo` is the dry ground.
vec3 w_shore(vec3 wp, vec3 N, vec3 albedo, vec3 eye, float shadow, OUT(vec2) rough_refl) {
    vec2 p = wp.xz + w_origin();
    float rise = wp.y - w_level();
    vec2 dx = DFDX(p);
    vec2 dy = DFDY(p);
    vec3 to_eye = eye - wp;
    float dist = length(to_eye);
    vec3 V = to_eye / max(dist, 1e-4);
    vec3 key_raw;
    vec3 L = w_key_dir(key_raw);
    vec3 key = key_raw * smoothstep(-0.02, 0.06, L.y);
    vec2 sun_h = normalize(L.xz + vec2(1e-5));
    float fine = 1.0 - smoothstep(12.0, 45.0, dist);

    // Dry ground: broad mottling, wind ripples and grain (skip grain/speck fetches when sandy*fine == 0).
    vec4 broad = DETAIL_GRAD(p / 9.0, dx / 9.0, dy / 9.0);
    float sandy = WP(13).w;
    albedo *= 0.86 + 0.28 * broad.z;
    vec2 bump = vec2(0.0);
    float sf = sandy * fine;
    if (sf > 0.001) {
        vec4 grain = DETAIL_GRAD(p / 0.7, dx / 0.7, dy / 0.7);
        vec4 speck = DETAIL_GRAD(w_turn(p) / 0.23, w_turn(dx) / 0.23, w_turn(dy) / 0.23);
        albedo *= 1.0 + sf * (0.22 * (speck.w - 0.5) + 0.10 * grain.x);
        bump = (grain.xy * 0.10 + broad.xy * 0.10) * sf;
    }

    vec4 bank = w_map(p);
    float sd = bank.y;
    float height = max(0.0, rise);
    float under = max(0.0, -rise);
    float cover = 0.0;
    float damp = smoothstep(0.02, 0.0, rise);
    float thick = 0.0;
    float lace = 0.0;
    float ahead = 0.0;
    float ashore = max(0.0, -sd);
    float inland = ashore;
    float rain = WP(6).z * (1.0 - smoothstep(35.0, 70.0, dist));
    float run = WP(8).z;
    float flatness = smoothstep(0.80, 0.985, N.y);
    if (run > 0.0 && rise > -0.35 && rise < 0.3 && WP(12).x > 0.5) {
        vec4 fleck = DETAIL_GRAD(p / 2.8, dx / 2.8, dy / 2.8);
        float limit = max(0.0001, WP(9).w * flatness);
        float dry = max(max(0.0, -sd) * smoothstep(0.0, 0.025, height), height * run / limit);
        float lacy = 0.89 + 0.24 * fleck.z + 0.09 * fleck.w;
        inland = max(dry / lacy, ashore);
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
            float reach = bf.x * lacy - max(dry, ashore) + under * 6.0;
            float peak = max(bf.z, 1e-4);
            float turned = (1.0 - 0.7 * min(1.0, age / peak)) * (1.0 - smoothstep(0.6, 1.05, age / peak));
            ahead = max(ahead, cv * smoothstep(0.0, 0.065, reach) * (1.0 - smoothstep(0.06, 0.3, reach)) * turned);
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
        float above = smoothstep(-0.02, 0.0, rise);
        cover *= mix(1.0, margin, above);
        damp *= mix(1.0, margin, above);
        lace *= margin * above;
        ahead *= margin;
    }

    float dry_side = smoothstep(-0.02, 0.0, rise);

    // Lit ground, darkened where it is wet.
    float wet = max(max(damp, cover), 0.9 * rain * dry_side);
    vec3 n = normalize(vec3(N.x - bump.x * (1.0 - cover), N.y, N.z - bump.y * (1.0 - cover)));
    float ndl = max(dot(n, L), 0.0);
    float caust = under > 0.0 ? w_caustics(p - L.xz * (under / max(L.y, 0.3)), dx, dy)
                                * smoothstep(0.03, 0.35, under) * exp(-under * 0.55) * WP(14).w : 0.0;
    vec3 ambient = mix(FRAME(atmo_gnd_amb_bloom).rgb, w_sky_fill(), n.y * 0.5 + 0.5);
    vec3 sun_lit = key * (ndl * shadow / 3.14159265);
    vec3 lamps = w_lamp_diffuse(wp, n);
    vec3 ground = albedo * (1.0 - 0.42 * wet) * (ambient + sun_lit * (1.0 + 1.5 * caust) + lamps);

    // The film: a thin wedge of shallow water with the sky in it (skipped on dry ground).
    vec3 c = ground;
    float carry = WP(14).z;
    lace *= 1.0 - carry;
    bool need_rip = (wet > 0.001 && dry_side > 0.001) || lace > 0.01;
    vec2 rip = need_rip ? DETAIL_GRAD(p / 4.5 + WP(7).x * vec2(0.16, -0.23), dx / 4.5, dy / 4.5).xy : vec2(0.0);
    if (wet > 0.001 && dry_side > 0.001) {
        vec3 film_n = normalize(vec3(-0.12 * rip.x, 1.0, -0.12 * rip.y));
        vec3 R = reflect(-V, film_n);
        R.y = abs(R.y);
        vec3 sky = min(SKY_REFLECTION(R, 0.15), vec3(4.0));
        float ft = 1.0 - w_sat(dot(V, film_n));
        float ft2 = ft * ft;
        float fres = 0.02 + 0.75 * (ft2 * ft2);
        vec3 light = w_body_light(key, L.y, mix(0.55, 1.0, shadow));
        vec3 film = mix(mix(ground, WP(2).rgb * light, 0.30 * thick), sky, fres);
        c = mix(ground, film, cover * dry_side);
        c = mix(c, sky, wet * (1.0 - cover) * fres * 0.45 * dry_side);
        float align_sun = w_sat(dot(R, L));
        if (align_sun > 0.65) {
            c += key * ((pow(align_sun, 48.0) * 0.05 + pow(align_sun, 340.0) * 0.5 * cover) * wet * shadow * dry_side);
        }
    }
    bool do_carry = carry > 0.0 && run > 0.0 && rise > -0.05 && rise < 0.3 && dist < 95.0;
    if (do_carry || lace > 0.01) {
        vec3 foam_light = WP(26).rgb * (w_sky_fill() * 1.05 + key * ((0.10 + 0.30 * max(L.y, 0.0)) * shadow) + lamps);
        if (do_carry) {
            // Foam that the bores bring in, carried with the film and left behind when it drains.
            float known;
            vec4 moved = w_carried(p - w_seaward(p) * (inland - ashore), known);
            float over = max(cover, 1.0 - smoothstep(-0.004, 0.0, rise));
            float d = max(moved.x * over, ahead);
            d = mix(ahead, d + moved.y * (1.0 - d) * max(over, damp), known);
            float here;
            vec2 torn = w_lace(p - w_carried(p, here).zw, dx, dy, w_sat(d), sun_h);
            c = mix(c, foam_light * torn.y, torn.x * dry_side * carry * w_sat(WP(9).x * 2.5));
        }
        if (lace > 0.01) {
            vec2 torn = w_lace(p + rip * 0.013, dx, dy, w_sat(lace * 1.1), sun_h);
            c = mix(c, foam_light * torn.y, torn.x * w_sat(WP(9).x * 1.4));
        }
    }

    float sheen = max(cover, 0.6 * rain);
    rough_refl = vec2(mix(0.9, 0.16, sheen * dry_side), 0.40 * sheen * dry_side);
    return max(w_fog_k(c, -V, dist, wp.y, L, key_raw), vec3(0.0));
}
