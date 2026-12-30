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

layout(set = 0, binding = 1) uniform sampler2D u_shadow_map;
layout(set = 0, binding = 2) uniform sampler2D u_point_shadow_atlas;
layout(set = 0, binding = 3) uniform samplerCube u_env_cube;
layout(set = 0, binding = 4) uniform sampler2DArray u_pbr_albedo;
layout(set = 0, binding = 5) uniform sampler2DArray u_pbr_ormh;
layout(set = 1, binding = 0) uniform sampler2D u_albedo_tex;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec4 v_base_color;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in vec4 v_mat;
layout(location = 5) in vec4 v_light_clip;
layout(location = 6) flat in uint v_flags;

layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_nr;

const float PI = 3.14159265359;
const float GOLDEN_ANGLE = 2.39996322973;

const uint MAT_DEFAULT       = 0u;
const uint MAT_TRAVERTINE    = 1u;
const uint MAT_FLAGSTONE     = 2u;
const uint MAT_WATER         = 3u;
const uint MAT_BRUSHED_GOLD  = 4u;
const uint MAT_WROUGHT_IRON  = 5u;
const uint MAT_FOLIAGE       = 6u;
const uint MAT_FROSTED_GLASS = 7u;
const uint MAT_WOOD          = 8u;
const uint MAT_TERRACOTTA    = 9u;
const uint MAT_CASTLE_WALL   = 12u;
const uint MAT_COBBLES       = 13u;

// Specialization mode: 0 = full (all materials incl. MAT_WATER), 1 = simple lit (MAT_DEFAULT),
// 2 = unlit, 3 = lit PBR excluding MAT_WATER, 4 = lit scanned-PBR only (strips procedural fallback).
layout(constant_id = 0) const uint kPipeMode = 0u;

#include "scene3d_common.glsl"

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

// Smooth Voronoi edge interference caustic pattern (exact Metal parity)
float caustic_voronoi(vec2 p) {
    vec2 n = floor(p);
    vec2 f = fract(p);
    float md1 = 8.0;
    float md2 = 8.0;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            vec2 g = vec2(float(i), float(j));
            vec2 c = n + g;
            vec2 o = vec2(hash21(c), hash21(c + vec2(37.2, 17.9)));
            vec2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    float edge = sqrt(md2) - sqrt(md1);
    return pow(clamp(1.0 - edge * 2.15, 0.0, 1.0), 2.8);
}

float eval_water_caustics(vec2 xz, float t) {
    vec2 p1 = xz * 2.55 + vec2(t * 0.24, -t * 0.19);
    p1 += 0.14 * vec2(sin(xz.y * 3.1 + t * 1.4), cos(xz.x * 2.9 - t * 1.2));
    vec2 p2 = xz * 3.75 + vec2(-t * 0.21, t * 0.27);
    p2 += 0.11 * vec2(cos(xz.y * 4.2 - t * 1.6), sin(xz.x * 3.8 + t * 1.5));
    float c1 = caustic_voronoi(p1);
    float c2 = caustic_voronoi(p2);
    return clamp((c1 + c2) * 0.55 + (c1 * c2) * 1.35, 0.0, 1.85);
}

// World-space surface-gradient bump perturbation (exact Metal parity, zero dFdx/dFdy quad aliasing!)
vec3 apply_world_grad_normal(vec3 N, vec3 grad, float strength) {
    vec3 grad_t = grad - N * dot(grad, N);
    float g_len = length(grad_t);
    if (g_len > 1.35) grad_t *= (1.35 / g_len);
    return safe_normalize(N - grad_t * strength, N);
}

// --- Pure World-Space Procedural Height Functions (exact Metal v8 parity) ---

float travertine_height(vec3 p, vec3 an) {
    vec2 st;
    if (an.y >= 0.72) {
        st = p.xz / vec2(1.20, 0.85);
    } else if (an.z >= an.x) {
        st = vec2(p.x / 1.20, p.y / 0.55);
    } else {
        st = vec2(p.z / 1.20, p.y / 0.55);
    }
    float row = floor(st.y);
    vec2 b_uv = vec2(st.x + fract(row * 0.5) * 0.5, st.y);
    vec2 bf = fract(b_uv);
    float edge_m = min(min(bf.x, 1.0 - bf.x) * 1.20, min(bf.y, 1.0 - bf.y) * 0.55);
    float mortar = 1.0 - smoothstep(0.008, 0.026, edge_m);
    float bevel = smoothstep(0.016, 0.050, edge_m);
    float vein = fbm3_3d(p * vec3(1.1, 4.6, 1.1));
    float pores = smoothstep(0.66, 0.84, vnoise3(p * 12.0 + vec3(vein * 1.1)));
    return bevel * 0.018 - mortar * 0.022 - pores * 0.007 + (vein - 0.5) * 0.006;
}

float flagstone_height(vec2 xz) {
    vec2 warp = vec2(vnoise2(xz * 1.3) - 0.5, vnoise2(xz * 1.3 + vec2(9.1, 4.7)) - 0.5) * 0.032;
    vec2 st = (xz + warp) / 1.40;
    float row = floor(st.y);
    vec2 p_uv = vec2(st.x + fract(row * 0.5) * 0.5, st.y);
    vec2 pf = fract(p_uv);
    float edge_m = min(min(pf.x, 1.0 - pf.x), min(pf.y, 1.0 - pf.y)) * 1.40;
    float mortar = 1.0 - smoothstep(0.010, 0.030, edge_m);
    float grain = fbm3_2d(xz * 2.8);
    return (1.0 - mortar) * 0.020 + (grain - 0.5) * 0.007;
}

float gold_brush_height(vec3 p) {
    float b1 = vnoise3(p * vec3(26.0, 4.5, 26.0));
    float b2 = vnoise3(p * vec3(12.0, 2.5, 12.0));
    return (b1 * 0.60 + b2 * 0.40) * 0.006;
}

float iron_dimple_height(vec3 p) {
    return (vnoise3(p * 18.0) * 0.68 + vnoise3(p * 38.0) * 0.32) * 0.010;
}

float foliage_leaf_height(vec3 p) {
    return fbm3_3d(p * 3.6) * 0.024 + vnoise3(p * 14.0) * 0.015;
}

float wood_plank_height(vec3 p) {
    float plank_id = floor(p.z * 6.0 + p.x * 0.25);
    float plank_f = fract(p.z * 6.0 + p.x * 0.25);
    float seam = 1.0 - smoothstep(0.018, 0.056, min(plank_f, 1.0 - plank_f));
    float warp = fbm3_3d(p * vec3(1.5, 4.5, 4.5)) * 4.5;
    float rings = 0.5 + 0.5 * sin(p.x * 4.0 + p.y * 24.0 + p.z * 16.0 + warp + plank_id * 2.1);
    return rings * 0.009 - seam * 0.018;
}

float terracotta_height(vec3 p) {
    return fbm3_3d(p * 5.2) * 0.008 + vnoise3(p * 20.0) * 0.003;
}

// Analytical 6-wave + radial + 4 fountain jet splash ripple rings (exact Metal v5 parity, <= 0.062 max tilt)
vec3 eval_water_normal(vec3 wp, vec3 N_base, float t) {
    if (N_base.y < 0.5) return N_base;
    const vec2 dirs[6] = vec2[6](
        vec2( 0.866,  0.500),
        vec2(-0.616,  0.788),
        vec2( 0.342, -0.940),
        vec2(-0.927, -0.375),
        vec2( 0.174,  0.985),
        vec2(-0.766,  0.643)
    );
    const float freqs[6] = float[6]( 3.4, 5.6, 8.6, 12.4, 16.8, 22.0 );
    const float spds[6]  = float[6]( 1.4, 1.9, 2.5,  3.1,  3.7,  4.4 );
    const float amps[6]  = float[6]( 0.0046, 0.0028, 0.0017, 0.0011, 0.0007, 0.00045 );
    vec2 grad = vec2(0.0);
    for (int i = 0; i < 6; i++) {
        float ph = dot(wp.xz, dirs[i]) * freqs[i] + t * spds[i];
        grad += dirs[i] * (cos(ph) * freqs[i] * amps[i]);
    }
    float r_c = length(wp.xz);
    if (r_c > 1e-4) {
        vec2 r_dir = wp.xz / r_c;
        float r_ph = r_c * 10.5 - t * 3.1;
        float r_env = exp(-r_c * 0.42);
        grad += r_dir * (cos(r_ph) * 10.5 * 0.0024 * r_env);
    }
    // Concentric expanding water ripple rings centered around the 4 fountain jet splash points
    const vec2 jet_pts[4] = vec2[4](
        vec2( 1.05,  0.0),
        vec2(-1.05,  0.0),
        vec2( 0.0,   1.05),
        vec2( 0.0,  -1.05)
    );
    for (int j = 0; j < 4; j++) {
        vec2 dv = wp.xz - jet_pts[j];
        float rj = length(dv);
        if (rj > 0.015 && rj < 1.85) {
            float r_env = exp(-rj * 2.15) * smoothstep(0.015, 0.09, rj);
            float j_ph = rj * 22.0 - t * 6.2 + float(j) * 1.570796;
            grad += (dv / rj) * (cos(j_ph) * 22.0 * 0.00145 * r_env);
        }
    }
    vec2 tilt = grad * 0.55;
    float t_len = length(tilt);
    if (t_len > 0.062) tilt *= (0.062 / t_len);
    return normalize(vec3(-tilt.x, 1.0, -tilt.y));
}

float D_GGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

// Combined G_Smith / (4 * NdotV * NdotL): cancels NdotV * NdotL identically
float Vis_SchlickGGX(float NdotV, float NdotL, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    float one_m_k = 1.0 - k;
    return 0.25 / max((NdotV * one_m_k + k) * (NdotL * one_m_k + k), 1e-6);
}

vec3 F_Schlick(float cosTheta, vec3 F0) {
    float t = clamp(1.0 - cosTheta, 0.0, 1.0);
    float t2 = t * t;
    return F0 + (1.0 - F0) * (t2 * t2 * t);
}

vec3 F_SchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    float t = clamp(1.0 - cosTheta, 0.0, 1.0);
    float t2 = t * t;
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * (t2 * t2 * t);
}

// Lagarde specular occlusion (kills specular IBL light leaks in shadowed stone & metal crevices)
float compute_spec_ao(float NdotV, float ao, float roughness) {
    return clamp(pow(max(NdotV + ao, 1e-4), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

vec3 eval_pbr_light(
    vec3 N, vec3 V, vec3 L, vec3 radiance,
    vec3 albedo, float roughness, float metallic, vec3 F0,
    float spec_scale
) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NdotV = max(dot(N, V), 1e-4);
    vec3 H = safe_normalize(L + V, N);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float D = D_GGX(NdotH, roughness);
    float Vis = Vis_SchlickGGX(NdotV, NdotL, roughness);
    vec3 F = F_Schlick(HdotV, F0);

    vec3 spec_brdf = min((D * Vis) * F, vec3(12.0)) * spec_scale;
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo * (1.0 / PI) + spec_brdf) * (radiance * NdotL);
}

// Brian Karis Representative-Point Sphere Area Light PBR (exact Metal parity)
vec3 eval_pbr_sphere_point_light(
    vec3 N, vec3 V, vec3 R, vec3 to_l, float dist, vec3 pL, vec3 radiance,
    vec3 albedo, float roughness, float metallic, vec3 F0, float light_r
) {
    float NdotV = max(dot(N, V), 1e-4);
    float NdotL_d = max(dot(N, pL), 0.0);

    vec3 diff = vec3(0.0);
    if (NdotL_d > 0.0) {
        vec3 H_d = safe_normalize(pL + V, N);
        vec3 F_d = F_Schlick(max(dot(H_d, V), 0.0), F0);
        vec3 kD = (vec3(1.0) - F_d) * (1.0 - metallic);
        diff = (kD * albedo * (1.0 / PI)) * NdotL_d;
    }

    vec3 centerToRay = dot(to_l, R) * R - to_l;
    vec3 closest = to_l + centerToRay * clamp(light_r / max(length(centerToRay), 1e-4), 0.0, 1.0);
    vec3 spec_L = safe_normalize(closest, pL);
    float NdotL_s = max(dot(N, spec_L), 0.0);

    vec3 spec = vec3(0.0);
    if (NdotL_s > 0.0) {
        float alpha_prime = clamp(roughness + light_r / (2.0 * max(dist, 0.2)), 0.05, 1.0);
        vec3 H_s = safe_normalize(spec_L + V, N);
        float NdotH = max(dot(N, H_s), 0.0);
        float HdotV = max(dot(H_s, V), 0.0);
        float D = D_GGX(NdotH, alpha_prime);
        float Vis = Vis_SchlickGGX(NdotV, NdotL_s, alpha_prime);
        vec3 F_s = F_Schlick(HdotV, F0);
        vec3 spec_brdf = min((D * Vis) * F_s, vec3(12.0));
        spec = spec_brdf * NdotL_s;
    }
    return (diff + spec) * radiance;
}

vec3 eval_foliage_sss(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float sh) {
    float wrap_ndl = max((dot(N, L) + 0.38) * (1.0 / 1.38), 0.0);
    float bv = clamp(dot(V, -L), 0.0, 1.0);
    float back = bv * bv * bv;
    vec3 sss_tint = albedo * vec3(1.38, 1.48, 0.52);
    return sss_tint * radiance * (0.20 * wrap_ndl * sh + 0.68 * back * mix(0.28, 1.0, sh));
}

const vec2 kVogel12[12] = vec2[12](
    vec2(+0.204124, +0.000000), vec2(-0.260699, +0.238822), vec2(+0.039904, -0.454688), vec2(+0.328595, +0.428593),
    vec2(-0.603011, -0.106664), vec2(+0.571225, -0.363367), vec2(-0.191064, +0.710747), vec2(-0.364379, -0.701590),
    vec2(+0.790557, +0.288710), vec2(-0.822442, +0.339492), vec2(+0.396472, -0.847237), vec2(+0.292982, +0.934074)
);

const vec2 kVogel4[4] = vec2[4](
    vec2(+0.353553, +0.000000), vec2(-0.451544, +0.413652), vec2(+0.069116, -0.787542), vec2(+0.569142, +0.742346)
);

// Pass 2: 4x6 Omnidirectional Point-Light Cube Shadow Atlas (2304x1536, 384x384 per tile)
// Exact Metal v5 parity: near_p = 0.18, constant 0.032m major-axis bias, 12-tap rotated Vogel-disk PCF
float sample_point_shadow(int li, vec3 world_pos, vec3 N, vec3 light_pos, float radius) {
    if ((v_flags & 8u) == 0u || (v_flags & 128u) == 0u) return 1.0;
    vec3 d = (world_pos + N * 0.028) - light_pos;
    vec3 ad = abs(d);
    int face;
    float ma, sc, tc;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        ma = ad.x;
        if (d.x >= 0.0) { face = 0; sc =  d.z; tc = -d.y; }
        else            { face = 1; sc = -d.z; tc = -d.y; }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        ma = ad.y;
        if (d.y >= 0.0) { face = 2; sc =  d.x; tc = -d.z; }
        else            { face = 3; sc =  d.x; tc =  d.z; }
    } else {
        ma = ad.z;
        if (d.z >= 0.0) { face = 4; sc = -d.x; tc = -d.y; }
        else            { face = 5; sc =  d.x; tc = -d.y; }
    }

    float near_p = 0.18;
    float far_p = max(radius, 1.0);
    if (ma <= near_p || ma >= far_p) return 1.0;

    // Constant world-space receiver bias (0.032m along major axis — exact Metal v5 parity)
    float ma_biased = max(ma - 0.032, near_p + 1e-4);
    float ref_z = (far_p * (ma_biased - near_p)) / max((far_p - near_p) * ma_biased, 1e-5);

    vec2 face_uv = clamp(vec2(sc, tc) / ma * 0.5 + 0.5, vec2(0.0013), vec2(0.9987));
    vec2 tile_size = vec2(1.0 / 6.0, 1.0 / 4.0);
    vec2 tile_min = vec2(float(face), float(li)) * tile_size;
    vec2 base_uv = tile_min + face_uv * tile_size;
    vec2 tile_tex = vec2(1.0 / 2304.0, 1.0 / 1536.0);
    vec2 clamp_lo = tile_min + tile_tex * 0.5;
    vec2 clamp_hi = tile_min + tile_size - tile_tex * 0.5;

    float a = ign_noise(gl_FragCoord.xy + vec2(float(li) * 19.3, 7.1)) * (2.0 * PI);
    float ca = cos(a);
    float sa = sin(a);
    vec2 pcf_rad = tile_tex * mix(0.55, 2.20, clamp(ma * (1.0 / 7.5), 0.0, 1.0));
    mat2 rot_p = mat2(ca * pcf_rad.x, sa * pcf_rad.y, -sa * pcf_rad.x, ca * pcf_rad.y);
    float vis = 0.0;
    if (simple_shading()) {
        for (int k = 0; k < 4; k++) {
            float sd = texture(u_point_shadow_atlas, clamp(base_uv + rot_p * kVogel4[k], clamp_lo, clamp_hi)).r;
            vis += (ref_z <= sd) ? 1.0 : 0.0;
        }
        return vis * 0.25;
    }
    for (int k = 0; k < 12; k++) {
        float sd = texture(u_point_shadow_atlas, clamp(base_uv + rot_p * kVogel12[k], clamp_lo, clamp_hi)).r;
        vis += (ref_z <= sd) ? 1.0 : 0.0;
    }
    return vis * (1.0 / 12.0);
}

// Pass 3: Box-Projected Parallax Correction against courtyard bounds (-13,-0.2,-13)..(13,11,13)
vec3 box_project_dir(vec3 world_pos, vec3 R) {
    const vec3 bmin = vec3(-13.0, -0.2, -13.0);
    const vec3 bmax = vec3( 13.0, 11.0,  13.0);
    const vec3 probe = vec3(0.0, 2.25, 0.0);
    vec3 safe_r = mix(R, vec3(1e-5), lessThan(abs(R), vec3(1e-5)));
    vec3 inv_r = 1.0 / safe_r;
    vec3 t1 = (bmax - world_pos) * inv_r;
    vec3 t2 = (bmin - world_pos) * inv_r;
    vec3 tmax = max(t1, t2);
    float t = max(min(min(tmax.x, tmax.y), tmax.z), 0.1);
    vec3 hit = world_pos + R * t;
    return safe_normalize(hit - probe, R);
}

// Analytic volumetric lantern air scattering (exact parity with sky.frag & Metal)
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
        float integral = max(atan(max_dist * s, s * s - t_c * (max_dist - t_c)), 0.0) / max(s, 0.14);
        float env = exp(-d_perp * 2.65);
        acc += ci.rgb * (ci.w * integral * env * 0.0072 * night_boost);
    }
    return acc;
}

// Procedural Material Library (mat_id 1..9 — 1:1 exact parity with Metal v8 eval_procedural_material)
void eval_procedural_material(
    uint mat_id, vec3 wp, float cam_dist, float cloud_time, float emissive,
    inout vec3 N, inout vec3 albedo, inout float roughness,
    inout float metallic, inout vec3 F0
) {
    float dist_fade = 1.0 / (1.0 + cam_dist * 0.032);
    const float e = 0.012;
    const vec3 k0 = vec3( 1.0, -1.0, -1.0);
    const vec3 k1 = vec3(-1.0, -1.0,  1.0);
    const vec3 k2 = vec3(-1.0,  1.0, -1.0);
    const vec3 k3 = vec3( 1.0,  1.0,  1.0);

    if (mat_id == MAT_TRAVERTINE) {
        // MAT_TRAVERTINE: Mediterranean limestone/travertine ashlar blocks + macro weathering + capillary wet meniscus
        vec3 an = abs(N);
        vec2 st;
        if (an.y >= 0.72) {
            st = wp.xz / vec2(1.20, 0.85);
        } else if (an.z >= an.x) {
            st = vec2(wp.x / 1.20, wp.y / 0.55);
        } else {
            st = vec2(wp.z / 1.20, wp.y / 0.55);
        }
        float row = floor(st.y);
        vec2 b_uv = vec2(st.x + fract(row * 0.5) * 0.5, st.y);
        vec2 bid = floor(b_uv);
        vec2 bf = fract(b_uv);
        float edge_x = min(bf.x, 1.0 - bf.x) * 1.20;
        float edge_y = min(bf.y, 1.0 - bf.y) * 0.55;
        float edge_m = min(edge_x, edge_y);
        float mortar = 1.0 - smoothstep(0.008, 0.026, edge_m);
        float bevel = smoothstep(0.016, 0.050, edge_m);
        float bevel_rim = smoothstep(0.012, 0.028, edge_m) * (1.0 - smoothstep(0.030, 0.062, edge_m));

        float blk_rnd = hash21(bid + vec2(19.3, 7.7));
        float blk_temp = hash21(bid + vec2(43.1, 29.3));
        float vein = fbm3_3d(wp * vec3(1.1, 4.6, 1.1) + vec3(blk_rnd * 4.0, 0.0, blk_rnd * 2.5));
        float pores = smoothstep(0.66, 0.84, vnoise3(wp * 12.0 + vec3(vein * 1.1)));
        float fine = vnoise3(wp * 24.0);

        // +-12% per-block warm/cool travertine tone variance + macro weathering + ground dirt gradient
        vec3 block_chroma = mix(vec3(0.94, 0.97, 1.04), vec3(1.06, 1.01, 0.93), blk_temp);
        vec3 block_tint = block_chroma * mix(0.88, 1.12, blk_rnd);
        vec3 vein_tint = mix(vec3(0.88, 0.85, 0.80), vec3(1.08, 1.05, 0.99), vein);
        float weather = fbm3_3d(wp * 0.48 + vec3(5.2, 1.7, 8.9));
        albedo *= block_tint * vein_tint * mix(0.91, 1.06, weather);
        albedo *= mix(1.0, 0.72, pores * 0.65);
        albedo *= mix(1.0, 0.26, mortar);
        albedo *= mix(0.90, 1.03, bevel);
        albedo *= (1.0 + bevel_rim * 0.07);

        roughness = clamp(mix(0.42, 0.84, 0.35 * (1.0 - vein) + 0.25 * pores + 0.15 * fine + 0.25 * weather), 0.42, 0.84);
        roughness = mix(roughness, 0.90, mortar);

        // Unmistakable wet stone on inner basin curb, 36cm pedestal capillary zone & patio step seam
        float wet_band = 0.0;
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.26 && wp.y > 0.34 && wp.y < 0.58) {
            float w_noise = (vnoise3(wp * 5.8) - 0.5) * 0.045;
            float wy = wp.y + w_noise;
            float waterline = smoothstep(0.34, 0.39, wp.y) * (1.0 - smoothstep(0.50, 0.56, wy));
            float wxz = 1.0 - smoothstep(1.96, 2.10, box_r);
            // Upright faces only. The rim's top lies level, so a limit in height would fall to either side
            // of it from pixel to pixel.
            wet_band = max(wet_band, waterline * wxz * (1.0 - smoothstep(0.35, 0.70, N.y)));
        }
        float ped_r = length(wp.xz);
        if (ped_r < 0.78 && wp.y > 0.42 && wp.y < 0.84) {
            float ped_noise = (fbm3_3d(wp * 6.2) - 0.5) * 0.11;
            float ped_y = smoothstep(0.42, 0.46, wp.y) * (1.0 - smoothstep(0.68, 0.84, wp.y + ped_noise));
            float ped_rad = 1.0 - smoothstep(0.64, 0.78, ped_r);
            wet_band = max(wet_band, ped_y * ped_rad);
        }
        if (box_r < 2.85 && wp.y < 0.16) {
            float seam_noise = mix(0.65, 1.0, vnoise2(wp.xz * 3.2));
            float seam_xz = 1.0 - smoothstep(2.48, 2.85, box_r);
            float seam_y = 1.0 - smoothstep(0.02, 0.16, wp.y);
            wet_band = max(wet_band, seam_xz * seam_y * seam_noise * 0.78);
        }

        // Subtle damp/dirt darkening gradient near the ground (y < 0.75m, 0.86x modulated by low-freq FBM)
        float gnd_dirt = (1.0 - smoothstep(0.0, 0.75, wp.y)) * mix(0.55, 1.0, weather) * (1.0 - wet_band);
        albedo *= mix(1.0, 0.86, gnd_dirt);
        roughness = mix(roughness, min(roughness + 0.08, 0.92), gnd_dirt * 0.60);

        if (wet_band > 0.001) {
            albedo *= mix(1.0, 0.34, wet_band);
            roughness = mix(roughness, 0.055, wet_band);
            F0 = mix(F0, vec3(0.036), wet_band);
        }

        vec3 grad = (k0 * travertine_height(wp + k0 * e, an) +
                     k1 * travertine_height(wp + k1 * e, an) +
                     k2 * travertine_height(wp + k2 * e, an) +
                     k3 * travertine_height(wp + k3 * e, an)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.58 * dist_fade * (1.0 - 0.55 * wet_band));
    } else if (mat_id == MAT_FLAGSTONE) {
        // MAT_FLAGSTONE: weathered limestone pavers with per-slab tilt normals, +-10% variation & localized puddles
        vec2 warp = vec2(vnoise2(wp.xz * 1.3) - 0.5, vnoise2(wp.xz * 1.3 + vec2(9.1, 4.7)) - 0.5) * 0.032;
        vec2 st = (wp.xz + warp) / 1.40;
        float row = floor(st.y);
        vec2 p_uv = vec2(st.x + fract(row * 0.5) * 0.5, st.y);
        vec2 pid = floor(p_uv);
        vec2 pf = fract(p_uv);
        float edge_m = min(min(pf.x, 1.0 - pf.x), min(pf.y, 1.0 - pf.y)) * 1.40;
        float mortar = 1.0 - smoothstep(0.010, 0.030, edge_m);
        float edge_wear = (1.0 - smoothstep(0.025, 0.105, edge_m)) * (1.0 - mortar);

        float prnd = hash21(pid + vec2(3.7, 11.9));
        float prnd2 = hash21(pid + vec2(19.1, 5.3));
        float prnd3 = hash21(pid + vec2(31.7, 17.3));
        float prnd4 = hash21(pid + vec2(11.3, 41.9));
        float grain = fbm3_2d(wp.xz * 2.8 + vec2(prnd * 5.0, prnd * 3.0));
        float grit = vnoise2(wp.xz * 16.0);

        // Per-slab +-10% albedo & warm/cool limestone variation + darker recessed mortar (0.26x)
        vec3 warm_cool = mix(vec3(0.94, 0.97, 1.04), vec3(1.06, 1.01, 0.94), prnd2);
        float slab_luma = mix(0.90, 1.10, prnd);
        float wear_patch = fbm3_2d(wp.xz * 0.55 + vec2(-3.1, 6.4));
        albedo *= warm_cool * slab_luma * mix(0.92, 1.07, grain);
        albedo = mix(albedo, albedo * 1.06 + vec3(0.008), edge_wear * 0.25);
        albedo *= mix(1.0, 0.26, mortar);

        // Restrict damp stone & specular puddles strictly to the fountain splash perimeter (fnt_dist < 3.55m)
        float horiz_mask = smoothstep(0.68, 0.92, N.y);
        float fnt_dist = length(wp.xz);
        float range_mask = (fnt_dist < 3.55) ? ((1.0 - smoothstep(2.55, 3.65, fnt_dist)) * horiz_mask) : 0.0;
        float puddle_mask = 0.0;
        float damp_rim = 0.0;
        if (range_mask > 0.001) {
            float puddle_noise = fbm3_2d(wp.xz * 0.48 + vec2(4.7, -2.3)) * 1.142857
                               + (1.0 - smoothstep(2.45, 3.55, fnt_dist)) * 0.16;
            puddle_mask = smoothstep(0.74, 0.80, puddle_noise) * range_mask;
            damp_rim = smoothstep(0.66, 0.76, puddle_noise) * range_mask;
        }

        // Weathered limestone roughness breakup (0.46..0.86); localized splash puddles drop to 0.055 & wet albedo
        float r_mix = clamp(0.32 * (1.0 - grain) + 0.28 * grit + 0.20 * wear_patch + 0.20 * prnd, 0.0, 1.0);
        float dry_rough = clamp(mix(0.46, 0.86, smoothstep(0.08, 0.90, r_mix)), 0.46, 0.86);
        dry_rough = mix(dry_rough, 0.92, mortar);
        albedo *= mix(1.0, 0.48, damp_rim);
        roughness = mix(dry_rough, 0.055, puddle_mask);
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.85 && wp.y < 0.16) {
            float fnt_damp_xz = 1.0 - smoothstep(2.48, 2.85, box_r);
            float fnt_damp_y = 1.0 - smoothstep(0.02, 0.16, wp.y);
            float fnt_damp = fnt_damp_xz * fnt_damp_y * mix(0.68, 1.0, vnoise2(wp.xz * 3.2));
            albedo *= mix(1.0, 0.46, fnt_damp);
            roughness = mix(roughness, 0.085, fnt_damp * 0.82);
        }
        metallic = 0.0;
        F0 = mix(vec3(0.030), vec3(0.036), max(puddle_mask, damp_rim * 0.6));

        float hx = (flagstone_height(wp.xz + vec2(e, 0.0)) - flagstone_height(wp.xz - vec2(e, 0.0))) / (2.0 * e);
        float hz = (flagstone_height(wp.xz + vec2(0.0, e)) - flagstone_height(wp.xz - vec2(0.0, e))) / (2.0 * e);
        float bump_str = 0.62 * dist_fade * (1.0 - 0.96 * puddle_mask);
        N = apply_world_grad_normal(N, vec3(hx, 0.0, hz), bump_str);
        vec2 slab_tilt = (vec2(prnd3, prnd4) - 0.5) * 0.050 * (1.0 - mortar) * (1.0 - 0.96 * puddle_mask) * horiz_mask;
        N = safe_normalize(N + vec3(slab_tilt.x, 0.0, slab_tilt.y) * dist_fade, N);
    } else if (mat_id == MAT_WATER) {
        // MAT_WATER: 6-wave analytical Gerstner/sine normal perturbation (controlled 0.055 max tilt)
        N = eval_water_normal(wp, N, cloud_time);
        roughness = 0.025;
        metallic = 0.0;
        F0 = vec3(0.02);
    } else if (mat_id == MAT_BRUSHED_GOLD) {
        // MAT_BRUSHED_GOLD: warm burnished 24K gilded bronze F0=(1.00, 0.62, 0.24) modulated by instance tint
        float in_rough = roughness;
        float theta = (dot(wp.xz, wp.xz) > 1e-6) ? atan(wp.z, wp.x) : 0.0;
        float brush_circ = vnoise2(vec2(theta * 32.0, wp.y * 6.5));
        float brush_vert = vnoise3(wp * vec3(26.0, 4.5, 26.0));
        float patina = fbm3_3d(wp * 3.8);
        float brush = brush_circ * 0.55 + brush_vert * 0.45;
        float tint_luma = clamp(dot(albedo, vec3(0.2126, 0.7152, 0.0722)) / 0.54, 0.42, 1.08);
        vec3 base_tint = clamp(albedo / vec3(0.913, 0.480, 0.054), vec3(0.45), vec3(1.12));
        vec3 gold_f0 = vec3(1.00, 0.62, 0.24) * mix(vec3(1.0), vec3(tint_luma) * mix(vec3(1.0), base_tint, 0.35), 0.55);
        gold_f0 = clamp(gold_f0, vec3(0.32, 0.18, 0.07), vec3(1.00, 0.66, 0.26));
        F0 = gold_f0;
        albedo = gold_f0 * mix(0.62, 1.0, clamp(0.45 + 0.55 * patina, 0.0, 1.0));
        metallic = 0.96;
        if (in_rough < 0.17) {
            roughness = clamp(0.10 + brush * 0.09, 0.10, 0.20);
        } else {
            roughness = clamp(mix(0.20, 0.32, brush) + (1.0 - patina) * 0.10, 0.18, 0.42);
        }

        vec3 grad = (k0 * gold_brush_height(wp + k0 * e) +
                     k1 * gold_brush_height(wp + k1 * e) +
                     k2 * gold_brush_height(wp + k2 * e) +
                     k3 * gold_brush_height(wp + k3 * e)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.035 * dist_fade);
    } else if (mat_id == MAT_WROUGHT_IRON) {
        // MAT_WROUGHT_IRON: hammered dark iron catching warm metallic rim reflections
        float dimple = vnoise3(wp * 18.0) * 0.68 + vnoise3(wp * 38.0) * 0.32;
        albedo = max(albedo, vec3(0.065, 0.068, 0.075)) * mix(0.84, 1.20, dimple);
        metallic = clamp(max(metallic, 0.85), 0.80, 0.92);
        roughness = mix(0.30, 0.48, dimple);
        F0 = mix(vec3(0.04), albedo, metallic);

        vec3 grad = (k0 * iron_dimple_height(wp + k0 * e) +
                     k1 * iron_dimple_height(wp + k1 * e) +
                     k2 * iron_dimple_height(wp + k2 * e) +
                     k3 * iron_dimple_height(wp + k3 * e)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.26 * dist_fade);
    } else if (mat_id == MAT_FOLIAGE) {
        // MAT_FOLIAGE: organic olive/cypress leaf cluster variation + smooth world-space bump
        float cluster = fbm3_3d(wp * 3.6);
        float leaves = vnoise3(wp * 14.0);
        float fine_l = vnoise3(wp * 26.0);
        vec3 deep_green = albedo * vec3(0.62, 0.72, 0.58);
        vec3 sun_olive = albedo * vec3(1.24, 1.28, 0.86);
        albedo = mix(deep_green, sun_olive, clamp(cluster * 0.72 + leaves * 0.28, 0.0, 1.0));
        metallic = 0.0;
        roughness = mix(0.56, 0.82, 0.5 * leaves + 0.5 * fine_l);
        F0 = vec3(0.035);

        vec3 grad = (k0 * foliage_leaf_height(wp + k0 * e) +
                     k1 * foliage_leaf_height(wp + k1 * e) +
                     k2 * foliage_leaf_height(wp + k2 * e) +
                     k3 * foliage_leaf_height(wp + k3 * e)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.72 * dist_fade);
    } else if (mat_id == MAT_FROSTED_GLASS) {
        // MAT_FROSTED_GLASS: clear-tinted reflective dark architectural glass in daytime; warm frosted globe when lit
        metallic = 0.0;
        if (emissive <= 0.02) {
            albedo = vec3(0.045, 0.055, 0.065);
            roughness = 0.03;
            F0 = vec3(0.06);
        } else {
            float frost = vnoise3(wp * 20.0);
            roughness = mix(0.20, 0.30, frost);
            F0 = vec3(0.04);

            vec3 grad = (k0 * vnoise3((wp + k0 * e) * 20.0) +
                         k1 * vnoise3((wp + k1 * e) * 20.0) +
                         k2 * vnoise3((wp + k2 * e) * 20.0) +
                         k3 * vnoise3((wp + k3 * e) * 20.0)) * (0.005 / (4.0 * e));
            N = apply_world_grad_normal(N, grad, 0.12 * dist_fade);
        }
    } else if (mat_id == MAT_WOOD) {
        // MAT_WOOD: weathered cedar/oak wood plank grain + roughness streaks
        float plank_id = floor(wp.z * 6.0 + wp.x * 0.25);
        float plank_f = fract(wp.z * 6.0 + wp.x * 0.25);
        float seam = 1.0 - smoothstep(0.018, 0.056, min(plank_f, 1.0 - plank_f));
        float warp = fbm3_3d(wp * vec3(1.5, 4.5, 4.5)) * 4.5;
        float rings = 0.5 + 0.5 * sin(wp.x * 4.0 + wp.y * 24.0 + wp.z * 16.0 + warp + plank_id * 2.1);
        float streak = vnoise3(wp * vec3(2.2, 20.0, 20.0));
        float grain = rings * 0.65 + streak * 0.35;
        albedo *= mix(0.74, 1.15, grain);
        albedo *= mix(1.0, 0.48, seam);
        metallic = 0.0;
        roughness = mix(0.46, 0.78, 1.0 - grain);
        F0 = vec3(0.04);

        vec3 grad = (k0 * wood_plank_height(wp + k0 * e) +
                     k1 * wood_plank_height(wp + k1 * e) +
                     k2 * wood_plank_height(wp + k2 * e) +
                     k3 * wood_plank_height(wp + k3 * e)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.40 * dist_fade);
    } else if (mat_id == MAT_TERRACOTTA) {
        // MAT_TERRACOTTA: warm matte Tuscan clay with mineral speckle & rim wear
        float clay = fbm3_3d(wp * 5.2);
        float speckle = vnoise3(wp * 20.0);
        float wear = smoothstep(0.45, 0.92, N.y) * smoothstep(0.42, 0.78, clay);
        albedo *= mix(0.86, 1.10, clay) * mix(0.92, 1.06, speckle);
        albedo = mix(albedo, albedo * 1.16 + vec3(0.025, 0.020, 0.015), wear * 0.45);
        metallic = 0.0;
        roughness = mix(0.68, 0.88, 0.6 * speckle + 0.4 * (1.0 - clay));
        F0 = vec3(0.04);

        vec3 grad = (k0 * terracotta_height(wp + k0 * e) +
                     k1 * terracotta_height(wp + k1 * e) +
                     k2 * terracotta_height(wp + k2 * e) +
                     k3 * terracotta_height(wp + k3 * e)) * (1.0 / (4.0 * e));
        N = apply_world_grad_normal(N, grad, 0.30 * dist_fade);
    }
}

// Derivative-Free Triplanar Height-Map PBR Array Sampling (512x512x8, precomputed dh/du in .r & dh/dv in .a!)
struct PbrTriSample {
    vec3 albedo;
    vec3 ormh;       // .r = unused, .g = roughness, .b = micro-AO
    vec3 world_grad; // precomputed height gradient in world space (1 fetch per axis instead of 3)
};

PbrTriSample sample_pbr_triplanar(uint layer, float scale, vec3 wp, vec3 geom_N) {
    vec3 an = max(abs(geom_N), vec3(1e-4));
    vec3 w = an * an;
    w = w * w;
    w /= max(w.x + w.y + w.z, 1e-5);
    if (simple_shading()) {
        // Only the texture that faces the surface most.
        w = (w.x > w.y && w.x > w.z) ? vec3(1.0, 0.0, 0.0) : (w.y > w.z ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
    }

    const float kGradZero = 128.0 / 255.0;
    float lf = float(layer);
    vec3 alb = vec3(0.0);
    vec3 ormh = vec3(0.0);
    vec3 grad = vec3(0.0);

    if (w.x > 0.01) {
        vec2 uv = vec2(wp.z, -wp.y) * scale;
        vec3 a = texture(u_pbr_albedo, vec3(uv, lf)).rgb;
        vec4 o = texture(u_pbr_ormh, vec3(uv, lf));
        alb  += a * w.x;
        ormh += o.rgb * w.x;
        grad += vec3(0.0, -(o.a - kGradZero), o.r - kGradZero) * w.x;
    }
    if (w.y > 0.01) {
        vec2 uv = vec2(wp.x, wp.z) * scale;
        vec3 a = texture(u_pbr_albedo, vec3(uv, lf)).rgb;
        vec4 o = texture(u_pbr_ormh, vec3(uv, lf));
        alb  += a * w.y;
        ormh += o.rgb * w.y;
        grad += vec3(o.r - kGradZero, 0.0, o.a - kGradZero) * w.y;
    }
    if (w.z > 0.01) {
        vec2 uv = vec2(wp.x, -wp.y) * scale;
        vec3 a = texture(u_pbr_albedo, vec3(uv, lf)).rgb;
        vec4 o = texture(u_pbr_ormh, vec3(uv, lf));
        alb  += a * w.z;
        ormh += o.rgb * w.z;
        grad += vec3(o.r - kGradZero, -(o.a - kGradZero), 0.0) * w.z;
    }

    PbrTriSample out_s;
    out_s.albedo = alb;
    out_s.ormh = ormh;
    out_s.world_grad = grad;
    return out_s;
}

// Scanned CC0 Photogrammetry PBR Material Evaluator (512x512x8 Mipmapped 2D Arrays, Procedural Fallback — exact Metal v5 parity)
void eval_pbr_material(
    uint mat_id, vec3 wp, float cam_dist, float cloud_time, float emissive,
    uint pbr_layer_mask,
    inout vec3 N, inout vec3 albedo, inout float roughness,
    inout float metallic, inout vec3 F0, out float micro_ao
) {
    micro_ao = 1.0;
    float dist_fade = 1.0 / (1.0 + cam_dist * 0.036);

    // Castle walls and cobbles are weathered and wetted as the two stones below, from scans of their own.
    bool castle = mat_id == MAT_CASTLE_WALL && (pbr_layer_mask & (1u << 8u)) != 0u;
    bool cobbles = mat_id == MAT_COBBLES && (pbr_layer_mask & (1u << 9u)) != 0u;
    if (mat_id == MAT_CASTLE_WALL) mat_id = MAT_TRAVERTINE;
    if (mat_id == MAT_COBBLES) mat_id = MAT_FLAGSTONE;

    if (mat_id == MAT_TRAVERTINE && (castle || (pbr_layer_mask & (1u << 0u)) != 0u)) {
        // MAT_TRAVERTINE -> Layer 0 (sandstone_blocks_05, scale 0.42 -> ~2.4m per tile) or Layer 8 (castle_wall_varriation, scale 0.50)
        PbrTriSample s = sample_pbr_triplanar(castle ? 8u : 0u, castle ? 0.50 : 0.42, wp, N);
        float macro_w = fbm3_3d(wp * 0.28 + vec3(5.2, 1.7, 8.9));
        float macro_t = fbm3_3d(wp * 0.17 + vec3(-3.4, 2.1, 6.3));
        vec3 warm_cool = mix(vec3(0.95, 0.98, 1.04), vec3(1.06, 1.00, 0.93), macro_t);
        vec3 tint = mix(vec3(1.0), clamp(albedo * 1.42, vec3(0.55), vec3(1.25)), 0.52);
        albedo = s.albedo * tint * warm_cool * mix(0.88, 1.10, macro_w);
        roughness = clamp(mix(0.38, 0.88, s.ormh.g), 0.36, 0.90);
        metallic = 0.0;
        F0 = vec3(0.038);
        micro_ao = mix(0.46, 1.0, s.ormh.b);

        // Unmistakable wet stone on inner basin curb, 36cm pedestal capillary zone & patio step seam
        float wet_band = 0.0;
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.26 && wp.y > 0.34 && wp.y < 0.58) {
            float w_noise = (vnoise3(wp * 5.8) - 0.5) * 0.045;
            float wy = wp.y + w_noise;
            float waterline = smoothstep(0.34, 0.39, wp.y) * (1.0 - smoothstep(0.50, 0.56, wy));
            float wxz = 1.0 - smoothstep(1.96, 2.10, box_r);
            // Upright faces only. The rim's top lies level, so a limit in height would fall to either side
            // of it from pixel to pixel.
            wet_band = max(wet_band, waterline * wxz * (1.0 - smoothstep(0.35, 0.70, N.y)));
        }
        float ped_r = length(wp.xz);
        if (ped_r < 0.78 && wp.y > 0.42 && wp.y < 0.84) {
            float ped_noise = (fbm3_3d(wp * 6.2) - 0.5) * 0.11;
            float ped_y = smoothstep(0.42, 0.46, wp.y) * (1.0 - smoothstep(0.68, 0.84, wp.y + ped_noise));
            float ped_rad = 1.0 - smoothstep(0.64, 0.78, ped_r);
            wet_band = max(wet_band, ped_y * ped_rad);
        }
        if (box_r < 2.85 && wp.y < 0.16) {
            float seam_noise = mix(0.65, 1.0, vnoise2(wp.xz * 3.2));
            float seam_xz = 1.0 - smoothstep(2.48, 2.85, box_r);
            float seam_y = 1.0 - smoothstep(0.02, 0.16, wp.y);
            wet_band = max(wet_band, seam_xz * seam_y * seam_noise * 0.78);
        }

        // Ground-contact damp/dirt gradient near y < 0.75m
        float gnd_dirt = (1.0 - smoothstep(0.0, 0.75, wp.y)) * mix(0.55, 1.0, macro_w) * (1.0 - wet_band);
        albedo *= mix(1.0, 0.85, gnd_dirt);
        roughness = mix(roughness, min(roughness + 0.08, 0.92), gnd_dirt * 0.55);

        if (wet_band > 0.001) {
            albedo *= mix(1.0, 0.34, wet_band);
            roughness = mix(roughness, 0.055, wet_band);
            F0 = mix(F0, vec3(0.036), wet_band);
        }
        N = apply_world_grad_normal(N, s.world_grad, 3.20 * dist_fade * (1.0 - 0.62 * wet_band));
        return;
    }

    if (mat_id == MAT_FLAGSTONE && (cobbles || (pbr_layer_mask & (1u << 1u)) != 0u)) {
        // MAT_FLAGSTONE -> Layer 1 (large_floor_tiles_02, scale 0.36 -> ~2.8m per 4x4 slab tile) or Layer 9 (floor_pattern_01, scale 0.62)
        PbrTriSample s = sample_pbr_triplanar(cobbles ? 9u : 1u, cobbles ? 0.62 : 0.36, wp, N);
        float macro_w = fbm3_2d(wp.xz * 0.19 + vec2(-3.1, 6.4));
        float macro_c = fbm3_2d(wp.xz * 0.13 + vec2(8.7, -4.2));
        vec3 warm_cool = mix(vec3(0.94, 0.98, 1.04), vec3(1.06, 1.00, 0.93), macro_c);
        vec3 scan_norm = clamp(s.albedo / 0.23, vec3(0.18), vec3(1.55));
        albedo = albedo * scan_norm * warm_cool * mix(0.86, 1.12, macro_w);
        micro_ao = mix(0.46, 1.0, s.ormh.b);

        // Restrict damp stone & specular puddles strictly to the fountain splash perimeter (fnt_dist < 3.55m)
        float horiz_mask = smoothstep(0.68, 0.92, N.y);
        float fnt_dist = length(wp.xz);
        float range_mask = (fnt_dist < 3.55) ? ((1.0 - smoothstep(2.55, 3.65, fnt_dist)) * horiz_mask) : 0.0;
        float puddle_mask = 0.0;
        float damp_rim = 0.0;
        if (range_mask > 0.001) {
            float puddle_noise = fbm3_2d(wp.xz * 0.48 + vec2(4.7, -2.3)) * 1.142857
                               + (1.0 - smoothstep(2.45, 3.55, fnt_dist)) * 0.16;
            puddle_mask = smoothstep(0.74, 0.80, puddle_noise) * range_mask;
            damp_rim = smoothstep(0.66, 0.76, puddle_noise) * range_mask;
        }

        float dry_rough = clamp(mix(0.38, 0.88, s.ormh.g), 0.38, 0.88);
        albedo *= mix(1.0, 0.48, damp_rim);
        roughness = mix(dry_rough, 0.055, puddle_mask);
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.85 && wp.y < 0.16) {
            float fnt_damp_xz = 1.0 - smoothstep(2.48, 2.85, box_r);
            float fnt_damp_y = 1.0 - smoothstep(0.02, 0.16, wp.y);
            float fnt_damp = fnt_damp_xz * fnt_damp_y * mix(0.68, 1.0, vnoise2(wp.xz * 3.2));
            albedo *= mix(1.0, 0.46, fnt_damp);
            roughness = mix(roughness, 0.085, fnt_damp * 0.82);
        }
        metallic = 0.0;
        F0 = mix(vec3(0.032), vec3(0.036), max(puddle_mask, damp_rim * 0.6));
        N = apply_world_grad_normal(N, s.world_grad, 2.85 * dist_fade * (1.0 - 0.95 * puddle_mask));
        return;
    }

    if (mat_id == MAT_BRUSHED_GOLD && (pbr_layer_mask & (1u << 2u)) != 0u) {
        // MAT_BRUSHED_GOLD -> Layer 2 (scale 0.85, warm burnished 24K gilded bronze with crevice patina)
        PbrTriSample s = sample_pbr_triplanar(2u, 0.85, wp, N);
        float in_rough = roughness;
        float tint_luma = clamp(dot(albedo, vec3(0.2126, 0.7152, 0.0722)) / 0.54, 0.42, 1.08);
        vec3 base_tint = clamp(albedo / vec3(0.913, 0.480, 0.054), vec3(0.45), vec3(1.12));
        vec3 gold_f0 = vec3(1.00, 0.62, 0.24) * mix(vec3(1.0), vec3(tint_luma) * mix(vec3(1.0), base_tint, 0.35), 0.55);
        gold_f0 = clamp(gold_f0, vec3(0.32, 0.18, 0.07), vec3(1.00, 0.66, 0.26));
        F0 = gold_f0;
        albedo = gold_f0 * mix(0.62, 1.0, s.ormh.b);
        metallic = 0.96;
        if (in_rough < 0.17) {
            roughness = clamp(0.10 + s.ormh.g * 0.09, 0.10, 0.20);
            micro_ao = mix(0.84, 1.0, s.ormh.b);
            N = apply_world_grad_normal(N, s.world_grad, 0.08 * dist_fade);
        } else {
            roughness = clamp(mix(0.20, 0.32, s.ormh.g) + (1.0 - s.ormh.b) * 0.14, 0.18, 0.42);
            micro_ao = mix(0.68, 1.0, s.ormh.b);
            N = apply_world_grad_normal(N, s.world_grad, 0.35 * dist_fade);
        }
        return;
    }

    if (mat_id == MAT_WROUGHT_IRON && (pbr_layer_mask & (1u << 3u)) != 0u) {
        // MAT_WROUGHT_IRON -> Layer 3 (scale 1.20, hammered forged dark iron micro-relief & patina)
        PbrTriSample s = sample_pbr_triplanar(3u, 1.20, wp, N);
        float rust_lum = dot(s.albedo, vec3(0.2126, 0.7152, 0.0722));
        float patina_mask = clamp((s.albedo.r - s.albedo.b) * 2.5, 0.0, 1.0);
        albedo = max(albedo, vec3(0.055, 0.060, 0.068)) * mix(0.80, 1.18, clamp(rust_lum * 1.4, 0.0, 1.0));
        albedo = mix(albedo, albedo * vec3(1.20, 0.88, 0.66) + vec3(0.016, 0.007, 0.003), patina_mask * 0.26);
        metallic = clamp(max(metallic, 0.84) * (1.0 - patina_mask * 0.20), 0.64, 0.92);
        roughness = clamp(mix(0.24, 0.56, s.ormh.g * 0.75 + patina_mask * 0.25), 0.24, 0.58);
        F0 = mix(vec3(0.04), albedo, metallic);
        micro_ao = mix(0.58, 1.0, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 1.65 * dist_fade);
        return;
    }

    if (mat_id == MAT_FOLIAGE && (pbr_layer_mask & (1u << 4u)) != 0u) {
        // MAT_FOLIAGE -> Layer 4 (leafy_grass, scale 1.35, rich organic botanical leaf clusters)
        PbrTriSample s = sample_pbr_triplanar(4u, 1.35, wp, N);
        float cluster = fbm3_3d(wp * 1.45);
        vec3 leaf_norm = clamp(s.albedo / 0.16, vec3(0.35), vec3(1.85));
        albedo = albedo * mix(vec3(1.0), leaf_norm, 0.85) * mix(0.76, 1.26, cluster);
        metallic = 0.0;
        roughness = clamp(mix(0.50, 0.86, s.ormh.g), 0.50, 0.86);
        F0 = vec3(0.035);
        micro_ao = mix(0.48, 1.0, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 2.55 * dist_fade);
        return;
    }

    if (mat_id == MAT_WOOD && (pbr_layer_mask & (1u << 5u)) != 0u) {
        // MAT_WOOD -> Layer 5 (weathered_brown_planks, scale 0.65, outdoor weathered cedar planks)
        PbrTriSample s = sample_pbr_triplanar(5u, 0.65, wp, N);
        vec3 wood_tint = mix(vec3(1.0), clamp(albedo * 3.8, vec3(0.48), vec3(1.35)), 0.45);
        albedo = s.albedo * wood_tint;
        metallic = 0.0;
        roughness = clamp(mix(0.42, 0.86, s.ormh.g), 0.42, 0.86);
        F0 = vec3(0.04);
        micro_ao = mix(0.48, 1.0, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 2.35 * dist_fade);
        return;
    }

    if (mat_id == MAT_TERRACOTTA && (pbr_layer_mask & (1u << 6u)) != 0u) {
        // MAT_TERRACOTTA -> Layer 6 (painted_plaster_wall, scale 0.75, weathered mineral clay/plaster/basalt)
        PbrTriSample s = sample_pbr_triplanar(6u, 0.75, wp, N);
        vec3 plaster_norm = clamp(s.albedo / 0.42, vec3(0.55), vec3(1.35));
        albedo = albedo * plaster_norm;
        metallic = 0.0;
        roughness = clamp(mix(0.50, 0.90, s.ormh.g), 0.48, 0.90);
        F0 = vec3(0.04);
        micro_ao = mix(0.58, 1.0, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 1.55 * dist_fade);
        return;
    }

    if (kPipeMode != 4u) {
        eval_procedural_material(mat_id, wp, cam_dist, cloud_time, emissive, N, albedo, roughness, metallic, F0);
    }
}

void main() {
    vec4 tex_sample = texture(u_albedo_tex, v_uv);
    vec3 albedo = v_base_color.rgb * tex_sample.rgb;
    float alpha = v_base_color.a * tex_sample.a;

    bool is_floor        = (v_flags & 0x100u) != 0u;
    bool is_alpha        = (v_flags & 0x400u) != 0u;
    bool is_unlit        = (kPipeMode == 2u) ? true : ((kPipeMode == 1u || kPipeMode == 3u || kPipeMode == 4u) ? false : ((v_flags & 0x800u) != 0u));
    bool shadow_is_moon  = (v_flags & 16u) != 0u;
    bool cubemap_pass    = (v_flags & 32u) != 0u;
    bool env_cube_ready  = (v_flags & 64u) != 0u;
    uint mat_id          = (kPipeMode == 1u) ? MAT_DEFAULT : ((v_flags >> 12u) & 0xFu);
    bool is_water_mat    = (kPipeMode == 0u) && (mat_id == MAT_WATER);
    uint pbr_layer_mask  = floatBitsToUint(ubo.screen_params.w);

    // Mist, raindrops and sparks thin out in front of the lens, where they would cover the view.
    if (is_alpha && is_unlit) alpha *= smoothstep(2.0, 9.0, distance(ubo.eye_and_flags.xyz, v_world_pos));
    // Not `discard`: its mere presence stops the GPU from skipping hidden solid surfaces.
    if (is_alpha && alpha <= 0.001) {
        out_color = vec4(0.0);
        out_nr = vec4(0.0);
        return;
    }

    float emissive = max(v_mat.z, 0.0);
    bool sky_on = ubo.atmo_sky_params.x > 0.5;
    float cloud_time = ubo.atmo_sky_params.z;
    float ambient_scale = max(ubo.atmo_sky_params.w, 0.0);

    vec3 out_N = normalize(v_world_normal);
    vec3 geom_N = out_N;
    float out_rough = 1.0;
    float out_refl = 0.0;

    vec3 out_hdr;

    if (is_unlit) {
        if (mat_id == MAT_FROSTED_GLASS && emissive > 0.001) {
            vec3 N_u = out_N;
            vec3 V_u = safe_normalize(ubo.eye_and_flags.xyz - v_world_pos, vec3(0.0, 0.0, 1.0));
            float NdotV_u = max(dot(N_u, V_u), 0.0);
            float core = pow(NdotV_u, 2.2);
            vec3 core_col = mix(albedo * 0.85, vec3(1.0, 0.92, 0.72), core);
            out_hdr = core_col * (emissive * (1.2 + 4.8 * core));
        } else if (emissive > 0.001) {
            out_hdr = albedo + albedo * emissive * 2.5;
        } else {
            out_hdr = albedo;
        }
    } else {
        vec3 N = out_N;
        vec3 to_eye = ubo.eye_and_flags.xyz - v_world_pos;
        float cam_dist = length(to_eye);
        vec3 V = to_eye / max(cam_dist, 1e-4);

        if (is_floor && mat_id == MAT_DEFAULT && N.y > 0.5) {
            vec2 fw = max(fwidth(v_world_pos.xz), vec2(1e-4));
            vec2 g1 = abs(fract(v_world_pos.xz - 0.5) - 0.5) / fw;
            float line1 = 1.0 - min(min(g1.x, g1.y), 1.0);
            vec2 fw5 = max(fwidth(v_world_pos.xz * 0.2), vec2(1e-4));
            vec2 g5 = abs(fract(v_world_pos.xz * 0.2 - 0.5) - 0.5) / fw5;
            float line5 = 1.0 - min(min(g5.x, g5.y), 1.0);
            float fade = 1.0 - smoothstep(4.0, 30.0, length(v_world_pos.xz));
            albedo = mix(albedo, albedo * 1.35 + vec3(0.012), line1 * 0.30 * fade);
            albedo = mix(albedo, albedo * 1.65 + vec3(0.025), line5 * 0.50 * fade);
        }

        float roughness = clamp(v_mat.x > 0.0 ? v_mat.x : (is_floor ? 0.85 : 0.42), 0.025, 1.0);
        float metallic = clamp(v_mat.y, 0.0, 1.0);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        float micro_ao = 1.0;

        // Scanned photogrammetry PBR arrays (with procedural fallback when untextured)
        if (mat_id != MAT_DEFAULT) {
            eval_pbr_material(
                mat_id, v_world_pos, cam_dist, cloud_time, emissive, pbr_layer_mask,
                N, albedo, roughness, metallic, F0, micro_ao
            );
        }

        out_N = N;
        out_rough = roughness;
        if (is_water_mat) {
            out_refl = 0.85; // Water: strong Fresnel SSR for Roman arches, columns & sky
        } else if (metallic >= 0.20) {
            out_refl = 0.60 + 0.40 * metallic; // Metallic SSR (gazing orb = 1.0, gold = 0.988)
        } else if (roughness < 0.12) {
            out_refl = 0.42; // Wet stone meniscus, puddles, clear glass: dielectric glossy SSR
        } else {
            out_refl = 0.0;
        }

        float NdotV = max(dot(N, V), 1e-4);
        vec3 R = reflect(-V, N);

        vec3 lit = vec3(0.0);
        vec3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
        float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0);
        vec3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
        float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0);

        if (is_water_mat) {
            // =========================================================================
            // MAT_WATER: True Physical Translucent Deep Fountain Water + Layer 7 Mosaic + Chromatic Caustics
            // =========================================================================
            vec3 T = refract(-V, N, 1.0 / 1.333);
            if (length(T) < 1e-4) T = vec3(0.0, -1.0, 0.0);
            float water_depth = 0.48 / max(-T.y, 0.15);
            vec3 floor_wp = v_world_pos + T * water_depth;
            vec3 floor_N = vec3(0.0, 1.0, 0.0);
            float edge_dist = max(abs(floor_wp.x), abs(floor_wp.z));
            float border_band = smoothstep(1.62, 1.66, edge_dist) * (1.0 - smoothstep(1.94, 1.98, edge_dist));

            vec3 mosaic_col;
            if ((pbr_layer_mask & (1u << 7u)) != 0u) {
                // Layer 7 scanned tumbled antique stone mosaic tiles (scale 0.65)
                vec2 m_uv = floor_wp.xz * 0.65;
                vec3 m_alb = texture(u_pbr_albedo, vec3(m_uv, 7.0)).rgb;
                vec3 m_ormh = texture(u_pbr_ormh, vec3(m_uv, 7.0)).rgb;
                vec3 tile_norm = clamp(m_alb / 0.18, vec3(0.22), vec3(1.65));
                mosaic_col = vec3(0.46, 0.43, 0.36) * tile_norm * mix(0.60, 1.0, m_ormh.b);
                mosaic_col = mix(mosaic_col, vec3(0.12, 0.30, 0.33) * tile_norm, border_band * 0.65);
            } else {
                // Procedural fallback 0.42m warm muted travertine-teal mosaic pool floor
                vec2 tile_uv = floor_wp.xz / 0.42;
                vec2 tile_id = floor(tile_uv);
                vec2 tile_f = fract(tile_uv);
                float tile_edge = min(min(tile_f.x, 1.0 - tile_f.x), min(tile_f.y, 1.0 - tile_f.y)) * 0.42;
                float tile_grout = 1.0 - smoothstep(0.006, 0.016, tile_edge);
                float trnd = hash21(tile_id + vec2(7.3, 13.1));
                float tvein = fbm3_2d(floor_wp.xz * 3.2 + vec2(trnd * 4.0, trnd * 2.5));
                mosaic_col = mix(vec3(0.39, 0.37, 0.31), vec3(0.55, 0.51, 0.43), trnd);
                mosaic_col *= mix(0.86, 1.08, tvein);
                mosaic_col = mix(mosaic_col, vec3(0.12, 0.28, 0.31) * mix(0.85, 1.15, trnd), border_band * 0.65);
                mosaic_col = mix(mosaic_col, mosaic_col * vec3(0.40, 0.38, 0.36), tile_grout);
            }
            float ped_ao = cubemap_pass ? 1.0 : smoothstep(0.52, 0.96, length(floor_wp.xz));
            float wall_ao = 1.0 - smoothstep(1.62, 2.08, edge_dist) * 0.40;
            mosaic_col *= mix(0.60, 1.0, ped_ao) * wall_ao;

            // RGB Chromatic-Dispersion underwater caustics projected along live light direction (evaluated lazily only when lit)
            vec3 dom_L = sky_on ? ((sun_int >= moon_int) ? sun_L : moon_L)
                                : safe_normalize(ubo.light_dir_amb.xyz, vec3(0.46, 0.82, 0.34));
            vec2 caust_proj = floor_wp.xz - dom_L.xz * (0.48 / max(dom_L.y, 0.25));
            vec2 slope_dir = safe_normalize(vec3(N.x, 0.0, N.z), vec3(1.0, 0.0, 0.0)).xz;
            vec2 disp_off = slope_dir * (0.018 * (0.40 + 12.0 * length(N.xz)));
            vec3 caust_rgb = vec3(0.0);
            bool caust_ready = false;

            // Refracted directional shadow sampled just above water surface (+0.02m) to eliminate lower fountain step self-shadowing blotches
            vec3 floor_sh_wp = vec3(floor_wp.x, v_world_pos.y + 0.02, floor_wp.z);
            vec4 floor_lc = ubo.light_vp * vec4(floor_sh_wp, 1.0);
            vec3 floor_irr = vec3(0.0);
            vec3 water_spec = vec3(0.0);
            vec3 water_refl = vec3(0.0);

            if (sky_on) {
                if (sun_int > 0.001) {
                    float f_sun_ndl = max(sun_L.y, 0.0);
                    float f_sun_sh = shadow_is_moon ? 1.0 : sample_shadow_pcss(floor_lc, f_sun_ndl);
                    float f_sun_sh_eff = cubemap_pass ? max(f_sun_sh, 0.65) : f_sun_sh;
                    float s_sun_sh = shadow_is_moon ? 1.0 : sample_shadow_pcss(v_light_clip, max(dot(N, sun_L), 0.0));
                    vec3 sun_rad = ubo.atmo_sun_col_size.rgb * sun_int;
                    vec3 caust_vis = vec3(0.0);
                    if (f_sun_sh_eff > 0.45) {
                        if (!caust_ready) {
                            caust_rgb = vec3(
                                eval_water_caustics(caust_proj + disp_off, cloud_time),
                                eval_water_caustics(caust_proj, cloud_time),
                                eval_water_caustics(caust_proj - disp_off, cloud_time)
                            );
                            caust_ready = true;
                        }
                        caust_vis = caust_rgb * smoothstep(0.45, 0.90, f_sun_sh_eff);
                    }
                    floor_irr += sun_rad * (f_sun_ndl * f_sun_sh_eff) * (vec3(1.0) + caust_vis * 1.15);
                    vec3 sun_spec = eval_pbr_light(N, V, sun_L, sun_rad, vec3(0.0), 0.055, 0.0, vec3(0.02), 1.0) * s_sun_sh;
                    water_spec += min(sun_spec, vec3(4.5));
                    // Crisp Noon micro-wave sun-glint sparkles (disabled in Golden Hour when sun_L.y < 0.25)
                    if (sun_int > 1.0 && sun_L.y >= 0.25) {
                        vec2 g_p = v_world_pos.xz;
                        float w1 = sin(dot(g_p, vec2(24.0, 15.0)) + cloud_time * 4.2);
                        float w2 = cos(dot(g_p, vec2(-19.0, 29.0)) - cloud_time * 3.8);
                        float w3 = sin(dot(g_p, vec2(37.0, -23.0)) + cloud_time * 5.1);
                        float crest = smoothstep(0.15, 0.85, (w1 * 0.40 + w2 * 0.35 + w3 * 0.25) * 0.5 + 0.5);
                        vec2 micro_tilt = vec2(
                            w1 * 0.065 - w2 * 0.055 + w3 * 0.045,
                            w2 * 0.065 + w3 * 0.050 - w1 * 0.040
                        );
                        vec3 N_glint = normalize(vec3(N.x + micro_tilt.x, N.y, N.z + micro_tilt.y));
                        vec3 glint = eval_pbr_light(N_glint, V, sun_L, sun_rad, vec3(0.0), 0.055, 0.0, vec3(0.032), 1.0);
                        water_spec += min(glint * (0.40 + 0.85 * crest), vec3(4.5)) * s_sun_sh;
                    }
                }
                if (moon_int > 0.001) {
                    float f_moon_ndl = max(moon_L.y, 0.0);
                    float f_moon_sh = shadow_is_moon ? sample_shadow_pcss(floor_lc, f_moon_ndl) : 1.0;
                    float s_moon_sh = shadow_is_moon ? sample_shadow_pcss(v_light_clip, max(dot(N, moon_L), 0.0)) : 1.0;
                    vec3 moon_rad = ubo.atmo_moon_col_stars.rgb * moon_int;
                    vec3 m_caust = vec3(0.0);
                    if (f_moon_sh > 0.45) {
                        if (!caust_ready) {
                            caust_rgb = vec3(
                                eval_water_caustics(caust_proj + disp_off, cloud_time),
                                eval_water_caustics(caust_proj, cloud_time),
                                eval_water_caustics(caust_proj - disp_off, cloud_time)
                            );
                            caust_ready = true;
                        }
                        m_caust = caust_rgb * (0.08 * smoothstep(0.45, 0.90, f_moon_sh));
                    }
                    floor_irr += moon_rad * (f_moon_ndl * f_moon_sh) * (vec3(1.0) + m_caust);
                    water_spec += min(eval_pbr_light(N, V, moon_L, moon_rad, vec3(0.0), 0.055, 0.0, vec3(0.02), 1.0) * s_moon_sh, vec3(4.5));
                }
                if (env_cube_ready && !cubemap_pass) {
                    vec3 R_corr = box_project_dir(v_world_pos, R);
                    water_refl = min(textureLod(u_env_cube, R_corr, 0.55).rgb, vec3(5.0));
                    vec3 diff_env = min(textureLod(u_env_cube, floor_N, 4.0).rgb, vec3(8.0));
                    floor_irr += diff_env * (0.76 * ambient_scale);
                } else {
                    water_refl = min(eval_analytic_sky_refl(R, 0.025, sun_L, sun_int, moon_L, moon_int), vec3(5.0));
                    floor_irr += mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, 0.35) * (0.95 * ambient_scale);
                }
            } else {
                vec3 key_L = safe_normalize(ubo.light_dir_amb.xyz, vec3(0.46, 0.82, 0.34));
                float f_key_sh = sample_shadow_pcss(floor_lc, max(key_L.y, 0.0));
                float s_key_sh = sample_shadow_pcss(v_light_clip, max(dot(N, key_L), 0.0));
                vec3 key_rad = vec3(1.0, 0.97, 0.93) * 2.65;
                if (!caust_ready) {
                    caust_rgb = vec3(
                        eval_water_caustics(caust_proj + disp_off, cloud_time),
                        eval_water_caustics(caust_proj, cloud_time),
                        eval_water_caustics(caust_proj - disp_off, cloud_time)
                    );
                    caust_ready = true;
                }
                floor_irr += key_rad * (max(key_L.y, 0.0) * mix(0.08, 1.0, f_key_sh)) * (vec3(1.0) + caust_rgb * 1.10);
                floor_irr += vec3(0.22, 0.29, 0.42) * (ubo.light_dir_amb.w * ambient_scale);
                water_spec += min(eval_pbr_light(N, V, key_L, key_rad, vec3(0.0), 0.055, 0.0, vec3(0.02), 1.0) * s_key_sh, vec3(4.5));
                water_refl = min(mix(vec3(0.05, 0.06, 0.09), vec3(0.32, 0.42, 0.60), clamp(R.y * 0.5 + 0.5, 0.0, 1.0)) * ubo.light_dir_amb.w, vec3(5.0));
            }

            // Active point lights: 12-tap 384x384 point shadow sampled above water surface (+0.05m)
            vec3 pt_floor_wp = vec3(floor_wp.x, v_world_pos.y + 0.05, floor_wp.z);
            for (int i = 0; i < 4; i++) {
                vec4 pr = ubo.point_pos_radius[i];
                vec4 ci = ubo.point_col_int[i];
                if (pr.w > 0.2 && ci.w > 0.05) {
                    vec3 to_l = pr.xyz - v_world_pos;
                    float dist2 = dot(to_l, to_l);
                    if (dist2 < pr.w * pr.w) {
                        float dist = sqrt(dist2);
                        vec3 pL = to_l / max(dist, 1e-4);
                        float atten = 1.0 / (dist2 + 0.28);
                        float r_ratio = clamp(dist / pr.w, 0.0, 1.0);
                        float r2 = r_ratio * r_ratio;
                        float win = max(1.0 - r2 * r2, 0.0);
                        atten *= win * win;
                        float pt_sh = sample_point_shadow(i, pt_floor_wp, floor_N, pr.xyz, pr.w);
                        vec3 p_rad = ci.rgb * (ci.w * atten * 4.4);
                        vec3 p_caust = vec3(0.0);
                        if (pt_sh > 0.45) {
                            if (!caust_ready) {
                                caust_rgb = vec3(
                                    eval_water_caustics(caust_proj + disp_off, cloud_time),
                                    eval_water_caustics(caust_proj, cloud_time),
                                    eval_water_caustics(caust_proj - disp_off, cloud_time)
                                );
                                caust_ready = true;
                            }
                            p_caust = caust_rgb * (0.18 * smoothstep(0.45, 0.90, pt_sh));
                        }
                        floor_irr += p_rad * (max(pL.y, 0.0) * pt_sh) * (vec3(1.0) + p_caust);
                        // Karis sphere area dual-lobe golden ripple streaks from Midnight lanterns
                        water_spec += eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad, vec3(0.0), 0.045, 0.0, vec3(0.02), 0.28) * pt_sh;
                        water_spec += eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad * 0.50, vec3(0.0), 0.115, 0.0, vec3(0.02), 0.28) * pt_sh;
                    }
                }
            }

            // Physical Beer-Lambert depth absorption (rich emerald-teal depth) + subtle volumetric scatter
            float water_day_scale = sky_on ? mix(0.30, 1.0, clamp(sun_int, 0.0, 1.0)) : 1.0;
            vec3 floor_rad = (mosaic_col / PI) * floor_irr * water_day_scale;
            vec3 transmittance = exp(-water_depth * vec3(0.84, 0.31, 0.21));
            vec3 scatter_col = vec3(0.015, 0.088, 0.098) * (
                ubo.atmo_sun_col_size.rgb * sun_int * max(sun_L.y, 0.05) * 0.55 +
                ubo.atmo_moon_col_stars.rgb * moon_int * max(moon_L.y, 0.05) * 0.45 +
                ubo.atmo_sky_horiz_exp.rgb * 0.25
            ) * water_day_scale;
            vec3 refracted_rad = floor_rad * transmittance + scatter_col * (vec3(1.0) - transmittance);
            float gh_water = (sky_on && sun_int > 0.25 && sun_L.y < 0.36)
                ? ((1.0 - smoothstep(0.14, 0.36, sun_L.y)) * smoothstep(0.25, 0.85, sun_int))
                : 0.0;
            if (gh_water > 0.01) {
                // Keep Golden Hour pool translucent golden-teal rather than opaque muddy beige soup
                vec3 teal_floor = refracted_rad * vec3(0.68, 1.08, 1.38) + vec3(0.018, 0.068, 0.088) * (vec3(1.0) - transmittance);
                refracted_rad = mix(refracted_rad, teal_floor, gh_water * 0.72);
                water_refl = mix(water_refl, water_refl * vec3(0.88, 0.94, 1.04), gh_water * 0.35);
            }
            float F_water_cap = mix(0.88, 0.76, gh_water);
            float F_water = clamp(0.08 + 0.88 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.6), 0.08, F_water_cap);
            lit = mix(refracted_rad, water_refl, F_water) + min(water_spec, vec3(4.5));
        } else {
            // =========================================================================
            // Opaque / Standard PBR Materials (mat_id 0, 1, 2, 4, 5, 6, 7, 8, 9)
            // =========================================================================
            float spec_r = (mat_id == MAT_TRAVERTINE || mat_id == MAT_CASTLE_WALL || mat_id == MAT_BRUSHED_GOLD || mat_id == MAT_WROUGHT_IRON)
                ? max(roughness, 0.065)
                : max(roughness, 0.045);
            float sun_sh_cached = 1.0;
            float dir_sh = 1.0;
            float dir_ao = mix(0.72, 1.0, micro_ao);

            if (sky_on) {
                // 1. Directional Sun PBR + Contact-Hardening PCSS Shadow
                if (sun_int > 0.001) {
                    float sun_ndl = max(dot(N, sun_L), 0.0);
                    float sun_sh = shadow_is_moon ? 1.0 : sample_shadow_pcss(v_light_clip, sun_ndl);
                    sun_sh_cached = sun_sh;
                    if (!shadow_is_moon) dir_sh = sun_sh;
                    vec3 sun_rad = ubo.atmo_sun_col_size.rgb * sun_int;
                    float sun_spec_scale = (mat_id == MAT_BRUSHED_GOLD) ? mix(0.24, 1.0, smoothstep(0.12, 0.45, sun_ndl)) : 1.0;
                    lit += eval_pbr_light(N, V, sun_L, sun_rad, albedo * dir_ao, spec_r, metallic, F0, sun_spec_scale) * sun_sh;
                    if (mat_id == MAT_FOLIAGE) {
                        lit += eval_foliage_sss(N, V, sun_L, sun_rad, albedo, sun_sh);
                    }
                }
                // 2. Directional Moon PBR + PCSS Shadow at night (1.45x on dielectrics; 0.22x specular kills plastic stone glare)
                if (moon_int > 0.001) {
                    float moon_ndl = max(dot(N, moon_L), 0.0);
                    float moon_sh = shadow_is_moon ? sample_shadow_pcss(v_light_clip, moon_ndl) : 1.0;
                    if (shadow_is_moon) dir_sh = moon_sh;
                    vec3 moon_rad = ubo.atmo_moon_col_stars.rgb * (moon_int * mix(1.45, 1.0, metallic));
                    lit += eval_pbr_light(N, V, moon_L, moon_rad, albedo * dir_ao, spec_r, metallic, F0, 0.22) * moon_sh;
                    if (mat_id == MAT_FOLIAGE) {
                        lit += eval_foliage_sss(N, V, moon_L, moon_rad, albedo, moon_sh);
                    }
                }

                // 3. Real Local HDR Cubemap IBL + Golden Hour Cool Twilight Shadow Fill + Lagarde Specular Occlusion
                vec3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
                vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                vec3 diff_ibl;
                vec3 spec_ibl;

                // True Golden Hour Backlighting Physics: backlit & shadowed faces drop to cool twilight cerulean blue
                // (At Golden Hour 17:51, sun_L.y ~= 0.188; 1 - smoothstep(0.14, 0.36) gives gh_w ~= 0.88 while Noon=0.0)
                float gh_w = (sun_int > 0.25 && sun_L.y < 0.36)
                    ? ((1.0 - smoothstep(0.14, 0.36, sun_L.y)) * smoothstep(0.25, 0.85, sun_int))
                    : 0.0;
                float back_w = 1.0 - smoothstep(-0.15, 0.18, dot(geom_N, sun_L));
                float gh_sh_w = gh_w * max(back_w, 1.0 - dir_sh);
                vec3 gh_cool = vec3(0.075, 0.175, 0.44);

                if (env_cube_ready && !cubemap_pass) {
                    vec3 R_corr = box_project_dir(v_world_pos, R);
                    vec3 spec_env = min(textureLod(u_env_cube, R_corr, clamp(roughness * 4.0, 0.0, 4.0)).rgb, vec3(25.0));
                    vec3 diff_env = min(textureLod(u_env_cube, N, 4.0).rgb, vec3(8.0));
                    if (sun_int > 0.35) {
                        vec3 sky_fill = ubo.atmo_sky_zenith_fog.rgb * 1.15 + ubo.atmo_sky_horiz_exp.rgb * 0.30;
                        diff_env = mix(diff_env, mix(diff_env, sky_fill, 0.42), (1.0 - dir_sh) * smoothstep(0.35, 1.2, sun_int));
                    }
                    if (gh_sh_w > 0.005) {
                        diff_env = mix(diff_env, gh_cool * 0.62, gh_sh_w * 0.88);
                    }
                    diff_ibl = kD_ibl * albedo * diff_env * (0.76 * ambient_scale * micro_ao);
                    float spec_energy = mix(1.0, 0.35, roughness * roughness);
                    spec_ibl = F_ibl * spec_env * spec_energy;
                } else {
                    vec3 sky_irr = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(N.y * 0.6 + 0.25, 0.0, 1.0));
                    vec3 hemi_irr = mix(ubo.atmo_gnd_amb_bloom.rgb, sky_irr, N.y * 0.5 + 0.5);
                    if (sun_int > 0.35) {
                        vec3 sky_fill = ubo.atmo_sky_zenith_fog.rgb * 1.15 + ubo.atmo_sky_horiz_exp.rgb * 0.30;
                        hemi_irr = mix(hemi_irr, mix(hemi_irr, sky_fill, 0.42), (1.0 - dir_sh) * smoothstep(0.35, 1.2, sun_int));
                    }
                    if (gh_sh_w > 0.005) {
                        hemi_irr = mix(hemi_irr, gh_cool * 0.62, gh_sh_w * 0.88);
                    }
                    diff_ibl = kD_ibl * albedo * hemi_irr * (0.72 * ambient_scale * micro_ao);
                    vec3 refl_env = eval_analytic_sky_refl(R, roughness, sun_L, sun_int, moon_L, moon_int);
                    spec_ibl = F_ibl * refl_env * mix(1.0, 0.35, roughness * roughness);
                }

                // Attenuate warm diffuse & rough-dielectric specular IBL on backlit/shadowed Golden Hour faces
                diff_ibl *= mix(1.0, 0.42, gh_sh_w);
                spec_ibl *= mix(1.0, 0.38, gh_sh_w * (1.0 - metallic) * smoothstep(0.15, 0.45, roughness));

                // Lagarde Specular Occlusion on stone/gold/iron (exact Metal v11 parity)
                if (mat_id == MAT_BRUSHED_GOLD) {
                    float spec_ao = compute_spec_ao(NdotV, mix(0.38, 1.0, dir_sh) * micro_ao, roughness);
                    spec_ibl = min(spec_ibl * spec_ao, vec3(6.5));
                } else if (mat_id == MAT_TRAVERTINE || mat_id == MAT_FLAGSTONE || mat_id == MAT_CASTLE_WALL || mat_id == MAT_COBBLES || mat_id == MAT_WROUGHT_IRON) {
                    float spec_ao = compute_spec_ao(NdotV, mix(0.32, 1.0, dir_sh) * micro_ao, roughness);
                    spec_ibl = min(spec_ibl * spec_ao, vec3(5.5));
                } else {
                    spec_ibl = min(spec_ibl, vec3(12.0));
                }
                lit += diff_ibl + spec_ibl;

                // Crisp Golden Hour backlit Fresnel rim-glare along sunlit arch stone & masonry edges
                if (gh_w > 0.005 && sun_int > 0.25) {
                    float rim_f = pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.5);
                    float rim_sun = smoothstep(-0.20, 0.50, dot(-V, sun_L));
                    float rim_occ = mix(0.35, 1.0, dir_sh) * micro_ao;
                    vec3 sun_rad_rim = ubo.atmo_sun_col_size.rgb * sun_int;
                    lit += sun_rad_rim * (rim_f * rim_sun * gh_w * 0.34 * rim_occ) * mix(vec3(1.0), albedo + vec3(0.20), 0.35);
                }

                // Subtle physical ambient floor (cool-shifted in Golden Hour shadow; 0.014 matches photographic Night black level)
                vec3 floor_amb_col = mix(ubo.atmo_sky_horiz_exp.rgb, gh_cool, gh_sh_w);
                lit += albedo * (1.0 - metallic) * (floor_amb_col * 0.014 * micro_ao);

                // Warm stone-to-stone ground bounce GI (0.34 Noon punch; suppressed to 0.03 in Golden Hour for deep backlit drama)
                if (sun_int > 0.5 && N.y < 0.35) {
                    float down_w = 1.0 - smoothstep(-0.65, 0.35, N.y);
                    float shadow_boost = mix(1.0, 0.45, sun_sh_cached);
                    float bounce_k = mix(0.34, 0.03, gh_w);
                    lit += ubo.atmo_sun_col_size.rgb * (sun_int * bounce_k)
                         * vec3(0.95, 0.86, 0.72) * albedo * (1.0 - metallic) * micro_ao
                         * (0.40 * (1.0 - smoothstep(0.05, 0.35, N.y)) + 0.60 * down_w) * shadow_boost;
                }

                // Midnight cool moonlit rim & sky-hemi fill (exact 1:1 parity with Metal)
                float night_f = (1.0 - smoothstep(0.02, 0.35, sun_int)) * smoothstep(0.02, 0.22, moon_int);
                if (night_f > 0.001) {
                    float rim_f = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.8);
                    float sky_vis = clamp(N.y * 0.45 + 0.62, 0.22, 1.0);
                    float upper_h = smoothstep(2.8, 4.1, v_world_pos.y);
                    float upper_moon_w = mix(0.22, 1.85, upper_h);
                    vec3 moon_tint = ubo.atmo_moon_col_stars.rgb * vec3(0.72, 0.90, 1.32);
                    vec3 rim_diel = vec3(mix(0.016, 0.052, upper_h));
                    lit += moon_tint * (mix(rim_diel, F0 * 0.14 + vec3(0.012), metallic) * rim_f * sky_vis * night_f * mix(ambient_scale, 0.65, upper_h));
                    lit += moon_tint * (max(albedo, vec3(0.040)) * (0.055 * upper_moon_w * sky_vis * night_f * micro_ao));
                }
            } else {
                // Dark Studio Mode: Cook-Torrance GGX + PCSS + Studio Softbox IBL
                vec3 key_L = safe_normalize(ubo.light_dir_amb.xyz, vec3(0.46, 0.82, 0.34));
                float key_ndl = max(dot(N, key_L), 0.0);
                float key_sh = sample_shadow_pcss(v_light_clip, key_ndl);
                float sun_vis = mix(0.08, 1.0, key_sh);
                lit += eval_pbr_light(N, V, key_L, vec3(1.0, 0.97, 0.93) * 2.65, albedo * dir_ao, spec_r, metallic, F0, 1.0) * sun_vis;

                vec3 fill_L = normalize(vec3(-0.62, 0.38, -0.52));
                lit += eval_pbr_light(N, V, fill_L, vec3(0.52, 0.70, 0.98) * 0.62, albedo * dir_ao, spec_r, metallic, F0, 1.0);

                vec3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
                vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
                vec3 sky_col = vec3(0.22, 0.29, 0.42);
                vec3 gnd_col = vec3(0.05, 0.06, 0.09);
                float amb = ubo.light_dir_amb.w * ambient_scale;
                vec3 hemi = mix(gnd_col, sky_col, N.y * 0.5 + 0.5) * amb;
                vec3 refl_studio = mix(gnd_col, sky_col * 1.45, clamp(R.y * 0.5 + 0.5, 0.0, 1.0)) * amb;
                float gloss = 1.0 - roughness;
                refl_studio += vec3(0.95, 0.97, 1.0) * pow(max(dot(R, key_L), 0.0), mix(6.0, 128.0, gloss * gloss)) * (0.25 + 0.9 * gloss) * key_sh;

                lit += kD_ibl * albedo * hemi * micro_ao + F_ibl * refl_studio * mix(0.9, 0.22, roughness * roughness);
            }

            // Active point lights: compute cap_mask & facing BEFORE 12-tap shadow atlas fetch
            if (ubo.point_col_int[0].w + ubo.point_col_int[1].w + ubo.point_col_int[2].w + ubo.point_col_int[3].w > 0.05) {
                vec3 pt_courtyard_gi = vec3(0.0);
                for (int i = 0; i < 4; i++) {
                    vec4 pr = ubo.point_pos_radius[i];
                    vec4 ci = ubo.point_col_int[i];
                    if (pr.w > 0.2 && ci.w > 0.05) {
                        pt_courtyard_gi += ci.rgb * (ci.w * 0.0026);
                        vec3 to_l = pr.xyz - v_world_pos;
                        float dist2 = dot(to_l, to_l);
                        if (dist2 < pr.w * pr.w) {
                            float dist = sqrt(dist2);
                            vec3 pL = to_l / max(dist, 1e-4);
                            float atten = 1.0 / (dist2 + 0.28);
                            float r_ratio = clamp(dist / pr.w, 0.0, 1.0);
                            float r2 = r_ratio * r_ratio;
                            float win = max(1.0 - r2 * r2, 0.0);
                            atten *= win * win;
                            float up_cos = -pL.y;
                            float cap_mask = 1.0 - smoothstep(0.01, 0.15, up_cos);
                            if (cap_mask > 0.001 && (mat_id == MAT_FOLIAGE || dot(N, to_l) > -0.28)) {
                                float pt_sh = sample_point_shadow(i, v_world_pos, N, pr.xyz, pr.w);
                                vec3 p_rad = ci.rgb * (ci.w * atten * 4.4 * cap_mask);
                                vec3 pt_lit = eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad, albedo * dir_ao, spec_r, metallic, F0, 0.28) * pt_sh;
                                if (mat_id == MAT_BRUSHED_GOLD) {
                                    pt_lit = min(pt_lit, vec3(1.35));
                                }
                                lit += pt_lit;
                                if (mat_id == MAT_FOLIAGE) {
                                    lit += eval_foliage_sss(N, V, pL, p_rad, albedo, pt_sh);
                                }
                            }
                            // Warm indirect lantern bounce (cleanly capped above pyramid hoods so upper frieze stays cool moonlit)
                            vec3 bounce_pt = ci.rgb * (ci.w * atten * 0.040 * mix(0.18, 1.0, cap_mask)) * albedo * (1.0 - metallic) * micro_ao
                                           * (0.45 + 0.55 * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0));
                            lit += bounce_pt;
                        }
                    }
                }
                // Physical warm lantern courtyard bounce GI on dielectrics (attenuated above lantern hoods so upper frieze stays cool)
                float hood_gi_mask = mix(0.18, 1.0, 1.0 - smoothstep(3.35, 4.25, v_world_pos.y));
                lit += pt_courtyard_gi * hood_gi_mask * albedo * (1.0 - metallic) * micro_ao * (0.55 + 0.45 * clamp(-N.y * 0.5 + 0.5, 0.0, 1.0));
            }
        }

        // 5. HDR Emissive (smoothly graded Frosted Glass amber core keeps wrought-iron mullions crisp)
        if (emissive > 0.001) {
            if (mat_id == MAT_FROSTED_GLASS) {
                float core = pow(NdotV, 2.2);
                vec3 core_col = mix(albedo * 0.85, vec3(1.0, 0.92, 0.72), core);
                lit += core_col * (emissive * (1.2 + 4.8 * core));
            } else {
                float rim_glow = 0.6 + 0.4 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.0);
                lit += albedo * emissive * (1.8 + 1.2 * rim_glow);
            }
        }

        // 6. Height-Attenuated Directional Aerial Perspective + Localized Volumetric Lantern Mist Halos
        if (sky_on) {
            vec3 view_dir = -V;
            float fog_density = max(ubo.atmo_sky_zenith_fog.w, 0.0);
            if (fog_density > 0.0) {
                float eff_dist = max(cam_dist - 4.5, 0.0);
                float h_atten = exp(-max(v_world_pos.y, 0.0) * 0.14);
                float fog_f = clamp(1.0 - exp(-eff_dist * fog_density * 0.55 * h_atten), 0.0, 0.72);
                vec3 fog_col = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(0.32 + max(view_dir.y, 0.0) * 0.45, 0.0, 0.65));
                if (sun_int > 0.001) {
                    float sun_mie = pow(max(dot(view_dir, sun_L), 0.0), 5.0) * 0.22 * sun_int;
                    fog_col += ubo.atmo_sun_col_size.rgb * sun_mie;
                }
                if (moon_int > 0.01) {
                    float moon_mie = pow(max(dot(view_dir, moon_L), 0.0), 7.0) * 0.22 * moon_int;
                    fog_col += ubo.atmo_moon_col_stars.rgb * moon_mie;
                }
                lit = mix(lit, fog_col, fog_f);
            }

            if (!cubemap_pass) {
                lit += eval_point_air_scatter(ubo.eye_and_flags.xyz, view_dir, cam_dist, sun_int);
            }
        } else if (is_floor) {
            vec3 backdrop_lin = vec3(0.00518, 0.00749, 0.01161);
            float fog = smoothstep(14.0, 34.0, length(v_world_pos.xz));
            lit = mix(lit, backdrop_lin, fog * 0.92);
        }

        out_hdr = max(lit, vec3(0.0));
    }

    // Output unclamped linear HDR + MRT #1 Normal/Roughness/Reflectivity GBuffer
    out_color = vec4(out_hdr, is_alpha ? alpha : 1.0);
    out_nr = vec4(oct_encode(out_N), out_rough, out_refl);
}
