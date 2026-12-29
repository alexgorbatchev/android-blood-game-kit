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

layout(set = 0, binding = 1) uniform sampler2D u_shadow_map;
layout(set = 1, binding = 0) uniform sampler2D u_albedo_tex;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec4 v_base_color;
layout(location = 3) in vec2 v_uv;
layout(location = 4) in vec4 v_mat;
layout(location = 5) in vec4 v_light_clip;
layout(location = 6) flat in uint v_flags;

layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

const vec2 k_poisson16[16] = vec2[16](
    vec2(-0.94201624, -0.39906216), vec2( 0.94558609, -0.76890725),
    vec2(-0.09418410, -0.92938870), vec2( 0.34495938,  0.29387760),
    vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543,  0.27676845), vec2( 0.97484398,  0.75648379),
    vec2( 0.44323325, -0.97511554), vec2( 0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023), vec2( 0.79197514,  0.19090188),
    vec2(-0.24188840,  0.99706507), vec2(-0.81409955,  0.91437590),
    vec2( 0.19984126,  0.78641367), vec2( 0.14383161, -0.14100790)
);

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

float D_GGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float G_SchlickGGX(float NdotX, float k) {
    return NdotX / max(NdotX * (1.0 - k) + k, 1e-6);
}

float G_Smith(float NdotV, float NdotL, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return G_SchlickGGX(NdotV, k) * G_SchlickGGX(NdotL, k);
}

vec3 F_Schlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 F_SchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 eval_pbr_light(
    vec3 N, vec3 V, vec3 L, vec3 radiance,
    vec3 albedo, float roughness, float metallic, vec3 F0
) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NdotV = max(dot(N, V), 1e-4);
    vec3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    float D = D_GGX(NdotH, roughness);
    float G = G_Smith(NdotV, NdotL, roughness);
    vec3 F = F_Schlick(HdotV, F0);

    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

float sample_shadow_pcf16(vec4 lc, float ndl) {
    if ((v_flags & 8u) == 0u) return 1.0;
    vec3 proj = lc.xyz / max(lc.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0020 * (1.0 - ndl), 0.0005);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float angle = ign * 6.2831853;
    float ca = cos(angle);
    float sa = sin(angle);
    vec2 rad = texel * 1.8;

    float vis = 0.0;
    for (int i = 0; i < 16; i++) {
        vec2 p = k_poisson16[i];
        vec2 rot_off = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = texture(u_shadow_map, uv + rot_off * rad).r;
        vis += (proj.z - bias <= d) ? 1.0 : 0.0;
    }
    float shadow = vis * (1.0 / 16.0);
    vec2 edge = min(uv, 1.0 - uv);
    float edge_fade = smoothstep(0.0, 0.03, min(edge.x, edge.y));
    return mix(1.0, shadow, edge_fade);
}

vec3 eval_sky_reflection(vec3 R, float roughness, vec3 sun_L, float sun_int, vec3 moon_L, float moon_int) {
    vec3 zenith = ubo.atmo_sky_zenith_fog.rgb;
    vec3 horizon = ubo.atmo_sky_horiz_exp.rgb;
    vec3 ground = ubo.atmo_gnd_amb_bloom.rgb;

    float elev = max(R.y, 0.0);
    vec3 sharp_sky = mix(zenith, horizon, pow(1.0 - elev, 3.2));
    float low_sun = clamp(1.0 - abs(sun_L.y) * 2.5, 0.0, 1.0);
    sharp_sky += ubo.atmo_sun_col_size.rgb * pow(1.0 - elev, 7.0) * low_sun * clamp(sun_int * 0.4, 0.0, 1.0) * 0.35;
    if (R.y < 0.0) {
        sharp_sky = mix(horizon, ground, smoothstep(0.0, -0.22, R.y));
    }

    // Blurred hemispherical average for rougher reflections
    vec3 rough_sky = mix(ground, mix(horizon, zenith, 0.45), R.y * 0.5 + 0.5);
    vec3 env = mix(sharp_sky, rough_sky, roughness * roughness);

    // Directional sun/moon specular glow in environment reflection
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

void main() {
    vec4 tex_sample = texture(u_albedo_tex, v_uv);
    vec3 albedo = v_base_color.rgb * tex_sample.rgb;
    float alpha = v_base_color.a * tex_sample.a;
    bool is_alpha = (v_flags & 0x400u) != 0u;
    bool is_unlit = (v_flags & 0x800u) != 0u;
    bool shadow_is_moon = (v_flags & 16u) != 0u;

    if (is_alpha && alpha <= 0.001) {
        discard;
    }

    float emissive = max(v_mat.z, 0.0);
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05);
    float bloom = max(ubo.atmo_gnd_amb_bloom.w, 0.0);
    bool sky_on = ubo.atmo_sky_params.x > 0.5;
    float ambient_scale = max(ubo.atmo_sky_params.w, 0.0);

    vec3 out_rgb;

    if (is_unlit) {
        if (emissive > 0.001) {
            out_rgb = aces_tonemap((albedo + albedo * emissive * (1.0 + bloom * 0.6)) * exposure);
        } else {
            out_rgb = albedo;
        }
    } else {
        vec3 N = normalize(v_world_normal);
        vec3 to_eye = ubo.eye_and_flags.xyz - v_world_pos;
        float cam_dist = length(to_eye);
        vec3 V = to_eye / max(cam_dist, 1e-4);
        float NdotV = max(dot(N, V), 1e-4);
        vec3 R = reflect(-V, N);

        bool is_floor = (v_flags & 0x100u) != 0u;
        if (is_floor && N.y > 0.5) {
            vec2 g1 = abs(fract(v_world_pos.xz - 0.5) - 0.5) / max(fwidth(v_world_pos.xz), vec2(1e-4));
            float line1 = 1.0 - min(min(g1.x, g1.y), 1.0);
            vec2 g5 = abs(fract(v_world_pos.xz * 0.2 - 0.5) - 0.5) / max(fwidth(v_world_pos.xz * 0.2), vec2(1e-4));
            float line5 = 1.0 - min(min(g5.x, g5.y), 1.0);
            float dist_xz = length(v_world_pos.xz);
            float fade = smoothstep(30.0, 4.0, dist_xz);
            albedo = mix(albedo, albedo * 1.35 + vec3(0.012), line1 * 0.30 * fade);
            albedo = mix(albedo, albedo * 1.65 + vec3(0.025), line5 * 0.50 * fade);
        }

        float roughness = clamp(v_mat.x > 0.0 ? v_mat.x : (is_floor ? 0.85 : 0.42), 0.045, 1.0);
        float metallic = clamp(v_mat.y, 0.0, 1.0);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);

        vec3 lit = vec3(0.0);
        vec3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
        float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0);
        vec3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
        float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0);

        if (sky_on) {
            // 1. Directional Sun PBR + 16-tap PCF Shadow
            if (sun_int > 0.001) {
                float sun_ndl = max(dot(N, sun_L), 0.0);
                float sun_sh = shadow_is_moon ? 1.0 : sample_shadow_pcf16(v_light_clip, sun_ndl);
                lit += eval_pbr_light(N, V, sun_L, ubo.atmo_sun_col_size.rgb * sun_int, albedo, roughness, metallic, F0) * sun_sh;
            }
            // 2. Directional Moon PBR + 16-tap PCF Shadow at night
            if (moon_int > 0.001) {
                float moon_ndl = max(dot(N, moon_L), 0.0);
                float moon_sh = shadow_is_moon ? sample_shadow_pcf16(v_light_clip, moon_ndl) : 1.0;
                lit += eval_pbr_light(N, V, moon_L, ubo.atmo_moon_col_stars.rgb * moon_int, albedo, roughness, metallic, F0) * moon_sh;
            }

            // 3. Live Analytical Sky/Ground IBL (Diffuse + Roughness-Aware Specular Reflection)
            vec3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
            vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);

            vec3 sky_irr = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(N.y * 0.6 + 0.25, 0.0, 1.0));
            vec3 gnd_irr = ubo.atmo_gnd_amb_bloom.rgb;
            vec3 hemi_irr = mix(gnd_irr, sky_irr, N.y * 0.5 + 0.5);
            vec3 opp_dir = normalize(vec3(-sun_L.x, 0.45, -sun_L.z));
            float opp_fill = max(dot(N, opp_dir), 0.0) * 0.16;
            vec3 diff_ibl = kD_ibl * albedo * (hemi_irr * 0.72 + ubo.atmo_sky_horiz_exp.rgb * opp_fill) * ambient_scale;

            vec3 refl_env = eval_sky_reflection(R, roughness, sun_L, sun_int, moon_L, moon_int);
            float spec_weight = mix(1.0, 0.22, roughness * roughness) * ambient_scale;
            vec3 spec_ibl = F_ibl * refl_env * spec_weight;

            lit += diff_ibl + spec_ibl;
        } else {
            // Dark Studio Mode: Cook-Torrance GGX + 16-tap PCF + Studio Softbox IBL
            vec3 key_L = safe_normalize(ubo.light_dir_amb.xyz, vec3(0.46, 0.82, 0.34));
            float key_ndl = max(dot(N, key_L), 0.0);
            float key_sh = sample_shadow_pcf16(v_light_clip, key_ndl);
            float sun_vis = mix(0.10, 1.0, key_sh);
            lit += eval_pbr_light(N, V, key_L, vec3(1.0, 0.97, 0.93) * 2.65, albedo, roughness, metallic, F0) * sun_vis;

            vec3 fill_L = normalize(vec3(-0.62, 0.38, -0.52));
            lit += eval_pbr_light(N, V, fill_L, vec3(0.52, 0.70, 0.98) * 0.62, albedo, roughness, metallic, F0);

            vec3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
            vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);
            vec3 sky_col = vec3(0.22, 0.29, 0.42);
            vec3 gnd_col = vec3(0.05, 0.06, 0.09);
            float amb = ubo.light_dir_amb.w * ambient_scale;
            vec3 hemi = mix(gnd_col, sky_col, N.y * 0.5 + 0.5) * amb;
            vec3 refl_studio = mix(gnd_col, sky_col * 1.45, clamp(R.y * 0.5 + 0.5, 0.0, 1.0)) * amb;
            float gloss = 1.0 - roughness;
            refl_studio += vec3(0.95, 0.97, 1.0) * pow(max(dot(R, key_L), 0.0), mix(6.0, 128.0, gloss * gloss)) * (0.25 + 0.9 * gloss) * key_sh;

            lit += kD_ibl * albedo * hemi + F_ibl * refl_studio * mix(0.9, 0.22, roughness * roughness);
        }

        // Dynamic point lights (up to 4) with full Cook-Torrance GGX
        for (int i = 0; i < 4; i++) {
            vec4 pr = ubo.point_pos_radius[i];
            vec4 ci = ubo.point_col_int[i];
            if (pr.w > 0.0 && ci.w > 0.0) {
                vec3 to_l = pr.xyz - v_world_pos;
                float dist = length(to_l);
                if (dist < pr.w) {
                    vec3 pL = to_l / max(dist, 1e-4);
                    float ratio = dist / pr.w;
                    float win = max(1.0 - ratio * ratio, 0.0);
                    float atten = (win * win) / (1.0 + dist * dist * 0.25);
                    vec3 p_rad = ci.rgb * (ci.w * atten * 2.8);
                    lit += eval_pbr_light(N, V, pL, p_rad, albedo, roughness, metallic, F0);
                }
            }
        }

        // Emissive + Pseudo-Bloom Glow
        if (emissive > 0.0) {
            float rim_glow = 0.45 + 0.55 * pow(1.0 - NdotV, 2.0);
            lit += albedo * emissive * (1.0 + bloom * (0.55 + 0.45 * rim_glow));
        }

        // Aerial perspective fog (outdoor) or studio floor fade (dark studio)
        if (sky_on) {
            float fog_density = max(ubo.atmo_sky_zenith_fog.w, 0.0);
            if (fog_density > 0.0) {
                float fog_f = clamp(1.0 - exp(-cam_dist * fog_density), 0.0, 1.0);
                vec3 view_dir = -V;
                vec3 fog_col = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(max(view_dir.y, 0.0) * 0.45, 0.0, 0.5));
                if (sun_int > 0.001) {
                    float sun_mie = pow(max(dot(view_dir, sun_L), 0.0), 6.0) * 0.35 * sun_int;
                    fog_col += ubo.atmo_sun_col_size.rgb * sun_mie;
                }
                if (moon_int > 0.01) {
                    float moon_mie = pow(max(dot(view_dir, moon_L), 0.0), 8.0) * 0.18 * moon_int;
                    fog_col += ubo.atmo_moon_col_stars.rgb * moon_mie;
                }
                lit = mix(lit, fog_col, fog_f);
            }
        } else if (is_floor) {
            vec3 backdrop_lin = vec3(0.00518, 0.00749, 0.01161);
            float fog = smoothstep(14.0, 34.0, length(v_world_pos.xz));
            lit = mix(lit, backdrop_lin, fog * 0.92);
        }

        out_rgb = aces_tonemap(lit * exposure);
    }

    if ((v_flags & 4u) != 0u) {
        out_rgb = linear_to_srgb(out_rgb);
    }
    out_color = vec4(out_rgb, is_alpha ? alpha : 1.0);
}
