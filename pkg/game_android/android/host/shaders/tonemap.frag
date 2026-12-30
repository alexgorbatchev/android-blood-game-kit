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
    vec4 screen_params; // .xy = inv viewport, .z = aspect, .w = uintBitsToFloat(pbr_layer_mask)
} ubo;

layout(set = 0, binding = 1) uniform sampler2D u_hdr_color;
layout(set = 0, binding = 2) uniform sampler2D u_gtao;
layout(set = 0, binding = 3) uniform sampler2D u_bloom;
layout(set = 0, binding = 4) uniform sampler2D u_depth;
layout(set = 0, binding = 5) uniform sampler2D u_gbuf_nr;
layout(set = 0, binding = 6) uniform sampler2D u_ssr_blur;
layout(set = 0, binding = 7) uniform sampler2D u_ssgi_blur;

layout(push_constant) uniform TonemapPc {
    vec4 sun_uv_strength; // xy = projected sun UV, z = god-ray weight, w = focus and strength of the lens as half floats
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

// Exact AgX inset & outset 3x3 matrices (column-major in GLSL)
const mat3 k_agx_inset = mat3(
    vec3(0.842479062253094,  0.0423282422610123, 0.0423756549057051),
    vec3(0.0784335999999992, 0.878468636469772,  0.0784336         ),
    vec3(0.0792237451477643, 0.0791661274605434, 0.879142973793104 )
);

const mat3 k_agx_outset = mat3(
    vec3( 1.19687900512017,   -0.0528968517574562, -0.0529716355144438),
    vec3(-0.0980208811401368,  1.15190312990417,   -0.0980434501171241),
    vec3(-0.0990297440797205, -0.0989611768448433,  1.15107367264116  )
);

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

vec3 reconstruct_world(vec2 uv, float depth, uint rot) {
    vec2 clip_unrot = unrotate_ndc(uv * 2.0 - 1.0, rot);
    vec4 wp = ubo.inv_view_proj * vec4(clip_unrot, depth, 1.0);
    float w = (wp.w >= 0.0) ? max(wp.w, 1e-6) : min(wp.w, -1e-6);
    return wp.xyz / w;
}

vec3 agx_default_contrast_approx(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

// AgX Punchy filmic tone mapping (returns linear display-referred RGB in [0, 1])
vec3 agx_punchy(vec3 val) {
    const float min_ev = -12.47393;
    const float max_ev = 4.026069;
    val = max(val, vec3(0.0));
    val = k_agx_inset * val;
    val = clamp(log2(max(val, vec3(1e-10))), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);

    // Punchy look (CDL power + saturation — exact parity with macOS Metal)
    val = pow(max(val, vec3(0.0)), vec3(1.26));
    const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
    float luma = dot(val, lw);
    val = vec3(luma) + 1.32 * (val - vec3(luma));

    val = k_agx_outset * val;
    return pow(clamp(val, 0.0, 1.0), vec3(2.2));
}

vec3 linear_to_srgb(vec3 l) {
    vec3 c = max(l, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, greaterThan(c, vec3(0.04045)));
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Radius of the blur at `z` units from the camera: nothing near the focus (`lens.x`), then more and more.
float lens_blur(float z, vec2 lens) {
    return min(lens.y * max(abs(z - lens.x) - 0.05 * lens.x, 0.0) / max(z, 1e-3), 0.012);
}

float view_z(float depth) {
    return 1.0 / max(ubo.inv_view_proj[2].w * depth + ubo.inv_view_proj[3].w, 1e-6);
}

void main() {
    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    uint rot = flags & 3u;

    vec4 scene = texture(u_hdr_color, v_uv);
    float depth = texture(u_depth, v_uv).r;
    vec2 lens = unpackHalf2x16(floatBitsToUint(pc.sun_uv_strength.w));
    if (lens.y > 0.0) {
        // The blur is measured in shares of the shorter side of the screen.
        float pixel = max(ubo.screen_params.x, ubo.screen_params.y);
        vec2 side = ubo.screen_params.xy / pixel;
        float r0 = lens_blur(view_z(depth), lens);
        if (r0 > 0.6 * pixel) {
            int taps = (flags & 256u) != 0u ? 7 : 14;
            float turn = ign_noise(gl_FragCoord.xy) * 6.2831853;
            vec3 sum = scene.rgb;
            float total = 1.0;
            for (int i = 0; i < taps; i++) {
                float a = turn + float(i) * 2.3999632;
                float d = r0 * sqrt((float(i) + 0.5) / float(taps));
                vec2 at = v_uv + vec2(cos(a), sin(a)) * d * side;
                // What is sharp there stays there.
                float r = lens_blur(view_z(textureLod(u_depth, at, 0.0).r), lens);
                float w = clamp((r - d) / pixel + 1.0, 0.0, 1.0);
                sum += textureLod(u_hdr_color, at, 0.0).rgb * w;
                total += w;
            }
            scene.rgb = sum / total;
        }
    }
    vec3 hdr = max(scene.rgb, vec3(0.0));
    vec3 ao_cs_d = texture(u_gtao, v_uv).rgb;
    float ao = ao_cs_d.r;
    float contact_vis = ao_cs_d.g;
    float bloom_strength = clamp(ubo.atmo_gnd_amb_bloom.w, 0.0, 2.0);
    vec3 bloom_col = (bloom_strength > 0.001) ? max(texture(u_bloom, v_uv).rgb, vec3(0.0)) : vec3(0.0);

    bool sky_on = ubo.atmo_sky_params.x > 0.5;
    vec3 sun_dir = safe_normalize(ubo.atmo_sun_dir_int.xyz, vec3(0.46, 0.82, 0.34));
    float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0);

    bool has_ssgi = (flags & 512u) == 0u;
    bool has_ssr  = (flags & 1024u) == 0u;

    // Apply sharpened GTAO + 6-tap contact shadows + denoised SSGI bounce + denoised SSR reflections (exact Metal v11 parity)
    if (depth < 0.9999) {
        float luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
        float ao_curved = pow(clamp(ao, 0.0, 1.0), 1.85);
        float ao_weight = mix(0.92, 0.06, smoothstep(1.2, 4.8, luma));
        float cs_weight = mix(0.90, 0.06, smoothstep(1.4, 5.0, luma));
        hdr *= mix(1.0, mix(1.0, ao_curved, ao_weight) * mix(1.0, contact_vis, cs_weight), clamp(scene.a, 0.0, 1.0));

        if (has_ssgi || has_ssr) {
            vec4 nr = texture(u_gbuf_nr, v_uv);
            float roughness = nr.b;
            float refl_mask = nr.a;

            if (has_ssgi) {
                vec3 ssgi = max(texture(u_ssgi_blur, v_uv).rgb, vec3(0.0));
                float hl_damp = mix(1.0, 0.25, smoothstep(0.8, 3.2, luma));
                float gi_mat_w = 1.0 - clamp(refl_mask, 0.0, 1.0) * 0.85;
                float gh_c = (sky_on && sun_int > 0.25 && sun_dir.y < 0.36)
                    ? ((1.0 - smoothstep(0.14, 0.36, sun_dir.y)) * smoothstep(0.25, 0.85, sun_int))
                    : 0.0;
                vec3 gi_tint = mix(vec3(1.0), vec3(0.54, 0.76, 1.32), gh_c * (1.0 - smoothstep(0.10, 0.55, luma)));
                float ssgi_strength = mix(0.28, 0.42, smoothstep(0.15, 1.2, sun_int)) * mix(1.0, 0.48, gh_c);
                hdr += ssgi * gi_tint * (ssgi_strength * gi_mat_w * hl_damp * mix(0.45, 1.0, ao_curved));
            }

            if (has_ssr && refl_mask > 0.02 && roughness < 0.42) {
                vec4 ssr = texture(u_ssr_blur, v_uv);
                if (ssr.a > 0.005) {
                    vec3 N = oct_decode(nr.rg);
                    vec3 P = reconstruct_world(v_uv, depth, rot);
                    vec3 V = safe_normalize(ubo.eye_and_flags.xyz - P, vec3(0.0, 0.0, 1.0));
                    float NdotV = max(dot(N, V), 1e-4);
                    vec3 ssr_col = max(ssr.rgb, vec3(0.0));
                    float ssr_w;
                    if (refl_mask > 0.78 && roughness < 0.08) {
                        ssr_w = clamp(ssr.a * mix(0.55, 0.92, pow(clamp(1.0 - max(dot(N, V), 0.0), 0.0, 1.0), 2.5)), 0.0, 0.92);
                    } else if (refl_mask >= 0.60) {
                        float metal_f = (refl_mask - 0.60) * 2.5;
                        float fresnel_w = mix(0.45, 0.90, pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.8))
                                        * (1.0 - smoothstep(0.04, 0.42, roughness))
                                        * mix(0.65, 1.0, metal_f);
                        float satin_t = smoothstep(0.06, 0.14, roughness);
                        if (satin_t > 0.01) {
                            vec3 c_tint = clamp(hdr / max(max(hdr.r, max(hdr.g, hdr.b)), 0.04), vec3(0.35), vec3(1.0));
                            ssr_col = mix(ssr_col, ssr_col * mix(vec3(1.0), c_tint, 0.65), satin_t);
                        }
                        ssr_w = clamp(ssr.a * fresnel_w, 0.0, 0.92);
                    } else {
                        float diel_s = clamp(refl_mask * 2.0, 0.0, 1.0);
                        float fresnel_w = clamp(0.14 + 0.80 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.5), 0.14, 0.88) * diel_s;
                        ssr_w = clamp(ssr.a * fresnel_w, 0.0, 0.92);
                    }
                    hdr = mix(hdr, ssr_col, ssr_w);
                }
            }
        }
    }

    // Subtle Golden Hour 12-tap radial volumetric crepuscular god-rays (reuses gtao.b cam_dist!)
    if (pc.sun_uv_strength.z > 0.001) {
        float cam_dist = (depth < 0.9999 && ao_cs_d.b > 0.001) ? ao_cs_d.b : 100.0;
        float depth_mask = smoothstep(6.5, 15.0, cam_dist);
        if (depth_mask > 0.001) {
            vec2 sun_uv = pc.sun_uv_strength.xy;
            float godray_str = pc.sun_uv_strength.z;
            vec2 delta = sun_uv - v_uv;
            float dist_uv = length(delta);
            vec2 step_uv = delta * (min(dist_uv, 0.85) / max(dist_uv, 1e-4)) * (1.0 / 12.0);

            float jitter = ign_noise(gl_FragCoord.xy);
            vec2 sample_uv = v_uv + step_uv * jitter;

            float illum_decay = 1.0;
            float ray_acc = 0.0;
            for (int i = 0; i < 12; i++) {
                if (sample_uv.x >= 0.0 && sample_uv.x <= 1.0 && sample_uv.y >= 0.0 && sample_uv.y <= 1.0) {
                    float sd = texture(u_depth, sample_uv).r;
                    if (sd >= 0.9999) {
                        vec2 e2 = min(sample_uv, 1.0 - sample_uv);
                        float ef = smoothstep(0.0, 0.06, min(e2.x, e2.y));
                        ray_acc += illum_decay * ef;
                    }
                }
                sample_uv += step_uv;
                illum_decay *= 0.86;
            }
            float shaft = ray_acc * (1.0 / 5.26);
            float radial_falloff = exp(-dist_uv * 1.45);
            vec3 shaft_col = ubo.atmo_sun_col_size.rgb * vec3(1.12, 0.86, 0.62);
            hdr += shaft_col * (shaft * radial_falloff * godray_str * 0.32 * depth_mask);
        }
    }

    // Add 5-mip energy-conserving Jimenez HDR bloom (exact Metal v11 0.072 mix + punchy Noon day exposure)
    float day_exp = mix(1.0, 1.12, smoothstep(1.5, 5.0, sun_int) * smoothstep(0.22, 0.48, sun_dir.y));
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05) * day_exp;
    hdr += bloom_col * (0.072 * bloom_strength);

    // Subtle optical edge chromatic aberration (reuses already-fetched `scene.rb`, saving 2 full-res fetches)
    vec2 rad_dir = v_uv - 0.5;
    float rad2 = dot(rad_dir, rad_dir);
    if (rad2 > 0.03 && !(lens.y > 0.0)) {
        vec2 ca_off = rad_dir * (0.70 * rad2) * ubo.screen_params.xy;
        float dr = max(texture(u_hdr_color, v_uv + ca_off).r, 0.0) - max(scene.r, 0.0);
        float db = max(texture(u_hdr_color, v_uv - ca_off).b, 0.0) - max(scene.b, 0.0);
        hdr.r = max(hdr.r + dr * 0.55, 0.0);
        hdr.b = max(hdr.b + db * 0.55, 0.0);
    }

    // Exposure + AgX Punchy filmic tone mapping -> sRGB
    vec3 lin = agx_punchy(hdr * exposure);
    vec3 srgb = linear_to_srgb(lin);

    // Subtle optical vignette (0.10) applied in sRGB space (exact Metal parity)
    vec2 vig_uv = v_uv * 2.0 - 1.0;
    float vig = clamp(1.0 - 0.10 * dot(vig_uv, vig_uv), 0.78, 1.0);
    srgb *= vig;

    // Ultra-subtle optical film grain (+-0.005) + triangular-PDF dither (eliminates 8-bit sky & shadow banding)
    float srgb_luma = dot(srgb, vec3(0.2126, 0.7152, 0.0722));
    float grain_env = smoothstep(0.02, 0.25, srgb_luma) * (1.0 - smoothstep(0.78, 0.98, srgb_luma));
    float grain = (ign_noise(gl_FragCoord.xy + vec2(ubo.atmo_sky_params.z * 37.0, 11.3)) - 0.5) * 0.010 * grain_env;
    float n1 = ign_noise(gl_FragCoord.xy);
    float n2 = ign_noise(gl_FragCoord.xy + vec2(13.7, 29.3));
    float dither = (n1 + n2 - 1.0) / 255.0;
    srgb = clamp(srgb + vec3(grain + dither), 0.0, 1.0);

    // flags & 4u: UNORM swapchain (output sRGB directly). Otherwise SRGB swapchain (convert back to linear so hardware sRGB encodes exact srgb).
    vec3 out_rgb = ((flags & 4u) != 0u) ? srgb : srgb_to_linear(srgb);
    out_color = vec4(out_rgb, 1.0);
}
