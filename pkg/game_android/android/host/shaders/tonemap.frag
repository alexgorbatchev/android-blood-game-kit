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

layout(set = 0, binding = 1) uniform sampler2D u_hdr_color;
layout(set = 0, binding = 2) uniform sampler2D u_gtao;
layout(set = 0, binding = 3) uniform sampler2D u_bloom;
layout(set = 0, binding = 4) uniform sampler2D u_depth;

layout(push_constant) uniform TonemapPc {
    vec4 sun_uv_strength; // xy = projected sun UV, z = god-ray weight (elev_fade * align_fade * clamp(sun_int,0,2.2)), w = unused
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

void main() {
    vec3 hdr = max(texture(u_hdr_color, v_uv).rgb, vec3(0.0));
    float depth = texture(u_depth, v_uv).r;
    vec2 ao_cs = texture(u_gtao, v_uv).rg;
    float ao = ao_cs.r;
    float contact_vis = ao_cs.g;
    vec3 bloom_col = max(texture(u_bloom, v_uv).rgb, vec3(0.0));

    // Apply sharpened Horizon GTAO + 6-tap Screen-Space Contact Shadows to geometry pixels
    // (preserves blazing HDR emissives and sky — exact Metal v8 parity)
    if (depth < 0.9999) {
        float luma = dot(hdr, vec3(0.2126, 0.7152, 0.0722));
        float ao_curved = pow(clamp(ao, 0.0, 1.0), 1.65);
        float ao_weight = mix(0.88, 0.08, smoothstep(1.1, 4.5, luma));
        float cs_weight = mix(0.90, 0.06, smoothstep(1.4, 5.0, luma));
        hdr *= mix(1.0, ao_curved, ao_weight) * mix(1.0, contact_vis, cs_weight);
    }

    // Subtle Golden Hour 12-tap radial volumetric crepuscular god-rays streaming through the arches
    if (pc.sun_uv_strength.z > 0.001) {
        vec2 sun_uv = pc.sun_uv_strength.xy;
        float godray_str = pc.sun_uv_strength.z;
        vec2 delta = sun_uv - v_uv;
        float dist_uv = length(delta);
        vec2 step_uv = delta * (min(dist_uv, 0.85) / max(dist_uv, 1e-4)) * (1.0 / 12.0);

        float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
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
        hdr += shaft_col * (shaft * radial_falloff * godray_str * 0.25);
    }

    // Add 5-mip energy-conserving Jimenez HDR bloom (exact Metal 0.092 mix)
    float bloom_strength = clamp(ubo.atmo_gnd_amb_bloom.w, 0.0, 2.0);
    hdr += bloom_col * (0.092 * bloom_strength);

    // Exposure + AgX Punchy filmic tone mapping -> sRGB
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05);
    vec3 lin = agx_punchy(hdr * exposure);
    vec3 srgb = linear_to_srgb(lin);

    // Subtle optical vignette (0.10) applied in sRGB space (exact Metal parity!)
    vec2 vig_uv = v_uv * 2.0 - 1.0;
    float vig = clamp(1.0 - 0.10 * dot(vig_uv, vig_uv), 0.78, 1.0);
    srgb *= vig;

    // Triangular-PDF dither to eliminate 8-bit sky & shadow gradient banding
    float n1 = hash21(gl_FragCoord.xy);
    float n2 = hash21(gl_FragCoord.xy + vec2(13.7, 29.3));
    float dither = (n1 + n2 - 1.0) / 255.0;
    srgb = clamp(srgb + vec3(dither), 0.0, 1.0);

    uint flags = floatBitsToUint(ubo.eye_and_flags.w);
    // flags & 4u: UNORM swapchain (output sRGB directly). Otherwise SRGB swapchain (convert back to linear so hardware sRGB encodes exact srgb).
    vec3 out_rgb = ((flags & 4u) != 0u) ? srgb : srgb_to_linear(srgb);
    out_color = vec4(out_rgb, 1.0);
}
