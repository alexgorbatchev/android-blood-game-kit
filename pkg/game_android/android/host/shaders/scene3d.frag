#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
    mat4 view_proj;
    mat4 light_vp;
    vec4 eye_and_flags;
    vec4 light_dir_amb;
    vec4 point_pos_radius[4];
    vec4 point_col_int[4];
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

vec3 linear_to_srgb(vec3 l) {
    vec3 c = max(l, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

float sample_shadow(vec4 lc, float ndl) {
    if ((v_flags & 8u) == 0u) return 1.0;
    vec3 proj = lc.xyz / max(lc.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0018 * (1.0 - ndl), 0.0006);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float vis = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            float d = texture(u_shadow_map, uv + vec2(float(x), float(y)) * texel).r;
            vis += (proj.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}

void main() {
    vec4 tex_sample = texture(u_albedo_tex, v_uv);
    vec3 albedo = v_base_color.rgb * tex_sample.rgb;
    float alpha = v_base_color.a * tex_sample.a;
    bool is_alpha = (v_flags & 0x400u) != 0u;
    bool is_unlit = (v_flags & 0x800u) != 0u;

    if (is_alpha && alpha <= 0.001) {
        discard;
    }

    float emissive = max(v_mat.z, 0.0);
    vec3 lit;

    if (is_unlit) {
        lit = albedo + albedo * emissive;
    } else {
        vec3 N = normalize(v_world_normal);
        vec3 V = normalize(ubo.eye_and_flags.xyz - v_world_pos);
        vec3 L = normalize(ubo.light_dir_amb.xyz);

        bool is_floor = (v_flags & 0x100u) != 0u;
        if (is_floor && N.y > 0.5) {
            vec2 g1 = abs(fract(v_world_pos.xz - 0.5) - 0.5) / max(fwidth(v_world_pos.xz), vec2(1e-4));
            float line1 = 1.0 - min(min(g1.x, g1.y), 1.0);
            vec2 g5 = abs(fract(v_world_pos.xz * 0.2 - 0.5) - 0.5) / max(fwidth(v_world_pos.xz * 0.2), vec2(1e-4));
            float line5 = 1.0 - min(min(g5.x, g5.y), 1.0);
            float dist = length(v_world_pos.xz);
            float fade = smoothstep(26.0, 4.0, dist);
            albedo = mix(albedo, albedo * 1.38 + vec3(0.015), line1 * 0.35 * fade);
            albedo = mix(albedo, albedo * 1.70 + vec3(0.03), line5 * 0.55 * fade);
        }

        float roughness = clamp(v_mat.x > 0.0 ? v_mat.x : (is_floor ? 0.85 : 0.42), 0.08, 1.0);
        float metallic = clamp(v_mat.y, 0.0, 1.0);

        float ndl = max(dot(N, L), 0.0);
        float shadow = sample_shadow(v_light_clip, ndl);
        // Keep shadows rich, not pitch black
        float sun_vis = mix(0.28, 1.0, shadow);

        vec3 fill_dir = normalize(vec3(-0.6, 0.35, -0.5));
        float fill = max(dot(N, fill_dir), 0.0) * 0.20;

        vec3 sky_col = vec3(0.16, 0.21, 0.30);
        vec3 gnd_col = vec3(0.04, 0.05, 0.07);
        vec3 hemi = mix(gnd_col, sky_col, N.y * 0.5 + 0.5) * ubo.light_dir_amb.w;

        // Roughness/metallic-aware Blinn-Phong specular
        vec3 H = normalize(L + V);
        float spec_pow = mix(96.0, 8.0, roughness);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        float spec_norm = mix(0.45, 0.05, roughness);
        vec3 spec = F0 * (pow(max(dot(N, H), 0.0), spec_pow) * spec_norm * 4.0 * shadow * step(0.0, ndl));

        float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * (is_floor ? 0.02 : 0.14);
        vec3 diff_albedo = albedo * (1.0 - metallic * 0.7);

        lit = diff_albedo * (hemi + vec3(0.96, 0.95, 0.92) * ndl * 0.88 * sun_vis + vec3(0.55, 0.70, 0.95) * fill)
            + spec
            + sky_col * rim
            + albedo * emissive;

        // Up to 4 dynamic point lights (smooth inverse-square distance attenuation)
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
                    float p_ndl = max(dot(N, pL), 0.0);
                    vec3 pH = normalize(pL + V);
                    float p_spec = pow(max(dot(N, pH), 0.0), spec_pow) * spec_norm * 4.0 * step(0.0, p_ndl);
                    vec3 p_rad = ci.rgb * (ci.w * atten);
                    lit += (diff_albedo * p_ndl + F0 * p_spec) * p_rad;
                }
            }
        }

        if (is_floor) {
            vec3 backdrop_lin = vec3(0.00518, 0.00749, 0.01161);
            float fog = smoothstep(14.0, 34.0, length(v_world_pos.xz));
            lit = mix(lit, backdrop_lin, fog * 0.92);
        }

        lit = lit / (vec3(1.0) + lit * 0.18);
    }

    if ((v_flags & 4u) != 0u) {
        lit = linear_to_srgb(lit);
    }
    out_color = vec4(lit, is_alpha ? alpha : 1.0);
}
