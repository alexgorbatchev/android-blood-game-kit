#version 450

layout(push_constant) uniform Pc {
    mat4 view_proj;
    vec4 eye_and_flags;
    vec4 light_dir_amb;
} pc;

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_world_normal;
layout(location = 2) in vec3 v_base_color;
layout(location = 3) flat in uint v_flags;

layout(location = 0) out vec4 out_color;

vec3 linear_to_srgb(vec3 l) {
    vec3 c = max(l, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

void main() {
    vec3 N = normalize(v_world_normal);
    vec3 V = normalize(pc.eye_and_flags.xyz - v_world_pos);
    vec3 L = normalize(pc.light_dir_amb.xyz);

    vec3 albedo = v_base_color;
    bool is_floor = (v_flags & 0x100u) != 0u;
    if (is_floor && N.y > 0.5) {
        // Subtle 1-meter and 5-meter physics-lab floor grid
        vec2 g1 = abs(fract(v_world_pos.xz - 0.5) - 0.5) / max(fwidth(v_world_pos.xz), vec2(1e-4));
        float line1 = 1.0 - min(min(g1.x, g1.y), 1.0);
        vec2 g5 = abs(fract(v_world_pos.xz * 0.2 - 0.5) - 0.5) / max(fwidth(v_world_pos.xz * 0.2), vec2(1e-4));
        float line5 = 1.0 - min(min(g5.x, g5.y), 1.0);
        float dist = length(v_world_pos.xz);
        float fade = smoothstep(26.0, 4.0, dist);
        albedo = mix(albedo, albedo * 1.38 + vec3(0.015), line1 * 0.35 * fade);
        albedo = mix(albedo, albedo * 1.7 + vec3(0.03), line5 * 0.55 * fade);
    }

    // Key directional + fill light + sky/ground hemisphere ambient
    float ndl = max(dot(N, L), 0.0);
    vec3 fill_dir = normalize(vec3(-0.6, 0.35, -0.5));
    float fill = max(dot(N, fill_dir), 0.0) * 0.22;

    vec3 sky_col = vec3(0.16, 0.21, 0.30);
    vec3 gnd_col = vec3(0.04, 0.05, 0.07);
    vec3 hemi = mix(gnd_col, sky_col, N.y * 0.5 + 0.5) * pc.light_dir_amb.w;

    // Blinn-Phong specular
    vec3 H = normalize(L + V);
    float spec_pow = is_floor ? 16.0 : 48.0;
    float spec_str = is_floor ? 0.06 : 0.22;
    float spec = pow(max(dot(N, H), 0.0), spec_pow) * spec_str * step(0.0, ndl);

    // Subtle Fresnel rim so dark-side silhouettes pop cleanly against backdrop
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * (is_floor ? 0.02 : 0.14);

    vec3 lit = albedo * (hemi + vec3(0.95, 0.94, 0.92) * ndl * 0.85 + vec3(0.55, 0.70, 0.95) * fill)
             + vec3(1.0) * spec
             + sky_col * rim;

    // Soft distance fog into backdrop (#10141c in linear)
    if (is_floor) {
        vec3 backdrop_lin = vec3(0.00518, 0.00749, 0.01161);
        float fog = smoothstep(14.0, 34.0, length(v_world_pos.xz));
        lit = mix(lit, backdrop_lin, fog * 0.92);
    }

    // Subtle Reinhard-ish highlight compression
    lit = lit / (vec3(1.0) + lit * 0.18);

    if ((v_flags & 4u) != 0u) {
        lit = linear_to_srgb(lit);
    }
    out_color = vec4(lit, 1.0);
}
