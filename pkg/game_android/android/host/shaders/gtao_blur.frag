#version 450
precision highp float;

layout(set = 0, binding = 0) uniform sampler2D u_gtao_raw;

layout(push_constant) uniform BlurPc {
    vec4 params; // xy = inv half-res texel size
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 center = texture(u_gtao_raw, v_uv).rgb;
    float ao_c   = center.r;
    float cs_c   = center.g;
    float dist_c = center.b;
    if (dist_c <= 0.001) {
        out_color = vec4(1.0, 1.0, 0.0, 1.0);
        return;
    }

    vec2 texel = pc.params.xy;
    float depth_sigma = max(0.28, dist_c * 0.045);

    float ao_sum = 0.0;
    float ao_wsum = 0.0;
    float cs_sum = 0.0;
    float cs_wsum = 0.0;

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * texel, vec2(0.001), vec2(0.999));
            vec3 s = texture(u_gtao_raw, suv).rgb;
            if (s.b <= 0.001) continue;

            float d_diff = abs(s.b - dist_c);
            float spatial_w = exp(-float(dx * dx + dy * dy) / 4.5);
            float depth_w = exp(-d_diff / depth_sigma);
            float w = spatial_w * depth_w;
            ao_sum += s.r * w;
            ao_wsum += w;

            // Preserve crisp contact shadows: tight 3x3 edge-preserving filter eliminates IGN stipple only
            if (abs(dx) <= 1 && abs(dy) <= 1) {
                float cs_sp = exp(-float(dx * dx + dy * dy) / 1.15);
                float cs_dw = exp(-d_diff / (depth_sigma * 0.45));
                float cw = cs_sp * cs_dw;
                cs_sum += s.g * cw;
                cs_wsum += cw;
            }
        }
    }

    float blurred_ao = (ao_wsum > 1e-4) ? (ao_sum / ao_wsum) : ao_c;
    float crisp_cs   = (cs_wsum > 1e-4) ? (cs_sum / cs_wsum) : cs_c;
    out_color = vec4(blurred_ao, crisp_cs, dist_c, 1.0);
}
