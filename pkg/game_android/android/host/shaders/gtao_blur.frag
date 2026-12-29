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

    float ao_sum = 0.0;
    float ao_wsum = 0.0;
    float cs_sum = 0.0;
    float cs_wsum = 0.0;

    // Exact Metal v5 gtao_blur_fs weights (depth exp(-|dd|*3.2), AO spatial 0.22, CS 3x3 spatial 0.55)
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
            vec3 s = texture(u_gtao_raw, suv).rgb;
            if (s.b <= 0.001) continue;

            float w_d = exp(-abs(s.b - dist_c) * 3.2);
            float w_ao = exp(-float(dx * dx + dy * dy) * 0.22) * w_d;
            ao_sum += s.r * w_ao;
            ao_wsum += w_ao;

            if (abs(dx) <= 1 && abs(dy) <= 1) {
                float w_cs = exp(-float(dx * dx + dy * dy) * 0.55) * w_d;
                cs_sum += s.g * w_cs;
                cs_wsum += w_cs;
            }
        }
    }

    float blurred_ao = (ao_wsum > 1e-5) ? (ao_sum / ao_wsum) : ao_c;
    float crisp_cs   = (cs_wsum > 1e-5) ? (cs_sum / cs_wsum) : cs_c;
    out_color = vec4(blurred_ao, crisp_cs, dist_c, 1.0);
}
