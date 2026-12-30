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
    float dist_c = center.b;
    if (dist_c <= 0.001) {
        out_color = vec4(1.0, 1.0, 0.0, 1.0);
        return;
    }

    vec2 texel = pc.params.xy;
    const mediump float k_ao[9] = float[9](1.0, 0.8025, 0.6440, 0.0, 0.4148, 0.3329, 0.0, 0.0, 0.1720);
    const mediump float k_cs[3] = float[3](1.0, 0.5769, 0.3329);

    mediump float ao_sum = center.r;
    mediump float ao_wsum = 1.0;
    mediump float cs_sum = center.g;
    mediump float cs_wsum = 1.0;

    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) continue;
            vec2 suv = clamp(v_uv + vec2(float(dx), float(dy)) * texel, vec2(0.0), vec2(1.0));
            vec3 s = texture(u_gtao_raw, suv).rgb;
            if (s.b <= 0.001) continue;

            mediump float w_d = exp(-abs(s.b - dist_c) * 3.2);
            int r2 = dx * dx + dy * dy;
            mediump float w_ao = k_ao[r2] * w_d;
            ao_sum += s.r * w_ao;
            ao_wsum += w_ao;

            if (r2 <= 2) {
                mediump float w_cs = k_cs[r2] * w_d;
                cs_sum += s.g * w_cs;
                cs_wsum += w_cs;
            }
        }
    }

    out_color = vec4(ao_sum / max(ao_wsum, 1e-4), cs_sum / max(cs_wsum, 1e-4), dist_c, 1.0);
}
