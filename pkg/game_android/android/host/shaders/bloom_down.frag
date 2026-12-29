#version 450
precision highp float;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform BloomDownPc {
    vec4 params; // xy = src texel size, z = mip_level (0 = prefilter), w = threshold (2.05)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Exact parity with Metal bloom_soft_threshold (threshold = 2.05, fixed knee = 0.45, clamp <= 40.0)
vec3 prefilter(vec3 c, float threshold) {
    c = clamp(c, vec3(0.0), vec3(40.0));
    float br = max(c.r, max(c.g, c.b));
    const float knee = 0.45;
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / max(4.0 * knee, 1e-5);
    float contrib = max(soft, br - threshold) / max(br, 1e-5);
    return c * max(contrib, 0.0);
}

vec3 sample_tap(vec2 uv, bool do_pre, float thresh) {
    vec3 c = texture(u_src, clamp(uv, vec2(0.0005), vec2(0.9995))).rgb;
    return do_pre ? prefilter(c, thresh) : max(c, vec3(0.0));
}

void main() {
    vec2 t = pc.params.xy;
    bool do_pre = pc.params.z < 0.5;
    float thresh = (pc.params.w > 0.0) ? pc.params.w : 2.05;

    // 13-tap Jimenez Dual-Kawase downsample pattern
    vec3 a = sample_tap(v_uv + vec2(-2.0, -2.0) * t, do_pre, thresh);
    vec3 b = sample_tap(v_uv + vec2( 0.0, -2.0) * t, do_pre, thresh);
    vec3 c = sample_tap(v_uv + vec2( 2.0, -2.0) * t, do_pre, thresh);

    vec3 d = sample_tap(v_uv + vec2(-1.0, -1.0) * t, do_pre, thresh);
    vec3 e = sample_tap(v_uv + vec2( 1.0, -1.0) * t, do_pre, thresh);

    vec3 f = sample_tap(v_uv + vec2(-2.0,  0.0) * t, do_pre, thresh);
    vec3 g = sample_tap(v_uv,                        do_pre, thresh);
    vec3 h = sample_tap(v_uv + vec2( 2.0,  0.0) * t, do_pre, thresh);

    vec3 i = sample_tap(v_uv + vec2(-1.0,  1.0) * t, do_pre, thresh);
    vec3 j = sample_tap(v_uv + vec2( 1.0,  1.0) * t, do_pre, thresh);

    vec3 k = sample_tap(v_uv + vec2(-2.0,  2.0) * t, do_pre, thresh);
    vec3 l = sample_tap(v_uv + vec2( 0.0,  2.0) * t, do_pre, thresh);
    vec3 m = sample_tap(v_uv + vec2( 2.0,  2.0) * t, do_pre, thresh);

    vec3 g0 = (d + e + i + j) * 0.25;
    vec3 g1 = (a + b + f + g) * 0.25;
    vec3 g2 = (b + c + g + h) * 0.25;
    vec3 g3 = (f + g + k + l) * 0.25;
    vec3 g4 = (g + h + l + m) * 0.25;

    vec3 res;
    if (do_pre) {
        // Karis average on mip 0 prevents specular firefly flickering
        float w0 = 0.5   / (1.0 + max(luma(g0), 0.0));
        float w1 = 0.125 / (1.0 + max(luma(g1), 0.0));
        float w2 = 0.125 / (1.0 + max(luma(g2), 0.0));
        float w3 = 0.125 / (1.0 + max(luma(g3), 0.0));
        float w4 = 0.125 / (1.0 + max(luma(g4), 0.0));
        res = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5);
    } else {
        res = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    }

    out_color = vec4(max(res, vec3(0.0)), 1.0);
}
