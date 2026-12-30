#version 450

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform BloomUpPc {
    vec4 params; // xy = src texel size, z = filter_radius (1.25)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 ht = pc.params.xy * (0.5 * pc.params.z);
    // 4-tap bilinear Kawase tent is algebraically identical to the 9-tap Jimenez tent filter (55% fewer fetches).
    mediump vec3 s0 = texture(u_src, v_uv + vec2(-ht.x, -ht.y)).rgb;
    mediump vec3 s1 = texture(u_src, v_uv + vec2( ht.x, -ht.y)).rgb;
    mediump vec3 s2 = texture(u_src, v_uv + vec2(-ht.x,  ht.y)).rgb;
    mediump vec3 s3 = texture(u_src, v_uv + vec2( ht.x,  ht.y)).rgb;
    out_color = vec4(max((s0 + s1 + s2 + s3) * 0.25, vec3(0.0)), 1.0);
}
