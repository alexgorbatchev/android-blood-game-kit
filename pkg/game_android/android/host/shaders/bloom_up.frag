#version 450

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform BloomUpPc {
    vec4 params; // xy = src texel size, z = filter_radius (1.25)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

void main() {
    vec2 d = pc.params.xy * pc.params.z;

    // 9-tap tent filter (pipeline blends additively onto destination mip)
    vec3 a = texture(u_src, clamp(v_uv + vec2(-d.x, -d.y), vec2(0.0005), vec2(0.9995))).rgb;
    vec3 b = texture(u_src, clamp(v_uv + vec2( 0.0, -d.y), vec2(0.0005), vec2(0.9995))).rgb;
    vec3 c = texture(u_src, clamp(v_uv + vec2( d.x, -d.y), vec2(0.0005), vec2(0.9995))).rgb;

    vec3 d0 = texture(u_src, clamp(v_uv + vec2(-d.x,  0.0), vec2(0.0005), vec2(0.9995))).rgb;
    vec3 e  = texture(u_src, clamp(v_uv,                   vec2(0.0005), vec2(0.9995))).rgb;
    vec3 f  = texture(u_src, clamp(v_uv + vec2( d.x,  0.0), vec2(0.0005), vec2(0.9995))).rgb;

    vec3 g = texture(u_src, clamp(v_uv + vec2(-d.x,  d.y), vec2(0.0005), vec2(0.9995))).rgb;
    vec3 h = texture(u_src, clamp(v_uv + vec2( 0.0,  d.y), vec2(0.0005), vec2(0.9995))).rgb;
    vec3 i = texture(u_src, clamp(v_uv + vec2( d.x,  d.y), vec2(0.0005), vec2(0.9995))).rgb;

    vec3 sum = e * 4.0 + (b + d0 + f + h) * 2.0 + (a + c + g + i);
    out_color = vec4(max(sum * (1.0 / 16.0), vec3(0.0)), 1.0);
}
