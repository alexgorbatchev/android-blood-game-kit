#version 450
precision highp float;

layout(set = 0, binding = 0) uniform samplerCube u_env_cube_mip0;

layout(push_constant) uniform PrefilterPc {
    uint face;
    float roughness;
    float _pad0;
    float _pad1;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_color;

const float PI = 3.14159265359;

// Exact Vulkan cube face basis (matches VK_IMAGE_VIEW_TYPE_CUBE selection table)
vec3 cube_dir(uint face, vec2 uv) {
    vec2 ndc = uv * 2.0 - 1.0;
    vec3 d;
    if (face == 0u)      d = vec3( 1.0,   -ndc.y, -ndc.x); // +X
    else if (face == 1u) d = vec3(-1.0,   -ndc.y,  ndc.x); // -X
    else if (face == 2u) d = vec3( ndc.x,  1.0,    ndc.y); // +Y
    else if (face == 3u) d = vec3( ndc.x, -1.0,   -ndc.y); // -Y
    else if (face == 4u) d = vec3( ndc.x, -ndc.y,  1.0);   // +Z
    else                 d = vec3(-ndc.x, -ndc.y, -1.0);   // -Z
    return normalize(d);
}

float radical_inverse_vdc(uint bits) {
    return float(bitfieldReverse(bits)) * 2.3283064365386963e-10;
}

vec2 hammersley(uint i, uint n) {
    return vec2(float(i) / float(n), radical_inverse_vdc(i));
}

void main() {
    vec3 N = cube_dir(pc.face, v_uv);
    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, N));
    vec3 bitangent = cross(N, tangent);

    if (pc.roughness >= 0.95) {
        const uint SAMPLES = 32u;
        vec3 acc = vec3(0.0);
        for (uint i = 0u; i < SAMPLES; i++) {
            vec2 xi = hammersley(i, SAMPLES);
            float phi = 2.0 * PI * xi.x;
            float r = sqrt(xi.y);
            float z = sqrt(max(1.0 - xi.y, 0.0));
            vec3 L = normalize(tangent * (r * cos(phi)) + bitangent * (r * sin(phi)) + N * z);
            vec3 c = textureLod(u_env_cube_mip0, L, 0.0).rgb;
            acc += min(max(c, vec3(0.0)), vec3(18.0));
        }
        out_color = vec4(acc / float(SAMPLES), 1.0);
    } else {
        const uint SAMPLES = 32u;
        vec3 V = N;
        float a = pc.roughness * pc.roughness;
        float a2_m1 = a * a - 1.0;
        vec3 prefiltered = vec3(0.0);
        float total_w = 0.0;
        for (uint i = 0u; i < SAMPLES; i++) {
            vec2 xi = hammersley(i, SAMPLES);
            float phi = 2.0 * PI * xi.x;
            float cos_theta = sqrt((1.0 - xi.y) / max(1.0 + a2_m1 * xi.y, 1e-5));
            float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
            vec3 H = normalize(tangent * (cos(phi) * sin_theta) + bitangent * (sin(phi) * sin_theta) + N * cos_theta);
            vec3 L = normalize(2.0 * dot(V, H) * H - V);
            float ndl = max(dot(N, L), 0.0);
            if (ndl > 0.0) {
                vec3 c = textureLod(u_env_cube_mip0, L, 0.0).rgb;
                prefiltered += min(max(c, vec3(0.0)), vec3(24.0)) * ndl;
                total_w += ndl;
            }
        }
        out_color = vec4(prefiltered / max(total_w, 1e-4), 1.0);
    }
}
