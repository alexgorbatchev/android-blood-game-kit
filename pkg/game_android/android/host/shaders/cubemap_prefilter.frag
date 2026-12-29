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
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

vec2 hammersley(uint i, uint n) {
    return vec2(float(i) / float(n), radical_inverse_vdc(i));
}

vec3 importance_sample_ggx(vec2 xi, vec3 N, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-5));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    vec3 H = vec3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, N));
    vec3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

vec3 sample_cosine_hemisphere(vec2 xi, vec3 N) {
    float phi = 2.0 * PI * xi.x;
    float r = sqrt(xi.y);
    float z = sqrt(max(1.0 - xi.y, 0.0));
    vec3 local = vec3(r * cos(phi), r * sin(phi), z);
    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, N));
    vec3 bitangent = cross(N, tangent);
    return normalize(tangent * local.x + bitangent * local.y + N * local.z);
}

void main() {
    vec3 N = cube_dir(pc.face, v_uv);

    if (pc.roughness >= 0.95) {
        // Mip 4: 32-sample smooth cosine-weighted diffuse GI irradiance (clamped matching Metal)
        const uint SAMPLES = 32u;
        vec3 acc = vec3(0.0);
        for (uint i = 0u; i < SAMPLES; i++) {
            vec2 xi = hammersley(i, SAMPLES);
            vec3 L = sample_cosine_hemisphere(xi, N);
            vec3 c = textureLod(u_env_cube_mip0, L, 0.0).rgb;
            acc += min(max(c, vec3(0.0)), vec3(18.0));
        }
        out_color = vec4(acc / float(SAMPLES), 1.0);
    } else {
        // Mips 1..3: 32-sample GGX prefiltered specular environment (clamped matching Metal)
        const uint SAMPLES = 32u;
        vec3 V = N;
        vec3 prefiltered = vec3(0.0);
        float total_w = 0.0;
        for (uint i = 0u; i < SAMPLES; i++) {
            vec2 xi = hammersley(i, SAMPLES);
            vec3 H = importance_sample_ggx(xi, N, pc.roughness);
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
