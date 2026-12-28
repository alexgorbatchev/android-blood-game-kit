#version 450

layout(push_constant) uniform Pc {
    mat4 view_proj;
    vec4 eye_and_flags;   // xyz = eye pos, w = uintBitsToFloat(flags: bits 0..1 rot, bit 2 encoded)
    vec4 light_dir_amb;   // xyz = normalized key light dir, w = ambient strength
} pc;

// Per-vertex (binding 0)
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

// Per-instance (binding 1)
layout(location = 2) in vec4 in_inst_pos_shape;  // xyz = pos, w = uintBitsToFloat(shape_flags)
layout(location = 3) in vec4 in_inst_quat;       // xyzw unit quaternion
layout(location = 4) in vec4 in_inst_scale_col;  // xyz = scale, w = uintBitsToFloat(rgba8)

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec3 v_base_color;
layout(location = 3) flat out uint v_flags;

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 srgb_to_linear(vec3 c) {
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, greaterThan(c, vec3(0.04045)));
}

void main() {
    uint shape_flags = floatBitsToUint(in_inst_pos_shape.w);
    uint shape = shape_flags & 0xFFu;
    vec3 sc = in_inst_scale_col.xyz;

    vec3 local_pos;
    if (shape == 2u) {
        // Unit capsule: top hemisphere centered at y=+1, bottom at y=-1
        float sgn = in_pos.y >= 0.0 ? 1.0 : -1.0;
        local_pos = vec3(
            in_pos.x * sc.x,
            (in_pos.y - sgn) * sc.x + sgn * sc.y,
            in_pos.z * sc.x
        );
    } else {
        local_pos = in_pos * sc;
    }

    vec4 q = in_inst_quat;
    vec3 world_pos = in_inst_pos_shape.xyz + quat_rotate(q, local_pos);
    // Normal transform: handle non-uniform box scale properly
    vec3 inv_sc = (shape == 2u) ? vec3(1.0) : (1.0 / max(sc, vec3(1e-4)));
    vec3 world_nrm = normalize(quat_rotate(q, normalize(in_normal * inv_sc)));

    v_world_pos = world_pos;
    v_world_normal = world_nrm;

    uint rgba = floatBitsToUint(in_inst_scale_col.w);
    vec3 srgb = vec3(
        float((rgba >> 24u) & 0xFFu),
        float((rgba >> 16u) & 0xFFu),
        float((rgba >> 8u) & 0xFFu)
    ) / 255.0;
    v_base_color = srgb_to_linear(srgb);

    uint pc_flags = floatBitsToUint(pc.eye_and_flags.w);
    // Pack pc_flags in low 8 bits, shape_flags in upper bits
    v_flags = (pc_flags & 0xFFu) | (shape_flags & 0xFFFFFF00u);

    vec4 clip = pc.view_proj * vec4(world_pos, 1.0);
    uint rot = pc_flags & 3u;
    if (rot == 1u) {
        clip.xy = vec2(-clip.y, clip.x);
    } else if (rot == 2u) {
        clip.xy = -clip.xy;
    } else if (rot == 3u) {
        clip.xy = vec2(clip.y, -clip.x);
    }
    gl_Position = clip;
}
