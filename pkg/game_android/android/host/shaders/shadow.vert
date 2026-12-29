#version 450

layout(push_constant) uniform ShadowPc {
    mat4 light_vp;
} pc;

// Per-vertex (binding 0)
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// Per-instance (binding 1)
layout(location = 3) in vec4 in_inst_pos_shape;
layout(location = 4) in vec4 in_inst_quat;
layout(location = 5) in vec4 in_inst_scale_col;
layout(location = 6) in vec4 in_inst_mat;
layout(location = 7) in vec4 in_inst_uv_rect;

vec3 quat_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    uint shape_flags = floatBitsToUint(in_inst_pos_shape.w);
    uint shape = shape_flags & 0xFFu;
    vec3 sc = in_inst_scale_col.xyz;

    vec3 local_pos;
    if (shape == 2u) {
        float sgn = in_pos.y >= 0.0 ? 1.0 : -1.0;
        local_pos = vec3(
            in_pos.x * sc.x,
            (in_pos.y - sgn) * sc.x + sgn * sc.y,
            in_pos.z * sc.x
        );
    } else {
        local_pos = in_pos * sc;
    }

    vec3 world_pos = in_inst_pos_shape.xyz + quat_rotate(in_inst_quat, local_pos);
    gl_Position = pc.light_vp * vec4(world_pos, 1.0);
}
