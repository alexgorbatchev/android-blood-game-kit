#version 450

layout(push_constant) uniform ShadowPc {
    mat4 light_vp;
    vec4 light_pos_skip; // xyz = point light pos, w > 0 enables Pass 2 point-shadow skip & lantern saucer pull-in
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
    if (pc.light_pos_skip.w > 0.0) {
        uint mat_id = (shape_flags >> 12u) & 0xFu;
        if (mat_id == 7u || length(in_inst_pos_shape.xyz - pc.light_pos_skip.xyz) < pc.light_pos_skip.w) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    }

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
    // Pass 2 point shadow: keep the lantern's 4 vertical corner struts & pyramidal roof cap intact so they cast
    // crisp radial & roof shadows, while pulling the wide bottom saucer (0.13m..0.38m below bulb) inward to 0.028m
    // so it never casts an artificial pitch-black UFO disc on the flagstones around the plinths.
    if (pc.light_pos_skip.w > 0.0) {
        vec3 d_l = world_pos - pc.light_pos_skip.xyz;
        float r_xz = length(d_l.xz);
        if (d_l.y < -0.13 && d_l.y > -0.38 && r_xz > 0.028 && r_xz < 0.38) {
            world_pos.xz = pc.light_pos_skip.xz + d_l.xz * (0.028 / r_xz);
        }
    }
    gl_Position = pc.light_vp * vec4(world_pos, 1.0);
}
