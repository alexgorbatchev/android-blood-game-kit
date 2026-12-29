#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
    mat4 view_proj;
    mat4 inv_view_proj;
    mat4 light_vp;
    vec4 eye_and_flags;   // xyz = eye pos, w = uintBitsToFloat(flags)
    vec4 light_dir_amb;   // xyz = normalized key light dir, w = ambient strength
    vec4 point_pos_radius[4];
    vec4 point_col_int[4];
    vec4 atmo_sun_dir_int;
    vec4 atmo_sun_col_size;
    vec4 atmo_moon_dir_int;
    vec4 atmo_moon_col_stars;
    vec4 atmo_sky_zenith_fog;
    vec4 atmo_sky_horiz_exp;
    vec4 atmo_gnd_amb_bloom;
    vec4 atmo_sky_params;
    vec4 screen_params;
} ubo;

// Per-vertex (binding 0)
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

// Per-instance (binding 1)
layout(location = 3) in vec4 in_inst_pos_shape;  // xyz = pos, w = uintBitsToFloat(shape_flags)
layout(location = 4) in vec4 in_inst_quat;       // xyzw unit quaternion
layout(location = 5) in vec4 in_inst_scale_col;  // xyz = scale, w = uintBitsToFloat(rgba8)
layout(location = 6) in vec4 in_inst_mat;        // x=roughness, y=metallic, z=emissive, w=uv_scale
layout(location = 7) in vec4 in_inst_uv_rect;    // x=u0, y=v0, z=du, w=dv

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_world_normal;
layout(location = 2) out vec4 v_base_color;
layout(location = 3) out vec2 v_uv;
layout(location = 4) out vec4 v_mat;
layout(location = 5) out vec4 v_light_clip;
layout(location = 6) flat out uint v_flags;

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
    uint pc_flags = floatBitsToUint(ubo.eye_and_flags.w);
    // During Pass 3 cubemap capture, skip orb, gold collar & central pedestal (< 1.45m from probe (0, 2.25, 0))
    if ((pc_flags & 32u) != 0u && length(in_inst_pos_shape.xyz - ubo.eye_and_flags.xyz) < 1.45) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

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

    vec4 q = in_inst_quat;
    vec3 world_pos = in_inst_pos_shape.xyz + quat_rotate(q, local_pos);
    vec3 inv_sc = (shape == 2u) ? vec3(1.0) : (1.0 / max(sc, vec3(1e-4)));
    vec3 world_nrm = normalize(quat_rotate(q, normalize(in_normal * inv_sc)));

    v_world_pos = world_pos;
    v_world_normal = world_nrm;
    float uv_scale = in_inst_mat.w > 0.0 ? in_inst_mat.w : 1.0;
    if (in_inst_uv_rect.z > 0.0 && in_inst_uv_rect.w > 0.0) {
        v_uv = in_inst_uv_rect.xy + in_uv * in_inst_uv_rect.zw;
    } else {
        v_uv = in_uv * uv_scale;
    }
    v_mat = in_inst_mat;

    uint rgba = floatBitsToUint(in_inst_scale_col.w);
    vec3 srgb = vec3(
        float((rgba >> 24u) & 0xFFu),
        float((rgba >> 16u) & 0xFFu),
        float((rgba >> 8u) & 0xFFu)
    ) / 255.0;
    float alpha = float(rgba & 0xFFu) / 255.0;
    v_base_color = vec4(srgb_to_linear(srgb), alpha);

    v_flags = (pc_flags & 0xFFu) | (shape_flags & 0xFFFFFF00u);

    v_light_clip = ubo.light_vp * vec4(world_pos + world_nrm * 0.014, 1.0);

    vec4 clip = ubo.view_proj * vec4(world_pos, 1.0);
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
