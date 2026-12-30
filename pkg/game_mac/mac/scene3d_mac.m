// macOS desktop Metal 3D offscreen renderer + CoreAudio SPSC audio host
// implementing the exact same game_render / game_audio / game_host FFI contracts as Android.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <AudioToolbox/AudioToolbox.h>

#include <libproc.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "render_levels.h"
#include "scene3d_water_msl.h"
#include "sky_noise.h"

#define SCENE3D_SHAPE_BOX        0u
#define SCENE3D_SHAPE_SPHERE     1u
#define SCENE3D_SHAPE_CAPSULE    2u
#define SCENE3D_FIRST_CUSTOM     3u
#define SCENE3D_MAX_MESHES       64u
#define SCENE3D_MAX_TEXTURES     36u
#define SCENE3D_FLAG_FLOOR_GRID  0x100u
#define SCENE3D_FLAG_CAST_SHADOW 0x200u
#define SCENE3D_FLAG_ALPHA_BLEND 0x400u
#define SCENE3D_FLAG_UNLIT       0x800u
#define SCENE3D_MAT_SHIFT        12u
#define SCENE3D_MAT_MASK         0xFu
#define SCENE3D_MAT_WATER_SURFACE 10u
#define SCENE3D_MAT_SHORE        11u
#define SCENE3D_WATER_PARAMS     208u
#define SCENE3D_WATER_DETAIL     0u
#define SCENE3D_WATER_MAP        1u
#define SCENE3D_WATER_FIELD      2u
#define SCENE3D_WATER_FOAM       3u
#define SCENE3D_WATER_TRAIL      4u
#define SCENE3D_WATER_TEXTURES   5u
#define SCENE3D_TEX_SHIFT        16u
#define SCENE3D_TEX_MASK         0x1Fu
#define SCENE3D_MAX_INSTANCES    2048u
#define SCENE3D_MAX_POINT_LIGHTS 4u
#define SHADOW_MAP_DIM           2048u
#define PT_SHADOW_TILE           384u
#define PT_SHADOW_W              (PT_SHADOW_TILE * 6u)
#define PT_SHADOW_H              (PT_SHADOW_TILE * SCENE3D_MAX_POINT_LIGHTS)
#define ENV_CUBE_DIM             128u
#define ENV_CUBE_MIPS            5u
#define BLOOM_MIPS               5u
#define PBR_TEX_DIM              512u
#define PBR_TEX_LAYERS           10u
#define PBR_TEX_MIPS             10u
#define PBR_SLOT_BASE            16u
#define PBR_SLOT_END             36u

typedef struct Scene3DVertex {
    float pos[3];
    float normal[3];
    float uv[2];
} Scene3DVertex;

typedef struct Scene3DCamera {
    float view_proj[16];
    float eye[4];
    float light_dir[4];
    float backdrop[4];
} Scene3DCamera;

typedef struct Scene3DInstance {
    float pos[3];
    uint32_t shape;
    float quat[4];
    float scale[3];
    uint32_t color_rgba;
    float material[4];
    float uv_rect[4];
} Scene3DInstance;

_Static_assert(sizeof(Scene3DInstance) == 80u, "Scene3DInstance must be 80 bytes");

typedef struct Scene3DPointLight {
    float pos_radius[4];
    float color_intensity[4];
} Scene3DPointLight;

_Static_assert(sizeof(Scene3DPointLight) == 32u, "Scene3DPointLight must be 32 bytes");

typedef struct Scene3DAtmosphere {
    float sun_dir_intensity[4];
    float sun_color_size[4];
    float moon_dir_intensity[4];
    float moon_color_stars[4];
    float sky_zenith_fog[4];
    float sky_horizon_exp[4];
    float ground_ambient_bloom[4];
    float sky_params[4];
} Scene3DAtmosphere;

_Static_assert(sizeof(Scene3DAtmosphere) == 128u, "Scene3DAtmosphere must be 128 bytes");

typedef struct GameHostInput {
    float left_x, left_y, right_x, right_y;
    float l_trigger, r_trigger;
    uint32_t buttons;
    float pinch_scale;
    float pan_x, pan_y;
} GameHostInput;

typedef struct GameHostTelemetry {
    uint64_t process_cpu_ns;
    uint64_t thread_cpu_ns;
    uint64_t rss_bytes;
    uint64_t gpu_time_ns;
    uint32_t threads;
    uint32_t cpu_cores;
    uint32_t target_w;
    uint32_t target_h;
    float render_ms;
    float copy_ms;
    uint32_t gpu_supported;
    uint32_t is_shared_route;
    uint32_t msaa_samples;
    float ui_ms;
} GameHostTelemetry;

_Static_assert(sizeof(GameHostTelemetry) == 72u, "GameHostTelemetry must be 72 bytes");

static float g_last_render_ms = 0.0f;
static float g_last_copy_ms = 0.0f;
static uint32_t g_last_target_w = 0u;
static uint32_t g_last_target_h = 0u;
static char g_mac_gpu_label[128] = "";

typedef struct FrameUbo {
    float view_proj[16];
    float inv_view_proj[16];
    float light_vp[16];
    float eye_and_flags[4];
    float light_dir_amb[4];
    float point_pos_radius[SCENE3D_MAX_POINT_LIGHTS][4];
    float point_col_int[SCENE3D_MAX_POINT_LIGHTS][4];
    float atmo_sun_dir_int[4];
    float atmo_sun_col_size[4];
    float atmo_moon_dir_int[4];
    float atmo_moon_col_stars[4];
    float atmo_sky_zenith_fog[4];
    float atmo_sky_horiz_exp[4];
    float atmo_gnd_amb_bloom[4];
    float atmo_sky_params[4];
    float screen_params[4]; // .xy = inv viewport, .z = aspect, .w = as_type<float>(pbr_layer_mask)
} FrameUbo;

_Static_assert(sizeof(FrameUbo) == 496u, "FrameUbo must be 496 bytes");

typedef struct MeshRange {
    uint32_t first_index;
    uint32_t index_count;
    int32_t vertex_offset;
} MeshRange;

static Scene3DCamera g_cam = {
    .view_proj = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 },
    .eye = { 0, 10, 20, 1 },
    .light_dir = { 0.46f, 0.82f, 0.34f, 1.05f },
    .backdrop = { 0.00518f, 0.00749f, 0.01161f, 1.0f },
};
static Scene3DInstance g_insts[SCENE3D_MAX_INSTANCES];
static uint32_t g_inst_count = 0u;
static Scene3DPointLight g_point_lights[SCENE3D_MAX_POINT_LIGHTS];
static uint32_t g_point_light_count = 0u;
static const Scene3DAtmosphere k_default_atmo = {
    .sun_dir_intensity = { 0.46f, 0.82f, 0.34f, 2.8f },
    .sun_color_size = { 1.0f, 0.96f, 0.88f, 0.9985f },
    .moon_dir_intensity = { -0.46f, -0.82f, -0.34f, 0.0f },
    .moon_color_stars = { 0.68f, 0.78f, 1.0f, 0.0f },
    .sky_zenith_fog = { 0.06f, 0.16f, 0.42f, 0.008f },
    .sky_horizon_exp = { 0.42f, 0.58f, 0.78f, 1.05f },
    .ground_ambient_bloom = { 0.06f, 0.07f, 0.08f, 0.35f },
    .sky_params = { 0.0f, 0.45f, 0.0f, 1.0f },
};
static Scene3DAtmosphere g_atmo = {
    .sun_dir_intensity = { 0.46f, 0.82f, 0.34f, 2.8f },
    .sun_color_size = { 1.0f, 0.96f, 0.88f, 0.9985f },
    .moon_dir_intensity = { -0.46f, -0.82f, -0.34f, 0.0f },
    .moon_color_stars = { 0.68f, 0.78f, 1.0f, 0.0f },
    .sky_zenith_fog = { 0.06f, 0.16f, 0.42f, 0.008f },
    .sky_horizon_exp = { 0.42f, 0.58f, 0.78f, 1.05f },
    .ground_ambient_bloom = { 0.06f, 0.07f, 0.08f, 0.35f },
    .sky_params = { 0.0f, 0.45f, 0.0f, 1.0f },
};

typedef struct CpuMesh {
    Scene3DVertex *verts;
    uint32_t vcount;
    uint16_t *inds;
    uint32_t icount;
    float max_radius;
    float min_xyz[3];
    float max_xyz[3];
    uint64_t gen;
} CpuMesh;

typedef struct CpuTex {
    uint8_t *rgba;
    uint32_t w, h;
    uint64_t gen;
} CpuTex;

typedef struct CpuWaterTex {
    uint16_t *half_rgba;
    uint32_t w, h;
    uint64_t gen;
} CpuWaterTex;

static CpuMesh g_cpu_meshes[SCENE3D_MAX_MESHES];
static CpuWaterTex g_cpu_water_tex[SCENE3D_WATER_TEXTURES];
static float g_water_params[SCENE3D_WATER_PARAMS];
static float g_render_scale = 1.0f;
static float g_lens_focus = 0.0f;
static float g_lens_strength = 0.0f;
static uint32_t g_detail_level = 0u;
static bool mac_cut(uint32_t cut) { return (k_render_levels[g_detail_level].cuts & cut) != 0u; }
// The parameters that the passes depend on: z of slot 13, x of slot 14, y and z of slot 33 in water_shared.glsl.
#define WATER_PARAM_REFRACTION (13u * 4u + 2u)
#define WATER_PARAM_MIRROR     (14u * 4u)
#define WATER_PARAM_LEVEL      (33u * 4u + 1u)
#define WATER_PARAM_LIVE_MAP   (33u * 4u + 2u)
static bool g_water_on = false;
static CpuTex g_cpu_tex[SCENE3D_MAX_TEXTURES];
static uint64_t g_gen = 1u;
static uint64_t g_mac_shadow_hash = 0u;
static bool g_mac_shadow_valid = false;
static uint64_t g_mac_pt_shadow_hash = 0u;
static bool g_mac_pt_shadow_valid = false;
#define ENV_CUBE_PARTS 10u
static uint64_t g_mac_env_hash = 0u;
static uint64_t g_mac_env_static_hash = 0u;
static bool g_mac_env_valid = false;
static bool g_mac_env_water = false;
static uint32_t g_mac_env_part = ENV_CUBE_PARTS;

static uint64_t mac_fnv_bytes(uint64_t h, const void *ptr, size_t n) {
    const uint8_t *b = (const uint8_t *)ptr;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211uLL;
    }
    return h;
}

static uint64_t mac_shadow_scene_hash(bool want_shadows, bool outdoor, const float light_dir[4], const Scene3DInstance *insts, uint32_t count) {
    uint64_t h = 14695981039346656037uLL;
    uint32_t flag = (want_shadows ? 1u : 0u) | (outdoor ? 2u : 0u);
    h = mac_fnv_bytes(h, &flag, sizeof(flag));
    if (!want_shadows) return h;
    h = mac_fnv_bytes(h, light_dir, sizeof(float) * 3u);
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        if (g_cpu_meshes[m].gen != 0u) {
            h = mac_fnv_bytes(h, &m, sizeof(m));
            h = mac_fnv_bytes(h, &g_cpu_meshes[m].gen, sizeof(uint64_t));
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        if ((insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) == 0u ||
            (insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
        uint32_t geom_shape = insts[i].shape & 0xFFFFu;
        h = mac_fnv_bytes(h, insts[i].pos, sizeof(float) * 3u);
        h = mac_fnv_bytes(h, &geom_shape, sizeof(geom_shape));
        h = mac_fnv_bytes(h, insts[i].quat, sizeof(float) * 4u);
        h = mac_fnv_bytes(h, insts[i].scale, sizeof(float) * 3u);
    }
    return h;
}

static uint64_t mac_pt_shadow_hash(const Scene3DPointLight *lights, uint32_t light_count, const Scene3DInstance *insts, uint32_t count) {
    uint64_t h = 14695981039346656037uLL;
    h = mac_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t li = 0u; li < light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
        uint32_t active = (lights[li].color_intensity[3] > 0.05f && lights[li].pos_radius[3] > 0.2f) ? 1u : 0u;
        h = mac_fnv_bytes(h, &active, sizeof(active));
        if (active) {
            h = mac_fnv_bytes(h, lights[li].pos_radius, sizeof(float) * 4u);
        }
    }
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        if (g_cpu_meshes[m].gen != 0u) {
            h = mac_fnv_bytes(h, &m, sizeof(m));
            h = mac_fnv_bytes(h, &g_cpu_meshes[m].gen, sizeof(uint64_t));
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        if ((insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) == 0u ||
            (insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
        uint32_t geom_shape = insts[i].shape & 0xFFFFu;
        h = mac_fnv_bytes(h, insts[i].pos, sizeof(float) * 3u);
        h = mac_fnv_bytes(h, &geom_shape, sizeof(geom_shape));
        h = mac_fnv_bytes(h, insts[i].quat, sizeof(float) * 4u);
        h = mac_fnv_bytes(h, insts[i].scale, sizeof(float) * 3u);
    }
    return h;
}

// Detects scene or time-of-day preset switches (everything static in the environment except cloud_time).
static uint64_t mac_env_static_hash(const Scene3DAtmosphere *atmo, uint32_t light_count) {
    uint64_t h = 14695981039346656037uLL;
    Scene3DAtmosphere q = *atmo;
    q.sky_params[2] = 0.0f;
    h = mac_fnv_bytes(h, &q, sizeof(q));
    h = mac_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        h = mac_fnv_bytes(h, &g_cpu_meshes[m].gen, sizeof(uint64_t));
    }
    return h;
}

// Over open water something floats at all times. The cubemap serves far scenery there, so it follows the
// light and the meshes and not every bob of a raft.
static uint64_t mac_env_water_hash(const Scene3DAtmosphere *atmo, uint32_t light_count) {
    uint64_t h = 14695981039346656037uLL;
    Scene3DAtmosphere q_atmo = *atmo;
    q_atmo.sky_params[2] = floorf(q_atmo.sky_params[2] * 0.5f);
    h = mac_fnv_bytes(h, &q_atmo, sizeof(q_atmo));
    h = mac_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        h = mac_fnv_bytes(h, &g_cpu_meshes[m].gen, sizeof(uint64_t));
    }
    return h;
}

static uint64_t mac_env_scene_hash(uint64_t shash, uint64_t pthash, const Scene3DAtmosphere *atmo, const Scene3DPointLight *lights, uint32_t light_count, const Scene3DInstance *insts, uint32_t count) {
    uint64_t h = 14695981039346656037uLL;
    h = mac_fnv_bytes(h, &shash, sizeof(shash));
    h = mac_fnv_bytes(h, &pthash, sizeof(pthash));
    Scene3DAtmosphere q_atmo = *atmo;
    q_atmo.sky_params[2] = floorf(q_atmo.sky_params[2] * 2.0f) * 0.5f;
    h = mac_fnv_bytes(h, &q_atmo, sizeof(q_atmo));
    h = mac_fnv_bytes(h, &light_count, sizeof(light_count));
    if (light_count > 0u) {
        uint32_t n = light_count < SCENE3D_MAX_POINT_LIGHTS ? light_count : SCENE3D_MAX_POINT_LIGHTS;
        h = mac_fnv_bytes(h, lights, sizeof(Scene3DPointLight) * n);
    }
    for (uint32_t t = 1u; t < SCENE3D_MAX_TEXTURES; t++) {
        if (g_cpu_tex[t].gen != 0u) {
            h = mac_fnv_bytes(h, &t, sizeof(t));
            h = mac_fnv_bytes(h, &g_cpu_tex[t].gen, sizeof(uint64_t));
        }
    }
    h = mac_fnv_bytes(h, &count, sizeof(count));
    if (count > 0u) {
        h = mac_fnv_bytes(h, insts, sizeof(Scene3DInstance) * count);
    }
    return h;
}

void game_render_set(const Scene3DCamera *cam, const Scene3DInstance *insts, size_t count) {
    if (cam) g_cam = *cam;
    if (!insts || count == 0u) { g_inst_count = 0u; return; }
    if (count > SCENE3D_MAX_INSTANCES) count = SCENE3D_MAX_INSTANCES;
    memcpy(g_insts, insts, count * sizeof(Scene3DInstance));
    g_inst_count = (uint32_t)count;
}

void game_render_set_lights(const Scene3DPointLight *lights, size_t count) {
    memset(g_point_lights, 0, sizeof(g_point_lights));
    if (!lights || count == 0u) {
        g_point_light_count = 0u;
        return;
    }
    if (count > SCENE3D_MAX_POINT_LIGHTS) count = SCENE3D_MAX_POINT_LIGHTS;
    memcpy(g_point_lights, lights, count * sizeof(Scene3DPointLight));
    g_point_light_count = (uint32_t)count;
}

void game_render_set_atmosphere(const Scene3DAtmosphere *atmo) {
    if (!atmo) {
        g_atmo = k_default_atmo;
        return;
    }
    g_atmo = *atmo;
}

void game_render_clear(void) {
    g_inst_count = 0u;
    g_point_light_count = 0u;
    memset(g_point_lights, 0, sizeof(g_point_lights));
    g_atmo = k_default_atmo;
    g_water_on = false;
}

static uint16_t half_from_float(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = v.u & 0x7FFFFFu;
    if (((v.u >> 23) & 0xFFu) == 0xFFu) return (uint16_t)(sign | (man ? 0u : 0x7BFFu));
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        return (uint16_t)(sign | (man >> (uint32_t)(14 - exp)));
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (man >> 13));
}

uint32_t game_render_upload_water_texture(uint32_t kind, uint32_t w, uint32_t h, const float *rgba, size_t len);

// The Metal shaders are compiled before the first frame, so the scene is always ready.
uint32_t game_render_status(void) { return 1u; }

// Share of the screen's resolution at which the scene is drawn. The interface keeps all of it.
void game_render_set_scale(float scale) {
    if (!(scale > 0.0f)) return;
    g_render_scale = fminf(fmaxf(scale, 0.25f), 1.0f);
}

// The lens of a miniature: sharp at `focus` units from the camera and softer the further away from there.
// 0 turns it off.
void game_render_set_lens(float focus, float strength) {
    const bool on = isfinite(focus) && isfinite(strength) && focus > 0.0f && strength > 0.0f;
    g_lens_focus = on ? fminf(focus, 1000.0f) : 0.0f;
    g_lens_strength = on ? fminf(strength, 1.0f) : 0.0f;
}

// Both values as half floats in the bits of one float, for the last pass.
static float mac_lens_bits(void) {
    if (!(g_lens_strength > 0.0f)) return 0.0f;
    const uint32_t bits = ((uint32_t)half_from_float(g_lens_strength) << 16) | half_from_float(g_lens_focus);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// A Mac keeps all detail unless a step is held.
void game_render_set_detail(uint32_t step) { g_detail_level = render_level_of_step(step); }
uint32_t game_render_detail(void) { return render_step_of_level(g_detail_level); }

void game_render_set_water(const float *params, size_t count) {
    g_water_on = params && count == SCENE3D_WATER_PARAMS;
    if (!g_water_on) return;
    memcpy(g_water_params, params, sizeof(g_water_params));
    // Drifting foam and boat trails are optional: without an upload they stay blank.
    static const float blank[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t k = SCENE3D_WATER_FOAM; k < SCENE3D_WATER_TEXTURES; k++) {
        if (!g_cpu_water_tex[k].half_rgba) (void)game_render_upload_water_texture(k, 1u, 1u, blank, 4u);
    }
}

uint32_t game_render_upload_water_texture(uint32_t kind, uint32_t w, uint32_t h, const float *rgba, size_t len) {
    if (kind >= SCENE3D_WATER_TEXTURES || !rgba || w == 0u || h == 0u || w > 1024u || h > 1024u ||
        (size_t)w * (size_t)h * 4u > len) return 0u;
    size_t n = (size_t)w * (size_t)h * 4u;
    CpuWaterTex *t = &g_cpu_water_tex[kind];
    if (t->w != w || t->h != h) {
        uint16_t *px = malloc(n * sizeof(uint16_t));
        if (!px) return 0u;
        free(t->half_rgba);
        t->half_rgba = px;
        t->w = w;
        t->h = h;
    }
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vf = vld1q_f32(rgba + i);
        float16x4_t vh = vcvt_f16_f32(vf);
        vst1_u16(t->half_rgba + i, vreinterpret_u16_f16(vh));
    }
#endif
    for (; i < n; i++) t->half_rgba[i] = half_from_float(rgba[i]);
    t->gen = ++g_gen;
    return 1u;
}

uint32_t game_render_upload_mesh(uint32_t slot, const Scene3DVertex *verts, size_t vcount, const uint16_t *indices, size_t icount) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES || !verts || !indices ||
        vcount == 0u || icount == 0u || vcount > 65535u) return 0u;
    Scene3DVertex *vc = malloc(vcount * sizeof(Scene3DVertex));
    uint16_t *ic = malloc(icount * sizeof(uint16_t));
    if (!vc || !ic) { free(vc); free(ic); return 0u; }
    memcpy(vc, verts, vcount * sizeof(Scene3DVertex));
    memcpy(ic, indices, icount * sizeof(uint16_t));
    float max_r2 = 1.85f * 1.85f;
    float bmin[3] = { vc[0].pos[0], vc[0].pos[1], vc[0].pos[2] };
    float bmax[3] = { vc[0].pos[0], vc[0].pos[1], vc[0].pos[2] };
    for (size_t i = 0u; i < vcount; i++) {
        float x = vc[i].pos[0], y = vc[i].pos[1], z = vc[i].pos[2];
        float r2 = x * x + y * y + z * z;
        if (r2 > max_r2) max_r2 = r2;
        if (x < bmin[0]) bmin[0] = x;
        if (x > bmax[0]) bmax[0] = x;
        if (y < bmin[1]) bmin[1] = y;
        if (y > bmax[1]) bmax[1] = y;
        if (z < bmin[2]) bmin[2] = z;
        if (z > bmax[2]) bmax[2] = z;
    }
    free(g_cpu_meshes[slot].verts);
    free(g_cpu_meshes[slot].inds);
    g_cpu_meshes[slot] = (CpuMesh){
        vc, (uint32_t)vcount, ic, (uint32_t)icount, sqrtf(max_r2) * 1.05f,
        { bmin[0], bmin[1], bmin[2] }, { bmax[0], bmax[1], bmax[2] }, ++g_gen
    };
    return slot;
}

void game_render_free_mesh(uint32_t slot) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES) return;
    free(g_cpu_meshes[slot].verts);
    free(g_cpu_meshes[slot].inds);
    g_cpu_meshes[slot] = (CpuMesh){0};
}

uint32_t game_render_upload_texture(uint32_t slot, uint32_t w, uint32_t h, const uint8_t *rgba, size_t len) {
    if (slot == 0u || slot >= SCENE3D_MAX_TEXTURES || !rgba || w == 0u || h == 0u || (size_t)w * (size_t)h * 4u > len) return 0u;
    size_t bytes = (size_t)w * (size_t)h * 4u;
    uint8_t *copy = malloc(bytes);
    if (!copy) return 0u;
    memcpy(copy, rgba, bytes);
    free(g_cpu_tex[slot].rgba);
    g_cpu_tex[slot] = (CpuTex){ copy, w, h, ++g_gen };
    return slot;
}

float game_host_top_inset_dp(void) { return 0.0f; }
float game_host_bottom_inset_dp(void) { return 0.0f; }
float game_host_left_inset_dp(void) { return 0.0f; }
float game_host_right_inset_dp(void) { return 0.0f; }

void game_host_poll_input(GameHostInput *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->pinch_scale = 1.0f;
}

static uint64_t mac_clock_ns(clockid_t clk) {
    struct timespec ts = { 0 };
    if (clock_gettime(clk, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000uLL + (uint64_t)ts.tv_nsec;
}

static uint64_t g_mac_gpu_time_ns = 0u;
static uint32_t g_mac_gpu_supported = 0u;
static id<MTLCounterSampleBuffer> g_ts_buf = nil;
static int g_profile_mode = -1; // -1=uninit, 0=off, 1=on

enum {
    PROF_SHADOW = 0,
    PROF_PT_SHADOW,
    PROF_ENV_CUBE,
    PROF_PREFILTER,
    PROF_MIRROR,
    PROF_MAIN,
    PROF_SCENE_COPY,
    PROF_WATER,
    PROF_GTAO,
    PROF_GTAO_BLUR,
    PROF_SSR,
    PROF_SSR_BLUR,
    PROF_SSGI,
    PROF_SSGI_BLUR,
    PROF_BLOOM,
    PROF_TONEMAP,
    PROF_PASS_COUNT
};

static const char *const k_prof_names[PROF_PASS_COUNT] = {
    "shadow", "pt_shadow", "env_cube", "prefilter",
    "mirror", "main", "scene_copy", "water",
    "gtao", "gtao_blur", "ssr", "ssr_blur",
    "ssgi", "ssgi_blur", "bloom", "tonemap"
};

static bool mac_profile_enabled(void) {
    if (g_profile_mode < 0) {
        const char *e = getenv("SCENE3D_PROFILE");
        g_profile_mode = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return g_profile_mode != 0;
}

static void mac_attach_ts(MTLRenderPassDescriptor *rp, NSUInteger start_idx, NSUInteger end_idx) {
    if (!g_ts_buf) return;
    MTLRenderPassSampleBufferAttachmentDescriptor *att = rp.sampleBufferAttachments[0];
    att.sampleBuffer = g_ts_buf;
    att.startOfVertexSampleIndex = MTLCounterDontSample;
    att.endOfVertexSampleIndex = MTLCounterDontSample;
    att.startOfFragmentSampleIndex = start_idx;
    att.endOfFragmentSampleIndex = end_idx;
}

void game_host_telemetry(GameHostTelemetry *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->process_cpu_ns = mac_clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    out->thread_cpu_ns = mac_clock_ns(CLOCK_THREAD_CPUTIME_ID);
    struct proc_taskinfo ti;
    if (proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &ti, sizeof(ti)) == (int)sizeof(ti)) {
        out->rss_bytes = (uint64_t)ti.pti_resident_size;
        out->threads = (uint32_t)ti.pti_threadnum;
    }
    long cores = sysconf(_SC_NPROCESSORS_CONF);
    out->cpu_cores = cores > 0 ? (uint32_t)cores : 1u;
    out->target_w = g_last_target_w;
    out->target_h = g_last_target_h;
    out->render_ms = g_last_render_ms;
    out->copy_ms = g_last_copy_ms;
    out->gpu_time_ns = g_mac_gpu_time_ns;
    out->gpu_supported = g_mac_gpu_supported;
    out->is_shared_route = 0u;
    out->msaa_samples = 1u;
}

uint32_t game_host_gpu_name(uint8_t *out, size_t len) {
    if (!out || len == 0u) return 0u;
    if (!g_mac_gpu_label[0]) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev && dev.name) {
                snprintf(g_mac_gpu_label, sizeof(g_mac_gpu_label), "%s  Metal", [dev.name UTF8String]);
            }
        }
    }
    size_t n = strlen(g_mac_gpu_label);
    if (n > len) n = len;
    if (n > 0u) memcpy(out, g_mac_gpu_label, n);
    return (uint32_t)n;
}

// --- CoreAudio SPSC stereo float output ---
#define AUDIO_RING_FRAMES 16384u
#define AUDIO_RING_MASK   (AUDIO_RING_FRAMES - 1u)
#define AUDIO_NUM_BUFS    3
#define AUDIO_BUF_FRAMES  512u

static float g_ring[AUDIO_RING_FRAMES * 2u];
static _Atomic uint32_t g_read_idx = 0u;
static _Atomic uint32_t g_write_idx = 0u;
static AudioQueueRef g_aq = NULL;

uint32_t game_audio_queued_frames(void) {
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_acquire);
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_relaxed);
    return w - r;
}

uint32_t game_audio_push(const float *samples, size_t float_count) {
    if (!samples || float_count < 2u) return 0u;
    uint32_t frames = (uint32_t)(float_count / 2u);
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_acquire);
    uint32_t free_f = AUDIO_RING_FRAMES - (w - r);
    if (frames > free_f) frames = free_f;
    for (uint32_t i = 0u; i < frames; i++) {
        uint32_t slot = (w + i) & AUDIO_RING_MASK;
        g_ring[slot * 2u] = samples[i * 2u];
        g_ring[slot * 2u + 1u] = samples[i * 2u + 1u];
    }
    atomic_store_explicit(&g_write_idx, w + frames, memory_order_release);
    return frames;
}

static void aq_callback(void *user_data, AudioQueueRef q, AudioQueueBufferRef buf) {
    (void)user_data;
    float *out = (float *)buf->mAudioData;
    uint32_t want = AUDIO_BUF_FRAMES;
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_relaxed);
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_acquire);
    uint32_t avail = w - r;
    uint32_t take = avail < want ? avail : want;
    for (uint32_t i = 0u; i < take; i++) {
        uint32_t slot = (r + i) & AUDIO_RING_MASK;
        out[i * 2u] = g_ring[slot * 2u];
        out[i * 2u + 1u] = g_ring[slot * 2u + 1u];
    }
    if (take < want) memset(out + take * 2u, 0, (size_t)(want - take) * 2u * sizeof(float));
    atomic_store_explicit(&g_read_idx, r + take, memory_order_release);
    buf->mAudioDataByteSize = want * 2u * sizeof(float);
    AudioQueueEnqueueBuffer(q, buf, 0, NULL);
}

bool game_audio_start(uint32_t sample_rate) {
    if (g_aq) return true;
    AudioStreamBasicDescription fmt = {0};
    fmt.mSampleRate = sample_rate > 0u ? (double)sample_rate : 48000.0;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mBytesPerPacket = 8;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = 8;
    fmt.mChannelsPerFrame = 2;
    fmt.mBitsPerChannel = 32;
    if (AudioQueueNewOutput(&fmt, aq_callback, NULL, NULL, NULL, 0, &g_aq) != noErr || !g_aq) {
        g_aq = NULL;
        return false;
    }
    for (int i = 0; i < AUDIO_NUM_BUFS; i++) {
        AudioQueueBufferRef buf = NULL;
        if (AudioQueueAllocateBuffer(g_aq, AUDIO_BUF_FRAMES * 8u, &buf) == noErr && buf) {
            memset(buf->mAudioData, 0, AUDIO_BUF_FRAMES * 8u);
            buf->mAudioDataByteSize = AUDIO_BUF_FRAMES * 8u;
            AudioQueueEnqueueBuffer(g_aq, buf, 0, NULL);
        }
    }
    AudioQueueStart(g_aq, NULL);
    return true;
}

void game_audio_stop(void) {
    if (g_aq) {
        AudioQueueStop(g_aq, true);
        AudioQueueDispose(g_aq, true);
        g_aq = NULL;
    }
    atomic_store_explicit(&g_read_idx, 0u, memory_order_release);
    atomic_store_explicit(&g_write_idx, 0u, memory_order_release);
}

// --- Metal 3D Offscreen Renderer ---
static NSString *const kMetalSrc = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    packed_float3 pos;
    packed_float3 normal;
    packed_float2 uv;
};

struct InstanceIn {
    packed_float3 pos;
    uint shape;
    float4 quat;
    packed_float3 scale;
    uint color_rgba;
    float4 material;
    float4 uv_rect;
};

struct FrameUbo {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 light_vp;
    float4 eye_and_flags;
    float4 light_dir_amb;
    float4 point_pos_radius[4];
    float4 point_col_int[4];
    float4 atmo_sun_dir_int;
    float4 atmo_sun_col_size;
    float4 atmo_moon_dir_int;
    float4 atmo_moon_col_stars;
    float4 atmo_sky_zenith_fog;
    float4 atmo_sky_horiz_exp;
    float4 atmo_gnd_amb_bloom;
    float4 atmo_sky_params;
    float4 screen_params; // .xy = inv viewport, .z = aspect, .w = as_type<float>(pbr_layer_mask)
};

struct MainFsOut {
    float4 hdr [[color(0)]];
    float4 nr  [[color(1)]]; // .rg = oct_encode(N), .b = roughness, .a = refl_mask
};

struct PointShadowUbo {
    float4x4 face_vp;
    float4 light_pos_skip;
};

struct PrefilterUbo {
    uint face;
    float roughness;
    float mip_idx;
    float pad;
};

struct SkyVsOut {
    float4 position [[position]];
    float2 ndc;
};

struct FsQuadOut {
    float4 position [[position]];
    float2 uv;
};

struct VsOut {
    float4 position [[position]];
    float3 world_pos;
    float3 world_normal;
    float4 base_color;
    float2 uv;
    float4 mat;
    float4 light_clip;
    uint flags [[flat]];
};

constant float kPi = 3.14159265359f;
constant float kGoldenAngle = 2.39996322973f;

inline float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 srgb_to_linear(float3 c) {
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return select(lo, hi, c > float3(0.04045f));
}

inline float3 linear_to_srgb(float3 l) {
    float3 c = max(l, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return select(lo, hi, c > float3(0.0031308f));
}

inline float3 safe_normalize(float3 v, float3 fb) {
    float l = length(v);
    return (l > 1e-5f) ? (v / l) : fb;
}

inline float2 oct_wrap(float2 v) {
    return (1.0f - abs(v.yx)) * select(float2(-1.0f), float2(1.0f), v >= float2(0.0f));
}

inline float2 oct_encode(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5f);
    if (n.z < 0.0f) {
        n.xy = oct_wrap(n.xy);
    }
    return n.xy;
}

inline float3 oct_decode(float2 e) {
    float3 n = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    if (n.z < 0.0f) {
        n.xy = oct_wrap(n.xy);
    }
    return safe_normalize(n, float3(0.0f, 1.0f, 0.0f));
}

inline float ign_noise(float2 xy) {
    return fract(52.9829189f * fract(dot(xy, float2(0.06711056f, 0.00583715f))));
}

inline float hash21(float2 p) {
    float3 p3 = fract(float3(p.x, p.y, p.x) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float hash31(float3 p3) {
    p3 = fract(p3 * 0.1031f);
    p3 += dot(p3, p3.zyx + 31.32f);
    return fract((p3.x + p3.y) * p3.z);
}

inline float3 hash33(float3 p3) {
    p3 = fract(p3 * float3(0.1031f, 0.1030f, 0.0973f));
    p3 += dot(p3, p3.yxz + 33.33f);
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

inline float vnoise2(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float a = hash21(i + float2(0.0f, 0.0f));
    float b = hash21(i + float2(1.0f, 0.0f));
    float c = hash21(i + float2(0.0f, 1.0f));
    float d = hash21(i + float2(1.0f, 1.0f));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

inline float vnoise3(float3 p) {
    float3 i = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0f - 2.0f * f);
    float n000 = hash31(i + float3(0.0f, 0.0f, 0.0f));
    float n100 = hash31(i + float3(1.0f, 0.0f, 0.0f));
    float n010 = hash31(i + float3(0.0f, 1.0f, 0.0f));
    float n110 = hash31(i + float3(1.0f, 1.0f, 0.0f));
    float n001 = hash31(i + float3(0.0f, 0.0f, 1.0f));
    float n101 = hash31(i + float3(1.0f, 0.0f, 1.0f));
    float n011 = hash31(i + float3(0.0f, 1.0f, 1.0f));
    float n111 = hash31(i + float3(1.0f, 1.0f, 1.0f));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

inline float fbm3_2d(float2 p) {
    float v = 0.0f;
    float amp = 0.5f;
    float2x2 rot = float2x2(float2(0.80f, -0.60f), float2(0.60f, 0.80f));
    for (int i = 0; i < 3; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.03f + float2(13.7f, 29.1f);
        amp *= 0.5f;
    }
    return v;
}

inline float fbm4(float2 p) {
    float v = 0.0f;
    float amp = 0.5f;
    float2x2 rot = float2x2(float2(0.80f, -0.60f), float2(0.60f, 0.80f));
    for (int i = 0; i < 4; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.04f + float2(17.1f, 31.7f);
        amp *= 0.5f;
    }
    return v;
}

inline float fbm5_2d(float2 p) {
    float v = 0.0f;
    float amp = 0.5f;
    float2x2 rot = float2x2(float2(0.80f, -0.60f), float2(0.60f, 0.80f));
    for (int i = 0; i < 5; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.04f + float2(17.1f, 31.7f);
        amp *= 0.5f;
    }
    return v;
}

inline float fbm6_2d(float2 p) {
    float v = 0.0f;
    float amp = 0.5f;
    float2x2 rot = float2x2(float2(0.80f, -0.60f), float2(0.60f, 0.80f));
    for (int i = 0; i < 6; i++) {
        v += amp * vnoise2(p);
        p = rot * p * 2.03f + float2(17.1f, 31.7f);
        amp *= 0.5f;
    }
    return v;
}

inline float ridged_fbm6_2d(float2 p) {
    float v = 0.0f;
    float amp = 0.5f;
    float2x2 rot = float2x2(float2(0.80f, -0.60f), float2(0.60f, 0.80f));
    for (int i = 0; i < 6; i++) {
        float n = 1.0f - abs(vnoise2(p) * 2.0f - 1.0f);
        v += amp * (n * sqrt(max(n, 0.0f)));
        p = rot * p * 2.05f + float2(13.3f, 27.9f);
        amp *= 0.5f;
    }
    return v;
}

inline float fbm3_3d(float3 p) {
    float v = 0.0f;
    float amp = 0.5f;
    for (int i = 0; i < 3; i++) {
        v += amp * vnoise3(p);
        p = p * 2.05f + float3(11.3f, 23.9f, 7.1f);
        amp *= 0.5f;
    }
    return v;
}

inline float worley2(float2 p) {
    float2 n = floor(p);
    float2 f = fract(p);
    float md = 8.0f;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 cell = n + g;
            float2 o = float2(hash21(cell), hash21(cell + float2(37.2f, 17.9f)));
            float2 r = g + o - f;
            md = min(md, dot(r, r));
        }
    }
    return sqrt(md);
}

inline float worley3(float3 p) {
    float3 n = floor(p);
    float3 f = fract(p);
    float md = 8.0f;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 g = float3(float(i), float(j), float(k));
                float3 o = hash33(n + g);
                float3 r = g + o - f;
                md = min(md, dot(r, r));
            }
        }
    }
    return clamp(sqrt(md), 0.0f, 1.0f);
}

inline float remap01(float v, float lo, float hi) {
    return clamp((v - lo) / max(hi - lo, 1e-4f), 0.0f, 1.0f);
}

inline float3 apply_world_grad_normal(float3 N, float3 grad, float strength) {
    float3 grad_t = grad - N * dot(grad, N);
    float g_len = length(grad_t);
    if (g_len > 1.35f) grad_t *= (1.35f / g_len);
    return safe_normalize(N - grad_t * strength, N);
}

inline float travertine_height(float3 p, float3 an) {
    float2 st;
    if (an.y >= 0.72f) {
        st = p.xz / float2(1.20f, 0.85f);
    } else if (an.z >= an.x) {
        st = float2(p.x / 1.20f, p.y / 0.55f);
    } else {
        st = float2(p.z / 1.20f, p.y / 0.55f);
    }
    float row = floor(st.y);
    float2 b_uv = float2(st.x + fract(row * 0.5f) * 0.5f, st.y);
    float2 bf = fract(b_uv);
    float edge_m = min(min(bf.x, 1.0f - bf.x) * 1.20f, min(bf.y, 1.0f - bf.y) * 0.55f);
    float mortar = 1.0f - smoothstep(0.008f, 0.026f, edge_m);
    float bevel = smoothstep(0.016f, 0.050f, edge_m);
    float vein = fbm3_3d(p * float3(1.1f, 4.6f, 1.1f));
    float pores = smoothstep(0.66f, 0.84f, vnoise3(p * 12.0f + float3(vein * 1.1f)));
    return bevel * 0.018f - mortar * 0.022f - pores * 0.007f + (vein - 0.5f) * 0.006f;
}

inline float flagstone_height(float2 xz) {
    float2 warp = float2(vnoise2(xz * 1.3f) - 0.5f, vnoise2(xz * 1.3f + float2(9.1f, 4.7f)) - 0.5f) * 0.032f;
    float2 st = (xz + warp) / 1.40f;
    float row = floor(st.y);
    float2 p_uv = float2(st.x + fract(row * 0.5f) * 0.5f, st.y);
    float2 pf = fract(p_uv);
    float edge_m = min(min(pf.x, 1.0f - pf.x), min(pf.y, 1.0f - pf.y)) * 1.40f;
    float mortar = 1.0f - smoothstep(0.010f, 0.030f, edge_m);
    float grain = fbm3_2d(xz * 2.8f);
    return (1.0f - mortar) * 0.020f + (grain - 0.5f) * 0.007f;
}

inline float gold_brush_height(float3 p) {
    float b1 = vnoise3(p * float3(26.0f, 4.5f, 26.0f));
    float b2 = vnoise3(p * float3(12.0f, 2.5f, 12.0f));
    return (b1 * 0.60f + b2 * 0.40f) * 0.006f;
}

inline float iron_dimple_height(float3 p) {
    return (vnoise3(p * 18.0f) * 0.68f + vnoise3(p * 38.0f) * 0.32f) * 0.010f;
}

inline float foliage_leaf_height(float3 p) {
    return fbm3_3d(p * 3.6f) * 0.024f + vnoise3(p * 14.0f) * 0.015f;
}

inline float wood_plank_height(float3 p) {
    float plank_id = floor(p.z * 6.0f + p.x * 0.25f);
    float plank_f = fract(p.z * 6.0f + p.x * 0.25f);
    float seam = 1.0f - smoothstep(0.018f, 0.056f, min(plank_f, 1.0f - plank_f));
    float warp = fbm3_3d(p * float3(1.5f, 4.5f, 4.5f)) * 4.5f;
    float rings = 0.5f + 0.5f * sin(p.x * 4.0f + p.y * 24.0f + p.z * 16.0f + warp + plank_id * 2.1f);
    return rings * 0.009f - seam * 0.018f;
}

inline float terracotta_height(float3 p) {
    return fbm3_3d(p * 5.2f) * 0.008f + vnoise3(p * 20.0f) * 0.003f;
}

inline float3 eval_water_normal(float3 wp, float3 N_base, float t) {
    // 6-wave analytical Gerstner/sine normal perturbation with controlled gentle amplitude (max 0.055 tilt)
    if (N_base.y < 0.5f) return N_base;
    const float2 dirs[6] = {
        float2( 0.866f,  0.500f),
        float2(-0.616f,  0.788f),
        float2( 0.342f, -0.940f),
        float2(-0.927f, -0.375f),
        float2( 0.174f,  0.985f),
        float2(-0.766f,  0.643f)
    };
    const float freqs[6] = { 3.4f, 5.6f, 8.6f, 12.4f, 16.8f, 22.0f };
    const float spds[6]  = { 1.4f, 1.9f, 2.5f,  3.1f,  3.7f,  4.4f };
    const float amps[6]  = { 0.0046f, 0.0028f, 0.0017f, 0.0011f, 0.0007f, 0.00045f };
    float2 grad = float2(0.0f);
    for (int i = 0; i < 6; i++) {
        float ph = dot(wp.xz, dirs[i]) * freqs[i] + t * spds[i];
        grad += dirs[i] * (cos(ph) * freqs[i] * amps[i]);
    }
    float r_c = length(wp.xz);
    if (r_c > 1e-4f) {
        float2 r_dir = wp.xz / r_c;
        float r_ph = r_c * 10.5f - t * 3.1f;
        float r_env = exp(-r_c * 0.42f);
        grad += r_dir * (cos(r_ph) * 10.5f * 0.0024f * r_env);
    }
    // Concentric expanding water ripple rings centered around the 4 fountain jet splash points
    const float2 jet_pts[4] = {
        float2( 1.05f,  0.0f),
        float2(-1.05f,  0.0f),
        float2( 0.0f,   1.05f),
        float2( 0.0f,  -1.05f)
    };
    for (int j = 0; j < 4; j++) {
        float2 dv = wp.xz - jet_pts[j];
        float rj = length(dv);
        if (rj > 0.015f && rj < 1.85f) {
            float r_env = exp(-rj * 2.15f) * smoothstep(0.015f, 0.09f, rj);
            float j_ph = rj * 22.0f - t * 6.2f + float(j) * 1.570796f;
            grad += (dv / rj) * (cos(j_ph) * 22.0f * 0.00145f * r_env);
        }
    }
    float2 tilt = grad * 0.55f;
    float t_len = length(tilt);
    if (t_len > 0.062f) tilt *= (0.062f / t_len);
    return normalize(float3(-tilt.x, 1.0f, -tilt.y));
}

inline float caustic_voronoi(float2 p) {
    float2 n = floor(p);
    float2 f = fract(p);
    float md1 = 8.0f;
    float md2 = 8.0f;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 g = float2(float(i), float(j));
            float2 cell = n + g;
            float2 o = float2(hash21(cell), hash21(cell + float2(37.2f, 17.9f)));
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    float edge = sqrt(md2) - sqrt(md1);
    return pow(clamp(1.0f - edge * 2.15f, 0.0f, 1.0f), 2.8f);
}

inline float eval_water_caustics(float2 xz, float t) {
    float2 p1 = xz * 2.55f + float2(t * 0.24f, -t * 0.19f);
    p1 += 0.14f * float2(sin(xz.y * 3.1f + t * 1.4f), cos(xz.x * 2.9f - t * 1.2f));
    float2 p2 = xz * 3.75f + float2(-t * 0.21f, t * 0.27f);
    p2 += 0.11f * float2(cos(xz.y * 4.2f - t * 1.6f), sin(xz.x * 3.8f + t * 1.5f));
    float c1 = caustic_voronoi(p1);
    float c2 = caustic_voronoi(p2);
    return clamp((c1 + c2) * 0.55f + (c1 * c2) * 1.35f, 0.0f, 1.85f);
}

inline float hg_phase(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cos_theta, 0.008f);
    return (1.0f - g2) / (4.0f * kPi * denom * sqrt(denom));
}

inline float3 eval_stars(float3 V, float star_vis, float time) {
    if (star_vis <= 0.005f || V.y <= 0.01f) return float3(0.0f);
    float3 acc = float3(0.0f);
    // Subtle tilted Milky Way band (toned down for photographic night sky exposure)
    float3 mw_axis = normalize(float3(0.42f, 0.62f, -0.66f));
    float mw_lat = abs(dot(V, mw_axis));
    float mw_band = exp(-mw_lat * mw_lat * 14.0f);
    float mw_dust = fbm3_3d(V * 7.5f + float3(2.1f, 5.4f, 1.3f));
    float3 mw_col = float3(0.026f, 0.036f, 0.064f) * mw_band * smoothstep(0.30f, 0.74f, mw_dust);
    acc += mw_col;

    // Layer 1: bright hero stars (35% tighter pinpoint radius, power-law magnitudes & blue/warm stellar temps)
    {
        float3 p = V * 165.0f;
        float3 cell = floor(p);
        float3 f = fract(p) - 0.5f;
        float3 rnd = hash33(cell);
        if (rnd.x > 0.966f) {
            float3 off = (rnd - 0.5f) * 0.62f;
            float d = length(f - off);
            float core = exp(-d * d * 560.0f);
            float halo = exp(-d * d * 95.0f) * 0.085f;
            float mag = mix(0.45f, 1.45f, pow(fract(rnd.x * 113.7f), 2.2f));
            float twinkle = 0.80f + 0.20f * sin(time * 1.6f + rnd.y * 62.8318f);
            float3 tint = mix(
                mix(float3(0.66f, 0.82f, 1.0f), float3(1.0f, 0.98f, 0.95f), smoothstep(0.0f, 0.55f, rnd.z)),
                float3(1.0f, 0.82f, 0.58f),
                smoothstep(0.55f, 1.0f, rnd.z)
            );
            acc += tint * ((core + halo) * twinkle * mag * 3.4f);
        }
    }
    // Layer 2: medium field stars
    {
        float3 p = V * 285.0f + float3(41.3f, 19.7f, 73.1f);
        float3 cell = floor(p);
        float3 f = fract(p) - 0.5f;
        float3 rnd = hash33(cell);
        if (rnd.x > 0.946f) {
            float3 off = (rnd - 0.5f) * 0.66f;
            float d = length(f - off);
            float core = exp(-d * d * 615.0f);
            float mag = mix(0.35f, 1.25f, pow(fract(rnd.x * 97.3f), 2.4f));
            float twinkle = 0.82f + 0.18f * sin(time * 2.2f + rnd.y * 62.8318f);
            float3 tint = mix(float3(0.72f, 0.85f, 1.0f), float3(1.0f, 0.90f, 0.72f), rnd.z);
            acc += tint * (core * twinkle * mag * 1.25f);
        }
    }
    // Layer 3: faint star dust concentrated near Milky Way
    {
        float3 p = V * 420.0f + float3(91.7f, 11.2f, 37.9f);
        float3 cell = floor(p);
        float3 f = fract(p) - 0.5f;
        float3 rnd = hash33(cell);
        float thresh = mix(0.958f, 0.912f, mw_band);
        if (rnd.x > thresh) {
            float3 off = (rnd - 0.5f) * 0.68f;
            float d = length(f - off);
            float core = exp(-d * d * 660.0f);
            float3 tint = mix(float3(0.78f, 0.88f, 1.0f), float3(1.0f, 0.95f, 0.86f), rnd.z);
            acc += tint * (core * 0.55f);
        }
    }
    float horiz_mask = smoothstep(0.02f, 0.18f, V.y);
    return acc * (star_vis * horiz_mask);
}

// Analytical ray-sphere intersection from origin (0, r0, 0) upward along V.y to shell radius R
inline float ray_sphere_dist(float r0, float Vy, float R) {
    float b = r0 * Vy;
    float c = r0 * r0 - R * R;
    float disc = max(b * b - c, 0.0f);
    return max(-b + sqrt(disc), 0.0f);
}

// True 3D Volumetric Cumulus Density Field backed by seamless 64^3 3D + 256^2 2D noise textures.
inline float eval_cloud_3d_tex(
    float3 rel_pos, float h_norm, float cov, float3 wind, bool high_detail,
    texture3d<float> n3d, texture2d<float> n2d, sampler samp, thread float &out_weather
) {
    float h_prof = smoothstep(0.0f, 0.16f, h_norm) * smoothstep(1.0f, 0.52f, h_norm);
    if (h_prof <= 0.002f) return 0.0f;

    float2 wp_xz = (rel_pos.xz + wind.xz) * 0.000145f;
    float w_base = n2d.sample(samp, wp_xz * 0.125f, level(0.0f)).r;
    float w_ridge = n2d.sample(samp, (wp_xz * 2.15f + float2(7.3f, -4.1f)) * 0.0625f, level(0.0f)).g;
    float weather = w_base * 0.68f + w_ridge * 0.32f;
    out_weather = weather;

    float thresh = mix(0.64f, 0.32f, cov);
    if (weather * 0.56f + 0.385f <= thresh) return 0.0f;

    float3 p3 = (rel_pos + wind) * float3(0.00038f, 0.00052f, 0.00038f);
    float base_n = n3d.sample(samp, p3 * 0.25f, level(0.0f)).r;
    float base_shape = clamp((weather * 0.56f + base_n * 0.44f - thresh) / max(1.0f - thresh, 0.18f), 0.0f, 1.0f);
    base_shape *= h_prof;
    if (base_shape <= 0.01f) return 0.0f;

    if (!high_detail) {
        return clamp(base_shape * 1.45f, 0.0f, 1.0f);
    }

    float3 q = p3 * 3.45f + float3(base_n * 0.40f);
    float w0 = n3d.sample(samp, q * 0.125f, level(0.0f)).g;
    float d = remap01(base_shape, 0.34f * (1.0f - w0) * (1.0f - base_shape * 0.25f), 0.76f);
    float wisps = n3d.sample(samp, (p3 * 5.2f + float3(w0 * 0.55f)) * 0.0625f, level(0.0f)).b;
    d = clamp((d - (1.0f - wisps) * 0.06f * (1.0f - d)) * 1.38f, 0.0f, 1.0f);
    return d * d * (3.0f - 2.0f * d);
}

// Fast 1-fetch light-march cloud density reusing primary-step weather envelope.
inline float eval_cloud_light_tex(
    float3 rel_pos, float h_norm, float cov, float3 wind, float weather,
    texture3d<float> n3d, sampler samp
) {
    float h_prof = smoothstep(0.0f, 0.16f, h_norm) * smoothstep(1.0f, 0.52f, h_norm);
    if (h_prof <= 0.002f) return 0.0f;
    float thresh = mix(0.64f, 0.32f, cov);
    float3 p3 = (rel_pos + wind) * float3(0.00038f, 0.00052f, 0.00038f);
    float base_n = n3d.sample(samp, p3 * 0.25f, level(0.0f)).r;
    float base_shape = clamp((weather * 0.56f + base_n * 0.44f - thresh) / max(1.0f - thresh, 0.18f), 0.0f, 1.0f) * h_prof;
    return clamp(base_shape * 1.45f, 0.0f, 1.0f);
}

// Texture-backed 4-cascade distant ocean wave height (identical spatial scales to analytical version).
inline float eval_ocean_wave_h_tex(float2 p, float t, float detail_fade, texture2d<float> n2d, sampler samp) {
    const float2x2 r0 = float2x2(float2( 0.9205f,  0.3907f), float2(-0.3907f,  0.9205f));
    const float2x2 r1 = float2x2(float2( 0.3256f,  0.9455f), float2(-0.9455f,  0.3256f));
    const float2x2 r2 = float2x2(float2( 0.6561f, -0.7547f), float2( 0.7547f,  0.6561f));
    const float2x2 r3 = float2x2(float2(-0.4695f,  0.8829f), float2(-0.8829f, -0.4695f));

    float2 p0 = (r0 * p) * float2(0.85f, 1.38f) + float2(t * 0.14f, -t * 0.09f);
    float2 p1 = (r1 * p) * float2(1.48f, 2.30f) + float2(-t * 0.19f, t * 0.16f);
    float2 p3 = (r3 * p) * float2(5.60f, 8.40f) + float2(-t * 0.44f, t * 0.36f);

    float c0 = n2d.sample(samp, p0 * 0.125f, level(0.0f)).r;
    float c1_cell = n2d.sample(samp, (p1 * 0.92f + float2(c0 * 0.45f, -c0 * 0.35f)) * 0.0625f, level(0.0f)).b;
    float c1 = c1_cell * 0.55f + n2d.sample(samp, p1 * (1.15f * 0.125f), level(0.0f)).a * 0.45f;
    float c2 = 0.0f;
    if (detail_fade > 0.01f) {
        float2 p2 = (r2 * p) * float2(2.75f, 4.10f) + float2(t * 0.27f, t * 0.21f);
        c2 = n2d.sample(samp, (p2 + float2(c1 * 0.35f, -c0 * 0.30f)) * 0.125f, level(0.0f)).a;
    }
    float c3 = n2d.sample(samp, p3 * 0.125f, level(0.0f)).a;

    return c0 * 0.50f
         + c1 * 0.27f * mix(0.35f, 1.0f, detail_fade)
         + c2 * 0.14f * detail_fade
         + c3 * 0.09f * mix(0.25f, 1.0f, detail_fade);
}

inline float3 eval_point_air_scatter(float3 eye, float3 view_dir, float max_dist, constant FrameUbo &ubo, float sun_int) {
    float night_boost = mix(0.14f, 1.0f, smoothstep(1.3f, 0.12f, sun_int));
    float3 acc = float3(0.0f);
    for (int i = 0; i < 4; i++) {
        float4 pr = ubo.point_pos_radius[i];
        float4 ci = ubo.point_col_int[i];
        if (pr.w <= 0.2f || ci.w <= 0.1f) continue;
        float3 to_l = pr.xyz - eye;
        float t_c = dot(to_l, view_dir);
        float t_clamped = clamp(t_c, 0.0f, max_dist);
        float3 closest = eye + view_dir * t_clamped;
        float3 diff = pr.xyz - closest;
        float d2 = dot(diff, diff);
        if (d2 > pr.w * pr.w) continue;
        float d_perp = sqrt(d2);
        float s = sqrt(d2 + 0.07f);
        float integral = max(atan2(max_dist * s, s * s + t_c * (t_c - max_dist)), 0.0f) / max(s, 0.14f);
        float env = exp(-d_perp * 2.65f);
        acc += ci.rgb * (ci.w * integral * env * 0.0072f * night_boost);
    }
    return acc;
}

inline float D_GGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / max(kPi * denom * denom, 1e-6f);
}

// Combined G_Smith / (4 * NdotV * NdotL): cancels NdotV * NdotL identically
inline float Vis_SchlickGGX(float NdotV, float NdotL, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) * 0.125f;
    float one_m_k = 1.0f - k;
    return 0.25f / max((NdotV * one_m_k + k) * (NdotL * one_m_k + k), 1e-6f);
}

inline float3 F_Schlick(float cosTheta, float3 F0) {
    float t = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float t2 = t * t;
    return F0 + (1.0f - F0) * (t2 * t2 * t);
}

inline float3 F_SchlickRoughness(float cosTheta, float3 F0, float roughness) {
    float t = clamp(1.0f - cosTheta, 0.0f, 1.0f);
    float t2 = t * t;
    return F0 + (max(float3(1.0f - roughness), F0) - F0) * (t2 * t2 * t);
}

inline float compute_spec_ao(float NdotV, float ao, float roughness) {
    return clamp(pow(max(NdotV + ao, 1e-4f), exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao, 0.0f, 1.0f);
}

inline float3 eval_pbr_light(
    float3 N, float3 V, float3 L, float3 radiance,
    float3 albedo, float roughness, float metallic, float3 F0,
    float spec_scale = 1.0f
) {
    float NdotL = max(dot(N, L), 0.0f);
    if (NdotL <= 0.0f) return float3(0.0f);
    float NdotV = max(dot(N, V), 1e-4f);
    float3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0f);
    float HdotV = max(dot(H, V), 0.0f);

    float D = D_GGX(NdotH, roughness);
    float Vis = Vis_SchlickGGX(NdotV, NdotL, roughness);
    float3 F = F_Schlick(HdotV, F0);

    float3 spec_brdf = min((D * Vis) * F, float3(12.0f)) * spec_scale;
    float3 kD = (float3(1.0f) - F) * (1.0f - metallic);
    return (kD * albedo * (1.0f / kPi) + spec_brdf) * (radiance * NdotL);
}

// Brian Karis Representative-Point Sphere Area Light PBR evaluation (broad molten specular ribbons on columns)
inline float3 eval_pbr_sphere_point_light(
    float3 N, float3 V, float3 R, float3 to_l, float dist, float3 pL, float3 radiance,
    float3 albedo, float roughness, float metallic, float3 F0, float light_r
) {
    float NdotV = max(dot(N, V), 1e-4f);
    float NdotL_d = max(dot(N, pL), 0.0f);

    float3 diff = float3(0.0f);
    if (NdotL_d > 0.0f) {
        float3 H_d = safe_normalize(pL + V, N);
        float3 F_d = F_Schlick(max(dot(H_d, V), 0.0f), F0);
        float3 kD = (float3(1.0f) - F_d) * (1.0f - metallic);
        diff = (kD * albedo * (1.0f / kPi)) * NdotL_d;
    }

    float3 centerToRay = dot(to_l, R) * R - to_l;
    float3 closest = to_l + centerToRay * clamp(light_r / max(length(centerToRay), 1e-4f), 0.0f, 1.0f);
    float3 spec_L = safe_normalize(closest, pL);
    float NdotL_s = max(dot(N, spec_L), 0.0f);

    float3 spec = float3(0.0f);
    if (NdotL_s > 0.0f) {
        float alpha_prime = clamp(roughness + light_r / (2.0f * max(dist, 0.2f)), 0.05f, 1.0f);
        float3 H_s = safe_normalize(spec_L + V, N);
        float NdotH = max(dot(N, H_s), 0.0f);
        float HdotV = max(dot(H_s, V), 0.0f);
        float D = D_GGX(NdotH, alpha_prime);
        float Vis = Vis_SchlickGGX(NdotV, NdotL_s, alpha_prime);
        float3 F_s = F_Schlick(HdotV, F0);
        float3 spec_brdf = min((D * Vis) * F_s, float3(12.0f));
        spec = spec_brdf * NdotL_s;
    }
    return (diff + spec) * radiance;
}

inline float3 eval_foliage_sss(float3 N, float3 V, float3 L, float3 radiance, float3 albedo, float sh) {
    float wrap_ndl = max((dot(N, L) + 0.38f) * (1.0f / 1.38f), 0.0f);
    float bv = clamp(dot(V, -L), 0.0f, 1.0f);
    float back = bv * bv * bv;
    float3 sss_tint = albedo * float3(1.38f, 1.48f, 0.52f);
    return sss_tint * radiance * (0.20f * wrap_ndl * sh + 0.68f * back * mix(0.28f, 1.0f, sh));
}

constant float2 kVogel8[8] = {
    float2(+0.250000f, +0.000000f), float2(-0.319290f, +0.292496f), float2(+0.048872f, -0.556877f), float2(+0.402444f, +0.524918f),
    float2(-0.738535f, -0.130636f), float2(+0.699605f, -0.445031f), float2(-0.234004f, +0.870484f), float2(-0.446271f, -0.859268f)
};

constant float2 kVogel16[16] = {
    float2(+0.125000f, +0.125000f), float2(-0.305893f, -0.013397f), float2(+0.302874f, -0.254002f), float2(-0.061236f, +0.463681f),
    float2(-0.303949f, -0.434586f), float2(+0.572318f, +0.127287f), float2(-0.552244f, +0.318240f), float2(+0.206498f, -0.652770f),
    float2(+0.307317f, +0.660913f), float2(-0.711537f, -0.295745f), float2(+0.761613f, -0.276036f), float2(-0.392587f, +0.751416f),
    float2(-0.227377f, -0.854137f), float2(+0.773834f, +0.494905f), float2(-0.937821f, +0.163529f), float2(+0.600760f, -0.779639f)
};

constant float2 kVogel12[12] = {
    float2(+0.204124f, +0.000000f), float2(-0.260699f, +0.238822f), float2(+0.039904f, -0.454688f), float2(+0.328595f, +0.428593f),
    float2(-0.603011f, -0.106664f), float2(+0.571225f, -0.363367f), float2(-0.191064f, +0.710747f), float2(-0.364379f, -0.701590f),
    float2(+0.790557f, +0.288710f), float2(-0.822442f, +0.339492f), float2(+0.396472f, -0.847237f), float2(+0.292982f, +0.934074f)
};

constant float2 kVogel4[4] = {
    float2(+0.353553f, +0.000000f), float2(-0.451544f, +0.413652f), float2(+0.069116f, -0.787542f), float2(+0.569142f, +0.742346f)
};

// Pass 1: Contact-hardening PCSS (8-tap Vogel blocker search + 16-tap rotated Vogel PCF)
inline float sample_shadow_pcss(
    float4 lc, float ndl, uint flags, float2 frag_xy,
    depth2d<float> shadow_map, sampler shadow_samp
) {
    if ((flags & 8u) == 0u) return 1.0f;
    float3 proj = lc.xyz / max(lc.w, 1e-5f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, proj.y * 0.5f + 0.5f);
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || proj.z < 0.0f || proj.z > 1.0f) {
        return 1.0f;
    }
    float bias = 0.00055f + 0.0011f * (1.0f - ndl);
    float receiver_z = proj.z - bias;
    float2 texel = 1.0f / float2(shadow_map.get_width(), shadow_map.get_height());
    float angle = ign_noise(frag_xy) * (2.0f * kPi);
    float ca = cos(angle);
    float sa = sin(angle);

    if ((flags & 2u) != 0u) {
        // Four samples on a ring that turns from pixel to pixel, always equally soft.
        float lit = 0.0f;
        float2 arm = float2(ca, sa) * 1.4f;
        for (int i = 0; i < 4; i++) {
            lit += (receiver_z <= shadow_map.sample(shadow_samp, uv + arm * texel)) ? 0.25f : 0.0f;
            arm = float2(-arm.y, arm.x);
        }
        float2 rim = min(uv, 1.0f - uv);
        return mix(1.0f, lit, smoothstep(0.0f, 0.03f, min(rim.x, rim.y)));
    }

    // 8-tap rotated Vogel-disk blocker search (precomputed table, 1 sin/cos total)
    float blocker_sum = 0.0f;
    float blocker_cnt = 0.0f;
    float2 search_rad = texel * 5.5f;
    float2x2 rot_s = float2x2(float2(ca * search_rad.x, sa * search_rad.y), float2(-sa * search_rad.x, ca * search_rad.y));
    for (int i = 0; i < 8; i++) {
        float d = shadow_map.sample(shadow_samp, uv + rot_s * kVogel8[i]);
        if (d < receiver_z) {
            blocker_sum += d;
            blocker_cnt += 1.0f;
        }
    }
    if (blocker_cnt < 0.5f) {
        return 1.0f;
    }
    float avg_blocker = blocker_sum / blocker_cnt;
    float penumbra = clamp(((receiver_z - avg_blocker) / max(avg_blocker, 0.06f)) * 18.0f, 0.70f, 4.4f);
    float2 filter_rad = texel * penumbra;
    float2x2 rot_f = float2x2(float2(ca * filter_rad.x, sa * filter_rad.y), float2(-sa * filter_rad.x, ca * filter_rad.y));

    // 16-tap rotated Vogel-disk PCF
    float vis = 0.0f;
    for (int i = 0; i < 16; i++) {
        float d = shadow_map.sample(shadow_samp, uv + rot_f * kVogel16[i]);
        vis += (receiver_z <= d) ? 1.0f : 0.0f;
    }
    float shadow = vis * (1.0f / 16.0f);
    float2 edge = min(uv, 1.0f - uv);
    float edge_fade = smoothstep(0.0f, 0.03f, min(edge.x, edge.y));
    return mix(1.0f, shadow, edge_fade);
}

// Pass 2: 4x6 Omnidirectional Point-Light Cube Shadow Atlas lookup (384x384/face, 12-tap rotated Vogel PCF)
inline float sample_point_shadow_pcf12(
    int light_idx, float3 light_pos, float radius, float3 wp, float3 N,
    float2 frag_xy, depth2d<float> pt_atlas, sampler shadow_samp, bool simple
) {
    float3 d = (wp + N * 0.028f) - light_pos;
    float3 ad = abs(d);
    int face = 0;
    float sx = 0.0f, sy = 0.0f, sz = 1.0f;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        if (d.x >= 0.0f) { face = 0; sx =  d.z; sy =  d.y; sz =  d.x; }
        else             { face = 1; sx = -d.z; sy =  d.y; sz = -d.x; }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        if (d.y >= 0.0f) { face = 2; sx =  d.x; sy =  d.z; sz =  d.y; }
        else             { face = 3; sx =  d.x; sy = -d.z; sz = -d.y; }
    } else {
        if (d.z >= 0.0f) { face = 4; sx = -d.x; sy =  d.y; sz =  d.z; }
        else             { face = 5; sx =  d.x; sy =  d.y; sz = -d.z; }
    }
    float near_p = 0.18f;
    float far_p = max(radius, 1.0f);
    if (sz <= near_p || sz >= far_p) return 1.0f;
    float u = 0.5f * (sx / sz) + 0.5f;
    float v = 0.5f - 0.5f * (sy / sz);
    // Constant world-space receiver bias (0.032m along major axis) for crisp 384x384 lantern cage & column shadows
    float sz_biased = max(sz - 0.032f, near_p + 1e-4f);
    float z_ref = (far_p * (sz_biased - near_p)) / max((far_p - near_p) * sz_biased, 1e-5f);

    float angle = ign_noise(frag_xy + float2(float(light_idx) * 19.3f, 7.1f)) * (2.0f * kPi);
    float ca = cos(angle);
    float sa = sin(angle);
    float2 tile_size = float2(1.0f / 6.0f, 0.25f);
    float2 tile_min = float2(float(face), float(light_idx)) * tile_size;
    float2 base_uv = tile_min + float2(u, v) * tile_size;
    float2 tile_tex = float2(1.0f / 2304.0f, 1.0f / 1536.0f);
    float2 clamp_lo = tile_min + tile_tex * 0.5f;
    float2 clamp_hi = tile_min + tile_size - tile_tex * 0.5f;
    float2 pcf_rad = tile_tex * mix(0.55f, 2.20f, clamp(sz * (1.0f / 7.5f), 0.0f, 1.0f));
    float2x2 rot_p = float2x2(float2(ca * pcf_rad.x, sa * pcf_rad.y), float2(-sa * pcf_rad.x, ca * pcf_rad.y));
    float vis = 0.0f;
    if (simple) {
        for (int i = 0; i < 4; i++) {
            float sd = pt_atlas.sample(shadow_samp, clamp(base_uv + rot_p * kVogel4[i], clamp_lo, clamp_hi));
            vis += (z_ref <= sd) ? 1.0f : 0.0f;
        }
        return vis * 0.25f;
    }
    for (int i = 0; i < 12; i++) {
        float sd = pt_atlas.sample(shadow_samp, clamp(base_uv + rot_p * kVogel12[i], clamp_lo, clamp_hi));
        vis += (z_ref <= sd) ? 1.0f : 0.0f;
    }
    return vis * (1.0f / 12.0f);
}

inline float3 eval_sky_reflection(
    constant FrameUbo &ubo, float3 R, float roughness,
    float3 sun_L, float sun_int, float3 moon_L, float moon_int
) {
    float elev = max(R.y, 0.0f);
    float low_sun = clamp(1.0f - max(sun_L.y, 0.0f) * 2.4f, 0.0f, 1.0f);
    float night_mode = smoothstep(0.25f, 0.02f, sun_int);
    float night_moon = night_mode * clamp(moon_int * 2.0f, 0.0f, 1.0f);
    float3 zenith_base = ubo.atmo_sky_zenith_fog.rgb * mix(float3(1.0f), float3(0.46f, 0.54f, 0.88f), night_moon);
    float3 horizon = ubo.atmo_sky_horiz_exp.rgb * mix(float3(1.0f), float3(0.50f, 0.58f, 0.86f), night_moon);
    float3 zenith = mix(
        zenith_base,
        min(zenith_base, float3(0.055f, 0.115f, 0.285f)),
        low_sun * (1.0f - night_mode) * smoothstep(0.15f, 0.65f, elev) * 0.65f
    );
    float gh_factor = low_sun * (1.0f - night_mode) * smoothstep(0.2f, 0.6f, sun_int);
    float anti_solar = clamp(-dot(R, sun_L) * 0.5f + 0.5f, 0.0f, 1.0f);
    zenith = mix(zenith, horizon * 0.78f, 0.38f * gh_factor * anti_solar);
    float3 ground = ubo.atmo_gnd_amb_bloom.rgb;

    float3 sharp_sky = mix(zenith, horizon, pow(1.0f - elev, mix(3.4f, 4.6f, low_sun)));
    if (sun_int > 0.001f) {
        sharp_sky += ubo.atmo_sun_col_size.rgb * pow(1.0f - elev, 9.5f) * low_sun * clamp(sun_int * 0.42f, 0.0f, 1.15f) * 0.45f;
    }
    if (R.y < 0.0f) {
        sharp_sky = mix(horizon, ground, smoothstep(0.0f, -0.22f, R.y));
    }
    float3 rough_sky = mix(ground, mix(horizon, zenith, 0.45f), R.y * 0.5f + 0.5f);
    float3 env = mix(sharp_sky, rough_sky, roughness * roughness);

    float gloss = 1.0f - roughness;
    float sun_pow = mix(4.0f, 180.0f, gloss * gloss);
    float sun_above = smoothstep(-0.04f, 0.04f, R.y);
    if (sun_int > 0.001f) {
        float sdot = max(dot(R, sun_L), 0.0f);
        env += ubo.atmo_sun_col_size.rgb * (pow(sdot, sun_pow) * (0.25f + 1.8f * gloss * gloss) * sun_int) * sun_above;
    }
    if (moon_int > 0.01f) {
        float mdot = max(dot(R, moon_L), 0.0f);
        env += ubo.atmo_moon_col_stars.rgb * (pow(mdot, sun_pow * 0.5f) * (0.2f + 0.8f * gloss) * moon_int) * sun_above;
    }
    return env;
}

inline float3 box_project_dir(float3 wp, float3 R) {
    float3 bmin = float3(-13.0f, -0.2f, -13.0f);
    float3 bmax = float3( 13.0f, 11.0f,  13.0f);
    float3 probe_pos = float3(0.0f, 2.25f, 0.0f);
    float3 safe_R = select(R, float3(1e-5f), abs(R) < float3(1e-5f));
    float3 inv_R = 1.0f / safe_R;
    float3 t1 = (bmax - wp) * inv_R;
    float3 t2 = (bmin - wp) * inv_R;
    float3 tmax3 = max(t1, t2);
    float t_hit = max(min(min(tmax3.x, tmax3.y), tmax3.z), 0.1f);
    float3 hit_pos = wp + R * t_hit;
    return safe_normalize(hit_pos - probe_pos, R);
}

inline float eval_ocean_wave_h(float2 p, float t, float detail_fade) {
    // 4 non-collinear rotated anisotropic ocean swell + capillary wave cascades
    const float2x2 r0 = float2x2(float2( 0.9205f,  0.3907f), float2(-0.3907f,  0.9205f)); // +23 deg (primary swell)
    const float2x2 r1 = float2x2(float2( 0.3256f,  0.9455f), float2(-0.9455f,  0.3256f)); // +71 deg (cross swell)
    const float2x2 r2 = float2x2(float2( 0.6561f, -0.7547f), float2( 0.7547f,  0.6561f)); // -49 deg (wind chop)
    const float2x2 r3 = float2x2(float2(-0.4695f,  0.8829f), float2(-0.8829f, -0.4695f)); // +118 deg (capillary ripples)

    float2 p0 = (r0 * p) * float2(0.85f, 1.38f) + float2(t * 0.14f, -t * 0.09f);
    float2 p1 = (r1 * p) * float2(1.48f, 2.30f) + float2(-t * 0.19f, t * 0.16f);
    float2 p2 = (r2 * p) * float2(2.75f, 4.10f) + float2(t * 0.27f, t * 0.21f);
    float2 p3 = (r3 * p) * float2(5.60f, 8.40f) + float2(-t * 0.44f, t * 0.36f);

    float c0 = fbm4(p0);
    float c1_cell = 1.0f - worley2(p1 * 0.92f + float2(c0 * 0.45f, -c0 * 0.35f));
    float c1 = c1_cell * 0.55f + fbm3_2d(p1 * 1.15f) * 0.45f;
    float c2 = fbm3_2d(p2 + float2(c1 * 0.35f, -c0 * 0.30f));
    float c3 = vnoise2(p3) * 0.62f + vnoise2(p3 * 1.92f + float2(11.3f, -7.7f)) * 0.38f;

    return c0 * 0.50f
         + c1 * 0.27f * mix(0.35f, 1.0f, detail_fade)
         + c2 * 0.14f * detail_fade
         + c3 * 0.09f * mix(0.25f, 1.0f, detail_fade);
}

// Derivative-Free Triplanar Height-Map PBR Array Sampling (512x512x8, precomputed dh/du in .r & dh/dv in .a!)
struct PbrTriSample {
    float3 albedo;
    float3 ormh;       // .r = unused, .g = roughness, .b = micro-AO
    float3 world_grad; // precomputed height gradient in world space (1 fetch per axis instead of 3)
};

inline PbrTriSample sample_pbr_triplanar(
    uint layer, float scale, float3 wp, float3 geom_N,
    texture2d_array<float> pbr_albedo_arr,
    texture2d_array<float> pbr_ormh_arr,
    sampler pbr_samp, bool simple
) {
    float3 an = max(abs(geom_N), float3(1e-4f));
    float3 w = an * an;
    w = w * w;
    w /= max(w.x + w.y + w.z, 1e-5f);
    if (simple) {
        // Only the texture that faces the surface most.
        w = (w.x > w.y && w.x > w.z) ? float3(1.0f, 0.0f, 0.0f) : (w.y > w.z ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f));
    }

    const float kGradZero = 128.0f / 255.0f;
    float3 alb = float3(0.0f);
    float3 ormh = float3(0.0f);
    float3 grad = float3(0.0f);

    if (w.x > 0.01f) {
        float2 uv = float2(wp.z, -wp.y) * scale;
        float3 a = pbr_albedo_arr.sample(pbr_samp, uv, layer).rgb;
        float4 o = pbr_ormh_arr.sample(pbr_samp, uv, layer);
        alb  += a * w.x;
        ormh += o.rgb * w.x;
        grad += float3(0.0f, -(o.a - kGradZero), o.r - kGradZero) * w.x;
    }
    if (w.y > 0.01f) {
        float2 uv = float2(wp.x, wp.z) * scale;
        float3 a = pbr_albedo_arr.sample(pbr_samp, uv, layer).rgb;
        float4 o = pbr_ormh_arr.sample(pbr_samp, uv, layer);
        alb  += a * w.y;
        ormh += o.rgb * w.y;
        grad += float3(o.r - kGradZero, 0.0f, o.a - kGradZero) * w.y;
    }
    if (w.z > 0.01f) {
        float2 uv = float2(wp.x, -wp.y) * scale;
        float3 a = pbr_albedo_arr.sample(pbr_samp, uv, layer).rgb;
        float4 o = pbr_ormh_arr.sample(pbr_samp, uv, layer);
        alb  += a * w.z;
        ormh += o.rgb * w.z;
        grad += float3(o.r - kGradZero, -(o.a - kGradZero), 0.0f) * w.z;
    }

    PbrTriSample out_s;
    out_s.albedo = alb;
    out_s.ormh = ormh;
    out_s.world_grad = grad;
    return out_s;
}

// Procedural Material Library (mat_id 0..9, zero vertex tangents, world-space finite-diff normals)
inline void eval_procedural_material(
    uint mat_id, float3 wp, float cam_dist, float cloud_time, float emissive,
    thread float3 &N, thread float3 &albedo, thread float &roughness,
    thread float &metallic, thread float3 &F0
) {
    float dist_fade = 1.0f / (1.0f + cam_dist * 0.032f);
    const float e = 0.012f;
    const float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    const float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    const float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    const float3 k3 = float3( 1.0f,  1.0f,  1.0f);

    if (mat_id == 1u) {
        // MAT_TRAVERTINE: Mediterranean limestone/travertine ashlar blocks + macro weathering + capillary wet meniscus
        float3 an = abs(N);
        float2 st;
        if (an.y >= 0.72f) {
            st = wp.xz / float2(1.20f, 0.85f);
        } else if (an.z >= an.x) {
            st = float2(wp.x / 1.20f, wp.y / 0.55f);
        } else {
            st = float2(wp.z / 1.20f, wp.y / 0.55f);
        }
        float row = floor(st.y);
        float2 b_uv = float2(st.x + fract(row * 0.5f) * 0.5f, st.y);
        float2 bid = floor(b_uv);
        float2 bf = fract(b_uv);
        float edge_x = min(bf.x, 1.0f - bf.x) * 1.20f;
        float edge_y = min(bf.y, 1.0f - bf.y) * 0.55f;
        float edge_m = min(edge_x, edge_y);
        float mortar = 1.0f - smoothstep(0.008f, 0.026f, edge_m);
        float bevel = smoothstep(0.016f, 0.050f, edge_m);
        float bevel_rim = smoothstep(0.012f, 0.028f, edge_m) * (1.0f - smoothstep(0.030f, 0.062f, edge_m));

        float blk_rnd = hash21(bid + float2(19.3f, 7.7f));
        float blk_temp = hash21(bid + float2(43.1f, 29.3f));
        float vein = fbm3_3d(wp * float3(1.1f, 4.6f, 1.1f) + float3(blk_rnd * 4.0f, 0.0f, blk_rnd * 2.5f));
        float pores = smoothstep(0.66f, 0.84f, vnoise3(wp * 12.0f + float3(vein * 1.1f)));
        float fine = vnoise3(wp * 24.0f);

        // +-12% per-block warm/cool travertine tone variance + macro weathering + ground dirt gradient
        float3 block_chroma = mix(float3(0.94f, 0.97f, 1.04f), float3(1.06f, 1.01f, 0.93f), blk_temp);
        float3 block_tint = block_chroma * mix(0.88f, 1.12f, blk_rnd);
        float3 vein_tint = mix(float3(0.88f, 0.85f, 0.80f), float3(1.08f, 1.05f, 0.99f), vein);
        float weather = fbm3_3d(wp * 0.48f + float3(5.2f, 1.7f, 8.9f));
        albedo *= block_tint * vein_tint * mix(0.91f, 1.06f, weather);
        albedo *= mix(1.0f, 0.72f, pores * 0.65f);
        albedo *= mix(1.0f, 0.26f, mortar);
        albedo *= mix(0.90f, 1.03f, bevel);
        albedo *= (1.0f + bevel_rim * 0.07f);

        roughness = clamp(mix(0.42f, 0.84f, 0.35f * (1.0f - vein) + 0.25f * pores + 0.15f * fine + 0.25f * weather), 0.42f, 0.84f);
        roughness = mix(roughness, 0.90f, mortar);

        // Unmistakable wet stone on inner basin curb, 36cm pedestal capillary zone & patio step seam
        float wet_band = 0.0f;
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.26f && wp.y > 0.34f && wp.y < 0.58f) {
            float w_noise = (vnoise3(wp * 5.8f) - 0.5f) * 0.045f;
            float wy = wp.y + w_noise;
            float waterline = smoothstep(0.34f, 0.39f, wp.y) * (1.0f - smoothstep(0.50f, 0.56f, wy));
            float wxz = 1.0f - smoothstep(1.96f, 2.10f, box_r);
            // Upright faces only. The rim's top lies level, so a limit in height would fall to either side
            // of it from pixel to pixel.
            wet_band = max(wet_band, waterline * wxz * (1.0f - smoothstep(0.35f, 0.70f, N.y)));
        }
        float ped_r = length(wp.xz);
        if (ped_r < 0.78f && wp.y > 0.42f && wp.y < 0.84f) {
            float ped_noise = (fbm3_3d(wp * 6.2f) - 0.5f) * 0.11f;
            float ped_y = smoothstep(0.42f, 0.46f, wp.y) * (1.0f - smoothstep(0.68f, 0.84f, wp.y + ped_noise));
            float ped_rad = smoothstep(0.78f, 0.64f, ped_r);
            wet_band = max(wet_band, ped_y * ped_rad);
        }
        if (box_r < 2.85f && wp.y < 0.16f) {
            float seam_noise = mix(0.65f, 1.0f, vnoise2(wp.xz * 3.2f));
            float seam_xz = smoothstep(2.85f, 2.48f, box_r);
            float seam_y = smoothstep(0.16f, 0.02f, wp.y);
            wet_band = max(wet_band, seam_xz * seam_y * seam_noise * 0.78f);
        }

        // Subtle damp/dirt darkening gradient near the ground (y < 0.75m, 0.86x modulated by low-freq FBM)
        float gnd_dirt = smoothstep(0.75f, 0.0f, wp.y) * mix(0.55f, 1.0f, weather) * (1.0f - wet_band);
        albedo *= mix(1.0f, 0.86f, gnd_dirt);
        roughness = mix(roughness, min(roughness + 0.08f, 0.92f), gnd_dirt * 0.60f);

        if (wet_band > 0.001f) {
            albedo *= mix(1.0f, 0.34f, wet_band);
            roughness = mix(roughness, 0.055f, wet_band);
            F0 = mix(F0, float3(0.036f), wet_band);
        }

        float3 grad = (k0 * travertine_height(wp + k0 * e, an) +
                       k1 * travertine_height(wp + k1 * e, an) +
                       k2 * travertine_height(wp + k2 * e, an) +
                       k3 * travertine_height(wp + k3 * e, an)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.58f * dist_fade * (1.0f - 0.55f * wet_band));
    } else if (mat_id == 2u) {
        // MAT_FLAGSTONE: weathered limestone pavers with per-slab tilt normals, +-10% variation & localized puddles
        float2 warp = float2(vnoise2(wp.xz * 1.3f) - 0.5f, vnoise2(wp.xz * 1.3f + float2(9.1f, 4.7f)) - 0.5f) * 0.032f;
        float2 st = (wp.xz + warp) / 1.40f;
        float row = floor(st.y);
        float2 p_uv = float2(st.x + fract(row * 0.5f) * 0.5f, st.y);
        float2 pid = floor(p_uv);
        float2 pf = fract(p_uv);
        float edge_m = min(min(pf.x, 1.0f - pf.x), min(pf.y, 1.0f - pf.y)) * 1.40f;
        float mortar = 1.0f - smoothstep(0.010f, 0.030f, edge_m);
        float edge_wear = (1.0f - smoothstep(0.025f, 0.105f, edge_m)) * (1.0f - mortar);

        float prnd = hash21(pid + float2(3.7f, 11.9f));
        float prnd2 = hash21(pid + float2(19.1f, 5.3f));
        float prnd3 = hash21(pid + float2(31.7f, 17.3f));
        float prnd4 = hash21(pid + float2(11.3f, 41.9f));
        float grain = fbm3_2d(wp.xz * 2.8f + float2(prnd * 5.0f, prnd * 3.0f));
        float grit = vnoise2(wp.xz * 16.0f);

        // Per-slab +-10% albedo & warm/cool limestone variation + darker recessed mortar (0.26x)
        float3 warm_cool = mix(float3(0.94f, 0.97f, 1.04f), float3(1.06f, 1.01f, 0.94f), prnd2);
        float slab_luma = mix(0.90f, 1.10f, prnd);
        float wear_patch = fbm3_2d(wp.xz * 0.55f + float2(-3.1f, 6.4f));
        albedo *= warm_cool * slab_luma * mix(0.92f, 1.07f, grain);
        albedo = mix(albedo, albedo * 1.06f + float3(0.008f), edge_wear * 0.25f);
        albedo *= mix(1.0f, 0.26f, mortar);

        // Restrict damp stone & specular puddles strictly to the fountain splash perimeter (fnt_dist < 3.55m)
        float horiz_mask = smoothstep(0.68f, 0.92f, N.y);
        float fnt_dist = length(wp.xz);
        float range_mask = (fnt_dist < 3.55f) ? (smoothstep(3.65f, 2.55f, fnt_dist) * horiz_mask) : 0.0f;
        float puddle_mask = 0.0f;
        float damp_rim = 0.0f;
        if (range_mask > 0.001f) {
            float puddle_noise = fbm3_2d(wp.xz * 0.48f + float2(4.7f, -2.3f)) * 1.142857f
                               + smoothstep(3.55f, 2.45f, fnt_dist) * 0.16f;
            puddle_mask = smoothstep(0.74f, 0.80f, puddle_noise) * range_mask;
            damp_rim = smoothstep(0.66f, 0.76f, puddle_noise) * range_mask;
        }

        // Weathered limestone roughness breakup (0.46..0.86); localized splash puddles drop to 0.055 & wet albedo
        float r_mix = clamp(0.32f * (1.0f - grain) + 0.28f * grit + 0.20f * wear_patch + 0.20f * prnd, 0.0f, 1.0f);
        float dry_rough = clamp(mix(0.46f, 0.86f, smoothstep(0.08f, 0.90f, r_mix)), 0.46f, 0.86f);
        dry_rough = mix(dry_rough, 0.92f, mortar);
        albedo *= mix(1.0f, 0.48f, damp_rim);
        roughness = mix(dry_rough, 0.055f, puddle_mask);
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.85f && wp.y < 0.16f) {
            float fnt_damp_xz = smoothstep(2.85f, 2.48f, box_r);
            float fnt_damp_y = smoothstep(0.16f, 0.02f, wp.y);
            float fnt_damp = fnt_damp_xz * fnt_damp_y * mix(0.68f, 1.0f, vnoise2(wp.xz * 3.2f));
            albedo *= mix(1.0f, 0.46f, fnt_damp);
            roughness = mix(roughness, 0.085f, fnt_damp * 0.82f);
        }
        metallic = 0.0f;
        F0 = mix(float3(0.030f), float3(0.036f), max(puddle_mask, damp_rim * 0.6f));

        float hx = (flagstone_height(wp.xz + float2(e, 0.0f)) - flagstone_height(wp.xz - float2(e, 0.0f))) / (2.0f * e);
        float hz = (flagstone_height(wp.xz + float2(0.0f, e)) - flagstone_height(wp.xz - float2(0.0f, e))) / (2.0f * e);
        float bump_str = 0.62f * dist_fade * (1.0f - 0.96f * puddle_mask);
        N = apply_world_grad_normal(N, float3(hx, 0.0f, hz), bump_str);
        float2 slab_tilt = (float2(prnd3, prnd4) - 0.5f) * 0.050f * (1.0f - mortar) * (1.0f - 0.96f * puddle_mask) * horiz_mask;
        N = safe_normalize(N + float3(slab_tilt.x, 0.0f, slab_tilt.y) * dist_fade, N);
    } else if (mat_id == 3u) {
        // MAT_WATER: 6-wave analytical Gerstner/sine normal perturbation (controlled 0.055 max tilt)
        N = eval_water_normal(wp, N, cloud_time);
        roughness = 0.025f;
        metallic = 0.0f;
        F0 = float3(0.02f);
    } else if (mat_id == 4u) {
        // MAT_BRUSHED_GOLD: warm burnished 24K gilded bronze F0=(1.00, 0.62, 0.24) modulated by instance tint
        float in_rough = roughness;
        float theta = (dot(wp.xz, wp.xz) > 1e-6f) ? atan2(wp.z, wp.x) : 0.0f;
        float brush_circ = vnoise2(float2(theta * 32.0f, wp.y * 6.5f));
        float brush_vert = vnoise3(wp * float3(26.0f, 4.5f, 26.0f));
        float patina = fbm3_3d(wp * 3.8f);
        float brush = brush_circ * 0.55f + brush_vert * 0.45f;
        float tint_luma = clamp(dot(albedo, float3(0.2126f, 0.7152f, 0.0722f)) / 0.54f, 0.42f, 1.08f);
        float3 base_tint = clamp(albedo / float3(0.913f, 0.480f, 0.054f), float3(0.45f), float3(1.12f));
        float3 gold_f0 = float3(1.00f, 0.62f, 0.24f) * mix(float3(1.0f), float3(tint_luma) * mix(float3(1.0f), base_tint, 0.35f), 0.55f);
        gold_f0 = clamp(gold_f0, float3(0.32f, 0.18f, 0.07f), float3(1.00f, 0.66f, 0.26f));
        F0 = gold_f0;
        albedo = gold_f0 * mix(0.62f, 1.0f, clamp(0.45f + 0.55f * patina, 0.0f, 1.0f));
        metallic = 0.96f;
        if (in_rough < 0.17f) {
            roughness = clamp(0.10f + brush * 0.09f, 0.10f, 0.20f);
        } else {
            roughness = clamp(mix(0.20f, 0.32f, brush) + (1.0f - patina) * 0.10f, 0.18f, 0.42f);
        }

        float3 grad = (k0 * gold_brush_height(wp + k0 * e) +
                       k1 * gold_brush_height(wp + k1 * e) +
                       k2 * gold_brush_height(wp + k2 * e) +
                       k3 * gold_brush_height(wp + k3 * e)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.035f * dist_fade);
    } else if (mat_id == 5u) {
        // MAT_WROUGHT_IRON: hammered dark iron catching warm metallic rim reflections
        float dimple = vnoise3(wp * 18.0f) * 0.68f + vnoise3(wp * 38.0f) * 0.32f;
        albedo = max(albedo, float3(0.065f, 0.068f, 0.075f)) * mix(0.84f, 1.20f, dimple);
        metallic = clamp(max(metallic, 0.85f), 0.80f, 0.92f);
        roughness = mix(0.30f, 0.48f, dimple);
        F0 = mix(float3(0.04f), albedo, metallic);

        float3 grad = (k0 * iron_dimple_height(wp + k0 * e) +
                       k1 * iron_dimple_height(wp + k1 * e) +
                       k2 * iron_dimple_height(wp + k2 * e) +
                       k3 * iron_dimple_height(wp + k3 * e)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.26f * dist_fade);
    } else if (mat_id == 6u) {
        // MAT_FOLIAGE: organic olive/cypress leaf cluster variation + smooth world-space bump
        float cluster = fbm3_3d(wp * 3.6f);
        float leaves = vnoise3(wp * 14.0f);
        float fine_l = vnoise3(wp * 26.0f);
        float3 deep_green = albedo * float3(0.62f, 0.72f, 0.58f);
        float3 sun_olive = albedo * float3(1.24f, 1.28f, 0.86f);
        albedo = mix(deep_green, sun_olive, clamp(cluster * 0.72f + leaves * 0.28f, 0.0f, 1.0f));
        metallic = 0.0f;
        roughness = mix(0.56f, 0.82f, 0.5f * leaves + 0.5f * fine_l);
        F0 = float3(0.035f);

        float3 grad = (k0 * foliage_leaf_height(wp + k0 * e) +
                       k1 * foliage_leaf_height(wp + k1 * e) +
                       k2 * foliage_leaf_height(wp + k2 * e) +
                       k3 * foliage_leaf_height(wp + k3 * e)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.72f * dist_fade);
    } else if (mat_id == 7u) {
        // MAT_FROSTED_GLASS: clear-tinted reflective dark architectural glass in daytime; warm frosted globe when lit
        metallic = 0.0f;
        if (emissive <= 0.02f) {
            albedo = float3(0.045f, 0.055f, 0.065f);
            roughness = 0.03f;
            F0 = float3(0.06f);
        } else {
            float frost = vnoise3(wp * 20.0f);
            roughness = mix(0.20f, 0.30f, frost);
            F0 = float3(0.04f);

            float3 grad = (k0 * vnoise3((wp + k0 * e) * 20.0f) +
                           k1 * vnoise3((wp + k1 * e) * 20.0f) +
                           k2 * vnoise3((wp + k2 * e) * 20.0f) +
                           k3 * vnoise3((wp + k3 * e) * 20.0f)) * (0.005f / (4.0f * e));
            N = apply_world_grad_normal(N, grad, 0.12f * dist_fade);
        }
    } else if (mat_id == 8u) {
        // MAT_WOOD: weathered cedar/oak wood plank grain + roughness streaks
        float plank_id = floor(wp.z * 6.0f + wp.x * 0.25f);
        float plank_f = fract(wp.z * 6.0f + wp.x * 0.25f);
        float seam = 1.0f - smoothstep(0.018f, 0.056f, min(plank_f, 1.0f - plank_f));
        float warp = fbm3_3d(wp * float3(1.5f, 4.5f, 4.5f)) * 4.5f;
        float rings = 0.5f + 0.5f * sin(wp.x * 4.0f + wp.y * 24.0f + wp.z * 16.0f + warp + plank_id * 2.1f);
        float streak = vnoise3(wp * float3(2.2f, 20.0f, 20.0f));
        float grain = rings * 0.65f + streak * 0.35f;
        albedo *= mix(0.74f, 1.15f, grain);
        albedo *= mix(1.0f, 0.48f, seam);
        metallic = 0.0f;
        roughness = mix(0.46f, 0.78f, 1.0f - grain);
        F0 = float3(0.04f);

        float3 grad = (k0 * wood_plank_height(wp + k0 * e) +
                       k1 * wood_plank_height(wp + k1 * e) +
                       k2 * wood_plank_height(wp + k2 * e) +
                       k3 * wood_plank_height(wp + k3 * e)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.40f * dist_fade);
    } else if (mat_id == 9u) {
        // MAT_TERRACOTTA: warm matte Tuscan clay with mineral speckle & rim wear
        float clay = fbm3_3d(wp * 5.2f);
        float speckle = vnoise3(wp * 20.0f);
        float wear = smoothstep(0.45f, 0.92f, N.y) * smoothstep(0.42f, 0.78f, clay);
        albedo *= mix(0.86f, 1.10f, clay) * mix(0.92f, 1.06f, speckle);
        albedo = mix(albedo, albedo * 1.16f + float3(0.025f, 0.020f, 0.015f), wear * 0.45f);
        metallic = 0.0f;
        roughness = mix(0.68f, 0.88f, 0.6f * speckle + 0.4f * (1.0f - clay));
        F0 = float3(0.04f);

        float3 grad = (k0 * terracotta_height(wp + k0 * e) +
                       k1 * terracotta_height(wp + k1 * e) +
                       k2 * terracotta_height(wp + k2 * e) +
                       k3 * terracotta_height(wp + k3 * e)) * (1.0f / (4.0f * e));
        N = apply_world_grad_normal(N, grad, 0.30f * dist_fade);
    }
}

// Scanned CC0 Photogrammetry PBR Material Evaluator (512x512x8 Hardware-Mipmapped 2D Arrays, Procedural Fallback)
// Specialization mode: 0 = full, 1 = simple lit (MAT_DEFAULT), 2 = unlit, 3 = lit PBR excluding MAT_WATER, 4 = scanned PBR only
constant uint kPipeMode [[function_constant(0)]];

inline void eval_pbr_material(
    uint mat_id, float3 wp, float cam_dist, float cloud_time, float emissive,
    uint pbr_layer_mask,
    texture2d_array<float> pbr_albedo_arr,
    texture2d_array<float> pbr_ormh_arr,
    sampler pbr_samp, bool simple,
    thread float3 &N, thread float3 &albedo, thread float &roughness,
    thread float &metallic, thread float3 &F0, thread float &micro_ao
) {
    micro_ao = 1.0f;
    float dist_fade = 1.0f / (1.0f + cam_dist * 0.036f);

    // Castle walls and cobbles are weathered and wetted as the two stones below, from scans of their own.
    bool castle = mat_id == 12u && (pbr_layer_mask & (1u << 8u)) != 0u;
    bool cobbles = mat_id == 13u && (pbr_layer_mask & (1u << 9u)) != 0u;
    if (mat_id == 12u) mat_id = 1u;
    if (mat_id == 13u) mat_id = 2u;

    if (mat_id == 1u && (castle || (pbr_layer_mask & (1u << 0u)) != 0u)) {
        // MAT_TRAVERTINE -> Layer 0 (sandstone_blocks_05, scale 0.42 -> ~2.4m per tile) or Layer 8 (castle_wall_varriation, scale 0.50)
        PbrTriSample s = sample_pbr_triplanar(castle ? 8u : 0u, castle ? 0.50f : 0.42f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float macro_w = fbm3_3d(wp * 0.28f + float3(5.2f, 1.7f, 8.9f));
        float macro_t = fbm3_3d(wp * 0.17f + float3(-3.4f, 2.1f, 6.3f));
        float3 warm_cool = mix(float3(0.95f, 0.98f, 1.04f), float3(1.06f, 1.00f, 0.93f), macro_t);
        float3 tint = mix(float3(1.0f), clamp(albedo * 1.42f, float3(0.55f), float3(1.25f)), 0.52f);
        albedo = s.albedo * tint * warm_cool * mix(0.88f, 1.10f, macro_w);
        roughness = clamp(mix(0.38f, 0.88f, s.ormh.g), 0.36f, 0.90f);
        metallic = 0.0f;
        F0 = float3(0.038f);
        micro_ao = mix(0.46f, 1.0f, s.ormh.b);

        // Unmistakable wet stone on inner basin curb, 36cm pedestal capillary zone & patio step seam
        float wet_band = 0.0f;
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.26f && wp.y > 0.34f && wp.y < 0.58f) {
            float w_noise = (vnoise3(wp * 5.8f) - 0.5f) * 0.045f;
            float wy = wp.y + w_noise;
            float waterline = smoothstep(0.34f, 0.39f, wp.y) * (1.0f - smoothstep(0.50f, 0.56f, wy));
            float wxz = 1.0f - smoothstep(1.96f, 2.10f, box_r);
            // Upright faces only. The rim's top lies level, so a limit in height would fall to either side
            // of it from pixel to pixel.
            wet_band = max(wet_band, waterline * wxz * (1.0f - smoothstep(0.35f, 0.70f, N.y)));
        }
        float ped_r = length(wp.xz);
        if (ped_r < 0.78f && wp.y > 0.42f && wp.y < 0.84f) {
            float ped_noise = (fbm3_3d(wp * 6.2f) - 0.5f) * 0.11f;
            float ped_y = smoothstep(0.42f, 0.46f, wp.y) * (1.0f - smoothstep(0.68f, 0.84f, wp.y + ped_noise));
            float ped_rad = smoothstep(0.78f, 0.64f, ped_r);
            wet_band = max(wet_band, ped_y * ped_rad);
        }
        if (box_r < 2.85f && wp.y < 0.16f) {
            float seam_noise = mix(0.65f, 1.0f, vnoise2(wp.xz * 3.2f));
            float seam_xz = smoothstep(2.85f, 2.48f, box_r);
            float seam_y = smoothstep(0.16f, 0.02f, wp.y);
            wet_band = max(wet_band, seam_xz * seam_y * seam_noise * 0.78f);
        }

        // Ground-contact damp/dirt gradient near y < 0.75m
        float gnd_dirt = smoothstep(0.75f, 0.0f, wp.y) * mix(0.55f, 1.0f, macro_w) * (1.0f - wet_band);
        albedo *= mix(1.0f, 0.85f, gnd_dirt);
        roughness = mix(roughness, min(roughness + 0.08f, 0.92f), gnd_dirt * 0.55f);

        if (wet_band > 0.001f) {
            albedo *= mix(1.0f, 0.34f, wet_band);
            roughness = mix(roughness, 0.055f, wet_band);
            F0 = mix(F0, float3(0.036f), wet_band);
        }
        N = apply_world_grad_normal(N, s.world_grad, 3.20f * dist_fade * (1.0f - 0.62f * wet_band));
        return;
    }

    if (mat_id == 2u && (cobbles || (pbr_layer_mask & (1u << 1u)) != 0u)) {
        // MAT_FLAGSTONE -> Layer 1 (large_floor_tiles_02, scale 0.36 -> ~2.8m per 4x4 slab tile) or Layer 9 (floor_pattern_01, scale 0.62)
        PbrTriSample s = sample_pbr_triplanar(cobbles ? 9u : 1u, cobbles ? 0.62f : 0.36f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float macro_w = fbm3_2d(wp.xz * 0.19f + float2(-3.1f, 6.4f));
        float macro_c = fbm3_2d(wp.xz * 0.13f + float2(8.7f, -4.2f));
        float3 warm_cool = mix(float3(0.94f, 0.98f, 1.04f), float3(1.06f, 1.00f, 0.93f), macro_c);
        // Normalize mid-grey scan albedo around ~0.23 linear so warm Mediterranean limestone base_color shines cleanly
        float3 scan_norm = clamp(s.albedo / 0.23f, float3(0.18f), float3(1.55f));
        albedo = albedo * scan_norm * warm_cool * mix(0.86f, 1.12f, macro_w);
        micro_ao = mix(0.46f, 1.0f, s.ormh.b);

        // Restrict damp stone & specular puddles strictly to the fountain splash perimeter (fnt_dist < 3.55m)
        float horiz_mask = smoothstep(0.68f, 0.92f, N.y);
        float fnt_dist = length(wp.xz);
        float range_mask = (fnt_dist < 3.55f) ? (smoothstep(3.65f, 2.55f, fnt_dist) * horiz_mask) : 0.0f;
        float puddle_mask = 0.0f;
        float damp_rim = 0.0f;
        if (range_mask > 0.001f) {
            float puddle_noise = fbm3_2d(wp.xz * 0.48f + float2(4.7f, -2.3f)) * 1.142857f
                               + smoothstep(3.55f, 2.45f, fnt_dist) * 0.16f;
            puddle_mask = smoothstep(0.74f, 0.80f, puddle_noise) * range_mask;
            damp_rim = smoothstep(0.66f, 0.76f, puddle_noise) * range_mask;
        }

        float dry_rough = clamp(mix(0.38f, 0.88f, s.ormh.g), 0.38f, 0.88f);
        albedo *= mix(1.0f, 0.48f, damp_rim);
        roughness = mix(dry_rough, 0.055f, puddle_mask);
        float box_r = max(abs(wp.x), abs(wp.z));
        if (box_r < 2.85f && wp.y < 0.16f) {
            float fnt_damp_xz = smoothstep(2.85f, 2.48f, box_r);
            float fnt_damp_y = smoothstep(0.16f, 0.02f, wp.y);
            float fnt_damp = fnt_damp_xz * fnt_damp_y * mix(0.68f, 1.0f, vnoise2(wp.xz * 3.2f));
            albedo *= mix(1.0f, 0.46f, fnt_damp);
            roughness = mix(roughness, 0.085f, fnt_damp * 0.82f);
        }
        metallic = 0.0f;
        F0 = mix(float3(0.032f), float3(0.036f), max(puddle_mask, damp_rim * 0.6f));
        N = apply_world_grad_normal(N, s.world_grad, 2.85f * dist_fade * (1.0f - 0.95f * puddle_mask));
        return;
    }

    if (mat_id == 4u && (pbr_layer_mask & (1u << 2u)) != 0u) {
        // MAT_BRUSHED_GOLD -> Layer 2 (scale 0.85, warm burnished 24K gilded bronze with crevice patina)
        PbrTriSample s = sample_pbr_triplanar(2u, 0.85f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float in_rough = roughness;
        float tint_luma = clamp(dot(albedo, float3(0.2126f, 0.7152f, 0.0722f)) / 0.54f, 0.42f, 1.08f);
        float3 base_tint = clamp(albedo / float3(0.913f, 0.480f, 0.054f), float3(0.45f), float3(1.12f));
        float3 gold_f0 = float3(1.00f, 0.62f, 0.24f) * mix(float3(1.0f), float3(tint_luma) * mix(float3(1.0f), base_tint, 0.35f), 0.55f);
        gold_f0 = clamp(gold_f0, float3(0.32f, 0.18f, 0.07f), float3(1.00f, 0.66f, 0.26f));
        F0 = gold_f0;
        albedo = gold_f0 * mix(0.62f, 1.0f, s.ormh.b);
        metallic = 0.96f;
        if (in_rough < 0.17f) {
            roughness = clamp(0.10f + s.ormh.g * 0.09f, 0.10f, 0.20f);
            micro_ao = mix(0.84f, 1.0f, s.ormh.b);
            N = apply_world_grad_normal(N, s.world_grad, 0.08f * dist_fade);
        } else {
            roughness = clamp(mix(0.20f, 0.32f, s.ormh.g) + (1.0f - s.ormh.b) * 0.14f, 0.18f, 0.42f);
            micro_ao = mix(0.68f, 1.0f, s.ormh.b);
            N = apply_world_grad_normal(N, s.world_grad, 0.35f * dist_fade);
        }
        return;
    }

    if (mat_id == 5u && (pbr_layer_mask & (1u << 3u)) != 0u) {
        // MAT_WROUGHT_IRON -> Layer 3 (scale 1.20, hammered forged dark iron micro-relief & patina)
        PbrTriSample s = sample_pbr_triplanar(3u, 1.20f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float rust_lum = dot(s.albedo, float3(0.2126f, 0.7152f, 0.0722f));
        float patina_mask = clamp((s.albedo.r - s.albedo.b) * 2.5f, 0.0f, 1.0f);
        albedo = max(albedo, float3(0.055f, 0.060f, 0.068f)) * mix(0.80f, 1.18f, clamp(rust_lum * 1.4f, 0.0f, 1.0f));
        albedo = mix(albedo, albedo * float3(1.20f, 0.88f, 0.66f) + float3(0.016f, 0.007f, 0.003f), patina_mask * 0.26f);
        metallic = clamp(max(metallic, 0.84f) * (1.0f - patina_mask * 0.20f), 0.64f, 0.92f);
        roughness = clamp(mix(0.24f, 0.56f, s.ormh.g * 0.75f + patina_mask * 0.25f), 0.24f, 0.58f);
        F0 = mix(float3(0.04f), albedo, metallic);
        micro_ao = mix(0.58f, 1.0f, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 1.65f * dist_fade);
        return;
    }

    if (mat_id == 6u && (pbr_layer_mask & (1u << 4u)) != 0u) {
        // MAT_FOLIAGE -> Layer 4 (leafy_grass, scale 1.35, rich organic botanical leaf clusters)
        PbrTriSample s = sample_pbr_triplanar(4u, 1.35f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float cluster = fbm3_3d(wp * 1.45f);
        float3 leaf_norm = clamp(s.albedo / 0.16f, float3(0.35f), float3(1.85f));
        albedo = albedo * mix(float3(1.0f), leaf_norm, 0.85f) * mix(0.76f, 1.26f, cluster);
        metallic = 0.0f;
        roughness = clamp(mix(0.50f, 0.86f, s.ormh.g), 0.50f, 0.86f);
        F0 = float3(0.035f);
        micro_ao = mix(0.48f, 1.0f, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 2.55f * dist_fade);
        return;
    }

    if (mat_id == 8u && (pbr_layer_mask & (1u << 5u)) != 0u) {
        // MAT_WOOD -> Layer 5 (weathered_brown_planks, scale 0.65, outdoor weathered cedar planks)
        PbrTriSample s = sample_pbr_triplanar(5u, 0.65f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float3 wood_tint = mix(float3(1.0f), clamp(albedo * 3.8f, float3(0.48f), float3(1.35f)), 0.45f);
        albedo = s.albedo * wood_tint;
        metallic = 0.0f;
        roughness = clamp(mix(0.42f, 0.86f, s.ormh.g), 0.42f, 0.86f);
        F0 = float3(0.04f);
        micro_ao = mix(0.48f, 1.0f, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 2.35f * dist_fade);
        return;
    }

    if (mat_id == 9u && (pbr_layer_mask & (1u << 6u)) != 0u) {
        // MAT_TERRACOTTA -> Layer 6 (painted_plaster_wall, scale 0.75, weathered mineral clay/plaster/basalt)
        PbrTriSample s = sample_pbr_triplanar(6u, 0.75f, wp, N, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, simple);
        float3 plaster_norm = clamp(s.albedo / 0.42f, float3(0.55f), float3(1.35f));
        albedo = albedo * plaster_norm;
        metallic = 0.0f;
        roughness = clamp(mix(0.50f, 0.90f, s.ormh.g), 0.48f, 0.90f);
        F0 = float3(0.04f);
        micro_ao = mix(0.58f, 1.0f, s.ormh.b);
        N = apply_world_grad_normal(N, s.world_grad, 1.55f * dist_fade);
        return;
    }

    if (kPipeMode != 4u) {
        eval_procedural_material(mat_id, wp, cam_dist, cloud_time, emissive, N, albedo, roughness, metallic, F0);
    }
}

// --- Fullscreen Quad / Sky Vertex Shaders ---
vertex SkyVsOut sky_vs(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVsOut o;
    o.position = float4(pos, 1.0f, 1.0f);
    o.ndc = float2(pos.x, -pos.y);
    return o;
}

vertex FsQuadOut fs_quad_vs(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    FsQuadOut o;
    o.position = float4(pos, 0.0f, 1.0f);
    o.uv = float2(pos.x * 0.5f + 0.5f, 0.5f - pos.y * 0.5f);
    return o;
}

// --- Pass 3 & Pass 4: Linear HDR Procedural Sky + 3D Raymarched Volumetric Cumulus Clouds + Moon + Stars ---
fragment MainFsOut sky_fs(
    SkyVsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    texture3d<float> sky_noise_3d [[texture(13)]],
    texture2d<float> sky_noise_2d [[texture(14)]],
    sampler sky_noise_samp [[sampler(4)]]
) {
    float4 p0 = ubo.inv_view_proj * float4(in.ndc, 0.0f, 1.0f);
    float4 p1 = ubo.inv_view_proj * float4(in.ndc, 0.9f, 1.0f);
    float w0 = (p0.w >= 0.0f) ? max(p0.w, 1e-5f) : min(p0.w, -1e-5f);
    float w1 = (p1.w >= 0.0f) ? max(p1.w, 1e-5f) : min(p1.w, -1e-5f);
    float3 V = safe_normalize(p1.xyz / w1 - p0.xyz / w0, float3(0.0f, 0.0f, -1.0f));

    float3 sun_dir = safe_normalize(ubo.atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
    float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0f);
    float3 sun_col = ubo.atmo_sun_col_size.rgb;
    float sun_cos = max(ubo.atmo_sun_col_size.w, 0.999925f);

    float3 moon_dir = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_dir);
    float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0f);
    float3 moon_col = ubo.atmo_moon_col_stars.rgb;
    float star_vis = clamp(ubo.atmo_moon_col_stars.w, 0.0f, 1.0f);

    float3 sky_zenith = ubo.atmo_sky_zenith_fog.rgb;
    float3 sky_horizon = ubo.atmo_sky_horiz_exp.rgb;
    float3 ground_col = ubo.atmo_gnd_amb_bloom.rgb;

    float cloud_cov = clamp(ubo.atmo_sky_params.y, 0.0f, 1.0f);
    float cloud_time = ubo.atmo_sky_params.z;

    // Physical Rayleigh + harmonized Golden Hour deep twilight indigo zenith & dark photographic Midnight sky
    uint pc_flags = as_type<uint>(ubo.eye_and_flags.w);
    bool is_cubemap_pass = (pc_flags & 32u) != 0u;
    float elev = max(V.y, 0.0f);
    float low_sun = clamp(1.0f - max(sun_dir.y, 0.0f) * 2.4f, 0.0f, 1.0f);
    float night_mode = smoothstep(0.25f, 0.02f, sun_int);
    float night_moon = night_mode * clamp(moon_int * 2.0f, 0.0f, 1.0f);
    float3 zenith_base = sky_zenith * mix(float3(1.0f), float3(0.46f, 0.54f, 0.88f), night_moon);
    float3 horiz_base = sky_horizon * mix(float3(1.0f), float3(0.50f, 0.58f, 0.86f), night_moon);
    float3 twilight_zenith = mix(
        zenith_base,
        float3(0.032f, 0.105f, 0.340f),
        low_sun * (1.0f - night_mode) * smoothstep(0.08f, 0.45f, elev) * 0.85f
    );
    // Harmonize anti-solar Golden Hour sky behind camera so the gazing orb matches the sunset naturally
    float gh_factor = low_sun * (1.0f - night_mode) * smoothstep(0.2f, 0.6f, sun_int);
    if (gh_factor > 0.01f) {
        float anti_solar = clamp(-dot(V, sun_dir) * 0.5f + 0.5f, 0.0f, 1.0f);
        float3 anti_tint = mix(float3(0.12f, 0.15f, 0.28f), horiz_base * 0.88f, 0.65f);
        twilight_zenith = mix(twilight_zenith, anti_tint, (is_cubemap_pass ? 0.68f : 0.22f) * gh_factor * anti_solar);
    }
    float horizon_curve = pow(1.0f - elev, mix(3.4f, 6.2f, low_sun));
    float3 sky = mix(twilight_zenith, horiz_base, horizon_curve);

    // Directional low-sun warm Rayleigh-Mie horizon band (crisp cerulean -> peach -> golden gradient, reduced milkiness)
    float2 v_xz = safe_normalize(float3(V.x, 0.0f, V.z), float3(-1.0f, 0.0f, 0.0f)).xz;
    float2 s_xz = safe_normalize(float3(sun_dir.x, 0.0f, sun_dir.z), float3(-1.0f, 0.0f, 0.0f)).xz;
    float az_align = pow(max(dot(v_xz, s_xz) * 0.5f + 0.5f, 0.0f), 2.8f);
    float3 sky_at_horizon = horiz_base;
    if (sun_int > 0.001f) {
        float horiz_band = pow(1.0f - elev, 12.5f);
        float3 warm_band_unit = sun_col * (low_sun * (0.16f + 0.84f * az_align) * clamp(sun_int * 0.42f, 0.0f, 1.15f)) * 0.36f;
        sky += warm_band_unit * horiz_band;
        sky_at_horizon += warm_band_unit;
    }

    if (V.y < 0.0f) {
        sky = mix(sky_at_horizon, ground_col, smoothstep(0.0f, -0.22f, V.y));
    }

    float3 celestial = float3(0.0f);
    float lunar_halo = 0.0f;
    float moon_disc_mask = 0.0f;
    float3 V_horiz = float3(v_xz.x, 0.0f, v_xz.y);

    // Crisp 35mm physical HDR solar disc + tight dramatic golden Mie corona (zero milky 5 deg circle)
    if (sun_int > 0.001f) {
        float sdot = dot(V, sun_dir);
        float sdot_pos = max(sdot, 0.0f);
        float above = smoothstep(-0.04f, 0.03f, V.y);
        float mie_hg = hg_phase(sdot, 0.88f) * 0.065f;
        float mie_corona = (sdot_pos > 0.98f ? pow(sdot_pos, 1200.0f) * 3.2f : 0.0f)
                         + (sdot_pos > 0.90f ? pow(sdot_pos, 160.0f) * 0.24f : 0.0f);
        float sun_disc = smoothstep(sun_cos - 0.000040f, sun_cos + 0.000018f, sdot);
        sky += sun_col * (mie_hg + mie_corona) * clamp(sun_int, 0.0f, 2.5f) * above;
        celestial += sun_col * (sun_disc * 20.0f * clamp(sun_int, 0.45f, 2.2f)) * above;

        float sdot_h = dot(V_horiz, sun_dir);
        float sdot_h_pos = max(sdot_h, 0.0f);
        float mie_h = hg_phase(sdot_h, 0.88f) * 0.065f
                    + (sdot_h_pos > 0.98f ? pow(sdot_h_pos, 1200.0f) * 3.2f : 0.0f)
                    + (sdot_h_pos > 0.90f ? pow(sdot_h_pos, 160.0f) * 0.24f : 0.0f);
        sky_at_horizon += sun_col * (mie_h * clamp(sun_int, 0.0f, 2.5f) * smoothstep(-0.04f, 0.03f, 0.0f));
    }

    // Realistic 35mm ~0.65 deg photographic HDR full moon + tight crisp silver atmospheric aureole
    if (moon_int > 0.01f) {
        float mdot = dot(V, moon_dir);
        float mdot_pos = max(mdot, 0.0f);
        float above_m = smoothstep(-0.03f, 0.03f, V.y);
        lunar_halo = ((mdot_pos > 0.97f ? pow(mdot_pos, 900.0f) * 0.16f : 0.0f)
                    + (mdot_pos > 0.99f ? pow(mdot_pos, 3800.0f) * 0.42f : 0.0f)) * moon_int;
        sky += moon_col * lunar_halo * above_m;

        float mdot_h = max(dot(V_horiz, moon_dir), 0.0f);
        float lhalo_h = ((mdot_h > 0.97f ? pow(mdot_h, 900.0f) * 0.16f : 0.0f)
                       + (mdot_h > 0.99f ? pow(mdot_h, 3800.0f) * 0.42f : 0.0f)) * moon_int;
        sky_at_horizon += moon_col * (lhalo_h * smoothstep(-0.03f, 0.03f, 0.0f));

        float moon_cos = 0.999935f;
        float disc = smoothstep(moon_cos - 0.000014f, moon_cos + 0.000010f, mdot);
        moon_disc_mask = disc;
        if (disc > 0.001f) {
            float3 ref_up = abs(moon_dir.y) < 0.95f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 m_right = normalize(cross(ref_up, moon_dir));
            float3 m_up = cross(moon_dir, m_right);
            float m_sin = sqrt(max(1.0f - moon_cos * moon_cos, 1e-6f));
            float2 m_uv = float2(dot(V, m_right), dot(V, m_up)) / m_sin;
            float r2 = dot(m_uv, m_uv);
            float limb = sqrt(max(1.0f - r2 * 0.84f, 0.18f));
            float mare_lg = fbm4(m_uv * 2.5f + float2(3.1f, 1.7f));
            float mare_sm = fbm3_2d(m_uv * 5.6f - float2(1.4f, 2.7f));
            float mare = mare_lg * 0.72f + mare_sm * 0.28f;
            float c_dist = worley2(m_uv * 6.4f + float2(1.4f, 2.9f));
            float crater_floor = 1.0f - smoothstep(0.14f, 0.34f, c_dist);
            float crater_rim = smoothstep(0.26f, 0.38f, c_dist) * (1.0f - smoothstep(0.38f, 0.50f, c_dist));
            // Subtle Tycho bright crater + rayed ejecta in southern highlands
            float2 tycho_v = m_uv - float2(-0.18f, -0.44f);
            float tycho_r = length(tycho_v);
            float tycho_ang = (tycho_r > 1e-5f) ? atan2(tycho_v.y, tycho_v.x) : 0.0f;
            float tycho_rays = pow(0.5f + 0.5f * cos(tycho_ang * 7.0f + sin(tycho_ang * 3.0f)), 3.0f) * exp(-tycho_r * 3.8f);
            float tycho_spot = exp(-tycho_r * tycho_r * 140.0f) * 0.18f + tycho_rays * 0.12f;
            float shade = limb * mix(0.76f, 1.08f, smoothstep(0.32f, 0.68f, mare)) *
                          (1.0f - crater_floor * 0.14f + crater_rim * 0.08f) + tycho_spot * limb;
            celestial += moon_col * (disc * shade * 5.6f * clamp(moon_int * 2.4f, 0.65f, 1.45f)) * above_m;
        }
    }

    // True 3D Raymarched Volumetric Cumulus Cloud Slab (spherical Earth R=6371km, slab 1800m..3800m, 32 steps, zero fp32 cancellation)
    float cloud_alpha = 0.0f;
    float3 cloud_col = float3(0.0f);
    if (cloud_cov > 0.01f && V.y > 0.008f) {
        const float R_earth = 6371000.0f;
        const float inv_2R  = 0.5f / R_earth;
        const float h_base  = 1800.0f;
        const float h_top   = 3800.0f;
        const float inv_h_span = 1.0f / (h_top - h_base);
        const float r_cam   = R_earth + 10.0f;

        float t_start = ray_sphere_dist(r_cam, V.y, R_earth + h_base);
        float t_end   = min(ray_sphere_dist(r_cam, V.y, R_earth + h_top), t_start + 12000.0f);
        bool simple = (pc_flags & 2u) != 0u;
        int kSteps = (simple || is_cubemap_pass) ? 12 : 20;
        float dt = (t_end - t_start) / float(kSteps);
        // Uncorrelated hash21 jitter eliminates IGN diagonal hatching stripes in Midnight clouds
        float jitter = hash21(in.position.xy + float2(17.3f, 31.7f));
        // Fewer steps leave more grain, so they are jittered less.
        if (simple) jitter = 0.25f + 0.5f * jitter;

        bool sun_dom = (sun_int >= moon_int);
        float3 dom_dir = sun_dom ? sun_dir : moon_dir;
        float3 dom_col = sun_dom ? sun_col : moon_col;
        float dom_int = max(sun_int, moon_int);
        float cos_th = dot(V, dom_dir);
        float phase = 0.72f * hg_phase(cos_th, 0.78f) + 0.28f * hg_phase(cos_th, -0.22f);
        float direct_mask = mix(1.0f, 0.08f + 0.92f * pow(max(cos_th, 0.0f), 2.8f), night_mode);
        float moon_ang = pow(max(cos_th * 0.5f + 0.5f, 0.0f), 3.0f);

        float3 amb_top_day = mix(sky_zenith * 1.45f + sky_horizon * 0.36f, horiz_base * 0.78f + sun_col * 0.36f, low_sun * 0.70f);
        float3 amb_bot_day = mix(sky_zenith * 0.44f + sky_horizon * 0.28f, float3(0.11f, 0.11f, 0.18f) + sun_col * float3(0.42f, 0.18f, 0.14f) * clamp(sun_int * 0.28f, 0.0f, 0.55f), low_sun) * 0.72f;

        float T = 1.0f;
        float3 L_scat = float3(0.0f);
        float avg_t = 0.0f;
        float w_t = 0.0f;
        const float l_dists[4] = { 85.0f, 230.0f, 510.0f, 1020.0f };
        const float l_ws[4]    = { 110.0f, 195.0f, 345.0f, 590.0f };

        float3 wind = float3(cloud_time * 42.0f, 0.0f, cloud_time * 16.0f);
        for (int s = 0; s < kSteps; s++) {
            float t_cur = t_start + (float(s) + jitter) * dt;
            float3 rel_pos = V * t_cur;
            float alt = 10.0f + rel_pos.y + (t_cur * t_cur) * inv_2R;
            float h_norm = clamp((alt - h_base) * inv_h_span, 0.0f, 1.0f);
            float weather_s = 0.0f;
            float d = eval_cloud_3d_tex(rel_pos, h_norm, cloud_cov, wind, !is_cubemap_pass,
                sky_noise_3d, sky_noise_2d, sky_noise_samp, weather_s);
            if (d > 0.002f) {
                // 4-step directional light march toward sun/moon (reuses primary-step weather envelope)
                float tau = 0.0f;
                for (int ls = 0; ls < 4; ls += simple ? 2 : 1) {
                    float3 l_rel = rel_pos + dom_dir * l_dists[ls];
                    float l_r2 = dot(l_rel, l_rel);
                    float l_alt = 10.0f + l_rel.y + l_r2 * inv_2R;
                    float l_h = clamp((l_alt - h_base) * inv_h_span, 0.0f, 1.0f);
                    if (l_h < 0.995f) {
                        tau += eval_cloud_light_tex(l_rel, l_h, cloud_cov, wind, weather_s, sky_noise_3d, sky_noise_samp)
                             * (l_ws[ls] + (simple ? l_ws[ls + 1] : 0.0f)) * 0.0036f;
                    }
                }
                // Beer-Powder multiple scattering + multi-scatter octave + dual-lobe HG + 1.45x silver lining
                float beer_powder = exp(-tau) * (1.0f - 0.72f * exp(-2.0f * tau));
                float multi_scat = 0.25f * exp(-tau * 0.28f);
                float light_e = beer_powder * (0.58f + 1.55f * min(phase, 2.8f)) + multi_scat * (0.52f + 0.48f * h_norm);
                float silver = pow(max(cos_th, 0.0f), 11.0f) * exp(-tau * 0.78f) * (1.25f * 1.45f);

                float3 day_amb = mix(amb_bot_day, amb_top_day, smoothstep(0.06f, 0.78f, h_norm));
                float3 night_amb = (twilight_zenith * 0.18f + ground_col * 0.06f) * (0.20f + 0.80f * moon_ang) * mix(0.45f, 1.0f, h_norm);
                float3 amb = mix(day_amb, night_amb, night_mode);
                float3 direct = dom_col * (dom_int * direct_mask * (light_e + silver));

                float sigma_t = d * 0.0046f;
                float step_T = exp(-sigma_t * dt);
                float3 S_int = (direct + amb) * (1.0f - step_T);
                L_scat += T * S_int;
                float w_step = T * (1.0f - step_T);
                avg_t += t_cur * w_step;
                w_t += w_step;
                T *= step_T;
                if (T < 0.012f) break;
            }
        }

        cloud_alpha = clamp(1.0f - T, 0.0f, 0.98f);
        if (cloud_alpha > 0.002f) {
            float dist_to_cloud = (w_t > 1e-5f) ? (avg_t / w_t) : t_start;
            float aerial = exp(-dist_to_cloud * 0.000045f);
            cloud_col = L_scat / max(cloud_alpha, 1e-4f);
            cloud_col = mix(mix(sky_at_horizon, twilight_zenith * 0.42f, night_mode), cloud_col, aerial);
            cloud_alpha *= smoothstep(0.008f, 0.062f, V.y);
        }
    }

    // 100% cloud-occluded stars (skip evaluation entirely when obscured by clouds or daytime)
    float cloud_clear = smoothstep(0.06f, 0.0f, cloud_alpha);
    float star_mask = cloud_clear * (1.0f - clamp(lunar_halo * 2.5f, 0.0f, 1.0f)) * (1.0f - moon_disc_mask);
    if (star_vis > 0.005f && star_mask > 0.001f && V.y > 0.01f) {
        sky += eval_stars(V, star_vis, cloud_time) * star_mask;
    }
    sky += celestial * (1.0f - cloud_alpha * 0.90f);
    sky = mix(sky, cloud_col, cloud_alpha);

    // Procedural distant Mediterranean sea (4-cascade sparkling waves) & seamless 360-deg coastal mountain ridges
    if (V.y < 0.058f) {
        float3 dom_dir = (sun_int >= moon_int) ? sun_dir : moon_dir;
        float3 dom_col = (sun_int >= moon_int) ? sun_col : moon_col;
        float dom_int = max(sun_int, moon_int);
        float3 horizon_haze = sky_at_horizon;

        // Multi-cascade sparkling Mediterranean ocean + sub-pixel HDR sun/moon glints + Rayleigh/Mie horizon haze
        if (V.y < 0.004f) {
            float sea_mask = 1.0f - smoothstep(-0.002f, 0.004f, V.y);
            float dep = max(-V.y, 0.001f);
            float z_sea = clamp(1.0f / (dep + 0.004f), 1.0f, 220.0f);
            float log_d = log2(1.0f + z_sea * 0.85f);
            float2 sea_p = v_xz * (1.8f + log_d * 2.8f);

            float grazing_t = smoothstep(0.075f, 0.002f, -V.y);
            float sea_rough = mix(0.045f, 0.38f, grazing_t);
            float detail_fade = 1.0f - grazing_t;
            float e_sea = mix(0.028f, 0.12f, grazing_t);
            float h0 = eval_ocean_wave_h_tex(sea_p, cloud_time, detail_fade, sky_noise_2d, sky_noise_samp);
            float hx = (eval_ocean_wave_h_tex(sea_p + float2(e_sea, 0.0f), cloud_time, detail_fade, sky_noise_2d, sky_noise_samp) - h0) / e_sea;
            float hz = (eval_ocean_wave_h_tex(sea_p + float2(0.0f, e_sea), cloud_time, detail_fade, sky_noise_2d, sky_noise_samp) - h0) / e_sea;

            float slope_damp = 0.29f * (1.0f - 0.70f * grazing_t);
            float3 sea_N = normalize(float3(-hx * slope_damp, 1.0f, -hz * slope_damp));
            // Fine capillary sparkle normal for thousands of crisp sub-pixel HDR sun/moon glints along reflection path
            float2 cap_p = (sea_p * 8.5f + float2(cloud_time * 0.56f, -cloud_time * 0.43f)) * 0.125f;
            float cap_x = (sky_noise_2d.sample(sky_noise_samp, cap_p + float2(0.02f, 0.0f), level(0.0f)).a
                         - sky_noise_2d.sample(sky_noise_samp, cap_p - float2(0.02f, 0.0f), level(0.0f)).a);
            float cap_z = (sky_noise_2d.sample(sky_noise_samp, cap_p + float2(0.0f, 0.02f), level(0.0f)).a
                         - sky_noise_2d.sample(sky_noise_samp, cap_p - float2(0.0f, 0.02f), level(0.0f)).a);
            float3 cap_N = normalize(sea_N + float3(-cap_x, 0.0f, -cap_z) * (0.28f * (1.0f - 0.52f * grazing_t)));

            float3 V_sea = safe_normalize(float3(V.x, min(V.y, -0.002f), V.z), float3(-1.0f, -0.02f, 0.0f));
            float3 sea_R = reflect(V_sea, sea_N);
            sea_R.y = abs(sea_R.y);
            float sea_ndv = max(dot(-V_sea, sea_N), 0.01f);
            float sf_t = clamp(1.0f - sea_ndv, 0.0f, 1.0f);
            float sf_t2 = sf_t * sf_t;
            float sea_F = 0.02f + 0.98f * (sf_t2 * sf_t2 * sf_t);

            // Desaturated dark photographic slate at Midnight; deep Mediterranean teal-navy by day
            float3 sea_deep = mix(float3(0.004f, 0.008f, 0.015f), float3(0.014f, 0.056f, 0.094f), clamp(sun_int * 0.45f, 0.0f, 1.0f));

            // Evaluate the exact same atmospheric sky + solar/lunar Mie scatter gradient along sea_R
            float sea_elev = clamp(sea_R.y, 0.0f, 1.0f);
            float3 sea_zenith = mix(
                zenith_base,
                min(zenith_base, float3(0.050f, 0.105f, 0.275f)),
                low_sun * (1.0f - night_mode) * smoothstep(0.12f, 0.62f, sea_elev) * 0.72f
            );
            float3 sea_sky = mix(sea_zenith, horiz_base, pow(1.0f - sea_elev, mix(3.4f, 4.6f, low_sun)));
            if (sun_int > 0.001f) {
                float2 sr_xz = safe_normalize(float3(sea_R.x, 0.0f, sea_R.z), V_horiz).xz;
                float sr_az = pow(max(dot(sr_xz, s_xz) * 0.5f + 0.5f, 0.0f), 2.8f);
                float sr_hband = pow(1.0f - sea_elev, 9.5f);
                sea_sky += sun_col * (sr_hband * low_sun * (0.20f + 0.90f * sr_az) * clamp(sun_int * 0.42f, 0.0f, 1.15f)) * 0.52f;
                float sr_sdot = dot(sea_R, sun_dir);
                float sr_sdot_pos = max(sr_sdot, 0.0f);
                float sr_mie = hg_phase(sr_sdot, 0.84f) * 0.16f + pow(sr_sdot_pos, 48.0f) * 0.58f;
                sea_sky += sun_col * (sr_mie * clamp(sun_int, 0.0f, 2.5f));
            }
            if (moon_int > 0.01f) {
                float sr_mdot = max(dot(sea_R, moon_dir), 0.0f);
                sea_sky += moon_col * (pow(sr_mdot, 220.0f) * 0.22f * moon_int);
            }
            if (night_mode > 0.01f) {
                float sea_sky_lum = dot(sea_sky, float3(0.2126f, 0.7152f, 0.0722f));
                sea_sky = mix(sea_sky, float3(sea_sky_lum) * float3(0.76f, 0.86f, 1.06f), night_mode * 0.52f);
            }
            sea_sky = mix(sea_sky, sky_at_horizon, sea_rough * 0.55f);
            float3 sea_col = mix(sea_deep, sea_sky, smoothstep(0.0f, 1.0f, sea_F) * mix(0.88f, 0.58f, night_mode));

            // Subtle wind-driven distant whitecap foam hints on steep daytime wave crests
            float sun_day_w = smoothstep(0.35f, 1.50f, sun_int);
            float crest_h = clamp(h0 * 0.72f + length(float2(hx, hz)) * 0.42f, 0.0f, 1.0f);
            float foam_mask = smoothstep(0.62f, 0.88f, crest_h) * sun_day_w * 0.18f * (1.0f - grazing_t * 0.55f);
            float3 foam_col = mix(float3(0.84f, 0.90f, 0.96f), sun_col * 1.05f, low_sun * 0.70f) * clamp(sun_int * 0.22f, 0.25f, 0.95f);
            sea_col = mix(sea_col, foam_col, foam_mask);

            float broad_rough = max(sea_rough, 0.34f);
            if (sun_int > 0.001f) {
                float3 H_s = safe_normalize(sun_dir - V_sea, float3(0.0f, 1.0f, 0.0f));
                float ndh_s = max(dot(sea_N, H_s), 0.0f);
                float ndh_cap = max(dot(cap_N, H_s), 0.0f);
                float sparkle_s = min(D_GGX(ndh_cap, 0.018f) * 0.022f, 8.5f) * smoothstep(0.003f, 0.045f, -V.y);
                float glint_s = (min(D_GGX(ndh_s, sea_rough) * 0.055f, 4.2f) + D_GGX(ndh_s, broad_rough) * 0.045f + sparkle_s) * sea_F;
                sea_col += sun_col * (glint_s * clamp(sun_int, 0.0f, 2.2f) * smoothstep(-0.02f, 0.04f, sun_dir.y));
            }
            float3 moon_shimmer_col = float3(0.0f);
            if (moon_int > 0.01f) {
                float3 H_m = safe_normalize(moon_dir - V_sea, float3(0.0f, 1.0f, 0.0f));
                float ndh_m = max(dot(sea_N, H_m), 0.0f);
                float ndh_cap = max(dot(cap_N, H_m), 0.0f);
                float sparkle_m = min(D_GGX(ndh_cap, 0.028f) * 0.012f, 3.8f) * smoothstep(0.0015f, 0.032f, -V.y);
                float glint_m = (min(D_GGX(ndh_m, max(sea_rough, 0.075f)) * 0.042f, 2.6f) + D_GGX(ndh_m, broad_rough) * 0.032f + sparkle_m) * sea_F;
                float3 silver_moon = mix(moon_col, float3(0.88f, 0.92f, 0.98f), 0.45f);
                moon_shimmer_col = silver_moon * (glint_m * moon_int * smoothstep(-0.02f, 0.04f, moon_dir.y));
                sea_col += moon_shimmer_col;
            }
            // Seamless exponential mist dissolution at the horizon (exp(-max(-V.y,0)*62.0), zero ruler seam!)
            float dist_haze = pow(smoothstep(-0.12f, 0.0f, V.y), 1.65f) * 0.36f;
            float horiz_mist = exp(-max(-V.y, 0.0f) * 62.0f);
            float mist_w = clamp(max(horiz_mist, dist_haze), 0.0f, 1.0f);
            sea_col = mix(sea_col, sky_at_horizon, mist_w);
            // Preserve Midnight silver moonlight shimmer gracefully all the way to the distant sea horizon
            if (moon_int > 0.01f) {
                sea_col += moon_shimmer_col * (mist_w * 0.48f * smoothstep(0.0005f, 0.012f, -V.y));
            }
            sky = mix(sky, sea_col, sea_mask);
        }

        // Seamless 360-deg coastal mountain ridges (skip entirely below horizon where above_sea == 0)
        if (V.y > -0.003f) {
            float bay_dip = 1.0f - 0.58f * exp(-pow(v_xz.y * 2.8f, 2.0f)) * smoothstep(-0.2f, -0.85f, v_xz.x);
            float n_far = sky_noise_2d.sample(sky_noise_samp, (v_xz * 3.1f + float2(2.3f, 1.1f)) * 0.125f, level(0.0f)).r;
            float h_far = (0.004f + 0.042f * pow(n_far, 1.25f)) * mix(0.45f, 1.0f, bay_dip);
            float m_far = 1.0f - smoothstep(h_far - 0.0016f, h_far + 0.0014f, V.y);
            if (m_far > 0.001f) {
                float n_far2 = sky_noise_2d.sample(sky_noise_samp, (v_xz * 3.1f + float2(2.38f, 1.14f)) * 0.125f, level(0.0f)).r;
                float ridge_slope = clamp((n_far2 - n_far) * 6.0f, -1.0f, 1.0f);
                float3 far_base = mix(ground_col * 0.65f, float3(0.055f, 0.075f, 0.125f) * max(ubo.atmo_sky_params.w, 0.2f), 0.55f);
                far_base += dom_col * (max(ridge_slope * dot(v_xz, s_xz), 0.0f) * dom_int * 0.08f);
                float3 far_col = mix(far_base, horizon_haze, 0.74f);
                float above_sea = smoothstep(-0.003f, 0.002f, V.y);
                sky = mix(sky, far_col, m_far * above_sea);
            }

            float n_near = sky_noise_2d.sample(sky_noise_samp, (v_xz * 5.4f + float2(-4.1f, 3.7f)) * 0.125f, level(0.0f)).r;
            float h_near = (-0.004f + 0.028f * pow(n_near, 1.45f)) * mix(0.32f, 1.0f, bay_dip);
            float m_near = 1.0f - smoothstep(h_near - 0.0014f, h_near + 0.0012f, V.y);
            if (m_near > 0.001f) {
                float crest = smoothstep(h_near - 0.005f, h_near, V.y);
                float3 near_base = mix(ground_col * 0.55f, float3(0.050f, 0.064f, 0.072f) * max(ubo.atmo_sky_params.w, 0.18f), 0.5f);
                near_base += dom_col * (crest * dom_int * 0.09f * (0.35f + 0.65f * az_align));
                float3 near_col = mix(near_base, horizon_haze, 0.52f);
                float above_sea = smoothstep(-0.003f, 0.001f, V.y);
                sky = mix(sky, near_col, m_near * above_sea);
            }
        }
        (void)dom_dir;
    }

    // Seamless localized lantern air-scattering halos against night sky (skip when no point lights or inside cubemap)
    if (!is_cubemap_pass && (pc_flags & 64u) != 0u) {
        sky += eval_point_air_scatter(ubo.eye_and_flags.xyz, V, 100.0f, ubo, sun_int);
    }

    MainFsOut out_s;
    out_s.hdr = float4(max(sky, float3(0.0f)), 1.0f);
    out_s.nr  = float4(0.0f, 0.0f, 1.0f, 0.0f);
    return out_s;
}

// --- Pass 1: Directional Shadow Vertex Shader ---
vertex float4 shadow_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device VertexIn *verts [[buffer(0)]],
    const device InstanceIn *insts [[buffer(1)]],
    constant FrameUbo &ubo [[buffer(2)]]
) {
    VertexIn v = verts[vid];
    InstanceIn ins = insts[iid];
    uint shape = ins.shape & 0xFFu;
    float3 sc = float3(ins.scale);
    float3 p = float3(v.pos);
    float3 local_pos;
    if (shape == 2u) {
        float sgn = p.y >= 0.0f ? 1.0f : -1.0f;
        local_pos = float3(p.x * sc.x, (p.y - sgn) * sc.x + sgn * sc.y, p.z * sc.x);
    } else {
        local_pos = p * sc;
    }
    float3 wp = float3(ins.pos) + quat_rotate(ins.quat, local_pos);
    float4 clip = ubo.light_vp * float4(wp, 1.0f);
    clip.y = -clip.y;
    return clip;
}

// --- Pass 2: Point-Light Cube Shadow Atlas Vertex Shader ---
vertex float4 pt_shadow_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device VertexIn *verts [[buffer(0)]],
    const device InstanceIn *insts [[buffer(1)]],
    constant PointShadowUbo &pt [[buffer(2)]]
) {
    InstanceIn ins = insts[iid];
    uint mat_id = (ins.shape >> 12u) & 0xFu;
    if (mat_id == 7u || length(float3(ins.pos) - pt.light_pos_skip.xyz) < pt.light_pos_skip.w) {
        return float4(2.0f, 2.0f, 2.0f, 1.0f);
    }
    VertexIn v = verts[vid];
    uint shape = ins.shape & 0xFFu;
    float3 sc = float3(ins.scale);
    float3 p = float3(v.pos);
    float3 local_pos;
    if (shape == 2u) {
        float sgn = p.y >= 0.0f ? 1.0f : -1.0f;
        local_pos = float3(p.x * sc.x, (p.y - sgn) * sc.x + sgn * sc.y, p.z * sc.x);
    } else {
        local_pos = p * sc;
    }
    float3 wp = float3(ins.pos) + quat_rotate(ins.quat, local_pos);
    // Keep the lantern's 4 vertical corner struts & pyramidal roof cap intact so they cast crisp radial & roof shadows,
    // while pulling the wide bottom saucer (0.13m..0.38m below bulb) inward to 0.028m so it never casts an artificial
    // pitch-black UFO disc on the flagstones around the plinths.
    float3 d_l = wp - pt.light_pos_skip.xyz;
    float r_xz = length(d_l.xz);
    if (d_l.y < -0.13f && d_l.y > -0.38f && r_xz > 0.028f && r_xz < 0.38f) {
        wp.xz = pt.light_pos_skip.xz + d_l.xz * (0.028f / r_xz);
    }
    return pt.face_vp * float4(wp, 1.0f);
}

// --- Pass 3: Cubemap GGX Specular Prefilter & Cosine Diffuse Irradiance ---
inline float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f;
}

inline float2 hammersley(uint i, uint N) {
    return float2(float(i) / float(N), radical_inverse_vdc(i));
}

inline float3 cube_face_dir(uint face, float2 uv) {
    float2 st = uv * 2.0f - 1.0f;
    if (face == 0u) return normalize(float3( 1.0f, -st.y, -st.x));
    if (face == 1u) return normalize(float3(-1.0f, -st.y,  st.x));
    if (face == 2u) return normalize(float3( st.x,  1.0f,  st.y));
    if (face == 3u) return normalize(float3( st.x, -1.0f, -st.y));
    if (face == 4u) return normalize(float3( st.x, -st.y,  1.0f));
    return normalize(float3(-st.x, -st.y, -1.0f));
}

fragment float4 prefilter_fs(
    FsQuadOut in [[stage_in]],
    constant PrefilterUbo &pf [[buffer(0)]],
    texturecube<float> env_raw [[texture(0)]],
    sampler cube_samp [[sampler(0)]]
) {
    float3 N = cube_face_dir(pf.face, in.uv);
    float3 up = abs(N.y) < 0.999f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 tangent = normalize(cross(up, N));
    float3 bitangent = cross(N, tangent);

    // Mip 4 (roughness >= 0.95): smooth cosine-weighted diffuse courtyard irradiance GI
    if (pf.roughness >= 0.95f) {
        const uint kSamples = 32u;
        float3 irr = float3(0.0f);
        for (uint i = 0u; i < kSamples; i++) {
            float2 xi = hammersley(i, kSamples);
            float phi = 2.0f * kPi * xi.x;
            float cos_th = sqrt(1.0f - xi.y);
            float sin_th = sqrt(xi.y);
            float3 H_tan = float3(cos(phi) * sin_th, sin(phi) * sin_th, cos_th);
            float3 L = normalize(tangent * H_tan.x + bitangent * H_tan.y + N * H_tan.z);
            float3 s = min(env_raw.sample(cube_samp, L, level(2.5f)).rgb, float3(18.0f));
            irr += s;
        }
        return float4(irr / float(kSamples), 1.0f);
    }

    // Mips 1..3: 32-sample GGX filtered importance sampling
    const uint kSamples = 32u;
    float a = pf.roughness * pf.roughness;
    float a2 = a * a;
    float3 prefiltered = float3(0.0f);
    float total_w = 0.0f;
    float sa_texel = 4.0f * kPi / (6.0f * 128.0f * 128.0f);

    for (uint i = 0u; i < kSamples; i++) {
        float2 xi = hammersley(i, kSamples);
        float phi = 2.0f * kPi * xi.x;
        float cos_th = sqrt((1.0f - xi.y) / max(1.0f + (a2 - 1.0f) * xi.y, 1e-5f));
        float sin_th = sqrt(max(1.0f - cos_th * cos_th, 0.0f));
        float3 H_tan = float3(cos(phi) * sin_th, sin(phi) * sin_th, cos_th);
        float3 H = normalize(tangent * H_tan.x + bitangent * H_tan.y + N * H_tan.z);
        float3 L = normalize(2.0f * dot(N, H) * H - N);
        float NdotL = max(dot(N, L), 0.0f);
        if (NdotL > 0.0f) {
            float NdotH = max(dot(N, H), 0.0f);
            float D = D_GGX(NdotH, pf.roughness);
            float pdf = max(D * NdotH / (4.0f * max(NdotH, 1e-4f)), 1e-4f);
            float sa_sample = 1.0f / (float(kSamples) * pdf);
            float mip_lod = clamp(0.5f * log2(max(sa_sample / sa_texel, 1.0f)), 0.0f, 4.0f);
            float3 s = min(env_raw.sample(cube_samp, L, level(mip_lod)).rgb, float3(24.0f));
            prefiltered += s * NdotL;
            total_w += NdotL;
        }
    }
    return float4(prefiltered / max(total_w, 1e-4f), 1.0f);
}

// --- Pass 3 & Pass 4: Main Geometry Vertex & HDR Fragment Shaders ---
vertex VsOut main_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device VertexIn *verts [[buffer(0)]],
    const device InstanceIn *insts [[buffer(1)]],
    constant FrameUbo &ubo [[buffer(2)]]
) {
    VsOut o = {};
    InstanceIn ins = insts[iid];
    uint pc_flags = as_type<uint>(ubo.eye_and_flags.w);

    // During Pass 3 cubemap capture, skip orb, gold collar & central pedestal (< 1.45m from probe (0, 2.25, 0))
    // so the -Y cubemap face reflects the real sunlit turquoise fountain basin water instead of a shadowed pedestal cap!
    if ((pc_flags & 32u) != 0u && length(float3(ins.pos) - ubo.eye_and_flags.xyz) < 1.45f) {
        o.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
        return o;
    }

    VertexIn v = verts[vid];
    uint shape = ins.shape & 0xFFu;
    float3 sc = float3(ins.scale);
    float3 p = float3(v.pos);
    float3 n = float3(v.normal);
    float3 local_pos;
    if (shape == 2u) {
        float sgn = p.y >= 0.0f ? 1.0f : -1.0f;
        local_pos = float3(p.x * sc.x, (p.y - sgn) * sc.x + sgn * sc.y, p.z * sc.x);
    } else {
        local_pos = p * sc;
    }
    float3 wp = float3(ins.pos) + quat_rotate(ins.quat, local_pos);
    float3 inv_sc = (shape == 2u) ? float3(1.0f) : (1.0f / max(sc, float3(1e-4f)));
    float3 wn = normalize(quat_rotate(ins.quat, normalize(n * inv_sc)));

    uint rgba = ins.color_rgba;
    float3 srgb = float3(float((rgba >> 24u) & 0xFFu), float((rgba >> 16u) & 0xFFu), float((rgba >> 8u) & 0xFFu)) / 255.0f;
    float alpha = float(rgba & 0xFFu) / 255.0f;

    o.world_pos = wp;
    o.world_normal = wn;
    o.base_color = float4(srgb_to_linear(srgb), alpha);
    float uv_sc = ins.material.w > 0.0f ? ins.material.w : 1.0f;
    if (ins.uv_rect.z > 0.0f && ins.uv_rect.w > 0.0f) {
        o.uv = ins.uv_rect.xy + float2(v.uv) * ins.uv_rect.zw;
    } else {
        o.uv = float2(v.uv) * uv_sc;
    }
    o.mat = ins.material;
    o.flags = (pc_flags & 0xFFu) | (ins.shape & 0xFFFFFF00u);
    o.light_clip = ubo.light_vp * float4(wp + wn * 0.014f, 1.0f);

    float4 clip = ubo.view_proj * float4(wp, 1.0f);
    clip.y = -clip.y;
    o.position = clip;
    return o;
}

fragment MainFsOut main_fs(
    VsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> shadow_map [[texture(0)]],
    texture2d<float> albedo_tex [[texture(1)]],
    depth2d<float> pt_shadow_atlas [[texture(2)]],
    texturecube<float> env_cube [[texture(3)]],
    texture2d_array<float> pbr_albedo_arr [[texture(4)]],
    texture2d_array<float> pbr_ormh_arr [[texture(5)]],
    sampler shadow_samp [[sampler(0)]],
    sampler linear_samp [[sampler(1)]],
    sampler cube_samp [[sampler(2)]],
    sampler pbr_samp [[sampler(3)]]
) {
    float4 tex_sample = albedo_tex.sample(linear_samp, in.uv);
    float3 albedo = in.base_color.rgb * tex_sample.rgb;
    float alpha = in.base_color.a * tex_sample.a;
    bool is_alpha = (in.flags & 0x400u) != 0u;
    bool is_unlit = (kPipeMode == 2u) ? true : ((kPipeMode == 1u || kPipeMode == 3u || kPipeMode == 4u) ? false : ((in.flags & 0x800u) != 0u));
    bool shadow_is_moon = (in.flags & 16u) != 0u;
    bool is_cubemap_pass = (in.flags & 32u) != 0u;
    bool has_pt_shadows = (in.flags & 64u) != 0u;
    uint mat_id = (kPipeMode == 1u) ? 0u : ((in.flags >> 12u) & 0xFu);
    bool is_water_mat = (kPipeMode == 0u) && (mat_id == 3u);
    uint pbr_layer_mask = as_type<uint>(ubo.screen_params.w);

    // Mist, raindrops and sparks thin out in front of the lens, where they would cover the view.
    if (is_alpha && is_unlit) alpha *= smoothstep(2.0f, 9.0f, distance(ubo.eye_and_flags.xyz, in.world_pos));
    // Not `discard_fragment()`: its mere presence stops the GPU from skipping hidden solid surfaces.
    if (is_alpha && alpha <= 0.001f) return MainFsOut { float4(0.0f), float4(0.0f) };

    float emissive = max(in.mat.z, 0.0f);
    bool sky_on = ubo.atmo_sky_params.x > 0.5f;
    float ambient_scale = max(ubo.atmo_sky_params.w, 0.0f);
    float cloud_time = ubo.atmo_sky_params.z;

    float3 out_N = normalize(in.world_normal);
    float3 geom_N = out_N;
    float out_rough = 1.0f;
    float out_refl = 0.0f;

    float3 hdr_out;
    if (is_unlit) {
        if (mat_id == 7u && emissive > 0.001f) {
            float3 N = out_N;
            float3 V = safe_normalize(ubo.eye_and_flags.xyz - in.world_pos, float3(0.0f, 0.0f, 1.0f));
            float NdotV = max(dot(N, V), 0.0f);
            float core = pow(NdotV, 2.2f);
            float3 core_col = mix(albedo * 0.85f, float3(1.0f, 0.92f, 0.72f), core);
            hdr_out = core_col * (emissive * (1.2f + 4.8f * core));
        } else if (emissive > 0.001f) {
            hdr_out = albedo + albedo * emissive * 2.5f;
        } else {
            hdr_out = albedo;
        }
    } else {
        float3 N = out_N;
        float3 to_eye = ubo.eye_and_flags.xyz - in.world_pos;
        float cam_dist = length(to_eye);
        float3 V = to_eye / max(cam_dist, 1e-4f);

        bool is_floor = (in.flags & 0x100u) != 0u;
        if (is_floor && mat_id == 0u && N.y > 0.5f) {
            float2 fw = max(fwidth(in.world_pos.xz), float2(1e-4f));
            float2 g1 = abs(fract(in.world_pos.xz - 0.5f) - 0.5f) / fw;
            float line1 = 1.0f - min(min(g1.x, g1.y), 1.0f);
            float2 fw5 = max(fwidth(in.world_pos.xz * 0.2f), float2(1e-4f));
            float2 g5 = abs(fract(in.world_pos.xz * 0.2f - 0.5f) - 0.5f) / fw5;
            float line5 = 1.0f - min(min(g5.x, g5.y), 1.0f);
            float fade = smoothstep(30.0f, 4.0f, length(in.world_pos.xz));
            albedo = mix(albedo, albedo * 1.35f + float3(0.012f), line1 * 0.30f * fade);
            albedo = mix(albedo, albedo * 1.65f + float3(0.025f), line5 * 0.50f * fade);
        }

        float roughness = clamp(in.mat.x > 0.0f ? in.mat.x : (is_floor ? 0.85f : 0.42f), 0.025f, 1.0f);
        float metallic = clamp(in.mat.y, 0.0f, 1.0f);
        float3 F0 = mix(float3(0.04f), albedo, metallic);
        float micro_ao = 1.0f;

        // Scanned photogrammetry PBR arrays (with procedural fallback when untextured)
        if (mat_id != 0u) {
            eval_pbr_material(
                mat_id, in.world_pos, cam_dist, cloud_time, emissive,
                pbr_layer_mask, pbr_albedo_arr, pbr_ormh_arr, pbr_samp, (in.flags & 2u) != 0u,
                N, albedo, roughness, metallic, F0, micro_ao
            );
        }

        out_N = N;
        out_rough = roughness;
        if (is_water_mat) {
            out_refl = 0.85f; // Water: strong Fresnel SSR for Roman arches, columns & sky
        } else if (metallic >= 0.20f) {
            out_refl = 0.60f + 0.40f * metallic; // Metallic SSR (gazing orb = 1.0, gold = 0.988)
        } else if (roughness < 0.12f) {
            out_refl = 0.42f; // Wet stone meniscus, puddles, clear glass: dielectric glossy SSR
        } else {
            out_refl = 0.0f;
        }

        float NdotV = max(dot(N, V), 1e-4f);
        float3 R = reflect(-V, N);

        float3 lit = float3(0.0f);
        float3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
        float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0f);
        float3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
        float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0f);

        if (is_water_mat) {
            // MAT_WATER: True Physical Translucent Deep Fountain Water + Layer 7 Mosaic + Chromatic Caustics
            float3 T = refract(-V, N, 1.0f / 1.333f);
            if (length(T) < 1e-4f) T = float3(0.0f, -1.0f, 0.0f);
            float water_depth = 0.48f / max(-T.y, 0.15f);
            float3 floor_wp = in.world_pos + T * water_depth;
            float3 floor_N = float3(0.0f, 1.0f, 0.0f);
            float edge_dist = max(abs(floor_wp.x), abs(floor_wp.z));
            float border_band = smoothstep(1.62f, 1.66f, edge_dist) * (1.0f - smoothstep(1.94f, 1.98f, edge_dist));

            float3 mosaic_col;
            if ((pbr_layer_mask & (1u << 7u)) != 0u) {
                // Layer 7 scanned tumbled antique stone mosaic tiles (scale 0.65)
                float2 m_uv = floor_wp.xz * 0.65f;
                float3 m_alb = pbr_albedo_arr.sample(pbr_samp, m_uv, 7u).rgb;
                float3 m_ormh = pbr_ormh_arr.sample(pbr_samp, m_uv, 7u).rgb;
                float3 tile_norm = clamp(m_alb / 0.18f, float3(0.22f), float3(1.65f));
                mosaic_col = float3(0.46f, 0.43f, 0.36f) * tile_norm * mix(0.60f, 1.0f, m_ormh.b);
                mosaic_col = mix(mosaic_col, float3(0.12f, 0.30f, 0.33f) * tile_norm, border_band * 0.65f);
            } else {
                // Procedural fallback 0.42m warm muted travertine-teal mosaic pool floor
                float2 tile_uv = floor_wp.xz / 0.42f;
                float2 tile_id = floor(tile_uv);
                float2 tile_f = fract(tile_uv);
                float tile_edge = min(min(tile_f.x, 1.0f - tile_f.x), min(tile_f.y, 1.0f - tile_f.y)) * 0.42f;
                float tile_grout = 1.0f - smoothstep(0.006f, 0.016f, tile_edge);
                float trnd = hash21(tile_id + float2(7.3f, 13.1f));
                float tvein = fbm3_2d(floor_wp.xz * 3.2f + float2(trnd * 4.0f, trnd * 2.5f));
                mosaic_col = mix(float3(0.39f, 0.37f, 0.31f), float3(0.55f, 0.51f, 0.43f), trnd);
                mosaic_col *= mix(0.86f, 1.08f, tvein);
                mosaic_col = mix(mosaic_col, float3(0.12f, 0.28f, 0.31f) * mix(0.85f, 1.15f, trnd), border_band * 0.65f);
                mosaic_col = mix(mosaic_col, mosaic_col * float3(0.40f, 0.38f, 0.36f), tile_grout);
            }
            float ped_ao = is_cubemap_pass ? 1.0f : smoothstep(0.52f, 0.96f, length(floor_wp.xz));
            float wall_ao = 1.0f - smoothstep(1.62f, 2.08f, edge_dist) * 0.40f;
            mosaic_col *= mix(0.60f, 1.0f, ped_ao) * wall_ao;

            // RGB Chromatic-Dispersion underwater caustics projected along live light direction (evaluated lazily when lit)
            float3 dom_L = sky_on ? ((sun_int >= moon_int) ? sun_L : moon_L)
                                  : safe_normalize(ubo.light_dir_amb.xyz, float3(0.46f, 0.82f, 0.34f));
            float2 caust_proj = floor_wp.xz - dom_L.xz * (0.48f / max(dom_L.y, 0.25f));
            float2 slope_dir = safe_normalize(float3(N.x, 0.0f, N.z), float3(1.0f, 0.0f, 0.0f)).xz;
            float2 disp_off = slope_dir * (0.018f * (0.40f + 12.0f * length(N.xz)));
            float3 caust_rgb = float3(0.0f);
            bool caust_ready = false;

            // Refracted directional shadow sampled just above water surface (zero basin step self-acne)
            float3 floor_sh_wp = float3(floor_wp.x, in.world_pos.y + 0.02f, floor_wp.z);
            float4 floor_lc = ubo.light_vp * float4(floor_sh_wp, 1.0f);
            float3 floor_irr = float3(0.0f);
            float3 water_spec = float3(0.0f);
            float3 water_refl = float3(0.0f);

            if (sky_on) {
                if (sun_int > 0.001f) {
                    float f_sun_ndl = max(sun_L.y, 0.0f);
                    float f_sun_sh = shadow_is_moon ? 1.0f : sample_shadow_pcss(floor_lc, f_sun_ndl, in.flags, in.position.xy, shadow_map, shadow_samp);
                    float f_sun_sh_eff = is_cubemap_pass ? max(f_sun_sh, 0.65f) : f_sun_sh;
                    float s_sun_sh = shadow_is_moon ? 1.0f : sample_shadow_pcss(in.light_clip, max(dot(N, sun_L), 0.0f), in.flags, in.position.xy, shadow_map, shadow_samp);
                    float3 sun_rad = ubo.atmo_sun_col_size.rgb * sun_int;
                    float3 caust_vis = float3(0.0f);
                    if (f_sun_sh_eff > 0.45f) {
                        if (!caust_ready) {
                            caust_rgb = float3(
                                eval_water_caustics(caust_proj + disp_off, cloud_time),
                                eval_water_caustics(caust_proj, cloud_time),
                                eval_water_caustics(caust_proj - disp_off, cloud_time)
                            );
                            caust_ready = true;
                        }
                        caust_vis = caust_rgb * smoothstep(0.45f, 0.90f, f_sun_sh_eff);
                    }
                    floor_irr += sun_rad * (f_sun_ndl * f_sun_sh_eff) * (float3(1.0f) + caust_vis * 1.15f);
                    float3 sun_spec = eval_pbr_light(N, V, sun_L, sun_rad, float3(0.0f), 0.055f, 0.0f, float3(0.02f)) * s_sun_sh;
                    water_spec += min(sun_spec, float3(4.5f));
                    // Crisp Noon micro-wave sun-glint sparkles (disabled in Golden Hour when sun_L.y < 0.25)
                    if (sun_int > 1.0f && sun_L.y >= 0.25f) {
                        float2 g_p = in.world_pos.xz;
                        float w1 = sin(dot(g_p, float2(24.0f, 15.0f)) + cloud_time * 4.2f);
                        float w2 = cos(dot(g_p, float2(-19.0f, 29.0f)) - cloud_time * 3.8f);
                        float w3 = sin(dot(g_p, float2(37.0f, -23.0f)) + cloud_time * 5.1f);
                        float crest = smoothstep(0.15f, 0.85f, (w1 * 0.40f + w2 * 0.35f + w3 * 0.25f) * 0.5f + 0.5f);
                        float2 micro_tilt = float2(
                            w1 * 0.065f - w2 * 0.055f + w3 * 0.045f,
                            w2 * 0.065f + w3 * 0.050f - w1 * 0.040f
                        );
                        float3 N_glint = normalize(float3(N.x + micro_tilt.x, N.y, N.z + micro_tilt.y));
                        float3 glint = eval_pbr_light(N_glint, V, sun_L, sun_rad, float3(0.0f), 0.055f, 0.0f, float3(0.032f));
                        water_spec += min(glint * (0.40f + 0.85f * crest), float3(4.5f)) * s_sun_sh;
                    }
                }
                if (moon_int > 0.001f) {
                    float f_moon_ndl = max(moon_L.y, 0.0f);
                    float f_moon_sh = shadow_is_moon ? sample_shadow_pcss(floor_lc, f_moon_ndl, in.flags, in.position.xy, shadow_map, shadow_samp) : 1.0f;
                    float s_moon_sh = shadow_is_moon ? sample_shadow_pcss(in.light_clip, max(dot(N, moon_L), 0.0f), in.flags, in.position.xy, shadow_map, shadow_samp) : 1.0f;
                    float3 moon_rad = ubo.atmo_moon_col_stars.rgb * moon_int;
                    float3 m_caust = float3(0.0f);
                    if (f_moon_sh > 0.45f) {
                        if (!caust_ready) {
                            caust_rgb = float3(
                                eval_water_caustics(caust_proj + disp_off, cloud_time),
                                eval_water_caustics(caust_proj, cloud_time),
                                eval_water_caustics(caust_proj - disp_off, cloud_time)
                            );
                            caust_ready = true;
                        }
                        m_caust = caust_rgb * (0.08f * smoothstep(0.45f, 0.90f, f_moon_sh));
                    }
                    floor_irr += moon_rad * (f_moon_ndl * f_moon_sh) * (float3(1.0f) + m_caust);
                    water_spec += min(eval_pbr_light(N, V, moon_L, moon_rad, float3(0.0f), 0.055f, 0.0f, float3(0.02f)) * s_moon_sh, float3(4.5f));
                }
                if (!is_cubemap_pass) {
                    // Live local courtyard cubemap reflection clamped <= 5.0 to prevent left/right blowout
                    float3 R_corr = box_project_dir(in.world_pos, R);
                    water_refl = min(env_cube.sample(cube_samp, R_corr, level(0.55f)).rgb, float3(5.0f));
                    float3 diff_env = min(env_cube.sample(cube_samp, floor_N, level(4.0f)).rgb, float3(8.0f));
                    floor_irr += diff_env * (0.76f * ambient_scale);
                } else {
                    water_refl = min(eval_sky_reflection(ubo, R, 0.025f, sun_L, sun_int, moon_L, moon_int), float3(5.0f));
                    floor_irr += mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, 0.35f) * (0.95f * ambient_scale);
                }
            } else {
                float3 key_L = safe_normalize(ubo.light_dir_amb.xyz, float3(0.46f, 0.82f, 0.34f));
                float f_key_sh = sample_shadow_pcss(floor_lc, max(key_L.y, 0.0f), in.flags, in.position.xy, shadow_map, shadow_samp);
                float s_key_sh = sample_shadow_pcss(in.light_clip, max(dot(N, key_L), 0.0f), in.flags, in.position.xy, shadow_map, shadow_samp);
                float3 key_rad = float3(1.0f, 0.97f, 0.93f) * 2.65f;
                if (!caust_ready) {
                    caust_rgb = float3(
                        eval_water_caustics(caust_proj + disp_off, cloud_time),
                        eval_water_caustics(caust_proj, cloud_time),
                        eval_water_caustics(caust_proj - disp_off, cloud_time)
                    );
                    caust_ready = true;
                }
                floor_irr += key_rad * (max(key_L.y, 0.0f) * mix(0.08f, 1.0f, f_key_sh)) * (float3(1.0f) + caust_rgb * 1.10f);
                floor_irr += float3(0.22f, 0.29f, 0.42f) * (ubo.light_dir_amb.w * ambient_scale);
                water_spec += min(eval_pbr_light(N, V, key_L, key_rad, float3(0.0f), 0.055f, 0.0f, float3(0.02f)) * s_key_sh, float3(4.5f));
                water_refl = min(mix(float3(0.05f, 0.06f, 0.09f), float3(0.32f, 0.42f, 0.60f), clamp(R.y * 0.5f + 0.5f, 0.0f, 1.0f)) * ubo.light_dir_amb.w, float3(5.0f));
            }

            // Active point lights: 12-tap 384x384 point shadow sampled above water surface (+0.05m)
            float3 pt_floor_wp = float3(floor_wp.x, in.world_pos.y + 0.05f, floor_wp.z);
            for (int i = 0; i < 4; i++) {
                float4 pr = ubo.point_pos_radius[i];
                float4 ci = ubo.point_col_int[i];
                if (pr.w > 0.2f && ci.w > 0.05f) {
                    float3 to_l = pr.xyz - in.world_pos;
                    float dist2 = dot(to_l, to_l);
                    if (dist2 < pr.w * pr.w) {
                        float dist = sqrt(dist2);
                        float3 pL = to_l / max(dist, 1e-4f);
                        float atten = 1.0f / (dist2 + 0.28f);
                        float r_ratio = clamp(dist / pr.w, 0.0f, 1.0f);
                        float r2 = r_ratio * r_ratio;
                        float win = max(1.0f - r2 * r2, 0.0f);
                        atten *= win * win;
                        float pt_sh = has_pt_shadows
                            ? sample_point_shadow_pcf12(i, pr.xyz, pr.w, pt_floor_wp, floor_N, in.position.xy, pt_shadow_atlas, shadow_samp, (in.flags & 2u) != 0u)
                            : 1.0f;
                        float3 p_rad = ci.rgb * (ci.w * atten * 4.4f);
                        float3 p_caust = float3(0.0f);
                        if (pt_sh > 0.45f) {
                            if (!caust_ready) {
                                caust_rgb = float3(
                                    eval_water_caustics(caust_proj + disp_off, cloud_time),
                                    eval_water_caustics(caust_proj, cloud_time),
                                    eval_water_caustics(caust_proj - disp_off, cloud_time)
                                );
                                caust_ready = true;
                            }
                            p_caust = caust_rgb * (0.18f * smoothstep(0.45f, 0.90f, pt_sh));
                        }
                        floor_irr += p_rad * (max(pL.y, 0.0f) * pt_sh) * (float3(1.0f) + p_caust);
                        // Karis sphere area dual-lobe golden ripple streaks from Midnight lanterns
                        water_spec += eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad, float3(0.0f), 0.045f, 0.0f, float3(0.02f), 0.28f) * pt_sh;
                        water_spec += eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad * 0.50f, float3(0.0f), 0.115f, 0.0f, float3(0.02f), 0.28f) * pt_sh;
                    }
                }
            }

            // Physical Beer-Lambert depth absorption (rich emerald-teal depth) + subtle volumetric scatter
            float water_day_scale = sky_on ? mix(0.30f, 1.0f, clamp(sun_int, 0.0f, 1.0f)) : 1.0f;
            float3 floor_rad = (mosaic_col / kPi) * floor_irr * water_day_scale;
            float3 transmittance = exp(-water_depth * float3(0.84f, 0.31f, 0.21f));
            float3 scatter_col = float3(0.015f, 0.088f, 0.098f) * (
                ubo.atmo_sun_col_size.rgb * sun_int * max(sun_L.y, 0.05f) * 0.55f +
                ubo.atmo_moon_col_stars.rgb * moon_int * max(moon_L.y, 0.05f) * 0.45f +
                ubo.atmo_sky_horiz_exp.rgb * 0.25f
            ) * water_day_scale;
            float3 refracted_rad = floor_rad * transmittance + scatter_col * (1.0f - transmittance);
            float gh_water = (sky_on && sun_int > 0.25f && sun_L.y < 0.36f)
                ? (smoothstep(0.36f, 0.14f, sun_L.y) * smoothstep(0.25f, 0.85f, sun_int))
                : 0.0f;
            if (gh_water > 0.01f) {
                // Keep Golden Hour pool translucent golden-teal rather than opaque muddy beige soup
                float3 teal_floor = refracted_rad * float3(0.68f, 1.08f, 1.38f) + float3(0.018f, 0.068f, 0.088f) * (1.0f - transmittance);
                refracted_rad = mix(refracted_rad, teal_floor, gh_water * 0.72f);
                water_refl = mix(water_refl, water_refl * float3(0.88f, 0.94f, 1.04f), gh_water * 0.35f);
            }
            float F_water_cap = mix(0.88f, 0.76f, gh_water);
            float F_water = clamp(0.08f + 0.88f * pow(clamp(1.0f - NdotV, 0.0f, 1.0f), 3.6f), 0.08f, F_water_cap);
            lit = mix(refracted_rad, water_refl, F_water) + min(water_spec, float3(4.5f));
        } else {
            // Specular anti-aliasing floor on non-mirror collars/metals & stone (prevents blinding bloom laser dots)
            float spec_r = (mat_id == 1u || mat_id == 12u || mat_id == 4u || mat_id == 5u)
                ? max(roughness, 0.065f)
                : max(roughness, 0.045f);
            float sun_sh_cached = 1.0f;
            float dir_sh = 1.0f;
            float dir_ao = mix(0.72f, 1.0f, micro_ao);

            if (sky_on) {
                if (sun_int > 0.001f) {
                    float sun_ndl = max(dot(N, sun_L), 0.0f);
                    float sun_sh = shadow_is_moon ? 1.0f : sample_shadow_pcss(in.light_clip, sun_ndl, in.flags, in.position.xy, shadow_map, shadow_samp);
                    sun_sh_cached = sun_sh;
                    if (!shadow_is_moon) dir_sh = sun_sh;
                    float3 sun_rad = ubo.atmo_sun_col_size.rgb * sun_int;
                    float sun_spec_scale = (mat_id == 4u) ? mix(0.24f, 1.0f, smoothstep(0.12f, 0.45f, sun_ndl)) : 1.0f;
                    lit += eval_pbr_light(N, V, sun_L, sun_rad, albedo * dir_ao, spec_r, metallic, F0, sun_spec_scale) * sun_sh;
                    if (mat_id == 6u) {
                        lit += eval_foliage_sss(N, V, sun_L, sun_rad, albedo, sun_sh);
                    }
                }
                if (moon_int > 0.001f) {
                    float moon_ndl = max(dot(N, moon_L), 0.0f);
                    float moon_sh = shadow_is_moon ? sample_shadow_pcss(in.light_clip, moon_ndl, in.flags, in.position.xy, shadow_map, shadow_samp) : 1.0f;
                    if (shadow_is_moon) dir_sh = moon_sh;
                    float3 moon_rad = ubo.atmo_moon_col_stars.rgb * (moon_int * mix(1.45f, 1.0f, metallic));
                    // Attenuate directional moonlight specular by 0.22x on non-water surfaces (zero plastic tile glare!)
                    lit += eval_pbr_light(N, V, moon_L, moon_rad, albedo * dir_ao, spec_r, metallic, F0, 0.22f) * moon_sh;
                    if (mat_id == 6u) {
                        lit += eval_foliage_sss(N, V, moon_L, moon_rad, albedo, moon_sh);
                    }
                }

                float3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
                float3 kD_ibl = (float3(1.0f) - F_ibl) * (1.0f - metallic);
                float3 diff_ibl;
                float3 spec_ibl;

                // True Golden Hour Backlighting Physics: backlit & shadowed faces drop to cool twilight cerulean blue
                // (At Golden Hour 17:51, sun_L.y ~= 0.188; smoothstep(0.36, 0.14) gives gh_w ~= 0.88 while Noon=0.0)
                float gh_w = (sun_int > 0.25f && sun_L.y < 0.36f)
                    ? (smoothstep(0.36f, 0.14f, sun_L.y) * smoothstep(0.25f, 0.85f, sun_int))
                    : 0.0f;
                float back_w = smoothstep(0.18f, -0.15f, dot(geom_N, sun_L));
                float gh_sh_w = gh_w * max(back_w, 1.0f - dir_sh);
                float3 gh_cool = float3(0.075f, 0.175f, 0.44f);

                if (!is_cubemap_pass) {
                    // Live HDR cubemap specular IBL WITHOUT ambient_scale crush (keeps chrome & gold luminous at Midnight!)
                    float3 R_corr = box_project_dir(in.world_pos, R);
                    float3 spec_env = min(env_cube.sample(cube_samp, R_corr, level(roughness * 4.0f)).rgb, float3(25.0f));
                    float3 diff_env = min(env_cube.sample(cube_samp, N, level(4.0f)).rgb, float3(8.0f));
                    if (sun_int > 0.35f) {
                        float3 sky_fill = ubo.atmo_sky_zenith_fog.rgb * 1.15f + ubo.atmo_sky_horiz_exp.rgb * 0.30f;
                        diff_env = mix(diff_env, mix(diff_env, sky_fill, 0.42f), (1.0f - dir_sh) * smoothstep(0.35f, 1.2f, sun_int));
                    }
                    if (gh_sh_w > 0.005f) {
                        diff_env = mix(diff_env, gh_cool * 0.62f, gh_sh_w * 0.88f);
                    }

                    diff_ibl = kD_ibl * albedo * diff_env * (0.76f * ambient_scale * micro_ao);
                    float spec_energy = mix(1.0f, 0.35f, roughness * roughness);
                    spec_ibl = F_ibl * spec_env * spec_energy;
                } else {
                    // Analytic sky fallback during cubemap capture (no feedback loop, un-crushed specular)
                    float3 sky_irr = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(N.y * 0.6f + 0.25f, 0.0f, 1.0f));
                    float3 gnd_irr = ubo.atmo_gnd_amb_bloom.rgb;
                    float3 hemi_irr = mix(gnd_irr, sky_irr, N.y * 0.5f + 0.5f);
                    if (sun_int > 0.35f) {
                        float3 sky_fill = ubo.atmo_sky_zenith_fog.rgb * 1.15f + ubo.atmo_sky_horiz_exp.rgb * 0.30f;
                        hemi_irr = mix(hemi_irr, mix(hemi_irr, sky_fill, 0.42f), (1.0f - dir_sh) * smoothstep(0.35f, 1.2f, sun_int));
                    }
                    if (gh_sh_w > 0.005f) {
                        hemi_irr = mix(hemi_irr, gh_cool * 0.62f, gh_sh_w * 0.88f);
                    }
                    diff_ibl = kD_ibl * albedo * hemi_irr * (0.72f * ambient_scale * micro_ao);
                    float3 refl_env = eval_sky_reflection(ubo, R, roughness, sun_L, sun_int, moon_L, moon_int);
                    spec_ibl = F_ibl * refl_env * mix(1.0f, 0.35f, roughness * roughness);
                }

                // Attenuate warm diffuse & rough-dielectric specular IBL on backlit/shadowed Golden Hour faces
                diff_ibl *= mix(1.0f, 0.42f, gh_sh_w);
                spec_ibl *= mix(1.0f, 0.38f, gh_sh_w * (1.0f - metallic) * smoothstep(0.15f, 0.45f, roughness));

                // Lagarde Specular Occlusion on stone/gold/iron (kills shadowed step & gold collar specular light leaks)
                if (mat_id == 4u) {
                    float spec_ao = compute_spec_ao(NdotV, mix(0.38f, 1.0f, dir_sh) * micro_ao, roughness);
                    spec_ibl = min(spec_ibl * spec_ao, float3(6.5f));
                } else if (mat_id == 1u || mat_id == 2u || mat_id == 12u || mat_id == 13u || mat_id == 5u) {
                    float spec_ao = compute_spec_ao(NdotV, mix(0.32f, 1.0f, dir_sh) * micro_ao, roughness);
                    spec_ibl = min(spec_ibl * spec_ao, float3(5.5f));
                } else {
                    spec_ibl = min(spec_ibl, float3(12.0f));
                }
                lit += diff_ibl + spec_ibl;

                // Crisp Golden Hour backlit Fresnel rim-glare along sunlit arch stone & masonry edges
                if (gh_w > 0.005f && sun_int > 0.25f) {
                    float rim_f = pow(clamp(1.0f - NdotV, 0.0f, 1.0f), 3.5f);
                    float rim_sun = smoothstep(-0.20f, 0.50f, dot(-V, sun_L));
                    float rim_occ = mix(0.35f, 1.0f, dir_sh) * micro_ao;
                    float3 sun_rad_rim = ubo.atmo_sun_col_size.rgb * sun_int;
                    lit += sun_rad_rim * (rim_f * rim_sun * gh_w * 0.34f * rim_occ) * mix(float3(1.0f), albedo + float3(0.20f), 0.35f);
                }

                // Subtle physical ambient floor (cool-shifted in Golden Hour shadow; 0.014 matches photographic Night black level)
                float3 floor_amb_col = mix(ubo.atmo_sky_horiz_exp.rgb, gh_cool, gh_sh_w);
                lit += albedo * (1.0f - metallic) * (floor_amb_col * 0.014f * micro_ao);

                // Warm stone-to-stone ground bounce GI (0.34f Noon punch; suppressed to 0.03f in Golden Hour for deep backlit drama)
                if (sun_int > 0.5f && N.y < 0.35f) {
                    float down_w = smoothstep(0.35f, -0.65f, N.y);
                    float shadow_boost = mix(1.0f, 0.45f, sun_sh_cached);
                    float bounce_k = mix(0.34f, 0.03f, gh_w);
                    lit += ubo.atmo_sun_col_size.rgb * (sun_int * bounce_k)
                         * float3(0.95f, 0.86f, 0.72f) * albedo * (1.0f - metallic) * micro_ao
                         * (0.40f * (1.0f - smoothstep(0.05f, 0.35f, N.y)) + 0.60f * down_w) * shadow_boost;
                }

                // Midnight cool moonlit rim & sky-hemi fill (subtle physically grounded cool silver moonlight on upper cornice)
                float night_f = smoothstep(0.35f, 0.02f, sun_int) * smoothstep(0.02f, 0.22f, moon_int);
                if (night_f > 0.001f) {
                    float rim_f = pow(clamp(1.0f - NdotV, 0.0f, 1.0f), 2.8f);
                    float sky_vis = clamp(N.y * 0.45f + 0.62f, 0.22f, 1.0f);
                    float upper_h = smoothstep(2.8f, 4.1f, in.world_pos.y);
                    float upper_moon_w = mix(0.22f, 1.85f, upper_h);
                    float3 moon_tint = ubo.atmo_moon_col_stars.rgb * float3(0.72f, 0.90f, 1.32f);
                    float3 rim_diel = float3(mix(0.016f, 0.052f, upper_h));
                    lit += moon_tint * (mix(rim_diel, F0 * 0.14f + float3(0.012f), metallic) * rim_f * sky_vis * night_f * mix(ambient_scale, 0.65f, upper_h));
                    lit += moon_tint * (max(albedo, float3(0.040f)) * (0.055f * upper_moon_w * sky_vis * night_f * micro_ao));
                }
            } else {
                // Studio mode: crisp key + cool fill + PCSS shadows
                float3 key_L = safe_normalize(ubo.light_dir_amb.xyz, float3(0.46f, 0.82f, 0.34f));
                float key_ndl = max(dot(N, key_L), 0.0f);
                float key_sh = sample_shadow_pcss(in.light_clip, key_ndl, in.flags, in.position.xy, shadow_map, shadow_samp);
                float sun_vis = mix(0.08f, 1.0f, key_sh);
                lit += eval_pbr_light(N, V, key_L, float3(1.0f, 0.97f, 0.93f) * 2.65f, albedo * dir_ao, spec_r, metallic, F0, 1.0f) * sun_vis;

                float3 fill_L = normalize(float3(-0.62f, 0.38f, -0.52f));
                lit += eval_pbr_light(N, V, fill_L, float3(0.52f, 0.70f, 0.98f) * 0.62f, albedo * dir_ao, spec_r, metallic, F0, 1.0f);

                float3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
                float3 kD_ibl = (float3(1.0f) - F_ibl) * (1.0f - metallic);
                float3 sky_col = float3(0.22f, 0.29f, 0.42f);
                float3 gnd_col = float3(0.05f, 0.06f, 0.09f);
                float amb = ubo.light_dir_amb.w * ambient_scale;
                float3 hemi = mix(gnd_col, sky_col, N.y * 0.5f + 0.5f) * amb;
                float3 refl_studio = mix(gnd_col, sky_col * 1.45f, clamp(R.y * 0.5f + 0.5f, 0.0f, 1.0f)) * amb;
                float gloss = 1.0f - roughness;
                refl_studio += float3(0.95f, 0.97f, 1.0f) * pow(max(dot(R, key_L), 0.0f), mix(6.0f, 128.0f, gloss * gloss)) * (0.25f + 0.9f * gloss) * key_sh;

                lit += kD_ibl * albedo * hemi * micro_ao + F_ibl * refl_studio * mix(0.9f, 0.22f, roughness * roughness);
            }

            // Omnidirectional shadowed Karis sphere-area point lights: test cap_mask & facing BEFORE 12-tap shadow fetch
            if (ubo.point_col_int[0].w + ubo.point_col_int[1].w + ubo.point_col_int[2].w + ubo.point_col_int[3].w > 0.05f) {
                float3 courtyard_pt_gi = float3(0.0f);
                for (int i = 0; i < 4; i++) {
                    float4 pr = ubo.point_pos_radius[i];
                    float4 ci = ubo.point_col_int[i];
                    if (pr.w > 0.2f && ci.w > 0.05f) {
                        courtyard_pt_gi += ci.rgb * (ci.w * 0.0026f);
                        float3 to_l = pr.xyz - in.world_pos;
                        float dist2 = dot(to_l, to_l);
                        if (dist2 < pr.w * pr.w) {
                            float dist = sqrt(dist2);
                            float3 pL = to_l / max(dist, 1e-4f);
                            float atten = 1.0f / (dist2 + 0.28f);
                            float r_ratio = clamp(dist / pr.w, 0.0f, 1.0f);
                            float r2 = r_ratio * r_ratio;
                            float win = max(1.0f - r2 * r2, 0.0f);
                            atten *= win * win;
                            float up_cos = -pL.y;
                            float cap_mask = 1.0f - smoothstep(0.01f, 0.15f, up_cos);
                            if (cap_mask > 0.001f && (mat_id == 6u || dot(N, to_l) > -0.28f)) {
                                float pt_sh = has_pt_shadows
                                    ? sample_point_shadow_pcf12(i, pr.xyz, pr.w, in.world_pos, N, in.position.xy, pt_shadow_atlas, shadow_samp, (in.flags & 2u) != 0u)
                                    : 1.0f;
                                float3 p_rad = ci.rgb * (ci.w * atten * 4.4f * cap_mask);
                                float3 pt_lit = eval_pbr_sphere_point_light(N, V, R, to_l, dist, pL, p_rad, albedo * dir_ao, spec_r, metallic, F0, 0.28f) * pt_sh;
                                if (mat_id == 4u) {
                                    pt_lit = min(pt_lit, float3(1.35f));
                                }
                                lit += pt_lit;
                                if (mat_id == 6u) {
                                    lit += eval_foliage_sss(N, V, pL, p_rad, albedo, pt_sh);
                                }
                            }
                            // Warm indirect lantern bounce (cleanly capped above pyramid hoods so upper frieze stays cool moonlit)
                            float3 bounce_pt = ci.rgb * (ci.w * atten * 0.040f * mix(0.18f, 1.0f, cap_mask)) * albedo * (1.0f - metallic) * micro_ao
                                             * (0.45f + 0.55f * saturate(-N.y * 0.5f + 0.5f));
                            lit += bounce_pt;
                        }
                    }
                }
                // Physical warm lantern courtyard bounce GI on dielectrics (attenuated above lantern hoods so upper frieze stays cool)
                float hood_gi_mask = mix(0.18f, 1.0f, smoothstep(4.25f, 3.35f, in.world_pos.y));
                lit += courtyard_pt_gi * hood_gi_mask * albedo * (1.0f - metallic) * micro_ao * (0.55f + 0.45f * saturate(-N.y * 0.5f + 0.5f));
            }
        }

        // Emissive / Frosted glass graded warm amber core (crisp iron mullion silhouette contrast)
        if (emissive > 0.001f) {
            if (mat_id == 7u) {
                float core = pow(NdotV, 2.2f);
                float3 core_col = mix(albedo * 0.85f, float3(1.0f, 0.92f, 0.72f), core);
                lit += core_col * (emissive * (1.2f + 4.8f * core));
            } else {
                float rim_glow = 0.6f + 0.4f * pow(1.0f - NdotV, 2.0f);
                lit += albedo * emissive * (1.8f + 1.2f * rim_glow);
            }
        }

        // Height-attenuated directional aerial perspective + lantern air-scattering halos
        if (sky_on) {
            float3 view_dir = -V;
            float fog_density = max(ubo.atmo_sky_zenith_fog.w, 0.0f);
            if (fog_density > 0.0f) {
                float eff_dist = max(cam_dist - 4.5f, 0.0f);
                float h_atten = exp(-max(in.world_pos.y, 0.0f) * 0.14f);
                float fog_f = clamp(1.0f - exp(-eff_dist * fog_density * 0.55f * h_atten), 0.0f, 0.72f);
                float3 fog_col = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(0.32f + max(view_dir.y, 0.0f) * 0.45f, 0.0f, 0.65f));
                if (sun_int > 0.001f) {
                    float sun_mie = pow(max(dot(view_dir, sun_L), 0.0f), 5.0f) * 0.22f * sun_int;
                    fog_col += ubo.atmo_sun_col_size.rgb * sun_mie;
                }
                if (moon_int > 0.01f) {
                    float moon_mie = pow(max(dot(view_dir, moon_L), 0.0f), 7.0f) * 0.22f * moon_int;
                    fog_col += ubo.atmo_moon_col_stars.rgb * moon_mie;
                }
                lit = mix(lit, fog_col, fog_f);
            }
            if (!is_cubemap_pass) {
                lit += eval_point_air_scatter(ubo.eye_and_flags.xyz, view_dir, cam_dist, ubo, sun_int);
            }
        } else if (is_floor) {
            float3 backdrop_lin = float3(0.00518f, 0.00749f, 0.01161f);
            lit = mix(lit, backdrop_lin, smoothstep(14.0f, 34.0f, length(in.world_pos.xz)) * 0.92f);
        }

        hdr_out = max(lit, float3(0.0f));
    }
    MainFsOut out_s;
    out_s.hdr = float4(hdr_out, is_alpha ? alpha : 1.0f);
    out_s.nr  = float4(oct_encode(out_N), out_rough, out_refl);
    return out_s;
}

struct CompositePc {
    float4 sun_uv_str; // xy = sun UV, z = god-ray weight, w = focus and strength of the lens as half floats
};

// --- Pass 5: Half-Res Horizon GTAO + 6-Tap Screen-Space Contact Shadows + Bilateral Blur ---
inline float3 reconstruct_world_pos(float2 uv, float depth, constant FrameUbo &ubo) {
    float4 clip = float4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, depth, 1.0f);
    float4 wp = ubo.inv_view_proj * clip;
    float w = (wp.w >= 0.0f) ? max(wp.w, 1e-6f) : min(wp.w, -1e-6f);
    return wp.xyz / w;
}

inline float fast_view_z(float depth, float m23, float m33, bool is_persp, float ortho_span) {
    if (is_persp) {
        float w = m23 * depth + m33;
        return 1.0f / ((w >= 0.0f) ? max(w, 1e-6f) : min(w, -1e-6f));
    }
    return depth * ortho_span;
}

fragment float4 gtao_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> depth_tex [[texture(0)]],
    texture2d<float> gbuf_nr [[texture(1)]],
    sampler pt_samp [[sampler(0)]]
) {
    uint dw = max(depth_tex.get_width(), 1u);
    uint dh = max(depth_tex.get_height(), 1u);
    uint2 px = min(uint2(in.position.xy) * 2u, uint2(dw - 1u, dh - 1u));
    float w_f = float(dw);
    float h_f = float(dh);
    float2 texel = float2(1.0f / w_f, 1.0f / h_f);
    float aspect = w_f / h_f;
    float2 uv = (float2(px) + 0.5f) * texel;

    float depth = depth_tex.read(px);
    if (depth >= 0.9999f) return float4(1.0f, 1.0f, 0.0f, 1.0f);

    float3 eye = ubo.eye_and_flags.xyz;
    float3 c0_v = ubo.inv_view_proj[0].xyz;
    float3 c1_v = ubo.inv_view_proj[1].xyz;
    float3 c2_v = ubo.inv_view_proj[2].xyz;
    float3 c3_v = ubo.inv_view_proj[3].xyz;
    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6f;
    float ortho_span = is_persp ? 1.0f : length(c2_v);

    float2 clip_c = uv * 2.0f - 1.0f;
    float3 base_xy = c0_v * clip_c.x + c1_v * clip_c.y + c3_v;
    float wc = m23 * depth + m33;
    float inv_wc = 1.0f / ((wc >= 0.0f) ? max(wc, 1e-6f) : min(wc, -1e-6f));
    float3 P = (base_xy + c2_v * depth) * inv_wc;
    float3 to_eye = eye - P;
    float cam_dist = length(to_eye);
    if (cam_dist >= 140.0f) return float4(1.0f, 1.0f, cam_dist, 1.0f);
    float3 V = to_eye / max(cam_dist, 1e-4f);

    float4 nr = gbuf_nr.read(px);
    float3 N = oct_decode(nr.rg);
    if (dot(N, V) < 0.0f) {
        N = safe_normalize(N - V * dot(N, V) + V * 0.05f, V);
    }

    float world_rad = 1.15f;
    float3 ref_up = abs(V.y) < 0.9f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 cam_r = normalize(cross(ref_up, V));
    float4 c1_p = ubo.view_proj * float4(P + cam_r * world_rad, 1.0f);
    float2 p1 = c1_p.xy / max(abs(c1_p.w), 1e-4f);
    float rad_x = clamp(length(p1 - clip_c) * 0.5f, 3.0f * texel.x, 0.13f);
    float2 rad_uv = float2(rad_x, rad_x * aspect);

    float ign1 = ign_noise(in.position.xy);
    float ign2 = ign_noise(in.position.xy + float2(17.3f, 29.7f));
    float inv_r2 = 1.0f / (world_rad * world_rad);

    uint pc_flags = as_type<uint>(ubo.eye_and_flags.w);
    bool simple = (pc_flags & 2u) != 0u;
    int dirs = simple ? 4 : 8;
    float phi0 = ign1 * (2.0f * kPi / float(dirs));
    float2 rot_v = float2(cos(phi0), sin(phi0));
    float step_c = simple ? 0.0f : 0.70710678f;
    float step_s = simple ? 1.0f : 0.70710678f;

    float occ = 0.0f;
    for (int dir = 0; dir < dirs; dir++) {
        float2 d2d = rot_v * rad_uv;
        float3 dir_xyz = c0_v * (d2d.x * 2.0f) + c1_v * (d2d.y * 2.0f);
        float max_h = 0.0f;
        for (int s = 1; s <= 3; s++) {
            float frac_s = (float(s) - 0.55f + ign2 * 0.45f) * (1.0f / 3.0f);
            float f2 = frac_s * frac_s;
            float2 suv = uv + d2d * f2;
            if (suv.x < 0.0f || suv.x > 1.0f || suv.y < 0.0f || suv.y > 1.0f) continue;
            float ds = depth_tex.sample(pt_samp, suv);
            if (ds >= 0.9999f) continue;
            float ws = m23 * ds + m33;
            float inv_ws = 1.0f / ((ws >= 0.0f) ? max(ws, 1e-6f) : min(ws, -1e-6f));
            float3 Ps = (base_xy + dir_xyz * f2 + c2_v * ds) * inv_ws;
            float3 diff = Ps - P;
            float dist2 = dot(diff, diff);
            float falloff = clamp(1.0f - dist2 * inv_r2, 0.0f, 1.0f);
            if (falloff <= 0.0f) continue;
            float h_cos = dot(diff, N) * rsqrt(max(dist2, 1e-6f)) - 0.075f;
            max_h = max(max_h, clamp(h_cos, 0.0f, 1.0f) * falloff);
        }
        occ += max_h;
        rot_v = float2(rot_v.x * step_c - rot_v.y * step_s, rot_v.x * step_s + rot_v.y * step_c);
    }
    float ao = pow(clamp(1.0f - (occ / float(dirs)) * 1.18f, 0.0f, 1.0f), 1.35f);
    ao = mix(ao, 1.0f, smoothstep(60.0f, 140.0f, cam_dist));

    // 6-tap screen-space contact shadow march using clip-space interpolation + fast linear Z
    float contact_vis = 1.0f;
    if ((pc_flags & 8u) != 0u && cam_dist < 34.0f) {
        bool sky_on = ubo.atmo_sky_params.x > 0.5f;
        float3 L_dir = ubo.light_dir_amb.xyz;
        if (sky_on) {
            if (ubo.atmo_sun_dir_int.w > 0.05f && ubo.atmo_sun_dir_int.y > 0.02f) {
                L_dir = ubo.atmo_sun_dir_int.xyz;
            } else if (ubo.atmo_moon_dir_int.w > 0.02f && ubo.atmo_moon_dir_int.y > 0.02f) {
                L_dir = ubo.atmo_moon_dir_int.xyz;
            }
        }
        L_dir = safe_normalize(L_dir, float3(0.46f, 0.82f, 0.34f));
        float ndl_cs = dot(N, L_dir);
        if (ndl_cs > 0.04f) {
            float max_ray = 0.45f;
            float4 cs_start = ubo.view_proj * float4(P + N * 0.016f, 1.0f);
            float4 cs_delta = ubo.view_proj * float4(L_dir * max_ray, 0.0f);
            float sec_c = is_persp ? (cam_dist / max(inv_wc, 1e-4f)) : 1.0f;
            float hit = 0.0f;
            for (int s = 1; s <= 6; s++) {
                float t_frac = (float(s) - 0.35f + ign2 * 0.55f) * (1.0f / 6.0f);
                float4 qc = cs_start + cs_delta * t_frac;
                if (qc.w <= 1e-4f) break;
                float2 q_uv = (qc.xy / qc.w) * 0.5f + 0.5f;
                if (q_uv.x < 0.0f || q_uv.x > 1.0f || q_uv.y < 0.0f || q_uv.y > 1.0f) break;
                float ds = depth_tex.sample(pt_samp, q_uv);
                if (ds >= 0.9999f) continue;
                float delta = is_persp
                    ? (qc.w - fast_view_z(ds, m23, m33, true, 1.0f)) * sec_c
                    : (qc.z - ds) * ortho_span;
                if (delta > 0.008f && delta < 0.08f) {
                    float fade_t = 1.0f - t_frac * 0.45f;
                    float fade_th = 1.0f - smoothstep(0.055f, 0.08f, delta);
                    hit = max(hit, fade_t * fade_th);
                }
            }
            float dist_att = 1.0f - smoothstep(18.0f, 34.0f, cam_dist);
            contact_vis = 1.0f - hit * 0.72f * smoothstep(0.04f, 0.20f, ndl_cs) * dist_att;
        }
    }
    return float4(ao, contact_vis, cam_dist, 1.0f);
}

fragment float4 gtao_blur_fs(
    FsQuadOut in [[stage_in]],
    texture2d<float> ao_raw [[texture(0)]],
    sampler pt_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float3 center = ao_raw.sample(pt_samp, uv).rgb;
    float dist_c = center.b;
    if (dist_c <= 0.001f) return float4(1.0f, 1.0f, 0.0f, 1.0f);

    float2 texel = 1.0f / float2(max(ao_raw.get_width(), 1u), max(ao_raw.get_height(), 1u));
    // Precomputed exp(-r^2 * 0.22) for dx,dy in -2..2 (0,1,2,4,5,8)
    const half k_ao[9] = { 1.0h, 0.8025h, 0.6440h, 0.0h, 0.4148h, 0.3329h, 0.0h, 0.0h, 0.1720h };
    const half k_cs[3] = { 1.0h, 0.5769h, 0.3329h };

    half sum_ao = half(center.r);
    half wsum_ao = 1.0h;
    half sum_cs = half(center.g);
    half wsum_cs = 1.0h;
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            if (dx == 0 && dy == 0) continue;
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * texel, float2(0.0f), float2(1.0f));
            float3 s = ao_raw.sample(pt_samp, suv).rgb;
            if (s.b <= 0.001f) continue;
            half w_d = half(exp(-abs(s.b - dist_c) * 3.2f));
            int r2 = dx * dx + dy * dy;
            half w_ao = k_ao[r2] * w_d;
            sum_ao += half(s.r) * w_ao;
            wsum_ao += w_ao;
            if (r2 <= 2) {
                half w_cs = k_cs[r2] * w_d;
                sum_cs += half(s.g) * w_cs;
                wsum_cs += w_cs;
            }
        }
    }
    return float4(float(sum_ao / max(wsum_ao, 1e-4h)), float(sum_cs / max(wsum_cs, 1e-4h)), dist_c, 1.0f);
}

// --- Pass 5B: Half-Res Screen-Space Reflections (SSR) + Screen-Space Global Illumination (SSGI) + Bilateral Denoise ---
fragment float4 ssr_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> depth_tex [[texture(0)]],
    texture2d<float> gbuf_nr [[texture(1)]],
    texture2d<float> hdr_tex [[texture(2)]],
    sampler pt_samp [[sampler(0)]],
    sampler lin_samp [[sampler(1)]]
) {
    uint dw = max(depth_tex.get_width(), 1u);
    uint dh = max(depth_tex.get_height(), 1u);
    uint2 px = min(uint2(in.uv * float2(float(dw), float(dh))), uint2(dw - 1u, dh - 1u));
    float2 texel = float2(1.0f / float(dw), 1.0f / float(dh));
    float2 uv = (float2(px) + 0.5f) * texel;

    float depth = depth_tex.read(px);
    if (depth >= 0.9999f) return float4(0.0f);

    float4 nr = gbuf_nr.read(px);
    float roughness = nr.b;
    float refl_mask = nr.a;
    if (roughness >= 0.42f || refl_mask <= 0.02f) return float4(0.0f);

    float3 eye = ubo.eye_and_flags.xyz;
    float3 P = reconstruct_world_pos(uv, depth, ubo);
    float3 to_eye = eye - P;
    float cam_dist = length(to_eye);
    float3 V = to_eye / max(cam_dist, 1e-4f);
    float3 N = oct_decode(nr.rg);
    float3 R = reflect(-V, N);

    float cam_fade = 1.0f - smoothstep(0.55f, 0.85f, dot(R, V));
    if (cam_fade <= 0.01f) return float4(0.0f);

    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6f;
    float ortho_span = is_persp ? 1.0f : length(ubo.inv_view_proj[2].xyz);
    float z_c = fast_view_z(depth, m23, m33, is_persp, ortho_span);
    float sec_c = is_persp ? (cam_dist / max(z_c, 1e-4f)) : 1.0f;

    float ign = ign_noise(in.position.xy);
    float3 origin = P + N * 0.035f;
    float4 cs_orig = ubo.view_proj * float4(origin, 1.0f);
    float4 cs_dir = ubo.view_proj * float4(R, 0.0f);
    const float max_dist = 18.0f;
    float t_prev = 0.04f;
    bool hit = false;
    float t_hit = 0.0f;
    float2 hit_uv = float2(0.0f);

    // 24-step clip-space raymarch + 4-step binary refine (0 mat4*vec4 inside loops)
    for (int i = 0; i < 24; i++) {
        float frac_t = (float(i) + ign) * (1.0f / 24.0f);
        float t = 0.07f + max_dist * (frac_t * sqrt(frac_t));
        float4 qc = cs_orig + cs_dir * t;
        if (qc.w <= 0.05f) break;
        float inv_w = 1.0f / qc.w;
        float2 q_uv = (qc.xy * inv_w) * 0.5f + 0.5f;
        if (q_uv.x < 0.0f || q_uv.x > 1.0f || q_uv.y < 0.0f || q_uv.y > 1.0f) break;
        float ray_z = qc.z * inv_w;
        if (ray_z <= 0.0f || ray_z >= 1.0f) break;

        float scene_d = depth_tex.sample(pt_samp, q_uv);
        if (scene_d >= 0.9999f) {
            t_prev = t;
            continue;
        }
        float delta = is_persp
            ? (qc.w - fast_view_z(scene_d, m23, m33, true, 1.0f)) * sec_c
            : (ray_z - scene_d) * ortho_span;
        float thickness = clamp(0.06f + 0.032f * t, 0.06f, 0.45f);
        float reach = max(thickness, (t - t_prev) * 1.2f);
        if (delta > 0.008f && delta < reach) {
            float lo = t_prev;
            float hi = t;
            float2 best_uv = q_uv;
            float best_t = t;
            float best_delta = delta;
            for (int b = 0; b < 4; b++) {
                float mid = 0.5f * (lo + hi);
                float4 qcm = cs_orig + cs_dir * mid;
                if (qcm.w <= 0.05f) { lo = mid; continue; }
                float2 m_uv = (qcm.xy / qcm.w) * 0.5f + 0.5f;
                if (m_uv.x < 0.0f || m_uv.x > 1.0f || m_uv.y < 0.0f || m_uv.y > 1.0f) { lo = mid; continue; }
                float md = depth_tex.sample(pt_samp, m_uv);
                if (md < 0.9999f) {
                    float dm = is_persp
                        ? (qcm.w - fast_view_z(md, m23, m33, true, 1.0f)) * sec_c
                        : (qcm.z / qcm.w - md) * ortho_span;
                    if (dm > 0.004f && dm < reach * 1.15f) {
                        hi = mid; best_uv = m_uv; best_t = mid; best_delta = dm;
                    } else {
                        lo = mid;
                    }
                } else {
                    lo = mid;
                }
            }
            if (best_delta > thickness * 1.25f) {
                t_prev = t;
                continue;
            }
            hit = true;
            t_hit = best_t;
            hit_uv = best_uv;
            break;
        }
        t_prev = t;
    }

    if (!hit) return float4(0.0f);

    float3 hit_N = oct_decode(gbuf_nr.sample(pt_samp, hit_uv).rg);
    float bf_ok = smoothstep(-0.35f, 0.08f, dot(hit_N, -R));
    float2 edge = min(hit_uv, 1.0f - hit_uv);
    float edge_fade = smoothstep(0.0f, 0.10f, min(edge.x, edge.y));
    float dist_fade = 1.0f - smoothstep(13.5f, max_dist, t_hit);
    float rough_fade = 1.0f - smoothstep(0.24f, 0.42f, roughness);
    float conf = clamp(edge_fade * dist_fade * rough_fade * bf_ok * cam_fade, 0.0f, 1.0f);
    if (conf <= 0.005f) return float4(0.0f);

    float3 hit_rad = min(max(hdr_tex.sample(lin_samp, hit_uv).rgb, float3(0.0f)), float3(12.0f));
    return float4(hit_rad, conf);
}

fragment float4 half_hz_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> depth_tex [[texture(0)]],
    texture2d<float> hdr_tex [[texture(1)]],
    sampler lin_samp [[sampler(0)]]
) {
    uint dw = max(depth_tex.get_width(), 1u);
    uint dh = max(depth_tex.get_height(), 1u);
    uint2 px = min(uint2(in.position.xy) * 2u, uint2(dw - 1u, dh - 1u));
    float depth = depth_tex.read(px);

    float z = 65000.0f;
    if (depth < 0.9999f) {
        float m23 = ubo.inv_view_proj[2].w;
        float m33 = ubo.inv_view_proj[3].w;
        if (abs(m23) > 1e-6f) {
            float w = m23 * depth + m33;
            z = min(1.0f / ((w >= 0.0f) ? max(w, 1e-6f) : min(w, -1e-6f)), 60000.0f);
        } else {
            z = min(depth * length(ubo.inv_view_proj[2].xyz), 60000.0f);
        }
    }

    float2 uv_mid = (float2(px) + float2(1.0f)) / float2(float(dw), float(dh));
    float3 hdr_box = min(max(hdr_tex.sample(lin_samp, uv_mid).rgb, float3(0.0f)), float3(8.0f));
    return float4(hdr_box, z);
}

fragment float4 ssr_blur_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    texture2d<float> ssr_raw [[texture(0)]],
    texture2d<float> half_hz [[texture(1)]],
    texture2d<float> gbuf_nr [[texture(2)]],
    sampler pt_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float z_c = half_hz.sample(pt_samp, uv).a;
    if (z_c >= 64000.0f) return float4(0.0f);

    float4 nr_c = gbuf_nr.sample(pt_samp, uv);
    float rough_c = nr_c.b;
    if (rough_c >= 0.42f || nr_c.a <= 0.02f) return float4(0.0f);

    half3 N_c = half3(oct_decode(nr_c.rg));
    float2 texel = 1.0f / float2(max(ssr_raw.get_width(), 1u), max(ssr_raw.get_height(), 1u));

    float spatial_k = mix(1.35f, 0.35f, smoothstep(0.03f, 0.32f, rough_c));
    half e1 = half(exp(-spatial_k));
    half e2 = e1 * e1;

    half4 sc = half4(ssr_raw.sample(pt_samp, uv));
    half3 sum_rgb = sc.rgb * sc.a;
    half wsum_rgb = sc.a;
    half sum_a = sc.a;
    half wsum_a = 1.0h;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) continue;
            float2 suv = clamp(uv + float2(float(dx), float(dy)) * texel, float2(0.0f), float2(1.0f));
            float z_s = half_hz.sample(pt_samp, suv).a;
            if (z_s >= 64000.0f) continue;
            half3 N_s = half3(oct_decode(gbuf_nr.sample(pt_samp, suv).rg));

            half w_sp = (dx != 0 && dy != 0) ? e2 : e1;
            half w_d = half(exp(-abs(z_s - z_c) * 3.5f));
            half nd = max(dot(N_c, N_s), 0.0h);
            half nd2 = nd * nd;
            half nd4 = nd2 * nd2;
            half w = w_sp * w_d * (nd4 * nd4);

            half4 s = half4(ssr_raw.sample(pt_samp, suv));
            sum_rgb += s.rgb * (w * s.a);
            wsum_rgb += w * s.a;
            sum_a += s.a * w;
            wsum_a += w;
        }
    }
    half3 out_rgb = (wsum_rgb > 1e-4h) ? (sum_rgb / wsum_rgb) : sc.rgb;
    half out_a = (wsum_a > 1e-4h) ? (sum_a / wsum_a) : sc.a;
    return float4(float3(max(out_rgb, half3(0.0h))), float(clamp(out_a, 0.0h, 1.0h)));
}

fragment float4 ssgi_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> depth_tex [[texture(0)]],
    texture2d<float> gbuf_nr [[texture(1)]],
    texture2d<float> half_hz [[texture(2)]],
    sampler pt_samp [[sampler(0)]]
) {
    uint dw = max(depth_tex.get_width(), 1u);
    uint dh = max(depth_tex.get_height(), 1u);
    uint2 px = min(uint2(in.uv * float2(float(dw), float(dh))), uint2(dw - 1u, dh - 1u));
    float2 texel = float2(1.0f / float(dw), 1.0f / float(dh));
    float2 uv = (float2(px) + 0.5f) * texel;

    float depth = depth_tex.read(px);
    if (depth >= 0.9999f) return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float4 nr = gbuf_nr.read(px);
    if (nr.a > 0.98f) return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float3 eye = ubo.eye_and_flags.xyz;
    float3 P = reconstruct_world_pos(uv, depth, ubo);
    float cam_dist = length(eye - P);
    if (cam_dist > 80.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);

    float3 N = oct_decode(nr.rg);
    float3 ref_up = (abs(N.y) < 0.95f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 T = normalize(cross(ref_up, N));
    float3 B = cross(N, T);

    float m23 = ubo.inv_view_proj[2].w;
    float m33 = ubo.inv_view_proj[3].w;
    bool is_persp = abs(m23) > 1e-6f;
    float ortho_span = is_persp ? 1.0f : length(ubo.inv_view_proj[2].xyz);
    float z_c = fast_view_z(depth, m23, m33, is_persp, ortho_span);
    float sec_c = is_persp ? (cam_dist / max(z_c, 1e-4f)) : 1.0f;

    float4 cs_start = ubo.view_proj * float4(P + N * 0.04f, 1.0f);

    float phi0 = ign_noise(in.position.xy) * (2.0f * kPi);
    float j2 = ign_noise(in.position.xy + float2(31.7f, 17.3f));
    float2 dir_rot = float2(cos(phi0), sin(phi0));
    const float kGaC = -0.73736888f; // cos(GOLDEN_ANGLE)
    const float kGaS =  0.67549029f; // sin(GOLDEN_ANGLE)
    half3 gi_acc = half3(0.0h);

    // 6 IGN-rotated cosine-weighted hemisphere rays x 8 clip-space steps reading L2-resident half-res HDR+Z
    for (int ray = 0; ray < 6; ray++) {
        float u1 = (float(ray) + j2) * (1.0f / 6.0f);
        float sin_th = sqrt(clamp(u1, 0.08f, 0.92f));
        float cos_th = sqrt(max(1.0f - sin_th * sin_th, 0.0f));
        float3 D = safe_normalize(T * (dir_rot.x * sin_th) + B * (dir_rot.y * sin_th) + N * cos_th, N);
        dir_rot = float2(dir_rot.x * kGaC - dir_rot.y * kGaS, dir_rot.x * kGaS + dir_rot.y * kGaC);

        float4 cs_dir = ubo.view_proj * float4(D, 0.0f);
        float step_j = ign_noise(in.position.xy + float2(float(ray) * 7.3f, 13.1f));
        for (int s = 0; s < 8; s++) {
            float frac_s = (float(s) + 0.35f + 0.55f * step_j) * (1.0f / 8.0f);
            float dist_m = mix(0.18f, 3.50f, frac_s * frac_s);
            float4 qc = cs_start + cs_dir * dist_m;
            if (qc.w <= 0.05f) break;
            float2 q_uv = (qc.xy / qc.w) * 0.5f + 0.5f;
            if (q_uv.x < 0.0f || q_uv.x > 1.0f || q_uv.y < 0.0f || q_uv.y > 1.0f) break;

            float4 hz = half_hz.sample(pt_samp, q_uv);
            if (hz.a >= 64000.0f) continue;
            float delta = is_persp
                ? (qc.w - hz.a) * sec_c
                : ((qc.z / qc.w) * ortho_span - hz.a);
            float thick = clamp(0.12f + 0.14f * dist_m, 0.12f, 0.65f);
            if (delta > 0.015f && delta < thick) {
                half d_att = half(1.0f / (1.0f + dist_m * dist_m * 0.32f));
                float2 e2 = min(q_uv, 1.0f - q_uv);
                half ef = half(smoothstep(0.0f, 0.06f, min(e2.x, e2.y)));
                gi_acc += half3(hz.rgb) * (d_att * ef);
                break;
            }
        }
    }
    return float4(float3(gi_acc * half(1.0f / 6.0f)), 1.0f);
}

fragment float4 ssgi_blur_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    constant float4 &dir_params [[buffer(3)]],
    texture2d<float> ssgi_raw [[texture(0)]],
    texture2d<float> half_hz [[texture(1)]],
    texture2d<float> gbuf_nr [[texture(2)]],
    sampler pt_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float z_c = half_hz.sample(pt_samp, uv).a;
    if (z_c >= 64000.0f) return float4(0.0f, 0.0f, 0.0f, 1.0f);

    half3 N_c = half3(oct_decode(gbuf_nr.sample(pt_samp, uv).rg));
    float2 step_uv = dir_params.xy;

    // Separable 5-tap cross-bilateral filter (matches 5x5 exp(-r^2*0.22) support with 62% fewer fetches)
    const half k_sp[3] = { 1.0h, 0.8025h, 0.4148h };
    half3 c_gi = half3(ssgi_raw.sample(pt_samp, uv).rgb);
    half3 sum_gi = c_gi;
    half wsum = 1.0h;
    for (int k = -2; k <= 2; k++) {
        if (k == 0) continue;
        float2 suv = clamp(uv + step_uv * float(k), float2(0.0f), float2(1.0f));
        float z_s = half_hz.sample(pt_samp, suv).a;
        if (z_s >= 64000.0f) continue;
        half3 N_s = half3(oct_decode(gbuf_nr.sample(pt_samp, suv).rg));

        half w_sp = k_sp[abs(k)];
        half w_d = half(exp(-abs(z_s - z_c) * 2.8f));
        half nd = max(dot(N_c, N_s), 0.0h);
        half nd2 = nd * nd;
        half w = w_sp * w_d * (nd2 * nd2 * nd2);

        sum_gi += half3(ssgi_raw.sample(pt_samp, suv).rgb) * w;
        wsum += w;
    }
    return float4(float3(sum_gi / max(wsum, 1e-4h)), 1.0f);
}

// --- Pass 6: 5-Mip Energy-Conserving Jimenez Dual-Kawase HDR Bloom ---
inline float3 bloom_soft_threshold(float3 c) {
    float3 clamped = min(max(c, float3(0.0f)), float3(40.0f));
    float br = max(clamped.r, max(clamped.g, clamped.b));
    float threshold = 2.45f;
    float knee = 0.42f;
    float soft = clamp(br - threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / max(4.0f * knee, 1e-5f);
    float contrib = max(soft, br - threshold) / max(br, 1e-5f);
    return clamped * contrib;
}

inline float karis_w(float3 c) {
    float l = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    return 1.0f / (1.0f + max(l, 0.0f));
}

fragment float4 bloom_prefilter_fs(
    FsQuadOut in [[stage_in]],
    texture2d<float> src_tex [[texture(0)]],
    sampler lin_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float2 t = 1.0f / float2(max(src_tex.get_width(), 1u), max(src_tex.get_height(), 1u));

    float3 a = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2(-2.0f, -2.0f) * t).rgb);
    float3 b = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 0.0f, -2.0f) * t).rgb);
    float3 c = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 2.0f, -2.0f) * t).rgb);
    float3 d = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2(-2.0f,  0.0f) * t).rgb);
    float3 e = bloom_soft_threshold(src_tex.sample(lin_samp, uv).rgb);
    float3 f = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 2.0f,  0.0f) * t).rgb);
    float3 g = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2(-2.0f,  2.0f) * t).rgb);
    float3 h = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 0.0f,  2.0f) * t).rgb);
    float3 i = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 2.0f,  2.0f) * t).rgb);
    float3 j = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2(-1.0f, -1.0f) * t).rgb);
    float3 k = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 1.0f, -1.0f) * t).rgb);
    float3 l = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2(-1.0f,  1.0f) * t).rgb);
    float3 m = bloom_soft_threshold(src_tex.sample(lin_samp, uv + float2( 1.0f,  1.0f) * t).rgb);

    // 5-group Karis average suppresses single-pixel specular fireflies
    float3 g0 = (j + k + l + m) * 0.25f;
    float3 g1 = (a + b + d + e) * 0.25f;
    float3 g2 = (b + c + e + f) * 0.25f;
    float3 g3 = (d + e + g + h) * 0.25f;
    float3 g4 = (e + f + h + i) * 0.25f;

    float w0 = karis_w(g0) * 0.5f;
    float w1 = karis_w(g1) * 0.125f;
    float w2 = karis_w(g2) * 0.125f;
    float w3 = karis_w(g3) * 0.125f;
    float w4 = karis_w(g4) * 0.125f;
    float3 out_c = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5f);
    return float4(max(out_c, float3(0.0f)), 1.0f);
}

fragment float4 bloom_down_fs(
    FsQuadOut in [[stage_in]],
    texture2d<float> src_tex [[texture(0)]],
    sampler lin_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float2 t = 1.0f / float2(max(src_tex.get_width(), 1u), max(src_tex.get_height(), 1u));

    float3 a = src_tex.sample(lin_samp, uv + float2(-2.0f, -2.0f) * t).rgb;
    float3 b = src_tex.sample(lin_samp, uv + float2( 0.0f, -2.0f) * t).rgb;
    float3 c = src_tex.sample(lin_samp, uv + float2( 2.0f, -2.0f) * t).rgb;
    float3 d = src_tex.sample(lin_samp, uv + float2(-2.0f,  0.0f) * t).rgb;
    float3 e = src_tex.sample(lin_samp, uv).rgb;
    float3 f = src_tex.sample(lin_samp, uv + float2( 2.0f,  0.0f) * t).rgb;
    float3 g = src_tex.sample(lin_samp, uv + float2(-2.0f,  2.0f) * t).rgb;
    float3 h = src_tex.sample(lin_samp, uv + float2( 0.0f,  2.0f) * t).rgb;
    float3 i = src_tex.sample(lin_samp, uv + float2( 2.0f,  2.0f) * t).rgb;
    float3 j = src_tex.sample(lin_samp, uv + float2(-1.0f, -1.0f) * t).rgb;
    float3 k = src_tex.sample(lin_samp, uv + float2( 1.0f, -1.0f) * t).rgb;
    float3 l = src_tex.sample(lin_samp, uv + float2(-1.0f,  1.0f) * t).rgb;
    float3 m = src_tex.sample(lin_samp, uv + float2( 1.0f,  1.0f) * t).rgb;

    float3 out_c = e * 0.125f
        + (a + c + g + i) * 0.03125f
        + (b + d + f + h) * 0.0625f
        + (j + k + l + m) * 0.125f;
    return float4(max(out_c, float3(0.0f)), 1.0f);
}

fragment half4 bloom_up_fs(
    FsQuadOut in [[stage_in]],
    texture2d<half> src_tex [[texture(0)]],
    sampler lin_samp [[sampler(0)]]
) {
    float2 uv = in.uv;
    float2 ht = 0.5f / float2(max(src_tex.get_width(), 1u), max(src_tex.get_height(), 1u));
    // 4-tap bilinear Kawase tent is algebraically identical to the 9-tap Jimenez tent filter (55% fewer fetches).
    half3 s0 = src_tex.sample(lin_samp, uv + float2(-ht.x, -ht.y)).rgb;
    half3 s1 = src_tex.sample(lin_samp, uv + float2( ht.x, -ht.y)).rgb;
    half3 s2 = src_tex.sample(lin_samp, uv + float2(-ht.x,  ht.y)).rgb;
    half3 s3 = src_tex.sample(lin_samp, uv + float2( ht.x,  ht.y)).rgb;
    return half4(max((s0 + s1 + s2 + s3) * 0.25h, half3(0.0h)), 1.0h);
}

// --- Pass 7: Final Composite + AgX Punchy Tone Mapping + Vignette + Dither ---
inline float3 agx_default_contrast_approx(float3 x) {
    float3 x2 = x * x;
    float3 x4 = x2 * x2;
    return 15.5f * x4 * x2
         - 40.14f * x4 * x
         + 31.96f * x4
         - 6.868f * x2 * x
         + 0.4298f * x2
         + 0.1191f * x
         - 0.00232f;
}

inline float3 agx_punchy_tonemap(float3 col) {
    float3 v = max(col, float3(0.0f));
    // Exact Troy Sobotka AgX Inset matrix (row-wise dot products)
    v = float3(
        dot(float3(0.842479062253094f,  0.0784335999999992f, 0.0792237451477643f), v),
        dot(float3(0.0423282422610123f, 0.878468636469772f,  0.0791661274605434f), v),
        dot(float3(0.0423756549057051f, 0.0784336000000000f, 0.879142973793104f),  v)
    );
    const float min_ev = -12.47393f;
    const float max_ev =   4.026069f;
    v = clamp(log2(max(v, float3(1e-10f))), min_ev, max_ev);
    v = (v - min_ev) / (max_ev - min_ev);

    // 6th-order AgX sigmoid curve (outputs ~2.2-gamma encoded AgX space)
    v = agx_default_contrast_approx(v);

    // AgX Punchy Look (contrast power + vivid saturation)
    v = pow(max(v, float3(0.0f)), float3(1.26f));
    float luma = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
    v = luma + 1.32f * (v - luma);

    // Exact AgX Outset matrix (row-wise dot products)
    v = float3(
        dot(float3( 1.19687900512017f,   -0.0980208811401368f, -0.0990297440797205f), v),
        dot(float3(-0.0528968517574562f,  1.15190312990417f,   -0.0989611768448433f), v),
        dot(float3(-0.0529716355144438f, -0.0980434501171241f,  1.15107367264116f),   v)
    );
    // EOTF to linear Rec.709 (caller encodes exact sRGB)
    return pow(clamp(v, 0.0f, 1.0f), float3(2.2f));
}

// Radius of the blur at `z` units from the camera: nothing near the focus (`lens.x`), then more and more.
inline float lens_blur(float z, float2 lens) {
    return min(lens.y * max(abs(z - lens.x) - 0.05f * lens.x, 0.0f) / max(z, 1e-3f), 0.012f);
}

fragment float4 composite_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    constant CompositePc &pc [[buffer(3)]],
    texture2d<float> hdr_tex [[texture(0)]],
    texture2d<float> ao_tex [[texture(1)]],
    texture2d<float> bloom_tex [[texture(2)]],
    depth2d<float> depth_tex [[texture(3)]],
    texture2d<float> gbuf_nr [[texture(4)]],
    texture2d<float> ssr_tex [[texture(5)]],
    texture2d<float> ssgi_tex [[texture(6)]],
    sampler lin_samp [[sampler(0)]],
    sampler pt_samp [[sampler(1)]]
) {
    float2 uv = in.uv;
    uint pc_flags = as_type<uint>(ubo.eye_and_flags.w);
    float4 scene = hdr_tex.sample(lin_samp, uv);
    float depth = depth_tex.sample(pt_samp, uv);
    float2 lens = float2(as_type<half2>(as_type<uint>(pc.sun_uv_str.w)));
    if (lens.y > 0.0f) {
        float m23 = ubo.inv_view_proj[2].w, m33 = ubo.inv_view_proj[3].w;
        // The blur is measured in shares of the shorter side of the screen.
        float2 side = ubo.screen_params.xy / max(ubo.screen_params.x, ubo.screen_params.y);
        float pixel = max(ubo.screen_params.x, ubo.screen_params.y);
        float r0 = lens_blur(fast_view_z(depth, m23, m33, true, 1.0f), lens);
        if (r0 > 0.6f * pixel) {
            bool simple = (pc_flags & 256u) != 0u;
            int taps = simple ? 7 : 14;
            float turn = ign_noise(in.position.xy) * 6.2831853f;
            float3 sum = scene.rgb;
            float total = 1.0f;
            for (int i = 0; i < taps; i++) {
                float a = turn + float(i) * 2.3999632f;
                float d = r0 * sqrt((float(i) + 0.5f) / float(taps));
                float2 at = uv + float2(cos(a), sin(a)) * d * side;
                // What is sharp there stays there.
                float r = lens_blur(fast_view_z(depth_tex.sample(pt_samp, at), m23, m33, true, 1.0f), lens);
                float w = clamp((r - d) / pixel + 1.0f, 0.0f, 1.0f);
                sum += hdr_tex.sample(lin_samp, at).rgb * w;
                total += w;
            }
            scene.rgb = sum / total;
        }
    }
    float3 hdr = max(scene.rgb, float3(0.0f));
    float2 ao_cs = ao_tex.sample(lin_samp, uv).rg;
    float bloom_strength = clamp(ubo.atmo_gnd_amb_bloom.w, 0.0f, 2.0f);
    float3 bloom = (bloom_strength > 0.001f) ? max(bloom_tex.sample(lin_samp, uv).rgb, float3(0.0f)) : float3(0.0f);

    bool sky_on = ubo.atmo_sky_params.x > 0.5f;
    float3 sun_dir = safe_normalize(ubo.atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
    float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0f);

    bool has_ssgi = (pc_flags & 512u) == 0u;
    bool has_ssr  = (pc_flags & 1024u) == 0u;

    // Apply sharpened GTAO + 6-tap contact shadows + denoised SSGI bounce + denoised SSR reflections
    if (depth < 0.9999f) {
        float lum = dot(hdr, float3(0.2126f, 0.7152f, 0.0722f));
        float ao_curved = pow(clamp(ao_cs.r, 0.0f, 1.0f), 1.85f);
        float ao_weight = mix(0.92f, 0.06f, smoothstep(1.2f, 4.8f, lum));
        float cs_weight = mix(0.90f, 0.06f, smoothstep(1.4f, 5.0f, lum));
        hdr *= mix(1.0f, mix(1.0f, ao_curved, ao_weight) * mix(1.0f, ao_cs.g, cs_weight), clamp(scene.a, 0.0f, 1.0f));

        if (has_ssgi || has_ssr) {
            float4 nr = gbuf_nr.sample(pt_samp, uv);
            float roughness = nr.b;
            float refl_mask = nr.a;

            if (has_ssgi) {
                float3 ssgi = max(ssgi_tex.sample(lin_samp, uv).rgb, float3(0.0f));
                float hl_damp = mix(1.0f, 0.25f, smoothstep(0.8f, 3.2f, lum));
                float gi_mat_w = 1.0f - clamp(refl_mask, 0.0f, 1.0f) * 0.85f;
                float gh_c = (sky_on && sun_int > 0.25f && sun_dir.y < 0.36f)
                    ? (smoothstep(0.36f, 0.14f, sun_dir.y) * smoothstep(0.25f, 0.85f, sun_int))
                    : 0.0f;
                float3 gi_tint = mix(float3(1.0f), float3(0.54f, 0.76f, 1.32f), gh_c * (1.0f - smoothstep(0.10f, 0.55f, lum)));
                float ssgi_strength = mix(0.28f, 0.42f, smoothstep(0.15f, 1.2f, sun_int)) * mix(1.0f, 0.48f, gh_c);
                hdr += ssgi * gi_tint * (ssgi_strength * gi_mat_w * hl_damp * mix(0.45f, 1.0f, ao_curved));
            }

            if (has_ssr && refl_mask > 0.02f && roughness < 0.42f) {
                float4 ssr = ssr_tex.sample(lin_samp, uv);
                if (ssr.a > 0.005f) {
                    float3 N = oct_decode(nr.rg);
                    float3 P = reconstruct_world_pos(uv, depth, ubo);
                    float3 V = safe_normalize(ubo.eye_and_flags.xyz - P, float3(0.0f, 0.0f, 1.0f));
                    float NdotV = max(dot(N, V), 1e-4f);
                    float3 ssr_col = max(ssr.rgb, float3(0.0f));
                    float fresnel_w;
                    if (refl_mask > 0.78f && roughness < 0.08f) {
                        float om = 1.0f - NdotV;
                        fresnel_w = clamp(mix(0.64f, 0.96f, om * om), 0.64f, 0.96f);
                    } else if (refl_mask >= 0.60f) {
                        float metal_f = (refl_mask - 0.60f) * 2.5f;
                        fresnel_w = mix(0.45f, 0.90f, pow(1.0f - NdotV, 2.8f)) * smoothstep(0.42f, 0.04f, roughness) * mix(0.65f, 1.0f, metal_f);
                        float satin_t = smoothstep(0.06f, 0.14f, roughness);
                        if (satin_t > 0.01f) {
                            float3 c_tint = clamp(hdr / max(max(hdr.r, max(hdr.g, hdr.b)), 0.04f), float3(0.35f), float3(1.0f));
                            ssr_col = mix(ssr_col, ssr_col * mix(float3(1.0f), c_tint, 0.65f), satin_t);
                        }
                    } else {
                        float diel_s = clamp(refl_mask * 2.0f, 0.0f, 1.0f);
                        fresnel_w = clamp(0.14f + 0.80f * pow(1.0f - NdotV, 3.5f), 0.14f, 0.88f) * diel_s;
                    }
                    hdr = mix(hdr, ssr_col, clamp(ssr.a * fresnel_w, 0.0f, 0.95f));
                }
            }
        }
    }

    // Subtle Golden Hour 12-tap radial crepuscular god-rays (sun_uv precomputed once on CPU!)
    if (pc.sun_uv_str.z > 0.001f) {
        float ray_depth_mask = 1.0f;
        if (depth < 0.9999f) {
            float m23 = ubo.inv_view_proj[2].w;
            float m33 = ubo.inv_view_proj[3].w;
            float cam_dist_ray = fast_view_z(depth, m23, m33, abs(m23) > 1e-6f, 100.0f);
            ray_depth_mask = mix(0.06f, 1.0f, smoothstep(11.5f, 20.0f, cam_dist_ray));
        }
        float2 delta_uv = pc.sun_uv_str.xy - uv;
        float ray_len = length(delta_uv);
        float2 step_uv = delta_uv * (min(ray_len, 0.85f) / max(ray_len, 1e-4f)) * (1.0f / 12.0f);
        float jitter = ign_noise(in.position.xy);
        float2 sample_uv = uv + step_uv * jitter;
        float illum_decay = 1.0f;
        float shaft_acc = 0.0f;
        for (int s = 0; s < 12; s++) {
            if (sample_uv.x >= 0.0f && sample_uv.x <= 1.0f && sample_uv.y >= 0.0f && sample_uv.y <= 1.0f) {
                float sd = depth_tex.sample(pt_samp, sample_uv);
                if (sd >= 0.9999f) {
                    float2 e2 = min(sample_uv, 1.0f - sample_uv);
                    float ef = smoothstep(0.0f, 0.06f, min(e2.x, e2.y));
                    shaft_acc += illum_decay * ef;
                }
            }
            sample_uv += step_uv;
            illum_decay *= 0.86f;
        }
        float shaft = shaft_acc * (1.0f / 5.26f);
        float radial_env = exp(-ray_len * 1.45f);
        float3 ray_col = ubo.atmo_sun_col_size.rgb * float3(1.12f, 0.86f, 0.62f);
        hdr += ray_col * (shaft * radial_env * ray_depth_mask * pc.sun_uv_str.z * 0.32f);
    }

    float day_exp = mix(1.0f, 1.12f, smoothstep(1.5f, 5.0f, sun_int) * smoothstep(0.22f, 0.48f, sun_dir.y));
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05f) * day_exp;
    hdr += bloom * (0.072f * bloom_strength);

    // Subtle optical edge chromatic aberration (reuses already-fetched `scene.rb`, saving 2 full-res fetches)
    float2 rad_dir = uv - 0.5f;
    float rad2 = dot(rad_dir, rad_dir);
    if (rad2 > 0.03f && !(lens.y > 0.0f)) {
        float2 ca_off = rad_dir * (0.70f * rad2) * ubo.screen_params.xy;
        float dr = max(hdr_tex.sample(lin_samp, uv + ca_off).r, 0.0f) - max(scene.r, 0.0f);
        float db = max(hdr_tex.sample(lin_samp, uv - ca_off).b, 0.0f) - max(scene.b, 0.0f);
        hdr.r = max(hdr.r + dr * 0.55f, 0.0f);
        hdr.b = max(hdr.b + db * 0.55f, 0.0f);
    }

    float3 lin = agx_punchy_tonemap(hdr * exposure);
    float3 srgb = linear_to_srgb(lin);

    float2 vc = uv * 2.0f - 1.0f;
    float vig = clamp(1.0f - 0.10f * dot(vc, vc), 0.78f, 1.0f);
    srgb *= vig;

    float srgb_luma = dot(srgb, float3(0.2126f, 0.7152f, 0.0722f));
    float grain_env = smoothstep(0.02f, 0.25f, srgb_luma) * (1.0f - smoothstep(0.78f, 0.98f, srgb_luma));
    float grain = (ign_noise(in.position.xy + float2(ubo.atmo_sky_params.z * 37.0f, 11.3f)) - 0.5f) * 0.010f * grain_env;
    float n1 = ign_noise(in.position.xy);
    float n2 = ign_noise(in.position.xy + float2(13.7f, 29.3f));
    float dither = (n1 + n2 - 1.0f) / 255.0f;
    srgb = clamp(srgb + grain + dither, 0.0f, 1.0f);

    return float4(srgb, 1.0f);
}
)MSL";

// --- Water: the shared source becomes the methods of WaterFx ---
static NSString *const kWaterMslPrelude = @R"MSL(
struct WaterUbo {
    float4 v[52];
};

struct WaterVsOut {
    float4 position [[position]];
    float3 world_pos;
    float2 rest_xz;
    float rim;
    uint flags [[flat]];
};

#define vec2 float2
#define vec3 float3
#define vec4 float4
#define inversesqrt rsqrt
#define OUT(T) thread T &
#define INOUT(T) thread T &
#define DFDX(v) dfdx(v)
#define DFDY(v) dfdy(v)
#define WP(i) (uw->v[i])
#define FRAME(name) (ubo->name)
#define DETAIL_GRAD(uv, gx, gy) t_detail.sample(s_repeat, uv, gradient2d(gx, gy))
#define MAP_TEX(uv) t_map.sample(s_clamp, uv, level(0.0f))
#define FIELD_TEX(uv) t_field.sample(s_clamp, uv, level(0.0f))
#define FOAM_TEX(uv) t_foam.sample(s_clamp, uv, level(0.0f))
#define TRAIL_TEX(uv) t_trail.sample(s_clamp, uv, level(0.0f))
#define SCENE_AT(uv) scene_at(uv)
#define SCENE_HERE() scene_here()
#define MIRROR_TEX(uv) t_mirror.sample(s_clamp, uv, level(0.0f)).rgb
#define PROJECT(p) project_uv(p)
#define PROJECT_FLAT(p) project_uv(p)
#define SHADOW_DEPTH(uv) t_shadow.sample(s_shadow, uv)
#define SHADOW_TURN (ign_noise(pixel) * 6.2831853f)
#define SHADOWS_ON ((flags & 8u) != 0u)
#define SIMPLE_SHADING ((flags & 2u) != 0u)
#define SKY_REFLECTION(R, rough) sky_reflection(R, rough)
#define SCENERY_REFLECTION(dir, lod) t_env.sample(s_env, dir, level(lod)).rgb

struct WaterFx {
    constant FrameUbo *ubo;
    constant WaterUbo *uw;
    texture2d<float> t_detail;
    texture2d<float> t_map;
    texture2d<float> t_field;
    texture2d<float> t_foam;
    texture2d<float> t_trail;
    texture2d<float> t_scene;
    texture2d<float> t_mirror;
    texturecube<float> t_env;
    sampler s_repeat;
    sampler s_clamp;
    sampler s_env;
    depth2d<float> t_shadow;
    sampler s_shadow;
    float2 pixel;
    uint flags;

    float3 sky_reflection(float3 R, float rough) {
        float3 sun_L = safe_normalize(ubo->atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
        float3 moon_L = safe_normalize(ubo->atmo_moon_dir_int.xyz, -sun_L);
        return eval_sky_reflection(*ubo, R, rough, sun_L, max(ubo->atmo_sun_dir_int.w, 0.0f),
                                   moon_L, max(ubo->atmo_moon_dir_int.w, 0.0f));
    }

    float2 project_uv(float3 p) {
        float4 clip = ubo->view_proj * float4(p, 1.0f);
        return clip.xy / max(clip.w, 1e-3f) * 0.5f + 0.5f;
    }

    // One texel: a blend across an outline would invent a height that nothing has.
    float4 scene_at(float2 uv) {
        int2 size = int2(int(t_scene.get_width()), int(t_scene.get_height()));
        return t_scene.read(uint2(clamp(int2(uv * float2(size)), int2(0), size - 1)));
    }

    float4 scene_here() {
        int2 size = int2(int(t_scene.get_width()), int(t_scene.get_height()));
        return t_scene.read(uint2(clamp(int2(pixel), int2(0), size - 1)));
    }
)MSL";

static NSString *const kWaterMslEntry = @R"MSL(
};

vertex WaterVsOut water_vs(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device VertexIn *verts [[buffer(0)]],
    const device InstanceIn *insts [[buffer(1)]],
    constant FrameUbo &ubo [[buffer(2)]],
    constant WaterUbo &uw [[buffer(3)]],
    texture2d<float> t_map [[texture(7)]],
    texture2d<float> t_field [[texture(8)]],
    texturecube<float> t_env [[texture(3)]],
    sampler s_clamp [[sampler(5)]]
) {
    WaterFx fx = { &ubo, &uw, t_map, t_map, t_field, t_map, t_map, t_map, t_map, t_env, s_clamp, s_clamp, s_clamp };
    VertexIn v = verts[vid];
    InstanceIn ins = insts[iid];
    float3 wp = float3(ins.pos) + float3(v.pos) * float3(ins.scale);
    WaterVsOut o;
    o.rest_xz = wp.xz + fx.w_origin();
    // The mesh stores the distance between its vertices in uv.x, and in uv.y the share of the waves that
    // is missing.
    wp.y += fx.w_height(o.rest_xz, v.uv[0] * ins.scale[0]) * (1.0 - v.uv[1]);
    o.world_pos = wp;
    o.rim = v.uv[1];
    o.flags = as_type<uint>(ubo.eye_and_flags.w) & 0xFFu;
    float4 clip = ubo.view_proj * float4(wp, 1.0f);
    clip.y = -clip.y;
    o.position = clip;
    return o;
}

fragment MainFsOut water_fs(
    WaterVsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    constant WaterUbo &uw [[buffer(3)]],
    depth2d<float> shadow_map [[texture(0)]],
    texturecube<float> t_env [[texture(3)]],
    texture2d<float> t_detail [[texture(6)]],
    texture2d<float> t_map [[texture(7)]],
    texture2d<float> t_field [[texture(8)]],
    texture2d<float> t_foam [[texture(9)]],
    texture2d<float> t_trail [[texture(10)]],
    texture2d<float> t_scene [[texture(11)]],
    texture2d<float> t_mirror [[texture(12)]],
    sampler shadow_samp [[sampler(0)]],
    sampler s_env [[sampler(2)]],
    sampler s_repeat [[sampler(3)]],
    sampler s_clamp [[sampler(5)]]
) {
    WaterFx fx = { &ubo, &uw, t_detail, t_map, t_field, t_foam, t_trail, t_scene, t_mirror, t_env, s_repeat, s_clamp, s_env,
                   shadow_map, shadow_samp, in.position.xy, in.flags };
    float shadow = fx.w_surface_shadow(in.world_pos);
    float4 color;
    float3 N;
    float2 rr;
    fx.w_surface(in.world_pos, in.rest_xz, in.rim, ubo.eye_and_flags.xyz, shadow, color, N, rr);
    MainFsOut o;
    o.hdr = color;
    o.nr = float4(oct_encode(N), rr.x, rr.y);
    return o;
}

// Copies the lit opaque scene for the water to look through. The alpha channel takes the world
// height of each pixel: it says how far below the surface a thing lies, whatever the view.
fragment float4 scene_copy_fs(
    FsQuadOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> t_depth [[texture(0)]],
    texture2d<float> t_hdr [[texture(1)]]
) {
    uint2 at = uint2(in.position.xy);
    float depth = t_depth.read(at);
    float3 hdr = t_hdr.read(at).rgb;
    float2 ndc = in.position.xy * ubo.screen_params.xy * 2.0f - 1.0f;
    float4 world = ubo.inv_view_proj * float4(ndc, depth, 1.0f);
    // The sky counts as far above the water, so nothing bends it below the surface.
    return float4(hdr, depth >= 0.99999f ? 1000.0f : clamp(world.y / world.w, -500.0f, 500.0f));
}

fragment MainFsOut shore_fs(
    VsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    constant WaterUbo &uw [[buffer(3)]],
    depth2d<float> shadow_map [[texture(0)]],
    texture2d<float> albedo_tex [[texture(1)]],
    texturecube<float> t_env [[texture(3)]],
    texture2d<float> t_detail [[texture(6)]],
    texture2d<float> t_map [[texture(7)]],
    texture2d<float> t_field [[texture(8)]],
    texture2d<float> t_foam [[texture(9)]],
    texture2d<float> t_trail [[texture(10)]],
    texture2d<float> t_scene [[texture(11)]],
    texture2d<float> t_mirror [[texture(12)]],
    sampler shadow_samp [[sampler(0)]],
    sampler linear_samp [[sampler(1)]],
    sampler s_env [[sampler(2)]],
    sampler s_repeat [[sampler(3)]],
    sampler s_clamp [[sampler(5)]]
) {
    WaterFx fx = { &ubo, &uw, t_detail, t_map, t_field, t_foam, t_trail, t_scene, t_mirror, t_env, s_repeat, s_clamp, s_env,
                   shadow_map, shadow_samp, in.position.xy, in.flags };
    float3 N = normalize(in.world_normal);
    float shadow = in.world_pos.y < fx.w_level()
        ? fx.w_bed_shadow(in.world_pos, max(N.y, 0.0f))
        : sample_shadow_pcss(in.light_clip, max(N.y, 0.0f), in.flags, in.position.xy, shadow_map, shadow_samp);
    float3 albedo = in.base_color.rgb * albedo_tex.sample(linear_samp, in.uv).rgb;
    float2 rr;
    float3 lit = fx.w_shore(in.world_pos, N, albedo, ubo.eye_and_flags.xyz, shadow, rr);
    MainFsOut o;
    o.hdr = float4(lit, 1.0f);
    o.nr = float4(oct_encode(N), rr.x, rr.y);
    return o;
}
)MSL";


typedef struct MeshBuilder {
    Scene3DVertex *verts;
    uint32_t v_len, v_cap;
    uint16_t *inds;
    uint32_t i_len, i_cap;
} MeshBuilder;

static void mb_v(MeshBuilder *mb, float px, float py, float pz, float nx, float ny, float nz, float u, float v) {
    if (mb->v_len >= mb->v_cap) {
        mb->v_cap = mb->v_cap ? mb->v_cap * 2u : 512u;
        mb->verts = realloc(mb->verts, (size_t)mb->v_cap * sizeof(Scene3DVertex));
    }
    mb->verts[mb->v_len++] = (Scene3DVertex){ { px, py, pz }, { nx, ny, nz }, { u, v } };
}
static void mb_i(MeshBuilder *mb, uint16_t a, uint16_t b, uint16_t c) {
    if (mb->i_len + 3u > mb->i_cap) {
        mb->i_cap = mb->i_cap ? mb->i_cap * 2u : 1024u;
        while (mb->i_cap < mb->i_len + 3u) mb->i_cap *= 2u;
        mb->inds = realloc(mb->inds, (size_t)mb->i_cap * sizeof(uint16_t));
    }
    mb->inds[mb->i_len++] = a; mb->inds[mb->i_len++] = b; mb->inds[mb->i_len++] = c;
}

static void build_builtins(MeshBuilder *mb, MeshRange out[3]) {
    // Box
    out[0].vertex_offset = (int32_t)mb->v_len; out[0].first_index = mb->i_len;
    static const float faces[6][15] = {
        {  0,  0,  1,  -1,-1, 1,   1,-1, 1,   1, 1, 1,  -1, 1, 1 },
        {  0,  0, -1,   1,-1,-1,  -1,-1,-1,  -1, 1,-1,   1, 1,-1 },
        {  1,  0,  0,   1,-1, 1,   1,-1,-1,   1, 1,-1,   1, 1, 1 },
        { -1,  0,  0,  -1,-1,-1,  -1,-1, 1,  -1, 1, 1,  -1, 1,-1 },
        {  0,  1,  0,  -1, 1, 1,   1, 1, 1,   1, 1,-1,  -1, 1,-1 },
        {  0, -1,  0,  -1,-1,-1,   1,-1,-1,   1,-1, 1,  -1,-1, 1 },
    };
    static const float uvs[4][2] = { {0, 1}, {1, 1}, {1, 0}, {0, 0} };
    for (uint32_t f = 0u; f < 6u; f++) {
        uint16_t base = (uint16_t)(f * 4u);
        for (uint32_t c = 0u; c < 4u; c++) {
            mb_v(mb, faces[f][3+c*3], faces[f][4+c*3], faces[f][5+c*3], faces[f][0], faces[f][1], faces[f][2], uvs[c][0], uvs[c][1]);
        }
        mb_i(mb, base, base+1, base+2); mb_i(mb, base, base+2, base+3);
    }
    out[0].index_count = mb->i_len - out[0].first_index;

    // Sphere
    out[1].vertex_offset = (int32_t)mb->v_len; out[1].first_index = mb->i_len;
    const uint32_t rings = 12u, segs = 20u;
    const float pi = 3.14159265358979323846f;
    for (uint32_t r = 0u; r <= rings; r++) {
        float v = (float)r / (float)rings, phi = pi * v, y = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs, th = 2.0f * pi * u;
            mb_v(mb, sr*cosf(th), y, sr*sinf(th), sr*cosf(th), y, sr*sinf(th), u, v);
        }
    }
    for (uint32_t r = 0u; r < rings; r++) {
        for (uint32_t s = 0u; s < segs; s++) {
            uint16_t a = r*(segs+1)+s, b = (r+1)*(segs+1)+s, c = b+1, d = a+1;
            mb_i(mb, a, c, b); mb_i(mb, a, d, c);
        }
    }
    out[1].index_count = mb->i_len - out[1].first_index;

    // Capsule
    out[2].vertex_offset = (int32_t)mb->v_len; out[2].first_index = mb->i_len;
    const uint32_t hemi = 6u;
    for (uint32_t r = 0u; r <= hemi; r++) {
        float phi = 0.5f * pi * (float)r / (float)hemi, ny = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs, th = 2.0f * pi * u;
            mb_v(mb, sr*cosf(th), 1.0f + ny, sr*sinf(th), sr*cosf(th), ny, sr*sinf(th), u, 0.25f*(float)r/(float)hemi);
        }
    }
    for (uint32_t r = 0u; r <= hemi; r++) {
        float phi = 0.5f * pi + 0.5f * pi * (float)r / (float)hemi, ny = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs, th = 2.0f * pi * u;
            mb_v(mb, sr*cosf(th), -1.0f + ny, sr*sinf(th), sr*cosf(th), ny, sr*sinf(th), u, 0.75f + 0.25f*(float)r/(float)hemi);
        }
    }
    uint32_t tr = (hemi + 1u) * 2u - 1u;
    for (uint32_t r = 0u; r < tr; r++) {
        for (uint32_t s = 0u; s < segs; s++) {
            uint16_t a = r*(segs+1)+s, b = (r+1)*(segs+1)+s, c = b+1, d = a+1;
            mb_i(mb, a, c, b); mb_i(mb, a, d, c);
        }
    }
    out[2].index_count = mb->i_len - out[2].first_index;
}

typedef struct PointShadowUbo {
    float face_vp[16];
    float light_pos_skip[4];
} PointShadowUbo;

typedef struct PrefilterUbo {
    uint32_t face;
    float roughness;
    float mip_idx;
    float pad;
} PrefilterUbo;

static void build_light_vp(const float light_dir[3], bool outdoor, const Scene3DInstance *insts, uint32_t count, float out[16]) {
    float lx = light_dir[0], ly = light_dir[1], lz = light_dir[2];
    float len = sqrtf(lx*lx + ly*ly + lz*lz);
    if (len < 1e-4f) { lx = 0.46f; ly = 0.82f; lz = 0.34f; len = sqrtf(lx*lx+ly*ly+lz*lz); }
    lx /= len; ly /= len; lz /= len;

    float half, cx, cy, cz, dist, zn, zf;
    if (outdoor) {
        half = 11.5f;
        cx = 0.0f; cy = 1.5f; cz = 0.0f;
        dist = half * 2.0f;
        zn = 1.0f;
        zf = half * 4.2f;
    } else {
        half = 26.0f;
        for (uint32_t i = 0u; i < count; i++) {
            if ((insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) == 0u ||
                (insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
            float r = hypotf(insts[i].pos[0], insts[i].pos[2]) +
                fmaxf(insts[i].scale[0], fmaxf(insts[i].scale[1], insts[i].scale[2])) + 2.0f;
            if (r > half) half = r;
        }
        if (half > 48.0f) half = 48.0f;
        cx = 0.0f; cy = 1.0f; cz = 0.0f;
        dist = half * 1.75f;
        zn = 1.0f;
        zf = half * 3.6f;
    }

    float ex = cx + lx*dist, ey = cy + ly*dist, ez = cz + lz*dist;
    float fx = -lx, fy = -ly, fz = -lz;
    float upx = 0.0f, upy = 1.0f, upz = 0.0f;
    if (fabsf(fy) > 0.95f) { upy = 0.0f; upz = 1.0f; }
    float sx = fy*upz - fz*upy, sy = fz*upx - fx*upz, sz = fx*upy - fy*upx;
    float sl = sqrtf(sx*sx + sy*sy + sz*sz);
    sx /= sl; sy /= sl; sz /= sl;
    float ux = sy*fz - sz*fy, uy = sz*fx - sx*fz, uz = sx*fy - sy*fx;
    float v[16] = {
        sx, ux, -fx, 0, sy, uy, -fy, 0, sz, uz, -fz, 0,
        -(sx*ex+sy*ey+sz*ez), -(ux*ex+uy*ey+uz*ez), (fx*ex+fy*ey+fz*ez), 1
    };
    float p[16] = {
        1.0f/half, 0, 0, 0,
        0, -1.0f/half, 0, 0,
        0, 0, -1.0f/(zf-zn), 0,
        0, 0, -zn/(zf-zn), 1
    };
    for (int col = 0; col < 4; col++)
        for (int row = 0; row < 4; row++) {
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) sum += p[k*4+row] * v[col*4+k];
            out[col*4+row] = sum;
        }
}

static void build_point_face_vp(const float pos[3], uint32_t face, float zn, float zf, float out[16]) {
    static const float kR[6][3] = {
        {  0, 0,  1 }, {  0, 0, -1 }, { 1, 0,  0 }, { 1, 0,  0 }, { -1, 0, 0 }, { 1, 0,  0 }
    };
    static const float kU[6][3] = {
        {  0, 1,  0 }, {  0, 1,  0 }, { 0, 0,  1 }, { 0, 0, -1 }, {  0, 1, 0 }, { 0, 1,  0 }
    };
    static const float kF[6][3] = {
        {  1, 0,  0 }, { -1, 0,  0 }, { 0, 1,  0 }, { 0,-1,  0 }, {  0, 0, 1 }, { 0, 0, -1 }
    };
    const float *r = kR[face];
    const float *u = kU[face];
    const float *f = kF[face];
    float A = zf / (zf - zn);
    float B = -(zf * zn) / (zf - zn);
    float dr = -(r[0]*pos[0] + r[1]*pos[1] + r[2]*pos[2]);
    float du = -(u[0]*pos[0] + u[1]*pos[1] + u[2]*pos[2]);
    float df = -(f[0]*pos[0] + f[1]*pos[1] + f[2]*pos[2]);
    // Column-major Metal Y-up NDC directly (for pt_shadow_vs)
    out[0]  = r[0];     out[1]  = u[0];     out[2]  = A * f[0];       out[3]  = f[0];
    out[4]  = r[1];     out[5]  = u[1];     out[6]  = A * f[1];       out[7]  = f[1];
    out[8]  = r[2];     out[9]  = u[2];     out[10] = A * f[2];       out[11] = f[2];
    out[12] = dr;       out[13] = du;       out[14] = A * df + B;     out[15] = df;
}

static void build_env_cube_vp(const float pos[3], uint32_t face, float zn, float zf, float out[16]) {
    // Metal texturecube left-handed face bases in Vulkan Y-down clip space (matching main_vs & sky_fs)
    static const float kR[6][3] = {
        {  0, 0, -1 }, {  0, 0,  1 }, { 1, 0,  0 }, { 1, 0,  0 }, { 1, 0, 0 }, { -1, 0,  0 }
    };
    static const float kU[6][3] = {
        {  0, 1,  0 }, {  0, 1,  0 }, { 0, 0, -1 }, { 0, 0,  1 }, { 0, 1, 0 }, {  0, 1,  0 }
    };
    static const float kF[6][3] = {
        {  1, 0,  0 }, { -1, 0,  0 }, { 0, 1,  0 }, { 0,-1,  0 }, { 0, 0, 1 }, {  0, 0, -1 }
    };
    const float *r = kR[face];
    const float *u = kU[face];
    const float *f = kF[face];
    float A = zf / (zf - zn);
    float B = -(zf * zn) / (zf - zn);
    float dr = -(r[0]*pos[0] + r[1]*pos[1] + r[2]*pos[2]);
    float du =  (u[0]*pos[0] + u[1]*pos[1] + u[2]*pos[2]);
    float df = -(f[0]*pos[0] + f[1]*pos[1] + f[2]*pos[2]);
    out[0]  = r[0];     out[1]  = -u[0];    out[2]  = A * f[0];       out[3]  = f[0];
    out[4]  = r[1];     out[5]  = -u[1];    out[6]  = A * f[1];       out[7]  = f[1];
    out[8]  = r[2];     out[9]  = -u[2];    out[10] = A * f[2];       out[11] = f[2];
    out[12] = dr;       out[13] = du;       out[14] = A * df + B;     out[15] = df;
}

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLRenderPipelineState> g_sky_pipe = nil;
static id<MTLRenderPipelineState> g_pipe = nil;
static id<MTLRenderPipelineState> g_pipe_simple = nil;
static id<MTLRenderPipelineState> g_pipe_unlit = nil;
static id<MTLRenderPipelineState> g_pipe_pbr = nil;
static id<MTLRenderPipelineState> g_pipe_pbr_scanned = nil;
static id<MTLRenderPipelineState> g_pipe_alpha = nil;
static id<MTLRenderPipelineState> g_pipe_alpha_unlit = nil;
static id<MTLRenderPipelineState> g_shadow_pipe = nil;
static id<MTLRenderPipelineState> g_pt_shadow_pipe = nil;
static id<MTLRenderPipelineState> g_prefilter_pipe = nil;
static id<MTLRenderPipelineState> g_gtao_pipe = nil;
static id<MTLRenderPipelineState> g_gtao_blur_pipe = nil;
static id<MTLRenderPipelineState> g_half_hz_pipe = nil;
static id<MTLRenderPipelineState> g_ssr_pipe = nil;
static id<MTLRenderPipelineState> g_ssr_blur_pipe = nil;
static id<MTLRenderPipelineState> g_ssgi_pipe = nil;
static id<MTLRenderPipelineState> g_ssgi_blur_pipe = nil;
static id<MTLRenderPipelineState> g_bloom_prefilter_pipe = nil;
static id<MTLRenderPipelineState> g_bloom_down_pipe = nil;
static id<MTLRenderPipelineState> g_bloom_up_pipe = nil;
static id<MTLRenderPipelineState> g_composite_pipe = nil;
static id<MTLDepthStencilState> g_ds_sky = nil;
static id<MTLDepthStencilState> g_ds = nil;
static id<MTLDepthStencilState> g_ds_alpha = nil;
static id<MTLRenderPipelineState> g_pipe_shore = nil;
static id<MTLRenderPipelineState> g_pipe_water = nil;
static id<MTLRenderPipelineState> g_scene_copy_pipe = nil;
static id<MTLTexture> g_water_tex[SCENE3D_WATER_TEXTURES];
static uint64_t g_water_tex_gen[SCENE3D_WATER_TEXTURES];
static id<MTLSamplerState> g_linear_samp = nil;
static id<MTLSamplerState> g_clamp_linear_samp = nil;
static id<MTLSamplerState> g_shadow_samp = nil;
static id<MTLSamplerState> g_cube_samp = nil;
static id<MTLSamplerState> g_pbr_samp = nil;
static id<MTLSamplerState> g_sky_noise_samp = nil;
static id<MTLTexture> g_sky_noise_3d = nil;
static id<MTLTexture> g_sky_noise_2d = nil;
static id<MTLBuffer> g_builtin_vb = nil;
static id<MTLBuffer> g_builtin_ib = nil;
static MeshRange g_builtin[3];
static id<MTLBuffer> g_inst_buf = nil;
static id<MTLBuffer> g_mirror_inst_buf = nil;
static id<MTLBuffer> g_readback_buf = nil;
static size_t g_readback_cap = 0u;
static id<MTLTexture> g_shadow_tex = nil;
static id<MTLTexture> g_pt_shadow_tex = nil;
static id<MTLTexture> g_env_raw_cube = nil;
static id<MTLTexture> g_env_cube = nil;
static id<MTLTexture> g_env_depth = nil;
static id<MTLTexture> g_env_nr_dummy = nil;
static id<MTLTexture> g_pbr_albedo_arr = nil;
static id<MTLTexture> g_pbr_ormh_arr = nil;
static bool g_pbr_arr_inited = false;
static uint32_t g_pbr_albedo_mask = 0u;
static uint32_t g_pbr_ormh_mask = 0u;
static uint32_t g_pbr_layer_mask = 0u;
static id<MTLTexture> g_hdr_tex = nil;
static id<MTLTexture> g_gbuf_nr_tex = nil;
static id<MTLTexture> g_depth_tex = nil;
static id<MTLTexture> g_ao_raw_tex = nil;
static id<MTLTexture> g_ao_blur_tex = nil;
static id<MTLTexture> g_half_hz_tex = nil;
static id<MTLTexture> g_ssr_tex = nil;
static id<MTLTexture> g_ssr_blur_tex = nil;
static id<MTLTexture> g_ssgi_tex = nil;
static id<MTLTexture> g_ssgi_blur_tex = nil;
static id<MTLTexture> g_bloom_tex[BLOOM_MIPS];
static id<MTLTexture> g_color_tex = nil;
static uint32_t g_rt_w = 0u, g_rt_h = 0u;
static id<MTLBuffer> g_mesh_vb[SCENE3D_MAX_MESHES];
static id<MTLBuffer> g_mesh_ib[SCENE3D_MAX_MESHES];
static uint32_t g_mesh_ic[SCENE3D_MAX_MESHES];
static uint64_t g_mesh_gen[SCENE3D_MAX_MESHES];
static id<MTLTexture> g_tex[SCENE3D_MAX_TEXTURES];
static uint64_t g_tex_gen[SCENE3D_MAX_TEXTURES];

static id<MTLRenderPipelineState> make_fs_pipe(id<MTLLibrary> lib, NSString *fragName, MTLPixelFormat fmt, bool additive) {
    NSError *err = nil;
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"fs_quad_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:fragName];
    pd.colorAttachments[0].pixelFormat = fmt;
    if (additive) {
        pd.colorAttachments[0].blendingEnabled = YES;
        pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
        pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
        pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
        pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    }
    id<MTLRenderPipelineState> p = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!p && err) {
        fprintf(stderr, "scene3d_mac: pipeline %s failed: %s\n", [fragName UTF8String], [[err localizedDescription] UTF8String]);
    }
    return p;
}

static bool ensure_metal(void) {
    if (g_dev) return true;
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) return false;
    g_queue = [g_dev newCommandQueue];
    NSError *err = nil;
    NSString *src = [@[kMetalSrc, kWaterMslPrelude, kWaterSharedMsl, kWaterMslEntry] componentsJoinedByString:@"\n"];
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        if (err) fprintf(stderr, "scene3d_mac: shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
        return false;
    }

    MTLFunctionConstantValues *cv0 = [MTLFunctionConstantValues new];
    uint32_t m0 = 0u, m1 = 1u, m2 = 2u, m3 = 3u, m4 = 4u;
    [cv0 setConstantValue:&m0 type:MTLDataTypeUInt atIndex:0];
    MTLFunctionConstantValues *cv1 = [MTLFunctionConstantValues new];
    [cv1 setConstantValue:&m1 type:MTLDataTypeUInt atIndex:0];
    MTLFunctionConstantValues *cv2 = [MTLFunctionConstantValues new];
    [cv2 setConstantValue:&m2 type:MTLDataTypeUInt atIndex:0];
    MTLFunctionConstantValues *cv3 = [MTLFunctionConstantValues new];
    [cv3 setConstantValue:&m3 type:MTLDataTypeUInt atIndex:0];
    MTLFunctionConstantValues *cv4 = [MTLFunctionConstantValues new];
    [cv4 setConstantValue:&m4 type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fs_full = [lib newFunctionWithName:@"main_fs" constantValues:cv0 error:&err];
    id<MTLFunction> fs_simple = [lib newFunctionWithName:@"main_fs" constantValues:cv1 error:&err];
    id<MTLFunction> fs_unlit = [lib newFunctionWithName:@"main_fs" constantValues:cv2 error:&err];
    id<MTLFunction> fs_pbr = [lib newFunctionWithName:@"main_fs" constantValues:cv3 error:&err];
    id<MTLFunction> fs_pbr_scanned = [lib newFunctionWithName:@"main_fs" constantValues:cv4 error:&err];
    if (!fs_full || !fs_simple || !fs_unlit || !fs_pbr || !fs_pbr_scanned) return false;

    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"main_vs"];
    pd.fragmentFunction = fs_full;
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    pd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = fs_simple;
    g_pipe_simple = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = fs_unlit;
    g_pipe_unlit = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = fs_pbr;
    g_pipe_pbr = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    pd.fragmentFunction = fs_pbr_scanned;
    g_pipe_pbr_scanned = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!g_pipe || !g_pipe_simple || !g_pipe_unlit || !g_pipe_pbr || !g_pipe_pbr_scanned) return false;

    MTLRenderPipelineDescriptor *apd = [MTLRenderPipelineDescriptor new];
    apd.vertexFunction = pd.vertexFunction;
    apd.fragmentFunction = fs_full;
    apd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    apd.colorAttachments[0].blendingEnabled = YES;
    apd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    apd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    apd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    apd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    // The target's alpha is how much of the solid surface still shows, for the final pass.
    apd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    apd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    apd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    apd.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
    apd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe_alpha = [g_dev newRenderPipelineStateWithDescriptor:apd error:&err];
    apd.fragmentFunction = fs_unlit;
    g_pipe_alpha_unlit = [g_dev newRenderPipelineStateWithDescriptor:apd error:&err];
    if (!g_pipe_alpha || !g_pipe_alpha_unlit) return false;

    MTLRenderPipelineDescriptor *shpd = [MTLRenderPipelineDescriptor new];
    shpd.vertexFunction = pd.vertexFunction;
    shpd.fragmentFunction = [lib newFunctionWithName:@"shore_fs"];
    shpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    shpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    shpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe_shore = [g_dev newRenderPipelineStateWithDescriptor:shpd error:&err];
    if (!g_pipe_shore) return false;

    // Water covers the bed by its own opacity but always owns the normal and the depth, so the
    // screen-space reflections see the surface and not what lies under it.
    MTLRenderPipelineDescriptor *wpd = [MTLRenderPipelineDescriptor new];
    wpd.vertexFunction = [lib newFunctionWithName:@"water_vs"];
    wpd.fragmentFunction = [lib newFunctionWithName:@"water_fs"];
    wpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    wpd.colorAttachments[0].blendingEnabled = YES;
    wpd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    wpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
    wpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    wpd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    wpd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    wpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    wpd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    wpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe_water = [g_dev newRenderPipelineStateWithDescriptor:wpd error:&err];
    if (!g_pipe_water) return false;

    MTLRenderPipelineDescriptor *spd = [MTLRenderPipelineDescriptor new];
    spd.vertexFunction = [lib newFunctionWithName:@"shadow_vs"];
    spd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_shadow_pipe = [g_dev newRenderPipelineStateWithDescriptor:spd error:&err];
    if (!g_shadow_pipe) return false;

    MTLRenderPipelineDescriptor *ptpd = [MTLRenderPipelineDescriptor new];
    ptpd.vertexFunction = [lib newFunctionWithName:@"pt_shadow_vs"];
    ptpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pt_shadow_pipe = [g_dev newRenderPipelineStateWithDescriptor:ptpd error:&err];
    if (!g_pt_shadow_pipe) return false;

    MTLRenderPipelineDescriptor *skyd = [MTLRenderPipelineDescriptor new];
    skyd.vertexFunction = [lib newFunctionWithName:@"sky_vs"];
    skyd.fragmentFunction = [lib newFunctionWithName:@"sky_fs"];
    skyd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
    skyd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
    skyd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_sky_pipe = [g_dev newRenderPipelineStateWithDescriptor:skyd error:&err];
    if (!g_sky_pipe) return false;

    g_prefilter_pipe = make_fs_pipe(lib, @"prefilter_fs", MTLPixelFormatRGBA16Float, false);
    g_scene_copy_pipe = make_fs_pipe(lib, @"scene_copy_fs", MTLPixelFormatRGBA16Float, false);
    g_gtao_pipe = make_fs_pipe(lib, @"gtao_fs", MTLPixelFormatRGBA16Float, false);
    g_gtao_blur_pipe = make_fs_pipe(lib, @"gtao_blur_fs", MTLPixelFormatRGBA16Float, false);
    g_half_hz_pipe = make_fs_pipe(lib, @"half_hz_fs", MTLPixelFormatRGBA16Float, false);
    g_ssr_pipe = make_fs_pipe(lib, @"ssr_fs", MTLPixelFormatRGBA16Float, false);
    g_ssr_blur_pipe = make_fs_pipe(lib, @"ssr_blur_fs", MTLPixelFormatRGBA16Float, false);
    g_ssgi_pipe = make_fs_pipe(lib, @"ssgi_fs", MTLPixelFormatRGBA16Float, false);
    g_ssgi_blur_pipe = make_fs_pipe(lib, @"ssgi_blur_fs", MTLPixelFormatRGBA16Float, false);
    g_bloom_prefilter_pipe = make_fs_pipe(lib, @"bloom_prefilter_fs", MTLPixelFormatRGBA16Float, false);
    g_bloom_down_pipe = make_fs_pipe(lib, @"bloom_down_fs", MTLPixelFormatRGBA16Float, false);
    g_bloom_up_pipe = make_fs_pipe(lib, @"bloom_up_fs", MTLPixelFormatRGBA16Float, true);
    g_composite_pipe = make_fs_pipe(lib, @"composite_fs", MTLPixelFormatRGBA8Unorm, false);
    if (!g_prefilter_pipe || !g_gtao_pipe || !g_gtao_blur_pipe || !g_half_hz_pipe ||
        !g_ssr_pipe || !g_ssr_blur_pipe || !g_ssgi_pipe || !g_ssgi_blur_pipe ||
        !g_bloom_prefilter_pipe || !g_bloom_down_pipe || !g_bloom_up_pipe || !g_composite_pipe) {
        return false;
    }

    MTLDepthStencilDescriptor *sdsd = [MTLDepthStencilDescriptor new];
    sdsd.depthCompareFunction = MTLCompareFunctionLessEqual;
    sdsd.depthWriteEnabled = NO;
    g_ds_sky = [g_dev newDepthStencilStateWithDescriptor:sdsd];

    MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLess;
    dsd.depthWriteEnabled = YES;
    g_ds = [g_dev newDepthStencilStateWithDescriptor:dsd];

    MTLDepthStencilDescriptor *adsd = [MTLDepthStencilDescriptor new];
    adsd.depthCompareFunction = MTLCompareFunctionLess;
    adsd.depthWriteEnabled = NO;
    g_ds_alpha = [g_dev newDepthStencilStateWithDescriptor:adsd];

    MTLSamplerDescriptor *lsd = [MTLSamplerDescriptor new];
    lsd.minFilter = MTLSamplerMinMagFilterLinear;
    lsd.magFilter = MTLSamplerMinMagFilterLinear;
    lsd.mipFilter = MTLSamplerMipFilterLinear;
    lsd.sAddressMode = MTLSamplerAddressModeRepeat;
    lsd.tAddressMode = MTLSamplerAddressModeRepeat;
    g_linear_samp = [g_dev newSamplerStateWithDescriptor:lsd];

    MTLSamplerDescriptor *clsd = [MTLSamplerDescriptor new];
    clsd.minFilter = MTLSamplerMinMagFilterLinear;
    clsd.magFilter = MTLSamplerMinMagFilterLinear;
    clsd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    clsd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    g_clamp_linear_samp = [g_dev newSamplerStateWithDescriptor:clsd];

    MTLSamplerDescriptor *ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = MTLSamplerMinMagFilterNearest;
    ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    g_shadow_samp = [g_dev newSamplerStateWithDescriptor:ssd];

    MTLSamplerDescriptor *csd = [MTLSamplerDescriptor new];
    csd.minFilter = MTLSamplerMinMagFilterLinear;
    csd.magFilter = MTLSamplerMinMagFilterLinear;
    csd.mipFilter = MTLSamplerMipFilterLinear;
    csd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    csd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    csd.rAddressMode = MTLSamplerAddressModeClampToEdge;
    g_cube_samp = [g_dev newSamplerStateWithDescriptor:csd];

    MTLSamplerDescriptor *psd = [MTLSamplerDescriptor new];
    psd.minFilter = MTLSamplerMinMagFilterLinear;
    psd.magFilter = MTLSamplerMinMagFilterLinear;
    psd.mipFilter = MTLSamplerMipFilterLinear;
    psd.sAddressMode = MTLSamplerAddressModeRepeat;
    psd.tAddressMode = MTLSamplerAddressModeRepeat;
    psd.maxAnisotropy = 8;
    g_pbr_samp = [g_dev newSamplerStateWithDescriptor:psd];

    MTLSamplerDescriptor *snsd = [MTLSamplerDescriptor new];
    snsd.minFilter = MTLSamplerMinMagFilterLinear;
    snsd.magFilter = MTLSamplerMinMagFilterLinear;
    snsd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    snsd.sAddressMode = MTLSamplerAddressModeRepeat;
    snsd.tAddressMode = MTLSamplerAddressModeRepeat;
    snsd.rAddressMode = MTLSamplerAddressModeRepeat;
    g_sky_noise_samp = [g_dev newSamplerStateWithDescriptor:snsd];

    {
        uint8_t *n3 = sky_build_noise_3d();
        if (n3) {
            MTLTextureDescriptor *td3 = [MTLTextureDescriptor new];
            td3.textureType = MTLTextureType3D;
            td3.pixelFormat = MTLPixelFormatRGBA8Unorm;
            td3.width = SKY_NOISE_3D_DIM;
            td3.height = SKY_NOISE_3D_DIM;
            td3.depth = SKY_NOISE_3D_DIM;
            td3.usage = MTLTextureUsageShaderRead;
            td3.storageMode = MTLStorageModeShared;
            g_sky_noise_3d = [g_dev newTextureWithDescriptor:td3];
            [g_sky_noise_3d replaceRegion:MTLRegionMake3D(0, 0, 0, SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM)
                              mipmapLevel:0
                                    slice:0
                                withBytes:n3
                              bytesPerRow:SKY_NOISE_3D_DIM * 4u
                            bytesPerImage:SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * 4u];
            free(n3);
        }
        uint8_t *n2 = sky_build_noise_2d();
        if (n2) {
            MTLTextureDescriptor *td2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                width:SKY_NOISE_2D_DIM height:SKY_NOISE_2D_DIM mipmapped:NO];
            td2.usage = MTLTextureUsageShaderRead;
            td2.storageMode = MTLStorageModeShared;
            g_sky_noise_2d = [g_dev newTextureWithDescriptor:td2];
            [g_sky_noise_2d replaceRegion:MTLRegionMake2D(0, 0, SKY_NOISE_2D_DIM, SKY_NOISE_2D_DIM)
                              mipmapLevel:0
                                withBytes:n2
                              bytesPerRow:SKY_NOISE_2D_DIM * 4u];
            free(n2);
        }
    }

    MeshBuilder mb = {0};
    build_builtins(&mb, g_builtin);
    g_builtin_vb = [g_dev newBufferWithBytes:mb.verts length:(size_t)mb.v_len * sizeof(Scene3DVertex) options:MTLResourceStorageModeShared];
    g_builtin_ib = [g_dev newBufferWithBytes:mb.inds length:(size_t)mb.i_len * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    free(mb.verts); free(mb.inds);

    g_inst_buf = [g_dev newBufferWithLength:(size_t)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance) options:MTLResourceStorageModeShared];
    g_mirror_inst_buf = [g_dev newBufferWithLength:(size_t)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance) options:MTLResourceStorageModeShared];

    MTLTextureDescriptor *std = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:SHADOW_MAP_DIM height:SHADOW_MAP_DIM mipmapped:NO];
    std.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    std.storageMode = MTLStorageModePrivate;
    g_shadow_tex = [g_dev newTextureWithDescriptor:std];

    MTLTextureDescriptor *ptd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:PT_SHADOW_W height:PT_SHADOW_H mipmapped:NO];
    ptd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ptd.storageMode = MTLStorageModePrivate;
    g_pt_shadow_tex = [g_dev newTextureWithDescriptor:ptd];

    MTLTextureDescriptor *ctd = [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float size:ENV_CUBE_DIM mipmapped:YES];
    ctd.mipmapLevelCount = ENV_CUBE_MIPS;
    ctd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ctd.storageMode = MTLStorageModePrivate;
    g_env_raw_cube = [g_dev newTextureWithDescriptor:ctd];
    g_env_cube = [g_dev newTextureWithDescriptor:ctd];

    MTLTextureDescriptor *edtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:ENV_CUBE_DIM height:ENV_CUBE_DIM mipmapped:NO];
    edtd.usage = MTLTextureUsageRenderTarget;
    edtd.storageMode = MTLStorageModeMemoryless;
    g_env_depth = [g_dev newTextureWithDescriptor:edtd];

    MTLTextureDescriptor *enrtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:ENV_CUBE_DIM height:ENV_CUBE_DIM mipmapped:NO];
    enrtd.usage = MTLTextureUsageRenderTarget;
    enrtd.storageMode = MTLStorageModeMemoryless;
    g_env_nr_dummy = [g_dev newTextureWithDescriptor:enrtd];

    MTLTextureDescriptor *patd = [MTLTextureDescriptor new];
    patd.textureType = MTLTextureType2DArray;
    patd.pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
    patd.width = PBR_TEX_DIM;
    patd.height = PBR_TEX_DIM;
    patd.arrayLength = PBR_TEX_LAYERS;
    patd.mipmapLevelCount = PBR_TEX_MIPS;
    patd.usage = MTLTextureUsageShaderRead;
    patd.storageMode = MTLStorageModePrivate;
    g_pbr_albedo_arr = [g_dev newTextureWithDescriptor:patd];

    MTLTextureDescriptor *potd = [MTLTextureDescriptor new];
    potd.textureType = MTLTextureType2DArray;
    potd.pixelFormat = MTLPixelFormatRGBA8Unorm;
    potd.width = PBR_TEX_DIM;
    potd.height = PBR_TEX_DIM;
    potd.arrayLength = PBR_TEX_LAYERS;
    potd.mipmapLevelCount = PBR_TEX_MIPS;
    potd.usage = MTLTextureUsageShaderRead;
    potd.storageMode = MTLStorageModePrivate;
    g_pbr_ormh_arr = [g_dev newTextureWithDescriptor:potd];
    g_pbr_arr_inited = false;
    g_pbr_albedo_mask = 0u;
    g_pbr_ormh_mask = 0u;
    g_pbr_layer_mask = 0u;

    if (mac_profile_enabled() && [g_dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> cs in g_dev.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                MTLCounterSampleBufferDescriptor *csd = [MTLCounterSampleBufferDescriptor new];
                csd.counterSet = cs;
                csd.storageMode = MTLStorageModeShared;
                csd.sampleCount = PROF_PASS_COUNT * 2u;
                csd.label = @"scene3d_timestamps";
                NSError *cserr = nil;
                g_ts_buf = [g_dev newCounterSampleBufferWithDescriptor:csd error:&cserr];
                break;
            }
        }
    }

    MTLTextureDescriptor *wtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:1 height:1 mipmapped:NO];
    wtd.usage = MTLTextureUsageShaderRead;
    g_tex[0] = [g_dev newTextureWithDescriptor:wtd];
    static const uint8_t white[4] = { 255, 255, 255, 255 };
    [g_tex[0] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white bytesPerRow:4];
    g_tex_gen[0] = 1u;
    return true;
}

static void resample_rgba8_bilinear(
    const uint8_t *src, uint32_t sw, uint32_t sh,
    uint8_t *dst, uint32_t dw, uint32_t dh
) {
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t)dw * (size_t)dh * 4u);
        return;
    }
    for (uint32_t y = 0u; y < dh; y++) {
        float sy = (((float)y + 0.5f) * (float)sh / (float)dh) - 0.5f;
        int32_t y0 = (int32_t)floorf(sy);
        float fy = sy - (float)y0;
        int32_t y1 = y0 + 1;
        if (y0 < 0) y0 = 0;
        if (y0 >= (int32_t)sh) y0 = (int32_t)sh - 1;
        if (y1 < 0) y1 = 0;
        if (y1 >= (int32_t)sh) y1 = (int32_t)sh - 1;
        for (uint32_t x = 0u; x < dw; x++) {
            float sx = (((float)x + 0.5f) * (float)sw / (float)dw) - 0.5f;
            int32_t x0 = (int32_t)floorf(sx);
            float fx = sx - (float)x0;
            int32_t x1 = x0 + 1;
            if (x0 < 0) x0 = 0;
            if (x0 >= (int32_t)sw) x0 = (int32_t)sw - 1;
            if (x1 < 0) x1 = 0;
            if (x1 >= (int32_t)sw) x1 = (int32_t)sw - 1;

            const uint8_t *p00 = src + ((size_t)y0 * sw + (size_t)x0) * 4u;
            const uint8_t *p10 = src + ((size_t)y0 * sw + (size_t)x1) * 4u;
            const uint8_t *p01 = src + ((size_t)y1 * sw + (size_t)x0) * 4u;
            const uint8_t *p11 = src + ((size_t)y1 * sw + (size_t)x1) * 4u;
            uint8_t *out = dst + ((size_t)y * dw + (size_t)x) * 4u;
            for (int c = 0; c < 4; c++) {
                float top = (float)p00[c] * (1.0f - fx) + (float)p10[c] * fx;
                float bot = (float)p01[c] * (1.0f - fx) + (float)p11[c] * fx;
                float val = top * (1.0f - fy) + bot * fy + 0.5f;
                if (val < 0.0f) val = 0.0f;
                if (val > 255.0f) val = 255.0f;
                out[c] = (uint8_t)val;
            }
        }
    }
}

static void sync_metal_resources(void) {
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        if (g_cpu_meshes[m].gen == g_mesh_gen[m]) continue;
        g_mesh_vb[m] = nil; g_mesh_ib[m] = nil; g_mesh_ic[m] = 0u;
        if (g_cpu_meshes[m].verts && g_cpu_meshes[m].inds && g_cpu_meshes[m].icount > 0u) {
            g_mesh_vb[m] = [g_dev newBufferWithBytes:g_cpu_meshes[m].verts length:(size_t)g_cpu_meshes[m].vcount * sizeof(Scene3DVertex) options:MTLResourceStorageModeShared];
            g_mesh_ib[m] = [g_dev newBufferWithBytes:g_cpu_meshes[m].inds length:(size_t)g_cpu_meshes[m].icount * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            g_mesh_ic[m] = g_cpu_meshes[m].icount;
        }
        g_mesh_gen[m] = g_cpu_meshes[m].gen;
    }
    for (uint32_t t = 1u; t < PBR_SLOT_BASE; t++) {
        if (g_cpu_tex[t].gen == g_tex_gen[t]) continue;
        g_tex[t] = nil;
        if (g_cpu_tex[t].rgba && g_cpu_tex[t].w > 0u && g_cpu_tex[t].h > 0u) {
            // Large pictures shimmer from afar without smaller copies of themselves. Small ones, such as the
            // sheet of sprites, have pictures side by side that would run into each other.
            const BOOL mips = g_cpu_tex[t].w >= 256u && g_cpu_tex[t].h >= 256u;
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:g_cpu_tex[t].w height:g_cpu_tex[t].h mipmapped:mips];
            td.usage = MTLTextureUsageShaderRead;
            g_tex[t] = [g_dev newTextureWithDescriptor:td];
            [g_tex[t] replaceRegion:MTLRegionMake2D(0, 0, g_cpu_tex[t].w, g_cpu_tex[t].h) mipmapLevel:0 withBytes:g_cpu_tex[t].rgba bytesPerRow:g_cpu_tex[t].w * 4u];
            if (mips) {
                id<MTLCommandBuffer> mcb = [g_queue commandBuffer];
                id<MTLBlitCommandEncoder> menc = [mcb blitCommandEncoder];
                [menc generateMipmapsForTexture:g_tex[t]];
                [menc endEncoding];
                [mcb commit];
            }
        }
        g_tex_gen[t] = g_cpu_tex[t].gen;
    }
}

// What the water shows besides itself: a copy of the scene behind it (rgb, a = world height) and the
// scene mirrored in it. Made when a scene first has water.
static id<MTLTexture> g_scene_copy_tex = nil;
static id<MTLTexture> g_mirror_tex = nil;
static id<MTLTexture> g_mirror_nr_tex = nil;
static id<MTLTexture> g_mirror_depth_tex = nil;

static id<MTLTexture> make_target(MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModePrivate;
    return [g_dev newTextureWithDescriptor:td];
}

static id<MTLTexture> make_memoryless_target(MTLPixelFormat format, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeMemoryless;
    return [g_dev newTextureWithDescriptor:td];
}

static void ensure_water_targets(void) {
    if (g_scene_copy_tex && g_scene_copy_tex.width == g_rt_w && g_scene_copy_tex.height == g_rt_h) return;
    NSUInteger mw = g_rt_w > 1u ? g_rt_w / 2u : 1u, mh = g_rt_h > 1u ? g_rt_h / 2u : 1u;
    g_scene_copy_tex = make_target(MTLPixelFormatRGBA16Float, g_rt_w, g_rt_h);
    g_mirror_tex = make_target(MTLPixelFormatRGBA16Float, mw, mh);
    g_mirror_nr_tex = make_memoryless_target(MTLPixelFormatRGBA16Float, mw, mh);
    g_mirror_depth_tex = make_memoryless_target(MTLPixelFormatDepth32Float, mw, mh);
}

// Uploads changed water textures. Returns true when all exist and the water can be drawn.
static bool sync_metal_water(id<MTLCommandBuffer> cb) {
    if (!g_water_on) return false;
    ensure_water_targets();
    for (uint32_t k = 0u; k < SCENE3D_WATER_TEXTURES; k++) {
        CpuWaterTex *c = &g_cpu_water_tex[k];
        if (!c->half_rgba) return false;
        if (c->gen == g_water_tex_gen[k]) continue;
        if (!g_water_tex[k] || g_water_tex[k].width != c->w || g_water_tex[k].height != c->h) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:c->w height:c->h mipmapped:(k == SCENE3D_WATER_DETAIL)];
            td.usage = MTLTextureUsageShaderRead;
            g_water_tex[k] = [g_dev newTextureWithDescriptor:td];
        }
        [g_water_tex[k] replaceRegion:MTLRegionMake2D(0, 0, c->w, c->h) mipmapLevel:0 withBytes:c->half_rgba bytesPerRow:(NSUInteger)c->w * 8u];
        if (k == SCENE3D_WATER_DETAIL) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit generateMipmapsForTexture:g_water_tex[k]];
            [blit endEncoding];
        }
        g_water_tex_gen[k] = c->gen;
    }
    return true;
}

static uint32_t inst_material(const Scene3DInstance *inst) {
    return (inst->shape >> SCENE3D_MAT_SHIFT) & SCENE3D_MAT_MASK;
}

static void sync_metal_pbr_arrays(id<MTLCommandBuffer> cb) {
    bool need_sync = !g_pbr_arr_inited;
    for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END; t++) {
        if (g_cpu_tex[t].gen != g_tex_gen[t]) {
            need_sync = true;
            break;
        }
    }
    if (!need_sync) return;

    const size_t slice_bytes = (size_t)PBR_TEX_DIM * (size_t)PBR_TEX_DIM * 4u;
    bool dirty_albedo = false;
    bool dirty_ormh = false;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

    if (!g_pbr_arr_inited) {
        id<MTLBuffer> alb_def = [g_dev newBufferWithLength:slice_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> ormh_def = [g_dev newBufferWithLength:slice_bytes options:MTLResourceStorageModeShared];
        memset([alb_def contents], 255, slice_bytes);
        uint8_t *op = (uint8_t *)[ormh_def contents];
        for (size_t i = 0u; i < (size_t)PBR_TEX_DIM * (size_t)PBR_TEX_DIM; i++) {
            op[i * 4u + 0u] = 128u;
            op[i * 4u + 1u] = 178u;
            op[i * 4u + 2u] = 255u;
            op[i * 4u + 3u] = 128u;
        }
        for (uint32_t layer = 0u; layer < PBR_TEX_LAYERS; layer++) {
            [blit copyFromBuffer:alb_def
                    sourceOffset:0
               sourceBytesPerRow:PBR_TEX_DIM * 4u
             sourceBytesPerImage:slice_bytes
                      sourceSize:MTLSizeMake(PBR_TEX_DIM, PBR_TEX_DIM, 1)
                       toTexture:g_pbr_albedo_arr
                destinationSlice:layer
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit copyFromBuffer:ormh_def
                    sourceOffset:0
               sourceBytesPerRow:PBR_TEX_DIM * 4u
             sourceBytesPerImage:slice_bytes
                      sourceSize:MTLSizeMake(PBR_TEX_DIM, PBR_TEX_DIM, 1)
                       toTexture:g_pbr_ormh_arr
                destinationSlice:layer
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        dirty_albedo = true;
        dirty_ormh = true;
        g_pbr_arr_inited = true;
    }

    for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END; t++) {
        if (g_cpu_tex[t].gen == g_tex_gen[t]) continue;
        uint32_t layer = (t - PBR_SLOT_BASE) / 2u;
        bool is_ormh = ((t - PBR_SLOT_BASE) & 1u) != 0u;
        if (layer < PBR_TEX_LAYERS && g_cpu_tex[t].rgba && g_cpu_tex[t].w > 0u && g_cpu_tex[t].h > 0u) {
            id<MTLBuffer> stg = [g_dev newBufferWithLength:slice_bytes options:MTLResourceStorageModeShared];
            uint8_t *stg_px = (uint8_t *)[stg contents];
            resample_rgba8_bilinear(g_cpu_tex[t].rgba, g_cpu_tex[t].w, g_cpu_tex[t].h, stg_px, PBR_TEX_DIM, PBR_TEX_DIM);
            if (is_ormh) {
                uint8_t *h = (uint8_t *)malloc((size_t)PBR_TEX_DIM * (size_t)PBR_TEX_DIM);
                if (h) {
                    for (size_t i = 0u; i < (size_t)PBR_TEX_DIM * (size_t)PBR_TEX_DIM; i++) h[i] = stg_px[i * 4u];
                    for (uint32_t y = 0u; y < PBR_TEX_DIM; y++) {
                        uint32_t yn = (y + 1u < PBR_TEX_DIM) ? (y + 1u) : 0u;
                        const uint8_t *row = h + (size_t)y * PBR_TEX_DIM;
                        const uint8_t *rown = h + (size_t)yn * PBR_TEX_DIM;
                        uint8_t *out = stg_px + (size_t)y * PBR_TEX_DIM * 4u;
                        for (uint32_t x = 0u; x < PBR_TEX_DIM; x++) {
                            uint32_t xn = (x + 1u < PBR_TEX_DIM) ? (x + 1u) : 0u;
                            int h0 = (int)row[x];
                            int dx = (int)row[xn] - h0;
                            int dy = (int)rown[x] - h0;
                            if (dx < -127) dx = -127; else if (dx > 127) dx = 127;
                            if (dy < -127) dy = -127; else if (dy > 127) dy = 127;
                            out[x * 4u + 0u] = (uint8_t)(128 + dx);
                            out[x * 4u + 3u] = (uint8_t)(128 + dy);
                        }
                    }
                    free(h);
                }
            }
            [blit copyFromBuffer:stg
                    sourceOffset:0
               sourceBytesPerRow:PBR_TEX_DIM * 4u
             sourceBytesPerImage:slice_bytes
                      sourceSize:MTLSizeMake(PBR_TEX_DIM, PBR_TEX_DIM, 1)
                       toTexture:(is_ormh ? g_pbr_ormh_arr : g_pbr_albedo_arr)
                destinationSlice:layer
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            if (is_ormh) {
                dirty_ormh = true;
                g_pbr_ormh_mask |= (1u << layer);
            } else {
                dirty_albedo = true;
                g_pbr_albedo_mask |= (1u << layer);
            }
        }
        g_tex_gen[t] = g_cpu_tex[t].gen;
    }

    g_pbr_layer_mask = g_pbr_albedo_mask | g_pbr_ormh_mask;
    if (dirty_albedo) [blit generateMipmapsForTexture:g_pbr_albedo_arr];
    if (dirty_ormh) [blit generateMipmapsForTexture:g_pbr_ormh_arr];
    [blit endEncoding];
}

static void draw_bucket(id<MTLRenderCommandEncoder> enc, uint32_t m, uint32_t first_inst, uint32_t count) {
    if (count == 0u) return;
    if (m < SCENE3D_FIRST_CUSTOM) {
        [enc setVertexBuffer:g_builtin_vb offset:0 atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:g_builtin[m].index_count
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:g_builtin_ib
                 indexBufferOffset:(NSUInteger)g_builtin[m].first_index * sizeof(uint16_t)
                     instanceCount:count
                        baseVertex:g_builtin[m].vertex_offset
                      baseInstance:first_inst];
    } else if (m < SCENE3D_MAX_MESHES && g_mesh_ic[m] > 0u && g_mesh_vb[m] && g_mesh_ib[m]) {
        [enc setVertexBuffer:g_mesh_vb[m] offset:0 atIndex:0];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:g_mesh_ic[m]
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:g_mesh_ib[m]
                 indexBufferOffset:0
                     instanceCount:count
                        baseVertex:0
                      baseInstance:first_inst];
    }
}

typedef struct MacAlphaSortItem {
    uint32_t src_idx;
    float dist2;
} MacAlphaSortItem;

static void mac_sort_alpha_desc(MacAlphaSortItem *items, uint32_t n) {
    for (uint32_t start = n / 2u; start > 0u; start--) {
        uint32_t root = start - 1u;
        while (root * 2u + 1u < n) {
            uint32_t child = root * 2u + 1u;
            if (child + 1u < n && items[child + 1u].dist2 < items[child].dist2) child++;
            if (items[child].dist2 < items[root].dist2) {
                MacAlphaSortItem tmp = items[root];
                items[root] = items[child];
                items[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (uint32_t end = n; end > 1u; end--) {
        MacAlphaSortItem tmp = items[0];
        items[0] = items[end - 1u];
        items[end - 1u] = tmp;
        uint32_t lim = end - 1u;
        uint32_t root = 0u;
        while (root * 2u + 1u < lim) {
            uint32_t child = root * 2u + 1u;
            if (child + 1u < lim && items[child + 1u].dist2 < items[child].dist2) child++;
            if (items[child].dist2 < items[root].dist2) {
                MacAlphaSortItem t2 = items[root];
                items[root] = items[child];
                items[child] = t2;
                root = child;
            } else {
                break;
            }
        }
    }
}

static bool mac_invert_mat4(const float m[16], float out[16]) {
    double inv[16];
    double d[16];
    for (int i = 0; i < 16; i++) d[i] = (double)m[i];

    inv[0] =  d[5]*d[10]*d[15] - d[5]*d[11]*d[14] - d[9]*d[6]*d[15] + d[9]*d[7]*d[14] + d[13]*d[6]*d[11] - d[13]*d[7]*d[10];
    inv[4] = -d[4]*d[10]*d[15] + d[4]*d[11]*d[14] + d[8]*d[6]*d[15] - d[8]*d[7]*d[14] - d[12]*d[6]*d[11] + d[12]*d[7]*d[10];
    inv[8] =  d[4]*d[9]*d[15]  - d[4]*d[11]*d[13] - d[8]*d[5]*d[15] + d[8]*d[7]*d[13] + d[12]*d[5]*d[11] - d[12]*d[7]*d[9];
    inv[12] = -d[4]*d[9]*d[14] + d[4]*d[10]*d[13] + d[8]*d[5]*d[14] - d[8]*d[6]*d[13] - d[12]*d[5]*d[10] + d[12]*d[6]*d[9];

    inv[1] = -d[1]*d[10]*d[15] + d[1]*d[11]*d[14] + d[9]*d[2]*d[15] - d[9]*d[3]*d[14] - d[13]*d[2]*d[11] + d[13]*d[3]*d[10];
    inv[5] =  d[0]*d[10]*d[15] - d[0]*d[11]*d[14] - d[8]*d[2]*d[15] + d[8]*d[3]*d[14] + d[12]*d[2]*d[11] - d[12]*d[3]*d[10];
    inv[9] = -d[0]*d[9]*d[15]  + d[0]*d[11]*d[13] + d[8]*d[1]*d[15] - d[8]*d[3]*d[13] - d[12]*d[1]*d[11] + d[12]*d[3]*d[9];
    inv[13] = d[0]*d[9]*d[14]  - d[0]*d[10]*d[13] - d[8]*d[1]*d[14] + d[8]*d[2]*d[13] + d[12]*d[1]*d[10] - d[12]*d[2]*d[9];

    inv[2] =  d[1]*d[6]*d[15]  - d[1]*d[7]*d[14]  - d[5]*d[2]*d[15] + d[5]*d[3]*d[14] + d[13]*d[2]*d[7]  - d[13]*d[3]*d[6];
    inv[6] = -d[0]*d[6]*d[15]  + d[0]*d[7]*d[14]  + d[4]*d[2]*d[15] - d[4]*d[3]*d[14] - d[12]*d[2]*d[7]  + d[12]*d[3]*d[6];
    inv[10] = d[0]*d[5]*d[15]  - d[0]*d[7]*d[13]  - d[4]*d[1]*d[15] + d[4]*d[3]*d[13] + d[12]*d[1]*d[7]  - d[12]*d[3]*d[5];
    inv[14] = -d[0]*d[5]*d[14] + d[0]*d[6]*d[13]  + d[4]*d[1]*d[14] - d[4]*d[2]*d[13] - d[12]*d[1]*d[6]  + d[12]*d[2]*d[5];

    inv[3] = -d[1]*d[6]*d[11]  + d[1]*d[7]*d[10]  + d[5]*d[2]*d[11] - d[5]*d[3]*d[10] - d[9]*d[2]*d[7]   + d[9]*d[3]*d[6];
    inv[7] =  d[0]*d[6]*d[11]  - d[0]*d[7]*d[10]  - d[4]*d[2]*d[11] + d[4]*d[3]*d[10] + d[8]*d[2]*d[7]   - d[8]*d[3]*d[6];
    inv[11] = -d[0]*d[5]*d[11] + d[0]*d[7]*d[9]   + d[4]*d[1]*d[11] - d[4]*d[3]*d[9]  - d[8]*d[1]*d[7]   + d[8]*d[3]*d[5];
    inv[15] = d[0]*d[5]*d[10]  - d[0]*d[6]*d[9]   - d[4]*d[1]*d[10] + d[4]*d[2]*d[9]  + d[8]*d[1]*d[6]   - d[8]*d[2]*d[5];

    double det = d[0]*inv[0] + d[1]*inv[4] + d[2]*inv[8] + d[3]*inv[12];
    if (fabs(det) < 1e-12 || !isfinite(det)) {
        memset(out, 0, sizeof(float) * 16u);
        out[0] = out[5] = out[10] = out[15] = 1.0f;
        return false;
    }
    double idet = 1.0 / det;
    for (int i = 0; i < 16; i++) out[i] = (float)(inv[i] * idet);
    return true;
}

typedef struct MacFrustum {
    float planes[6][4];
    bool active[6];
} MacFrustum;

static void mac_extract_frustum(const float m[16], MacFrustum *f) {
    float r0[4] = { m[0], m[4], m[8],  m[12] };
    float r1[4] = { m[1], m[5], m[9],  m[13] };
    float r2[4] = { m[2], m[6], m[10], m[14] };
    float r3[4] = { m[3], m[7], m[11], m[15] };

    float raw[6][4] = {
        { r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3] },
        { r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3] },
        { r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3] },
        { r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3] },
        { r2[0],         r2[1],         r2[2],         r2[3]         },
        { r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3] },
    };
    for (int p = 0; p < 6; p++) {
        float len = sqrtf(raw[p][0]*raw[p][0] + raw[p][1]*raw[p][1] + raw[p][2]*raw[p][2]);
        if (len > 1e-7f && isfinite(len)) {
            float inv = 1.0f / len;
            f->planes[p][0] = raw[p][0] * inv;
            f->planes[p][1] = raw[p][1] * inv;
            f->planes[p][2] = raw[p][2] * inv;
            f->planes[p][3] = raw[p][3] * inv;
            f->active[p] = true;
        } else {
            f->active[p] = false;
        }
    }
}

static bool mac_instance_visible(const MacFrustum *f, const Scene3DInstance *inst) {
    if ((inst->shape & SCENE3D_FLAG_FLOOR_GRID) != 0u) return true;
    uint32_t m = inst->shape & 0xFFu;
    float sx = fabsf(inst->scale[0]);
    float sy = fabsf(inst->scale[1]);
    float sz = fabsf(inst->scale[2]);
    float max_sc = fmaxf(sx, fmaxf(sy, sz));
    float r = max_sc * 1.85f;
    if (m == SCENE3D_SHAPE_CAPSULE) {
        float cap_r = sx + sy + 0.1f;
        if (cap_r > r) r = cap_r;
    } else if (m >= SCENE3D_FIRST_CUSTOM && m < SCENE3D_MAX_MESHES && g_cpu_meshes[m].max_radius > 1.85f) {
        r = max_sc * g_cpu_meshes[m].max_radius;
    }
    float px = inst->pos[0], py = inst->pos[1], pz = inst->pos[2];
    for (int p = 0; p < 6; p++) {
        if (!f->active[p]) continue;
        float dist = f->planes[p][0]*px + f->planes[p][1]*py + f->planes[p][2]*pz + f->planes[p][3];
        if (dist < -r) return false;
    }
    return true;
}

static id<MTLRenderPipelineState> pick_opaque_pipe(const Scene3DInstance *inst, bool shore_on) {
    uint32_t mat = inst_material(inst);
    if (shore_on && mat == SCENE3D_MAT_SHORE) return g_pipe_shore;
    if ((inst->shape & SCENE3D_FLAG_UNLIT) != 0u) return g_pipe_unlit;
    if (mat == 0u) return g_pipe_simple;
    if (mat == 3u) return g_pipe;
    return ((g_pbr_layer_mask & 0x7Fu) == 0x7Fu) ? g_pipe_pbr_scanned : g_pipe_pbr;
}

static void draw_opaque_runs(
    id<MTLRenderCommandEncoder> enc, const Scene3DInstance *dst,
    const uint32_t opaque_offsets[SCENE3D_MAX_MESHES],
    const uint32_t counts[SCENE3D_MAX_MESHES],
    bool shore_on
) {
    id<MTLRenderPipelineState> bound_pipe = nil;
    uint32_t bound_tex = UINT32_MAX;
    for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
        if (counts[m] == 0u) continue;
        uint32_t k = 0u;
        while (k < counts[m]) {
            uint32_t tex = (dst[opaque_offsets[m] + k].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
            if (tex >= SCENE3D_MAX_TEXTURES || !g_tex[tex]) tex = 0u;
            id<MTLRenderPipelineState> pipe = pick_opaque_pipe(&dst[opaque_offsets[m] + k], shore_on);
            if (pipe != bound_pipe) {
                [enc setRenderPipelineState:pipe];
                bound_pipe = pipe;
            }
            uint32_t run = 1u;
            while (k + run < counts[m]) {
                if (pick_opaque_pipe(&dst[opaque_offsets[m] + k + run], shore_on) != pipe) break;
                uint32_t nt = (dst[opaque_offsets[m] + k + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                if (nt >= SCENE3D_MAX_TEXTURES || !g_tex[nt]) nt = 0u;
                if (nt != tex) break;
                run++;
            }
            if (tex != bound_tex) {
                [enc setFragmentTexture:g_tex[tex] atIndex:1];
                bound_tex = tex;
            }
            draw_bucket(enc, m, opaque_offsets[m] + k, run);
            k += run;
        }
    }
}

static void draw_alpha_runs(id<MTLRenderCommandEncoder> enc, const Scene3DInstance *dst, uint32_t base_offset, uint32_t count) {
    id<MTLRenderPipelineState> bound_pipe = nil;
    uint32_t bound_tex = UINT32_MAX;
    uint32_t i = 0u;
    while (i < count) {
        uint32_t m = dst[base_offset + i].shape & 0xFFu;
        uint32_t tex = (dst[base_offset + i].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
        if (tex >= SCENE3D_MAX_TEXTURES || !g_tex[tex]) tex = 0u;
        id<MTLRenderPipelineState> pipe = ((dst[base_offset + i].shape & SCENE3D_FLAG_UNLIT) != 0u) ? g_pipe_alpha_unlit : g_pipe_alpha;
        if (pipe != bound_pipe) {
            [enc setRenderPipelineState:pipe];
            bound_pipe = pipe;
        }
        uint32_t run = 1u;
        while (i + run < count) {
            uint32_t nm = dst[base_offset + i + run].shape & 0xFFu;
            uint32_t nt = (dst[base_offset + i + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
            if (nt >= SCENE3D_MAX_TEXTURES || !g_tex[nt]) nt = 0u;
            id<MTLRenderPipelineState> np = ((dst[base_offset + i + run].shape & SCENE3D_FLAG_UNLIT) != 0u) ? g_pipe_alpha_unlit : g_pipe_alpha;
            if (nm != m || nt != tex || np != pipe) break;
            run++;
        }
        if (tex != bound_tex) {
            [enc setFragmentTexture:g_tex[tex] atIndex:1];
            bound_tex = tex;
        }
        draw_bucket(enc, m, base_offset + i, run);
        i += run;
    }
}

// The camera as still water at height `level` mirrors it. `clip_vp` is `flat_vp` with its near plane laid
// just under the water, so nothing below the surface gets into the reflection.
static void mac_mirror_matrices(const float vp[16], float level, float flat_vp[16], float clip_vp[16]) {
    memcpy(flat_vp, vp, sizeof(float) * 16u);
    for (int r = 0; r < 4; r++) {
        flat_vp[4 + r] = -vp[4 + r];
        flat_vp[12 + r] = vp[12 + r] + 2.0f * level * vp[4 + r];
    }
    memcpy(clip_vp, flat_vp, sizeof(float) * 16u);
    float inv[16];
    if (!mac_invert_mat4(flat_vp, inv)) return;
    const float plane[4] = { 0.0f, 1.0f, 0.0f, 0.03f - level };
    float c[4];  // the plane in clip space
    for (int k = 0; k < 4; k++) c[k] = plane[1] * inv[k * 4 + 1] + plane[3] * inv[k * 4 + 3];
    const float corner[4] = { c[0] < 0.0f ? -1.0f : 1.0f, c[1] < 0.0f ? -1.0f : 1.0f, 1.0f, 1.0f };
    float q[4];  // the far corner of the view on the visible side
    for (int r = 0; r < 4; r++) {
        q[r] = inv[r] * corner[0] + inv[4 + r] * corner[1] + inv[8 + r] * corner[2] + inv[12 + r] * corner[3];
    }
    const float reach = plane[1] * q[1] + plane[3] * q[3];
    if (reach <= 1e-6f) return;
    for (int k = 0; k < 4; k++) clip_vp[k * 4 + 2] = plane[k] / reach;
}

static void bind_scene_textures(id<MTLRenderCommandEncoder> enc) {
    [enc setVertexBuffer:g_inst_buf offset:0 atIndex:1];
    [enc setFragmentTexture:g_shadow_tex atIndex:0];
    [enc setFragmentTexture:g_pt_shadow_tex atIndex:2];
    [enc setFragmentTexture:g_env_cube atIndex:3];
    [enc setFragmentTexture:g_pbr_albedo_arr atIndex:4];
    [enc setFragmentTexture:g_pbr_ormh_arr atIndex:5];
    [enc setFragmentSamplerState:g_shadow_samp atIndex:0];
    [enc setFragmentSamplerState:g_linear_samp atIndex:1];
    [enc setFragmentSamplerState:g_cube_samp atIndex:2];
    [enc setFragmentSamplerState:g_pbr_samp atIndex:3];
}

static void bind_water(id<MTLRenderCommandEncoder> enc) {
    [enc setVertexBytes:g_water_params length:sizeof(g_water_params) atIndex:3];
    [enc setFragmentBytes:g_water_params length:sizeof(g_water_params) atIndex:3];
    [enc setVertexTexture:g_water_tex[SCENE3D_WATER_MAP] atIndex:7];
    [enc setVertexTexture:g_water_tex[SCENE3D_WATER_FIELD] atIndex:8];
    [enc setVertexTexture:g_env_cube atIndex:3];
    [enc setVertexSamplerState:g_clamp_linear_samp atIndex:5];
    for (uint32_t k = 0u; k < SCENE3D_WATER_TEXTURES; k++) [enc setFragmentTexture:g_water_tex[k] atIndex:6u + k];
    [enc setFragmentTexture:g_scene_copy_tex atIndex:11];
    [enc setFragmentTexture:g_mirror_tex atIndex:12];
    [enc setFragmentSamplerState:g_clamp_linear_samp atIndex:5];
}

static void mac_quat_rotate(const float q[4], const float v[3], float out[3]) {
    float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

// Conservative screen-space UV bounds [u0, v0, u1, v1] of visible water instances, padded for wave bend/refraction.
// Returns true if any matching water instance projected onto the screen.
static bool mac_water_uv_bounds(
    const float vp[16], const Scene3DInstance *water_insts, uint32_t water_count,
    bool mirror_only, float water_level, float pad, float out_uv[4]
) {
    float u0 = 1.0f, v0 = 1.0f, u1 = 0.0f, v1 = 0.0f;
    bool any = false;
    static const uint8_t k_edges[12][2] = {
        {0,1},{2,3},{4,5},{6,7},
        {0,2},{1,3},{4,6},{5,7},
        {0,4},{1,5},{2,6},{3,7},
    };
    const float near_w = 0.05f;
    const float pad_y = mirror_only ? 0.6f : 2.5f;
    for (uint32_t i = 0u; i < water_count; i++) {
        const Scene3DInstance *ins = &water_insts[i];
        // Water shader only samples the mirror texture when |wp.y - w_level()| < 0.8.
        if (mirror_only && fabsf(ins->pos[1] - water_level) >= 1.2f) continue;
        uint32_t m = ins->shape & 0xFFu;
        float bmin[3] = { -1.0f, -1.0f, -1.0f };
        float bmax[3] = {  1.0f,  1.0f,  1.0f };
        if (m >= SCENE3D_FIRST_CUSTOM && m < SCENE3D_MAX_MESHES && g_cpu_meshes[m].vcount > 0u) {
            memcpy(bmin, g_cpu_meshes[m].min_xyz, sizeof(bmin));
            memcpy(bmax, g_cpu_meshes[m].max_xyz, sizeof(bmax));
        }
        // Account for wave vertex displacement above/below local water mesh Y.
        float c[8][4];
        for (int k = 0; k < 8; k++) {
            float lv[3] = {
                ((k & 1) ? bmax[0] : bmin[0]) * ins->scale[0],
                ((k & 2) ? bmax[1] : bmin[1]) * ins->scale[1] + ((k & 2) ? pad_y : -pad_y),
                ((k & 4) ? bmax[2] : bmin[2]) * ins->scale[2],
            };
            float rv[3];
            mac_quat_rotate(ins->quat, lv, rv);
            float wx = rv[0] + ins->pos[0];
            float wy = rv[1] + ins->pos[1];
            float wz = rv[2] + ins->pos[2];
            c[k][0] = vp[0] * wx + vp[4] * wy + vp[8]  * wz + vp[12];
            c[k][1] = vp[1] * wx + vp[5] * wy + vp[9]  * wz + vp[13];
            c[k][2] = vp[2] * wx + vp[6] * wy + vp[10] * wz + vp[14];
            c[k][3] = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
        }
        for (int e = 0; e < 12; e++) {
            const float *a = c[k_edges[e][0]];
            const float *b = c[k_edges[e][1]];
            bool a_in = a[3] >= near_w;
            bool b_in = b[3] >= near_w;
            if (!a_in && !b_in) continue;
            float p0[4], p1[4];
            memcpy(p0, a, sizeof(p0));
            memcpy(p1, b, sizeof(p1));
            if (!a_in) {
                float t = (near_w - a[3]) / (b[3] - a[3]);
                for (int j = 0; j < 4; j++) p0[j] = a[j] + t * (b[j] - a[j]);
            } else if (!b_in) {
                float t = (near_w - b[3]) / (a[3] - b[3]);
                for (int j = 0; j < 4; j++) p1[j] = b[j] + t * (a[j] - b[j]);
            }
            float pts[2][4];
            memcpy(pts[0], p0, sizeof(p0));
            memcpy(pts[1], p1, sizeof(p1));
            for (int q = 0; q < 2; q++) {
                float u = (pts[q][0] / pts[q][3]) * 0.5f + 0.5f;
                float v = (pts[q][1] / pts[q][3]) * 0.5f + 0.5f;
                if (u < u0) u0 = u;
                if (u > u1) u1 = u;
                if (v < v0) v0 = v;
                if (v > v1) v1 = v;
                any = true;
            }
        }
    }
    if (!any) {
        out_uv[0] = 0.0f; out_uv[1] = 0.0f; out_uv[2] = 1.0f; out_uv[3] = 1.0f;
        return false;
    }
    out_uv[0] = fmaxf(0.0f, fminf(1.0f, u0 - pad));
    out_uv[1] = fmaxf(0.0f, fminf(1.0f, v0 - pad));
    out_uv[2] = fmaxf(0.0f, fminf(1.0f, u1 + pad));
    out_uv[3] = fmaxf(0.0f, fminf(1.0f, v1 + pad));
    if (out_uv[2] <= out_uv[0] || out_uv[3] <= out_uv[1]) {
        out_uv[0] = 0.0f; out_uv[1] = 0.0f; out_uv[2] = 1.0f; out_uv[3] = 1.0f;
        return false;
    }
    return true;
}

// Draws the scene as the still water mirrors it. The part of the target in use follows
// the mirror quality, which the water shader reads from the same parameter.
static void record_mirror(id<MTLCommandBuffer> cb, const FrameUbo *frame, const float water_uv[4]) {
    FrameUbo ubo = *frame;
    uint32_t mirror_flags = 0u;
    memcpy(&mirror_flags, &ubo.eye_and_flags[3], sizeof(mirror_flags));
    mirror_flags |= 2u;
    memcpy(&ubo.eye_and_flags[3], &mirror_flags, sizeof(mirror_flags));
    float flat_vp[16];
    const float level = g_water_params[WATER_PARAM_LEVEL];
    mac_mirror_matrices(g_cam.view_proj, level, flat_vp, ubo.view_proj);
    // The sky finds its rays from the plain camera: the laid-over near plane would bend them.
    (void)mac_invert_mat4(flat_vp, ubo.inv_view_proj);
    ubo.eye_and_flags[1] = 2.0f * level - ubo.eye_and_flags[1];
    const float eye[3] = { ubo.eye_and_flags[0], ubo.eye_and_flags[1], ubo.eye_and_flags[2] };

    MacFrustum frustum;
    mac_extract_frustum(flat_vp, &frustum);
    uint32_t counts[SCENE3D_MAX_MESHES] = {0}, offsets[SCENE3D_MAX_MESHES], cursor[SCENE3D_MAX_MESHES];
    static uint8_t vis[SCENE3D_MAX_INSTANCES];
    static MacAlphaSortItem alpha[SCENE3D_MAX_INSTANCES];
    uint32_t alpha_count = 0u, total = 0u;
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        uint32_t m = g_insts[i].shape & 0xFFu;
        vis[i] = 0u;
        if (m >= SCENE3D_MAX_MESHES || inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE ||
            !mac_instance_visible(&frustum, &g_insts[i])) continue;
        // Skip geometry completely submerged below the mirror plane.
        if ((g_insts[i].shape & SCENE3D_FLAG_FLOOR_GRID) == 0u) {
            float max_sc = fmaxf(fabsf(g_insts[i].scale[0]), fmaxf(fabsf(g_insts[i].scale[1]), fabsf(g_insts[i].scale[2])));
            float r = max_sc * ((m >= SCENE3D_FIRST_CUSTOM && g_cpu_meshes[m].max_radius > 1.85f) ? g_cpu_meshes[m].max_radius : 1.85f);
            if (g_insts[i].pos[1] + r < level - 0.15f) continue;
        }
        if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
            float dx = g_insts[i].pos[0] - eye[0], dy = g_insts[i].pos[1] - eye[1], dz = g_insts[i].pos[2] - eye[2];
            alpha[alpha_count++] = (MacAlphaSortItem){ i, dx * dx + dy * dy + dz * dz };
        } else {
            vis[i] = 1u;
            counts[m]++;
        }
    }
    for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
        offsets[m] = cursor[m] = total;
        total += counts[m];
    }
    Scene3DInstance *mdst = (Scene3DInstance *)[g_mirror_inst_buf contents];
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        if (vis[i] != 0u) mdst[cursor[g_insts[i].shape & 0xFFu]++] = g_insts[i];
    }
    if (alpha_count > 1u) mac_sort_alpha_desc(alpha, alpha_count);
    for (uint32_t i = 0u; i < alpha_count; i++) mdst[total + i] = g_insts[alpha[i].src_idx];

    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = g_mirror_tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0);
    rp.colorAttachments[1].texture = g_mirror_nr_tex;
    rp.colorAttachments[1].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[1].storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.texture = g_mirror_depth_tex;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.clearDepth = 1.0;
    mac_attach_ts(rp, PROF_MIRROR * 2u, PROF_MIRROR * 2u + 1u);
    double quality = (double)fminf(g_water_params[WATER_PARAM_MIRROR], 1.0f);
    double vpw = (double)g_mirror_tex.width * quality;
    double vph = (double)g_mirror_tex.height * quality;
    MTLViewport vp = { 0.0, 0.0, vpw, vph, 0.0, 1.0 };
    NSUInteger sx0 = (NSUInteger)floor((double)water_uv[0] * vpw);
    NSUInteger sy0 = (NSUInteger)floor((double)water_uv[1] * vph);
    NSUInteger sx1 = (NSUInteger)ceil((double)water_uv[2] * vpw);
    NSUInteger sy1 = (NSUInteger)ceil((double)water_uv[3] * vph);
    if (sx1 > g_mirror_tex.width) sx1 = g_mirror_tex.width;
    if (sy1 > g_mirror_tex.height) sy1 = g_mirror_tex.height;
    if (sx0 >= sx1) { sx0 = 0u; sx1 = g_mirror_tex.width; }
    if (sy0 >= sy1) { sy0 = 0u; sy1 = g_mirror_tex.height; }
    MTLScissorRect sc = { sx0, sy0, sx1 - sx0, sy1 - sy0 };

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setViewport:vp];
    [enc setScissorRect:sc];
    [enc setVertexBytes:&ubo length:sizeof(ubo) atIndex:2];
    [enc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
    if (total > 0u || alpha_count > 0u) {
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingClockwise];
        bind_scene_textures(enc);
        [enc setVertexBuffer:g_mirror_inst_buf offset:0 atIndex:1];
    }
    if (total > 0u) {
        [enc setRenderPipelineState:g_pipe];
        [enc setDepthStencilState:g_ds];
        draw_opaque_runs(enc, mdst, offsets, counts, false);
    }
    [enc setCullMode:MTLCullModeNone];
    [enc setRenderPipelineState:g_sky_pipe];
    [enc setDepthStencilState:g_ds_sky];
    [enc setFragmentTexture:g_sky_noise_3d atIndex:13];
    [enc setFragmentTexture:g_sky_noise_2d atIndex:14];
    [enc setFragmentSamplerState:g_sky_noise_samp atIndex:4];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    if (alpha_count > 0u) {
        [enc setCullMode:MTLCullModeBack];
        [enc setFrontFacingWinding:MTLWindingClockwise];
        [enc setRenderPipelineState:g_pipe_alpha];
        [enc setDepthStencilState:g_ds_alpha];
        draw_alpha_runs(enc, mdst, total, alpha_count);
    }
    [enc endEncoding];
}

// The scene is drawn at width x height and ends up in an image of out_w x out_h.
static void ensure_render_targets(uint32_t width, uint32_t height, uint32_t out_w, uint32_t out_h) {
    if (width == g_rt_w && height == g_rt_h && g_color_tex && g_color_tex.width == out_w && g_color_tex.height == out_h && g_hdr_tex && g_gbuf_nr_tex && g_depth_tex &&
        g_ao_raw_tex && g_ao_blur_tex && g_half_hz_tex && g_ssr_tex && g_ssr_blur_tex && g_ssgi_tex && g_ssgi_blur_tex && g_bloom_tex[0]) {
        return;
    }
    MTLTextureDescriptor *htd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:width height:height mipmapped:NO];
    htd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    htd.storageMode = MTLStorageModePrivate;
    g_hdr_tex = [g_dev newTextureWithDescriptor:htd];
    g_gbuf_nr_tex = [g_dev newTextureWithDescriptor:htd];

    MTLTextureDescriptor *dtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:width height:height mipmapped:NO];
    dtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    dtd.storageMode = MTLStorageModePrivate;
    g_depth_tex = [g_dev newTextureWithDescriptor:dtd];

    uint32_t half_w = width > 1u ? width / 2u : 1u;
    uint32_t half_h = height > 1u ? height / 2u : 1u;
    uint32_t qtr_w = half_w > 1u ? half_w / 2u : 1u;
    uint32_t qtr_h = half_h > 1u ? half_h / 2u : 1u;
    MTLTextureDescriptor *hrtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:half_w height:half_h mipmapped:NO];
    hrtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    hrtd.storageMode = MTLStorageModePrivate;
    g_ao_raw_tex = [g_dev newTextureWithDescriptor:hrtd];
    g_ao_blur_tex = [g_dev newTextureWithDescriptor:hrtd];
    g_half_hz_tex = [g_dev newTextureWithDescriptor:hrtd];
    g_ssr_tex = [g_dev newTextureWithDescriptor:hrtd];
    g_ssr_blur_tex = [g_dev newTextureWithDescriptor:hrtd];

    MTLTextureDescriptor *qrtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:qtr_w height:qtr_h mipmapped:NO];
    qrtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    qrtd.storageMode = MTLStorageModePrivate;
    g_ssgi_tex = [g_dev newTextureWithDescriptor:qrtd];
    g_ssgi_blur_tex = [g_dev newTextureWithDescriptor:qrtd];

    uint32_t bw = width;
    uint32_t bh = height;
    for (uint32_t i = 0u; i < BLOOM_MIPS; i++) {
        bw = bw > 1u ? bw / 2u : 1u;
        bh = bh > 1u ? bh / 2u : 1u;
        MTLTextureDescriptor *btd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:bw height:bh mipmapped:NO];
        btd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        btd.storageMode = MTLStorageModePrivate;
        g_bloom_tex[i] = [g_dev newTextureWithDescriptor:btd];
    }

    MTLTextureDescriptor *ctd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:out_w height:out_h mipmapped:NO];
    ctd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    ctd.storageMode = MTLStorageModePrivate;
    g_color_tex = [g_dev newTextureWithDescriptor:ctd];

    size_t rb_bytes = (size_t)out_w * (size_t)out_h * 4u;
    if (!g_readback_buf || g_readback_cap < rb_bytes) {
        g_readback_buf = [g_dev newBufferWithLength:rb_bytes options:MTLResourceStorageModeShared];
        g_readback_cap = rb_bytes;
    }

    g_rt_w = width;
    g_rt_h = height;
}

bool game_mac_render_rgba(uint32_t width, uint32_t height, uint8_t *out_rgba, size_t cap) {
    @autoreleasepool {
        if (!out_rgba || width == 0u || height == 0u || (size_t)width * (size_t)height * 4u > cap) return false;
        if (!ensure_metal()) return false;
        sync_metal_resources();
        const float scene_scale = fminf(k_render_levels[g_detail_level].scale, g_render_scale);
        const uint32_t scene_w = (uint32_t)fmaxf(roundf((float)width * scene_scale), 1.0f);
        const uint32_t scene_h = (uint32_t)fmaxf(roundf((float)height * scene_scale), 1.0f);
        ensure_render_targets(scene_w, scene_h, width, height);

        MacFrustum frustum;
        mac_extract_frustum(g_cam.view_proj, &frustum);

        uint32_t vis_opaque_counts[SCENE3D_MAX_MESHES] = {0};
        uint32_t culled_opaque_counts[SCENE3D_MAX_MESHES] = {0};
        static uint8_t inst_vis[SCENE3D_MAX_INSTANCES];
        static MacAlphaSortItem alpha_items[SCENE3D_MAX_INSTANCES];
        static uint32_t culled_alpha_idx[SCENE3D_MAX_INSTANCES];
        static uint32_t water_idx[SCENE3D_MAX_INSTANCES];
        uint32_t alpha_count = 0u;
        uint32_t culled_alpha_count = 0u;
        uint32_t water_count = 0u;
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t m = g_insts[i].shape & 0xFFu;
            if (m >= SCENE3D_MAX_MESHES) { inst_vis[i] = 0u; continue; }
            bool vis = mac_instance_visible(&frustum, &g_insts[i]);
            inst_vis[i] = vis ? 1u : 0u;
            if (inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE) {
                // Water has its own pass. It casts no shadow and stays out of the cubemap.
                if (vis) water_idx[water_count++] = i;
                inst_vis[i] = 2u;
                continue;
            }
            if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
                if (vis) {
                    float dx = g_insts[i].pos[0] - g_cam.eye[0];
                    float dy = g_insts[i].pos[1] - g_cam.eye[1];
                    float dz = g_insts[i].pos[2] - g_cam.eye[2];
                    alpha_items[alpha_count++] = (MacAlphaSortItem){ i, dx * dx + dy * dy + dz * dz };
                } else {
                    culled_alpha_idx[culled_alpha_count++] = i;
                }
            } else if (vis) {
                vis_opaque_counts[m]++;
            } else {
                culled_opaque_counts[m]++;
            }
        }
        uint32_t opaque_offsets[SCENE3D_MAX_MESHES];
        uint32_t vis_cursor[SCENE3D_MAX_MESHES];
        uint32_t culled_cursor[SCENE3D_MAX_MESHES];
        uint32_t total_opaque_counts[SCENE3D_MAX_MESHES];
        uint32_t opaque_total = 0u;
        uint32_t vis_opaque_total = 0u;
        for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
            opaque_offsets[m] = opaque_total;
            vis_cursor[m] = opaque_total;
            culled_cursor[m] = opaque_total + vis_opaque_counts[m];
            total_opaque_counts[m] = vis_opaque_counts[m] + culled_opaque_counts[m];
            opaque_total += total_opaque_counts[m];
            vis_opaque_total += vis_opaque_counts[m];
        }
        Scene3DInstance *dst = (Scene3DInstance *)[g_inst_buf contents];
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t m = g_insts[i].shape & 0xFFu;
            if (m >= SCENE3D_MAX_MESHES || inst_vis[i] == 2u) continue;
            if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) == 0u) {
                if (inst_vis[i] != 0u) {
                    dst[vis_cursor[m]++] = g_insts[i];
                } else {
                    dst[culled_cursor[m]++] = g_insts[i];
                }
            }
        }
        if (alpha_count > 1u) {
            mac_sort_alpha_desc(alpha_items, alpha_count);
        }
        for (uint32_t i = 0u; i < alpha_count; i++) {
            dst[opaque_total + i] = g_insts[alpha_items[i].src_idx];
        }
        for (uint32_t i = 0u; i < culled_alpha_count; i++) {
            dst[opaque_total + alpha_count + i] = g_insts[culled_alpha_idx[i]];
        }
        uint32_t total_alpha_count = alpha_count + culled_alpha_count;
        uint32_t water_base = opaque_total + total_alpha_count;
        for (uint32_t i = 0u; i < water_count; i++) {
            dst[water_base + i] = g_insts[water_idx[i]];
        }

        bool draw_sky = g_atmo.sky_params[0] > 0.5f;
        bool want_shadows = g_cam.eye[3] > 0.5f;
        bool shadow_is_moon = false;
        float shadow_light_dir[4] = { g_cam.light_dir[0], g_cam.light_dir[1], g_cam.light_dir[2], g_cam.light_dir[3] };
        if (draw_sky) {
            if (g_atmo.sun_dir_intensity[3] > 0.05f && g_atmo.sun_dir_intensity[1] > 0.02f) {
                shadow_light_dir[0] = g_atmo.sun_dir_intensity[0];
                shadow_light_dir[1] = fmaxf(g_atmo.sun_dir_intensity[1], 0.14f);
                shadow_light_dir[2] = g_atmo.sun_dir_intensity[2];
            } else if (g_atmo.moon_dir_intensity[3] > 0.02f && g_atmo.moon_dir_intensity[1] > 0.02f) {
                shadow_light_dir[0] = g_atmo.moon_dir_intensity[0];
                shadow_light_dir[1] = fmaxf(g_atmo.moon_dir_intensity[1], 0.14f);
                shadow_light_dir[2] = g_atmo.moon_dir_intensity[2];
                shadow_is_moon = true;
            }
        }

        bool any_active_pt_light = false;
        for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
            if (g_point_lights[li].color_intensity[3] > 0.05f && g_point_lights[li].pos_radius[3] > 0.2f) {
                any_active_pt_light = true;
                break;
            }
        }

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        uint32_t prof_ran = 0u;
        uint64_t t_cpu_start = mac_clock_ns(CLOCK_MONOTONIC);
        sync_metal_pbr_arrays(cb);
        bool water_on = sync_metal_water(cb);

        FrameUbo ubo;
        memset(&ubo, 0, sizeof(ubo));
        memcpy(ubo.view_proj, g_cam.view_proj, sizeof(ubo.view_proj));
        (void)mac_invert_mat4(g_cam.view_proj, ubo.inv_view_proj);
        build_light_vp(shadow_light_dir, draw_sky, g_insts, g_inst_count, ubo.light_vp);
        ubo.eye_and_flags[0] = g_cam.eye[0];
        ubo.eye_and_flags[1] = g_cam.eye[1];
        ubo.eye_and_flags[2] = g_cam.eye[2];
        uint32_t flags = (want_shadows ? 8u : 0u) | (shadow_is_moon ? 16u : 0u) | (any_active_pt_light ? 64u : 0u)
            | (mac_cut(RENDER_CUT_SIMPLE) ? 2u : 0u)
            | (mac_cut(RENDER_CUT_SSGI) ? 512u : 0u)
            | (mac_cut(RENDER_CUT_SSR) ? 1024u : 0u);
        memcpy(&ubo.eye_and_flags[3], &flags, sizeof(uint32_t));
        memcpy(ubo.light_dir_amb, g_cam.light_dir, sizeof(ubo.light_dir_amb));
        for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
            memcpy(ubo.point_pos_radius[li], g_point_lights[li].pos_radius, sizeof(float) * 4u);
            memcpy(ubo.point_col_int[li], g_point_lights[li].color_intensity, sizeof(float) * 4u);
        }
        memcpy(ubo.atmo_sun_dir_int, g_atmo.sun_dir_intensity, sizeof(float) * 4u);
        memcpy(ubo.atmo_sun_col_size, g_atmo.sun_color_size, sizeof(float) * 4u);
        memcpy(ubo.atmo_moon_dir_int, g_atmo.moon_dir_intensity, sizeof(float) * 4u);
        memcpy(ubo.atmo_moon_col_stars, g_atmo.moon_color_stars, sizeof(float) * 4u);
        memcpy(ubo.atmo_sky_zenith_fog, g_atmo.sky_zenith_fog, sizeof(float) * 4u);
        memcpy(ubo.atmo_sky_horiz_exp, g_atmo.sky_horizon_exp, sizeof(float) * 4u);
        memcpy(ubo.atmo_gnd_amb_bloom, g_atmo.ground_ambient_bloom, sizeof(float) * 4u);
        memcpy(ubo.atmo_sky_params, g_atmo.sky_params, sizeof(float) * 4u);
        ubo.screen_params[0] = 1.0f / (float)scene_w;
        ubo.screen_params[1] = 1.0f / (float)scene_h;
        ubo.screen_params[2] = (float)width / (float)height;
        memcpy(&ubo.screen_params[3], &g_pbr_layer_mask, sizeof(uint32_t));

        // --- Pass 1: Contact-Hardening PCSS Directional Shadow Map (2048x2048 D32F) ---
        uint64_t shash = mac_shadow_scene_hash(want_shadows, draw_sky, shadow_light_dir, g_insts, g_inst_count);
        if (!g_mac_shadow_valid || g_mac_shadow_hash != shash) {
            MTLRenderPassDescriptor *srp = [MTLRenderPassDescriptor renderPassDescriptor];
            srp.depthAttachment.texture = g_shadow_tex;
            srp.depthAttachment.loadAction = MTLLoadActionClear;
            srp.depthAttachment.storeAction = MTLStoreActionStore;
            srp.depthAttachment.clearDepth = 1.0;
            mac_attach_ts(srp, PROF_SHADOW * 2u, PROF_SHADOW * 2u + 1u);
            prof_ran |= (1u << PROF_SHADOW);
            id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:srp];
            if (want_shadows && opaque_total > 0u) {
                [senc setRenderPipelineState:g_shadow_pipe];
                [senc setDepthStencilState:g_ds];
                [senc setCullMode:MTLCullModeBack];
                [senc setFrontFacingWinding:MTLWindingCounterClockwise];
                [senc setDepthBias:1.2f slopeScale:1.8f clamp:0.0f];
                [senc setVertexBuffer:g_inst_buf offset:0 atIndex:1];
                [senc setVertexBytes:&ubo length:sizeof(ubo) atIndex:2];
                for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                    if (total_opaque_counts[m] == 0u) continue;
                    uint32_t rs = 0u, rl = 0u;
                    for (uint32_t k = 0u; k < total_opaque_counts[m]; k++) {
                        bool casts = (dst[opaque_offsets[m] + k].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u;
                        if (casts) { if (rl == 0u) rs = opaque_offsets[m] + k; rl++; }
                        else if (rl > 0u) { draw_bucket(senc, m, rs, rl); rl = 0u; }
                    }
                    if (rl > 0u) draw_bucket(senc, m, rs, rl);
                }
            }
            [senc endEncoding];
            g_mac_shadow_hash = shash;
            g_mac_shadow_valid = true;
        }

        // --- Pass 2: 4x6 Omnidirectional Point-Light Cube Shadow Atlas (2304x1536 D32F, 384x384/face) ---
        uint64_t pthash = mac_pt_shadow_hash(g_point_lights, g_point_light_count, g_insts, g_inst_count);
        if (want_shadows && any_active_pt_light && (!g_mac_pt_shadow_valid || g_mac_pt_shadow_hash != pthash)) {
            MTLRenderPassDescriptor *ptrp = [MTLRenderPassDescriptor renderPassDescriptor];
            ptrp.depthAttachment.texture = g_pt_shadow_tex;
            ptrp.depthAttachment.loadAction = MTLLoadActionClear;
            ptrp.depthAttachment.storeAction = MTLStoreActionStore;
            ptrp.depthAttachment.clearDepth = 1.0;
            mac_attach_ts(ptrp, PROF_PT_SHADOW * 2u, PROF_PT_SHADOW * 2u + 1u);
            prof_ran |= (1u << PROF_PT_SHADOW);
            id<MTLRenderCommandEncoder> ptenc = [cb renderCommandEncoderWithDescriptor:ptrp];
            if (opaque_total > 0u) {
                [ptenc setRenderPipelineState:g_pt_shadow_pipe];
                [ptenc setDepthStencilState:g_ds];
                [ptenc setCullMode:MTLCullModeBack];
                [ptenc setFrontFacingWinding:MTLWindingCounterClockwise];
                [ptenc setDepthBias:1.6f slopeScale:2.2f clamp:0.0f];
                [ptenc setVertexBuffer:g_inst_buf offset:0 atIndex:1];
                for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
                    if (g_point_lights[li].color_intensity[3] <= 0.05f || g_point_lights[li].pos_radius[3] <= 0.2f) continue;
                    const float *lpos = g_point_lights[li].pos_radius;
                    float far_p = fmaxf(lpos[3], 1.0f);
                    for (uint32_t face = 0u; face < 6u; face++) {
                        MTLViewport vp = {
                            (double)(face * PT_SHADOW_TILE), (double)(li * PT_SHADOW_TILE),
                            (double)PT_SHADOW_TILE, (double)PT_SHADOW_TILE, 0.0, 1.0
                        };
                        MTLScissorRect sc = {
                            face * PT_SHADOW_TILE, li * PT_SHADOW_TILE, PT_SHADOW_TILE, PT_SHADOW_TILE
                        };
                        [ptenc setViewport:vp];
                        [ptenc setScissorRect:sc];
                        PointShadowUbo pt_ubo;
                        build_point_face_vp(lpos, face, 0.18f, far_p, pt_ubo.face_vp);
                        pt_ubo.light_pos_skip[0] = lpos[0];
                        pt_ubo.light_pos_skip[1] = lpos[1];
                        pt_ubo.light_pos_skip[2] = lpos[2];
                        pt_ubo.light_pos_skip[3] = 0.06f;
                        [ptenc setVertexBytes:&pt_ubo length:sizeof(pt_ubo) atIndex:2];
                        for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                            if (total_opaque_counts[m] == 0u) continue;
                            uint32_t rs = 0u, rl = 0u;
                            for (uint32_t k = 0u; k < total_opaque_counts[m]; k++) {
                                const Scene3DInstance *ins = &dst[opaque_offsets[m] + k];
                                bool casts = (ins->shape & SCENE3D_FLAG_CAST_SHADOW) != 0u;
                                if (casts) {
                                    uint32_t mat_id = inst_material(ins);
                                    float dx = ins->pos[0] - lpos[0];
                                    float dy = ins->pos[1] - lpos[1];
                                    float dz = ins->pos[2] - lpos[2];
                                    float d2 = dx * dx + dy * dy + dz * dz;
                                    float max_sc = fmaxf(fabsf(ins->scale[0]), fmaxf(fabsf(ins->scale[1]), fabsf(ins->scale[2])));
                                    float cull_r = far_p + max_sc * 2.0f;
                                    if (mat_id == 7u /* FROSTED_GLASS */ || d2 < 0.06f * 0.06f || d2 > cull_r * cull_r) casts = false;
                                }
                                if (casts) { if (rl == 0u) rs = opaque_offsets[m] + k; rl++; }
                                else if (rl > 0u) { draw_bucket(ptenc, m, rs, rl); rl = 0u; }
                            }
                            if (rl > 0u) draw_bucket(ptenc, m, rs, rl);
                        }
                    }
                }
            }
            [ptenc endEncoding];
            g_mac_pt_shadow_hash = pthash;
            g_mac_pt_shadow_valid = true;
        }

        // --- Pass 3: Real-Time Local HDR Reflection Cubemap (128x128x6 RGBA16F + 5 Mips, amortized like Vulkan) ---
        if (draw_sky) {
            const bool env_water = water_on && g_water_params[WATER_PARAM_LIVE_MAP] < 0.5f;
            uint64_t env_static = mac_env_static_hash(&g_atmo, g_point_light_count);
            uint64_t env_hash = env_water
                ? mac_env_water_hash(&g_atmo, g_point_light_count)
                : mac_env_scene_hash(shash, pthash, &g_atmo, g_point_lights, g_point_light_count, g_insts, g_inst_count);
            if (g_mac_env_water != env_water || g_mac_env_static_hash != env_static) g_mac_env_valid = false;
            g_mac_env_water = env_water;
            g_mac_env_static_hash = env_static;
            const bool whole_cube = !g_mac_env_valid;
            if (whole_cube || g_mac_env_part >= ENV_CUBE_PARTS) {
                g_mac_env_part = (whole_cube || g_mac_env_hash != env_hash) ? 0u : ENV_CUBE_PARTS;
            }
            const uint32_t part = g_mac_env_part;
            if (part < ENV_CUBE_PARTS) {
                static const float probe_pos[3] = { 0.0f, 2.25f, 0.0f };
                for (uint32_t face = 0u; face < 6u; face++) {
                    if (!whole_cube && part != face) continue;
                    FrameUbo cube_ubo = ubo;
                    build_env_cube_vp(probe_pos, face, 0.2f, 140.0f, cube_ubo.view_proj);
                    (void)mac_invert_mat4(cube_ubo.view_proj, cube_ubo.inv_view_proj);
                    cube_ubo.eye_and_flags[0] = probe_pos[0];
                    cube_ubo.eye_and_flags[1] = probe_pos[1];
                    cube_ubo.eye_and_flags[2] = probe_pos[2];
                    uint32_t cflags = flags | 32u;
                    memcpy(&cube_ubo.eye_and_flags[3], &cflags, sizeof(uint32_t));

                    MTLRenderPassDescriptor *crp = [MTLRenderPassDescriptor renderPassDescriptor];
                    crp.colorAttachments[0].texture = g_env_raw_cube;
                    crp.colorAttachments[0].slice = face;
                    crp.colorAttachments[0].level = 0;
                    crp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    crp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    crp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
                    crp.colorAttachments[1].texture = g_env_nr_dummy;
                    crp.colorAttachments[1].loadAction = MTLLoadActionDontCare;
                    crp.colorAttachments[1].storeAction = MTLStoreActionDontCare;
                    crp.depthAttachment.texture = g_env_depth;
                    crp.depthAttachment.loadAction = MTLLoadActionClear;
                    crp.depthAttachment.storeAction = MTLStoreActionDontCare;
                    crp.depthAttachment.clearDepth = 1.0;
                    if (!whole_cube || face == 0u || face == 5u) {
                        mac_attach_ts(crp,
                            (!whole_cube || face == 0u) ? PROF_ENV_CUBE * 2u : MTLCounterDontSample,
                            (!whole_cube || face == 5u) ? PROF_ENV_CUBE * 2u + 1u : MTLCounterDontSample);
                    }
                    prof_ran |= (1u << PROF_ENV_CUBE);

                    id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:crp];
                    [cenc setVertexBytes:&cube_ubo length:sizeof(cube_ubo) atIndex:2];
                    [cenc setFragmentBytes:&cube_ubo length:sizeof(cube_ubo) atIndex:2];

                    if (opaque_total > 0u || total_alpha_count > 0u) {
                        [cenc setCullMode:MTLCullModeBack];
                        // Left-handed cubemap face projection flips winding to CW
                        [cenc setFrontFacingWinding:MTLWindingClockwise];
                        [cenc setVertexBuffer:g_inst_buf offset:0 atIndex:1];
                        [cenc setFragmentTexture:g_shadow_tex atIndex:0];
                        [cenc setFragmentTexture:g_pt_shadow_tex atIndex:2];
                        [cenc setFragmentTexture:g_env_cube atIndex:3];
                        [cenc setFragmentTexture:g_pbr_albedo_arr atIndex:4];
                        [cenc setFragmentTexture:g_pbr_ormh_arr atIndex:5];
                        [cenc setFragmentSamplerState:g_shadow_samp atIndex:0];
                        [cenc setFragmentSamplerState:g_linear_samp atIndex:1];
                        [cenc setFragmentSamplerState:g_cube_samp atIndex:2];
                        [cenc setFragmentSamplerState:g_pbr_samp atIndex:3];
                    }
                    if (opaque_total > 0u) {
                        [cenc setRenderPipelineState:g_pipe];
                        [cenc setDepthStencilState:g_ds];
                        draw_opaque_runs(cenc, dst, opaque_offsets, total_opaque_counts, false);
                    }
                    [cenc setCullMode:MTLCullModeNone];
                    [cenc setRenderPipelineState:g_sky_pipe];
                    [cenc setDepthStencilState:g_ds_sky];
                    [cenc setFragmentTexture:g_sky_noise_3d atIndex:13];
                    [cenc setFragmentTexture:g_sky_noise_2d atIndex:14];
                    [cenc setFragmentSamplerState:g_sky_noise_samp atIndex:4];
                    [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    if (total_alpha_count > 0u) {
                        [cenc setCullMode:MTLCullModeBack];
                        [cenc setFrontFacingWinding:MTLWindingClockwise];
                        [cenc setRenderPipelineState:g_pipe_alpha];
                        [cenc setDepthStencilState:g_ds_alpha];
                        draw_alpha_runs(cenc, dst, opaque_total, total_alpha_count);
                    }
                    [cenc endEncoding];
                }

                // Copy mip 0 raw -> prefiltered cube & generate raw mip chain once all 6 faces are captured
                if (whole_cube || part == 5u) {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    for (uint32_t face = 0u; face < 6u; face++) {
                        [blit copyFromTexture:g_env_raw_cube
                                  sourceSlice:face
                                  sourceLevel:0
                                 sourceOrigin:MTLOriginMake(0, 0, 0)
                                   sourceSize:MTLSizeMake(ENV_CUBE_DIM, ENV_CUBE_DIM, 1)
                                    toTexture:g_env_cube
                             destinationSlice:face
                             destinationLevel:0
                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                    }
                    [blit generateMipmapsForTexture:g_env_raw_cube];
                    [blit endEncoding];
                }

                // Prefilter mip levels 1..4 (roughness 0.25, 0.50, 0.75, 1.00)
                for (uint32_t mip = 1u; mip < ENV_CUBE_MIPS; mip++) {
                    if (!whole_cube && part != 5u + mip) continue;
                    float rough = (float)mip / (float)(ENV_CUBE_MIPS - 1u);
                    for (uint32_t face = 0u; face < 6u; face++) {
                        MTLRenderPassDescriptor *prp = [MTLRenderPassDescriptor renderPassDescriptor];
                        prp.colorAttachments[0].texture = g_env_cube;
                        prp.colorAttachments[0].slice = face;
                        prp.colorAttachments[0].level = mip;
                        prp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        prp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        bool is_first = whole_cube ? (mip == 1u && face == 0u) : (face == 0u);
                        bool is_last = whole_cube ? (mip == ENV_CUBE_MIPS - 1u && face == 5u) : (face == 5u);
                        if (is_first || is_last) {
                            mac_attach_ts(prp,
                                is_first ? PROF_PREFILTER * 2u : MTLCounterDontSample,
                                is_last ? PROF_PREFILTER * 2u + 1u : MTLCounterDontSample);
                        }
                        prof_ran |= (1u << PROF_PREFILTER);
                        id<MTLRenderCommandEncoder> penc = [cb renderCommandEncoderWithDescriptor:prp];
                        [penc setRenderPipelineState:g_prefilter_pipe];
                        PrefilterUbo pf = { face, rough, (float)mip, 0.0f };
                        [penc setFragmentBytes:&pf length:sizeof(pf) atIndex:0];
                        [penc setFragmentTexture:g_env_raw_cube atIndex:0];
                        [penc setFragmentSamplerState:g_cube_samp atIndex:0];
                        [penc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [penc endEncoding];
                    }
                }
                if (part == 0u) g_mac_env_hash = env_hash;
                g_mac_env_part = whole_cube ? ENV_CUBE_PARTS : part + 1u;
                g_mac_env_valid = true;
            }
        } else {
            g_mac_env_valid = false;
        }

        float water_uv[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        float mirror_uv[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
        bool has_mirror_water = false;
        if (water_on && water_count > 0u) {
            (void)mac_water_uv_bounds(g_cam.view_proj, &dst[water_base], water_count, false, 0.0f, 0.15f, water_uv);
            if (draw_sky && g_water_params[WATER_PARAM_MIRROR] > 0.0f) {
                has_mirror_water = mac_water_uv_bounds(
                    g_cam.view_proj, &dst[water_base], water_count, true, g_water_params[WATER_PARAM_LEVEL], 0.10f, mirror_uv);
            }
        }

        if (has_mirror_water) {
            prof_ran |= (1u << PROF_MIRROR);
            record_mirror(cb, &ubo, mirror_uv);
        }

        // --- Pass 4: Main RGBA16F HDR + MRT #1 Normal/Roughness/Reflectivity GBuffer ---
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = g_hdr_tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(
            g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0);
        rp.colorAttachments[1].texture = g_gbuf_nr_tex;
        rp.colorAttachments[1].loadAction = MTLLoadActionClear;
        rp.colorAttachments[1].storeAction = MTLStoreActionStore;
        rp.colorAttachments[1].clearColor = MTLClearColorMake(0.0, 0.0, 1.0, 0.0);
        rp.depthAttachment.texture = g_depth_tex;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;
        mac_attach_ts(rp, PROF_MAIN * 2u, PROF_MAIN * 2u + 1u);
        prof_ran |= (1u << PROF_MAIN);

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (draw_sky || vis_opaque_total > 0u || alpha_count > 0u || water_count > 0u) {
            [enc setVertexBytes:&ubo length:sizeof(ubo) atIndex:2];
            [enc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];

            if (water_on) bind_water(enc);

            if (vis_opaque_total > 0u || alpha_count > 0u || water_count > 0u) {
                [enc setCullMode:MTLCullModeBack];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                bind_scene_textures(enc);
            }

            if (vis_opaque_total > 0u) {
                [enc setRenderPipelineState:g_pipe];
                [enc setDepthStencilState:g_ds];
                draw_opaque_runs(enc, dst, opaque_offsets, vis_opaque_counts, water_on);
            }

            // Draw sky AFTER opaque geometry so hidden clouds/ocean are rejected by early-Z.
            if (draw_sky) {
                [enc setCullMode:MTLCullModeNone];
                [enc setRenderPipelineState:g_sky_pipe];
                [enc setDepthStencilState:g_ds_sky];
                [enc setFragmentTexture:g_sky_noise_3d atIndex:13];
                [enc setFragmentTexture:g_sky_noise_2d atIndex:14];
                [enc setFragmentSamplerState:g_sky_noise_samp atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (alpha_count > 0u || water_count > 0u) {
                    [enc setCullMode:MTLCullModeBack];
                    [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                }
            }

            if (water_on && water_count > 0u && g_water_params[WATER_PARAM_REFRACTION] > 0.0f) {
                // The water bends what lies behind it, so take a copy of that and go on.
                [enc endEncoding];
                MTLRenderPassDescriptor *crp = [MTLRenderPassDescriptor renderPassDescriptor];
                crp.colorAttachments[0].texture = g_scene_copy_tex;
                crp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                crp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(crp, PROF_SCENE_COPY * 2u, PROF_SCENE_COPY * 2u + 1u);
                prof_ran |= (1u << PROF_SCENE_COPY);
                id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:crp];
                NSUInteger cx0 = (NSUInteger)floor((double)water_uv[0] * (double)scene_w);
                NSUInteger cy0 = (NSUInteger)floor((double)water_uv[1] * (double)scene_h);
                NSUInteger cx1 = (NSUInteger)ceil((double)water_uv[2] * (double)scene_w);
                NSUInteger cy1 = (NSUInteger)ceil((double)water_uv[3] * (double)scene_h);
                if (cx1 > scene_w) cx1 = scene_w;
                if (cy1 > scene_h) cy1 = scene_h;
                if (cx0 < cx1 && cy0 < cy1) {
                    MTLScissorRect csc = { cx0, cy0, cx1 - cx0, cy1 - cy0 };
                    [cenc setScissorRect:csc];
                }
                [cenc setRenderPipelineState:g_scene_copy_pipe];
                [cenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [cenc setFragmentTexture:g_depth_tex atIndex:0];
                [cenc setFragmentTexture:g_hdr_tex atIndex:1];
                [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [cenc endEncoding];

                rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                rp.colorAttachments[1].loadAction = MTLLoadActionLoad;
                rp.depthAttachment.loadAction = MTLLoadActionLoad;
                mac_attach_ts(rp, PROF_WATER * 2u, PROF_WATER * 2u + 1u);
                prof_ran |= (1u << PROF_WATER);
                enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setVertexBytes:&ubo length:sizeof(ubo) atIndex:2];
                [enc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [enc setCullMode:MTLCullModeBack];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                bind_water(enc);
                bind_scene_textures(enc);
            }

            if (water_on && water_count > 0u) {
                [enc setRenderPipelineState:g_pipe_water];
                [enc setDepthStencilState:g_ds];
                uint32_t i = 0u;
                while (i < water_count) {
                    uint32_t wm = dst[water_base + i].shape & 0xFFu;
                    uint32_t run = 1u;
                    while (i + run < water_count && (dst[water_base + i + run].shape & 0xFFu) == wm) run++;
                    draw_bucket(enc, wm, water_base + i, run);
                    i += run;
                }
            }

            if (alpha_count > 0u) {
                [enc setRenderPipelineState:g_pipe_alpha];
                [enc setDepthStencilState:g_ds_alpha];
                draw_alpha_runs(enc, dst, opaque_total, alpha_count);
            }
        }
        [enc endEncoding];

        // --- Pass 5: Half-Res Horizon GTAO (Exact GBuffer Normals) + 5x5 Depth-Aware Bilateral Blur ---
        {
            MTLRenderPassDescriptor *aorp = [MTLRenderPassDescriptor renderPassDescriptor];
            aorp.colorAttachments[0].texture = g_ao_raw_tex;
            aorp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            aorp.colorAttachments[0].storeAction = MTLStoreActionStore;
            mac_attach_ts(aorp, PROF_GTAO * 2u, PROF_GTAO * 2u + 1u);
            prof_ran |= (1u << PROF_GTAO);
            id<MTLRenderCommandEncoder> aoenc = [cb renderCommandEncoderWithDescriptor:aorp];
            [aoenc setRenderPipelineState:g_gtao_pipe];
            [aoenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
            [aoenc setFragmentTexture:g_depth_tex atIndex:0];
            [aoenc setFragmentTexture:g_gbuf_nr_tex atIndex:1];
            [aoenc setFragmentSamplerState:g_shadow_samp atIndex:0];
            [aoenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [aoenc endEncoding];

            MTLRenderPassDescriptor *brp = [MTLRenderPassDescriptor renderPassDescriptor];
            brp.colorAttachments[0].texture = g_ao_blur_tex;
            brp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            brp.colorAttachments[0].storeAction = MTLStoreActionStore;
            mac_attach_ts(brp, PROF_GTAO_BLUR * 2u, PROF_GTAO_BLUR * 2u + 1u);
            prof_ran |= (1u << PROF_GTAO_BLUR);
            id<MTLRenderCommandEncoder> benc = [cb renderCommandEncoderWithDescriptor:brp];
            [benc setRenderPipelineState:g_gtao_blur_pipe];
            [benc setFragmentTexture:g_ao_raw_tex atIndex:0];
            [benc setFragmentSamplerState:g_shadow_samp atIndex:0];
            [benc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [benc endEncoding];
        }

        // --- Pass 5B: Half-Res HDR+Z Downsample + SSR + SSGI + Cross-Bilateral Spatial Denoise ---
        {
            if (!mac_cut(RENDER_CUT_SSR) || !mac_cut(RENDER_CUT_SSGI)) {
                MTLRenderPassDescriptor *hzrp = [MTLRenderPassDescriptor renderPassDescriptor];
                hzrp.colorAttachments[0].texture = g_half_hz_tex;
                hzrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                hzrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> hzenc = [cb renderCommandEncoderWithDescriptor:hzrp];
                [hzenc setRenderPipelineState:g_half_hz_pipe];
                [hzenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [hzenc setFragmentTexture:g_depth_tex atIndex:0];
                [hzenc setFragmentTexture:g_hdr_tex atIndex:1];
                [hzenc setFragmentSamplerState:g_clamp_linear_samp atIndex:0];
                [hzenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [hzenc endEncoding];
            }

            if (!mac_cut(RENDER_CUT_SSR)) {
                MTLRenderPassDescriptor *ssrrp = [MTLRenderPassDescriptor renderPassDescriptor];
                ssrrp.colorAttachments[0].texture = g_ssr_tex;
                ssrrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                ssrrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(ssrrp, PROF_SSR * 2u, PROF_SSR * 2u + 1u);
                prof_ran |= (1u << PROF_SSR);
                id<MTLRenderCommandEncoder> ssrenc = [cb renderCommandEncoderWithDescriptor:ssrrp];
                [ssrenc setRenderPipelineState:g_ssr_pipe];
                [ssrenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [ssrenc setFragmentTexture:g_depth_tex atIndex:0];
                [ssrenc setFragmentTexture:g_gbuf_nr_tex atIndex:1];
                [ssrenc setFragmentTexture:g_hdr_tex atIndex:2];
                [ssrenc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [ssrenc setFragmentSamplerState:g_clamp_linear_samp atIndex:1];
                [ssrenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ssrenc endEncoding];

                MTLRenderPassDescriptor *ssrbrp = [MTLRenderPassDescriptor renderPassDescriptor];
                ssrbrp.colorAttachments[0].texture = g_ssr_blur_tex;
                ssrbrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                ssrbrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(ssrbrp, PROF_SSR_BLUR * 2u, PROF_SSR_BLUR * 2u + 1u);
                prof_ran |= (1u << PROF_SSR_BLUR);
                id<MTLRenderCommandEncoder> ssrbenc = [cb renderCommandEncoderWithDescriptor:ssrbrp];
                [ssrbenc setRenderPipelineState:g_ssr_blur_pipe];
                [ssrbenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [ssrbenc setFragmentTexture:g_ssr_tex atIndex:0];
                [ssrbenc setFragmentTexture:g_half_hz_tex atIndex:1];
                [ssrbenc setFragmentTexture:g_gbuf_nr_tex atIndex:2];
                [ssrbenc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [ssrbenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ssrbenc endEncoding];
            }

            if (!mac_cut(RENDER_CUT_SSGI)) {
                // Raw SSGI -> g_ssgi_blur_tex, then separable H -> g_ssgi_tex, V -> g_ssgi_blur_tex
                MTLRenderPassDescriptor *ssgirp = [MTLRenderPassDescriptor renderPassDescriptor];
                ssgirp.colorAttachments[0].texture = g_ssgi_blur_tex;
                ssgirp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                ssgirp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(ssgirp, PROF_SSGI * 2u, PROF_SSGI * 2u + 1u);
                prof_ran |= (1u << PROF_SSGI);
                id<MTLRenderCommandEncoder> ssgienc = [cb renderCommandEncoderWithDescriptor:ssgirp];
                [ssgienc setRenderPipelineState:g_ssgi_pipe];
                [ssgienc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [ssgienc setFragmentTexture:g_depth_tex atIndex:0];
                [ssgienc setFragmentTexture:g_gbuf_nr_tex atIndex:1];
                [ssgienc setFragmentTexture:g_half_hz_tex atIndex:2];
                [ssgienc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [ssgienc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ssgienc endEncoding];

                float half_tx = 1.0f / (float)g_ssgi_tex.width;
                float half_ty = 1.0f / (float)g_ssgi_tex.height;
                float dir_h[4] = { half_tx, 0.0f, 0.0f, 0.0f };
                float dir_v[4] = { 0.0f, half_ty, 0.0f, 0.0f };

                MTLRenderPassDescriptor *ssgihrp = [MTLRenderPassDescriptor renderPassDescriptor];
                ssgihrp.colorAttachments[0].texture = g_ssgi_tex;
                ssgihrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                ssgihrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(ssgihrp, PROF_SSGI_BLUR * 2u, MTLCounterDontSample);
                prof_ran |= (1u << PROF_SSGI_BLUR);
                id<MTLRenderCommandEncoder> ssgihenc = [cb renderCommandEncoderWithDescriptor:ssgihrp];
                [ssgihenc setRenderPipelineState:g_ssgi_blur_pipe];
                [ssgihenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [ssgihenc setFragmentBytes:dir_h length:sizeof(dir_h) atIndex:3];
                [ssgihenc setFragmentTexture:g_ssgi_blur_tex atIndex:0];
                [ssgihenc setFragmentTexture:g_half_hz_tex atIndex:1];
                [ssgihenc setFragmentTexture:g_gbuf_nr_tex atIndex:2];
                [ssgihenc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [ssgihenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ssgihenc endEncoding];

                MTLRenderPassDescriptor *ssgibrp = [MTLRenderPassDescriptor renderPassDescriptor];
                ssgibrp.colorAttachments[0].texture = g_ssgi_blur_tex;
                ssgibrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                ssgibrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mac_attach_ts(ssgibrp, MTLCounterDontSample, PROF_SSGI_BLUR * 2u + 1u);
                id<MTLRenderCommandEncoder> ssgibenc = [cb renderCommandEncoderWithDescriptor:ssgibrp];
                [ssgibenc setRenderPipelineState:g_ssgi_blur_pipe];
                [ssgibenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
                [ssgibenc setFragmentBytes:dir_v length:sizeof(dir_v) atIndex:3];
                [ssgibenc setFragmentTexture:g_ssgi_tex atIndex:0];
                [ssgibenc setFragmentTexture:g_half_hz_tex atIndex:1];
                [ssgibenc setFragmentTexture:g_gbuf_nr_tex atIndex:2];
                [ssgibenc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [ssgibenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [ssgibenc endEncoding];
            }
        }

        // --- Pass 6: 5-Mip Energy-Conserving Jimenez Dual-Kawase HDR Bloom ---
        if (g_atmo.ground_ambient_bloom[3] > 0.001f) {
            // Prefilter + Downsample mip 0 (with Karis average)
            MTLRenderPassDescriptor *prp = [MTLRenderPassDescriptor renderPassDescriptor];
            prp.colorAttachments[0].texture = g_bloom_tex[0];
            prp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            prp.colorAttachments[0].storeAction = MTLStoreActionStore;
            mac_attach_ts(prp, PROF_BLOOM * 2u, MTLCounterDontSample);
            prof_ran |= (1u << PROF_BLOOM);
            id<MTLRenderCommandEncoder> penc = [cb renderCommandEncoderWithDescriptor:prp];
            [penc setRenderPipelineState:g_bloom_prefilter_pipe];
            [penc setFragmentTexture:g_hdr_tex atIndex:0];
            [penc setFragmentSamplerState:g_clamp_linear_samp atIndex:0];
            [penc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [penc endEncoding];

            // Downsample mips 1..4
            for (uint32_t i = 1u; i < BLOOM_MIPS; i++) {
                MTLRenderPassDescriptor *drp = [MTLRenderPassDescriptor renderPassDescriptor];
                drp.colorAttachments[0].texture = g_bloom_tex[i];
                drp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                drp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> denc = [cb renderCommandEncoderWithDescriptor:drp];
                [denc setRenderPipelineState:g_bloom_down_pipe];
                [denc setFragmentTexture:g_bloom_tex[i - 1u] atIndex:0];
                [denc setFragmentSamplerState:g_clamp_linear_samp atIndex:0];
                [denc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [denc endEncoding];
            }

            // Additive 9-tap tent upsample mips 4->3->2->1->0
            for (int i = (int)BLOOM_MIPS - 1; i > 0; i--) {
                MTLRenderPassDescriptor *urp = [MTLRenderPassDescriptor renderPassDescriptor];
                urp.colorAttachments[0].texture = g_bloom_tex[i - 1];
                urp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                urp.colorAttachments[0].storeAction = MTLStoreActionStore;
                if (i == 1) mac_attach_ts(urp, MTLCounterDontSample, PROF_BLOOM * 2u + 1u);
                id<MTLRenderCommandEncoder> uenc = [cb renderCommandEncoderWithDescriptor:urp];
                [uenc setRenderPipelineState:g_bloom_up_pipe];
                [uenc setFragmentTexture:g_bloom_tex[i] atIndex:0];
                [uenc setFragmentSamplerState:g_clamp_linear_samp atIndex:0];
                [uenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [uenc endEncoding];
            }
        }

        // --- Pass 7: Final Composite + SSGI + SSR + AgX Punchy Tone Mapping + Optical Post -> RGBA8 ---
        {
            float sun_pc[4] = { 0.5f, 0.5f, 0.0f, mac_lens_bits() };
            if (draw_sky && g_atmo.sun_dir_intensity[3] > 0.2f &&
                g_atmo.sun_dir_intensity[1] < 0.35f && g_atmo.sun_dir_intensity[1] > -0.04f) {
                float sx = g_atmo.sun_dir_intensity[0], sy = g_atmo.sun_dir_intensity[1], sz = g_atmo.sun_dir_intensity[2];
                float sl = sqrtf(sx * sx + sy * sy + sz * sz);
                if (sl > 1e-4f) {
                    sx /= sl; sy /= sl; sz /= sl;
                    const float *inv = ubo.inv_view_proj;
                    float w0 = (inv[15] >= 0.0f) ? fmaxf(inv[15], 1e-5f) : fminf(inv[15], -1e-5f);
                    float p0x = inv[12] / w0, p0y = inv[13] / w0, p0z = inv[14] / w0;
                    float c1w = inv[11] * 0.9f + inv[15];
                    float w1 = (c1w >= 0.0f) ? fmaxf(c1w, 1e-5f) : fminf(c1w, -1e-5f);
                    float p1x = (inv[8] * 0.9f + inv[12]) / w1;
                    float p1y = (inv[9] * 0.9f + inv[13]) / w1;
                    float p1z = (inv[10] * 0.9f + inv[14]) / w1;
                    float fx = p1x - p0x, fy = p1y - p0y, fz = p1z - p0z;
                    float fl = sqrtf(fx * fx + fy * fy + fz * fz);
                    float fwd_dot = (fl > 1e-5f) ? ((fx * sx + fy * sy + fz * sz) / fl) : 0.0f;
                    if (fwd_dot > 0.25f) {
                        float px = g_cam.eye[0] + sx * 200.0f;
                        float py = g_cam.eye[1] + sy * 200.0f;
                        float pz = g_cam.eye[2] + sz * 200.0f;
                        const float *m = g_cam.view_proj;
                        float cx = m[0] * px + m[4] * py + m[8]  * pz + m[12];
                        float cy = m[1] * px + m[5] * py + m[9]  * pz + m[13];
                        float cw = m[3] * px + m[7] * py + m[11] * pz + m[15];
                        if (cw > 1e-4f) {
                            float t_el0 = fminf(fmaxf((sy + 0.02f) / 0.06f, 0.0f), 1.0f);
                            float t_el1 = fminf(fmaxf((0.35f - sy) / 0.23f, 0.0f), 1.0f);
                            float elev_fade = (t_el0 * t_el0 * (3.0f - 2.0f * t_el0)) * (t_el1 * t_el1 * (3.0f - 2.0f * t_el1));
                            float t_al = fminf(fmaxf((fwd_dot - 0.25f) / 0.30f, 0.0f), 1.0f);
                            float align_fade = t_al * t_al * (3.0f - 2.0f * t_al);
                            float sun_i = fminf(fmaxf(g_atmo.sun_dir_intensity[3], 0.0f), 2.2f);
                            sun_pc[0] = (cx / cw) * 0.5f + 0.5f;
                            sun_pc[1] = (cy / cw) * 0.5f + 0.5f;
                            sun_pc[2] = elev_fade * align_fade * sun_i;
                        }
                    }
                }
            }
            MTLRenderPassDescriptor *crp = [MTLRenderPassDescriptor renderPassDescriptor];
            crp.colorAttachments[0].texture = g_color_tex;
            crp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            crp.colorAttachments[0].storeAction = MTLStoreActionStore;
            mac_attach_ts(crp, PROF_TONEMAP * 2u, PROF_TONEMAP * 2u + 1u);
            prof_ran |= (1u << PROF_TONEMAP);
            id<MTLRenderCommandEncoder> cenc = [cb renderCommandEncoderWithDescriptor:crp];
            [cenc setRenderPipelineState:g_composite_pipe];
            [cenc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];
            [cenc setFragmentBytes:sun_pc length:sizeof(sun_pc) atIndex:3];
            [cenc setFragmentTexture:g_hdr_tex atIndex:0];
            [cenc setFragmentTexture:g_ao_blur_tex atIndex:1];
            [cenc setFragmentTexture:g_bloom_tex[0] atIndex:2];
            [cenc setFragmentTexture:g_depth_tex atIndex:3];
            [cenc setFragmentTexture:g_gbuf_nr_tex atIndex:4];
            [cenc setFragmentTexture:g_ssr_blur_tex atIndex:5];
            [cenc setFragmentTexture:g_ssgi_blur_tex atIndex:6];
            [cenc setFragmentSamplerState:g_clamp_linear_samp atIndex:0];
            [cenc setFragmentSamplerState:g_shadow_samp atIndex:1];
            [cenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [cenc endEncoding];
        }

        // GPU hardware DMA linearizes tiled g_color_tex into linear shared buffer (eliminates 3ms CPU deswizzle).
        {
            id<MTLBlitCommandEncoder> rblit = [cb blitCommandEncoder];
            [rblit copyFromTexture:g_color_tex
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:MTLOriginMake(0, 0, 0)
                        sourceSize:MTLSizeMake(width, height, 1)
                          toBuffer:g_readback_buf
                 destinationOffset:0
            destinationBytesPerRow:width * 4u
          destinationBytesPerImage:(size_t)width * (size_t)height * 4u];
            [rblit endEncoding];
        }

        uint64_t t0 = mac_clock_ns(CLOCK_MONOTONIC);
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mac_clock_ns(CLOCK_MONOTONIC);

        double gpu_s = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
        if (gpu_s > 0.0) {
            g_mac_gpu_supported = 1u;
            g_mac_gpu_time_ns += (uint64_t)(gpu_s * 1e9);
        }

        memcpy(out_rgba, [g_readback_buf contents], (size_t)width * (size_t)height * 4u);
        uint64_t t2 = mac_clock_ns(CLOCK_MONOTONIC);

        if (mac_profile_enabled()) {
            double enc_ms = t0 >= t_cpu_start ? (double)(t0 - t_cpu_start) / 1e6 : 0.0;
            double wait_ms = t1 >= t0 ? (double)(t1 - t0) / 1e6 : 0.0;
            double gpu_ms = gpu_s * 1000.0;
            double copy_ms = t2 >= t1 ? (double)(t2 - t1) / 1e6 : 0.0;
            fprintf(stderr, "PROF total_gpu=%.3fms wait=%.3fms enc=%.3fms copy=%.3fms",
                gpu_ms, wait_ms, enc_ms, copy_ms);
            if (g_ts_buf) {
                NSData *data = [g_ts_buf resolveCounterRange:NSMakeRange(0, PROF_PASS_COUNT * 2u)];
                if (data && data.length >= sizeof(MTLCounterResultTimestamp) * PROF_PASS_COUNT * 2u) {
                    const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)data.bytes;
                    uint64_t tmin = UINT64_MAX, tmax = 0u;
                    for (uint32_t p = 0u; p < PROF_PASS_COUNT; p++) {
                        if ((prof_ran & (1u << p)) == 0u) continue;
                        uint64_t a = ts[p * 2u].timestamp;
                        uint64_t b = ts[p * 2u + 1u].timestamp;
                        if (a != MTLCounterErrorValue && a < tmin) tmin = a;
                        if (b != MTLCounterErrorValue && b > tmax) tmax = b;
                    }
                    double tick_ms = (tmax > tmin && gpu_ms > 0.0) ? (gpu_ms / (double)(tmax - tmin)) : 1e-6;
                    for (uint32_t p = 0u; p < PROF_PASS_COUNT; p++) {
                        if ((prof_ran & (1u << p)) == 0u) continue;
                        uint64_t a = ts[p * 2u].timestamp;
                        uint64_t b = ts[p * 2u + 1u].timestamp;
                        if (a != MTLCounterErrorValue && b != MTLCounterErrorValue && b > a) {
                            double pms = (double)(b - a) * tick_ms;
                            double pct = gpu_ms > 0.0 ? 100.0 * pms / gpu_ms : 0.0;
                            fprintf(stderr, " %s=%.2fms(%.0f%%)", k_prof_names[p], pms, pct);
                        }
                    }
                }
            }
            fprintf(stderr, "\n");
        }

        g_last_target_w = width;
        g_last_target_h = height;
        g_last_render_ms = t1 >= t0 ? (float)((double)(t1 - t0) / 1000000.0) : 0.0f;
        g_last_copy_ms = t2 >= t1 ? (float)((double)(t2 - t1) / 1000000.0) : 0.0f;
        if (!g_mac_gpu_label[0] && g_dev && g_dev.name) {
            snprintf(g_mac_gpu_label, sizeof(g_mac_gpu_label), "%s  Metal", [g_dev.name UTF8String]);
        }
        return true;
    }
}

void game_mac_shutdown(void) {
    game_audio_stop();
    g_color_tex = nil;
    g_readback_buf = nil;
    g_readback_cap = 0u;
    g_hdr_tex = nil;
    g_gbuf_nr_tex = nil;
    g_depth_tex = nil;
    g_ao_raw_tex = nil;
    g_ao_blur_tex = nil;
    g_half_hz_tex = nil;
    g_ssr_tex = nil;
    g_ssr_blur_tex = nil;
    g_ssgi_tex = nil;
    g_ssgi_blur_tex = nil;
    g_scene_copy_tex = nil;
    g_mirror_tex = nil;
    g_mirror_nr_tex = nil;
    g_mirror_depth_tex = nil;
    for (uint32_t i = 0u; i < SCENE3D_WATER_TEXTURES; i++) {
        g_water_tex[i] = nil;
        g_water_tex_gen[i] = 0u;
    }
    for (uint32_t i = 0u; i < BLOOM_MIPS; i++) {
        g_bloom_tex[i] = nil;
    }
    g_rt_w = 0u; g_rt_h = 0u;
    g_mac_shadow_valid = false;
    g_mac_pt_shadow_valid = false;
    g_mac_env_valid = false;
    g_mac_env_part = ENV_CUBE_PARTS;
}

uint32_t game_mac_find_font(const uint8_t *name, size_t name_len, uint8_t *out, size_t out_len) {
    if (!name || name_len == 0u || name_len >= 128u || !out || out_len == 0u) return 0u;
    char fname[128];
    memcpy(fname, name, name_len);
    fname[name_len] = '\0';

    const char *kit_root = getenv("BLOOD_GAME_KIT_ROOT");
    const char *home = getenv("HOME");
    char cand[1024];

    const char *prefixes[5] = {
        "assets/fonts",
        "android/assets/fonts",
        NULL,
        NULL,
        NULL,
    };
    char p2[512], p3[512], p4[512];
    if (kit_root && kit_root[0]) {
        snprintf(p2, sizeof(p2), "%s/android/assets/fonts", kit_root);
        prefixes[2] = p2;
    }
    if (home && home[0]) {
        snprintf(p3, sizeof(p3), "%s/.local/share/blood-game-kit/assets/fonts", home);
        prefixes[3] = p3;
        snprintf(p4, sizeof(p4), "%s/Library/Fonts", home);
        prefixes[4] = p4;
    }

    for (int i = 0; i < 5; i++) {
        if (!prefixes[i]) continue;
        int n = snprintf(cand, sizeof(cand), "%s/%s", prefixes[i], fname);
        if (n > 0 && (size_t)n < sizeof(cand) && access(cand, R_OK) == 0) {
            size_t copy = (size_t)n < out_len ? (size_t)n : out_len;
            memcpy(out, cand, copy);
            return (uint32_t)copy;
        }
    }
    return 0u;
}
