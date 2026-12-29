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

#define SCENE3D_SHAPE_BOX        0u
#define SCENE3D_SHAPE_SPHERE     1u
#define SCENE3D_SHAPE_CAPSULE    2u
#define SCENE3D_FIRST_CUSTOM     3u
#define SCENE3D_MAX_MESHES       64u
#define SCENE3D_MAX_TEXTURES     32u
#define SCENE3D_FLAG_FLOOR_GRID  0x100u
#define SCENE3D_FLAG_CAST_SHADOW 0x200u
#define SCENE3D_FLAG_ALPHA_BLEND 0x400u
#define SCENE3D_FLAG_UNLIT       0x800u
#define SCENE3D_TEX_SHIFT        16u
#define SCENE3D_TEX_MASK         0x1Fu
#define SCENE3D_MAX_INSTANCES    2048u
#define SCENE3D_MAX_POINT_LIGHTS 4u
#define SHADOW_MAP_DIM           2048u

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
} FrameUbo;

_Static_assert(sizeof(FrameUbo) == 480u, "FrameUbo must be 480 bytes");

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
    uint64_t gen;
} CpuMesh;

typedef struct CpuTex {
    uint8_t *rgba;
    uint32_t w, h;
    uint64_t gen;
} CpuTex;

static CpuMesh g_cpu_meshes[SCENE3D_MAX_MESHES];
static CpuTex g_cpu_tex[SCENE3D_MAX_TEXTURES];
static uint64_t g_gen = 1u;
static uint64_t g_mac_shadow_hash = 0u;
static bool g_mac_shadow_valid = false;

static uint64_t mac_fnv_bytes(uint64_t h, const void *ptr, size_t n) {
    const uint8_t *b = (const uint8_t *)ptr;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211uLL;
    }
    return h;
}

static uint64_t mac_shadow_scene_hash(bool want_shadows, const float light_dir[4], const Scene3DInstance *insts, uint32_t count) {
    uint64_t h = 14695981039346656037uLL;
    uint32_t flag = want_shadows ? 1u : 0u;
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
    for (size_t i = 0u; i < vcount; i++) {
        float x = vc[i].pos[0], y = vc[i].pos[1], z = vc[i].pos[2];
        float r2 = x * x + y * y + z * z;
        if (r2 > max_r2) max_r2 = r2;
    }
    free(g_cpu_meshes[slot].verts);
    free(g_cpu_meshes[slot].inds);
    g_cpu_meshes[slot] = (CpuMesh){ vc, (uint32_t)vcount, ic, (uint32_t)icount, sqrtf(max_r2) * 1.05f, ++g_gen };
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
    out->gpu_supported = 0u;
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
};

struct SkyVsOut {
    float4 position [[position]];
    float2 ndc;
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

constant float2 kPoisson16[16] = {
    float2(-0.94201624f, -0.39906216f), float2( 0.94558609f, -0.76890725f),
    float2(-0.09418410f, -0.92938870f), float2( 0.34495938f,  0.29387760f),
    float2(-0.91588581f,  0.45771432f), float2(-0.81544232f, -0.87912464f),
    float2(-0.38277543f,  0.27676845f), float2( 0.97484398f,  0.75648379f),
    float2( 0.44323325f, -0.97511554f), float2( 0.53742981f, -0.47373420f),
    float2(-0.26496911f, -0.41893023f), float2( 0.79197514f,  0.19090188f),
    float2(-0.24188840f,  0.99706507f), float2(-0.81409955f,  0.91437590f),
    float2( 0.19984126f,  0.78641367f), float2( 0.14383161f, -0.14100790f)
};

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

inline float3 aces_tonemap(float3 x) {
    float3 v = max(x, float3(0.0f));
    return clamp((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
}

inline float3 safe_normalize(float3 v, float3 fb) {
    float l = length(v);
    return (l > 1e-5f) ? (v / l) : fb;
}

inline float hash21(float2 p) {
    float3 p3 = fract(float3(p.x, p.y, p.x) * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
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

inline float3 eval_stars(float3 V, float star_vis, float time) {
    if (star_vis <= 0.005f || V.y <= 0.02f) return float3(0.0f);
    float3 acc = float3(0.0f);
    {
        float3 p = V * 115.0f;
        float3 cell = floor(p);
        float3 f = fract(p) - 0.5f;
        float3 rnd = hash33(cell);
        if (rnd.x > 0.962f) {
            float3 off = (rnd - 0.5f) * 0.65f;
            float d = length(f - off);
            float core = smoothstep(0.14f, 0.0f, d);
            float twinkle = 0.72f + 0.28f * sin(time * 1.7f + rnd.y * 62.8318f);
            float3 tint = mix(float3(0.75f, 0.85f, 1.0f), float3(1.0f, 0.92f, 0.78f), rnd.z);
            acc += tint * (core * core * twinkle * 2.2f);
        }
    }
    {
        float3 p = V * 230.0f + float3(41.3f, 19.7f, 73.1f);
        float3 cell = floor(p);
        float3 f = fract(p) - 0.5f;
        float3 rnd = hash33(cell);
        if (rnd.x > 0.945f) {
            float3 off = (rnd - 0.5f) * 0.68f;
            float d = length(f - off);
            float core = smoothstep(0.13f, 0.0f, d);
            float twinkle = 0.78f + 0.22f * sin(time * 2.3f + rnd.y * 62.8318f);
            float3 tint = mix(float3(0.78f, 0.86f, 1.0f), float3(1.0f, 0.96f, 0.88f), rnd.z);
            acc += tint * (core * core * twinkle * 0.95f);
        }
    }
    float horiz_mask = smoothstep(0.02f, 0.22f, V.y);
    return acc * (star_vis * horiz_mask);
}

inline float D_GGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (NdotH * NdotH) * (a2 - 1.0f) + 1.0f;
    return a2 / max(kPi * denom * denom, 1e-6f);
}

inline float G_SchlickGGX(float NdotX, float k) {
    return NdotX / max(NdotX * (1.0f - k) + k, 1e-6f);
}

inline float G_Smith(float NdotV, float NdotL, float roughness) {
    float r = roughness + 1.0f;
    float k = (r * r) / 8.0f;
    return G_SchlickGGX(NdotV, k) * G_SchlickGGX(NdotL, k);
}

inline float3 F_Schlick(float cosTheta, float3 F0) {
    return F0 + (1.0f - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

inline float3 F_SchlickRoughness(float cosTheta, float3 F0, float roughness) {
    return F0 + (max(float3(1.0f - roughness), F0) - F0) * pow(clamp(1.0f - cosTheta, 0.0f, 1.0f), 5.0f);
}

inline float3 eval_pbr_light(
    float3 N, float3 V, float3 L, float3 radiance,
    float3 albedo, float roughness, float metallic, float3 F0
) {
    float NdotL = max(dot(N, L), 0.0f);
    if (NdotL <= 0.0f) return float3(0.0f);
    float NdotV = max(dot(N, V), 1e-4f);
    float3 H = normalize(L + V);
    float NdotH = max(dot(N, H), 0.0f);
    float HdotV = max(dot(H, V), 0.0f);

    float D = D_GGX(NdotH, roughness);
    float G = G_Smith(NdotV, NdotL, roughness);
    float3 F = F_Schlick(HdotV, F0);

    float3 spec = (D * G * F) / max(4.0f * NdotV * NdotL, 1e-4f);
    float3 kD = (float3(1.0f) - F) * (1.0f - metallic);
    return (kD * albedo / kPi + spec) * radiance * NdotL;
}

inline float sample_shadow_pcf16(
    float4 lc, float ndl, uint flags, float2 frag_xy,
    depth2d<float> shadow_map, sampler shadow_samp
) {
    if ((flags & 8u) == 0u) return 1.0f;
    float3 proj = lc.xyz / max(lc.w, 1e-5f);
    float2 uv = float2(proj.x * 0.5f + 0.5f, proj.y * 0.5f + 0.5f);
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f || proj.z < 0.0f || proj.z > 1.0f) {
        return 1.0f;
    }
    float bias = max(0.0020f * (1.0f - ndl), 0.0005f);
    float2 texel = 1.0f / float2(shadow_map.get_width(), shadow_map.get_height());
    float ign = fract(52.9829189f * fract(dot(frag_xy, float2(0.06711056f, 0.00583715f))));
    float angle = ign * 6.2831853f;
    float ca = cos(angle);
    float sa = sin(angle);
    float2 rad = texel * 1.8f;

    float vis = 0.0f;
    for (int i = 0; i < 16; i++) {
        float2 p = kPoisson16[i];
        float2 rot_off = float2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
        float d = shadow_map.sample(shadow_samp, uv + rot_off * rad);
        vis += (proj.z - bias <= d) ? 1.0f : 0.0f;
    }
    float shadow = vis * (1.0f / 16.0f);
    float2 edge = min(uv, 1.0f - uv);
    float edge_fade = smoothstep(0.0f, 0.03f, min(edge.x, edge.y));
    return mix(1.0f, shadow, edge_fade);
}

inline float3 eval_sky_reflection(
    constant FrameUbo &ubo, float3 R, float roughness,
    float3 sun_L, float sun_int, float3 moon_L, float moon_int
) {
    float3 zenith = ubo.atmo_sky_zenith_fog.rgb;
    float3 horizon = ubo.atmo_sky_horiz_exp.rgb;
    float3 ground = ubo.atmo_gnd_amb_bloom.rgb;

    float elev = max(R.y, 0.0f);
    float3 sharp_sky = mix(zenith, horizon, pow(1.0f - elev, 3.2f));
    float low_sun = clamp(1.0f - abs(sun_L.y) * 2.5f, 0.0f, 1.0f);
    sharp_sky += ubo.atmo_sun_col_size.rgb * pow(1.0f - elev, 7.0f) * low_sun * clamp(sun_int * 0.4f, 0.0f, 1.0f) * 0.35f;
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

vertex SkyVsOut sky_vs(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    SkyVsOut o;
    o.position = float4(pos, 1.0f, 1.0f);
    // Convert Metal Y-up NDC to Vulkan Y-down NDC matching inv_view_proj
    o.ndc = float2(pos.x, -pos.y);
    return o;
}

fragment float4 sky_fs(
    SkyVsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]]
) {
    float4 p0 = ubo.inv_view_proj * float4(in.ndc, 0.0f, 1.0f);
    float4 p1 = ubo.inv_view_proj * float4(in.ndc, 0.9f, 1.0f);
    float w0 = (p0.w >= 0.0f) ? max(p0.w, 1e-5f) : min(p0.w, -1e-5f);
    float w1 = (p1.w >= 0.0f) ? max(p1.w, 1e-5f) : min(p1.w, -1e-5f);
    float3 V = safe_normalize(p1.xyz / w1 - p0.xyz / w0, float3(0.0f, 0.0f, -1.0f));

    float3 sun_dir = safe_normalize(ubo.atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
    float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0f);
    float3 sun_col = ubo.atmo_sun_col_size.rgb;
    float sun_cos = ubo.atmo_sun_col_size.w;

    float3 moon_dir = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_dir);
    float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0f);
    float3 moon_col = ubo.atmo_moon_col_stars.rgb;
    float star_vis = clamp(ubo.atmo_moon_col_stars.w, 0.0f, 1.0f);

    float3 sky_zenith = ubo.atmo_sky_zenith_fog.rgb;
    float3 sky_horizon = ubo.atmo_sky_horiz_exp.rgb;
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05f);
    float3 ground_col = ubo.atmo_gnd_amb_bloom.rgb;
    float bloom = max(ubo.atmo_gnd_amb_bloom.w, 0.0f);

    float cloud_cov = clamp(ubo.atmo_sky_params.y, 0.0f, 1.0f);
    float cloud_time = ubo.atmo_sky_params.z;

    float elev = max(V.y, 0.0f);
    float3 sky = mix(sky_zenith, sky_horizon, pow(1.0f - elev, 3.2f));
    float low_sun = clamp(1.0f - abs(sun_dir.y) * 2.5f, 0.0f, 1.0f);
    sky += sun_col * pow(1.0f - elev, 7.0f) * low_sun * clamp(sun_int * 0.4f, 0.0f, 1.0f) * 0.35f;
    if (V.y < 0.0f) {
        sky = mix(sky_horizon, ground_col, smoothstep(0.0f, -0.22f, V.y));
    }

    float3 stars = eval_stars(V, star_vis, cloud_time);
    float3 celestial = float3(0.0f);

    if (sun_int > 0.001f) {
        float sdot = dot(V, sun_dir);
        float sdot_pos = max(sdot, 0.0f);
        float above = smoothstep(-0.04f, 0.03f, V.y);
        float mie_broad = pow(sdot_pos, 8.0f) * 0.28f * sun_int;
        float mie_tight = pow(sdot_pos, 64.0f) * 0.85f * sun_int;
        float sun_disc = smoothstep(sun_cos - 0.0008f, sun_cos + 0.0003f, sdot);
        sky += sun_col * (mie_broad + mie_tight) * above;
        celestial += sun_col * (sun_disc * (5.5f + bloom * 4.0f) * sun_int) * above;
    }

    if (moon_int > 0.01f) {
        float mdot = dot(V, moon_dir);
        float mdot_pos = max(mdot, 0.0f);
        float above_m = smoothstep(-0.03f, 0.03f, V.y);
        float lunar_halo = (pow(mdot_pos, 12.0f) * 0.22f + pow(mdot_pos, 96.0f) * 0.55f) * moon_int;
        sky += moon_col * lunar_halo * 1.4f * above_m;

        float moon_cos = 0.9988f;
        float disc = smoothstep(moon_cos - 0.0006f, moon_cos + 0.0003f, mdot);
        if (disc > 0.001f) {
            float3 ref_up = abs(moon_dir.y) < 0.95f ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
            float3 m_right = normalize(cross(ref_up, moon_dir));
            float3 m_up = cross(moon_dir, m_right);
            float m_sin = sqrt(max(1.0f - moon_cos * moon_cos, 1e-5f));
            float2 m_uv = float2(dot(V, m_right), dot(V, m_up)) / m_sin;
            float r2 = dot(m_uv, m_uv);
            float limb = sqrt(max(1.0f - r2 * 0.82f, 0.18f));
            float mare = fbm4(m_uv * 2.8f + float2(3.1f, 1.7f));
            float shade = limb * mix(0.66f, 1.08f, smoothstep(0.32f, 0.72f, mare));
            celestial += moon_col * (disc * shade * (2.0f + moon_int * 2.2f)) * above_m;
            stars *= (1.0f - disc);
        }
    }

    float cloud_alpha = 0.0f;
    float3 cloud_col = float3(0.0f);
    if (cloud_cov > 0.01f && V.y > 0.01f) {
        float t = 1.0f / (max(V.y, 0.05f) + 0.14f);
        float2 dome_uv = V.xz * t * 0.42f + float2(cloud_time * 0.015f, cloud_time * 0.006f);
        float n1 = fbm4(dome_uv);
        float n2 = fbm4(dome_uv * 1.9f + float2(n1 * 0.45f, -cloud_time * 0.009f));
        float shape = n1 * 0.72f + n2 * 0.28f;

        float thresh = mix(0.76f, 0.26f, cloud_cov);
        float density = smoothstep(thresh, thresh + 0.30f, shape);
        float horiz_fade = smoothstep(0.01f, 0.22f, V.y);
        cloud_alpha = clamp(density * horiz_fade * 0.90f, 0.0f, 0.94f);

        if (cloud_alpha > 0.002f) {
            float3 dom_dir = (sun_int >= moon_int) ? sun_dir : moon_dir;
            float3 dom_col = (sun_int >= moon_int) ? sun_col : moon_col;
            float dom_int = max(sun_int, moon_int);

            float dom_xz_len = length(dom_dir.xz);
            float2 dom_xz = (dom_xz_len > 1e-4f) ? (dom_dir.xz / dom_xz_len) : float2(1.0f, 0.0f);
            float2 step_uv = dome_uv + dom_xz * 0.12f;
            float n_toward = fbm4(step_uv);
            float lit_edge = clamp((shape - n_toward) * 2.4f + 0.55f, 0.0f, 1.0f);

            float silver = pow(max(dot(V, dom_dir), 0.0f), 6.0f) * (0.65f + 0.35f * (1.0f - density));
            float3 amb_cloud = mix(sky_zenith * 0.45f + ground_col * 0.35f, sky_horizon * 0.85f, 0.55f);
            float3 direct_cloud = dom_col * (dom_int * (0.38f * lit_edge + 0.55f * silver));
            float3 sunset_under = sun_col * (low_sun * clamp(sun_int * 0.45f, 0.0f, 1.0f) * (1.0f - lit_edge) * 0.35f);
            cloud_col = amb_cloud + direct_cloud + sunset_under;
            cloud_col = mix(sky_horizon, cloud_col, smoothstep(0.01f, 0.18f, V.y));
        }
    }

    sky += stars * (1.0f - cloud_alpha);
    sky += celestial * (1.0f - cloud_alpha * 0.85f);
    sky = mix(sky, cloud_col, cloud_alpha);

    float3 out_rgb = aces_tonemap(sky * exposure);
    return float4(linear_to_srgb(out_rgb), 1.0f);
}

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

vertex VsOut main_vs(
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
    uint pc_flags = as_type<uint>(ubo.eye_and_flags.w);

    VsOut o;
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
    o.light_clip = ubo.light_vp * float4(wp + wn * 0.025f, 1.0f);

    float4 clip = ubo.view_proj * float4(wp, 1.0f);
    clip.y = -clip.y;
    o.position = clip;
    return o;
}

fragment float4 main_fs(
    VsOut in [[stage_in]],
    constant FrameUbo &ubo [[buffer(2)]],
    depth2d<float> shadow_map [[texture(0)]],
    texture2d<float> albedo_tex [[texture(1)]],
    sampler shadow_samp [[sampler(0)]],
    sampler linear_samp [[sampler(1)]]
) {
    float4 tex_sample = albedo_tex.sample(linear_samp, in.uv);
    float3 albedo = in.base_color.rgb * tex_sample.rgb;
    float alpha = in.base_color.a * tex_sample.a;
    bool is_alpha = (in.flags & 0x400u) != 0u;
    bool is_unlit = (in.flags & 0x800u) != 0u;
    bool shadow_is_moon = (in.flags & 16u) != 0u;
    if (is_alpha && alpha <= 0.001f) {
        discard_fragment();
    }

    float emissive = max(in.mat.z, 0.0f);
    float exposure = max(ubo.atmo_sky_horiz_exp.w, 0.05f);
    float bloom = max(ubo.atmo_gnd_amb_bloom.w, 0.0f);
    bool sky_on = ubo.atmo_sky_params.x > 0.5f;
    float ambient_scale = max(ubo.atmo_sky_params.w, 0.0f);

    float3 out_rgb;
    if (is_unlit) {
        if (emissive > 0.001f) {
            out_rgb = aces_tonemap((albedo + albedo * emissive * (1.0f + bloom * 0.6f)) * exposure);
        } else {
            out_rgb = albedo;
        }
    } else {
        float3 N = normalize(in.world_normal);
        float3 to_eye = ubo.eye_and_flags.xyz - in.world_pos;
        float cam_dist = length(to_eye);
        float3 V = to_eye / max(cam_dist, 1e-4f);
        float NdotV = max(dot(N, V), 1e-4f);
        float3 R = reflect(-V, N);

        bool is_floor = (in.flags & 0x100u) != 0u;
        if (is_floor && N.y > 0.5f) {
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

        float roughness = clamp(in.mat.x > 0.0f ? in.mat.x : (is_floor ? 0.85f : 0.42f), 0.045f, 1.0f);
        float metallic = clamp(in.mat.y, 0.0f, 1.0f);
        float3 F0 = mix(float3(0.04f), albedo, metallic);

        float3 lit = float3(0.0f);
        float3 sun_L = safe_normalize(ubo.atmo_sun_dir_int.xyz, float3(0.46f, 0.82f, 0.34f));
        float sun_int = max(ubo.atmo_sun_dir_int.w, 0.0f);
        float3 moon_L = safe_normalize(ubo.atmo_moon_dir_int.xyz, -sun_L);
        float moon_int = max(ubo.atmo_moon_dir_int.w, 0.0f);

        if (sky_on) {
            if (sun_int > 0.001f) {
                float sun_ndl = max(dot(N, sun_L), 0.0f);
                float sun_sh = shadow_is_moon ? 1.0f : sample_shadow_pcf16(in.light_clip, sun_ndl, in.flags, in.position.xy, shadow_map, shadow_samp);
                lit += eval_pbr_light(N, V, sun_L, ubo.atmo_sun_col_size.rgb * sun_int, albedo, roughness, metallic, F0) * sun_sh;
            }
            if (moon_int > 0.001f) {
                float moon_ndl = max(dot(N, moon_L), 0.0f);
                float moon_sh = shadow_is_moon ? sample_shadow_pcf16(in.light_clip, moon_ndl, in.flags, in.position.xy, shadow_map, shadow_samp) : 1.0f;
                lit += eval_pbr_light(N, V, moon_L, ubo.atmo_moon_col_stars.rgb * moon_int, albedo, roughness, metallic, F0) * moon_sh;
            }

            float3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
            float3 kD_ibl = (float3(1.0f) - F_ibl) * (1.0f - metallic);

            float3 sky_irr = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(N.y * 0.6f + 0.25f, 0.0f, 1.0f));
            float3 gnd_irr = ubo.atmo_gnd_amb_bloom.rgb;
            float3 hemi_irr = mix(gnd_irr, sky_irr, N.y * 0.5f + 0.5f);
            float3 opp_dir = normalize(float3(-sun_L.x, 0.45f, -sun_L.z));
            float opp_fill = max(dot(N, opp_dir), 0.0f) * 0.16f;
            float3 diff_ibl = kD_ibl * albedo * (hemi_irr * 0.72f + ubo.atmo_sky_horiz_exp.rgb * opp_fill) * ambient_scale;

            float3 refl_env = eval_sky_reflection(ubo, R, roughness, sun_L, sun_int, moon_L, moon_int);
            float spec_weight = mix(1.0f, 0.22f, roughness * roughness) * ambient_scale;
            float3 spec_ibl = F_ibl * refl_env * spec_weight;

            lit += diff_ibl + spec_ibl;
        } else {
            float3 key_L = safe_normalize(ubo.light_dir_amb.xyz, float3(0.46f, 0.82f, 0.34f));
            float key_ndl = max(dot(N, key_L), 0.0f);
            float key_sh = sample_shadow_pcf16(in.light_clip, key_ndl, in.flags, in.position.xy, shadow_map, shadow_samp);
            float sun_vis = mix(0.10f, 1.0f, key_sh);
            lit += eval_pbr_light(N, V, key_L, float3(1.0f, 0.97f, 0.93f) * 2.65f, albedo, roughness, metallic, F0) * sun_vis;

            float3 fill_L = normalize(float3(-0.62f, 0.38f, -0.52f));
            lit += eval_pbr_light(N, V, fill_L, float3(0.52f, 0.70f, 0.98f) * 0.62f, albedo, roughness, metallic, F0);

            float3 F_ibl = F_SchlickRoughness(NdotV, F0, roughness);
            float3 kD_ibl = (float3(1.0f) - F_ibl) * (1.0f - metallic);
            float3 sky_col = float3(0.22f, 0.29f, 0.42f);
            float3 gnd_col = float3(0.05f, 0.06f, 0.09f);
            float amb = ubo.light_dir_amb.w * ambient_scale;
            float3 hemi = mix(gnd_col, sky_col, N.y * 0.5f + 0.5f) * amb;
            float3 refl_studio = mix(gnd_col, sky_col * 1.45f, clamp(R.y * 0.5f + 0.5f, 0.0f, 1.0f)) * amb;
            float gloss = 1.0f - roughness;
            refl_studio += float3(0.95f, 0.97f, 1.0f) * pow(max(dot(R, key_L), 0.0f), mix(6.0f, 128.0f, gloss * gloss)) * (0.25f + 0.9f * gloss) * key_sh;

            lit += kD_ibl * albedo * hemi + F_ibl * refl_studio * mix(0.9f, 0.22f, roughness * roughness);
        }

        for (int i = 0; i < 4; i++) {
            float4 pr = ubo.point_pos_radius[i];
            float4 ci = ubo.point_col_int[i];
            if (pr.w > 0.0f && ci.w > 0.0f) {
                float3 to_l = pr.xyz - in.world_pos;
                float dist = length(to_l);
                if (dist < pr.w) {
                    float3 pL = to_l / max(dist, 1e-4f);
                    float ratio = dist / pr.w;
                    float win = max(1.0f - ratio * ratio, 0.0f);
                    float atten = (win * win) / (1.0f + dist * dist * 0.25f);
                    float3 p_rad = ci.rgb * (ci.w * atten * 2.8f);
                    lit += eval_pbr_light(N, V, pL, p_rad, albedo, roughness, metallic, F0);
                }
            }
        }

        if (emissive > 0.0f) {
            float rim_glow = 0.45f + 0.55f * pow(1.0f - NdotV, 2.0f);
            lit += albedo * emissive * (1.0f + bloom * (0.55f + 0.45f * rim_glow));
        }

        if (sky_on) {
            float fog_density = max(ubo.atmo_sky_zenith_fog.w, 0.0f);
            if (fog_density > 0.0f) {
                float fog_f = clamp(1.0f - exp(-cam_dist * fog_density), 0.0f, 1.0f);
                float3 view_dir = -V;
                float3 fog_col = mix(ubo.atmo_sky_horiz_exp.rgb, ubo.atmo_sky_zenith_fog.rgb, clamp(max(view_dir.y, 0.0f) * 0.45f, 0.0f, 0.5f));
                if (sun_int > 0.001f) {
                    float sun_mie = pow(max(dot(view_dir, sun_L), 0.0f), 6.0f) * 0.35f * sun_int;
                    fog_col += ubo.atmo_sun_col_size.rgb * sun_mie;
                }
                if (moon_int > 0.01f) {
                    float moon_mie = pow(max(dot(view_dir, moon_L), 0.0f), 8.0f) * 0.18f * moon_int;
                    fog_col += ubo.atmo_moon_col_stars.rgb * moon_mie;
                }
                lit = mix(lit, fog_col, fog_f);
            }
        } else if (is_floor) {
            float3 backdrop_lin = float3(0.00518f, 0.00749f, 0.01161f);
            lit = mix(lit, backdrop_lin, smoothstep(14.0f, 34.0f, length(in.world_pos.xz)) * 0.92f);
        }

        out_rgb = aces_tonemap(lit * exposure);
    }
    return float4(linear_to_srgb(out_rgb), is_alpha ? alpha : 1.0f);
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

static void build_light_vp(const float light_dir[3], const Scene3DInstance *insts, uint32_t count, float out[16]) {
    float lx = light_dir[0], ly = light_dir[1], lz = light_dir[2];
    float len = sqrtf(lx*lx + ly*ly + lz*lz);
    if (len < 1e-4f) { lx = 0.46f; ly = 0.82f; lz = 0.34f; len = sqrtf(lx*lx+ly*ly+lz*lz); }
    lx /= len; ly /= len; lz /= len;
    float half = 26.0f;
    for (uint32_t i = 0u; i < count; i++) {
        if ((insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) == 0u ||
            (insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
        float r = hypotf(insts[i].pos[0], insts[i].pos[2]) +
            fmaxf(insts[i].scale[0], fmaxf(insts[i].scale[1], insts[i].scale[2])) + 2.0f;
        if (r > half) half = r;
    }
    if (half > 48.0f) half = 48.0f;
    float cx = 0.0f, cy = 1.0f, cz = 0.0f;
    float dist = half * 1.75f;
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
    float zn = 1.0f, zf = half * 3.6f;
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

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLRenderPipelineState> g_sky_pipe = nil;
static id<MTLRenderPipelineState> g_pipe = nil;
static id<MTLRenderPipelineState> g_pipe_alpha = nil;
static id<MTLRenderPipelineState> g_shadow_pipe = nil;
static id<MTLDepthStencilState> g_ds_sky = nil;
static id<MTLDepthStencilState> g_ds = nil;
static id<MTLDepthStencilState> g_ds_alpha = nil;
static id<MTLSamplerState> g_linear_samp = nil;
static id<MTLSamplerState> g_shadow_samp = nil;
static id<MTLBuffer> g_builtin_vb = nil;
static id<MTLBuffer> g_builtin_ib = nil;
static MeshRange g_builtin[3];
static id<MTLBuffer> g_inst_buf = nil;
static id<MTLTexture> g_shadow_tex = nil;
static id<MTLTexture> g_color_tex = nil;
static id<MTLTexture> g_depth_tex = nil;
static uint32_t g_rt_w = 0u, g_rt_h = 0u;
static id<MTLBuffer> g_mesh_vb[SCENE3D_MAX_MESHES];
static id<MTLBuffer> g_mesh_ib[SCENE3D_MAX_MESHES];
static uint32_t g_mesh_ic[SCENE3D_MAX_MESHES];
static uint64_t g_mesh_gen[SCENE3D_MAX_MESHES];
static id<MTLTexture> g_tex[SCENE3D_MAX_TEXTURES];
static uint64_t g_tex_gen[SCENE3D_MAX_TEXTURES];

static bool ensure_metal(void) {
    if (g_dev) return true;
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) return false;
    g_queue = [g_dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:kMetalSrc options:nil error:&err];
    if (!lib) return false;

    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"main_vs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"main_fs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe = [g_dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!g_pipe) return false;

    MTLRenderPipelineDescriptor *apd = [MTLRenderPipelineDescriptor new];
    apd.vertexFunction = pd.vertexFunction;
    apd.fragmentFunction = pd.fragmentFunction;
    apd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    apd.colorAttachments[0].blendingEnabled = YES;
    apd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    apd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    apd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    apd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    apd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    apd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    apd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_pipe_alpha = [g_dev newRenderPipelineStateWithDescriptor:apd error:&err];
    if (!g_pipe_alpha) return false;

    MTLRenderPipelineDescriptor *spd = [MTLRenderPipelineDescriptor new];
    spd.vertexFunction = [lib newFunctionWithName:@"shadow_vs"];
    spd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_shadow_pipe = [g_dev newRenderPipelineStateWithDescriptor:spd error:&err];
    if (!g_shadow_pipe) return false;

    MTLRenderPipelineDescriptor *skyd = [MTLRenderPipelineDescriptor new];
    skyd.vertexFunction = [lib newFunctionWithName:@"sky_vs"];
    skyd.fragmentFunction = [lib newFunctionWithName:@"sky_fs"];
    skyd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    skyd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    g_sky_pipe = [g_dev newRenderPipelineStateWithDescriptor:skyd error:&err];
    if (!g_sky_pipe) return false;

    MTLDepthStencilDescriptor *sdsd = [MTLDepthStencilDescriptor new];
    sdsd.depthCompareFunction = MTLCompareFunctionAlways;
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
    lsd.sAddressMode = MTLSamplerAddressModeRepeat;
    lsd.tAddressMode = MTLSamplerAddressModeRepeat;
    g_linear_samp = [g_dev newSamplerStateWithDescriptor:lsd];

    MTLSamplerDescriptor *ssd = [MTLSamplerDescriptor new];
    ssd.minFilter = MTLSamplerMinMagFilterNearest;
    ssd.magFilter = MTLSamplerMinMagFilterNearest;
    ssd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    ssd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    g_shadow_samp = [g_dev newSamplerStateWithDescriptor:ssd];

    MeshBuilder mb = {0};
    build_builtins(&mb, g_builtin);
    g_builtin_vb = [g_dev newBufferWithBytes:mb.verts length:(size_t)mb.v_len * sizeof(Scene3DVertex) options:MTLResourceStorageModeShared];
    g_builtin_ib = [g_dev newBufferWithBytes:mb.inds length:(size_t)mb.i_len * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    free(mb.verts); free(mb.inds);

    g_inst_buf = [g_dev newBufferWithLength:(size_t)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance) options:MTLResourceStorageModeShared];

    MTLTextureDescriptor *std = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:SHADOW_MAP_DIM height:SHADOW_MAP_DIM mipmapped:NO];
    std.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    std.storageMode = MTLStorageModePrivate;
    g_shadow_tex = [g_dev newTextureWithDescriptor:std];

    MTLTextureDescriptor *wtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:1 height:1 mipmapped:NO];
    wtd.usage = MTLTextureUsageShaderRead;
    g_tex[0] = [g_dev newTextureWithDescriptor:wtd];
    static const uint8_t white[4] = { 255, 255, 255, 255 };
    [g_tex[0] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:white bytesPerRow:4];
    g_tex_gen[0] = 1u;
    return true;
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
    for (uint32_t t = 1u; t < SCENE3D_MAX_TEXTURES; t++) {
        if (g_cpu_tex[t].gen == g_tex_gen[t]) continue;
        g_tex[t] = nil;
        if (g_cpu_tex[t].rgba && g_cpu_tex[t].w > 0u && g_cpu_tex[t].h > 0u) {
            MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB width:g_cpu_tex[t].w height:g_cpu_tex[t].h mipmapped:NO];
            td.usage = MTLTextureUsageShaderRead;
            g_tex[t] = [g_dev newTextureWithDescriptor:td];
            [g_tex[t] replaceRegion:MTLRegionMake2D(0, 0, g_cpu_tex[t].w, g_cpu_tex[t].h) mipmapLevel:0 withBytes:g_cpu_tex[t].rgba bytesPerRow:g_cpu_tex[t].w * 4u];
        }
        g_tex_gen[t] = g_cpu_tex[t].gen;
    }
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

static float lin_to_srgb(float l) {
    if (l <= 0.0f) return 0.0f;
    return l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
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

bool game_mac_render_rgba(uint32_t width, uint32_t height, uint8_t *out_rgba, size_t cap) {
    @autoreleasepool {
        if (!out_rgba || width == 0u || height == 0u || (size_t)width * (size_t)height * 4u > cap) return false;
        if (!ensure_metal()) return false;
        sync_metal_resources();

        if (width != g_rt_w || height != g_rt_h || !g_color_tex || !g_depth_tex) {
            MTLTextureDescriptor *ctd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:width height:height mipmapped:NO];
            ctd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            ctd.storageMode = MTLStorageModeShared;
            g_color_tex = [g_dev newTextureWithDescriptor:ctd];

            MTLTextureDescriptor *dtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:width height:height mipmapped:NO];
            dtd.usage = MTLTextureUsageRenderTarget;
            dtd.storageMode = MTLStorageModePrivate;
            g_depth_tex = [g_dev newTextureWithDescriptor:dtd];
            g_rt_w = width; g_rt_h = height;
        }

        MacFrustum frustum;
        mac_extract_frustum(g_cam.view_proj, &frustum);

        uint32_t vis_opaque_counts[SCENE3D_MAX_MESHES] = {0};
        uint32_t culled_shadow_counts[SCENE3D_MAX_MESHES] = {0};
        static uint8_t inst_vis[SCENE3D_MAX_INSTANCES];
        static MacAlphaSortItem alpha_items[SCENE3D_MAX_INSTANCES];
        uint32_t alpha_count = 0u;
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t m = g_insts[i].shape & 0xFFu;
            if (m >= SCENE3D_MAX_MESHES) { inst_vis[i] = 0u; continue; }
            bool vis = mac_instance_visible(&frustum, &g_insts[i]);
            inst_vis[i] = vis ? 1u : 0u;
            if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
                if (!vis) continue;
                float dx = g_insts[i].pos[0] - g_cam.eye[0];
                float dy = g_insts[i].pos[1] - g_cam.eye[1];
                float dz = g_insts[i].pos[2] - g_cam.eye[2];
                alpha_items[alpha_count++] = (MacAlphaSortItem){ i, dx * dx + dy * dy + dz * dz };
            } else if (vis) {
                vis_opaque_counts[m]++;
            } else if ((g_insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u) {
                culled_shadow_counts[m]++;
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
            total_opaque_counts[m] = vis_opaque_counts[m] + culled_shadow_counts[m];
            opaque_total += total_opaque_counts[m];
            vis_opaque_total += vis_opaque_counts[m];
        }
        Scene3DInstance *dst = (Scene3DInstance *)[g_inst_buf contents];
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t m = g_insts[i].shape & 0xFFu;
            if (m >= SCENE3D_MAX_MESHES) continue;
            if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) == 0u) {
                if (inst_vis[i] != 0u) {
                    dst[vis_cursor[m]++] = g_insts[i];
                } else if ((g_insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u) {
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

        FrameUbo ubo;
        memset(&ubo, 0, sizeof(ubo));
        memcpy(ubo.view_proj, g_cam.view_proj, sizeof(ubo.view_proj));
        (void)mac_invert_mat4(g_cam.view_proj, ubo.inv_view_proj);
        build_light_vp(shadow_light_dir, g_insts, g_inst_count, ubo.light_vp);
        ubo.eye_and_flags[0] = g_cam.eye[0];
        ubo.eye_and_flags[1] = g_cam.eye[1];
        ubo.eye_and_flags[2] = g_cam.eye[2];
        uint32_t flags = (want_shadows ? 8u : 0u) | (shadow_is_moon ? 16u : 0u);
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

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];

        // 1. Shadow Pass (opaque casters only; skip when unchanged)
        uint64_t shash = mac_shadow_scene_hash(want_shadows, shadow_light_dir, g_insts, g_inst_count);
        if (!g_mac_shadow_valid || g_mac_shadow_hash != shash) {
            MTLRenderPassDescriptor *srp = [MTLRenderPassDescriptor renderPassDescriptor];
            srp.depthAttachment.texture = g_shadow_tex;
            srp.depthAttachment.loadAction = MTLLoadActionClear;
            srp.depthAttachment.storeAction = MTLStoreActionStore;
            srp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> senc = [cb renderCommandEncoderWithDescriptor:srp];
            if (want_shadows && opaque_total > 0u) {
                [senc setRenderPipelineState:g_shadow_pipe];
                [senc setDepthStencilState:g_ds];
                [senc setCullMode:MTLCullModeBack];
                [senc setFrontFacingWinding:MTLWindingCounterClockwise];
                [senc setDepthBias:1.5f slopeScale:2.0f clamp:0.0f];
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

        // 2. Main Pass (Sky -> Opaque -> Alpha-Blended)
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = g_color_tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(
            lin_to_srgb(g_cam.backdrop[0]), lin_to_srgb(g_cam.backdrop[1]), lin_to_srgb(g_cam.backdrop[2]), 1.0);
        rp.depthAttachment.texture = g_depth_tex;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (draw_sky || vis_opaque_total > 0u || alpha_count > 0u) {
            [enc setVertexBytes:&ubo length:sizeof(ubo) atIndex:2];
            [enc setFragmentBytes:&ubo length:sizeof(ubo) atIndex:2];

            if (draw_sky) {
                [enc setCullMode:MTLCullModeNone];
                [enc setRenderPipelineState:g_sky_pipe];
                [enc setDepthStencilState:g_ds_sky];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }

            if (vis_opaque_total > 0u || alpha_count > 0u) {
                [enc setCullMode:MTLCullModeBack];
                [enc setFrontFacingWinding:MTLWindingCounterClockwise];
                [enc setVertexBuffer:g_inst_buf offset:0 atIndex:1];
                [enc setFragmentTexture:g_shadow_tex atIndex:0];
                [enc setFragmentSamplerState:g_shadow_samp atIndex:0];
                [enc setFragmentSamplerState:g_linear_samp atIndex:1];
            }

            if (vis_opaque_total > 0u) {
                [enc setRenderPipelineState:g_pipe];
                [enc setDepthStencilState:g_ds];
                for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                    if (vis_opaque_counts[m] == 0u) continue;
                    uint32_t k = 0u;
                    while (k < vis_opaque_counts[m]) {
                        uint32_t tex = (dst[opaque_offsets[m] + k].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                        if (tex >= SCENE3D_MAX_TEXTURES || !g_tex[tex]) tex = 0u;
                        uint32_t run = 1u;
                        while (k + run < vis_opaque_counts[m]) {
                            uint32_t nt = (dst[opaque_offsets[m] + k + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                            if (nt >= SCENE3D_MAX_TEXTURES || !g_tex[nt]) nt = 0u;
                            if (nt != tex) break;
                            run++;
                        }
                        [enc setFragmentTexture:g_tex[tex] atIndex:1];
                        draw_bucket(enc, m, opaque_offsets[m] + k, run);
                        k += run;
                    }
                }
            }

            if (alpha_count > 0u) {
                [enc setRenderPipelineState:g_pipe_alpha];
                [enc setDepthStencilState:g_ds_alpha];
                uint32_t i = 0u;
                while (i < alpha_count) {
                    uint32_t m = dst[opaque_total + i].shape & 0xFFu;
                    uint32_t tex = (dst[opaque_total + i].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                    if (tex >= SCENE3D_MAX_TEXTURES || !g_tex[tex]) tex = 0u;
                    uint32_t run = 1u;
                    while (i + run < alpha_count) {
                        uint32_t nm = dst[opaque_total + i + run].shape & 0xFFu;
                        uint32_t nt = (dst[opaque_total + i + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                        if (nt >= SCENE3D_MAX_TEXTURES || !g_tex[nt]) nt = 0u;
                        if (nm != m || nt != tex) break;
                        run++;
                    }
                    [enc setFragmentTexture:g_tex[tex] atIndex:1];
                    draw_bucket(enc, m, opaque_total + i, run);
                    i += run;
                }
            }
        }
        [enc endEncoding];
        uint64_t t0 = mac_clock_ns(CLOCK_MONOTONIC);
        [cb commit];
        [cb waitUntilCompleted];
        uint64_t t1 = mac_clock_ns(CLOCK_MONOTONIC);

        [g_color_tex getBytes:out_rgba bytesPerRow:width * 4u fromRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0];
        uint64_t t2 = mac_clock_ns(CLOCK_MONOTONIC);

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
    g_depth_tex = nil;
    g_rt_w = 0u; g_rt_h = 0u;
    g_mac_shadow_valid = false;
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
