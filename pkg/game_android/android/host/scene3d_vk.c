// Instanced Vulkan 1.1 8-Pass Photorealistic HDR PBR Underlay Renderer (1:1 Metal v11 Parity):
//   Pass 1:  2048x2048 D32_SFLOAT Contact-Hardening PCSS Directional Shadow Map
//   Pass 2:  2304x1536 D32_SFLOAT 4x6 Omnidirectional Point-Light Cube Shadow Atlas (384x384/face)
//   Pass 3:  128x128x6 R16G16B16A16_SFLOAT 5-Mip Local HDR Reflection Cubemap + GGX/GI Prefilter
//   Pass 4:  Full-Res R16G16B16A16_SFLOAT HDR + MRT #1 Normal/Roughness/Reflectivity GBuffer + D32_SFLOAT
//   Pass 5:  Half-Res R16G16B16A16_SFLOAT Horizon GTAO (GBuffer Normals) + 6-Tap Contact Shadows + Bilateral Blur
//   Pass 5B: Half-Res R16G16B16A16_SFLOAT SSR + SSGI + Cross-Bilateral Spatial Denoise
//   Pass 6:  5-Mip Energy-Conserving Jimenez Dual-Kawase HDR Bloom (1/2..1/32, threshold 2.45)
//   Pass 7:  Swapchain Final Composite + SSGI + SSR + God-Rays + Optical CA + AgX Punchy + Vignette + Grain + Dither
#include "scene3d_vk.h"
#include "pbr_mips.h"
#include "render_load.h"
#include "sky_noise.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__ANDROID__)
#include <android/log.h>
#define S3D_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "GameRender3D", __VA_ARGS__)
#define S3D_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "GameRender3D", __VA_ARGS__)
#else
#define S3D_LOGI(...) ((void)0)
#define S3D_LOGW(...) ((void)0)
#endif

#include "shaders_scene3d_spv.h"

#define SHADOW_MAP_DIM        2048u
#define POINT_TILE_DIM        384u
#define POINT_ATLAS_W         (POINT_TILE_DIM * 6u)
#define POINT_ATLAS_H         (POINT_TILE_DIM * SCENE3D_MAX_POINT_LIGHTS)
#define ENV_CUBE_DIM          128u
// Set 2 of the water pipelines, after the uniforms and the uploaded textures.
#define WATER_BIND_SCENE  (1u + SCENE3D_WATER_TEXTURES)
#define WATER_BIND_MIRROR (2u + SCENE3D_WATER_TEXTURES)
#define ENV_CUBE_MIPS         5u
// An app that draws nothing new by itself gets this many frames to take its loading note away.
#define SHOWN_FRAMES          3u
// Six faces, then the blurred mips one by one.
#define ENV_CUBE_PARTS        (6u + ENV_CUBE_MIPS - 1u)
#define BLOOM_MIPS            5u
#define PBR_TEX_LAYERS        10u
#define PBR_SLOT_BASE         16u
#define PBR_SLOT_END          36u
// One staging buffer for each slot, then two for the plain texels every layer starts with.
#define PBR_STAGE_ALBEDO_INIT (PBR_SLOT_END - PBR_SLOT_BASE)
#define PBR_STAGE_ORMH_INIT   (PBR_STAGE_ALBEDO_INIT + 1u)
#define PBR_STAGE_COUNT       (PBR_STAGE_ALBEDO_INIT + 2u)
#define HDR_COLOR_FORMAT      VK_FORMAT_R16G16B16A16_SFLOAT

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
    float screen_params[4];
} FrameUbo;

_Static_assert(sizeof(FrameUbo) == 496u, "FrameUbo must be 496 bytes");

typedef struct ShadowPc {
    float vp[16];
    float light_pos_skip[4];
} ShadowPc;

_Static_assert(sizeof(ShadowPc) == 80u, "ShadowPc must be 80 bytes");

typedef struct PrefilterPc {
    uint32_t face;
    float roughness;
    float pad0;
    float pad1;
} PrefilterPc;

_Static_assert(sizeof(PrefilterPc) == 16u, "PrefilterPc must be 16 bytes");

typedef struct GpuMesh {
    VkBuffer vb;
    VkDeviceMemory vb_mem;
    VkBuffer ib;
    VkDeviceMemory ib_mem;
    uint32_t index_count;
    uint64_t generation;
} GpuMesh;

typedef struct GpuTex {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
    VkBuffer stage;
    VkDeviceMemory stage_mem;
    VkDescriptorSet set;
    VkDescriptorSet spare_set;  // swapped in by the next upload, because a frame may still use `set`
    uint32_t width, height;
    uint64_t generation;
} GpuTex;

typedef struct GpuWaterTex {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
    VkBuffer stage;
    VkDeviceMemory stage_mem;
    void *stage_mapped;
    uint32_t width, height, mips;
    uint64_t generation;
} GpuWaterTex;

// Buffers and images that an earlier frame may still read. Freed when the same frame slot returns.
typedef struct Retired {
    GpuMesh *meshes;
    GpuTex *textures;
    uint32_t mesh_count, mesh_cap;
    uint32_t tex_count, tex_cap;
} Retired;

typedef struct CpuMeshSlot {
    Scene3DVertex *verts;
    uint32_t vcount;
    uint16_t *indices;
    uint32_t icount;
    float max_radius;
    float min_xyz[3];
    float max_xyz[3];
    uint64_t generation;
} CpuMeshSlot;

typedef struct CpuTexSlot {
    uint8_t *rgba;       // material layers: only until `chain` is made of it
    uint32_t width, height;
    uint64_t generation;
    // Material layers only. `worker` makes `chain` of `rgba`; both belong to it until `made`.
    uint8_t *chain;
    pthread_t worker;
    bool working, is_srgb;
    _Atomic bool made;
} CpuTexSlot;

// RGBA half floats: every mip of the detail texture, one level of the others.
typedef struct CpuWaterTex {
    uint16_t *half_rgba;
    uint32_t width, height, mips;
    uint64_t generation;
} CpuWaterTex;

typedef struct S3DMeshRange {
    uint32_t first_index;
    uint32_t index_count;
    int32_t vertex_offset;
} S3DMeshRange;

// In the order they are compiled. Scenes without water wait only for the first PIPE_CORE_COUNT.
enum {
    PIPE_OPAQUE, PIPE_OPAQUE_SIMPLE, PIPE_OPAQUE_UNLIT, PIPE_OPAQUE_PBR, PIPE_OPAQUE_PBR_SCANNED,
    PIPE_CUBE_OPAQUE, PIPE_CUBE_SIMPLE, PIPE_CUBE_PBR,
    PIPE_ALPHA, PIPE_ALPHA_UNLIT, PIPE_CUBE_ALPHA, PIPE_SSGI, PIPE_SSR, PIPE_GTAO, PIPE_SKY,
    PIPE_CUBE_SKY, PIPE_PREFILTER, PIPE_HALF_HZ, PIPE_SSGI_BLUR, PIPE_SSR_BLUR, PIPE_GTAO_BLUR, PIPE_BLOOM_DOWN,
    PIPE_BLOOM_UP, PIPE_SHADOW,
    PIPE_CORE_COUNT,
    PIPE_WATER = PIPE_CORE_COUNT, PIPE_SHORE, PIPE_SCENE_COPY,
    PIPE_COUNT
};
#define SCENE3D_COMPILE_THREADS 4u

struct Scene3DVk {
    VkPhysicalDevice phys_device;
    VkDevice device;
    VkPhysicalDeviceMemoryProperties mem_props;
    Scene3DVkFns vk;

    // Built-in procedural meshes (0=box, 1=sphere, 2=capsule)
    VkBuffer builtin_vb;
    VkDeviceMemory builtin_vb_mem;
    VkBuffer builtin_ib;
    VkDeviceMemory builtin_ib_mem;
    S3DMeshRange builtin[3];

    // Custom uploaded meshes (slots 3..SCENE3D_MAX_MESHES-1)
    GpuMesh custom_meshes[SCENE3D_MAX_MESHES];

    // Samplers & descriptor layouts / pool
    VkSampler linear_sampler;
    VkSampler linear_clamp_sampler;
    VkSampler cube_sampler;
    VkSampler shadow_sampler;
    VkSampler pbr_sampler;
    VkDescriptorSetLayout frame_set_layout;
    VkDescriptorSetLayout tex_set_layout;
    VkDescriptorSetLayout single_tex_set_layout;
    VkDescriptorSetLayout gtao_set_layout;
    VkDescriptorSetLayout post3_set_layout;
    VkDescriptorSetLayout tonemap_set_layout;
    VkDescriptorSetLayout water_set_layout;
    VkDescriptorPool desc_pool;

    // Descriptor sets (allocated once in create; swapchain-sized views updated in on_swapchain)
    VkDescriptorSet frame_sets[SCENE3D_FRAMES];
    VkDescriptorSet cube_frame_sets[SCENE3D_FRAMES][6];
    GpuTex textures[PBR_SLOT_BASE];
    VkDescriptorSet prefilter_set;
    VkDescriptorSet gtao_sets[SCENE3D_FRAMES];
    VkDescriptorSet gtao_blur_set;
    VkDescriptorSet ssr_ssgi_sets[SCENE3D_FRAMES];
    VkDescriptorSet ssgi_sets[SCENE3D_FRAMES];
    VkDescriptorSet ssr_blur_sets[SCENE3D_FRAMES];
    VkDescriptorSet ssgi_blur_sets[SCENE3D_FRAMES];
    VkDescriptorSet ssgi_blur_h_sets[SCENE3D_FRAMES];
    VkDescriptorSet bloom_down_sets[BLOOM_MIPS];
    VkDescriptorSet bloom_up_sets[BLOOM_MIPS - 1u];
    VkDescriptorSet tonemap_sets[SCENE3D_FRAMES];

    // Per-frame uniform & instance buffers
    VkBuffer ubo_buf[SCENE3D_FRAMES];
    VkDeviceMemory ubo_mem[SCENE3D_FRAMES];
    FrameUbo *ubo_mapped[SCENE3D_FRAMES];
    VkBuffer cube_ubo_buf[SCENE3D_FRAMES][6];
    VkDeviceMemory cube_ubo_mem[SCENE3D_FRAMES][6];
    FrameUbo *cube_ubo_mapped[SCENE3D_FRAMES][6];
    VkBuffer inst_vb[SCENE3D_FRAMES];
    VkDeviceMemory inst_mem[SCENE3D_FRAMES];
    Scene3DInstance *inst_mapped[SCENE3D_FRAMES];
    VkBuffer cube_inst_vb[SCENE3D_FRAMES];
    VkDeviceMemory cube_inst_mem[SCENE3D_FRAMES];
    Scene3DInstance *cube_inst_mapped[SCENE3D_FRAMES];

    // Water: set 2 of the shore and water pipelines. The simulated field changes every frame.
    VkBuffer water_ubo_buf[SCENE3D_FRAMES];
    VkDeviceMemory water_ubo_mem[SCENE3D_FRAMES];
    float *water_ubo_mapped[SCENE3D_FRAMES];
    VkDescriptorSet water_sets[SCENE3D_FRAMES];
    GpuWaterTex water_tex[SCENE3D_FRAMES][SCENE3D_WATER_TEXTURES];
    bool water_targets_bound[SCENE3D_FRAMES];

    // The planar reflection of the water: its own instances, uniforms and set 0.
    VkBuffer mirror_ubo_buf[SCENE3D_FRAMES];
    VkDeviceMemory mirror_ubo_mem[SCENE3D_FRAMES];
    FrameUbo *mirror_ubo_mapped[SCENE3D_FRAMES];
    VkBuffer mirror_inst_vb[SCENE3D_FRAMES];
    VkDeviceMemory mirror_inst_mem[SCENE3D_FRAMES];
    Scene3DInstance *mirror_inst_mapped[SCENE3D_FRAMES];
    VkDescriptorSet mirror_frame_sets[SCENE3D_FRAMES];
    Retired retired[SCENE3D_FRAMES];

    // Fixed render passes & pipeline layouts
    VkFormat depth_format;
    VkRenderPass shadow_pass;
    VkRenderPass cube_capture_pass;
    VkRenderPass hdr_pass;
    VkRenderPass hdr_load_pass;
    VkRenderPass post_write_pass;
    VkRenderPass bloom_add_pass;

    VkPipelineLayout shadow_layout;
    VkPipelineLayout pipeline_layout;
    VkPipelineLayout water_layout;
    VkPipelineLayout prefilter_layout;
    VkPipelineLayout gtao_layout;
    VkPipelineLayout post3_layout;
    VkPipelineLayout post_single_layout;
    VkPipelineLayout tonemap_layout;

    // Fixed pipelines, written by the compile threads and read once `s3d_ready` says so
    PipelineCacheVk *pipeline_cache;
    VkPipelineCache cache;
    pthread_t workers[SCENE3D_COMPILE_THREADS];
    uint32_t worker_count;
    atomic_uint next_pipe, core_left, pipes_left;
    atomic_bool stop_compiling, pipes_failed;
    atomic_uint_fast64_t cache_saved_ms;
    uint64_t compile_start_ms;
    bool scene_shown;
    uint32_t shown_frames;
    VkPipeline shadow_pipeline;
    VkPipeline sky_pipeline;
    VkPipeline pipeline;
    VkPipeline pipeline_simple;
    VkPipeline pipeline_unlit;
    VkPipeline pipeline_pbr;
    VkPipeline pipeline_pbr_scanned;
    VkPipeline pipeline_alpha;
    VkPipeline pipeline_alpha_unlit;
    VkPipeline shore_pipeline;
    VkPipeline water_pipeline;
    VkPipeline cube_sky_pipeline;
    VkPipeline cube_pipeline;
    VkPipeline cube_pipeline_simple;
    VkPipeline cube_pipeline_pbr;
    VkPipeline cube_pipeline_alpha;
    VkPipeline prefilter_pipeline;
    VkPipeline gtao_pipeline;
    VkPipeline gtao_blur_pipeline;
    VkPipeline half_hz_pipeline;
    VkPipeline scene_copy_pipeline;
    VkPipeline ssr_pipeline;
    VkPipeline ssr_blur_pipeline;
    VkPipeline ssgi_pipeline;
    VkPipeline ssgi_blur_pipeline;
    VkPipeline bloom_down_pipeline;
    VkPipeline bloom_up_pipeline;

    // Pass 1: Directional shadow map (2048x2048 D32_SFLOAT)
    VkImage shadow_image;
    VkDeviceMemory shadow_mem;
    VkImageView shadow_view;
    VkFramebuffer shadow_fb;
    uint64_t shadow_hash;
    bool shadow_valid;

    // Pass 2: 4x6 Point-light cube shadow atlas (2304x1536 D32_SFLOAT, 384x384/face)
    VkImage point_shadow_image;
    VkDeviceMemory point_shadow_mem;
    VkImageView point_shadow_view;
    VkFramebuffer point_shadow_fb;
    uint64_t point_shadow_hash;
    bool point_shadow_valid;

    // Pass 3: Local HDR reflection cubemap (128x128x6 R16G16B16A16_SFLOAT, 5 mips)
    VkImage env_cube_image;
    VkDeviceMemory env_cube_mem;
    VkImageView env_cube_view;
    VkImageView env_cube_mip0_view;
    VkImageView env_cube_face_views[ENV_CUBE_MIPS][6];
    VkImage dummy_cube_image;
    VkDeviceMemory dummy_cube_mem;
    VkImageView dummy_cube_view;
    VkImage cube_nr_dummy_image;
    VkDeviceMemory cube_nr_dummy_mem;
    VkImageView cube_nr_dummy_view;
    VkImage cube_depth_image;
    VkDeviceMemory cube_depth_mem;
    VkImageView cube_depth_view;
    VkFramebuffer cube_capture_fb[6];
    VkFramebuffer cube_prefilter_fb[ENV_CUBE_MIPS - 1u][6];
    uint64_t env_cube_hash;
    uint64_t env_cube_static_hash;
    bool env_cube_valid;
    bool env_cube_water;
    uint32_t env_cube_part;
    bool fixed_layouts_init;

    // Precomputed seamless 3D cloud + 2D weather/ocean noise textures (generated on worker thread)
    VkImage sky_noise_3d_image;
    VkDeviceMemory sky_noise_3d_mem;
    VkImageView sky_noise_3d_view;
    VkImage sky_noise_2d_image;
    VkDeviceMemory sky_noise_2d_mem;
    VkImageView sky_noise_2d_view;
    VkBuffer sky_noise_stage_buf;
    VkDeviceMemory sky_noise_stage_mem;
    void *sky_noise_stage_mapped;
    atomic_bool sky_noise_started;
    atomic_bool sky_noise_ready;

    // Persistent 512x512x8 Mipmapped 2D PBR Texture Arrays (10 mips, CPU box-filtered)
    VkImage pbr_albedo_image;
    VkDeviceMemory pbr_albedo_mem;
    VkImageView pbr_albedo_view;
    VkImage pbr_ormh_image;
    VkDeviceMemory pbr_ormh_mem;
    VkImageView pbr_ormh_view;
    bool pbr_arrays_inited;
    uint64_t pbr_gen[PBR_SLOT_END - PBR_SLOT_BASE];
    uint32_t pbr_albedo_mask;
    uint32_t pbr_ormh_mask;
    uint32_t pbr_layer_mask;
    VkBuffer pbr_stage_buf[SCENE3D_FRAMES][PBR_STAGE_COUNT];
    VkDeviceMemory pbr_stage_mem[SCENE3D_FRAMES][PBR_STAGE_COUNT];

    // Swapchain-format-dependent Pass 7 (Final Composite + AgX Punchy Tonemap)
    VkRenderPass swapchain_pass;
    VkPipeline tonemap_pipeline;
    VkFormat color_format;
    bool encoded;

    // Swapchain-extent-dependent targets (Passes 4, 5, 5B, 6, 7). `extent` is what the scene is drawn
    // at: the size of the swapchain times `scale`.
    VkExtent2D extent, out_extent;
    float scale;
    VkImage hdr_color_image;
    VkDeviceMemory hdr_color_mem;
    VkImageView hdr_color_view;
    VkImage gbuf_nr_image;
    VkDeviceMemory gbuf_nr_mem;
    VkImageView gbuf_nr_view;
    VkImage hdr_depth_image;
    VkDeviceMemory hdr_depth_mem;
    VkImageView hdr_depth_view;
    VkFramebuffer hdr_fb;

    // What the water shows besides itself, made when a scene first has water: a copy of the scene
    // behind it (rgb, a = world height) and the scene mirrored in it.
    VkImage scene_copy_image;
    VkDeviceMemory scene_copy_mem;
    VkImageView scene_copy_view;
    VkFramebuffer scene_copy_fb;
    VkExtent2D mirror_extent;
    VkImage mirror_image;
    VkDeviceMemory mirror_mem;
    VkImageView mirror_view;
    VkImage mirror_nr_image;
    VkDeviceMemory mirror_nr_mem;
    VkImageView mirror_nr_view;
    VkImage mirror_depth_image;
    VkDeviceMemory mirror_depth_mem;
    VkImageView mirror_depth_view;
    VkFramebuffer mirror_fb;

    VkExtent2D ao_extent;
    VkExtent2D ssgi_extent;
    VkImage gtao_raw_image;
    VkDeviceMemory gtao_raw_mem;
    VkImageView gtao_raw_view;
    VkFramebuffer gtao_raw_fb;
    VkImage gtao_blur_image;
    VkDeviceMemory gtao_blur_mem;
    VkImageView gtao_blur_view;
    VkFramebuffer gtao_blur_fb;
    VkImage half_hz_image;
    VkDeviceMemory half_hz_mem;
    VkImageView half_hz_view;
    VkFramebuffer half_hz_fb;
    bool post_layouts_init;

    VkImage ssr_image;
    VkDeviceMemory ssr_mem;
    VkImageView ssr_view;
    VkFramebuffer ssr_fb;
    VkImage ssr_blur_image;
    VkDeviceMemory ssr_blur_mem;
    VkImageView ssr_blur_view;
    VkFramebuffer ssr_blur_fb;
    VkImage ssgi_image;
    VkDeviceMemory ssgi_mem;
    VkImageView ssgi_view;
    VkFramebuffer ssgi_fb;
    VkImage ssgi_blur_image;
    VkDeviceMemory ssgi_blur_mem;
    VkImageView ssgi_blur_view;
    VkFramebuffer ssgi_blur_fb;

    VkExtent2D bloom_extents[BLOOM_MIPS];
    VkImage bloom_image[BLOOM_MIPS];
    VkDeviceMemory bloom_mem[BLOOM_MIPS];
    VkImageView bloom_view[BLOOM_MIPS];
    VkFramebuffer bloom_fb[BLOOM_MIPS];

    VkFramebuffer *framebuffers;
    uint32_t fb_count;
};

// CPU-side state populated by Blood on the UI thread (survives Vulkan recreation).
static Scene3DCamera g_cam = {
    .view_proj = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 },
    .eye = { 0.0f, 10.0f, 20.0f, 1.0f },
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
static CpuMeshSlot g_cpu_meshes[SCENE3D_MAX_MESHES];
static CpuTexSlot g_cpu_tex[SCENE3D_MAX_TEXTURES];
static CpuWaterTex g_cpu_water_tex[SCENE3D_WATER_TEXTURES];
static float g_water_params[SCENE3D_WATER_PARAMS];
static float g_render_scale = 1.0f;
static float g_lens_focus = 0.0f;
static float g_lens_strength = 0.0f;
// Outlives the renderer, so that a slow phone does not have to find its level again.
static RenderLoad g_load = RENDER_LOAD_INIT;

static float s3d_target_scale(void) { return render_load_scale(g_load.level, g_render_scale); }
static bool s3d_cut(uint32_t cut) { return (k_render_levels[g_load.level].cuts & cut) != 0u; }
// The parameters that the passes depend on: z of slot 13, x of slot 14, y and z of slot 33 in water_shared.glsl.
#define WATER_PARAM_REFRACTION (13u * 4u + 2u)
#define WATER_PARAM_MIRROR     (14u * 4u)
#define WATER_PARAM_LEVEL      (33u * 4u + 1u)
#define WATER_PARAM_LIVE_MAP   (33u * 4u + 2u)
static bool g_water_on = false;
static uint32_t g_status = SCENE3D_LOADING;
static uint64_t g_gen_counter = 1u;

static float g_inset_top_dp = 0.0f;
static float g_inset_bottom_dp = 0.0f;

void game_render_set(const Scene3DCamera *cam, const Scene3DInstance *insts, size_t count) {
    if (cam != NULL) g_cam = *cam;
    if (insts == NULL || count == 0u) { g_inst_count = 0u; return; }
    if (count > SCENE3D_MAX_INSTANCES) count = SCENE3D_MAX_INSTANCES;
    memcpy(g_insts, insts, count * sizeof(Scene3DInstance));
    g_inst_count = (uint32_t)count;
}

void game_render_set_lights(const Scene3DPointLight *lights, size_t count) {
    memset(g_point_lights, 0, sizeof(g_point_lights));
    if (lights == NULL || count == 0u) {
        g_point_light_count = 0u;
        return;
    }
    if (count > SCENE3D_MAX_POINT_LIGHTS) count = SCENE3D_MAX_POINT_LIGHTS;
    memcpy(g_point_lights, lights, count * sizeof(Scene3DPointLight));
    g_point_light_count = (uint32_t)count;
}

void game_render_set_atmosphere(const Scene3DAtmosphere *atmo) {
    if (atmo == NULL) {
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

static uint16_t s3d_half_from_float(float f) {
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

uint32_t game_render_status(void) { return g_status; }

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
static float s3d_lens_bits(void) {
    if (!(g_lens_strength > 0.0f)) return 0.0f;
    const uint32_t bits = ((uint32_t)s3d_half_from_float(g_lens_strength) << 16) | s3d_half_from_float(g_lens_focus);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

// 0 lets the measured frame times choose; 1..RENDER_LEVELS holds a step, the last one being all detail.
void game_render_set_detail(uint32_t step) {
    if (step == 0u) render_load_release(&g_load);
    else render_load_pin(&g_load, render_level_of_step(step));
}

uint32_t game_render_detail(void) { return render_step_of_level(g_load.level); }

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

static size_t s3d_water_tex_texels(uint32_t w, uint32_t h, uint32_t mips) {
    size_t n = 0u;
    for (uint32_t m = 0u; m < mips; m++) n += (size_t)(w >> m) * (size_t)(h >> m);
    return n;
}

uint32_t game_render_upload_water_texture(uint32_t kind, uint32_t w, uint32_t h, const float *rgba, size_t len) {
    if (kind >= SCENE3D_WATER_TEXTURES || !rgba || w == 0u || h == 0u || w > 1024u || h > 1024u ||
        (size_t)w * (size_t)h * 4u > len) return 0u;
    uint32_t mips = 1u;
    if (kind == SCENE3D_WATER_DETAIL) {
        while (((w >> (mips - 1u)) & 1u) == 0u && ((h >> (mips - 1u)) & 1u) == 0u) mips++;
    }
    CpuWaterTex *t = &g_cpu_water_tex[kind];
    if (t->width != w || t->height != h) {
        uint16_t *px = malloc(s3d_water_tex_texels(w, h, mips) * 4u * sizeof(uint16_t));
        if (!px) return 0u;
        free(t->half_rgba);
        *t = (CpuWaterTex){ .half_rgba = px, .width = w, .height = h, .mips = mips };
    }
    size_t n = (size_t)w * (size_t)h * 4u;
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vf = vld1q_f32(rgba + i);
        float16x4_t vh = vcvt_f16_f32(vf);
        vst1_u16(t->half_rgba + i, vreinterpret_u16_f16(vh));
    }
#endif
    for (; i < n; i++) t->half_rgba[i] = s3d_half_from_float(rgba[i]);
    if (mips > 1u) {
        float *level = malloc(n * sizeof(float));
        if (!level) return 0u;
        memcpy(level, rgba, n * sizeof(float));
        uint16_t *out = t->half_rgba + n;
        for (uint32_t m = 1u; m < mips; m++) {
            uint32_t sw = w >> (m - 1u), dw = w >> m, dh = h >> m;
            // Each texel lands at or before the first one it reads, so the level shrinks in place.
            for (uint32_t y = 0u; y < dh; y++) {
                for (uint32_t x = 0u; x < dw; x++) {
                    const size_t a = ((size_t)y * 2u * sw + (size_t)x * 2u) * 4u;
                    const size_t b = a + (size_t)sw * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        float v = 0.25f * (level[a + c] + level[a + 4u + c] + level[b + c] + level[b + 4u + c]);
                        level[((size_t)y * dw + x) * 4u + c] = v;
                        *out++ = s3d_half_from_float(v);
                    }
                }
            }
        }
        free(level);
    }
    t->generation = ++g_gen_counter;
    return 1u;
}

uint32_t game_render_upload_mesh(
    uint32_t slot, const Scene3DVertex *verts, size_t vcount, const uint16_t *indices, size_t icount) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES || !verts || !indices ||
        vcount == 0u || icount == 0u || vcount > 65535u || icount > 393216u) {
        return 0u;
    }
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
    free(g_cpu_meshes[slot].indices);
    g_cpu_meshes[slot].verts = vc;
    g_cpu_meshes[slot].vcount = (uint32_t)vcount;
    g_cpu_meshes[slot].indices = ic;
    g_cpu_meshes[slot].icount = (uint32_t)icount;
    g_cpu_meshes[slot].max_radius = sqrtf(max_r2) * 1.05f;
    memcpy(g_cpu_meshes[slot].min_xyz, bmin, sizeof(bmin));
    memcpy(g_cpu_meshes[slot].max_xyz, bmax, sizeof(bmax));
    g_cpu_meshes[slot].generation = ++g_gen_counter;
    return slot;
}

void game_render_free_mesh(uint32_t slot) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES) return;
    free(g_cpu_meshes[slot].verts);
    free(g_cpu_meshes[slot].indices);
    g_cpu_meshes[slot] = (CpuMeshSlot){0};
}

static void *s3d_chain_worker(void *arg) {
    CpuTexSlot *t = arg;
    free(t->chain);
    t->chain = t->is_srgb
        ? pbr_build_chain(t->rgba, t->width, t->height, true)
        : pbr_build_ormh_chain(t->rgba, t->width, t->height);
    free(t->rgba);
    t->rgba = NULL;
    atomic_store_explicit(&t->made, true, memory_order_release);
    return NULL;
}

static void s3d_join_chain(CpuTexSlot *t) {
    if (t->working) (void)pthread_join(t->worker, NULL);
    t->working = false;
}

// Whether a material layer waits for its worker. Never blocks.
static bool s3d_chain_pending(CpuTexSlot *t) {
    if (t->working && atomic_load_explicit(&t->made, memory_order_acquire)) s3d_join_chain(t);
    return t->working;
}

uint32_t game_render_upload_texture(
    uint32_t slot, uint32_t width, uint32_t height, const uint8_t *rgba, size_t len) {
    if (slot == 0u || slot >= SCENE3D_MAX_TEXTURES || !rgba || width == 0u || height == 0u ||
        width > 2048u || height > 2048u || (size_t)width * (size_t)height * 4u > len) {
        return 0u;
    }
    size_t bytes = (size_t)width * (size_t)height * 4u;
    uint8_t *copy = malloc(bytes);
    if (!copy) return 0u;
    memcpy(copy, rgba, bytes);
    CpuTexSlot *t = &g_cpu_tex[slot];
    s3d_join_chain(t);
    free(t->rgba);
    t->rgba = copy;
    t->width = width;
    t->height = height;
    t->generation = ++g_gen_counter;
    if (slot >= PBR_SLOT_BASE && slot < PBR_SLOT_END) {
        t->is_srgb = ((slot - PBR_SLOT_BASE) & 1u) == 0u;
        atomic_store(&t->made, false);
        t->working = pthread_create(&t->worker, NULL, s3d_chain_worker, t) == 0;
        if (!t->working) (void)s3d_chain_worker(t);
    }
    return slot;
}

void game_host_set_content_insets(float top_dp, float bottom_dp) {
    g_inset_top_dp = (isfinite(top_dp) && top_dp > 0.0f) ? top_dp : 0.0f;
    g_inset_bottom_dp = (isfinite(bottom_dp) && bottom_dp > 0.0f) ? bottom_dp : 0.0f;
}

float game_host_top_inset_dp(void) { return g_inset_top_dp; }
float game_host_bottom_inset_dp(void) { return g_inset_bottom_dp; }

// --- Memory, Buffer & Image Helpers ---

static uint32_t s3d_pick_mem(const VkPhysicalDeviceMemoryProperties *p, uint32_t bits, VkMemoryPropertyFlags want) {
    uint32_t n = p->memoryTypeCount < VK_MAX_MEMORY_TYPES ? p->memoryTypeCount : VK_MAX_MEMORY_TYPES;
    for (uint32_t i = 0u; i < n; i++) {
        if ((bits & (1u << i)) != 0u && (p->memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

static bool s3d_create_buffer(
    const Scene3DVk *s, VkDeviceSize size, VkBufferUsageFlags usage,
    VkBuffer *out_buf, VkDeviceMemory *out_mem, void **out_mapped) {
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (s->vk.CreateBuffer(s->device, &bci, NULL, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetBufferMemoryRequirements(s->device, buf, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) { s->vk.DestroyBuffer(s->device, buf, NULL); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &mem) != VK_SUCCESS) {
        s->vk.DestroyBuffer(s->device, buf, NULL); return false;
    }
    if (s->vk.BindBufferMemory(s->device, buf, mem, 0u) != VK_SUCCESS) {
        s->vk.FreeMemory(s->device, mem, NULL); s->vk.DestroyBuffer(s->device, buf, NULL); return false;
    }
    if (out_mapped != NULL) {
        void *p = NULL;
        if (s->vk.MapMemory(s->device, mem, 0u, size, 0u, &p) != VK_SUCCESS || p == NULL) {
            s->vk.FreeMemory(s->device, mem, NULL); s->vk.DestroyBuffer(s->device, buf, NULL); return false;
        }
        *out_mapped = p;
    }
    *out_buf = buf; *out_mem = mem;
    return true;
}

static bool s3d_create_image_2d(
    const Scene3DVk *s, uint32_t w, uint32_t h, uint32_t mips, uint32_t layers,
    VkImageCreateFlags flags, VkFormat fmt, VkImageUsageFlags usage,
    VkImage *out_img, VkDeviceMemory *out_mem) {
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = flags,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1u },
        .mipLevels = mips,
        .arrayLayers = layers,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    if (s->vk.CreateImage(s->device, &ici, NULL, &img) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, img, &req);
    uint32_t mt = UINT32_MAX;
    if ((usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0u) {
        mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT);
    }
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) { s->vk.DestroyImage(s->device, img, NULL); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &mem) != VK_SUCCESS) {
        s->vk.DestroyImage(s->device, img, NULL); return false;
    }
    if (s->vk.BindImageMemory(s->device, img, mem, 0u) != VK_SUCCESS) {
        s->vk.FreeMemory(s->device, mem, NULL);
        s->vk.DestroyImage(s->device, img, NULL);
        return false;
    }
    *out_img = img;
    *out_mem = mem;
    return true;
}

static bool s3d_create_image_3d(
    const Scene3DVk *s, uint32_t w, uint32_t h, uint32_t d, VkFormat fmt, VkImageUsageFlags usage,
    VkImage *out_img, VkDeviceMemory *out_mem) {
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_3D,
        .format = fmt,
        .extent = { w, h, d },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    if (s->vk.CreateImage(s->device, &ici, NULL, &img) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, img, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) { s->vk.DestroyImage(s->device, img, NULL); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &mem) != VK_SUCCESS) {
        s->vk.DestroyImage(s->device, img, NULL); return false;
    }
    if (s->vk.BindImageMemory(s->device, img, mem, 0u) != VK_SUCCESS) {
        s->vk.FreeMemory(s->device, mem, NULL); s->vk.DestroyImage(s->device, img, NULL); return false;
    }
    *out_img = img; *out_mem = mem;
    return true;
}

static bool s3d_create_view(
    const Scene3DVk *s, VkImage img, VkImageViewType type, VkFormat fmt,
    VkImageAspectFlags aspect, uint32_t base_mip, uint32_t mip_cnt,
    uint32_t base_layer, uint32_t layer_cnt, VkImageView *out_view) {
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img, .viewType = type, .format = fmt,
        .subresourceRange = {
            .aspectMask = aspect,
            .baseMipLevel = base_mip, .levelCount = mip_cnt,
            .baseArrayLayer = base_layer, .layerCount = layer_cnt,
        },
    };
    return s->vk.CreateImageView(s->device, &ivci, NULL, out_view) == VK_SUCCESS;
}

// --- Built-in Mesh Builder ---

typedef struct MeshBuilder {
    Scene3DVertex *verts;
    uint32_t v_len, v_cap;
    uint16_t *inds;
    uint32_t i_len, i_cap;
} MeshBuilder;

static bool mb_push_v(MeshBuilder *mb, float px, float py, float pz, float nx, float ny, float nz, float u, float v) {
    if (mb->v_len >= mb->v_cap) {
        uint32_t cap = mb->v_cap ? mb->v_cap * 2u : 512u;
        Scene3DVertex *nv = realloc(mb->verts, (size_t)cap * sizeof(Scene3DVertex));
        if (!nv) return false;
        mb->verts = nv; mb->v_cap = cap;
    }
    mb->verts[mb->v_len++] = (Scene3DVertex){ { px, py, pz }, { nx, ny, nz }, { u, v } };
    return true;
}

static bool mb_push_i(MeshBuilder *mb, uint16_t a, uint16_t b, uint16_t c) {
    if (mb->i_len + 3u > mb->i_cap) {
        uint32_t cap = mb->i_cap ? mb->i_cap * 2u : 1024u;
        while (cap < mb->i_len + 3u) cap *= 2u;
        uint16_t *ni = realloc(mb->inds, (size_t)cap * sizeof(uint16_t));
        if (!ni) return false;
        mb->inds = ni; mb->i_cap = cap;
    }
    mb->inds[mb->i_len++] = a; mb->inds[mb->i_len++] = b; mb->inds[mb->i_len++] = c;
    return true;
}

static bool mb_add_box(MeshBuilder *mb, S3DMeshRange *out) {
    out->vertex_offset = (int32_t)mb->v_len;
    out->first_index = mb->i_len;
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
        const float *d = faces[f];
        for (uint32_t c = 0u; c < 4u; c++) {
            if (!mb_push_v(mb, d[3u + c * 3u], d[4u + c * 3u], d[5u + c * 3u],
                           d[0], d[1], d[2], uvs[c][0], uvs[c][1])) return false;
        }
        if (!mb_push_i(mb, base, (uint16_t)(base + 1u), (uint16_t)(base + 2u))) return false;
        if (!mb_push_i(mb, base, (uint16_t)(base + 2u), (uint16_t)(base + 3u))) return false;
    }
    out->index_count = mb->i_len - out->first_index;
    return true;
}

static bool mb_add_sphere(MeshBuilder *mb, S3DMeshRange *out) {
    out->vertex_offset = (int32_t)mb->v_len;
    out->first_index = mb->i_len;
    const uint32_t rings = 12u, segs = 20u;
    const float pi = 3.14159265358979323846f;
    for (uint32_t r = 0u; r <= rings; r++) {
        float v = (float)r / (float)rings;
        float phi = pi * v;
        float y = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs;
            float theta = 2.0f * pi * u;
            float x = sr * cosf(theta), z = sr * sinf(theta);
            if (!mb_push_v(mb, x, y, z, x, y, z, u, v)) return false;
        }
    }
    const uint32_t stride = segs + 1u;
    for (uint32_t r = 0u; r < rings; r++) {
        for (uint32_t s = 0u; s < segs; s++) {
            uint16_t a = (uint16_t)(r * stride + s);
            uint16_t b = (uint16_t)((r + 1u) * stride + s);
            uint16_t c = (uint16_t)((r + 1u) * stride + s + 1u);
            uint16_t d = (uint16_t)(r * stride + s + 1u);
            if (!mb_push_i(mb, a, c, b)) return false;
            if (!mb_push_i(mb, a, d, c)) return false;
        }
    }
    out->index_count = mb->i_len - out->first_index;
    return true;
}

static bool mb_add_capsule(MeshBuilder *mb, S3DMeshRange *out) {
    out->vertex_offset = (int32_t)mb->v_len;
    out->first_index = mb->i_len;
    const uint32_t hemi = 6u, segs = 20u;
    const float pi = 3.14159265358979323846f;
    for (uint32_t r = 0u; r <= hemi; r++) {
        float v = 0.25f * (float)r / (float)hemi;
        float phi = 0.5f * pi * (float)r / (float)hemi;
        float ny = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs;
            float theta = 2.0f * pi * u;
            float nx = sr * cosf(theta), nz = sr * sinf(theta);
            if (!mb_push_v(mb, nx, 1.0f + ny, nz, nx, ny, nz, u, v)) return false;
        }
    }
    for (uint32_t r = 0u; r <= hemi; r++) {
        float v = 0.75f + 0.25f * (float)r / (float)hemi;
        float phi = 0.5f * pi + 0.5f * pi * (float)r / (float)hemi;
        float ny = cosf(phi), sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float u = (float)s / (float)segs;
            float theta = 2.0f * pi * u;
            float nx = sr * cosf(theta), nz = sr * sinf(theta);
            if (!mb_push_v(mb, nx, -1.0f + ny, nz, nx, ny, nz, u, v)) return false;
        }
    }
    const uint32_t total_rings = (hemi + 1u) * 2u - 1u;
    const uint32_t stride = segs + 1u;
    for (uint32_t r = 0u; r < total_rings; r++) {
        for (uint32_t s = 0u; s < segs; s++) {
            uint16_t a = (uint16_t)(r * stride + s);
            uint16_t b = (uint16_t)((r + 1u) * stride + s);
            uint16_t c = (uint16_t)((r + 1u) * stride + s + 1u);
            uint16_t d = (uint16_t)(r * stride + s + 1u);
            if (!mb_push_i(mb, a, c, b)) return false;
            if (!mb_push_i(mb, a, d, c)) return false;
        }
    }
    out->index_count = mb->i_len - out->first_index;
    return true;
}

static VkFormat s3d_pick_depth_format(const Scene3DVk *s) {
    static const VkFormat candidates[3] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D16_UNORM,
        VK_FORMAT_D24_UNORM_S8_UINT,
    };
    for (uint32_t i = 0u; i < 3u; i++) {
        VkFormatProperties fp;
        s->vk.GetPhysicalDeviceFormatProperties(s->phys_device, candidates[i], &fp);
        VkFormatFeatureFlags need = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((fp.optimalTilingFeatures & need) == need) return candidates[i];
    }
    return VK_FORMAT_D16_UNORM;
}

// --- Matrix Helpers ---

static void s3d_build_light_vp(
    bool outdoor, const float light_dir[3], const Scene3DInstance *insts, uint32_t count, float out[16]) {
    float lx = light_dir[0], ly = light_dir[1], lz = light_dir[2];
    float len = sqrtf(lx * lx + ly * ly + lz * lz);
    if (len < 1e-4f) { lx = 0.46f; ly = 0.82f; lz = 0.34f; len = sqrtf(lx * lx + ly * ly + lz * lz); }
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

    float ex = cx + lx * dist, ey = cy + ly * dist, ez = cz + lz * dist;
    float fx = -lx, fy = -ly, fz = -lz;
    float upx = 0.0f, upy = 1.0f, upz = 0.0f;
    if (fabsf(fy) > 0.95f) { upx = 0.0f; upy = 0.0f; upz = 1.0f; }
    float sx = fy * upz - fz * upy;
    float sy = fz * upx - fx * upz;
    float sz = fx * upy - fy * upx;
    float sl = sqrtf(sx * sx + sy * sy + sz * sz);
    sx /= sl; sy /= sl; sz /= sl;
    float ux = sy * fz - sz * fy;
    float uy = sz * fx - sx * fz;
    float uz = sx * fy - sy * fx;

    float v[16] = {
        sx, ux, -fx, 0.0f,
        sy, uy, -fy, 0.0f,
        sz, uz, -fz, 0.0f,
        -(sx * ex + sy * ey + sz * ez),
        -(ux * ex + uy * ey + uz * ez),
         (fx * ex + fy * ey + fz * ez),
        1.0f,
    };

    float p[16] = {
        1.0f / half, 0.0f, 0.0f, 0.0f,
        0.0f, -1.0f / half, 0.0f, 0.0f,
        0.0f, 0.0f, -1.0f / (zf - zn), 0.0f,
        0.0f, 0.0f, -zn / (zf - zn), 1.0f,
    };

    for (int col = 0; col < 4; col++) {
        for (int row = 0; row < 4; row++) {
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) sum += p[k * 4 + row] * v[col * 4 + k];
            out[col * 4 + row] = sum;
        }
    }
}

// Build a 90-deg FOV Vulkan perspective VP matrix directly from orthonormal (R=+x_clip, D=+y_clip, F=+z_cam).
static void s3d_build_face_vp(
    const float eye[3], const float R[3], const float D[3], const float F[3],
    float zn, float zf, float out[16]) {
    float a = zf / (zf - zn);
    float b = -(zf * zn) / (zf - zn);
    float re = R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2];
    float de = D[0] * eye[0] + D[1] * eye[1] + D[2] * eye[2];
    float fe = F[0] * eye[0] + F[1] * eye[1] + F[2] * eye[2];
    // Column-major 4x4: out[col * 4 + row]
    out[0]  = R[0];        out[1]  = D[0];        out[2]  = a * F[0];      out[3]  = F[0];
    out[4]  = R[1];        out[5]  = D[1];        out[6]  = a * F[1];      out[7]  = F[1];
    out[8]  = R[2];        out[9]  = D[2];        out[10] = a * F[2];      out[11] = F[2];
    out[12] = -re;         out[13] = -de;         out[14] = -a * fe + b;   out[15] = -fe;
}

// Right-handed 6 cube faces for Pass 2 point-light atlas (dot(R x D, F) = +1 -> matches CCW shadow_pipeline).
static void s3d_build_point_shadow_vp(const float eye[3], uint32_t face, float zn, float zf, float out[16]) {
    static const float kR[6][3] = {
        {  0, 0,  1 }, {  0, 0, -1 }, { 1, 0,  0 },
        {  1, 0,  0 }, { -1, 0,  0 }, { 1, 0,  0 },
    };
    static const float kD[6][3] = {
        { 0, -1,  0 }, { 0, -1,  0 }, { 0, 0, -1 },
        { 0,  0,  1 }, { 0, -1,  0 }, { 0, -1,  0 },
    };
    static const float kF[6][3] = {
        {  1,  0,  0 }, { -1,  0,  0 }, { 0,  1,  0 },
        {  0, -1,  0 }, {  0,  0,  1 }, { 0,  0, -1 },
    };
    s3d_build_face_vp(eye, kR[face], kD[face], kF[face], zn, zf, out);
}

// Exact Vulkan hardware samplerCube face bases for Pass 3 HDR cubemap (dot(R x D, F) = -1 -> uses CW cube_pipeline).
static void s3d_build_env_cube_vp(const float eye[3], uint32_t face, float zn, float zf, float out[16]) {
    static const float kR[6][3] = {
        {  0, 0, -1 }, {  0, 0,  1 }, { 1, 0,  0 },
        {  1, 0,  0 }, {  1, 0,  0 }, { -1, 0, 0 },
    };
    static const float kD[6][3] = {
        { 0, -1,  0 }, { 0, -1,  0 }, { 0, 0,  1 },
        { 0,  0, -1 }, { 0, -1,  0 }, { 0, -1, 0 },
    };
    static const float kF[6][3] = {
        {  1,  0,  0 }, { -1,  0,  0 }, { 0,  1,  0 },
        {  0, -1,  0 }, {  0,  0,  1 }, { 0,  0, -1 },
    };
    s3d_build_face_vp(eye, kR[face], kD[face], kF[face], zn, zf, out);
}

static bool s3d_invert_mat4(const float m[16], float out[16]) {
    double inv[16];
    double d[16];
    for (int i = 0; i < 16; i++) d[i] = (double)m[i];

    inv[0]  =  d[5]*d[10]*d[15] - d[5]*d[11]*d[14] - d[9]*d[6]*d[15] + d[9]*d[7]*d[14] + d[13]*d[6]*d[11] - d[13]*d[7]*d[10];
    inv[4]  = -d[4]*d[10]*d[15] + d[4]*d[11]*d[14] + d[8]*d[6]*d[15] - d[8]*d[7]*d[14] - d[12]*d[6]*d[11] + d[12]*d[7]*d[10];
    inv[8]  =  d[4]*d[9]*d[15]  - d[4]*d[11]*d[13] - d[8]*d[5]*d[15] + d[8]*d[7]*d[13] + d[12]*d[5]*d[11] - d[12]*d[7]*d[9];
    inv[12] = -d[4]*d[9]*d[14]  + d[4]*d[10]*d[13] + d[8]*d[5]*d[14] - d[8]*d[6]*d[13] - d[12]*d[5]*d[10] + d[12]*d[6]*d[9];

    inv[1]  = -d[1]*d[10]*d[15] + d[1]*d[11]*d[14] + d[9]*d[2]*d[15] - d[9]*d[3]*d[14] - d[13]*d[2]*d[11] + d[13]*d[3]*d[10];
    inv[5]  =  d[0]*d[10]*d[15] - d[0]*d[11]*d[14] - d[8]*d[2]*d[15] + d[8]*d[3]*d[14] + d[12]*d[2]*d[11] - d[12]*d[3]*d[10];
    inv[9]  = -d[0]*d[9]*d[15]  + d[0]*d[11]*d[13] + d[8]*d[1]*d[15] - d[8]*d[3]*d[13] - d[12]*d[1]*d[11] + d[12]*d[3]*d[9];
    inv[13] =  d[0]*d[9]*d[14]  - d[0]*d[10]*d[13] - d[8]*d[1]*d[14] + d[8]*d[2]*d[13] + d[12]*d[1]*d[10] - d[12]*d[2]*d[9];

    inv[2]  =  d[1]*d[6]*d[15]  - d[1]*d[7]*d[14]  - d[5]*d[2]*d[15] + d[5]*d[3]*d[14] + d[13]*d[2]*d[7]  - d[13]*d[3]*d[6];
    inv[6]  = -d[0]*d[6]*d[15]  + d[0]*d[7]*d[14]  + d[4]*d[2]*d[15] - d[4]*d[3]*d[14] - d[12]*d[2]*d[7]  + d[12]*d[3]*d[6];
    inv[10] =  d[0]*d[5]*d[15]  - d[0]*d[7]*d[13]  - d[4]*d[1]*d[15] + d[4]*d[3]*d[13] + d[12]*d[1]*d[7]  - d[12]*d[3]*d[5];
    inv[14] = -d[0]*d[5]*d[14]  + d[0]*d[6]*d[13]  + d[4]*d[1]*d[14] - d[4]*d[2]*d[13] - d[12]*d[1]*d[6]  + d[12]*d[2]*d[5];

    inv[3]  = -d[1]*d[6]*d[11]  + d[1]*d[7]*d[10]  + d[5]*d[2]*d[11] - d[5]*d[3]*d[10] - d[9]*d[2]*d[7]   + d[9]*d[3]*d[6];
    inv[7]  =  d[0]*d[6]*d[11]  - d[0]*d[7]*d[10]  - d[4]*d[2]*d[11] + d[4]*d[3]*d[10] + d[8]*d[2]*d[7]   - d[8]*d[3]*d[6];
    inv[11] = -d[0]*d[5]*d[11]  + d[0]*d[7]*d[9]   + d[4]*d[1]*d[11] - d[4]*d[3]*d[9]  - d[8]*d[1]*d[7]   + d[8]*d[3]*d[5];
    inv[15] =  d[0]*d[5]*d[10]  - d[0]*d[6]*d[9]   - d[4]*d[1]*d[10] + d[4]*d[2]*d[9]  + d[8]*d[1]*d[6]   - d[8]*d[2]*d[5];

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

// --- Pipeline & Render Pass Creation Helpers ---

static bool s3d_create_fullscreen_pipeline(
    const Scene3DVk *s, VkRenderPass rp, VkPipelineLayout layout,
    const uint32_t *vert_spv, size_t vert_bytes,
    const uint32_t *frag_spv, size_t frag_bytes,
    bool additive_blend, bool has_depth_attachment, uint32_t color_att_count,
    VkPipeline *out_pipe) {
    const VkShaderModuleCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = vert_bytes, .pCode = vert_spv,
    };
    const VkShaderModuleCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = frag_bytes, .pCode = frag_spv,
    };
    VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    if (s->vk.CreateShaderModule(s->device, &vci, NULL, &vert) != VK_SUCCESS) return false;
    if (s->vk.CreateShaderModule(s->device, &fci, NULL, &frag) != VK_SUCCESS) {
        s->vk.DestroyShaderModule(s->device, vert, NULL); return false;
    }
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1u, .scissorCount = 1u,
    };
    const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    const VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2u, .pDynamicStates = dyn_states,
    };
    const VkPipelineRasterizationStateCreateInfo rast = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        // The sky, at the far plane, goes only where nothing else was drawn.
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };
    const VkPipelineColorBlendAttachmentState batts[2] = {
        {
            .blendEnable = additive_blend ? VK_TRUE : VK_FALSE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
            .colorBlendOp = VK_BLEND_OP_ADD,
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
        {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
    };
    const VkPipelineColorBlendStateCreateInfo blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = (color_att_count >= 2u) ? 2u : 1u, .pAttachments = batts,
    };
    const VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = has_depth_attachment ? &ds : NULL,
        .pColorBlendState = &blend, .pDynamicState = &dyn,
        .layout = layout, .renderPass = rp,
    };
    VkResult rc = s->vk.CreateGraphicsPipelines(s->device, s->cache, 1u, &pci, NULL, out_pipe);
    s->vk.DestroyShaderModule(s->device, frag, NULL);
    s->vk.DestroyShaderModule(s->device, vert, NULL);
    return rc == VK_SUCCESS;
}

// Creates `pci` with other shaders. `vert` may be an existing module; else `vert_spv` is compiled.
static bool s3d_create_pipeline_with(
    const Scene3DVk *s, VkGraphicsPipelineCreateInfo pci, VkShaderModule vert,
    const uint32_t *vert_spv, size_t vert_size, const uint32_t *frag_spv, size_t frag_size, VkPipeline *out) {
    VkShaderModule own_vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    const VkShaderModuleCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = frag_size, .pCode = frag_spv,
    };
    if (s->vk.CreateShaderModule(s->device, &fci, NULL, &frag) != VK_SUCCESS) return false;
    if (vert == VK_NULL_HANDLE) {
        const VkShaderModuleCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vert_size, .pCode = vert_spv,
        };
        if (s->vk.CreateShaderModule(s->device, &vci, NULL, &own_vert) != VK_SUCCESS) {
            s->vk.DestroyShaderModule(s->device, frag, NULL); return false;
        }
        vert = own_vert;
    }
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
    };
    pci.pStages = stages;
    VkResult rc = s->vk.CreateGraphicsPipelines(s->device, s->cache, 1u, &pci, NULL, out);
    s->vk.DestroyShaderModule(s->device, frag, NULL);
    if (own_vert != VK_NULL_HANDLE) s->vk.DestroyShaderModule(s->device, own_vert, NULL);
    return rc == VK_SUCCESS;
}

typedef enum ScenePipe {
    SCENE_PIPE_OPAQUE, SCENE_PIPE_OPAQUE_SIMPLE, SCENE_PIPE_OPAQUE_UNLIT, SCENE_PIPE_OPAQUE_PBR, SCENE_PIPE_OPAQUE_PBR_SCANNED,
    SCENE_PIPE_ALPHA, SCENE_PIPE_ALPHA_UNLIT,
    SCENE_PIPE_SHORE, SCENE_PIPE_WATER
} ScenePipe;

static bool s3d_create_scene_pipeline(
    const Scene3DVk *s, VkRenderPass rp, VkFrontFace front_face, ScenePipe which, VkPipeline *out) {
    const VkShaderModuleCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_scene3d_vert_spv), .pCode = k_scene3d_vert_spv,
    };
    const VkShaderModuleCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_scene3d_frag_spv), .pCode = k_scene3d_frag_spv,
    };
    VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    if (s->vk.CreateShaderModule(s->device, &vci, NULL, &vert) != VK_SUCCESS) return false;
    if (s->vk.CreateShaderModule(s->device, &fci, NULL, &frag) != VK_SUCCESS) {
        s->vk.DestroyShaderModule(s->device, vert, NULL); return false;
    }
    uint32_t spec_mode = 0u;
    if (which == SCENE_PIPE_OPAQUE_SIMPLE) spec_mode = 1u;
    else if (which == SCENE_PIPE_OPAQUE_UNLIT || which == SCENE_PIPE_ALPHA_UNLIT) spec_mode = 2u;
    else if (which == SCENE_PIPE_OPAQUE_PBR) spec_mode = 3u;
    else if (which == SCENE_PIPE_OPAQUE_PBR_SCANNED) spec_mode = 4u;
    const VkSpecializationMapEntry spec_entry = { .constantID = 0u, .offset = 0u, .size = sizeof(uint32_t) };
    const VkSpecializationInfo spec_info = {
        .mapEntryCount = 1u, .pMapEntries = &spec_entry,
        .dataSize = sizeof(spec_mode), .pData = &spec_mode,
    };
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main",
          .pSpecializationInfo = (spec_mode != 0u) ? &spec_info : NULL },
    };
    const VkVertexInputBindingDescription bindings[2] = {
        { 0u, sizeof(Scene3DVertex), VK_VERTEX_INPUT_RATE_VERTEX },
        { 1u, sizeof(Scene3DInstance), VK_VERTEX_INPUT_RATE_INSTANCE },
    };
    const VkVertexInputAttributeDescription attrs[8] = {
        { 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Scene3DVertex, pos) },
        { 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Scene3DVertex, normal) },
        { 2u, 0u, VK_FORMAT_R32G32_SFLOAT,    (uint32_t)offsetof(Scene3DVertex, uv) },
        { 3u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, pos) },
        { 4u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, quat) },
        { 5u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, scale) },
        { 6u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, material) },
        { 7u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, uv_rect) },
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 2u, .pVertexBindingDescriptions = bindings,
        .vertexAttributeDescriptionCount = 8u, .pVertexAttributeDescriptions = attrs,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1u, .scissorCount = 1u,
    };
    const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    const VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2u, .pDynamicStates = dyn_states,
    };
    const VkPipelineRasterizationStateCreateInfo rast = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = front_face,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState batts[2] = {
        {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
        {
            .blendEnable = VK_FALSE,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
    };
    const VkPipelineColorBlendStateCreateInfo blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 2u, .pAttachments = batts,
    };
    const VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = &ds,
        .pColorBlendState = &blend, .pDynamicState = &dyn,
        .layout = s->pipeline_layout, .renderPass = rp,
    };
    const VkPipelineDepthStencilStateCreateInfo ds_alpha = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState batts_alpha[2] = {
        {
            .blendEnable = VK_TRUE,
            .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
            .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .colorBlendOp = VK_BLEND_OP_ADD,
            // The target's alpha is how much of the solid surface still shows, for the final pass.
            .srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
            .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
            .alphaBlendOp = VK_BLEND_OP_ADD,
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        },
        {
            .blendEnable = VK_FALSE,
            .colorWriteMask = 0u,
        },
    };
    const VkPipelineColorBlendStateCreateInfo blend_alpha = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 2u, .pAttachments = batts_alpha,
    };
    const VkGraphicsPipelineCreateInfo pci_alpha = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = &ds_alpha,
        .pColorBlendState = &blend_alpha, .pDynamicState = &dyn,
        .layout = s->pipeline_layout, .renderPass = rp,
    };
    bool ok = false;
    if (which == SCENE_PIPE_OPAQUE || which == SCENE_PIPE_OPAQUE_SIMPLE ||
        which == SCENE_PIPE_OPAQUE_UNLIT || which == SCENE_PIPE_OPAQUE_PBR ||
        which == SCENE_PIPE_OPAQUE_PBR_SCANNED) {
        ok = s->vk.CreateGraphicsPipelines(s->device, s->cache, 1u, &pci, NULL, out) == VK_SUCCESS;
    } else if (which == SCENE_PIPE_ALPHA || which == SCENE_PIPE_ALPHA_UNLIT) {
        ok = s->vk.CreateGraphicsPipelines(s->device, s->cache, 1u, &pci_alpha, NULL, out) == VK_SUCCESS;
    }
    if (which == SCENE_PIPE_SHORE) {
        VkGraphicsPipelineCreateInfo shore = pci;
        shore.layout = s->water_layout;
        ok = s3d_create_pipeline_with(s, shore, vert,
            NULL, 0u, k_scene3d_shore_frag_spv, sizeof(k_scene3d_shore_frag_spv), out);
    }
    if (which == SCENE_PIPE_WATER) {
        // Water covers the bed by its own opacity but always owns the normal and the depth, so the
        // screen-space reflections see the surface and not what lies under it.
        VkPipelineColorBlendAttachmentState batts_water[2] = { batts_alpha[0], batts[1] };
        batts_water[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;  // counts as solid: it owns the depth
        batts_water[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        VkPipelineColorBlendStateCreateInfo blend_water = blend;
        blend_water.pAttachments = batts_water;
        VkGraphicsPipelineCreateInfo water = pci;
        water.pColorBlendState = &blend_water;
        water.layout = s->water_layout;
        ok = s3d_create_pipeline_with(s, water, VK_NULL_HANDLE,
            k_scene3d_water_vert_spv, sizeof(k_scene3d_water_vert_spv),
            k_scene3d_water_frag_spv, sizeof(k_scene3d_water_frag_spv), out);
    }
    s->vk.DestroyShaderModule(s->device, frag, NULL);
    s->vk.DestroyShaderModule(s->device, vert, NULL);
    return ok;
}

static bool s3d_create_sky_pipeline(const Scene3DVk *s, VkRenderPass rp, VkPipeline *out) {
    return s3d_create_fullscreen_pipeline(
        s, rp, s->pipeline_layout,
        k_scene3d_sky_vert_spv, sizeof(k_scene3d_sky_vert_spv),
        k_scene3d_sky_frag_spv, sizeof(k_scene3d_sky_frag_spv),
        false, true, 2u, out);
}

static bool s3d_init_fixed_passes(Scene3DVk *s) {
    // 1. Shadow Render Pass (shared by Pass 1 directional & Pass 2 point atlas)
    {
        const VkAttachmentDescription att = {
            .format = s->depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        };
        const VkAttachmentReference dref = { 0u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        const VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .pDepthStencilAttachment = &dref,
        };
        const VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
                .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            },
        };
        const VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1u, .pAttachments = &att,
            .subpassCount = 1u, .pSubpasses = &sub,
            .dependencyCount = 2u, .pDependencies = deps,
        };
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->shadow_pass) != VK_SUCCESS) return false;
    }

    // 2. Cube Capture Render Pass (Pass 3 mip 0: HDR color stored as shader-read, dummy MRT #1 NR, depth transient)
    {
        const VkAttachmentDescription atts[3] = {
            {
                .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            {
                .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            },
            {
                .format = s->depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            },
        };
        const VkAttachmentReference crefs[2] = {
            { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
            { 1u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        };
        const VkAttachmentReference dref = { 2u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        const VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 2u, .pColorAttachments = crefs,
            .pDepthStencilAttachment = &dref,
        };
        const VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
                .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            },
        };
        const VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 3u, .pAttachments = atts,
            .subpassCount = 1u, .pSubpasses = &sub,
            .dependencyCount = 2u, .pDependencies = deps,
        };
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->cube_capture_pass) != VK_SUCCESS) return false;
    }

    // 3. Main HDR Render Pass (Pass 4: HDR color + MRT #1 Normal/Roughness/Refl GBuffer + D32 depth all stored as shader-read for Passes 5-7)
    {
        VkAttachmentDescription atts[3] = {
            {
                .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            {
                .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            },
            {
                .format = s->depth_format, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            },
        };
        const VkAttachmentReference crefs[2] = {
            { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
            { 1u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        };
        const VkAttachmentReference dref = { 2u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        const VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 2u, .pColorAttachments = crefs,
            .pDepthStencilAttachment = &dref,
        };
        VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
                .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            },
        };
        const VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 3u, .pAttachments = atts,
            .subpassCount = 1u, .pSubpasses = &sub,
            .dependencyCount = 2u, .pDependencies = deps,
        };
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->hdr_pass) != VK_SUCCESS) return false;

        // The same targets, continued after the scene behind the water has been copied.
        for (uint32_t i = 0u; i < 3u; i++) {
            atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[i].initialLayout = atts[i].finalLayout;
        }
        deps[0].dstStageMask |= VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[0].dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->hdr_load_pass) != VK_SUCCESS) return false;
    }

    // 4. Post Write Render Pass (Prefilter, GTAO, GTAO Blur, Bloom Downsample)
    {
        const VkAttachmentDescription att = {
            .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkAttachmentReference cref = { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        const VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1u, .pColorAttachments = &cref,
        };
        const VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
                .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            },
        };
        const VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1u, .pAttachments = &att,
            .subpassCount = 1u, .pSubpasses = &sub,
            .dependencyCount = 2u, .pDependencies = deps,
        };
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->post_write_pass) != VK_SUCCESS) return false;
    }

    // 5. Bloom Additive Upsample Render Pass (loads existing mip, blends additively)
    {
        const VkAttachmentDescription att = {
            .format = HDR_COLOR_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkAttachmentReference cref = { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        const VkSubpassDescription sub = {
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .colorAttachmentCount = 1u, .pColorAttachments = &cref,
        };
        const VkSubpassDependency deps[2] = {
            {
                .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
                .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            },
            {
                .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
                .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            },
        };
        const VkRenderPassCreateInfo rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 1u, .pAttachments = &att,
            .subpassCount = 1u, .pSubpasses = &sub,
            .dependencyCount = 2u, .pDependencies = deps,
        };
        if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->bloom_add_pass) != VK_SUCCESS) return false;
    }

    return true;
}

// Shadow pipeline (depth only, CCW, depth bias)
static bool s3d_create_shadow_pipeline(const Scene3DVk *s, VkPipeline *out) {
    const VkShaderModuleCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_scene3d_shadow_vert_spv), .pCode = k_scene3d_shadow_vert_spv,
    };
    VkShaderModule vert = VK_NULL_HANDLE;
    if (s->vk.CreateShaderModule(s->device, &vci, NULL, &vert) != VK_SUCCESS) return false;
    const VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main",
    };
    const VkVertexInputBindingDescription bindings[2] = {
        { 0u, sizeof(Scene3DVertex), VK_VERTEX_INPUT_RATE_VERTEX },
        { 1u, sizeof(Scene3DInstance), VK_VERTEX_INPUT_RATE_INSTANCE },
    };
    const VkVertexInputAttributeDescription attrs[8] = {
        { 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Scene3DVertex, pos) },
        { 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Scene3DVertex, normal) },
        { 2u, 0u, VK_FORMAT_R32G32_SFLOAT,    (uint32_t)offsetof(Scene3DVertex, uv) },
        { 3u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, pos) },
        { 4u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, quat) },
        { 5u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, scale) },
        { 6u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, material) },
        { 7u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, uv_rect) },
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 2u, .pVertexBindingDescriptions = bindings,
        .vertexAttributeDescriptionCount = 8u, .pVertexAttributeDescriptions = attrs,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo vp = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1u, .scissorCount = 1u,
    };
    const VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    const VkPipelineDynamicStateCreateInfo dyn = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2u, .pDynamicStates = dyn_states,
    };
    const VkPipelineRasterizationStateCreateInfo rast = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .depthBiasConstantFactor = 1.5f,
        .depthBiasSlopeFactor = 2.0f,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    const VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 1u, .pStages = &stage,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = &ds,
        .pDynamicState = &dyn,
        .layout = s->shadow_layout, .renderPass = s->shadow_pass,
    };
    VkResult rc = s->vk.CreateGraphicsPipelines(s->device, s->cache, 1u, &pci, NULL, out);
    s->vk.DestroyShaderModule(s->device, vert, NULL);
    return rc == VK_SUCCESS;
}

static bool s3d_create_post_pipeline(
    const Scene3DVk *s, VkRenderPass rp, VkPipelineLayout layout,
    const uint32_t *frag_spv, size_t frag_bytes, bool additive, VkPipeline *out) {
    return s3d_create_fullscreen_pipeline(s, rp, layout,
        k_scene3d_fullscreen_vert_spv, sizeof(k_scene3d_fullscreen_vert_spv),
        frag_spv, frag_bytes, additive, false, 1u, out);
}

// The cube faces wind the other way round on screen, so their pipelines are CW and the main ones CCW.
static bool s3d_create_pipe(Scene3DVk *s, uint32_t pipe) {
    const VkFrontFace ccw = VK_FRONT_FACE_COUNTER_CLOCKWISE, cw = VK_FRONT_FACE_CLOCKWISE;
    switch (pipe) {
    case PIPE_OPAQUE: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_OPAQUE, &s->pipeline);
    case PIPE_OPAQUE_SIMPLE: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_OPAQUE_SIMPLE, &s->pipeline_simple);
    case PIPE_OPAQUE_UNLIT: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_OPAQUE_UNLIT, &s->pipeline_unlit);
    case PIPE_OPAQUE_PBR: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_OPAQUE_PBR, &s->pipeline_pbr);
    case PIPE_OPAQUE_PBR_SCANNED: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_OPAQUE_PBR_SCANNED, &s->pipeline_pbr_scanned);
    case PIPE_ALPHA: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_ALPHA, &s->pipeline_alpha);
    case PIPE_ALPHA_UNLIT: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_ALPHA_UNLIT, &s->pipeline_alpha_unlit);
    case PIPE_CUBE_OPAQUE:
        return s3d_create_scene_pipeline(s, s->cube_capture_pass, cw, SCENE_PIPE_OPAQUE, &s->cube_pipeline);
    case PIPE_CUBE_SIMPLE:
        return s3d_create_scene_pipeline(s, s->cube_capture_pass, cw, SCENE_PIPE_OPAQUE_SIMPLE, &s->cube_pipeline_simple);
    case PIPE_CUBE_PBR:
        return s3d_create_scene_pipeline(s, s->cube_capture_pass, cw, SCENE_PIPE_OPAQUE_PBR, &s->cube_pipeline_pbr);
    case PIPE_CUBE_ALPHA:
        return s3d_create_scene_pipeline(s, s->cube_capture_pass, cw, SCENE_PIPE_ALPHA, &s->cube_pipeline_alpha);
    case PIPE_SHORE: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_SHORE, &s->shore_pipeline);
    case PIPE_WATER: return s3d_create_scene_pipeline(s, s->hdr_pass, ccw, SCENE_PIPE_WATER, &s->water_pipeline);
    case PIPE_SKY: return s3d_create_sky_pipeline(s, s->hdr_pass, &s->sky_pipeline);
    case PIPE_CUBE_SKY: return s3d_create_sky_pipeline(s, s->cube_capture_pass, &s->cube_sky_pipeline);
    case PIPE_SHADOW: return s3d_create_shadow_pipeline(s, &s->shadow_pipeline);
    case PIPE_PREFILTER:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->prefilter_layout,
            k_scene3d_cubemap_prefilter_frag_spv, sizeof(k_scene3d_cubemap_prefilter_frag_spv), false, &s->prefilter_pipeline);
    case PIPE_GTAO:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->gtao_layout,
            k_scene3d_gtao_frag_spv, sizeof(k_scene3d_gtao_frag_spv), false, &s->gtao_pipeline);
    case PIPE_GTAO_BLUR:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post_single_layout,
            k_scene3d_gtao_blur_frag_spv, sizeof(k_scene3d_gtao_blur_frag_spv), false, &s->gtao_blur_pipeline);
    case PIPE_HALF_HZ:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_half_hz_frag_spv, sizeof(k_scene3d_half_hz_frag_spv), false, &s->half_hz_pipeline);
    case PIPE_SSR:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_ssr_frag_spv, sizeof(k_scene3d_ssr_frag_spv), false, &s->ssr_pipeline);
    case PIPE_SSR_BLUR:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_ssr_blur_frag_spv, sizeof(k_scene3d_ssr_blur_frag_spv), false, &s->ssr_blur_pipeline);
    case PIPE_SSGI:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_ssgi_frag_spv, sizeof(k_scene3d_ssgi_frag_spv), false, &s->ssgi_pipeline);
    case PIPE_SSGI_BLUR:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_ssgi_blur_frag_spv, sizeof(k_scene3d_ssgi_blur_frag_spv), false, &s->ssgi_blur_pipeline);
    case PIPE_BLOOM_DOWN:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post_single_layout,
            k_scene3d_bloom_down_frag_spv, sizeof(k_scene3d_bloom_down_frag_spv), false, &s->bloom_down_pipeline);
    case PIPE_BLOOM_UP:
        return s3d_create_post_pipeline(s, s->bloom_add_pass, s->post_single_layout,
            k_scene3d_bloom_up_frag_spv, sizeof(k_scene3d_bloom_up_frag_spv), true, &s->bloom_up_pipeline);
    case PIPE_SCENE_COPY:
        return s3d_create_post_pipeline(s, s->post_write_pass, s->post3_layout,
            k_scene3d_scene_copy_frag_spv, sizeof(k_scene3d_scene_copy_frag_spv), false, &s->scene_copy_pipeline);
    default: return false;
    }
}

static uint64_t s3d_now_ms(void) {
    struct timespec ts = { 0 };
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000uLL + (uint64_t)ts.tv_nsec / 1000000uLL;
}

static void *s3d_compile_worker(void *arg) {
    Scene3DVk *s = arg;
    if (!atomic_exchange_explicit(&s->sky_noise_started, true, memory_order_acq_rel)) {
        const size_t n3_bytes = (size_t)SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * 4u;
        const size_t n2_bytes = (size_t)SKY_NOISE_2D_DIM * SKY_NOISE_2D_DIM * 4u;
        uint8_t *n3 = sky_build_noise_3d();
        uint8_t *n2 = sky_build_noise_2d();
        if (n3 && s->sky_noise_stage_mapped) memcpy(s->sky_noise_stage_mapped, n3, n3_bytes);
        if (n2 && s->sky_noise_stage_mapped) memcpy((uint8_t *)s->sky_noise_stage_mapped + n3_bytes, n2, n2_bytes);
        free(n3);
        free(n2);
        atomic_store_explicit(&s->sky_noise_ready, true, memory_order_release);
    }
    for (;;) {
        const uint32_t pipe = atomic_fetch_add_explicit(&s->next_pipe, 1u, memory_order_relaxed);
        if (pipe >= PIPE_COUNT || atomic_load_explicit(&s->stop_compiling, memory_order_relaxed)) break;
        if (!s3d_create_pipe(s, pipe)) {
            S3D_LOGW("the graphics driver rejected scene pipeline %u", pipe);
            atomic_store_explicit(&s->pipes_failed, true, memory_order_release);
        }
        // Release: whoever sees the count drop also sees the pipelines.
        if (pipe < PIPE_CORE_COUNT) atomic_fetch_sub_explicit(&s->core_left, 1u, memory_order_release);
        const uint32_t left = atomic_fetch_sub_explicit(&s->pipes_left, 1u, memory_order_acq_rel) - 1u;
        const uint64_t now = s3d_now_ms();
        if (left == 0u) S3D_LOGI("scene pipelines ready after %llu ms", (unsigned long long)(now - s->compile_start_ms));
        // Someone who closes the app during a long first compile keeps what is done so far.
        uint64_t saved = atomic_load_explicit(&s->cache_saved_ms, memory_order_relaxed);
        if (left == 0u || (now - saved > 1000uLL &&
                atomic_compare_exchange_strong(&s->cache_saved_ms, &saved, now))) {
            pipeline_cache_save(s->pipeline_cache);
        }
    }
    return NULL;
}

// Compiling takes a phone from a fraction of a second to many seconds, so it never runs on the UI
// thread. Until it is done `scene3d_vk_record` leaves the scene out and only the interface shows.
bool scene3d_vk_start_compiling(Scene3DVk *s) {
    if (!s || s->worker_count > 0u) return false;
    atomic_store(&s->core_left, PIPE_CORE_COUNT);
    atomic_store(&s->pipes_left, PIPE_COUNT);
    s->compile_start_ms = s3d_now_ms();
    atomic_store(&s->cache_saved_ms, s->compile_start_ms);
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t want = cores > 3 ? (uint32_t)(cores - 2) : 1u;
    if (want > SCENE3D_COMPILE_THREADS) want = SCENE3D_COMPILE_THREADS;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return false;
    // Shader compilers recurse deeply. The default stack of a thread is 1 MB, the UI thread has 8.
    (void)pthread_attr_setstacksize(&attr, 8u << 20);
    while (s->worker_count < want &&
           pthread_create(&s->workers[s->worker_count], &attr, s3d_compile_worker, s) == 0) s->worker_count++;
    pthread_attr_destroy(&attr);
    return s->worker_count > 0u;
}

static void s3d_stop_compiling(Scene3DVk *s) {
    atomic_store_explicit(&s->stop_compiling, true, memory_order_relaxed);
    for (uint32_t i = 0u; i < s->worker_count; i++) (void)pthread_join(s->workers[i], NULL);
    s->worker_count = 0u;
}

static bool s3d_ready(const Scene3DVk *s) {
    if (atomic_load_explicit(&s->pipes_failed, memory_order_acquire)) return false;
    if (!atomic_load_explicit(&s->sky_noise_ready, memory_order_acquire)) return false;
    // The first scene needs all its materials. A later upload shows once it is done.
    for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END && !s->pbr_arrays_inited; t++) {
        if (s3d_chain_pending(&g_cpu_tex[t])) return false;
    }
    return atomic_load_explicit(g_water_on ? &s->pipes_left : &s->core_left, memory_order_acquire) == 0u;
}

static bool s3d_init_fixed_targets(Scene3DVk *s) {
    // Pass 1: 2048x2048 directional shadow map
    if (!s3d_create_image_2d(s, SHADOW_MAP_DIM, SHADOW_MAP_DIM, 1u, 1u, 0u, s->depth_format,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->shadow_image, &s->shadow_mem) ||
        !s3d_create_view(s, s->shadow_image, VK_IMAGE_VIEW_TYPE_2D, s->depth_format,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u, &s->shadow_view)) return false;
    {
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->shadow_pass, .attachmentCount = 1u, .pAttachments = &s->shadow_view,
            .width = SHADOW_MAP_DIM, .height = SHADOW_MAP_DIM, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->shadow_fb) != VK_SUCCESS) return false;
    }

    // Pass 2: 2304x1536 4x6 point-light cube shadow atlas (384x384/face)
    if (!s3d_create_image_2d(s, POINT_ATLAS_W, POINT_ATLAS_H, 1u, 1u, 0u, s->depth_format,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->point_shadow_image, &s->point_shadow_mem) ||
        !s3d_create_view(s, s->point_shadow_image, VK_IMAGE_VIEW_TYPE_2D, s->depth_format,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u, &s->point_shadow_view)) return false;
    {
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->shadow_pass, .attachmentCount = 1u, .pAttachments = &s->point_shadow_view,
            .width = POINT_ATLAS_W, .height = POINT_ATLAS_H, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->point_shadow_fb) != VK_SUCCESS) return false;
    }

    // Pass 3: 128x128x6 5-mip HDR local reflection cubemap + 128x128 dummy MRT #1 NR + 128x128 depth
    if (!s3d_create_image_2d(s, ENV_CUBE_DIM, ENV_CUBE_DIM, ENV_CUBE_MIPS, 6u,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->env_cube_image, &s->env_cube_mem) ||
        !s3d_create_view(s, s->env_cube_image, VK_IMAGE_VIEW_TYPE_CUBE, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, ENV_CUBE_MIPS, 0u, 6u, &s->env_cube_view) ||
        !s3d_create_view(s, s->env_cube_image, VK_IMAGE_VIEW_TYPE_CUBE, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u, &s->env_cube_mip0_view)) return false;

    // 1x1x6 dummy cubemap bound during Pass 3 capture so env_cube_image is never simultaneously read+written
    if (!s3d_create_image_2d(s, 1u, 1u, 1u, 6u,
            VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->dummy_cube_image, &s->dummy_cube_mem) ||
        !s3d_create_view(s, s->dummy_cube_image, VK_IMAGE_VIEW_TYPE_CUBE, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u, &s->dummy_cube_view)) return false;

    // 128x128 dummy MRT #1 NR attachment for Pass 3 capture (transient/tile-only on TBDR GPUs)
    if (!s3d_create_image_2d(s, ENV_CUBE_DIM, ENV_CUBE_DIM, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            &s->cube_nr_dummy_image, &s->cube_nr_dummy_mem) ||
        !s3d_create_view(s, s->cube_nr_dummy_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->cube_nr_dummy_view)) return false;

    if (!s3d_create_image_2d(s, ENV_CUBE_DIM, ENV_CUBE_DIM, 1u, 1u, 0u, s->depth_format,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            &s->cube_depth_image, &s->cube_depth_mem) ||
        !s3d_create_view(s, s->cube_depth_image, VK_IMAGE_VIEW_TYPE_2D, s->depth_format,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u, &s->cube_depth_view)) return false;

    for (uint32_t m = 0u; m < ENV_CUBE_MIPS; m++) {
        uint32_t dim = ENV_CUBE_DIM >> m;
        for (uint32_t f = 0u; f < 6u; f++) {
            if (!s3d_create_view(s, s->env_cube_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
                    VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, f, 1u, &s->env_cube_face_views[m][f])) return false;
            if (m == 0u) {
                const VkImageView atts[3] = {
                    s->env_cube_face_views[0][f], s->cube_nr_dummy_view, s->cube_depth_view,
                };
                const VkFramebufferCreateInfo fbci = {
                    .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                    .renderPass = s->cube_capture_pass, .attachmentCount = 3u, .pAttachments = atts,
                    .width = dim, .height = dim, .layers = 1u,
                };
                if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->cube_capture_fb[f]) != VK_SUCCESS) return false;
            } else {
                const VkFramebufferCreateInfo fbci = {
                    .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                    .renderPass = s->post_write_pass, .attachmentCount = 1u,
                    .pAttachments = &s->env_cube_face_views[m][f],
                    .width = dim, .height = dim, .layers = 1u,
                };
                if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->cube_prefilter_fb[m - 1u][f]) != VK_SUCCESS) return false;
            }
        }
    }

    // Precomputed seamless 3D cloud + 2D weather/ocean noise images & staging buffer
    const size_t n3_bytes = (size_t)SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * 4u;
    const size_t n2_bytes = (size_t)SKY_NOISE_2D_DIM * SKY_NOISE_2D_DIM * 4u;
    if (!s3d_create_image_3d(s, SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM,
            VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->sky_noise_3d_image, &s->sky_noise_3d_mem) ||
        !s3d_create_view(s, s->sky_noise_3d_image, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->sky_noise_3d_view) ||
        !s3d_create_image_2d(s, SKY_NOISE_2D_DIM, SKY_NOISE_2D_DIM, 1u, 1u, 0u,
            VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->sky_noise_2d_image, &s->sky_noise_2d_mem) ||
        !s3d_create_view(s, s->sky_noise_2d_image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->sky_noise_2d_view) ||
        !s3d_create_buffer(s, (VkDeviceSize)(n3_bytes + n2_bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            &s->sky_noise_stage_buf, &s->sky_noise_stage_mem, &s->sky_noise_stage_mapped)) {
        return false;
    }

    // Persistent 512x512x8 Mipmapped 2D PBR Texture Arrays (10 mips, CPU box-filtered)
    if (!s3d_create_image_2d(s, PBR_TEX_DIM, PBR_TEX_DIM, PBR_TEX_MIPS, PBR_TEX_LAYERS, 0u,
            VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->pbr_albedo_image, &s->pbr_albedo_mem) ||
        !s3d_create_view(s, s->pbr_albedo_image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS, &s->pbr_albedo_view) ||
        !s3d_create_image_2d(s, PBR_TEX_DIM, PBR_TEX_DIM, PBR_TEX_MIPS, PBR_TEX_LAYERS, 0u,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->pbr_ormh_image, &s->pbr_ormh_mem) ||
        !s3d_create_view(s, s->pbr_ormh_image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS, &s->pbr_ormh_view)) {
        return false;
    }
    return true;
}

static bool s3d_ensure_swapchain_pipeline(Scene3DVk *s, VkFormat color_fmt) {
    if (s->swapchain_pass != VK_NULL_HANDLE && s->tonemap_pipeline != VK_NULL_HANDLE &&
        s->color_format == color_fmt) return true;
    if (s->tonemap_pipeline != VK_NULL_HANDLE) {
        s->vk.DestroyPipeline(s->device, s->tonemap_pipeline, NULL);
        s->tonemap_pipeline = VK_NULL_HANDLE;
    }
    if (s->swapchain_pass != VK_NULL_HANDLE) {
        s->vk.DestroyRenderPass(s->device, s->swapchain_pass, NULL);
        s->swapchain_pass = VK_NULL_HANDLE;
    }

    const VkAttachmentDescription att = {
        .format = color_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    const VkAttachmentReference cref = { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1u, .pColorAttachments = &cref,
    };
    const VkSubpassDependency deps[2] = {
        {
            .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = 0u,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        },
        {
            .srcSubpass = 0u, .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        },
    };
    const VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1u, .pAttachments = &att,
        .subpassCount = 1u, .pSubpasses = &sub,
        .dependencyCount = 2u, .pDependencies = deps,
    };
    if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->swapchain_pass) != VK_SUCCESS) return false;

    if (!s3d_create_fullscreen_pipeline(s, s->swapchain_pass, s->tonemap_layout,
            k_scene3d_fullscreen_vert_spv, sizeof(k_scene3d_fullscreen_vert_spv),
            k_scene3d_tonemap_frag_spv, sizeof(k_scene3d_tonemap_frag_spv),
            false, false, 1u, &s->tonemap_pipeline)) {
        s->vk.DestroyRenderPass(s->device, s->swapchain_pass, NULL);
        s->swapchain_pass = VK_NULL_HANDLE;
        S3D_LOGW("tonemap pipeline creation failed");
        return false;
    }
    s->color_format = color_fmt;
    return true;
}

// --- Custom Mesh & Texture Synchronization ---

static void s3d_free_gpu_mesh(const Scene3DVk *s, GpuMesh *gm) {
    if (gm->ib_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gm->ib_mem, NULL);
    if (gm->ib != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gm->ib, NULL);
    if (gm->vb_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gm->vb_mem, NULL);
    if (gm->vb != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gm->vb, NULL);
    *gm = (GpuMesh){0};
}

static void s3d_free_gpu_tex(const Scene3DVk *s, GpuTex *gt) {
    const VkDescriptorSet keep_set = gt->set, keep_spare = gt->spare_set;
    if (gt->stage_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gt->stage_mem, NULL);
    if (gt->stage != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gt->stage, NULL);
    if (gt->view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, gt->view, NULL);
    if (gt->image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, gt->image, NULL);
    if (gt->mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gt->mem, NULL);
    *gt = (GpuTex){ .set = keep_set, .spare_set = keep_spare };
}

static void s3d_free_retired(const Scene3DVk *s, Retired *r) {
    for (uint32_t i = 0u; i < r->mesh_count; i++) s3d_free_gpu_mesh(s, &r->meshes[i]);
    for (uint32_t i = 0u; i < r->tex_count; i++) s3d_free_gpu_tex(s, &r->textures[i]);
    r->mesh_count = 0u;
    r->tex_count = 0u;
}

// Puts `item` away until the frame slot returns, by which time no frame reads it.
#define S3D_RETIRE(list, count, cap, item, free_now) \
    do { \
        if ((count) == (cap)) { \
            uint32_t grown = (cap) ? (cap) * 2u : 16u; \
            void *p = realloc((list), grown * sizeof(*(list))); \
            if (p) { (list) = p; (cap) = grown; } \
        } \
        if ((count) < (cap)) (list)[(count)++] = (item); \
        else free_now; \
    } while (0)

static void s3d_retire_gpu_mesh(Scene3DVk *s, uint32_t fi, GpuMesh *gm) {
    if (gm->vb != VK_NULL_HANDLE || gm->ib != VK_NULL_HANDLE) {
        Retired *r = &s->retired[fi];
        S3D_RETIRE(r->meshes, r->mesh_count, r->mesh_cap, *gm, s3d_free_gpu_mesh(s, gm));
    }
    *gm = (GpuMesh){0};
}

static void s3d_retire_gpu_tex(Scene3DVk *s, uint32_t fi, GpuTex *gt) {
    // The next upload writes the set that this one did not use.
    const VkDescriptorSet set = gt->spare_set, spare = gt->set;
    if (gt->image != VK_NULL_HANDLE) {
        Retired *r = &s->retired[fi];
        S3D_RETIRE(r->textures, r->tex_count, r->tex_cap, *gt, s3d_free_gpu_tex(s, gt));
    }
    *gt = (GpuTex){ .set = set, .spare_set = spare };
}

static uint32_t s3d_mip_side(uint32_t side, uint32_t mip) { return (side >> mip) ? side >> mip : 1u; }

static bool s3d_sync_tex_slot(Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi, uint32_t slot, uint32_t w, uint32_t h, const uint8_t *rgba, uint64_t gen) {
    GpuTex *gt = &s->textures[slot];
    if (gt->generation == gen && gt->image != VK_NULL_HANDLE) return true;
    s3d_retire_gpu_tex(s, fi, gt);

    VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * 4u;
    void *mapped = NULL;
    if (!s3d_create_buffer(s, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &gt->stage, &gt->stage_mem, &mapped)) return false;
    memcpy(mapped, rgba, (size_t)bytes);
    s->vk.UnmapMemory(s->device, gt->stage_mem);

    // Large pictures shimmer from afar without smaller copies of themselves. Small ones, such as the sheet of
    // sprites, have pictures side by side that would run into each other.
    uint32_t mips = 1u;
    if (w >= 256u && h >= 256u) while (((w > h ? w : h) >> mips) != 0u) mips++;
    if (!s3d_create_image_2d(s, w, h, mips, 1u, 0u, VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &gt->image, &gt->mem) ||
        !s3d_create_view(s, gt->image, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_SRGB,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, mips, 0u, 1u, &gt->view)) {
        s3d_free_gpu_tex(s, gt); return false;
    }

    const VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = gt->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, mips, 0u, 1u },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &to_dst);

    const VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { w, h, 1u },
    };
    s->vk.CmdCopyBufferToImage(cmd, gt->stage, gt->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    // Each level is drawn from the one before it, which then waits to be read.
    for (uint32_t m = 0u; m < mips; m++) {
        const bool last = m + 1u == mips;
        const VkImageMemoryBarrier written = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = last ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = last ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = gt->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, 0u, 1u },
        };
        s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
            last ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
            0u, 0u, NULL, 0u, NULL, 1u, &written);
        if (last) break;
        const VkImageBlit blit = {
            .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u },
            .srcOffsets = { { 0, 0, 0 }, { (int32_t)s3d_mip_side(w, m), (int32_t)s3d_mip_side(h, m), 1 } },
            .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m + 1u, 0u, 1u },
            .dstOffsets = { { 0, 0, 0 }, { (int32_t)s3d_mip_side(w, m + 1u), (int32_t)s3d_mip_side(h, m + 1u), 1 } },
        };
        s->vk.CmdBlitImage(cmd, gt->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            gt->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &blit, VK_FILTER_LINEAR);
    }
    if (mips > 1u) {
        const VkImageMemoryBarrier to_read = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = gt->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, mips - 1u, 0u, 1u },
        };
        s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0u, 0u, NULL, 0u, NULL, 1u, &to_read);
    }

    // The copy that the GPU reads from goes as soon as this frame is over: a large picture takes 16 MB.
    GpuTex copied = { .stage = gt->stage, .stage_mem = gt->stage_mem };
    Retired *r = &s->retired[fi];
    gt->stage = VK_NULL_HANDLE;
    gt->stage_mem = VK_NULL_HANDLE;
    // Without room on the list it stays with the picture and goes when that does.
    S3D_RETIRE(r->textures, r->tex_count, r->tex_cap, copied, (gt->stage = copied.stage, gt->stage_mem = copied.stage_mem));

    const VkDescriptorImageInfo dii = {
        .sampler = mips > 1u ? s->pbr_sampler : s->linear_sampler, .imageView = gt->view,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet wr = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = gt->set, .dstBinding = 0u, .descriptorCount = 1u,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii,
    };
    s->vk.UpdateDescriptorSets(s->device, 1u, &wr, 0u, NULL);
    gt->width = w; gt->height = h; gt->generation = gen;
    return true;
}

static void s3d_free_pbr_stage_frame(Scene3DVk *s, uint32_t fi) {
    for (uint32_t k = 0u; k < PBR_STAGE_COUNT; k++) {
        if (s->pbr_stage_buf[fi][k] != VK_NULL_HANDLE) {
            s->vk.DestroyBuffer(s->device, s->pbr_stage_buf[fi][k], NULL);
            s->pbr_stage_buf[fi][k] = VK_NULL_HANDLE;
        }
        if (s->pbr_stage_mem[fi][k] != VK_NULL_HANDLE) {
            s->vk.FreeMemory(s->device, s->pbr_stage_mem[fi][k], NULL);
            s->pbr_stage_mem[fi][k] = VK_NULL_HANDLE;
        }
    }
}

static void s3d_record_pbr_layer_copy(
    const Scene3DVk *s, VkCommandBuffer cmd, VkBuffer stage_buf,
    VkImage dst_img, uint32_t layer) {
    VkBufferImageCopy regions[PBR_TEX_MIPS];
    memset(regions, 0, sizeof(regions));
    for (uint32_t m = 0u; m < PBR_TEX_MIPS; m++) {
        uint32_t dim = PBR_TEX_DIM >> m;
        if (dim == 0u) dim = 1u;
        regions[m].bufferOffset = (VkDeviceSize)pbr_mip_texels(m) * 4u;
        regions[m].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[m].imageSubresource.mipLevel = m;
        regions[m].imageSubresource.baseArrayLayer = layer;
        regions[m].imageSubresource.layerCount = 1u;
        regions[m].imageExtent.width = dim;
        regions[m].imageExtent.height = dim;
        regions[m].imageExtent.depth = 1u;
    }
    s->vk.CmdCopyBufferToImage(cmd, stage_buf, dst_img,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, PBR_TEX_MIPS, regions);
}

static void s3d_sync_pbr_arrays(Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi) {
    // Frame fi's previous submission has completed before recording cmd -> safe to retire transient staging buffers.
    s3d_free_pbr_stage_frame(s, fi);

    bool need_sync = !s->pbr_arrays_inited;
    for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END; t++) {
        if (g_cpu_tex[t].generation != s->pbr_gen[t - PBR_SLOT_BASE] && !s3d_chain_pending(&g_cpu_tex[t])) {
            need_sync = true;
            break;
        }
    }
    if (!need_sync) return;

    const VkDeviceSize chain_bytes = (VkDeviceSize)pbr_mip_texels(PBR_TEX_MIPS) * 4u;

    if (!s->pbr_arrays_inited) {
        const VkImageMemoryBarrier to_dst[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = s->pbr_albedo_image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = s->pbr_ormh_image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS },
            },
        };
        s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0u, 0u, NULL, 0u, NULL, 2u, to_dst);

        void *alb_def = NULL, *ormh_def = NULL;
        bool def_ok = s3d_create_buffer(s, chain_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          &s->pbr_stage_buf[fi][PBR_STAGE_ALBEDO_INIT], &s->pbr_stage_mem[fi][PBR_STAGE_ALBEDO_INIT], &alb_def)
                   && s3d_create_buffer(s, chain_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          &s->pbr_stage_buf[fi][PBR_STAGE_ORMH_INIT], &s->pbr_stage_mem[fi][PBR_STAGE_ORMH_INIT], &ormh_def);
        if (def_ok) {
            memset(alb_def, 255, (size_t)chain_bytes);
            uint8_t *op = (uint8_t *)ormh_def;
            size_t total_px = (size_t)(chain_bytes / 4u);
            for (size_t i = 0u; i < total_px; i++) {
                op[i * 4u + 0u] = 128u;
                op[i * 4u + 1u] = 178u;
                op[i * 4u + 2u] = 255u;
                op[i * 4u + 3u] = 128u;
            }
            s->vk.UnmapMemory(s->device, s->pbr_stage_mem[fi][PBR_STAGE_ALBEDO_INIT]);
            s->vk.UnmapMemory(s->device, s->pbr_stage_mem[fi][PBR_STAGE_ORMH_INIT]);

            for (uint32_t layer = 0u; layer < PBR_TEX_LAYERS; layer++) {
                uint32_t t_alb = PBR_SLOT_BASE + layer * 2u;
                uint32_t t_orm = t_alb + 1u;
                if (g_cpu_tex[t_alb].chain == NULL) {
                    s3d_record_pbr_layer_copy(s, cmd, s->pbr_stage_buf[fi][PBR_STAGE_ALBEDO_INIT], s->pbr_albedo_image, layer);
                }
                if (g_cpu_tex[t_orm].chain == NULL) {
                    s3d_record_pbr_layer_copy(s, cmd, s->pbr_stage_buf[fi][PBR_STAGE_ORMH_INIT], s->pbr_ormh_image, layer);
                }
            }
        }

        for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END; t++) {
            uint32_t idx = t - PBR_SLOT_BASE;
            uint32_t layer = idx / 2u;
            bool is_ormh = (idx & 1u) != 0u;
            if (g_cpu_tex[t].chain != NULL) {
                void *mapped = NULL;
                if (s3d_create_buffer(s, chain_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &s->pbr_stage_buf[fi][idx], &s->pbr_stage_mem[fi][idx], &mapped)) {
                    memcpy(mapped, g_cpu_tex[t].chain, (size_t)chain_bytes);
                    s->vk.UnmapMemory(s->device, s->pbr_stage_mem[fi][idx]);
                    s3d_record_pbr_layer_copy(s, cmd, s->pbr_stage_buf[fi][idx],
                        is_ormh ? s->pbr_ormh_image : s->pbr_albedo_image, layer);
                    if (is_ormh) s->pbr_ormh_mask |= (1u << layer);
                    else s->pbr_albedo_mask |= (1u << layer);
                    s->pbr_gen[idx] = g_cpu_tex[t].generation;
                }
            } else {
                s->pbr_gen[idx] = g_cpu_tex[t].generation;
            }
        }

        const VkImageMemoryBarrier to_read[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = s->pbr_albedo_image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS },
            },
            {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = s->pbr_ormh_image,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, 0u, PBR_TEX_LAYERS },
            },
        };
        s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0u, 0u, NULL, 0u, NULL, 2u, to_read);
        s->pbr_arrays_inited = true;
    } else {
        for (uint32_t t = PBR_SLOT_BASE; t < PBR_SLOT_END; t++) {
            uint32_t idx = t - PBR_SLOT_BASE;
            if (g_cpu_tex[t].generation == s->pbr_gen[idx] || s3d_chain_pending(&g_cpu_tex[t])) continue;
            uint32_t layer = idx / 2u;
            bool is_ormh = (idx & 1u) != 0u;
            if (g_cpu_tex[t].chain != NULL) {
                VkImage target_img = is_ormh ? s->pbr_ormh_image : s->pbr_albedo_image;
                void *mapped = NULL;
                if (s3d_create_buffer(s, chain_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &s->pbr_stage_buf[fi][idx], &s->pbr_stage_mem[fi][idx], &mapped)) {
                    memcpy(mapped, g_cpu_tex[t].chain, (size_t)chain_bytes);
                    s->vk.UnmapMemory(s->device, s->pbr_stage_mem[fi][idx]);

                    const VkImageMemoryBarrier to_dst = {
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .srcAccessMask = VK_ACCESS_SHADER_READ_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = target_img,
                        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, layer, 1u },
                    };
                    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0u, 0u, NULL, 0u, NULL, 1u, &to_dst);

                    s3d_record_pbr_layer_copy(s, cmd, s->pbr_stage_buf[fi][idx], target_img, layer);

                    const VkImageMemoryBarrier to_read = {
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = target_img,
                        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, PBR_TEX_MIPS, layer, 1u },
                    };
                    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        0u, 0u, NULL, 0u, NULL, 1u, &to_read);

                    if (is_ormh) s->pbr_ormh_mask |= (1u << layer);
                    else s->pbr_albedo_mask |= (1u << layer);
                    s->pbr_gen[idx] = g_cpu_tex[t].generation;
                }
            } else {
                s->pbr_gen[idx] = g_cpu_tex[t].generation;
            }
        }
    }

    s->pbr_layer_mask = s->pbr_albedo_mask | s->pbr_ormh_mask;
}

static void s3d_sync_resources(Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi) {
    static const uint8_t k_white[4] = { 255u, 255u, 255u, 255u };
    s3d_free_retired(s, &s->retired[fi]);
    (void)s3d_sync_tex_slot(s, cmd, fi, 0u, 1u, 1u, k_white, 1u);

    for (uint32_t t = 1u; t < PBR_SLOT_BASE; t++) {
        if (g_cpu_tex[t].rgba && g_cpu_tex[t].generation != s->textures[t].generation) {
            (void)s3d_sync_tex_slot(s, cmd, fi, t, g_cpu_tex[t].width, g_cpu_tex[t].height,
                g_cpu_tex[t].rgba, g_cpu_tex[t].generation);
        }
    }
    s3d_sync_pbr_arrays(s, cmd, fi);

    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        CpuMeshSlot *cm = &g_cpu_meshes[m];
        GpuMesh *gm = &s->custom_meshes[m];
        if (cm->generation == gm->generation) continue;
        s3d_retire_gpu_mesh(s, fi, gm);
        if (!cm->verts || !cm->indices || cm->icount == 0u) continue;
        void *vm = NULL, *im = NULL;
        bool ok = s3d_create_buffer(s, (VkDeviceSize)cm->vcount * sizeof(Scene3DVertex),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &gm->vb, &gm->vb_mem, &vm)
               && s3d_create_buffer(s, (VkDeviceSize)cm->icount * sizeof(uint16_t),
                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &gm->ib, &gm->ib_mem, &im);
        if (ok) {
            memcpy(vm, cm->verts, (size_t)cm->vcount * sizeof(Scene3DVertex));
            memcpy(im, cm->indices, (size_t)cm->icount * sizeof(uint16_t));
            s->vk.UnmapMemory(s->device, gm->vb_mem);
            s->vk.UnmapMemory(s->device, gm->ib_mem);
            gm->index_count = cm->icount;
            gm->generation = cm->generation;
        } else {
            s3d_free_gpu_mesh(s, gm);
        }
    }
}

static bool s3d_ensure_water_targets(Scene3DVk *s, VkCommandBuffer cmd);

static void s3d_free_water_tex(const Scene3DVk *s, GpuWaterTex *t) {
    if (t->stage_mapped) s->vk.UnmapMemory(s->device, t->stage_mem);
    if (t->stage_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, t->stage_mem, NULL);
    if (t->stage != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, t->stage, NULL);
    if (t->view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, t->view, NULL);
    if (t->image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, t->image, NULL);
    if (t->mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, t->mem, NULL);
    *t = (GpuWaterTex){0};
}

// Brings frame `fi`'s copy of one water texture up to date.
static bool s3d_sync_water_tex(Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi, uint32_t kind) {
    const CpuWaterTex *c = &g_cpu_water_tex[kind];
    GpuWaterTex *t = &s->water_tex[fi][kind];
    if (!c->half_rgba) return false;
    if (t->generation == c->generation) return true;
    const VkDeviceSize bytes = (VkDeviceSize)s3d_water_tex_texels(c->width, c->height, c->mips) * 8u;
    if (t->width != c->width || t->height != c->height || t->mips != c->mips) {
        s3d_free_water_tex(s, t);
        if (!s3d_create_buffer(s, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &t->stage, &t->stage_mem, &t->stage_mapped) ||
            !s3d_create_image_2d(s, c->width, c->height, c->mips, 1u, 0u, HDR_COLOR_FORMAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, &t->image, &t->mem) ||
            !s3d_create_view(s, t->image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
                VK_IMAGE_ASPECT_COLOR_BIT, 0u, c->mips, 0u, 1u, &t->view)) {
            s3d_free_water_tex(s, t); return false;
        }
        t->width = c->width; t->height = c->height; t->mips = c->mips;
        const VkDescriptorImageInfo info = {
            kind == SCENE3D_WATER_DETAIL ? s->pbr_sampler : s->linear_clamp_sampler,
            t->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkWriteDescriptorSet wr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->water_sets[fi], .dstBinding = 1u + kind, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &info,
        };
        s->vk.UpdateDescriptorSets(s->device, 1u, &wr, 0u, NULL);
    }
    memcpy(t->stage_mapped, c->half_rgba, (size_t)bytes);

    VkImageMemoryBarrier bar = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = t->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, t->mips, 0u, 1u },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &bar);
    VkBufferImageCopy regions[16];
    uint32_t count = t->mips < 16u ? t->mips : 16u;
    for (uint32_t m = 0u; m < count; m++) {
        regions[m] = (VkBufferImageCopy){
            .bufferOffset = (VkDeviceSize)s3d_water_tex_texels(t->width, t->height, m) * 8u,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u },
            .imageExtent = { t->width >> m, t->height >> m, 1u },
        };
    }
    s->vk.CmdCopyBufferToImage(cmd, t->stage, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions);
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &bar);
    t->generation = c->generation;
    return true;
}

// Returns true when everything the water pipelines read is in place.
static bool s3d_sync_water(Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi) {
    if (!g_water_on) return false;
    for (uint32_t k = 0u; k < SCENE3D_WATER_TEXTURES; k++) {
        if (!s3d_sync_water_tex(s, cmd, fi, k)) return false;
    }
    if (!s3d_ensure_water_targets(s, cmd)) return false;
    if (!s->water_targets_bound[fi]) {
        const VkDescriptorImageInfo infos[2] = {
            { s->linear_clamp_sampler, s->scene_copy_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { s->linear_clamp_sampler, s->mirror_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        };
        VkWriteDescriptorSet wrs[2];
        for (uint32_t i = 0u; i < 2u; i++) {
            wrs[i] = (VkWriteDescriptorSet){
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->water_sets[fi], .dstBinding = i == 0u ? WATER_BIND_SCENE : WATER_BIND_MIRROR,
                .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &infos[i],
            };
        }
        s->vk.UpdateDescriptorSets(s->device, 2u, wrs, 0u, NULL);
        s->water_targets_bound[fi] = true;
    }
    memcpy(s->water_ubo_mapped[fi], g_water_params, sizeof(g_water_params));
    return true;
}

static void s3d_write_frame_set(
    const Scene3DVk *s, VkDescriptorSet set, VkBuffer ubo_buf, VkImageView cube_view) {
    const VkDescriptorBufferInfo dbi = { ubo_buf, 0u, sizeof(FrameUbo) };
    const VkDescriptorImageInfo sh_info = {
        s->shadow_sampler, s->shadow_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo pt_info = {
        s->shadow_sampler, s->point_shadow_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo cube_info = {
        s->cube_sampler, cube_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo pbr_alb_info = {
        s->pbr_sampler, s->pbr_albedo_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo pbr_ormh_info = {
        s->pbr_sampler, s->pbr_ormh_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo sky3d_info = {
        s->linear_sampler, s->sky_noise_3d_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo sky2d_info = {
        s->linear_sampler, s->sky_noise_2d_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkWriteDescriptorSet wrs[8] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 1u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &sh_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 2u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pt_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 3u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &cube_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 4u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pbr_alb_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 5u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pbr_ormh_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 6u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &sky3d_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = 7u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &sky2d_info,
        },
    };
    s->vk.UpdateDescriptorSets(s->device, 8u, wrs, 0u, NULL);
}

// --- Lifecycle: Create / Swapchain / Destroy ---

Scene3DVk *scene3d_vk_create(
    VkPhysicalDevice phys_device, VkDevice device,
    const VkPhysicalDeviceMemoryProperties *mem_props, const Scene3DVkFns *fns, PipelineCacheVk *cache) {
    Scene3DVk *s = calloc(1u, sizeof(*s));
    if (!s) return NULL;
    s->phys_device = phys_device; s->device = device; s->mem_props = *mem_props; s->vk = *fns;
    s->pipeline_cache = cache;
    s->cache = pipeline_cache_handle(cache);
    s->depth_format = s3d_pick_depth_format(s);

    // Samplers
    const VkSamplerCreateInfo lsci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
    };
    const VkSamplerCreateInfo lcsci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    const VkSamplerCreateInfo csci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .minLod = 0.0f, .maxLod = (float)(ENV_CUBE_MIPS - 1u),
    };
    const VkSamplerCreateInfo ssci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    // Note: VkDevice is created without VkPhysicalDeviceFeatures::samplerAnisotropy in vulkan_android.c,
    // so anisotropyEnable must remain VK_FALSE for strict Vulkan 1.1 validation compliance.
    const VkSamplerCreateInfo psci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0f,
        .minLod = 0.0f, .maxLod = 10.0f,
    };
    if (s->vk.CreateSampler(device, &lsci, NULL, &s->linear_sampler) != VK_SUCCESS ||
        s->vk.CreateSampler(device, &lcsci, NULL, &s->linear_clamp_sampler) != VK_SUCCESS ||
        s->vk.CreateSampler(device, &csci, NULL, &s->cube_sampler) != VK_SUCCESS ||
        s->vk.CreateSampler(device, &ssci, NULL, &s->shadow_sampler) != VK_SUCCESS ||
        s->vk.CreateSampler(device, &psci, NULL, &s->pbr_sampler) != VK_SUCCESS) {
        scene3d_vk_destroy(s); return NULL;
    }

    // Descriptor Set Layouts
    {
        const VkDescriptorSetLayoutBinding fbinds[8] = {
            { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        const VkDescriptorSetLayoutCreateInfo flci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 8u, .pBindings = fbinds,
        };
        const VkDescriptorSetLayoutBinding tbind = {
            0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
        };
        const VkDescriptorSetLayoutCreateInfo tlci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1u, .pBindings = &tbind,
        };
        const VkDescriptorSetLayoutBinding gbinds[3] = {
            { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        const VkDescriptorSetLayoutCreateInfo glci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 3u, .pBindings = gbinds,
        };
        const VkDescriptorSetLayoutBinding p3binds[4] = {
            { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        const VkDescriptorSetLayoutCreateInfo p3lci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 4u, .pBindings = p3binds,
        };
        const VkDescriptorSetLayoutBinding tmbinds[8] = {
            { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        const VkDescriptorSetLayoutCreateInfo tmlci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 8u, .pBindings = tmbinds,
        };
        const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        const VkDescriptorSetLayoutBinding wbinds[1u + SCENE3D_WATER_TEXTURES + 2u] = {
            { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, both, NULL },
            { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, both, NULL },
            { 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, both, NULL },
            { 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, both, NULL },
            { 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, both, NULL },
            { 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, both, NULL },
            { WATER_BIND_SCENE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { WATER_BIND_MIRROR, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        const VkDescriptorSetLayoutCreateInfo wlci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1u + SCENE3D_WATER_TEXTURES + 2u, .pBindings = wbinds,
        };
        if (s->vk.CreateDescriptorSetLayout(device, &wlci, NULL, &s->water_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &flci, NULL, &s->frame_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &tlci, NULL, &s->tex_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &tlci, NULL, &s->single_tex_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &glci, NULL, &s->gtao_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &p3lci, NULL, &s->post3_set_layout) != VK_SUCCESS ||
            s->vk.CreateDescriptorSetLayout(device, &tmlci, NULL, &s->tonemap_set_layout) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
    }

    // Pipeline Layouts
    {
        const VkPushConstantRange sh_pcr = { VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(ShadowPc) };
        const VkPipelineLayoutCreateInfo sh_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &sh_pcr,
        };
        const VkDescriptorSetLayout scene_ls[2] = { s->frame_set_layout, s->tex_set_layout };
        const VkPipelineLayoutCreateInfo scene_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 2u, .pSetLayouts = scene_ls,
        };
        // Sets 0 and 1 match `scene_lci`, so both layouts share them within a pass.
        const VkDescriptorSetLayout water_ls[3] = { s->frame_set_layout, s->tex_set_layout, s->water_set_layout };
        const VkPipelineLayoutCreateInfo water_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 3u, .pSetLayouts = water_ls,
        };
        const VkPushConstantRange frag16_pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0u, 16u };
        const VkPipelineLayoutCreateInfo pref_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &s->single_tex_set_layout,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &frag16_pcr,
        };
        const VkPipelineLayoutCreateInfo gtao_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &s->gtao_set_layout,
        };
        const VkPipelineLayoutCreateInfo post3_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &s->post3_set_layout,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &frag16_pcr,
        };
        const VkPipelineLayoutCreateInfo tm_lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1u, .pSetLayouts = &s->tonemap_set_layout,
            .pushConstantRangeCount = 1u, .pPushConstantRanges = &frag16_pcr,
        };
        if (s->vk.CreatePipelineLayout(device, &sh_lci, NULL, &s->shadow_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &scene_lci, NULL, &s->pipeline_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &water_lci, NULL, &s->water_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &pref_lci, NULL, &s->prefilter_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &gtao_lci, NULL, &s->gtao_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &post3_lci, NULL, &s->post3_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &pref_lci, NULL, &s->post_single_layout) != VK_SUCCESS ||
            s->vk.CreatePipelineLayout(device, &tm_lci, NULL, &s->tonemap_layout) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
    }

    // Descriptor Pool (allocated once)
    {
        const VkDescriptorPoolSize psizes[2] = {
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 48u },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 320u },
        };
        const VkDescriptorPoolCreateInfo dpci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 128u,
            .poolSizeCount = 2u, .pPoolSizes = psizes,
        };
        if (s->vk.CreateDescriptorPool(device, &dpci, NULL, &s->desc_pool) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
    }

    // Fixed render passes and offscreen targets
    if (!s3d_init_fixed_passes(s) || !s3d_init_fixed_targets(s)) {
        S3D_LOGW("scene3d fixed pass/target init failed");
        scene3d_vk_destroy(s); return NULL;
    }

    // Per-frame UBOs, instance buffers, and descriptor sets
    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        void *um = NULL, *im = NULL, *cim = NULL;
        if (!s3d_create_buffer(s, sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                &s->ubo_buf[i], &s->ubo_mem[i], &um) ||
            !s3d_create_buffer(s, (VkDeviceSize)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->inst_vb[i], &s->inst_mem[i], &im) ||
            !s3d_create_buffer(s, (VkDeviceSize)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->cube_inst_vb[i], &s->cube_inst_mem[i], &cim)) {
            scene3d_vk_destroy(s); return NULL;
        }
        s->ubo_mapped[i] = (FrameUbo *)um;
        s->inst_mapped[i] = (Scene3DInstance *)im;
        s->cube_inst_mapped[i] = (Scene3DInstance *)cim;

        const VkDescriptorSetAllocateInfo fai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->frame_set_layout,
        };
        const VkDescriptorSetAllocateInfo gai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->gtao_set_layout,
        };
        const VkDescriptorSetAllocateInfo p3ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->post3_set_layout,
        };
        const VkDescriptorSetAllocateInfo tmai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->tonemap_set_layout,
        };
        if (s->vk.AllocateDescriptorSets(device, &fai, &s->frame_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &gai, &s->gtao_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &p3ai, &s->ssr_ssgi_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &p3ai, &s->ssgi_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &p3ai, &s->ssr_blur_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &p3ai, &s->ssgi_blur_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &p3ai, &s->ssgi_blur_h_sets[i]) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &tmai, &s->tonemap_sets[i]) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
        s3d_write_frame_set(s, s->frame_sets[i], s->ubo_buf[i], s->env_cube_view);

        // Bind UBO on gtao_sets[i], Pass 5B sets, and tonemap_sets[i] (image bindings updated on swapchain)
        const VkDescriptorBufferInfo dbi = { s->ubo_buf[i], 0u, sizeof(FrameUbo) };
        const VkWriteDescriptorSet ubo_wrs[7] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->gtao_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_ssgi_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_blur_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_h_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
        };
        s->vk.UpdateDescriptorSets(device, 7u, ubo_wrs, 0u, NULL);

        void *wum = NULL;
        const VkDescriptorSetAllocateInfo wai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->water_set_layout,
        };
        if (!s3d_create_buffer(s, sizeof(g_water_params), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                &s->water_ubo_buf[i], &s->water_ubo_mem[i], &wum) ||
            s->vk.AllocateDescriptorSets(device, &wai, &s->water_sets[i]) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
        s->water_ubo_mapped[i] = (float *)wum;
        const VkDescriptorBufferInfo wbi = { s->water_ubo_buf[i], 0u, sizeof(g_water_params) };
        const VkWriteDescriptorSet wwr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->water_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &wbi,
        };
        s->vk.UpdateDescriptorSets(device, 1u, &wwr, 0u, NULL);

        void *mum = NULL, *mim = NULL;
        if (!s3d_create_buffer(s, sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                &s->mirror_ubo_buf[i], &s->mirror_ubo_mem[i], &mum) ||
            !s3d_create_buffer(s, (VkDeviceSize)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->mirror_inst_vb[i], &s->mirror_inst_mem[i], &mim) ||
            s->vk.AllocateDescriptorSets(device, &fai, &s->mirror_frame_sets[i]) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
        s->mirror_ubo_mapped[i] = (FrameUbo *)mum;
        s->mirror_inst_mapped[i] = (Scene3DInstance *)mim;
        s3d_write_frame_set(s, s->mirror_frame_sets[i], s->mirror_ubo_buf[i], s->env_cube_view);

        // 6 dedicated UBOs + frame sets for Pass 3 cubemap faces
        for (uint32_t f = 0u; f < 6u; f++) {
            void *cum = NULL;
            if (!s3d_create_buffer(s, sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    &s->cube_ubo_buf[i][f], &s->cube_ubo_mem[i][f], &cum) ||
                s->vk.AllocateDescriptorSets(device, &fai, &s->cube_frame_sets[i][f]) != VK_SUCCESS) {
                scene3d_vk_destroy(s); return NULL;
            }
            s->cube_ubo_mapped[i][f] = (FrameUbo *)cum;
            s3d_write_frame_set(s, s->cube_frame_sets[i][f], s->cube_ubo_buf[i][f], s->dummy_cube_view);
        }
    }

    // Texture descriptor sets (slots 0..15; slots 16..31 live in the 512x512x8 PBR 2D arrays)
    for (uint32_t t = 0u; t < PBR_SLOT_BASE; t++) {
        const VkDescriptorSetAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->tex_set_layout,
        };
        if (s->vk.AllocateDescriptorSets(device, &ai, &s->textures[t].set) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &ai, &s->textures[t].spare_set) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
    }

    // Single-texture post/IBL descriptor sets
    {
        const VkDescriptorSetAllocateInfo sai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->single_tex_set_layout,
        };
        if (s->vk.AllocateDescriptorSets(device, &sai, &s->prefilter_set) != VK_SUCCESS ||
            s->vk.AllocateDescriptorSets(device, &sai, &s->gtao_blur_set) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
        for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
            if (s->vk.AllocateDescriptorSets(device, &sai, &s->bloom_down_sets[m]) != VK_SUCCESS) {
                scene3d_vk_destroy(s); return NULL;
            }
        }
        for (uint32_t m = 0u; m < BLOOM_MIPS - 1u; m++) {
            if (s->vk.AllocateDescriptorSets(device, &sai, &s->bloom_up_sets[m]) != VK_SUCCESS) {
                scene3d_vk_destroy(s); return NULL;
            }
        }
        // Bind env_cube_mip0_view on prefilter_set (reads ONLY mip 0 while writing mips 1..4)
        const VkDescriptorImageInfo pref_info = {
            s->cube_sampler, s->env_cube_mip0_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
        const VkWriteDescriptorSet pwr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->prefilter_set, .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &pref_info,
        };
        s->vk.UpdateDescriptorSets(device, 1u, &pwr, 0u, NULL);
    }

    // Built-in Box, Sphere, Capsule meshes
    MeshBuilder mb = {0};
    bool ok = mb_add_box(&mb, &s->builtin[SCENE3D_SHAPE_BOX])
           && mb_add_sphere(&mb, &s->builtin[SCENE3D_SHAPE_SPHERE])
           && mb_add_capsule(&mb, &s->builtin[SCENE3D_SHAPE_CAPSULE]);
    void *vb_map = NULL, *ib_map = NULL;
    if (ok) {
        ok = s3d_create_buffer(s, (VkDeviceSize)mb.v_len * sizeof(Scene3DVertex),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->builtin_vb, &s->builtin_vb_mem, &vb_map)
          && s3d_create_buffer(s, (VkDeviceSize)mb.i_len * sizeof(uint16_t),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &s->builtin_ib, &s->builtin_ib_mem, &ib_map);
    }
    if (ok) {
        memcpy(vb_map, mb.verts, (size_t)mb.v_len * sizeof(Scene3DVertex));
        memcpy(ib_map, mb.inds, (size_t)mb.i_len * sizeof(uint16_t));
        s->vk.UnmapMemory(device, s->builtin_vb_mem);
        s->vk.UnmapMemory(device, s->builtin_ib_mem);
    }
    free(mb.verts); free(mb.inds);
    if (!ok) { scene3d_vk_destroy(s); return NULL; }
    return s;
}

static void s3d_free_target(const Scene3DVk *s, VkImage *image, VkDeviceMemory *mem, VkImageView *view) {
    if (*view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, *view, NULL);
    if (*image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, *image, NULL);
    if (*mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, *mem, NULL);
    *view = VK_NULL_HANDLE; *image = VK_NULL_HANDLE; *mem = VK_NULL_HANDLE;
}

static void s3d_free_water_targets(Scene3DVk *s) {
    if (s->scene_copy_fb != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->scene_copy_fb, NULL);
    if (s->mirror_fb != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->mirror_fb, NULL);
    s->scene_copy_fb = VK_NULL_HANDLE;
    s->mirror_fb = VK_NULL_HANDLE;
    s3d_free_target(s, &s->scene_copy_image, &s->scene_copy_mem, &s->scene_copy_view);
    s3d_free_target(s, &s->mirror_image, &s->mirror_mem, &s->mirror_view);
    s3d_free_target(s, &s->mirror_nr_image, &s->mirror_nr_mem, &s->mirror_nr_view);
    s3d_free_target(s, &s->mirror_depth_image, &s->mirror_depth_mem, &s->mirror_depth_view);
    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) s->water_targets_bound[i] = false;
}

static bool s3d_create_target(
    const Scene3DVk *s, VkExtent2D ext, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect,
    VkImage *image, VkDeviceMemory *mem, VkImageView *view) {
    return s3d_create_image_2d(s, ext.width, ext.height, 1u, 1u, 0u, format, usage, image, mem) &&
        s3d_create_view(s, *image, VK_IMAGE_VIEW_TYPE_2D, format, aspect, 0u, 1u, 0u, 1u, view);
}

static bool s3d_ensure_water_targets(Scene3DVk *s, VkCommandBuffer cmd) {
    if (s->mirror_fb != VK_NULL_HANDLE) return true;
    const VkImageUsageFlags color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    s->mirror_extent = s->ao_extent;
    if (!s3d_create_target(s, s->extent, HDR_COLOR_FORMAT, color | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &s->scene_copy_image, &s->scene_copy_mem, &s->scene_copy_view) ||
        !s3d_create_target(s, s->mirror_extent, HDR_COLOR_FORMAT, color | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &s->mirror_image, &s->mirror_mem, &s->mirror_view) ||
        !s3d_create_target(s, s->mirror_extent, HDR_COLOR_FORMAT, color | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT, &s->mirror_nr_image, &s->mirror_nr_mem, &s->mirror_nr_view) ||
        !s3d_create_target(s, s->mirror_extent, s->depth_format,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT, &s->mirror_depth_image, &s->mirror_depth_mem, &s->mirror_depth_view)) {
        s3d_free_water_targets(s); return false;
    }
    const VkFramebufferCreateInfo copy_ci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = s->post_write_pass, .attachmentCount = 1u, .pAttachments = &s->scene_copy_view,
        .width = s->extent.width, .height = s->extent.height, .layers = 1u,
    };
    const VkImageView atts[3] = { s->mirror_view, s->mirror_nr_view, s->mirror_depth_view };
    const VkFramebufferCreateInfo mirror_ci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = s->cube_capture_pass, .attachmentCount = 3u, .pAttachments = atts,
        .width = s->mirror_extent.width, .height = s->mirror_extent.height, .layers = 1u,
    };
    if (s->vk.CreateFramebuffer(s->device, &copy_ci, NULL, &s->scene_copy_fb) != VK_SUCCESS ||
        s->vk.CreateFramebuffer(s->device, &mirror_ci, NULL, &s->mirror_fb) != VK_SUCCESS) {
        s3d_free_water_targets(s); return false;
    }
    // The water set names both images even in a frame that writes neither.
    VkImageMemoryBarrier bars[2];
    for (uint32_t i = 0u; i < 2u; i++) {
        bars[i] = (VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = i == 0u ? s->scene_copy_image : s->mirror_image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        };
    }
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 2u, bars);
    return true;
}

void scene3d_vk_destroy_swapchain(Scene3DVk *s) {
    if (!s) return;
    if (s->framebuffers) {
        for (uint32_t i = 0u; i < s->fb_count; i++) {
            if (s->framebuffers[i] != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->framebuffers[i], NULL);
        }
        free(s->framebuffers); s->framebuffers = NULL; s->fb_count = 0u;
    }
    for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
        if (s->bloom_fb[m] != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->bloom_fb[m], NULL); s->bloom_fb[m] = VK_NULL_HANDLE; }
        if (s->bloom_view[m] != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->bloom_view[m], NULL); s->bloom_view[m] = VK_NULL_HANDLE; }
        if (s->bloom_image[m] != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->bloom_image[m], NULL); s->bloom_image[m] = VK_NULL_HANDLE; }
        if (s->bloom_mem[m] != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->bloom_mem[m], NULL); s->bloom_mem[m] = VK_NULL_HANDLE; }
    }
    if (s->ssgi_blur_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->ssgi_blur_fb, NULL); s->ssgi_blur_fb = VK_NULL_HANDLE; }
    if (s->ssgi_blur_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->ssgi_blur_view, NULL); s->ssgi_blur_view = VK_NULL_HANDLE; }
    if (s->ssgi_blur_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->ssgi_blur_image, NULL); s->ssgi_blur_image = VK_NULL_HANDLE; }
    if (s->ssgi_blur_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->ssgi_blur_mem, NULL); s->ssgi_blur_mem = VK_NULL_HANDLE; }

    if (s->ssgi_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->ssgi_fb, NULL); s->ssgi_fb = VK_NULL_HANDLE; }
    if (s->ssgi_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->ssgi_view, NULL); s->ssgi_view = VK_NULL_HANDLE; }
    if (s->ssgi_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->ssgi_image, NULL); s->ssgi_image = VK_NULL_HANDLE; }
    if (s->ssgi_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->ssgi_mem, NULL); s->ssgi_mem = VK_NULL_HANDLE; }

    if (s->ssr_blur_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->ssr_blur_fb, NULL); s->ssr_blur_fb = VK_NULL_HANDLE; }
    if (s->ssr_blur_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->ssr_blur_view, NULL); s->ssr_blur_view = VK_NULL_HANDLE; }
    if (s->ssr_blur_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->ssr_blur_image, NULL); s->ssr_blur_image = VK_NULL_HANDLE; }
    if (s->ssr_blur_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->ssr_blur_mem, NULL); s->ssr_blur_mem = VK_NULL_HANDLE; }

    if (s->ssr_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->ssr_fb, NULL); s->ssr_fb = VK_NULL_HANDLE; }
    if (s->ssr_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->ssr_view, NULL); s->ssr_view = VK_NULL_HANDLE; }
    if (s->ssr_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->ssr_image, NULL); s->ssr_image = VK_NULL_HANDLE; }
    if (s->ssr_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->ssr_mem, NULL); s->ssr_mem = VK_NULL_HANDLE; }

    if (s->half_hz_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->half_hz_fb, NULL); s->half_hz_fb = VK_NULL_HANDLE; }
    if (s->half_hz_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->half_hz_view, NULL); s->half_hz_view = VK_NULL_HANDLE; }
    if (s->half_hz_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->half_hz_image, NULL); s->half_hz_image = VK_NULL_HANDLE; }
    if (s->half_hz_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->half_hz_mem, NULL); s->half_hz_mem = VK_NULL_HANDLE; }
    s->post_layouts_init = false;

    if (s->gtao_blur_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->gtao_blur_fb, NULL); s->gtao_blur_fb = VK_NULL_HANDLE; }
    if (s->gtao_blur_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->gtao_blur_view, NULL); s->gtao_blur_view = VK_NULL_HANDLE; }
    if (s->gtao_blur_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->gtao_blur_image, NULL); s->gtao_blur_image = VK_NULL_HANDLE; }
    if (s->gtao_blur_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->gtao_blur_mem, NULL); s->gtao_blur_mem = VK_NULL_HANDLE; }

    if (s->gtao_raw_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->gtao_raw_fb, NULL); s->gtao_raw_fb = VK_NULL_HANDLE; }
    if (s->gtao_raw_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->gtao_raw_view, NULL); s->gtao_raw_view = VK_NULL_HANDLE; }
    if (s->gtao_raw_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->gtao_raw_image, NULL); s->gtao_raw_image = VK_NULL_HANDLE; }
    if (s->gtao_raw_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->gtao_raw_mem, NULL); s->gtao_raw_mem = VK_NULL_HANDLE; }

    s3d_free_water_targets(s);
    if (s->hdr_fb != VK_NULL_HANDLE) { s->vk.DestroyFramebuffer(s->device, s->hdr_fb, NULL); s->hdr_fb = VK_NULL_HANDLE; }
    if (s->hdr_depth_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->hdr_depth_view, NULL); s->hdr_depth_view = VK_NULL_HANDLE; }
    if (s->hdr_depth_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->hdr_depth_image, NULL); s->hdr_depth_image = VK_NULL_HANDLE; }
    if (s->hdr_depth_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->hdr_depth_mem, NULL); s->hdr_depth_mem = VK_NULL_HANDLE; }
    if (s->gbuf_nr_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->gbuf_nr_view, NULL); s->gbuf_nr_view = VK_NULL_HANDLE; }
    if (s->gbuf_nr_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->gbuf_nr_image, NULL); s->gbuf_nr_image = VK_NULL_HANDLE; }
    if (s->gbuf_nr_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->gbuf_nr_mem, NULL); s->gbuf_nr_mem = VK_NULL_HANDLE; }
    if (s->hdr_color_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->hdr_color_view, NULL); s->hdr_color_view = VK_NULL_HANDLE; }
    if (s->hdr_color_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->hdr_color_image, NULL); s->hdr_color_image = VK_NULL_HANDLE; }
    if (s->hdr_color_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->hdr_color_mem, NULL); s->hdr_color_mem = VK_NULL_HANDLE; }
}

bool scene3d_vk_wants_frame(const Scene3DVk *s) {
    if (!s || atomic_load_explicit(&s->pipes_failed, memory_order_acquire)) return false;
    return s->shown_frames < SHOWN_FRAMES;
}

bool scene3d_vk_wants_rescale(const Scene3DVk *s) { return s && s->framebuffers && s->scale != s3d_target_scale(); }

void scene3d_vk_frame_time(const Scene3DVk *s, float gpu_ms, float interval_ms) {
    if (s == NULL || !s->scene_shown || !render_load_frame(&g_load, gpu_ms, interval_ms, g_render_scale)) return;
    S3D_LOGI("detail level %u: %.0f%% resolution", g_load.level, (double)(s3d_target_scale() * 100.0f));
}

VkExtent2D scene3d_vk_extent(const Scene3DVk *s) { return s ? s->extent : (VkExtent2D){ 0u, 0u }; }

bool scene3d_vk_on_swapchain(
    Scene3DVk *s, const VkImageView *color_views, uint32_t image_count,
    VkExtent2D out_extent, VkFormat color_format, bool encoded) {
    if (!s || !color_views || image_count == 0u || out_extent.width == 0u || out_extent.height == 0u) return false;
    scene3d_vk_destroy_swapchain(s);
    s->encoded = encoded;
    s->scale = s3d_target_scale();
    s->out_extent = out_extent;
    const VkExtent2D extent = {
        (uint32_t)fmaxf(roundf((float)out_extent.width * s->scale), 1.0f),
        (uint32_t)fmaxf(roundf((float)out_extent.height * s->scale), 1.0f),
    };
    s->extent = extent;
    if (!s3d_ensure_swapchain_pipeline(s, color_format)) return false;

    // Pass 4: Full-res HDR Color + MRT #1 Normal/Roughness/Refl GBuffer + D32 Depth
    if (!s3d_create_image_2d(s, extent.width, extent.height, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->hdr_color_image, &s->hdr_color_mem) ||
        !s3d_create_view(s, s->hdr_color_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->hdr_color_view) ||
        !s3d_create_image_2d(s, extent.width, extent.height, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->gbuf_nr_image, &s->gbuf_nr_mem) ||
        !s3d_create_view(s, s->gbuf_nr_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->gbuf_nr_view) ||
        !s3d_create_image_2d(s, extent.width, extent.height, 1u, 1u, 0u, s->depth_format,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->hdr_depth_image, &s->hdr_depth_mem) ||
        !s3d_create_view(s, s->hdr_depth_image, VK_IMAGE_VIEW_TYPE_2D, s->depth_format,
            VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u, &s->hdr_depth_view)) {
        scene3d_vk_destroy_swapchain(s); return false;
    }
    {
        const VkImageView atts[3] = { s->hdr_color_view, s->gbuf_nr_view, s->hdr_depth_view };
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->hdr_pass, .attachmentCount = 3u, .pAttachments = atts,
            .width = extent.width, .height = extent.height, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->hdr_fb) != VK_SUCCESS) {
            scene3d_vk_destroy_swapchain(s); return false;
        }
    }

    // Pass 5 & 5B: Half-res GTAO/SSR + Quarter-res SSGI + Bilateral Denoise
    uint32_t ao_w = extent.width > 1u ? extent.width / 2u : 1u;
    uint32_t ao_h = extent.height > 1u ? extent.height / 2u : 1u;
    uint32_t gi_w = ao_w > 1u ? ao_w / 2u : 1u;
    uint32_t gi_h = ao_h > 1u ? ao_h / 2u : 1u;
    s->ao_extent = (VkExtent2D){ ao_w, ao_h };
    s->ssgi_extent = (VkExtent2D){ gi_w, gi_h };
    if (!s3d_create_image_2d(s, ao_w, ao_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->gtao_raw_image, &s->gtao_raw_mem) ||
        !s3d_create_view(s, s->gtao_raw_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->gtao_raw_view) ||
        !s3d_create_image_2d(s, ao_w, ao_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->gtao_blur_image, &s->gtao_blur_mem) ||
        !s3d_create_view(s, s->gtao_blur_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->gtao_blur_view) ||
        !s3d_create_image_2d(s, ao_w, ao_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->half_hz_image, &s->half_hz_mem) ||
        !s3d_create_view(s, s->half_hz_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->half_hz_view) ||
        !s3d_create_image_2d(s, ao_w, ao_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->ssr_image, &s->ssr_mem) ||
        !s3d_create_view(s, s->ssr_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->ssr_view) ||
        !s3d_create_image_2d(s, ao_w, ao_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->ssr_blur_image, &s->ssr_blur_mem) ||
        !s3d_create_view(s, s->ssr_blur_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->ssr_blur_view) ||
        !s3d_create_image_2d(s, gi_w, gi_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->ssgi_image, &s->ssgi_mem) ||
        !s3d_create_view(s, s->ssgi_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->ssgi_view) ||
        !s3d_create_image_2d(s, gi_w, gi_h, 1u, 1u, 0u, HDR_COLOR_FORMAT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            &s->ssgi_blur_image, &s->ssgi_blur_mem) ||
        !s3d_create_view(s, s->ssgi_blur_image, VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
            VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->ssgi_blur_view)) {
        scene3d_vk_destroy_swapchain(s); return false;
    }
    s->post_layouts_init = false;
    {
        const VkImageView views[7] = {
            s->gtao_raw_view, s->gtao_blur_view, s->half_hz_view,
            s->ssr_view, s->ssr_blur_view,
            s->ssgi_view, s->ssgi_blur_view,
        };
        VkFramebuffer *fbs[7] = {
            &s->gtao_raw_fb, &s->gtao_blur_fb, &s->half_hz_fb,
            &s->ssr_fb, &s->ssr_blur_fb,
            &s->ssgi_fb, &s->ssgi_blur_fb,
        };
        for (uint32_t k = 0u; k < 7u; k++) {
            uint32_t fw = (k >= 5u) ? gi_w : ao_w;
            uint32_t fh = (k >= 5u) ? gi_h : ao_h;
            const VkFramebufferCreateInfo fbci = {
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .renderPass = s->post_write_pass, .attachmentCount = 1u, .pAttachments = &views[k],
                .width = fw, .height = fh, .layers = 1u,
            };
            if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, fbs[k]) != VK_SUCCESS) {
                scene3d_vk_destroy_swapchain(s); return false;
            }
        }
    }

    // Pass 6: 5-Mip Bloom Chain (1/2..1/32)
    uint32_t bw = extent.width, bh = extent.height;
    for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
        bw = bw > 1u ? bw / 2u : 1u;
        bh = bh > 1u ? bh / 2u : 1u;
        s->bloom_extents[m] = (VkExtent2D){ bw, bh };
        if (!s3d_create_image_2d(s, bw, bh, 1u, 1u, 0u, HDR_COLOR_FORMAT,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                &s->bloom_image[m], &s->bloom_mem[m]) ||
            !s3d_create_view(s, s->bloom_image[m], VK_IMAGE_VIEW_TYPE_2D, HDR_COLOR_FORMAT,
                VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u, &s->bloom_view[m])) {
            scene3d_vk_destroy_swapchain(s); return false;
        }
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->post_write_pass, .attachmentCount = 1u, .pAttachments = &s->bloom_view[m],
            .width = bw, .height = bh, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->bloom_fb[m]) != VK_SUCCESS) {
            scene3d_vk_destroy_swapchain(s); return false;
        }
    }

    // Pass 7: Swapchain Output Framebuffers (color-only)
    s->framebuffers = calloc(image_count, sizeof(VkFramebuffer));
    if (!s->framebuffers) { scene3d_vk_destroy_swapchain(s); return false; }
    s->fb_count = image_count;
    for (uint32_t i = 0u; i < image_count; i++) {
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->swapchain_pass, .attachmentCount = 1u, .pAttachments = &color_views[i],
            .width = out_extent.width, .height = out_extent.height, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->framebuffers[i]) != VK_SUCCESS) {
            scene3d_vk_destroy_swapchain(s); return false;
        }
    }

    // Update swapchain-dependent descriptor sets (zero pool allocations!)
    const VkDescriptorImageInfo depth_info = {
        s->shadow_sampler, s->hdr_depth_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo gbuf_nr_info = {
        s->shadow_sampler, s->gbuf_nr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo gtao_raw_info = {
        s->shadow_sampler, s->gtao_raw_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo ssr_raw_info = {
        s->shadow_sampler, s->ssr_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo ssgi_raw_info = {
        s->shadow_sampler, s->ssgi_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo half_hz_info = {
        s->shadow_sampler, s->half_hz_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo ssgi_blur_pt_info = {
        s->shadow_sampler, s->ssgi_blur_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo hdr_info = {
        s->linear_clamp_sampler, s->hdr_color_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo gtao_blur_info = {
        s->linear_clamp_sampler, s->gtao_blur_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo ssr_blur_info = {
        s->linear_clamp_sampler, s->ssr_blur_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    const VkDescriptorImageInfo ssgi_blur_info = {
        s->linear_clamp_sampler, s->ssgi_blur_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkDescriptorImageInfo bloom_infos[BLOOM_MIPS];
    for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
        bloom_infos[m] = (VkDescriptorImageInfo){
            s->linear_clamp_sampler, s->bloom_view[m], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        };
    }

    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        const VkWriteDescriptorSet wrs[24] = {
            // Pass 5: gtao_sets[i]
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->gtao_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &depth_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->gtao_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            // Pass 5B: ssr_ssgi_sets[i] (depth, gbuf_nr, hdr) — used by half_hz, scene_copy, ssr
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_ssgi_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &depth_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_ssgi_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_ssgi_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &hdr_info,
            },
            // Pass 5B: ssgi_sets[i] (depth, gbuf_nr, half_hz)
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &depth_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &half_hz_info,
            },
            // Pass 5B: ssr_blur_sets[i] (ssr_raw, half_hz, gbuf_nr)
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_blur_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ssr_raw_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_blur_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &half_hz_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssr_blur_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            // Pass 5B: ssgi_blur_sets[i] (ssgi_view -> ssgi_blur_fb, V-pass)
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ssgi_raw_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &half_hz_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            // Pass 5B: ssgi_blur_h_sets[i] (ssgi_blur_view -> ssgi_fb, H-pass)
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_h_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ssgi_blur_pt_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_h_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &half_hz_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->ssgi_blur_h_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            // Pass 7: tonemap_sets[i] (hdr, gtao, bloom, depth, gbuf_nr, ssr_blur, ssgi_blur)
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &hdr_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 2u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gtao_blur_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 3u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &bloom_infos[0],
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 4u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &depth_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 5u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gbuf_nr_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 6u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ssr_blur_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->tonemap_sets[i], .dstBinding = 7u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ssgi_blur_info,
            },
        };
        s->vk.UpdateDescriptorSets(s->device, 24u, wrs, 0u, NULL);
    }

    {
        const VkWriteDescriptorSet bwr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->gtao_blur_set, .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gtao_raw_info,
        };
        s->vk.UpdateDescriptorSets(s->device, 1u, &bwr, 0u, NULL);
    }

    for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
        const VkDescriptorImageInfo *src_info = (m == 0u) ? &hdr_info : &bloom_infos[m - 1u];
        const VkWriteDescriptorSet dwr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->bloom_down_sets[m], .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = src_info,
        };
        s->vk.UpdateDescriptorSets(s->device, 1u, &dwr, 0u, NULL);
    }
    for (uint32_t m = 0u; m < BLOOM_MIPS - 1u; m++) {
        const VkWriteDescriptorSet uwr = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = s->bloom_up_sets[m], .dstBinding = 0u, .descriptorCount = 1u,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &bloom_infos[m + 1u],
        };
        s->vk.UpdateDescriptorSets(s->device, 1u, &uwr, 0u, NULL);
    }

    return true;
}

void scene3d_vk_destroy(Scene3DVk *s) {
    if (!s) return;
    s3d_stop_compiling(s);
    scene3d_vk_destroy_swapchain(s);

    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) s3d_free_gpu_mesh(s, &s->custom_meshes[m]);
    for (uint32_t t = 0u; t < PBR_SLOT_BASE; t++) s3d_free_gpu_tex(s, &s->textures[t]);

    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        s3d_free_pbr_stage_frame(s, i);
        s3d_free_retired(s, &s->retired[i]);
        free(s->retired[i].meshes);
        free(s->retired[i].textures);
        for (uint32_t k = 0u; k < SCENE3D_WATER_TEXTURES; k++) s3d_free_water_tex(s, &s->water_tex[i][k]);
        if (s->water_ubo_mem[i] != VK_NULL_HANDLE) {
            if (s->water_ubo_mapped[i]) s->vk.UnmapMemory(s->device, s->water_ubo_mem[i]);
            s->vk.FreeMemory(s->device, s->water_ubo_mem[i], NULL);
        }
        if (s->water_ubo_buf[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->water_ubo_buf[i], NULL);
        if (s->mirror_ubo_mem[i] != VK_NULL_HANDLE) {
            if (s->mirror_ubo_mapped[i]) s->vk.UnmapMemory(s->device, s->mirror_ubo_mem[i]);
            s->vk.FreeMemory(s->device, s->mirror_ubo_mem[i], NULL);
        }
        if (s->mirror_ubo_buf[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->mirror_ubo_buf[i], NULL);
        if (s->mirror_inst_mem[i] != VK_NULL_HANDLE) {
            if (s->mirror_inst_mapped[i]) s->vk.UnmapMemory(s->device, s->mirror_inst_mem[i]);
            s->vk.FreeMemory(s->device, s->mirror_inst_mem[i], NULL);
        }
        if (s->mirror_inst_vb[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->mirror_inst_vb[i], NULL);
        if (s->cube_inst_mem[i] != VK_NULL_HANDLE) {
            if (s->cube_inst_mapped[i]) s->vk.UnmapMemory(s->device, s->cube_inst_mem[i]);
            s->vk.FreeMemory(s->device, s->cube_inst_mem[i], NULL);
        }
        if (s->cube_inst_vb[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->cube_inst_vb[i], NULL);
        if (s->inst_mem[i] != VK_NULL_HANDLE) {
            if (s->inst_mapped[i]) s->vk.UnmapMemory(s->device, s->inst_mem[i]);
            s->vk.FreeMemory(s->device, s->inst_mem[i], NULL);
        }
        if (s->inst_vb[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->inst_vb[i], NULL);
        for (uint32_t f = 0u; f < 6u; f++) {
            if (s->cube_ubo_mem[i][f] != VK_NULL_HANDLE) {
                if (s->cube_ubo_mapped[i][f]) s->vk.UnmapMemory(s->device, s->cube_ubo_mem[i][f]);
                s->vk.FreeMemory(s->device, s->cube_ubo_mem[i][f], NULL);
            }
            if (s->cube_ubo_buf[i][f] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->cube_ubo_buf[i][f], NULL);
        }
        if (s->ubo_mem[i] != VK_NULL_HANDLE) {
            if (s->ubo_mapped[i]) s->vk.UnmapMemory(s->device, s->ubo_mem[i]);
            s->vk.FreeMemory(s->device, s->ubo_mem[i], NULL);
        }
        if (s->ubo_buf[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->ubo_buf[i], NULL);
    }

    if (s->builtin_ib_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->builtin_ib_mem, NULL);
    if (s->builtin_ib != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->builtin_ib, NULL);
    if (s->builtin_vb_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->builtin_vb_mem, NULL);
    if (s->builtin_vb != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->builtin_vb, NULL);

    // Persistent 512x512x8 PBR 2D Texture Arrays
    if (s->pbr_ormh_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->pbr_ormh_view, NULL);
    if (s->pbr_ormh_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->pbr_ormh_image, NULL);
    if (s->pbr_ormh_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->pbr_ormh_mem, NULL);
    if (s->sky_noise_stage_buf != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->sky_noise_stage_buf, NULL);
    if (s->sky_noise_stage_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->sky_noise_stage_mem, NULL);
    if (s->sky_noise_2d_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->sky_noise_2d_view, NULL);
    if (s->sky_noise_2d_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->sky_noise_2d_image, NULL);
    if (s->sky_noise_2d_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->sky_noise_2d_mem, NULL);
    if (s->sky_noise_3d_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->sky_noise_3d_view, NULL);
    if (s->sky_noise_3d_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->sky_noise_3d_image, NULL);
    if (s->sky_noise_3d_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->sky_noise_3d_mem, NULL);

    if (s->pbr_albedo_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->pbr_albedo_view, NULL);
    if (s->pbr_albedo_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->pbr_albedo_image, NULL);
    if (s->pbr_albedo_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->pbr_albedo_mem, NULL);

    // Pass 3 cubemap resources
    for (uint32_t f = 0u; f < 6u; f++) {
        if (s->cube_capture_fb[f] != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->cube_capture_fb[f], NULL);
        for (uint32_t m = 0u; m < ENV_CUBE_MIPS - 1u; m++) {
            if (s->cube_prefilter_fb[m][f] != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->cube_prefilter_fb[m][f], NULL);
        }
        for (uint32_t m = 0u; m < ENV_CUBE_MIPS; m++) {
            if (s->env_cube_face_views[m][f] != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->env_cube_face_views[m][f], NULL);
        }
    }
    if (s->cube_depth_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->cube_depth_view, NULL);
    if (s->cube_depth_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->cube_depth_image, NULL);
    if (s->cube_depth_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->cube_depth_mem, NULL);
    if (s->cube_nr_dummy_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->cube_nr_dummy_view, NULL);
    if (s->cube_nr_dummy_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->cube_nr_dummy_image, NULL);
    if (s->cube_nr_dummy_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->cube_nr_dummy_mem, NULL);
    if (s->dummy_cube_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->dummy_cube_view, NULL);
    if (s->dummy_cube_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->dummy_cube_image, NULL);
    if (s->dummy_cube_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->dummy_cube_mem, NULL);
    if (s->env_cube_mip0_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->env_cube_mip0_view, NULL);
    if (s->env_cube_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->env_cube_view, NULL);
    if (s->env_cube_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->env_cube_image, NULL);
    if (s->env_cube_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->env_cube_mem, NULL);

    // Pass 2 point-light shadow atlas
    if (s->point_shadow_fb != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->point_shadow_fb, NULL);
    if (s->point_shadow_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->point_shadow_view, NULL);
    if (s->point_shadow_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->point_shadow_image, NULL);
    if (s->point_shadow_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->point_shadow_mem, NULL);

    // Pass 1 directional shadow map
    if (s->shadow_fb != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->shadow_fb, NULL);
    if (s->shadow_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->shadow_view, NULL);
    if (s->shadow_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->shadow_image, NULL);
    if (s->shadow_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->shadow_mem, NULL);

    // Pipelines
    if (s->tonemap_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->tonemap_pipeline, NULL);
    if (s->bloom_up_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->bloom_up_pipeline, NULL);
    if (s->bloom_down_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->bloom_down_pipeline, NULL);
    if (s->ssgi_blur_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->ssgi_blur_pipeline, NULL);
    if (s->ssgi_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->ssgi_pipeline, NULL);
    if (s->ssr_blur_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->ssr_blur_pipeline, NULL);
    if (s->scene_copy_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->scene_copy_pipeline, NULL);
    if (s->ssr_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->ssr_pipeline, NULL);
    if (s->half_hz_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->half_hz_pipeline, NULL);
    if (s->gtao_blur_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->gtao_blur_pipeline, NULL);
    if (s->gtao_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->gtao_pipeline, NULL);
    if (s->prefilter_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->prefilter_pipeline, NULL);
    if (s->cube_sky_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->cube_sky_pipeline, NULL);
    if (s->cube_pipeline_alpha != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->cube_pipeline_alpha, NULL);
    if (s->cube_pipeline_pbr != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->cube_pipeline_pbr, NULL);
    if (s->cube_pipeline_simple != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->cube_pipeline_simple, NULL);
    if (s->cube_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->cube_pipeline, NULL);
    if (s->sky_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->sky_pipeline, NULL);
    if (s->water_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->water_pipeline, NULL);
    if (s->shore_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->shore_pipeline, NULL);
    if (s->pipeline_alpha_unlit != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_alpha_unlit, NULL);
    if (s->pipeline_alpha != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_alpha, NULL);
    if (s->pipeline_pbr_scanned != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_pbr_scanned, NULL);
    if (s->pipeline_pbr != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_pbr, NULL);
    if (s->pipeline_unlit != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_unlit, NULL);
    if (s->pipeline_simple != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_simple, NULL);
    if (s->pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline, NULL);
    if (s->shadow_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->shadow_pipeline, NULL);

    // Render passes
    if (s->swapchain_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->swapchain_pass, NULL);
    if (s->bloom_add_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->bloom_add_pass, NULL);
    if (s->post_write_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->post_write_pass, NULL);
    if (s->hdr_load_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->hdr_load_pass, NULL);
    if (s->hdr_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->hdr_pass, NULL);
    if (s->cube_capture_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->cube_capture_pass, NULL);
    if (s->shadow_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->shadow_pass, NULL);

    // Pipeline layouts
    if (s->tonemap_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->tonemap_layout, NULL);
    if (s->post_single_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->post_single_layout, NULL);
    if (s->post3_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->post3_layout, NULL);
    if (s->gtao_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->gtao_layout, NULL);
    if (s->prefilter_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->prefilter_layout, NULL);
    if (s->water_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->water_layout, NULL);
    if (s->pipeline_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->pipeline_layout, NULL);
    if (s->shadow_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->shadow_layout, NULL);

    // Descriptor pool & layouts
    if (s->desc_pool != VK_NULL_HANDLE) s->vk.DestroyDescriptorPool(s->device, s->desc_pool, NULL);
    if (s->water_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->water_set_layout, NULL);
    if (s->tonemap_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->tonemap_set_layout, NULL);
    if (s->post3_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->post3_set_layout, NULL);
    if (s->gtao_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->gtao_set_layout, NULL);
    if (s->single_tex_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->single_tex_set_layout, NULL);
    if (s->tex_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->tex_set_layout, NULL);
    if (s->frame_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->frame_set_layout, NULL);

    // Samplers
    if (s->pbr_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->pbr_sampler, NULL);
    if (s->shadow_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->shadow_sampler, NULL);
    if (s->cube_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->cube_sampler, NULL);
    if (s->linear_clamp_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->linear_clamp_sampler, NULL);
    if (s->linear_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->linear_sampler, NULL);

    free(s);
}

// --- Draw, Culling, Sorting & Caching Helpers ---

static void s3d_draw_mesh_range_buf(
    const Scene3DVk *s, VkCommandBuffer cmd, VkBuffer inst_buf,
    uint32_t mesh_slot, uint32_t first_inst, uint32_t count) {
    if (count == 0u) return;
    if (mesh_slot < SCENE3D_FIRST_CUSTOM) {
        const VkBuffer vbs[2] = { s->builtin_vb, inst_buf };
        const VkDeviceSize voffs[2] = { 0u, 0u };
        s->vk.CmdBindVertexBuffers(cmd, 0u, 2u, vbs, voffs);
        s->vk.CmdBindIndexBuffer(cmd, s->builtin_ib, 0u, VK_INDEX_TYPE_UINT16);
        s->vk.CmdDrawIndexed(cmd, s->builtin[mesh_slot].index_count, count,
            s->builtin[mesh_slot].first_index, s->builtin[mesh_slot].vertex_offset, first_inst);
    } else if (mesh_slot < SCENE3D_MAX_MESHES && s->custom_meshes[mesh_slot].index_count > 0u) {
        const GpuMesh *gm = &s->custom_meshes[mesh_slot];
        const VkBuffer vbs[2] = { gm->vb, inst_buf };
        const VkDeviceSize voffs[2] = { 0u, 0u };
        s->vk.CmdBindVertexBuffers(cmd, 0u, 2u, vbs, voffs);
        s->vk.CmdBindIndexBuffer(cmd, gm->ib, 0u, VK_INDEX_TYPE_UINT16);
        s->vk.CmdDrawIndexed(cmd, gm->index_count, count, 0u, 0, first_inst);
    }
}

static void s3d_draw_fullscreen_tri(const Scene3DVk *s, VkCommandBuffer cmd) {
    // builtin_ib begins with indices {0, 1, 2} from box face 0, driving gl_VertexIndex 0..2
    s->vk.CmdBindIndexBuffer(cmd, s->builtin_ib, 0u, VK_INDEX_TYPE_UINT16);
    s->vk.CmdDrawIndexed(cmd, 3u, 1u, 0u, 0, 0u);
}

static uint64_t s3d_fnv_bytes(uint64_t h, const void *ptr, size_t n) {
    const uint8_t *b = (const uint8_t *)ptr;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211uLL;
    }
    return h;
}

static uint64_t s3d_caster_geom_hash(const Scene3DInstance *insts, uint32_t count, const Scene3DVk *s) {
    uint64_t h = 14695981039346656037uLL;
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        if (s->custom_meshes[m].generation != 0u) {
            h = s3d_fnv_bytes(h, &m, sizeof(m));
            h = s3d_fnv_bytes(h, &s->custom_meshes[m].generation, sizeof(uint64_t));
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        if ((insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) == 0u ||
            (insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
        uint32_t geom_shape = insts[i].shape & 0xFFFFu;
        h = s3d_fnv_bytes(h, insts[i].pos, sizeof(float) * 3u);
        h = s3d_fnv_bytes(h, &geom_shape, sizeof(geom_shape));
        h = s3d_fnv_bytes(h, insts[i].quat, sizeof(float) * 4u);
        h = s3d_fnv_bytes(h, insts[i].scale, sizeof(float) * 3u);
    }
    return h;
}

static uint64_t s3d_shadow_scene_hash(
    bool want_shadows, bool outdoor, const float light_dir[4], uint64_t caster_hash) {
    uint64_t h = 14695981039346656037uLL;
    uint32_t flag = (want_shadows ? 1u : 0u) | (outdoor ? 2u : 0u);
    h = s3d_fnv_bytes(h, &flag, sizeof(flag));
    if (!want_shadows) return h;
    h = s3d_fnv_bytes(h, light_dir, sizeof(float) * 3u);
    h = s3d_fnv_bytes(h, &caster_hash, sizeof(caster_hash));
    return h;
}

static uint64_t s3d_point_shadow_hash(
    bool want_shadows, const Scene3DPointLight lights[SCENE3D_MAX_POINT_LIGHTS], uint32_t light_count,
    uint64_t caster_hash) {
    uint64_t h = 14695981039346656037uLL;
    uint32_t flag = want_shadows ? 1u : 0u;
    h = s3d_fnv_bytes(h, &flag, sizeof(flag));
    h = s3d_fnv_bytes(h, &caster_hash, sizeof(caster_hash));
    h = s3d_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t i = 0u; i < light_count && i < SCENE3D_MAX_POINT_LIGHTS; i++) {
        uint32_t active = (lights[i].pos_radius[3] > 0.05f && lights[i].color_intensity[3] > 0.05f) ? 1u : 0u;
        h = s3d_fnv_bytes(h, &active, sizeof(active));
        if (active) {
            h = s3d_fnv_bytes(h, lights[i].pos_radius, sizeof(float) * 4u);
        }
    }
    return h;
}

static uint64_t s3d_env_static_hash(const Scene3DAtmosphere *atmo, uint32_t light_count, const Scene3DVk *s) {
    uint64_t h = 14695981039346656037uLL;
    Scene3DAtmosphere q = *atmo;
    q.sky_params[2] = 0.0f;
    h = s3d_fnv_bytes(h, &q, sizeof(q));
    h = s3d_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        h = s3d_fnv_bytes(h, &s->custom_meshes[m].generation, sizeof(uint64_t));
    }
    return h;
}

static uint64_t s3d_env_cube_hash(
    const Scene3DAtmosphere *atmo,
    const Scene3DPointLight lights[SCENE3D_MAX_POINT_LIGHTS], uint32_t light_count,
    const Scene3DInstance *insts, uint32_t count,
    uint64_t shadow_hash, uint64_t pt_hash, const Scene3DVk *s) {
    uint64_t h = 14695981039346656037uLL;
    h = s3d_fnv_bytes(h, atmo->sun_dir_intensity, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->sun_color_size, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->moon_dir_intensity, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->moon_color_stars, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->sky_zenith_fog, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->sky_horizon_exp, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, atmo->ground_ambient_bloom, sizeof(float) * 4u);
    h = s3d_fnv_bytes(h, &atmo->sky_params[0], sizeof(float) * 2u);
    h = s3d_fnv_bytes(h, &atmo->sky_params[3], sizeof(float));
    int32_t q_time = (int32_t)floorf(atmo->sky_params[2] * 2.0f);
    h = s3d_fnv_bytes(h, &q_time, sizeof(q_time));
    h = s3d_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t i = 0u; i < light_count && i < SCENE3D_MAX_POINT_LIGHTS; i++) {
        h = s3d_fnv_bytes(h, &lights[i], sizeof(Scene3DPointLight));
    }
    h = s3d_fnv_bytes(h, &shadow_hash, sizeof(shadow_hash));
    h = s3d_fnv_bytes(h, &pt_hash, sizeof(pt_hash));
    for (uint32_t t = 0u; t < PBR_SLOT_BASE; t++) {
        if (s->textures[t].generation != 0u) {
            h = s3d_fnv_bytes(h, &s->textures[t].generation, sizeof(uint64_t));
        }
    }
    for (uint32_t idx = 0u; idx < (PBR_SLOT_END - PBR_SLOT_BASE); idx++) {
        if (s->pbr_gen[idx] != 0u) {
            h = s3d_fnv_bytes(h, &idx, sizeof(idx));
            h = s3d_fnv_bytes(h, &s->pbr_gen[idx], sizeof(uint64_t));
        }
    }
    for (uint32_t i = 0u; i < count; i++) {
        float dx = insts[i].pos[0] - 0.0f;
        float dy = insts[i].pos[1] - 2.25f;
        float dz = insts[i].pos[2] - 0.0f;
        if (dx * dx + dy * dy + dz * dz < 1.45f * 1.45f) continue;
        h = s3d_fnv_bytes(h, &insts[i], sizeof(Scene3DInstance));
    }
    return h;
}

// Over open water something floats at all times. The cubemap serves far scenery there, so it follows the
// light and the meshes and not every bob of a raft.
static uint64_t s3d_env_water_hash(const Scene3DAtmosphere *atmo, uint32_t light_count, const Scene3DVk *s) {
    uint64_t h = 14695981039346656037uLL;
    Scene3DAtmosphere q_atmo = *atmo;
    q_atmo.sky_params[2] = floorf(q_atmo.sky_params[2] * 0.5f);
    h = s3d_fnv_bytes(h, &q_atmo, sizeof(q_atmo));
    h = s3d_fnv_bytes(h, &light_count, sizeof(light_count));
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        h = s3d_fnv_bytes(h, &s->custom_meshes[m].generation, sizeof(uint64_t));
    }
    return h;
}

static uint32_t s3d_inst_material(const Scene3DInstance *inst) {
    return (inst->shape >> SCENE3D_MAT_SHIFT) & SCENE3D_MAT_MASK;
}

typedef struct S3DAlphaSortItem {
    uint32_t src_idx;
    float dist2;
} S3DAlphaSortItem;

static void s3d_sort_alpha_desc(S3DAlphaSortItem *items, uint32_t n) {
    for (uint32_t start = n / 2u; start > 0u; start--) {
        uint32_t root = start - 1u;
        while (root * 2u + 1u < n) {
            uint32_t child = root * 2u + 1u;
            if (child + 1u < n && items[child + 1u].dist2 < items[child].dist2) child++;
            if (items[child].dist2 < items[root].dist2) {
                S3DAlphaSortItem tmp = items[root];
                items[root] = items[child];
                items[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (uint32_t end = n; end > 1u; end--) {
        S3DAlphaSortItem tmp = items[0];
        items[0] = items[end - 1u];
        items[end - 1u] = tmp;
        uint32_t lim = end - 1u;
        uint32_t root = 0u;
        while (root * 2u + 1u < lim) {
            uint32_t child = root * 2u + 1u;
            if (child + 1u < lim && items[child + 1u].dist2 < items[child].dist2) child++;
            if (items[child].dist2 < items[root].dist2) {
                S3DAlphaSortItem t2 = items[root];
                items[root] = items[child];
                items[child] = t2;
                root = child;
            } else {
                break;
            }
        }
    }
}

typedef struct S3DFrustum {
    float planes[6][4];
    bool active[6];
} S3DFrustum;

static void s3d_extract_frustum(const float m[16], S3DFrustum *f) {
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

static bool s3d_instance_visible(const S3DFrustum *f, const Scene3DInstance *inst) {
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

static void s3d_fill_common_ubo(
    FrameUbo *ubo, const float view_proj[16], const float light_vp[16],
    const float eye[3], uint32_t flags, VkExtent2D extent, uint32_t pbr_layer_mask) {
    memset(ubo, 0, sizeof(*ubo));
    memcpy(ubo->view_proj, view_proj, sizeof(ubo->view_proj));
    (void)s3d_invert_mat4(view_proj, ubo->inv_view_proj);
    memcpy(ubo->light_vp, light_vp, sizeof(ubo->light_vp));
    ubo->eye_and_flags[0] = eye[0];
    ubo->eye_and_flags[1] = eye[1];
    ubo->eye_and_flags[2] = eye[2];
    memcpy(&ubo->eye_and_flags[3], &flags, sizeof(uint32_t));
    memcpy(ubo->light_dir_amb, g_cam.light_dir, sizeof(ubo->light_dir_amb));
    for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
        memcpy(ubo->point_pos_radius[li], g_point_lights[li].pos_radius, sizeof(float) * 4u);
        memcpy(ubo->point_col_int[li], g_point_lights[li].color_intensity, sizeof(float) * 4u);
    }
    memcpy(ubo->atmo_sun_dir_int, g_atmo.sun_dir_intensity, sizeof(float) * 4u);
    memcpy(ubo->atmo_sun_col_size, g_atmo.sun_color_size, sizeof(float) * 4u);
    memcpy(ubo->atmo_moon_dir_int, g_atmo.moon_dir_intensity, sizeof(float) * 4u);
    memcpy(ubo->atmo_moon_col_stars, g_atmo.moon_color_stars, sizeof(float) * 4u);
    memcpy(ubo->atmo_sky_zenith_fog, g_atmo.sky_zenith_fog, sizeof(float) * 4u);
    memcpy(ubo->atmo_sky_horiz_exp, g_atmo.sky_horizon_exp, sizeof(float) * 4u);
    memcpy(ubo->atmo_gnd_amb_bloom, g_atmo.ground_ambient_bloom, sizeof(float) * 4u);
    memcpy(ubo->atmo_sky_params, g_atmo.sky_params, sizeof(float) * 4u);
    float wf = (float)(extent.width > 0u ? extent.width : 1u);
    float hf = (float)(extent.height > 0u ? extent.height : 1u);
    ubo->screen_params[0] = 1.0f / wf;
    ubo->screen_params[1] = 1.0f / hf;
    ubo->screen_params[2] = wf / hf;
    memcpy(&ubo->screen_params[3], &pbr_layer_mask, sizeof(uint32_t));
}

static uint32_t s3d_inst_tex(const Scene3DVk *s, const Scene3DInstance *inst) {
    uint32_t tex = (inst->shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
    return (tex >= PBR_SLOT_BASE || s->textures[tex].image == VK_NULL_HANDLE) ? 0u : tex;
}

typedef struct S3DOpaquePipes {
    VkPipeline full;
    VkPipeline simple;
    VkPipeline unlit;
    VkPipeline pbr;
    VkPipeline shore;
} S3DOpaquePipes;

static uint32_t s3d_pick_opaque_kind(const Scene3DInstance *inst, bool shore_on) {
    uint32_t mat = s3d_inst_material(inst);
    if (shore_on && mat == SCENE3D_MAT_SHORE) return 4u;
    if ((inst->shape & SCENE3D_FLAG_UNLIT) != 0u) return 2u;
    if (mat == 0u) return 1u;
    if (mat == 3u) return 0u; // MAT_WATER (fountain)
    return 3u;
}

static VkPipeline s3d_opaque_pipe_for(const S3DOpaquePipes *p, uint32_t kind) {
    if (kind == 4u && p->shore != VK_NULL_HANDLE) return p->shore;
    if (kind == 2u && p->unlit != VK_NULL_HANDLE) return p->unlit;
    if (kind == 1u && p->simple != VK_NULL_HANDLE) return p->simple;
    if (kind == 3u && p->pbr != VK_NULL_HANDLE) return p->pbr;
    return p->full;
}

// `p->shore` may be null; then the ground at the waterline draws like everything else.
static void s3d_draw_opaque(
    const Scene3DVk *s, VkCommandBuffer cmd, VkBuffer inst_buf,
    const Scene3DInstance *dst,
    const uint32_t opaque_offsets[SCENE3D_MAX_MESHES],
    const uint32_t opaque_counts[SCENE3D_MAX_MESHES],
    VkPipelineLayout layout, const S3DOpaquePipes *p) {
    const bool shore_on = p->shore != VK_NULL_HANDLE;
    uint32_t bound_tex = UINT32_MAX;
    VkPipeline bound_pipe = VK_NULL_HANDLE;
    for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
        const Scene3DInstance *insts = &dst[opaque_offsets[m]];
        uint32_t k = 0u;
        while (k < opaque_counts[m]) {
            uint32_t tex = s3d_inst_tex(s, &insts[k]);
            VkPipeline pipe = s3d_opaque_pipe_for(p, s3d_pick_opaque_kind(&insts[k], shore_on));
            uint32_t run = 1u;
            while (k + run < opaque_counts[m] && s3d_inst_tex(s, &insts[k + run]) == tex &&
                   s3d_opaque_pipe_for(p, s3d_pick_opaque_kind(&insts[k + run], shore_on)) == pipe) {
                run++;
            }
            if (pipe != bound_pipe) {
                s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                bound_pipe = pipe;
            }
            if (bound_tex != tex) {
                s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                    1u, 1u, &s->textures[tex].set, 0u, NULL);
                bound_tex = tex;
            }
            s3d_draw_mesh_range_buf(s, cmd, inst_buf, m, opaque_offsets[m] + k, run);
            k += run;
        }
    }
}

static void s3d_draw_alpha(
    const Scene3DVk *s, VkCommandBuffer cmd, VkBuffer inst_buf,
    const Scene3DInstance *dst, uint32_t first, uint32_t alpha_count,
    VkPipelineLayout layout, VkPipeline pipe_alpha, VkPipeline pipe_alpha_unlit) {
    if (alpha_count == 0u) return;
    uint32_t bound_tex = UINT32_MAX;
    VkPipeline bound_pipe = VK_NULL_HANDLE;
    uint32_t i = 0u;
    while (i < alpha_count) {
        const Scene3DInstance *insts = &dst[first];
        uint32_t m = insts[i].shape & 0xFFu;
        uint32_t tex = s3d_inst_tex(s, &insts[i]);
        VkPipeline pipe = (pipe_alpha_unlit != VK_NULL_HANDLE && (insts[i].shape & SCENE3D_FLAG_UNLIT) != 0u)
            ? pipe_alpha_unlit : pipe_alpha;
        uint32_t run = 1u;
        while (i + run < alpha_count && (insts[i + run].shape & 0xFFu) == m && s3d_inst_tex(s, &insts[i + run]) == tex &&
               ((pipe_alpha_unlit != VK_NULL_HANDLE && (insts[i + run].shape & SCENE3D_FLAG_UNLIT) != 0u)
                   ? pipe_alpha_unlit : pipe_alpha) == pipe) {
            run++;
        }
        if (pipe != bound_pipe) {
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            bound_pipe = pipe;
        }
        if (bound_tex != tex) {
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                1u, 1u, &s->textures[tex].set, 0u, NULL);
            bound_tex = tex;
        }
        s3d_draw_mesh_range_buf(s, cmd, inst_buf, m, first + i, run);
        i += run;
    }
}

static void s3d_init_fixed_layouts_once(Scene3DVk *s, VkCommandBuffer cmd) {
    if (s->fixed_layouts_init) return;
    const VkImageMemoryBarrier bars[4] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->shadow_image,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->point_shadow_image,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u },
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->env_cube_image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, ENV_CUBE_MIPS, 0u, 6u },
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->dummy_cube_image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 6u },
        },
    };
    s->vk.CmdPipelineBarrier(cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 4u, bars);

    // Upload precomputed 3D cloud + 2D weather/ocean noise textures once from worker-filled staging buffer.
    const VkImageMemoryBarrier to_dst[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->sky_noise_3d_image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->sky_noise_2d_image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, NULL, 0u, NULL, 2u, to_dst);
    const VkBufferImageCopy reg3d = {
        .bufferOffset = 0u,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM, SKY_NOISE_3D_DIM },
    };
    const VkBufferImageCopy reg2d = {
        .bufferOffset = (VkDeviceSize)SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * SKY_NOISE_3D_DIM * 4u,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { SKY_NOISE_2D_DIM, SKY_NOISE_2D_DIM, 1u },
    };
    s->vk.CmdCopyBufferToImage(cmd, s->sky_noise_stage_buf, s->sky_noise_3d_image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg3d);
    s->vk.CmdCopyBufferToImage(cmd, s->sky_noise_stage_buf, s->sky_noise_2d_image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &reg2d);
    const VkImageMemoryBarrier to_read[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->sky_noise_3d_image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = s->sky_noise_2d_image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
        },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 2u, to_read);
    s->fixed_layouts_init = true;
}

// The camera as still water at height `level` mirrors it. `clip_vp` is `flat_vp` with its near plane laid
// just under the water, so nothing below the surface gets into the reflection.
static void s3d_mirror_matrices(const float vp[16], float level, float flat_vp[16], float clip_vp[16]) {
    memcpy(flat_vp, vp, sizeof(float) * 16u);
    for (int r = 0; r < 4; r++) {
        flat_vp[4 + r] = -vp[4 + r];
        flat_vp[12 + r] = vp[12 + r] + 2.0f * level * vp[4 + r];
    }
    memcpy(clip_vp, flat_vp, sizeof(float) * 16u);
    float inv[16];
    if (!s3d_invert_mat4(flat_vp, inv)) return;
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

static void s3d_quat_rotate(const float q[4], const float v[3], float out[3]) {
    float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

static bool s3d_water_uv_bounds(
    const float vp[16], const Scene3DInstance *water_insts, uint32_t water_count,
    uint32_t rot_bits, bool mirror_only, float water_level, float pad, float out_uv[4]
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
    const uint32_t rot = rot_bits & 3u;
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
        float c[8][4];
        for (int k = 0; k < 8; k++) {
            float lv[3] = {
                ((k & 1) ? bmax[0] : bmin[0]) * ins->scale[0],
                ((k & 2) ? bmax[1] : bmin[1]) * ins->scale[1] + ((k & 2) ? pad_y : -pad_y),
                ((k & 4) ? bmax[2] : bmin[2]) * ins->scale[2],
            };
            float rv[3];
            s3d_quat_rotate(ins->quat, lv, rv);
            float wx = rv[0] + ins->pos[0], wy = rv[1] + ins->pos[1], wz = rv[2] + ins->pos[2];
            c[k][0] = vp[0] * wx + vp[4] * wy + vp[8]  * wz + vp[12];
            c[k][1] = vp[1] * wx + vp[5] * wy + vp[9]  * wz + vp[13];
            c[k][2] = vp[2] * wx + vp[6] * wy + vp[10] * wz + vp[14];
            c[k][3] = vp[3] * wx + vp[7] * wy + vp[11] * wz + vp[15];
        }
        for (int e = 0; e < 12; e++) {
            const float *a = c[k_edges[e][0]];
            const float *b = c[k_edges[e][1]];
            bool a_in = a[3] >= near_w, b_in = b[3] >= near_w;
            if (!a_in && !b_in) continue;
            float p0[4], p1[4];
            memcpy(p0, a, sizeof(p0)); memcpy(p1, b, sizeof(p1));
            if (!a_in) {
                float t = (near_w - a[3]) / (b[3] - a[3]);
                for (int j = 0; j < 4; j++) p0[j] = a[j] + t * (b[j] - a[j]);
            } else if (!b_in) {
                float t = (near_w - b[3]) / (a[3] - b[3]);
                for (int j = 0; j < 4; j++) p1[j] = b[j] + t * (a[j] - b[j]);
            }
            float pts[2][4];
            memcpy(pts[0], p0, sizeof(p0)); memcpy(pts[1], p1, sizeof(p1));
            for (int q = 0; q < 2; q++) {
                float nx = pts[q][0] / pts[q][3];
                float ny = pts[q][1] / pts[q][3];
                float rx = nx, ry = ny;
                if (rot == 1u)      { rx = -ny; ry =  nx; }
                else if (rot == 2u) { rx = -nx; ry = -ny; }
                else if (rot == 3u) { rx =  ny; ry = -nx; }
                float u = rx * 0.5f + 0.5f;
                float v = ry * 0.5f + 0.5f;
                if (u < u0) u0 = u;
                if (u > u1) u1 = u;
                if (v < v0) v0 = v;
                if (v > v1) v1 = v;
                any = true;
            }
        }
    }
    if (!any) { out_uv[0] = 0.0f; out_uv[1] = 0.0f; out_uv[2] = 1.0f; out_uv[3] = 1.0f; return false; }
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
static void s3d_record_mirror(
    Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi, const float light_vp[16], uint32_t flags,
    const float mirror_uv[4]) {
    float flat_vp[16], clip_vp[16];
    const float level = g_water_params[WATER_PARAM_LEVEL];
    s3d_mirror_matrices(g_cam.view_proj, level, flat_vp, clip_vp);
    S3DFrustum frustum;
    s3d_extract_frustum(flat_vp, &frustum);

    uint32_t counts[SCENE3D_MAX_MESHES] = {0}, offsets[SCENE3D_MAX_MESHES], cursor[SCENE3D_MAX_MESHES];
    static uint8_t vis[SCENE3D_MAX_INSTANCES];
    static S3DAlphaSortItem alpha[SCENE3D_MAX_INSTANCES];
    uint32_t alpha_count = 0u, total = 0u;
    const float eye[3] = { g_cam.eye[0], 2.0f * level - g_cam.eye[1], g_cam.eye[2] };
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        const uint32_t m = g_insts[i].shape & 0xFFu;
        vis[i] = 0u;
        if (m >= SCENE3D_MAX_MESHES || s3d_inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE ||
            !s3d_instance_visible(&frustum, &g_insts[i])) continue;
        // Skip geometry completely submerged below the mirror plane.
        if ((g_insts[i].shape & SCENE3D_FLAG_FLOOR_GRID) == 0u) {
            const float max_sc = fmaxf(fabsf(g_insts[i].scale[0]), fmaxf(fabsf(g_insts[i].scale[1]), fabsf(g_insts[i].scale[2])));
            const float r = max_sc * ((m >= SCENE3D_FIRST_CUSTOM && g_cpu_meshes[m].max_radius > 1.85f) ? g_cpu_meshes[m].max_radius : 1.85f);
            if (g_insts[i].pos[1] + r < level - 0.15f) continue;
        }
        if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
            const float dx = g_insts[i].pos[0] - eye[0], dy = g_insts[i].pos[1] - eye[1], dz = g_insts[i].pos[2] - eye[2];
            alpha[alpha_count++] = (S3DAlphaSortItem){ i, dx * dx + dy * dy + dz * dz };
        } else {
            vis[i] = 1u;
            counts[m]++;
        }
    }
    for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
        offsets[m] = cursor[m] = total;
        total += counts[m];
    }
    static Scene3DInstance dst[SCENE3D_MAX_INSTANCES];
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        if (vis[i] != 0u) dst[cursor[g_insts[i].shape & 0xFFu]++] = g_insts[i];
    }
    if (alpha_count > 1u) s3d_sort_alpha_desc(alpha, alpha_count);
    for (uint32_t i = 0u; i < alpha_count; i++) dst[total + i] = g_insts[alpha[i].src_idx];
    memcpy(s->mirror_inst_mapped[fi], dst, (size_t)(total + alpha_count) * sizeof(*dst));

    const float quality = fminf(g_water_params[WATER_PARAM_MIRROR], 1.0f);
    const VkExtent2D ext = {
        (uint32_t)fmaxf((float)s->mirror_extent.width * quality, 1.0f),
        (uint32_t)fmaxf((float)s->mirror_extent.height * quality, 1.0f),
    };
    s3d_fill_common_ubo(s->mirror_ubo_mapped[fi], flat_vp, light_vp, eye, flags, ext, s->pbr_layer_mask);
    memcpy(s->mirror_ubo_mapped[fi]->view_proj, clip_vp, sizeof(clip_vp));

    const VkClearValue clears[3] = {
        { .color = { .float32 = { g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0f } } },
        { .color = { .float32 = { 0.0f, 0.0f, 1.0f, 0.0f } } },
        { .depthStencil = { 1.0f, 0u } },
    };
    const VkRenderPassBeginInfo rp = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = s->cube_capture_pass, .framebuffer = s->mirror_fb,
        .renderArea = { .extent = s->mirror_extent },
        .clearValueCount = 3u, .pClearValues = clears,
    };
    const VkViewport vp = { 0.0f, 0.0f, (float)s->mirror_extent.width * quality, (float)s->mirror_extent.height * quality, 0.0f, 1.0f };
    int32_t sx0 = (int32_t)floorf(mirror_uv[0] * vp.width);
    int32_t sy0 = (int32_t)floorf(mirror_uv[1] * vp.height);
    int32_t sx1 = (int32_t)ceilf(mirror_uv[2] * vp.width);
    int32_t sy1 = (int32_t)ceilf(mirror_uv[3] * vp.height);
    if (sx0 < 0) sx0 = 0;
    if (sy0 < 0) sy0 = 0;
    if (sx1 > (int32_t)ext.width) sx1 = (int32_t)ext.width;
    if (sy1 > (int32_t)ext.height) sy1 = (int32_t)ext.height;
    if (sx0 >= sx1) { sx0 = 0; sx1 = (int32_t)ext.width; }
    if (sy0 >= sy1) { sy0 = 0; sy1 = (int32_t)ext.height; }
    const VkRect2D sc = { .offset = { sx0, sy0 }, .extent = { (uint32_t)(sx1 - sx0), (uint32_t)(sy1 - sy0) } };
    s->vk.CmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
    s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
    s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_layout,
        0u, 1u, &s->mirror_frame_sets[fi], 0u, NULL);
    const S3DOpaquePipes mirror_pipes = {
        .full = s->cube_pipeline, .simple = s->cube_pipeline_simple, .pbr = s->cube_pipeline_pbr,
    };
    s3d_draw_opaque(s, cmd, s->mirror_inst_vb[fi], dst, offsets, counts,
        s->pipeline_layout, &mirror_pipes);
    s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->cube_sky_pipeline);
    s3d_draw_fullscreen_tri(s, cmd);
    s3d_draw_alpha(s, cmd, s->mirror_inst_vb[fi], dst, total, alpha_count,
        s->pipeline_layout, s->cube_pipeline_alpha, VK_NULL_HANDLE);
    s->vk.CmdEndRenderPass(cmd);
}

// --- 7-Pass Frame Recording ---

// What the last pass takes as "nothing here" from the light and reflections found on screen.
static void s3d_clear_ao_target(const Scene3DVk *s, VkCommandBuffer cmd) {
    const VkClearAttachment none = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT };
    const VkClearRect all = { .rect = { .extent = s->ao_extent }, .layerCount = 1u };
    s->vk.CmdClearAttachments(cmd, 1u, &none, 1u, &all);
}

void scene3d_vk_record(
    Scene3DVk *s, VkCommandBuffer cmd, uint32_t frame_idx, uint32_t img_idx, uint32_t rot_bits) {
    if (!s || img_idx >= s->fb_count || s->swapchain_pass == VK_NULL_HANDLE ||
        s->tonemap_pipeline == VK_NULL_HANDLE || s->hdr_fb == VK_NULL_HANDLE) return;
    uint32_t fi = frame_idx % SCENE3D_FRAMES;
    s->scene_shown = s3d_ready(s);
    if (s->scene_shown && s->shown_frames < SHOWN_FRAMES) s->shown_frames++;
    g_status = s->scene_shown ? SCENE3D_READY
        : atomic_load_explicit(&s->pipes_failed, memory_order_acquire) ? SCENE3D_FAILED : SCENE3D_LOADING;
    if (!s->scene_shown) {
        const VkRenderPassBeginInfo rp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->swapchain_pass, .framebuffer = s->framebuffers[img_idx],
            .renderArea = { .extent = s->out_extent },
        };
        const VkClearAttachment catt = {
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 0u,
            .clearValue = { .color = { .float32 = {
                g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0f } } },
        };
        const VkClearRect crect = { .rect = { .extent = s->out_extent }, .layerCount = 1u };
        s->vk.CmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
        s->vk.CmdClearAttachments(cmd, 1u, &catt, 1u, &crect);
        s->vk.CmdEndRenderPass(cmd);
        return;
    }

    s3d_init_fixed_layouts_once(s, cmd);
    s3d_sync_resources(s, cmd, fi);
    const bool water_on = s3d_sync_water(s, cmd, fi);

    S3DFrustum frustum;
    s3d_extract_frustum(g_cam.view_proj, &frustum);

    // Partition instances with CPU view-frustum culling for main + shadow passes.
    uint32_t vis_opaque_counts[SCENE3D_MAX_MESHES] = {0};
    uint32_t culled_shadow_counts[SCENE3D_MAX_MESHES] = {0};
    static uint8_t inst_vis[SCENE3D_MAX_INSTANCES];
    static S3DAlphaSortItem alpha_items[SCENE3D_MAX_INSTANCES];
    static uint32_t water_idx[SCENE3D_MAX_INSTANCES];
    uint32_t alpha_count = 0u;
    uint32_t water_count = 0u;
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        uint32_t m = g_insts[i].shape & 0xFFu;
        if (m >= SCENE3D_MAX_MESHES) { inst_vis[i] = 0u; continue; }
        bool vis = s3d_instance_visible(&frustum, &g_insts[i]);
        inst_vis[i] = vis ? 1u : 0u;
        if (s3d_inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE) {
            // Water has its own pass. It casts no shadow and stays out of the cubemap.
            if (vis) water_idx[water_count++] = i;
            continue;
        }
        if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
            if (!vis) continue;
            float dx = g_insts[i].pos[0] - g_cam.eye[0];
            float dy = g_insts[i].pos[1] - g_cam.eye[1];
            float dz = g_insts[i].pos[2] - g_cam.eye[2];
            alpha_items[alpha_count++] = (S3DAlphaSortItem){ i, dx * dx + dy * dy + dz * dz };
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
    // The passes below read the packed list many times, which mapped memory is too slow for.
    static Scene3DInstance dst[SCENE3D_MAX_INSTANCES];
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        uint32_t m = g_insts[i].shape & 0xFFu;
        if (m >= SCENE3D_MAX_MESHES || s3d_inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE) continue;
        if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) == 0u) {
            if (inst_vis[i] != 0u) {
                dst[vis_cursor[m]++] = g_insts[i];
            } else if ((g_insts[i].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u) {
                dst[culled_cursor[m]++] = g_insts[i];
            }
        }
    }
    if (alpha_count > 1u) s3d_sort_alpha_desc(alpha_items, alpha_count);
    for (uint32_t i = 0u; i < alpha_count; i++) {
        dst[opaque_total + i] = g_insts[alpha_items[i].src_idx];
    }
    const uint32_t water_offset = opaque_total + alpha_count;
    for (uint32_t i = 0u; i < water_count; i++) dst[water_offset + i] = g_insts[water_idx[i]];
    memcpy(s->inst_mapped[fi], dst, (size_t)(water_offset + water_count) * sizeof(*dst));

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
    float light_vp[16];
    s3d_build_light_vp(draw_sky, shadow_light_dir, g_insts, g_inst_count, light_vp);

    // =========================================================================
    // PASS 1: 2048x2048 Contact-Hardening PCSS Directional Shadow Map
    // =========================================================================
    uint64_t caster_hash = want_shadows ? s3d_caster_geom_hash(g_insts, g_inst_count, s) : 0uLL;
    uint64_t shash = s3d_shadow_scene_hash(want_shadows, draw_sky, shadow_light_dir, caster_hash);
    if (!s->shadow_valid || s->shadow_hash != shash) {
        const VkClearValue sclear = { .depthStencil = { 1.0f, 0u } };
        const VkRenderPassBeginInfo srp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->shadow_pass, .framebuffer = s->shadow_fb,
            .renderArea = { .extent = { SHADOW_MAP_DIM, SHADOW_MAP_DIM } },
            .clearValueCount = 1u, .pClearValues = &sclear,
        };
        s->vk.CmdBeginRenderPass(cmd, &srp, VK_SUBPASS_CONTENTS_INLINE);
        if (want_shadows && opaque_total > 0u) {
            const VkViewport svp = { 0.0f, 0.0f, (float)SHADOW_MAP_DIM, (float)SHADOW_MAP_DIM, 0.0f, 1.0f };
            const VkRect2D ssc = { .extent = { SHADOW_MAP_DIM, SHADOW_MAP_DIM } };
            s->vk.CmdSetViewport(cmd, 0u, 1u, &svp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &ssc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->shadow_pipeline);
            ShadowPc dir_spc;
            memcpy(dir_spc.vp, light_vp, sizeof(dir_spc.vp));
            dir_spc.light_pos_skip[0] = 0.0f;
            dir_spc.light_pos_skip[1] = 0.0f;
            dir_spc.light_pos_skip[2] = 0.0f;
            dir_spc.light_pos_skip[3] = 0.0f;
            s->vk.CmdPushConstants(cmd, s->shadow_layout, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(dir_spc), &dir_spc);
            for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                if (total_opaque_counts[m] == 0u) continue;
                uint32_t run_start = 0u, run_len = 0u;
                for (uint32_t k = 0u; k < total_opaque_counts[m]; k++) {
                    bool casts = (dst[opaque_offsets[m] + k].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u;
                    if (casts) {
                        if (run_len == 0u) run_start = opaque_offsets[m] + k;
                        run_len++;
                    } else if (run_len > 0u) {
                        s3d_draw_mesh_range_buf(s, cmd, s->inst_vb[fi], m, run_start, run_len);
                        run_len = 0u;
                    }
                }
                if (run_len > 0u) s3d_draw_mesh_range_buf(s, cmd, s->inst_vb[fi], m, run_start, run_len);
            }
        }
        s->vk.CmdEndRenderPass(cmd);
        s->shadow_hash = shash;
        s->shadow_valid = true;
    }

    // =========================================================================
    // PASS 2: 1536x1024 4x6 Omnidirectional Point-Light Cube Shadow Atlas
    // =========================================================================
    bool any_active_point_light = false;
    for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
        if (g_point_lights[li].pos_radius[3] > 0.05f && g_point_lights[li].color_intensity[3] > 0.05f) {
            any_active_point_light = true;
            break;
        }
    }
    uint64_t pt_hash = s3d_point_shadow_hash(want_shadows && any_active_point_light,
        g_point_lights, g_point_light_count, caster_hash);
    if (want_shadows && any_active_point_light && (!s->point_shadow_valid || s->point_shadow_hash != pt_hash)) {
        const VkClearValue pclear = { .depthStencil = { 1.0f, 0u } };
        const VkRenderPassBeginInfo prp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->shadow_pass, .framebuffer = s->point_shadow_fb,
            .renderArea = { .extent = { POINT_ATLAS_W, POINT_ATLAS_H } },
            .clearValueCount = 1u, .pClearValues = &pclear,
        };
        s->vk.CmdBeginRenderPass(cmd, &prp, VK_SUBPASS_CONTENTS_INLINE);
        if (opaque_total > 0u) {
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->shadow_pipeline);
            for (uint32_t li = 0u; li < g_point_light_count && li < SCENE3D_MAX_POINT_LIGHTS; li++) {
                float radius = g_point_lights[li].pos_radius[3];
                float intensity = g_point_lights[li].color_intensity[3];
                if (radius <= 0.05f || intensity <= 0.05f) continue;
                const float *lpos = g_point_lights[li].pos_radius;
                float far_p = radius > 1.0f ? radius : 1.0f;
                for (uint32_t face = 0u; face < 6u; face++) {
                    ShadowPc pt_spc;
                    s3d_build_point_shadow_vp(lpos, face, 0.18f, far_p, pt_spc.vp);
                    pt_spc.light_pos_skip[0] = lpos[0];
                    pt_spc.light_pos_skip[1] = lpos[1];
                    pt_spc.light_pos_skip[2] = lpos[2];
                    pt_spc.light_pos_skip[3] = 0.06f;
                    const VkViewport vp = {
                        (float)(face * POINT_TILE_DIM), (float)(li * POINT_TILE_DIM),
                        (float)POINT_TILE_DIM, (float)POINT_TILE_DIM, 0.0f, 1.0f,
                    };
                    const VkRect2D sc = {
                        .offset = { (int32_t)(face * POINT_TILE_DIM), (int32_t)(li * POINT_TILE_DIM) },
                        .extent = { POINT_TILE_DIM, POINT_TILE_DIM },
                    };
                    s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
                    s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
                    s->vk.CmdPushConstants(cmd, s->shadow_layout, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(pt_spc), &pt_spc);

                    for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                        if (total_opaque_counts[m] == 0u) continue;
                        uint32_t run_start = 0u, run_len = 0u;
                        for (uint32_t k = 0u; k < total_opaque_counts[m]; k++) {
                            const Scene3DInstance *ins = &dst[opaque_offsets[m] + k];
                            bool casts = (ins->shape & SCENE3D_FLAG_CAST_SHADOW) != 0u;
                            if (casts) {
                                // Skip ONLY frosted glass globes and instances within 0.06m of light so lantern cage struts, roof caps & columns cast real shadows
                                uint32_t mat_id = (ins->shape >> SCENE3D_MAT_SHIFT) & SCENE3D_MAT_MASK;
                                float dx = ins->pos[0] - lpos[0];
                                float dy = ins->pos[1] - lpos[1];
                                float dz = ins->pos[2] - lpos[2];
                                float d2 = dx * dx + dy * dy + dz * dz;
                                float max_sc = fmaxf(fabsf(ins->scale[0]), fmaxf(fabsf(ins->scale[1]), fabsf(ins->scale[2])));
                                float cull_r = far_p + max_sc * 2.0f;
                                if (mat_id == SCENE3D_MAT_FROSTED_GLASS || d2 < 0.06f * 0.06f || d2 > cull_r * cull_r) casts = false;
                            }
                            if (casts) {
                                if (run_len == 0u) run_start = opaque_offsets[m] + k;
                                run_len++;
                            } else if (run_len > 0u) {
                                s3d_draw_mesh_range_buf(s, cmd, s->inst_vb[fi], m, run_start, run_len);
                                run_len = 0u;
                            }
                        }
                        if (run_len > 0u) s3d_draw_mesh_range_buf(s, cmd, s->inst_vb[fi], m, run_start, run_len);
                    }
                }
            }
        }
        s->vk.CmdEndRenderPass(cmd);
        s->point_shadow_hash = pt_hash;
        s->point_shadow_valid = true;
    }
    bool pt_shadows_ready = want_shadows && any_active_point_light && s->point_shadow_valid;

    // =========================================================================
    // PASS 3: 128x128x6 5-Mip Local HDR Reflection Cubemap + GGX/GI Prefilter
    // =========================================================================
    if (draw_sky) {
        const bool env_water = water_on && g_water_params[WATER_PARAM_LIVE_MAP] < 0.5f;
        uint64_t env_static = s3d_env_static_hash(&g_atmo, g_point_light_count, s);
        uint64_t chash = env_water
            ? s3d_env_water_hash(&g_atmo, g_point_light_count, s)
            : s3d_env_cube_hash(&g_atmo, g_point_lights, g_point_light_count,
                g_insts, g_inst_count, shash, pt_hash, s);
        // A new scene gets its map at once. Later changes are spread over ENV_CUBE_PARTS frames, one
        // part each: in a scene that moves the map changes every frame, and drawing all of it
        // took a quarter of the GPU's time.
        if (s->env_cube_water != env_water || s->env_cube_static_hash != env_static) s->env_cube_valid = false;
        s->env_cube_water = env_water;
        s->env_cube_static_hash = env_static;
        const bool whole_cube = !s->env_cube_valid;
        if (whole_cube || s->env_cube_part >= ENV_CUBE_PARTS) {
            s->env_cube_part = whole_cube || s->env_cube_hash != chash ? 0u : ENV_CUBE_PARTS;
        }
        const uint32_t part = s->env_cube_part;
        if (part < ENV_CUBE_PARTS) {
            static const float k_probe[3] = { 0.0f, 2.25f, 0.0f };
            // 3a. Capture faces into mip 0 (only pack/upload instances when capturing faces, not on prefilter-only frames)
            if (whole_cube || part < 6u) {
                uint32_t c_op_counts[SCENE3D_MAX_MESHES] = {0};
                uint32_t c_op_offsets[SCENE3D_MAX_MESHES];
                uint32_t c_op_cursor[SCENE3D_MAX_MESHES];
                static S3DAlphaSortItem c_alpha_items[SCENE3D_MAX_INSTANCES];
                uint32_t c_alpha_count = 0u;
                uint32_t c_op_total = 0u;
                for (uint32_t i = 0u; i < g_inst_count; i++) {
                    uint32_t m = g_insts[i].shape & 0xFFu;
                    if (m >= SCENE3D_MAX_MESHES || s3d_inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE) continue;
                    float dx = g_insts[i].pos[0] - k_probe[0];
                    float dy = g_insts[i].pos[1] - k_probe[1];
                    float dz = g_insts[i].pos[2] - k_probe[2];
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < 1.45f * 1.45f) continue;
                    if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) {
                        c_alpha_items[c_alpha_count++] = (S3DAlphaSortItem){ i, d2 };
                    } else {
                        c_op_counts[m]++;
                    }
                }
                for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                    c_op_offsets[m] = c_op_total;
                    c_op_cursor[m] = c_op_total;
                    c_op_total += c_op_counts[m];
                }
                static Scene3DInstance cdst[SCENE3D_MAX_INSTANCES];
                for (uint32_t i = 0u; i < g_inst_count; i++) {
                    uint32_t m = g_insts[i].shape & 0xFFu;
                    if (m >= SCENE3D_MAX_MESHES || s3d_inst_material(&g_insts[i]) == SCENE3D_MAT_WATER_SURFACE) continue;
                    if ((g_insts[i].shape & SCENE3D_FLAG_ALPHA_BLEND) != 0u) continue;
                    float dx = g_insts[i].pos[0] - k_probe[0];
                    float dy = g_insts[i].pos[1] - k_probe[1];
                    float dz = g_insts[i].pos[2] - k_probe[2];
                    if (dx * dx + dy * dy + dz * dz < 1.45f * 1.45f) continue;
                    cdst[c_op_cursor[m]++] = g_insts[i];
                }
                if (c_alpha_count > 1u) s3d_sort_alpha_desc(c_alpha_items, c_alpha_count);
                for (uint32_t i = 0u; i < c_alpha_count; i++) {
                    cdst[c_op_total + i] = g_insts[c_alpha_items[i].src_idx];
                }
                memcpy(s->cube_inst_mapped[fi], cdst, (size_t)(c_op_total + c_alpha_count) * sizeof(*cdst));

                uint32_t cube_flags = (want_shadows ? 8u : 0u)
                    | (shadow_is_moon ? 16u : 0u)
                    | 32u /* cubemap_pass: disables recursive env_cube sampling */
                    | (pt_shadows_ready ? 128u : 0u)
                    | (s3d_cut(RENDER_CUT_SIMPLE) ? 256u : 0u);
                const VkExtent2D cube_ext = { ENV_CUBE_DIM, ENV_CUBE_DIM };
                const VkViewport cvp = { 0.0f, 0.0f, (float)ENV_CUBE_DIM, (float)ENV_CUBE_DIM, 0.0f, 1.0f };
                const VkRect2D csc = { .extent = cube_ext };
                const VkClearValue cclears[3] = {
                    { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
                    { .color = { .float32 = { 0.0f, 0.0f, 1.0f, 0.0f } } },
                    { .depthStencil = { 1.0f, 0u } },
                };

                for (uint32_t face = 0u; face < 6u; face++) {
                    if (!whole_cube && part != face) continue;
                    float fvp[16];
                    s3d_build_env_cube_vp(k_probe, face, 0.2f, 140.0f, fvp);
                    s3d_fill_common_ubo(s->cube_ubo_mapped[fi][face], fvp, light_vp, k_probe, cube_flags, cube_ext, s->pbr_layer_mask);

                    const VkRenderPassBeginInfo crp = {
                        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                        .renderPass = s->cube_capture_pass, .framebuffer = s->cube_capture_fb[face],
                        .renderArea = { .extent = cube_ext },
                        .clearValueCount = 3u, .pClearValues = cclears,
                    };
                    s->vk.CmdBeginRenderPass(cmd, &crp, VK_SUBPASS_CONTENTS_INLINE);
                    s->vk.CmdSetViewport(cmd, 0u, 1u, &cvp);
                    s->vk.CmdSetScissor(cmd, 0u, 1u, &csc);
                    s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_layout,
                        0u, 1u, &s->cube_frame_sets[fi][face], 0u, NULL);

                    const S3DOpaquePipes cube_pipes = {
                        .full = s->cube_pipeline, .simple = s->cube_pipeline_simple, .pbr = s->cube_pipeline_pbr,
                    };
                    s3d_draw_opaque(s, cmd, s->cube_inst_vb[fi], cdst, c_op_offsets, c_op_counts,
                        s->pipeline_layout, &cube_pipes);
                    s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->cube_sky_pipeline);
                    s3d_draw_fullscreen_tri(s, cmd);
                    s3d_draw_alpha(s, cmd, s->cube_inst_vb[fi], cdst, c_op_total, c_alpha_count,
                        s->pipeline_layout, s->cube_pipeline_alpha, VK_NULL_HANDLE);
                    s->vk.CmdEndRenderPass(cmd);
                }
            }

            // 3b. Prefilter mips 1..4 (roughness = 0.25, 0.50, 0.75, 1.0; mip 4 = cosine GI irradiance)
            static const float k_rough[4] = { 0.25f, 0.50f, 0.75f, 1.00f };
            for (uint32_t m = 1u; m < ENV_CUBE_MIPS; m++) {
                if (!whole_cube && part != 5u + m) continue;
                uint32_t dim = ENV_CUBE_DIM >> m;
                const VkViewport pvp = { 0.0f, 0.0f, (float)dim, (float)dim, 0.0f, 1.0f };
                const VkRect2D psc = { .extent = { dim, dim } };
                for (uint32_t face = 0u; face < 6u; face++) {
                    const VkRenderPassBeginInfo prp = {
                        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                        .renderPass = s->post_write_pass,
                        .framebuffer = s->cube_prefilter_fb[m - 1u][face],
                        .renderArea = { .extent = { dim, dim } },
                    };
                    s->vk.CmdBeginRenderPass(cmd, &prp, VK_SUBPASS_CONTENTS_INLINE);
                    s->vk.CmdSetViewport(cmd, 0u, 1u, &pvp);
                    s->vk.CmdSetScissor(cmd, 0u, 1u, &psc);
                    s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->prefilter_pipeline);
                    s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->prefilter_layout,
                        0u, 1u, &s->prefilter_set, 0u, NULL);
                    const PrefilterPc ppc = { face, k_rough[m - 1u], 0.0f, 0.0f };
                    s->vk.CmdPushConstants(cmd, s->prefilter_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                        0u, sizeof(ppc), &ppc);
                    s3d_draw_fullscreen_tri(s, cmd);
                    s->vk.CmdEndRenderPass(cmd);
                }
            }

            // The hash of the first part: what changed since is still to do.
            if (part == 0u) s->env_cube_hash = chash;
            s->env_cube_part = whole_cube ? ENV_CUBE_PARTS : part + 1u;
            s->env_cube_valid = true;
        }
    } else {
        s->env_cube_valid = false;
    }

    // Update Main Frame UBO (shared by Pass 4, Pass 5 GTAO, Pass 5B SSR/SSGI, and Pass 7 Tonemap)
    uint32_t main_flags = (rot_bits & 3u)
        | (s->encoded ? 4u : 0u)
        | (want_shadows ? 8u : 0u)
        | (shadow_is_moon ? 16u : 0u)
        | ((draw_sky && s->env_cube_valid) ? 64u : 0u)
        | (pt_shadows_ready ? 128u : 0u)
        | (s3d_cut(RENDER_CUT_SIMPLE) ? 256u : 0u)
        | (s3d_cut(RENDER_CUT_SSGI) ? 512u : 0u)
        | (s3d_cut(RENDER_CUT_SSR) ? 1024u : 0u);
    FrameUbo main_ubo;
    s3d_fill_common_ubo(&main_ubo, g_cam.view_proj, light_vp, g_cam.eye, main_flags, s->extent, s->pbr_layer_mask);
    memcpy(s->ubo_mapped[fi], &main_ubo, sizeof(main_ubo));
    const float *main_inv_vp = main_ubo.inv_view_proj;

    float mirror_uv[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    float copy_uv[4] = { 0.0f, 0.0f, 1.0f, 1.0f };
    bool has_mirror_water = false;
    if (water_on && water_count > 0u) {
        if (draw_sky && g_water_params[WATER_PARAM_MIRROR] > 0.0f) {
            has_mirror_water = s3d_water_uv_bounds(
                g_cam.view_proj, &dst[water_offset], water_count, 0u, true, g_water_params[WATER_PARAM_LEVEL], 0.10f, mirror_uv);
        }
        (void)s3d_water_uv_bounds(g_cam.view_proj, &dst[water_offset], water_count, rot_bits, false, 0.0f, 0.15f, copy_uv);
    }

    if (has_mirror_water) {
        s3d_record_mirror(s, cmd, fi, light_vp, (main_flags & ~7u) | 256u, mirror_uv);
    }

    // =========================================================================
    // PASS 4: Full-Res Main HDR + MRT #1 Normal/Roughness/Refl GBuffer + D32F
    // =========================================================================
    {
        const VkClearValue clears[3] = {
            { .color = { .float32 = { g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0f } } },
            { .color = { .float32 = { 0.0f, 0.0f, 1.0f, 0.0f } } },
            { .depthStencil = { 1.0f, 0u } },
        };
        const VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->hdr_pass, .framebuffer = s->hdr_fb,
            .renderArea = { .extent = s->extent },
            .clearValueCount = 3u, .pClearValues = clears,
        };
        s->vk.CmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (draw_sky || vis_opaque_total > 0u || alpha_count > 0u || water_count > 0u) {
            const VkViewport vp = { 0.0f, 0.0f, (float)s->extent.width, (float)s->extent.height, 0.0f, 1.0f };
            const VkRect2D sc = { .extent = s->extent };
            s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
            // One layout for the whole pass: binding a set through a shorter layout would drop set 2.
            const VkPipelineLayout layout = water_on ? s->water_layout : s->pipeline_layout;
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                0u, 1u, &s->frame_sets[fi], 0u, NULL);

            if (water_on) {
                s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                    2u, 1u, &s->water_sets[fi], 0u, NULL);
            }
            const S3DOpaquePipes main_pipes = {
                .full = s->pipeline,
                .simple = s->pipeline_simple,
                .unlit = s->pipeline_unlit,
                .pbr = ((s->pbr_layer_mask & 0x7Fu) == 0x7Fu && s->pipeline_pbr_scanned != VK_NULL_HANDLE)
                    ? s->pipeline_pbr_scanned : s->pipeline_pbr,
                .shore = water_on ? s->shore_pipeline : VK_NULL_HANDLE,
            };
            s3d_draw_opaque(s, cmd, s->inst_vb[fi], dst, opaque_offsets, vis_opaque_counts,
                layout, &main_pipes);
            // After the solid things, or its costly clouds would be worked out behind them too.
            if (draw_sky) {
                s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->sky_pipeline);
                s3d_draw_fullscreen_tri(s, cmd);
            }
            if (water_on && water_count > 0u && g_water_params[WATER_PARAM_REFRACTION] > 0.0f) {
                // The water bends what lies behind it, so take a copy of that and go on.
                s->vk.CmdEndRenderPass(cmd);
                const VkRenderPassBeginInfo copy_bi = {
                    .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                    .renderPass = s->post_write_pass, .framebuffer = s->scene_copy_fb,
                    .renderArea = { .extent = s->extent },
                };
                s->vk.CmdBeginRenderPass(cmd, &copy_bi, VK_SUBPASS_CONTENTS_INLINE);
                {
                    int32_t cx0 = (int32_t)floorf(copy_uv[0] * (float)s->extent.width);
                    int32_t cy0 = (int32_t)floorf(copy_uv[1] * (float)s->extent.height);
                    int32_t cx1 = (int32_t)ceilf(copy_uv[2] * (float)s->extent.width);
                    int32_t cy1 = (int32_t)ceilf(copy_uv[3] * (float)s->extent.height);
                    if (cx0 < 0) cx0 = 0;
                    if (cy0 < 0) cy0 = 0;
                    if (cx1 > (int32_t)s->extent.width) cx1 = (int32_t)s->extent.width;
                    if (cy1 > (int32_t)s->extent.height) cy1 = (int32_t)s->extent.height;
                    if (cx0 < cx1 && cy0 < cy1) {
                        const VkRect2D csc = { .offset = { cx0, cy0 }, .extent = { (uint32_t)(cx1 - cx0), (uint32_t)(cy1 - cy0) } };
                        s->vk.CmdSetScissor(cmd, 0u, 1u, &csc);
                    }
                }
                s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->scene_copy_pipeline);
                s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                    0u, 1u, &s->ssr_ssgi_sets[fi], 0u, NULL);
                s3d_draw_fullscreen_tri(s, cmd);
                s->vk.CmdEndRenderPass(cmd);
                const VkRenderPassBeginInfo load_bi = {
                    .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                    .renderPass = s->hdr_load_pass, .framebuffer = s->hdr_fb,
                    .renderArea = { .extent = s->extent },
                };
                s->vk.CmdBeginRenderPass(cmd, &load_bi, VK_SUBPASS_CONTENTS_INLINE);
                s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
                s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
                s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                    0u, 1u, &s->frame_sets[fi], 0u, NULL);
                s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                    2u, 1u, &s->water_sets[fi], 0u, NULL);
            }
            if (water_on && water_count > 0u) {
                s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->water_pipeline);
                uint32_t i = 0u;
                while (i < water_count) {
                    uint32_t wm = dst[water_offset + i].shape & 0xFFu;
                    uint32_t run = 1u;
                    while (i + run < water_count && (dst[water_offset + i + run].shape & 0xFFu) == wm) run++;
                    s3d_draw_mesh_range_buf(s, cmd, s->inst_vb[fi], wm, water_offset + i, run);
                    i += run;
                }
            }
            s3d_draw_alpha(s, cmd, s->inst_vb[fi], dst, opaque_total, alpha_count, layout,
                s->pipeline_alpha, s->pipeline_alpha_unlit);
        }
        s->vk.CmdEndRenderPass(cmd);
    }

    // =========================================================================
    // PASS 5: Half-Res Horizon GTAO + 5x5 Depth-Aware Bilateral Blur
    // =========================================================================
    {
        const VkViewport aovp = { 0.0f, 0.0f, (float)s->ao_extent.width, (float)s->ao_extent.height, 0.0f, 1.0f };
        const VkRect2D aosc = { .extent = s->ao_extent };

        // 5a. Raw Horizon GTAO
        const VkRenderPassBeginInfo grp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->post_write_pass, .framebuffer = s->gtao_raw_fb,
            .renderArea = { .extent = s->ao_extent },
        };
        s->vk.CmdBeginRenderPass(cmd, &grp, VK_SUBPASS_CONTENTS_INLINE);
        s->vk.CmdSetViewport(cmd, 0u, 1u, &aovp);
        s->vk.CmdSetScissor(cmd, 0u, 1u, &aosc);
        s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->gtao_pipeline);
        s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->gtao_layout,
            0u, 1u, &s->gtao_sets[fi], 0u, NULL);
        s3d_draw_fullscreen_tri(s, cmd);
        s->vk.CmdEndRenderPass(cmd);

        // 5b. 5x5 Edge-Preserving Bilateral Blur
        const VkRenderPassBeginInfo brp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->post_write_pass, .framebuffer = s->gtao_blur_fb,
            .renderArea = { .extent = s->ao_extent },
        };
        s->vk.CmdBeginRenderPass(cmd, &brp, VK_SUBPASS_CONTENTS_INLINE);
        s->vk.CmdSetViewport(cmd, 0u, 1u, &aovp);
        s->vk.CmdSetScissor(cmd, 0u, 1u, &aosc);
        s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->gtao_blur_pipeline);
        s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post_single_layout,
            0u, 1u, &s->gtao_blur_set, 0u, NULL);
        const float blur_pc[4] = {
            1.0f / (float)s->ao_extent.width,
            1.0f / (float)s->ao_extent.height,
            0.0f, 0.0f,
        };
        s->vk.CmdPushConstants(cmd, s->post_single_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
            0u, sizeof(blur_pc), blur_pc);
        s3d_draw_fullscreen_tri(s, cmd);
        s->vk.CmdEndRenderPass(cmd);

        // =====================================================================
        // PASS 5B: Half-Res HDR+Z Downsample + SSR + SSGI + Separable Denoise
        // =====================================================================
        const bool run_ssr = !s3d_cut(RENDER_CUT_SSR);
        const bool run_ssgi = !s3d_cut(RENDER_CUT_SSGI);
        const bool run_bloom = g_atmo.ground_ambient_bloom[3] > 0.001f;

        if (!s->post_layouts_init) {
            VkImageMemoryBarrier init_b[3];
            uint32_t nb = 0u;
            const VkImage imgs[3] = { s->ssr_blur_image, s->ssgi_blur_image, s->bloom_image[0] };
            const bool skipped[3] = { !run_ssr, !run_ssgi, !run_bloom };
            for (uint32_t k = 0u; k < 3u; k++) {
                if (!skipped[k]) continue;
                init_b[nb++] = (VkImageMemoryBarrier){
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = imgs[k],
                    .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
                    .srcAccessMask = 0u,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                };
            }
            if (nb > 0u) {
                s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0u, 0u, NULL, 0u, NULL, nb, init_b);
            }
            s->post_layouts_init = true;
        }

        if (run_ssr || run_ssgi) {
            const VkRenderPassBeginInfo hzrp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->half_hz_fb,
                .renderArea = { .extent = s->ao_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &hzrp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &aovp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &aosc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->half_hz_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssr_ssgi_sets[fi], 0u, NULL);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);
        }

        // 5B-1 & 5B-2. Half-Res SSR + 3x3 Roughness/Depth/Normal Bilateral Denoise
        if (run_ssr) {
            const VkRenderPassBeginInfo ssrrp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->ssr_fb,
                .renderArea = { .extent = s->ao_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &ssrrp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &aovp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &aosc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->ssr_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssr_ssgi_sets[fi], 0u, NULL);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);

            const VkRenderPassBeginInfo ssrbrp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->ssr_blur_fb,
                .renderArea = { .extent = s->ao_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &ssrbrp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &aovp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &aosc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->ssr_blur_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssr_blur_sets[fi], 0u, NULL);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);
        }

        // 5B-3 & 5B-4. Quarter-Res SSGI -> ssgi_blur_fb, then separable H -> ssgi_fb, V -> ssgi_blur_fb
        if (run_ssgi) {
            const VkViewport givp = { 0.0f, 0.0f, (float)s->ssgi_extent.width, (float)s->ssgi_extent.height, 0.0f, 1.0f };
            const VkRect2D gisc = { .extent = s->ssgi_extent };
            const VkRenderPassBeginInfo ssgirp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->ssgi_blur_fb,
                .renderArea = { .extent = s->ssgi_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &ssgirp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &givp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &gisc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->ssgi_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssgi_sets[fi], 0u, NULL);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);

            const float dir_h[4] = { 1.0f / (float)s->ssgi_extent.width, 0.0f, 0.0f, 0.0f };
            const float dir_v[4] = { 0.0f, 1.0f / (float)s->ssgi_extent.height, 0.0f, 0.0f };

            const VkRenderPassBeginInfo ssgihrp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->ssgi_fb,
                .renderArea = { .extent = s->ssgi_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &ssgihrp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &givp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &gisc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->ssgi_blur_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssgi_blur_h_sets[fi], 0u, NULL);
            s->vk.CmdPushConstants(cmd, s->post3_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(dir_h), dir_h);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);

            const VkRenderPassBeginInfo ssgibrp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->ssgi_blur_fb,
                .renderArea = { .extent = s->ssgi_extent },
            };
            s->vk.CmdBeginRenderPass(cmd, &ssgibrp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &givp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &gisc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->ssgi_blur_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post3_layout,
                0u, 1u, &s->ssgi_blur_sets[fi], 0u, NULL);
            s->vk.CmdPushConstants(cmd, s->post3_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(dir_v), dir_v);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);
        }
    }

    // =========================================================================
    // PASS 6: 5-Mip Energy-Conserving Jimenez Dual-Kawase HDR Bloom (1/2..1/32)
    // =========================================================================
    if (g_atmo.ground_ambient_bloom[3] > 0.001f) {
        // 6a. Downsample HDR -> mip 0 (prefilter + Karis) -> mip 1 -> mip 2 -> mip 3 -> mip 4
        for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
            VkExtent2D src_ext = (m == 0u) ? s->extent : s->bloom_extents[m - 1u];
            VkExtent2D dst_ext = s->bloom_extents[m];
            const VkViewport bvp = { 0.0f, 0.0f, (float)dst_ext.width, (float)dst_ext.height, 0.0f, 1.0f };
            const VkRect2D bsc = { .extent = dst_ext };
            const VkRenderPassBeginInfo drp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->post_write_pass, .framebuffer = s->bloom_fb[m],
                .renderArea = { .extent = dst_ext },
            };
            s->vk.CmdBeginRenderPass(cmd, &drp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &bvp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &bsc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->bloom_down_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post_single_layout,
                0u, 1u, &s->bloom_down_sets[m], 0u, NULL);
            const float dpc[4] = {
                1.0f / (float)src_ext.width,
                1.0f / (float)src_ext.height,
                (float)m,
                2.45f,
            };
            s->vk.CmdPushConstants(cmd, s->post_single_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                0u, sizeof(dpc), dpc);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);
        }

        // 6b. Additive 9-tap tent upsample mip 4 -> mip 3 -> mip 2 -> mip 1 -> mip 0
        for (int m = (int)BLOOM_MIPS - 2; m >= 0; m--) {
            uint32_t um = (uint32_t)m;
            VkExtent2D src_ext = s->bloom_extents[um + 1u];
            VkExtent2D dst_ext = s->bloom_extents[um];
            const VkViewport bvp = { 0.0f, 0.0f, (float)dst_ext.width, (float)dst_ext.height, 0.0f, 1.0f };
            const VkRect2D bsc = { .extent = dst_ext };
            const VkRenderPassBeginInfo urp = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = s->bloom_add_pass, .framebuffer = s->bloom_fb[um],
                .renderArea = { .extent = dst_ext },
            };
            s->vk.CmdBeginRenderPass(cmd, &urp, VK_SUBPASS_CONTENTS_INLINE);
            s->vk.CmdSetViewport(cmd, 0u, 1u, &bvp);
            s->vk.CmdSetScissor(cmd, 0u, 1u, &bsc);
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->bloom_up_pipeline);
            s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->post_single_layout,
                0u, 1u, &s->bloom_up_sets[um], 0u, NULL);
            const float upc[4] = {
                1.0f / (float)src_ext.width,
                1.0f / (float)src_ext.height,
                1.0f,
                0.0f,
            };
            s->vk.CmdPushConstants(cmd, s->post_single_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                0u, sizeof(upc), upc);
            s3d_draw_fullscreen_tri(s, cmd);
            s->vk.CmdEndRenderPass(cmd);
        }
    }

    // =========================================================================
    // PASS 7: Final Composite + Contact Shadows + God-Rays + AgX Punchy Tonemap
    // =========================================================================
    {
        // Project sun direction into rotated screen UV for Golden Hour crepuscular god-rays (exact Metal parity)
        float sun_pc[4] = { 0.5f, 0.5f, 0.0f, s3d_lens_bits() };
        if (draw_sky && g_atmo.sun_dir_intensity[3] > 0.2f &&
            g_atmo.sun_dir_intensity[1] < 0.35f && g_atmo.sun_dir_intensity[1] > -0.04f) {
            float sx = g_atmo.sun_dir_intensity[0];
            float sy = g_atmo.sun_dir_intensity[1];
            float sz = g_atmo.sun_dir_intensity[2];
            float sl = sqrtf(sx * sx + sy * sy + sz * sz);
            if (sl > 1e-4f) {
                sx /= sl; sy /= sl; sz /= sl;
                // Reuse camera inv_view_proj already computed in Pass 4
                const float *inv = main_inv_vp;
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
                        float nx = cx / cw;
                        float ny = cy / cw;
                        uint32_t rot = rot_bits & 3u;
                        float rx = nx, ry = ny;
                        if (rot == 1u)      { rx = -ny; ry =  nx; }
                        else if (rot == 2u) { rx = -nx; ry = -ny; }
                        else if (rot == 3u) { rx =  ny; ry = -nx; }
                        float su = rx * 0.5f + 0.5f;
                        float sv = ry * 0.5f + 0.5f;
                        float t_lo = fminf(1.0f, fmaxf(0.0f, (sy - (-0.02f)) / (0.04f - (-0.02f))));
                        float t_hi = fminf(1.0f, fmaxf(0.0f, (0.35f - sy) / (0.35f - 0.12f)));
                        float elev_fade = (t_lo * t_lo * (3.0f - 2.0f * t_lo)) * (t_hi * t_hi * (3.0f - 2.0f * t_hi));
                        float t_al = fminf(1.0f, fmaxf(0.0f, (fwd_dot - 0.25f) / (0.55f - 0.25f)));
                        float align_fade = t_al * t_al * (3.0f - 2.0f * t_al);
                        float sun_i = fminf(fmaxf(g_atmo.sun_dir_intensity[3], 0.0f), 2.2f);
                        sun_pc[0] = su;
                        sun_pc[1] = sv;
                        sun_pc[2] = elev_fade * align_fade * sun_i;
                    }
                }
            }
        }

        const VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } };
        const VkRenderPassBeginInfo trp = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = s->swapchain_pass, .framebuffer = s->framebuffers[img_idx],
            .renderArea = { .extent = s->out_extent },
            .clearValueCount = 1u, .pClearValues = &clear,
        };
        const VkViewport vp = { 0.0f, 0.0f, (float)s->out_extent.width, (float)s->out_extent.height, 0.0f, 1.0f };
        const VkRect2D sc = { .extent = s->out_extent };
        s->vk.CmdBeginRenderPass(cmd, &trp, VK_SUBPASS_CONTENTS_INLINE);
        s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
        s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
        s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->tonemap_pipeline);
        s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->tonemap_layout,
            0u, 1u, &s->tonemap_sets[fi], 0u, NULL);
        s->vk.CmdPushConstants(cmd, s->tonemap_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
            0u, sizeof(sun_pc), sun_pc);
        s3d_draw_fullscreen_tri(s, cmd);
        s->vk.CmdEndRenderPass(cmd);
    }
}
