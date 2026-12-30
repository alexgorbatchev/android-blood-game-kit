#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define VK_USE_PLATFORM_ANDROID_KHR
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "pipeline_cache_vk.h"

#ifdef __cplusplus
extern "C" {
#endif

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
#define SCENE3D_MAT_DEFAULT      0u
#define SCENE3D_MAT_TRAVERTINE   1u
#define SCENE3D_MAT_FLAGSTONE    2u
#define SCENE3D_MAT_WATER        3u
#define SCENE3D_MAT_BRUSHED_GOLD 4u
#define SCENE3D_MAT_WROUGHT_IRON 5u
#define SCENE3D_MAT_FOLIAGE      6u
#define SCENE3D_MAT_FROSTED_GLASS 7u
#define SCENE3D_MAT_WOOD         8u
#define SCENE3D_MAT_TERRACOTTA   9u
#define SCENE3D_MAT_WATER_SURFACE 10u
#define SCENE3D_MAT_SHORE        11u
#define SCENE3D_MAT_CASTLE_WALL  12u
#define SCENE3D_MAT_COBBLES      13u
#define SCENE3D_TEX_SHIFT        16u
#define SCENE3D_TEX_MASK         0x1Fu

// What `game_render_status` returns.
#define SCENE3D_LOADING          0u
#define SCENE3D_READY            1u
#define SCENE3D_FAILED           2u

#define SCENE3D_MAX_INSTANCES    2048u
#define SCENE3D_MAX_POINT_LIGHTS 4u
#define SCENE3D_FRAMES           2u
#define SCENE3D_WATER_PARAMS     208u
#define SCENE3D_WATER_TEXTURES   5u
#define SCENE3D_WATER_DETAIL     0u
#define SCENE3D_WATER_MAP        1u
#define SCENE3D_WATER_FIELD      2u
#define SCENE3D_WATER_FOAM       3u
#define SCENE3D_WATER_TRAIL      4u

typedef struct Scene3DVertex {
    float pos[3];
    float normal[3];
    float uv[2];
} Scene3DVertex;

_Static_assert(sizeof(Scene3DVertex) == 32u, "Scene3DVertex must be 32 bytes");

typedef struct Scene3DCamera {
    float view_proj[16];
    float eye[4];        // xyz = eye pos, w = shadow toggle (>0.5 enables shadows)
    float light_dir[4];  // xyz = normalized dir toward key light, w = ambient
    float backdrop[4];   // linear RGBA clear color
} Scene3DCamera;

_Static_assert(sizeof(Scene3DCamera) == 112u, "Scene3DCamera must be 112 bytes");

typedef struct Scene3DInstance {
    float pos[3];
    uint32_t shape;      // bits 0..7 mesh slot, bits 8..15 flags, bits 16..20 texture slot
    float quat[4];
    float scale[3];
    uint32_t color_rgba;
    float material[4];   // x=roughness, y=metallic, z=emissive, w=uv_scale
    float uv_rect[4];    // x=u0, y=v0, z=du, w=dv
} Scene3DInstance;

_Static_assert(sizeof(Scene3DInstance) == 80u, "Scene3DInstance must be 80 bytes");

typedef struct Scene3DPointLight {
    float pos_radius[4];       // xyz = world pos, w = radius (<=0 disables)
    float color_intensity[4];  // rgb = linear color, w = intensity (<=0 disables)
} Scene3DPointLight;

_Static_assert(sizeof(Scene3DPointLight) == 32u, "Scene3DPointLight must be 32 bytes");

typedef struct Scene3DAtmosphere {
    float sun_dir_intensity[4];     // xyz = sun dir, w = sun intensity
    float sun_color_size[4];        // rgb = linear sun color, w = cos(sun radius)
    float moon_dir_intensity[4];    // xyz = moon dir, w = moon intensity
    float moon_color_stars[4];      // rgb = linear moon color, w = star visibility [0..1]
    float sky_zenith_fog[4];        // rgb = linear sky zenith, w = fog density
    float sky_horizon_exp[4];       // rgb = linear sky horizon, w = exposure
    float ground_ambient_bloom[4];  // rgb = linear ground bounce, w = bloom strength
    float sky_params[4];            // x = sky_enabled (>0.5), y = cloud_coverage, z = cloud_time, w = ambient_scale
} Scene3DAtmosphere;

_Static_assert(sizeof(Scene3DAtmosphere) == 128u, "Scene3DAtmosphere must be 128 bytes");

typedef struct Scene3DVk Scene3DVk;

typedef struct Scene3DVkFns {
    PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties;
    PFN_vkCreateImage CreateImage;
    PFN_vkDestroyImage DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkBindImageMemory BindImageMemory;
    PFN_vkCreateImageView CreateImageView;
    PFN_vkDestroyImageView DestroyImageView;
    PFN_vkCreateSampler CreateSampler;
    PFN_vkDestroySampler DestroySampler;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
    PFN_vkCreateRenderPass CreateRenderPass;
    PFN_vkDestroyRenderPass DestroyRenderPass;
    PFN_vkCreateFramebuffer CreateFramebuffer;
    PFN_vkDestroyFramebuffer DestroyFramebuffer;
    PFN_vkCreateShaderModule CreateShaderModule;
    PFN_vkDestroyShaderModule DestroyShaderModule;
    PFN_vkCreatePipelineLayout CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
    PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines;
    PFN_vkDestroyPipeline DestroyPipeline;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkCmdBeginRenderPass CmdBeginRenderPass;
    PFN_vkCmdEndRenderPass CmdEndRenderPass;
    PFN_vkCmdSetViewport CmdSetViewport;
    PFN_vkCmdSetScissor CmdSetScissor;
    PFN_vkCmdBindPipeline CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets;
    PFN_vkCmdPushConstants CmdPushConstants;
    PFN_vkCmdBindVertexBuffers CmdBindVertexBuffers;
    PFN_vkCmdBindIndexBuffer CmdBindIndexBuffer;
    PFN_vkCmdDrawIndexed CmdDrawIndexed;
    PFN_vkCmdClearAttachments CmdClearAttachments;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage;
    PFN_vkCmdBlitImage CmdBlitImage;
} Scene3DVkFns;

Scene3DVk *scene3d_vk_create(
    VkPhysicalDevice phys_device,
    VkDevice device,
    const VkPhysicalDeviceMemoryProperties *mem_props,
    const Scene3DVkFns *fns,
    PipelineCacheVk *cache);

// Compiles the scene's shaders on threads of its own. Call it once, after every pipeline the
// interface needs: a driver may make one compilation wait for another.
bool scene3d_vk_start_compiling(Scene3DVk *s);

bool scene3d_vk_on_swapchain(
    Scene3DVk *s,
    const VkImageView *color_views,
    uint32_t image_count,
    VkExtent2D extent,
    VkFormat color_format,
    bool encoded);

// Tells the scene how long the GPU worked on a frame and how long after the one
// before it came. A GPU that is too slow then gets a smaller scene; see `render_load.h`.
void scene3d_vk_frame_time(const Scene3DVk *s, float gpu_ms, float interval_ms);

// The size the scene is drawn at.
VkExtent2D scene3d_vk_extent(const Scene3DVk *s);

// True when the scene should have another resolution than its targets do. The caller waits for the
// device and calls `scene3d_vk_on_swapchain` again.
bool scene3d_vk_wants_rescale(const Scene3DVk *s);

// True while the scene waits for its shaders and nothing else would ask for the next frame.
bool scene3d_vk_wants_frame(const Scene3DVk *s);

void scene3d_vk_destroy_swapchain(Scene3DVk *s);
void scene3d_vk_destroy(Scene3DVk *s);

void scene3d_vk_record(
    Scene3DVk *s,
    VkCommandBuffer cmd,
    uint32_t frame_idx,
    uint32_t img_idx,
    uint32_t rot_bits);

// Blood FFI entrypoints (UI thread).
void game_render_set(const Scene3DCamera *cam, const Scene3DInstance *insts, size_t count);
void game_render_set_lights(const Scene3DPointLight *lights, size_t count);
void game_render_set_atmosphere(const Scene3DAtmosphere *atmo);
void game_render_set_scale(float scale);
void game_render_set_lens(float focus, float strength);
void game_render_set_detail(uint32_t step);
uint32_t game_render_detail(void);
void game_render_clear(void);
uint32_t game_render_status(void);
uint32_t game_render_upload_mesh(
    uint32_t slot,
    const Scene3DVertex *verts,
    size_t vcount,
    const uint16_t *indices,
    size_t icount);
void game_render_free_mesh(uint32_t slot);
uint32_t game_render_upload_texture(
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t len);
void game_host_set_content_insets(float top_dp, float bottom_dp);
float game_host_top_inset_dp(void);
float game_host_bottom_inset_dp(void);

#ifdef __cplusplus
}
#endif
