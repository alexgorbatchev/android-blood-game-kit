// Instanced Vulkan 1.1 3D underlay renderer with custom indexed meshes,
// per-instance materials/textures, and 1024x1024 PCF directional shadows.
#include "scene3d_vk.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define S3D_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "GameRender3D", __VA_ARGS__)
#else
#define S3D_LOGW(...) ((void)0)
#endif

#include "shaders_scene3d_spv.h"

#define SHADOW_MAP_DIM 2048u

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
    uint32_t width, height;
    uint64_t generation;
} GpuTex;

typedef struct CpuMeshSlot {
    Scene3DVertex *verts;
    uint32_t vcount;
    uint16_t *indices;
    uint32_t icount;
    float max_radius;
    uint64_t generation;
} CpuMeshSlot;

typedef struct CpuTexSlot {
    uint8_t *rgba;
    uint32_t width, height;
    uint64_t generation;
} CpuTexSlot;

typedef struct S3DMeshRange {
    uint32_t first_index;
    uint32_t index_count;
    int32_t vertex_offset;
} S3DMeshRange;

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

    // Textures (slot 0 = 1x1 white, slots 1..15 = custom RGBA8)
    VkSampler linear_sampler;
    VkSampler shadow_sampler;
    VkDescriptorSetLayout frame_set_layout;
    VkDescriptorSetLayout tex_set_layout;
    VkDescriptorPool desc_pool;
    VkDescriptorSet frame_sets[SCENE3D_FRAMES];
    GpuTex textures[SCENE3D_MAX_TEXTURES];

    // Per-frame uniform + instance buffers
    VkBuffer ubo_buf[SCENE3D_FRAMES];
    VkDeviceMemory ubo_mem[SCENE3D_FRAMES];
    FrameUbo *ubo_mapped[SCENE3D_FRAMES];
    VkBuffer inst_vb[SCENE3D_FRAMES];
    VkDeviceMemory inst_mem[SCENE3D_FRAMES];
    Scene3DInstance *inst_mapped[SCENE3D_FRAMES];

    // Shadow map pass
    VkFormat depth_format;
    VkImage shadow_image;
    VkDeviceMemory shadow_mem;
    VkImageView shadow_view;
    VkRenderPass shadow_pass;
    VkFramebuffer shadow_fb;
    VkPipelineLayout shadow_layout;
    VkPipeline shadow_pipeline;
    bool shadow_ready;
    uint64_t shadow_hash;
    bool shadow_valid;

    // Main 3D pass
    VkPipelineLayout pipeline_layout;
    VkRenderPass render_pass;
    VkPipeline sky_pipeline;
    VkPipeline pipeline;
    VkPipeline pipeline_alpha;
    VkFormat color_format;
    bool encoded;

    VkExtent2D extent;
    VkImage depth_image;
    VkDeviceMemory depth_mem;
    VkImageView depth_view;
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
}

uint32_t game_render_upload_mesh(
    uint32_t slot, const Scene3DVertex *verts, size_t vcount, const uint16_t *indices, size_t icount) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES || !verts || !indices ||
        vcount == 0u || icount == 0u || vcount > 65535u || icount > 196608u) {
        return 0u;
    }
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
    free(g_cpu_meshes[slot].indices);
    g_cpu_meshes[slot].verts = vc;
    g_cpu_meshes[slot].vcount = (uint32_t)vcount;
    g_cpu_meshes[slot].indices = ic;
    g_cpu_meshes[slot].icount = (uint32_t)icount;
    g_cpu_meshes[slot].max_radius = sqrtf(max_r2) * 1.05f;
    g_cpu_meshes[slot].generation = ++g_gen_counter;
    return slot;
}

void game_render_free_mesh(uint32_t slot) {
    if (slot < SCENE3D_FIRST_CUSTOM || slot >= SCENE3D_MAX_MESHES) return;
    free(g_cpu_meshes[slot].verts);
    free(g_cpu_meshes[slot].indices);
    g_cpu_meshes[slot] = (CpuMeshSlot){0};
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
    free(g_cpu_tex[slot].rgba);
    g_cpu_tex[slot].rgba = copy;
    g_cpu_tex[slot].width = width;
    g_cpu_tex[slot].height = height;
    g_cpu_tex[slot].generation = ++g_gen_counter;
    return slot;
}

void game_host_set_content_insets(float top_dp, float bottom_dp) {
    g_inset_top_dp = (isfinite(top_dp) && top_dp > 0.0f) ? top_dp : 0.0f;
    g_inset_bottom_dp = (isfinite(bottom_dp) && bottom_dp > 0.0f) ? bottom_dp : 0.0f;
}

float game_host_top_inset_dp(void) { return g_inset_top_dp; }
float game_host_bottom_inset_dp(void) { return g_inset_bottom_dp; }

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

// Compute directional shadow light_vp (column-major, Vulkan Z in [0, 1], Y-down).
static void s3d_build_light_vp(const float light_dir[3], const Scene3DInstance *insts, uint32_t count, float out[16]) {
    float lx = light_dir[0], ly = light_dir[1], lz = light_dir[2];
    float len = sqrtf(lx * lx + ly * ly + lz * lz);
    if (len < 1e-4f) { lx = 0.46f; ly = 0.82f; lz = 0.34f; len = sqrtf(lx * lx + ly * ly + lz * lz); }
    lx /= len; ly /= len; lz /= len;

    // Cover full arena corners (26m radius), expanding smoothly if casters venture farther.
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
    float ex = cx + lx * dist, ey = cy + ly * dist, ez = cz + lz * dist;
    // Forward f = normalize(center - eye) = -L
    float fx = -lx, fy = -ly, fz = -lz;
    float upx = 0.0f, upy = 1.0f, upz = 0.0f;
    if (fabsf(fy) > 0.95f) { upx = 0.0f; upy = 0.0f; upz = 1.0f; }
    // s = normalize(cross(f, up))
    float sx = fy * upz - fz * upy;
    float sy = fz * upx - fx * upz;
    float sz = fx * upy - fy * upx;
    float sl = sqrtf(sx * sx + sy * sy + sz * sz);
    sx /= sl; sy /= sl; sz /= sl;
    // u = cross(s, f)
    float ux = sy * fz - sz * fy;
    float uy = sz * fx - sx * fz;
    float uz = sx * fy - sy * fx;

    // View matrix (column-major)
    float v[16] = {
        sx, ux, -fx, 0.0f,
        sy, uy, -fy, 0.0f,
        sz, uz, -fz, 0.0f,
        -(sx * ex + sy * ey + sz * ez),
        -(ux * ex + uy * ey + uz * ez),
         (fx * ex + fy * ey + fz * ez),
        1.0f,
    };

    // Ortho [-half, half] x [-half, half], z in [1, half * 3.6] -> Vulkan [0, 1], Y flipped
    float zn = 1.0f, zf = half * 3.6f;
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

static bool s3d_init_shadow(Scene3DVk *s) {
    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = s->depth_format,
        .extent = { SHADOW_MAP_DIM, SHADOW_MAP_DIM, 1u },
        .mipLevels = 1u, .arrayLayers = 1u, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (s->vk.CreateImage(s->device, &ici, NULL, &s->shadow_image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, s->shadow_image, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) return false;
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &s->shadow_mem) != VK_SUCCESS ||
        s->vk.BindImageMemory(s->device, s->shadow_image, s->shadow_mem, 0u) != VK_SUCCESS) return false;
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = s->shadow_image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = s->depth_format,
        .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1u, .layerCount = 1u },
    };
    if (s->vk.CreateImageView(s->device, &ivci, NULL, &s->shadow_view) != VK_SUCCESS) return false;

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
            .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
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

    const VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = s->shadow_pass, .attachmentCount = 1u, .pAttachments = &s->shadow_view,
        .width = SHADOW_MAP_DIM, .height = SHADOW_MAP_DIM, .layers = 1u,
    };
    if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->shadow_fb) != VK_SUCCESS) return false;

    const VkPushConstantRange pcr = { VK_SHADER_STAGE_VERTEX_BIT, 0u, 64u };
    const VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u, .pPushConstantRanges = &pcr,
    };
    if (s->vk.CreatePipelineLayout(s->device, &lci, NULL, &s->shadow_layout) != VK_SUCCESS) return false;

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
    VkResult rc = s->vk.CreateGraphicsPipelines(s->device, VK_NULL_HANDLE, 1u, &pci, NULL, &s->shadow_pipeline);
    s->vk.DestroyShaderModule(s->device, vert, NULL);
    if (rc != VK_SUCCESS) return false;
    s->shadow_ready = true;
    return true;
}

static bool s3d_ensure_pipeline(Scene3DVk *s, VkFormat color_fmt) {
    if (s->render_pass != VK_NULL_HANDLE && s->sky_pipeline != VK_NULL_HANDLE &&
        s->pipeline != VK_NULL_HANDLE && s->pipeline_alpha != VK_NULL_HANDLE &&
        s->color_format == color_fmt) return true;
    if (s->sky_pipeline != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->sky_pipeline, NULL); s->sky_pipeline = VK_NULL_HANDLE; }
    if (s->pipeline_alpha != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->pipeline_alpha, NULL); s->pipeline_alpha = VK_NULL_HANDLE; }
    if (s->pipeline != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->pipeline, NULL); s->pipeline = VK_NULL_HANDLE; }
    if (s->render_pass != VK_NULL_HANDLE) { s->vk.DestroyRenderPass(s->device, s->render_pass, NULL); s->render_pass = VK_NULL_HANDLE; }

    const VkAttachmentDescription atts[2] = {
        {
            .format = color_fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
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
    const VkAttachmentReference cref = { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkAttachmentReference dref = { 1u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    const VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1u, .pColorAttachments = &cref,
        .pDepthStencilAttachment = &dref,
    };
    const VkSubpassDependency deps[2] = {
        {
            .srcSubpass = VK_SUBPASS_EXTERNAL, .dstSubpass = 0u,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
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
        .attachmentCount = 2u, .pAttachments = atts,
        .subpassCount = 1u, .pSubpasses = &sub,
        .dependencyCount = 2u, .pDependencies = deps,
    };
    if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->render_pass) != VK_SUCCESS) return false;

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
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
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
    const VkPipelineColorBlendAttachmentState batt = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1u, .pAttachments = &batt,
    };
    const VkGraphicsPipelineCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = &ds,
        .pColorBlendState = &blend, .pDynamicState = &dyn,
        .layout = s->pipeline_layout, .renderPass = s->render_pass,
    };
    VkResult rc = s->vk.CreateGraphicsPipelines(s->device, VK_NULL_HANDLE, 1u, &pci, NULL, &s->pipeline);

    const VkPipelineDepthStencilStateCreateInfo ds_alpha = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    const VkPipelineColorBlendAttachmentState batt_alpha = {
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    const VkPipelineColorBlendStateCreateInfo blend_alpha = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1u, .pAttachments = &batt_alpha,
    };
    const VkGraphicsPipelineCreateInfo pci_alpha = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2u, .pStages = stages,
        .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rast,
        .pMultisampleState = &ms, .pDepthStencilState = &ds_alpha,
        .pColorBlendState = &blend_alpha, .pDynamicState = &dyn,
        .layout = s->pipeline_layout, .renderPass = s->render_pass,
    };
    VkResult rc_alpha = (rc == VK_SUCCESS)
        ? s->vk.CreateGraphicsPipelines(s->device, VK_NULL_HANDLE, 1u, &pci_alpha, NULL, &s->pipeline_alpha)
        : rc;
    s->vk.DestroyShaderModule(s->device, frag, NULL);
    s->vk.DestroyShaderModule(s->device, vert, NULL);

    VkResult rc_sky = VK_ERROR_INITIALIZATION_FAILED;
    if (rc == VK_SUCCESS && rc_alpha == VK_SUCCESS) {
        const VkShaderModuleCreateInfo svci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(k_scene3d_sky_vert_spv), .pCode = k_scene3d_sky_vert_spv,
        };
        const VkShaderModuleCreateInfo sfci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(k_scene3d_sky_frag_spv), .pCode = k_scene3d_sky_frag_spv,
        };
        VkShaderModule svert = VK_NULL_HANDLE, sfrag = VK_NULL_HANDLE;
        if (s->vk.CreateShaderModule(s->device, &svci, NULL, &svert) == VK_SUCCESS &&
            s->vk.CreateShaderModule(s->device, &sfci, NULL, &sfrag) == VK_SUCCESS) {
            const VkPipelineShaderStageCreateInfo sstages[2] = {
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = svert, .pName = "main" },
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = sfrag, .pName = "main" },
            };
            const VkPipelineVertexInputStateCreateInfo svi = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            };
            const VkPipelineRasterizationStateCreateInfo srast = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_NONE,
                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                .lineWidth = 1.0f,
            };
            const VkPipelineDepthStencilStateCreateInfo sds = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = VK_FALSE, .depthWriteEnable = VK_FALSE, .depthCompareOp = VK_COMPARE_OP_ALWAYS,
            };
            const VkGraphicsPipelineCreateInfo spci = {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .stageCount = 2u, .pStages = sstages,
                .pVertexInputState = &svi, .pInputAssemblyState = &ia,
                .pViewportState = &vp, .pRasterizationState = &srast,
                .pMultisampleState = &ms, .pDepthStencilState = &sds,
                .pColorBlendState = &blend, .pDynamicState = &dyn,
                .layout = s->pipeline_layout, .renderPass = s->render_pass,
            };
            rc_sky = s->vk.CreateGraphicsPipelines(s->device, VK_NULL_HANDLE, 1u, &spci, NULL, &s->sky_pipeline);
        }
        if (sfrag != VK_NULL_HANDLE) s->vk.DestroyShaderModule(s->device, sfrag, NULL);
        if (svert != VK_NULL_HANDLE) s->vk.DestroyShaderModule(s->device, svert, NULL);
    }

    if (rc != VK_SUCCESS || rc_alpha != VK_SUCCESS || rc_sky != VK_SUCCESS) {
        if (s->sky_pipeline != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->sky_pipeline, NULL); s->sky_pipeline = VK_NULL_HANDLE; }
        if (s->pipeline != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->pipeline, NULL); s->pipeline = VK_NULL_HANDLE; }
        if (s->pipeline_alpha != VK_NULL_HANDLE) { s->vk.DestroyPipeline(s->device, s->pipeline_alpha, NULL); s->pipeline_alpha = VK_NULL_HANDLE; }
        S3D_LOGW("scene3d pipeline failed: %d / %d / %d", (int)rc, (int)rc_alpha, (int)rc_sky);
        return false;
    }
    s->color_format = color_fmt;
    return true;
}

static void s3d_free_gpu_mesh(const Scene3DVk *s, GpuMesh *gm) {
    if (gm->ib_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gm->ib_mem, NULL);
    if (gm->ib != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gm->ib, NULL);
    if (gm->vb_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gm->vb_mem, NULL);
    if (gm->vb != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gm->vb, NULL);
    *gm = (GpuMesh){0};
}

static void s3d_free_gpu_tex(const Scene3DVk *s, GpuTex *gt) {
    VkDescriptorSet keep_set = gt->set;
    if (gt->stage_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gt->stage_mem, NULL);
    if (gt->stage != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, gt->stage, NULL);
    if (gt->view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, gt->view, NULL);
    if (gt->image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, gt->image, NULL);
    if (gt->mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, gt->mem, NULL);
    *gt = (GpuTex){ .set = keep_set };
}

static bool s3d_sync_tex_slot(Scene3DVk *s, VkCommandBuffer cmd, uint32_t slot, uint32_t w, uint32_t h, const uint8_t *rgba, uint64_t gen) {
    GpuTex *gt = &s->textures[slot];
    if (gt->generation == gen && gt->image != VK_NULL_HANDLE) return true;
    s3d_free_gpu_tex(s, gt);

    VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * 4u;
    void *mapped = NULL;
    if (!s3d_create_buffer(s, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &gt->stage, &gt->stage_mem, &mapped)) return false;
    memcpy(mapped, rgba, (size_t)bytes);
    s->vk.UnmapMemory(s->device, gt->stage_mem);

    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_SRGB,
        .extent = { w, h, 1u }, .mipLevels = 1u, .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (s->vk.CreateImage(s->device, &ici, NULL, &gt->image) != VK_SUCCESS) { s3d_free_gpu_tex(s, gt); return false; }
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, gt->image, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) { s3d_free_gpu_tex(s, gt); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &gt->mem) != VK_SUCCESS ||
        s->vk.BindImageMemory(s->device, gt->image, gt->mem, 0u) != VK_SUCCESS) {
        s3d_free_gpu_tex(s, gt); return false;
    }
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = gt->image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_SRGB,
        .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1u, .layerCount = 1u },
    };
    if (s->vk.CreateImageView(s->device, &ivci, NULL, &gt->view) != VK_SUCCESS) {
        s3d_free_gpu_tex(s, gt); return false;
    }

    const VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0u, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = gt->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &to_dst);

    const VkBufferImageCopy region = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u },
        .imageExtent = { w, h, 1u },
    };
    s->vk.CmdCopyBufferToImage(cmd, gt->stage, gt->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &region);

    const VkImageMemoryBarrier to_read = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = gt->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u },
    };
    s->vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0u, 0u, NULL, 0u, NULL, 1u, &to_read);

    const VkDescriptorImageInfo dii = {
        .sampler = s->linear_sampler, .imageView = gt->view,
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

static void s3d_sync_resources(Scene3DVk *s, VkCommandBuffer cmd) {
    // Ensure default 1x1 white texture at slot 0 is uploaded
    static const uint8_t k_white[4] = { 255u, 255u, 255u, 255u };
    (void)s3d_sync_tex_slot(s, cmd, 0u, 1u, 1u, k_white, 1u);

    for (uint32_t t = 1u; t < SCENE3D_MAX_TEXTURES; t++) {
        if (g_cpu_tex[t].rgba && g_cpu_tex[t].generation != s->textures[t].generation) {
            (void)s3d_sync_tex_slot(s, cmd, t, g_cpu_tex[t].width, g_cpu_tex[t].height,
                g_cpu_tex[t].rgba, g_cpu_tex[t].generation);
        }
    }
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) {
        CpuMeshSlot *cm = &g_cpu_meshes[m];
        GpuMesh *gm = &s->custom_meshes[m];
        if (cm->generation == gm->generation) continue;
        s3d_free_gpu_mesh(s, gm);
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

Scene3DVk *scene3d_vk_create(
    VkPhysicalDevice phys_device, VkDevice device,
    const VkPhysicalDeviceMemoryProperties *mem_props, const Scene3DVkFns *fns) {
    Scene3DVk *s = calloc(1u, sizeof(*s));
    if (!s) return NULL;
    s->phys_device = phys_device; s->device = device; s->mem_props = *mem_props; s->vk = *fns;
    s->depth_format = s3d_pick_depth_format(s);

    // Samplers
    const VkSamplerCreateInfo lsci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
    };
    const VkSamplerCreateInfo ssci = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
    };
    if (s->vk.CreateSampler(device, &lsci, NULL, &s->linear_sampler) != VK_SUCCESS ||
        s->vk.CreateSampler(device, &ssci, NULL, &s->shadow_sampler) != VK_SUCCESS) {
        scene3d_vk_destroy(s); return NULL;
    }

    // Descriptor layouts: set 0 (UBO + shadow map), set 1 (albedo texture)
    const VkDescriptorSetLayoutBinding fbinds[2] = {
        { 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        { 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
    };
    const VkDescriptorSetLayoutCreateInfo flci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2u, .pBindings = fbinds,
    };
    const VkDescriptorSetLayoutBinding tbind = {
        0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1u, VK_SHADER_STAGE_FRAGMENT_BIT, NULL,
    };
    const VkDescriptorSetLayoutCreateInfo tlci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1u, .pBindings = &tbind,
    };
    if (s->vk.CreateDescriptorSetLayout(device, &flci, NULL, &s->frame_set_layout) != VK_SUCCESS ||
        s->vk.CreateDescriptorSetLayout(device, &tlci, NULL, &s->tex_set_layout) != VK_SUCCESS) {
        scene3d_vk_destroy(s); return NULL;
    }

    const VkDescriptorSetLayout layouts[2] = { s->frame_set_layout, s->tex_set_layout };
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2u, .pSetLayouts = layouts,
    };
    if (s->vk.CreatePipelineLayout(device, &plci, NULL, &s->pipeline_layout) != VK_SUCCESS) {
        scene3d_vk_destroy(s); return NULL;
    }

    const VkDescriptorPoolSize psizes[2] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, SCENE3D_FRAMES },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SCENE3D_FRAMES + SCENE3D_MAX_TEXTURES },
    };
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = SCENE3D_FRAMES + SCENE3D_MAX_TEXTURES,
        .poolSizeCount = 2u, .pPoolSizes = psizes,
    };
    if (s->vk.CreateDescriptorPool(device, &dpci, NULL, &s->desc_pool) != VK_SUCCESS) {
        scene3d_vk_destroy(s); return NULL;
    }

    // Shadow map pass
    if (!s3d_init_shadow(s)) {
        S3D_LOGW("shadow map init failed; running without shadows");
        s->shadow_ready = false;
    }

    // Allocate descriptor sets + per-frame UBO & instance buffers
    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        void *um = NULL, *im = NULL;
        if (!s3d_create_buffer(s, sizeof(FrameUbo), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &s->ubo_buf[i], &s->ubo_mem[i], &um) ||
            !s3d_create_buffer(s, (VkDeviceSize)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->inst_vb[i], &s->inst_mem[i], &im)) {
            scene3d_vk_destroy(s); return NULL;
        }
        s->ubo_mapped[i] = (FrameUbo *)um;
        s->inst_mapped[i] = (Scene3DInstance *)im;

        const VkDescriptorSetAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->frame_set_layout,
        };
        if (s->vk.AllocateDescriptorSets(device, &ai, &s->frame_sets[i]) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
        const VkDescriptorBufferInfo dbi = { s->ubo_buf[i], 0u, sizeof(FrameUbo) };
        const VkDescriptorImageInfo dii = { s->shadow_sampler, s->shadow_view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        const VkWriteDescriptorSet wrs[2] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->frame_sets[i], .dstBinding = 0u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &dbi,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = s->frame_sets[i], .dstBinding = 1u, .descriptorCount = 1u,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii,
            },
        };
        s->vk.UpdateDescriptorSets(device, s->shadow_ready ? 2u : 1u, wrs, 0u, NULL);
    }

    for (uint32_t t = 0u; t < SCENE3D_MAX_TEXTURES; t++) {
        const VkDescriptorSetAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = s->desc_pool, .descriptorSetCount = 1u, .pSetLayouts = &s->tex_set_layout,
        };
        if (s->vk.AllocateDescriptorSets(device, &ai, &s->textures[t].set) != VK_SUCCESS) {
            scene3d_vk_destroy(s); return NULL;
        }
    }

    // Built-in Box, Sphere, Capsule meshes
    MeshBuilder mb = {0};
    bool ok = mb_add_box(&mb, &s->builtin[SCENE3D_SHAPE_BOX])
           && mb_add_sphere(&mb, &s->builtin[SCENE3D_SHAPE_SPHERE])
           && mb_add_capsule(&mb, &s->builtin[SCENE3D_SHAPE_CAPSULE]);
    void *vb_map = NULL, *ib_map = NULL;
    if (ok) {
        ok = s3d_create_buffer(s, (VkDeviceSize)mb.v_len * sizeof(Scene3DVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->builtin_vb, &s->builtin_vb_mem, &vb_map)
          && s3d_create_buffer(s, (VkDeviceSize)mb.i_len * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &s->builtin_ib, &s->builtin_ib_mem, &ib_map);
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

void scene3d_vk_destroy_swapchain(Scene3DVk *s) {
    if (!s) return;
    if (s->framebuffers) {
        for (uint32_t i = 0u; i < s->fb_count; i++) {
            if (s->framebuffers[i] != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->framebuffers[i], NULL);
        }
        free(s->framebuffers); s->framebuffers = NULL; s->fb_count = 0u;
    }
    if (s->depth_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->depth_view, NULL); s->depth_view = VK_NULL_HANDLE; }
    if (s->depth_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->depth_image, NULL); s->depth_image = VK_NULL_HANDLE; }
    if (s->depth_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->depth_mem, NULL); s->depth_mem = VK_NULL_HANDLE; }
}

bool scene3d_vk_on_swapchain(
    Scene3DVk *s, const VkImageView *color_views, uint32_t image_count,
    VkExtent2D extent, VkFormat color_format, bool encoded) {
    if (!s || !color_views || image_count == 0u || extent.width == 0u || extent.height == 0u) return false;
    scene3d_vk_destroy_swapchain(s);
    s->encoded = encoded; s->extent = extent;
    if (!s3d_ensure_pipeline(s, color_format)) return false;

    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = s->depth_format,
        .extent = { extent.width, extent.height, 1u }, .mipLevels = 1u, .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (s->vk.CreateImage(s->device, &ici, NULL, &s->depth_image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, s->depth_image, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) { scene3d_vk_destroy_swapchain(s); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &s->depth_mem) != VK_SUCCESS ||
        s->vk.BindImageMemory(s->device, s->depth_image, s->depth_mem, 0u) != VK_SUCCESS) {
        scene3d_vk_destroy_swapchain(s); return false;
    }
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = s->depth_image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = s->depth_format,
        .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1u, .layerCount = 1u },
    };
    if (s->vk.CreateImageView(s->device, &ivci, NULL, &s->depth_view) != VK_SUCCESS) {
        scene3d_vk_destroy_swapchain(s); return false;
    }

    s->framebuffers = calloc(image_count, sizeof(VkFramebuffer));
    if (!s->framebuffers) { scene3d_vk_destroy_swapchain(s); return false; }
    s->fb_count = image_count;
    for (uint32_t i = 0u; i < image_count; i++) {
        const VkImageView atts[2] = { color_views[i], s->depth_view };
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->render_pass, .attachmentCount = 2u, .pAttachments = atts,
            .width = extent.width, .height = extent.height, .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->framebuffers[i]) != VK_SUCCESS) {
            scene3d_vk_destroy_swapchain(s); return false;
        }
    }
    return true;
}

void scene3d_vk_destroy(Scene3DVk *s) {
    if (!s) return;
    scene3d_vk_destroy_swapchain(s);
    for (uint32_t m = SCENE3D_FIRST_CUSTOM; m < SCENE3D_MAX_MESHES; m++) s3d_free_gpu_mesh(s, &s->custom_meshes[m]);
    for (uint32_t t = 0u; t < SCENE3D_MAX_TEXTURES; t++) s3d_free_gpu_tex(s, &s->textures[t]);
    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        if (s->inst_mem[i] != VK_NULL_HANDLE) {
            if (s->inst_mapped[i]) s->vk.UnmapMemory(s->device, s->inst_mem[i]);
            s->vk.FreeMemory(s->device, s->inst_mem[i], NULL);
        }
        if (s->inst_vb[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->inst_vb[i], NULL);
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
    if (s->shadow_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->shadow_pipeline, NULL);
    if (s->shadow_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->shadow_layout, NULL);
    if (s->shadow_fb != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->shadow_fb, NULL);
    if (s->shadow_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->shadow_pass, NULL);
    if (s->shadow_view != VK_NULL_HANDLE) s->vk.DestroyImageView(s->device, s->shadow_view, NULL);
    if (s->shadow_image != VK_NULL_HANDLE) s->vk.DestroyImage(s->device, s->shadow_image, NULL);
    if (s->shadow_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->shadow_mem, NULL);
    if (s->sky_pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->sky_pipeline, NULL);
    if (s->pipeline_alpha != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline_alpha, NULL);
    if (s->pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline, NULL);
    if (s->render_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->render_pass, NULL);
    if (s->pipeline_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->pipeline_layout, NULL);
    if (s->desc_pool != VK_NULL_HANDLE) s->vk.DestroyDescriptorPool(s->device, s->desc_pool, NULL);
    if (s->tex_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->tex_set_layout, NULL);
    if (s->frame_set_layout != VK_NULL_HANDLE) s->vk.DestroyDescriptorSetLayout(s->device, s->frame_set_layout, NULL);
    if (s->shadow_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->shadow_sampler, NULL);
    if (s->linear_sampler != VK_NULL_HANDLE) s->vk.DestroySampler(s->device, s->linear_sampler, NULL);
    free(s);
}

static float s3d_lin_to_srgb(float l) {
    if (l <= 0.0f) return 0.0f;
    return l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
}

static void s3d_draw_mesh_range(
    const Scene3DVk *s, VkCommandBuffer cmd, uint32_t fi,
    uint32_t mesh_slot, uint32_t first_inst, uint32_t count) {
    if (count == 0u) return;
    if (mesh_slot < SCENE3D_FIRST_CUSTOM) {
        const VkBuffer vbs[2] = { s->builtin_vb, s->inst_vb[fi] };
        const VkDeviceSize voffs[2] = { 0u, 0u };
        s->vk.CmdBindVertexBuffers(cmd, 0u, 2u, vbs, voffs);
        s->vk.CmdBindIndexBuffer(cmd, s->builtin_ib, 0u, VK_INDEX_TYPE_UINT16);
        s->vk.CmdDrawIndexed(cmd, s->builtin[mesh_slot].index_count, count,
            s->builtin[mesh_slot].first_index, s->builtin[mesh_slot].vertex_offset, first_inst);
    } else if (mesh_slot < SCENE3D_MAX_MESHES && s->custom_meshes[mesh_slot].index_count > 0u) {
        const GpuMesh *gm = &s->custom_meshes[mesh_slot];
        const VkBuffer vbs[2] = { gm->vb, s->inst_vb[fi] };
        const VkDeviceSize voffs[2] = { 0u, 0u };
        s->vk.CmdBindVertexBuffers(cmd, 0u, 2u, vbs, voffs);
        s->vk.CmdBindIndexBuffer(cmd, gm->ib, 0u, VK_INDEX_TYPE_UINT16);
        s->vk.CmdDrawIndexed(cmd, gm->index_count, count, 0u, 0, first_inst);
    }
}

static uint64_t s3d_fnv_bytes(uint64_t h, const void *ptr, size_t n) {
    const uint8_t *b = (const uint8_t *)ptr;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)b[i];
        h *= 1099511628211uLL;
    }
    return h;
}

static uint64_t s3d_shadow_scene_hash(
    bool want_shadows,
    const float light_dir[4],
    const Scene3DInstance *insts,
    uint32_t count,
    const Scene3DVk *s) {
    uint64_t h = 14695981039346656037uLL;
    uint32_t flag = want_shadows ? 1u : 0u;
    h = s3d_fnv_bytes(h, &flag, sizeof(flag));
    if (!want_shadows) return h;
    h = s3d_fnv_bytes(h, light_dir, sizeof(float) * 3u);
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

typedef struct S3DAlphaSortItem {
    uint32_t src_idx;
    float dist2;
} S3DAlphaSortItem;

static void s3d_sort_alpha_desc(S3DAlphaSortItem *items, uint32_t n) {
    // Heapsort ascending into min-heap -> extracts descending (farthest first)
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

static bool s3d_invert_mat4(const float m[16], float out[16]) {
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

void scene3d_vk_record(
    Scene3DVk *s, VkCommandBuffer cmd, uint32_t frame_idx, uint32_t img_idx, uint32_t rot_bits) {
    if (!s || img_idx >= s->fb_count || s->render_pass == VK_NULL_HANDLE ||
        s->sky_pipeline == VK_NULL_HANDLE || s->pipeline == VK_NULL_HANDLE ||
        s->pipeline_alpha == VK_NULL_HANDLE) return;
    uint32_t fi = frame_idx % SCENE3D_FRAMES;

    s3d_sync_resources(s, cmd);

    S3DFrustum frustum;
    s3d_extract_frustum(g_cam.view_proj, &frustum);

    // Partition instances with CPU view-frustum culling:
    // Each opaque mesh bucket stores visible instances first (drawn in main + shadow passes),
    // followed by off-frustum shadow casters (drawn ONLY in shadow pass so shadows never pop).
    // Alpha-blended instances are frustum-culled and sorted back-to-front.
    uint32_t vis_opaque_counts[SCENE3D_MAX_MESHES] = {0};
    uint32_t culled_shadow_counts[SCENE3D_MAX_MESHES] = {0};
    static uint8_t inst_vis[SCENE3D_MAX_INSTANCES];
    static S3DAlphaSortItem alpha_items[SCENE3D_MAX_INSTANCES];
    uint32_t alpha_count = 0u;
    for (uint32_t i = 0u; i < g_inst_count; i++) {
        uint32_t m = g_insts[i].shape & 0xFFu;
        if (m >= SCENE3D_MAX_MESHES) { inst_vis[i] = 0u; continue; }
        bool vis = s3d_instance_visible(&frustum, &g_insts[i]);
        inst_vis[i] = vis ? 1u : 0u;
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
    Scene3DInstance *dst = s->inst_mapped[fi];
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
        s3d_sort_alpha_desc(alpha_items, alpha_count);
    }
    for (uint32_t i = 0u; i < alpha_count; i++) {
        dst[opaque_total + i] = g_insts[alpha_items[i].src_idx];
    }

    bool draw_sky = g_atmo.sky_params[0] > 0.5f;
    bool want_shadows = s->shadow_ready && g_cam.eye[3] > 0.5f;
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
    s3d_build_light_vp(shadow_light_dir, g_insts, g_inst_count, light_vp);

    // 1. Directional Shadow Map Pass (opaque casters only; skip when unchanged)
    if (s->shadow_ready) {
        uint64_t shash = s3d_shadow_scene_hash(want_shadows, shadow_light_dir, g_insts, g_inst_count, s);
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
                s->vk.CmdPushConstants(cmd, s->shadow_layout, VK_SHADER_STAGE_VERTEX_BIT, 0u, 64u, light_vp);
                for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                    if (total_opaque_counts[m] == 0u) continue;
                    uint32_t run_start = 0u, run_len = 0u;
                    for (uint32_t k = 0u; k < total_opaque_counts[m]; k++) {
                        bool casts = (dst[opaque_offsets[m] + k].shape & SCENE3D_FLAG_CAST_SHADOW) != 0u;
                        if (casts) {
                            if (run_len == 0u) run_start = opaque_offsets[m] + k;
                            run_len++;
                        } else if (run_len > 0u) {
                            s3d_draw_mesh_range(s, cmd, fi, m, run_start, run_len);
                            run_len = 0u;
                        }
                    }
                    if (run_len > 0u) s3d_draw_mesh_range(s, cmd, fi, m, run_start, run_len);
                }
            }
            s->vk.CmdEndRenderPass(cmd);
            s->shadow_hash = shash;
            s->shadow_valid = true;
        }
    }

    // Update Frame UBO
    FrameUbo ubo;
    memset(&ubo, 0, sizeof(ubo));
    memcpy(ubo.view_proj, g_cam.view_proj, sizeof(ubo.view_proj));
    (void)s3d_invert_mat4(g_cam.view_proj, ubo.inv_view_proj);
    memcpy(ubo.light_vp, light_vp, sizeof(ubo.light_vp));
    ubo.eye_and_flags[0] = g_cam.eye[0];
    ubo.eye_and_flags[1] = g_cam.eye[1];
    ubo.eye_and_flags[2] = g_cam.eye[2];
    uint32_t flags = (rot_bits & 3u)
        | (s->encoded ? 4u : 0u)
        | (want_shadows ? 8u : 0u)
        | (shadow_is_moon ? 16u : 0u);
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
    *s->ubo_mapped[fi] = ubo;

    // 2. Main Color + Depth 3D Pass (Sky -> Opaque -> Alpha-Blended)
    float bg[4] = { g_cam.backdrop[0], g_cam.backdrop[1], g_cam.backdrop[2], 1.0f };
    if (s->encoded) {
        bg[0] = s3d_lin_to_srgb(bg[0]);
        bg[1] = s3d_lin_to_srgb(bg[1]);
        bg[2] = s3d_lin_to_srgb(bg[2]);
    }
    const VkClearValue clears[2] = {
        { .color = { .float32 = { bg[0], bg[1], bg[2], 1.0f } } },
        { .depthStencil = { 1.0f, 0u } },
    };
    const VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = s->render_pass, .framebuffer = s->framebuffers[img_idx],
        .renderArea = { .extent = s->extent },
        .clearValueCount = 2u, .pClearValues = clears,
    };
    s->vk.CmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    if (draw_sky || vis_opaque_total > 0u || alpha_count > 0u) {
        const VkViewport vp = { 0.0f, 0.0f, (float)s->extent.width, (float)s->extent.height, 0.0f, 1.0f };
        const VkRect2D sc = { .extent = s->extent };
        s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
        s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
        s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_layout,
            0u, 1u, &s->frame_sets[fi], 0u, NULL);

        if (draw_sky) {
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->sky_pipeline);
            // builtin_ib starts with indices {0, 1, 2} from box face 0, driving gl_VertexIndex 0..2
            s->vk.CmdBindIndexBuffer(cmd, s->builtin_ib, 0u, VK_INDEX_TYPE_UINT16);
            s->vk.CmdDrawIndexed(cmd, 3u, 1u, 0u, 0, 0u);
        }

        uint32_t bound_tex = UINT32_MAX;
        if (vis_opaque_total > 0u) {
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline);
            for (uint32_t m = 0u; m < SCENE3D_MAX_MESHES; m++) {
                if (vis_opaque_counts[m] == 0u) continue;
                uint32_t k = 0u;
                while (k < vis_opaque_counts[m]) {
                    uint32_t tex = (dst[opaque_offsets[m] + k].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                    if (tex >= SCENE3D_MAX_TEXTURES || s->textures[tex].image == VK_NULL_HANDLE) tex = 0u;
                    uint32_t run = 1u;
                    while (k + run < vis_opaque_counts[m]) {
                        uint32_t nt = (dst[opaque_offsets[m] + k + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                        if (nt >= SCENE3D_MAX_TEXTURES || s->textures[nt].image == VK_NULL_HANDLE) nt = 0u;
                        if (nt != tex) break;
                        run++;
                    }
                    if (bound_tex != tex) {
                        s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_layout,
                            1u, 1u, &s->textures[tex].set, 0u, NULL);
                        bound_tex = tex;
                    }
                    s3d_draw_mesh_range(s, cmd, fi, m, opaque_offsets[m] + k, run);
                    k += run;
                }
            }
        }

        if (alpha_count > 0u) {
            s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_alpha);
            uint32_t i = 0u;
            while (i < alpha_count) {
                uint32_t m = dst[opaque_total + i].shape & 0xFFu;
                uint32_t tex = (dst[opaque_total + i].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                if (tex >= SCENE3D_MAX_TEXTURES || s->textures[tex].image == VK_NULL_HANDLE) tex = 0u;
                uint32_t run = 1u;
                while (i + run < alpha_count) {
                    uint32_t nm = dst[opaque_total + i + run].shape & 0xFFu;
                    uint32_t nt = (dst[opaque_total + i + run].shape >> SCENE3D_TEX_SHIFT) & SCENE3D_TEX_MASK;
                    if (nt >= SCENE3D_MAX_TEXTURES || s->textures[nt].image == VK_NULL_HANDLE) nt = 0u;
                    if (nm != m || nt != tex) break;
                    run++;
                }
                if (bound_tex != tex) {
                    s->vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline_layout,
                        1u, 1u, &s->textures[tex].set, 0u, NULL);
                    bound_tex = tex;
                }
                s3d_draw_mesh_range(s, cmd, fi, m, opaque_total + i, run);
                i += run;
            }
        }
    }
    s->vk.CmdEndRenderPass(cmd);
}
