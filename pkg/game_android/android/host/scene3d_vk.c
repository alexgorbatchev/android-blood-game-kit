// Minimal 3D instanced Vulkan 1.1 underlay pass composited beneath Blood's Android UI.
#include "scene3d_vk.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define S3D_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "Pile3D", __VA_ARGS__)
#else
#define S3D_LOGW(...) ((void)0)
#endif

#include "shaders_scene3d_spv.h"

typedef struct S3DVertex {
    float pos[3];
    float nrm[3];
} S3DVertex;

_Static_assert(sizeof(S3DVertex) == 24u, "S3DVertex must be 24 bytes");

typedef struct S3DPushConstants {
    float view_proj[16];
    float eye_and_flags[4];
    float light_dir_amb[4];
} S3DPushConstants;

_Static_assert(sizeof(S3DPushConstants) == 96u, "S3DPushConstants must be 96 bytes");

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

    VkBuffer mesh_vb;
    VkDeviceMemory mesh_vb_mem;
    VkBuffer mesh_ib;
    VkDeviceMemory mesh_ib_mem;
    S3DMeshRange mesh[3];

    VkBuffer inst_vb[SCENE3D_FRAMES];
    VkDeviceMemory inst_mem[SCENE3D_FRAMES];
    Scene3DInstance *inst_mapped[SCENE3D_FRAMES];

    VkPipelineLayout pipeline_layout;
    VkRenderPass render_pass;
    VkPipeline pipeline;
    VkFormat color_format;
    VkFormat depth_format;
    bool encoded;

    VkExtent2D extent;
    VkImage depth_image;
    VkDeviceMemory depth_mem;
    VkImageView depth_view;
    VkFramebuffer *framebuffers;
    uint32_t fb_count;
};

// Frame data written by Blood on the UI thread immediately prior to UI present.
static Scene3DCamera g_cam = {
    .view_proj = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1 },
    .eye = { 0.0f, 10.0f, 20.0f, 0.0f },
    .light_dir = { 0.45f, 0.82f, 0.35f, 1.0f },
    .backdrop = { 0.00518f, 0.00749f, 0.01161f, 1.0f },
};
static Scene3DInstance g_insts[SCENE3D_MAX_INSTANCES];
static uint32_t g_inst_count = 0u;

void game_render_set(const Scene3DCamera *cam, const Scene3DInstance *insts, size_t count) {
    if (cam != NULL) {
        g_cam = *cam;
    }
    if (insts == NULL || count == 0u) {
        g_inst_count = 0u;
        return;
    }
    if (count > SCENE3D_MAX_INSTANCES) count = SCENE3D_MAX_INSTANCES;
    memcpy(g_insts, insts, count * sizeof(Scene3DInstance));
    g_inst_count = (uint32_t)count;
}

void game_render_clear(void) {
    g_inst_count = 0u;
}

static float g_inset_top_dp = 0.0f;
static float g_inset_bottom_dp = 0.0f;

void game_host_set_content_insets(float top_dp, float bottom_dp) {
    g_inset_top_dp = (isfinite(top_dp) && top_dp > 0.0f) ? top_dp : 0.0f;
    g_inset_bottom_dp = (isfinite(bottom_dp) && bottom_dp > 0.0f) ? bottom_dp : 0.0f;
}

float game_host_top_inset_dp(void) {
    return g_inset_top_dp;
}

float game_host_bottom_inset_dp(void) {
    return g_inset_bottom_dp;
}

static uint32_t s3d_pick_mem(const VkPhysicalDeviceMemoryProperties *p, uint32_t bits, VkMemoryPropertyFlags want) {
    uint32_t n = p->memoryTypeCount < VK_MAX_MEMORY_TYPES ? p->memoryTypeCount : VK_MAX_MEMORY_TYPES;
    for (uint32_t i = 0u; i < n; i++) {
        if ((bits & (1u << i)) != 0u && (p->memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

static bool s3d_create_buffer(
    const Scene3DVk *s,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer *out_buf,
    VkDeviceMemory *out_mem,
    void **out_mapped) {
    const VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (s->vk.CreateBuffer(s->device, &bci, NULL, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetBufferMemoryRequirements(s->device, buf, &req);
    uint32_t mt = s3d_pick_mem(
        &s->mem_props,
        req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) {
        s->vk.DestroyBuffer(s->device, buf, NULL);
        return false;
    }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &mem) != VK_SUCCESS) {
        s->vk.DestroyBuffer(s->device, buf, NULL);
        return false;
    }
    if (s->vk.BindBufferMemory(s->device, buf, mem, 0u) != VK_SUCCESS) {
        s->vk.FreeMemory(s->device, mem, NULL);
        s->vk.DestroyBuffer(s->device, buf, NULL);
        return false;
    }
    if (out_mapped != NULL) {
        void *p = NULL;
        if (s->vk.MapMemory(s->device, mem, 0u, size, 0u, &p) != VK_SUCCESS || p == NULL) {
            s->vk.FreeMemory(s->device, mem, NULL);
            s->vk.DestroyBuffer(s->device, buf, NULL);
            return false;
        }
        *out_mapped = p;
    }
    *out_buf = buf;
    *out_mem = mem;
    return true;
}

typedef struct MeshBuilder {
    S3DVertex *verts;
    uint32_t v_len, v_cap;
    uint16_t *inds;
    uint32_t i_len, i_cap;
} MeshBuilder;

static bool mb_push_v(MeshBuilder *mb, float px, float py, float pz, float nx, float ny, float nz) {
    if (mb->v_len >= mb->v_cap) {
        uint32_t cap = mb->v_cap ? mb->v_cap * 2u : 512u;
        S3DVertex *nv = realloc(mb->verts, (size_t)cap * sizeof(S3DVertex));
        if (!nv) return false;
        mb->verts = nv;
        mb->v_cap = cap;
    }
    mb->verts[mb->v_len++] = (S3DVertex){ { px, py, pz }, { nx, ny, nz } };
    return true;
}

static bool mb_push_i(MeshBuilder *mb, uint16_t a, uint16_t b, uint16_t c) {
    if (mb->i_len + 3u > mb->i_cap) {
        uint32_t cap = mb->i_cap ? mb->i_cap * 2u : 1024u;
        while (cap < mb->i_len + 3u) cap *= 2u;
        uint16_t *ni = realloc(mb->inds, (size_t)cap * sizeof(uint16_t));
        if (!ni) return false;
        mb->inds = ni;
        mb->i_cap = cap;
    }
    mb->inds[mb->i_len++] = a;
    mb->inds[mb->i_len++] = b;
    mb->inds[mb->i_len++] = c;
    return true;
}

// Builds unit box [-1,1]^3 with flat face normals (CCW outward in right-handed space).
static bool mb_add_box(MeshBuilder *mb, S3DMeshRange *out) {
    out->vertex_offset = (int32_t)mb->v_len;
    out->first_index = mb->i_len;
    static const float faces[6][15] = {
        // nx,ny,nz,  v0, v1, v2, v3 (CCW looking from outside)
        {  0,  0,  1,  -1,-1, 1,   1,-1, 1,   1, 1, 1,  -1, 1, 1 },
        {  0,  0, -1,   1,-1,-1,  -1,-1,-1,  -1, 1,-1,   1, 1,-1 },
        {  1,  0,  0,   1,-1, 1,   1,-1,-1,   1, 1,-1,   1, 1, 1 },
        { -1,  0,  0,  -1,-1,-1,  -1,-1, 1,  -1, 1, 1,  -1, 1,-1 },
        {  0,  1,  0,  -1, 1, 1,   1, 1, 1,   1, 1,-1,  -1, 1,-1 },
        {  0, -1,  0,  -1,-1,-1,   1,-1,-1,   1,-1, 1,  -1,-1, 1 },
    };
    for (uint32_t f = 0u; f < 6u; f++) {
        uint16_t base = (uint16_t)(f * 4u);
        const float *d = faces[f];
        for (uint32_t c = 0u; c < 4u; c++) {
            if (!mb_push_v(mb, d[3u + c * 3u], d[4u + c * 3u], d[5u + c * 3u], d[0], d[1], d[2])) return false;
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
        float phi = pi * (float)r / (float)rings;
        float y = cosf(phi);
        float sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float theta = 2.0f * pi * (float)s / (float)segs;
            float x = sr * cosf(theta);
            float z = sr * sinf(theta);
            if (!mb_push_v(mb, x, y, z, x, y, z)) return false;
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

// Unit capsule with top hemisphere centered at y=+1 and bottom centered at y=-1.
// Shader expands to any (radius, half_height) smoothly without distorting caps.
static bool mb_add_capsule(MeshBuilder *mb, S3DMeshRange *out) {
    out->vertex_offset = (int32_t)mb->v_len;
    out->first_index = mb->i_len;
    const uint32_t hemi = 6u, segs = 20u;
    const float pi = 3.14159265358979323846f;
    // Top hemisphere: r = 0 (pole +y) .. hemi (equator, y = +1.0)
    for (uint32_t r = 0u; r <= hemi; r++) {
        float phi = 0.5f * pi * (float)r / (float)hemi;
        float ny = cosf(phi);
        float sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float theta = 2.0f * pi * (float)s / (float)segs;
            float nx = sr * cosf(theta);
            float nz = sr * sinf(theta);
            if (!mb_push_v(mb, nx, 1.0f + ny, nz, nx, ny, nz)) return false;
        }
    }
    // Bottom hemisphere: r = 0 (equator, y = -1.0) .. hemi (pole -y)
    for (uint32_t r = 0u; r <= hemi; r++) {
        float phi = 0.5f * pi + 0.5f * pi * (float)r / (float)hemi;
        float ny = cosf(phi);
        float sr = sinf(phi);
        for (uint32_t s = 0u; s <= segs; s++) {
            float theta = 2.0f * pi * (float)s / (float)segs;
            float nx = sr * cosf(theta);
            float nz = sr * sinf(theta);
            if (!mb_push_v(mb, nx, -1.0f + ny, nz, nx, ny, nz)) return false;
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
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM,
    };
    for (uint32_t i = 0u; i < 3u; i++) {
        VkFormatProperties fp;
        s->vk.GetPhysicalDeviceFormatProperties(s->phys_device, candidates[i], &fp);
        if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0u) {
            return candidates[i];
        }
    }
    return VK_FORMAT_D16_UNORM;
}

static bool s3d_ensure_pipeline(Scene3DVk *s, VkFormat color_fmt) {
    if (s->render_pass != VK_NULL_HANDLE && s->pipeline != VK_NULL_HANDLE && s->color_format == color_fmt) {
        return true;
    }
    if (s->pipeline != VK_NULL_HANDLE) {
        s->vk.DestroyPipeline(s->device, s->pipeline, NULL);
        s->pipeline = VK_NULL_HANDLE;
    }
    if (s->render_pass != VK_NULL_HANDLE) {
        s->vk.DestroyRenderPass(s->device, s->render_pass, NULL);
        s->render_pass = VK_NULL_HANDLE;
    }
    const VkAttachmentDescription atts[2] = {
        {
            .format = color_fmt,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        },
        {
            .format = s->depth_format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    const VkAttachmentReference color_ref = { 0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkAttachmentReference depth_ref = { 1u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    const VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1u,
        .pColorAttachments = &color_ref,
        .pDepthStencilAttachment = &depth_ref,
    };
    const VkSubpassDependency deps[2] = {
        {
            .srcSubpass = VK_SUBPASS_EXTERNAL,
            .dstSubpass = 0u,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        },
        {
            .srcSubpass = 0u,
            .dstSubpass = VK_SUBPASS_EXTERNAL,
            .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        },
    };
    const VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 2u,
        .pAttachments = atts,
        .subpassCount = 1u,
        .pSubpasses = &sub,
        .dependencyCount = 2u,
        .pDependencies = deps,
    };
    if (s->vk.CreateRenderPass(s->device, &rpci, NULL, &s->render_pass) != VK_SUCCESS) {
        S3D_LOGW("scene3d CreateRenderPass failed");
        return false;
    }

    const VkShaderModuleCreateInfo vci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_scene3d_vert_spv),
        .pCode = k_scene3d_vert_spv,
    };
    const VkShaderModuleCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(k_scene3d_frag_spv),
        .pCode = k_scene3d_frag_spv,
    };
    VkShaderModule vert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    if (s->vk.CreateShaderModule(s->device, &vci, NULL, &vert) != VK_SUCCESS) return false;
    if (s->vk.CreateShaderModule(s->device, &fci, NULL, &frag) != VK_SUCCESS) {
        s->vk.DestroyShaderModule(s->device, vert, NULL);
        return false;
    }
    const VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
    };
    const VkVertexInputBindingDescription bindings[2] = {
        { 0u, sizeof(S3DVertex), VK_VERTEX_INPUT_RATE_VERTEX },
        { 1u, sizeof(Scene3DInstance), VK_VERTEX_INPUT_RATE_INSTANCE },
    };
    const VkVertexInputAttributeDescription attrs[5] = {
        { 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(S3DVertex, pos) },
        { 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(S3DVertex, nrm) },
        { 2u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, pos) },
        { 3u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, quat) },
        { 4u, 1u, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(Scene3DInstance, scale) },
    };
    const VkPipelineVertexInputStateCreateInfo vi = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 2u, .pVertexBindingDescriptions = bindings,
        .vertexAttributeDescriptionCount = 5u, .pVertexAttributeDescriptions = attrs,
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
    // Right-handed CCW triangles remain CCW in Vulkan's +X right, +Y down framebuffer
    // after the Y-flipped perspective projection.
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
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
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
    s->vk.DestroyShaderModule(s->device, frag, NULL);
    s->vk.DestroyShaderModule(s->device, vert, NULL);
    if (rc != VK_SUCCESS) {
        S3D_LOGW("scene3d CreateGraphicsPipelines failed: %d", (int)rc);
        return false;
    }
    s->color_format = color_fmt;
    return true;
}

Scene3DVk *scene3d_vk_create(
    VkPhysicalDevice phys_device,
    VkDevice device,
    const VkPhysicalDeviceMemoryProperties *mem_props,
    const Scene3DVkFns *fns) {
    Scene3DVk *s = calloc(1u, sizeof(*s));
    if (!s) return NULL;
    s->phys_device = phys_device;
    s->device = device;
    s->mem_props = *mem_props;
    s->vk = *fns;
    s->depth_format = s3d_pick_depth_format(s);

    const VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0u,
        .size = sizeof(S3DPushConstants),
    };
    const VkPipelineLayoutCreateInfo lci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1u,
        .pPushConstantRanges = &pcr,
    };
    if (s->vk.CreatePipelineLayout(device, &lci, NULL, &s->pipeline_layout) != VK_SUCCESS) {
        scene3d_vk_destroy(s);
        return NULL;
    }

    MeshBuilder mb = {0};
    bool ok = mb_add_box(&mb, &s->mesh[SCENE3D_SHAPE_BOX])
           && mb_add_sphere(&mb, &s->mesh[SCENE3D_SHAPE_SPHERE])
           && mb_add_capsule(&mb, &s->mesh[SCENE3D_SHAPE_CAPSULE]);
    void *vb_map = NULL, *ib_map = NULL;
    if (ok) {
        ok = s3d_create_buffer(s, (VkDeviceSize)mb.v_len * sizeof(S3DVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->mesh_vb, &s->mesh_vb_mem, &vb_map)
          && s3d_create_buffer(s, (VkDeviceSize)mb.i_len * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, &s->mesh_ib, &s->mesh_ib_mem, &ib_map);
    }
    if (ok) {
        memcpy(vb_map, mb.verts, (size_t)mb.v_len * sizeof(S3DVertex));
        memcpy(ib_map, mb.inds, (size_t)mb.i_len * sizeof(uint16_t));
        s->vk.UnmapMemory(device, s->mesh_vb_mem);
        s->vk.UnmapMemory(device, s->mesh_ib_mem);
    }
    free(mb.verts);
    free(mb.inds);
    if (!ok) {
        scene3d_vk_destroy(s);
        return NULL;
    }

    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        void *mapped = NULL;
        if (!s3d_create_buffer(s, (VkDeviceSize)SCENE3D_MAX_INSTANCES * sizeof(Scene3DInstance),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &s->inst_vb[i], &s->inst_mem[i], &mapped)) {
            scene3d_vk_destroy(s);
            return NULL;
        }
        s->inst_mapped[i] = (Scene3DInstance *)mapped;
    }
    return s;
}

void scene3d_vk_destroy_swapchain(Scene3DVk *s) {
    if (!s) return;
    if (s->framebuffers) {
        for (uint32_t i = 0u; i < s->fb_count; i++) {
            if (s->framebuffers[i] != VK_NULL_HANDLE) s->vk.DestroyFramebuffer(s->device, s->framebuffers[i], NULL);
        }
        free(s->framebuffers);
        s->framebuffers = NULL;
        s->fb_count = 0u;
    }
    if (s->depth_view != VK_NULL_HANDLE) { s->vk.DestroyImageView(s->device, s->depth_view, NULL); s->depth_view = VK_NULL_HANDLE; }
    if (s->depth_image != VK_NULL_HANDLE) { s->vk.DestroyImage(s->device, s->depth_image, NULL); s->depth_image = VK_NULL_HANDLE; }
    if (s->depth_mem != VK_NULL_HANDLE) { s->vk.FreeMemory(s->device, s->depth_mem, NULL); s->depth_mem = VK_NULL_HANDLE; }
}

bool scene3d_vk_on_swapchain(
    Scene3DVk *s,
    const VkImageView *color_views,
    uint32_t image_count,
    VkExtent2D extent,
    VkFormat color_format,
    bool encoded) {
    if (!s || !color_views || image_count == 0u || extent.width == 0u || extent.height == 0u) return false;
    scene3d_vk_destroy_swapchain(s);
    s->encoded = encoded;
    s->extent = extent;
    if (!s3d_ensure_pipeline(s, color_format)) return false;

    const VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = s->depth_format,
        .extent = { extent.width, extent.height, 1u },
        .mipLevels = 1u,
        .arrayLayers = 1u,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (s->vk.CreateImage(s->device, &ici, NULL, &s->depth_image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    s->vk.GetImageMemoryRequirements(s->device, s->depth_image, &req);
    uint32_t mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = s3d_pick_mem(&s->mem_props, req.memoryTypeBits, 0u);
    if (mt == UINT32_MAX) { scene3d_vk_destroy_swapchain(s); return false; }
    const VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    if (s->vk.AllocateMemory(s->device, &mai, NULL, &s->depth_mem) != VK_SUCCESS ||
        s->vk.BindImageMemory(s->device, s->depth_image, s->depth_mem, 0u) != VK_SUCCESS) {
        scene3d_vk_destroy_swapchain(s);
        return false;
    }
    const VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = s->depth_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = s->depth_format,
        .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .levelCount = 1u, .layerCount = 1u },
    };
    if (s->vk.CreateImageView(s->device, &ivci, NULL, &s->depth_view) != VK_SUCCESS) {
        scene3d_vk_destroy_swapchain(s);
        return false;
    }

    s->framebuffers = calloc(image_count, sizeof(VkFramebuffer));
    if (!s->framebuffers) { scene3d_vk_destroy_swapchain(s); return false; }
    s->fb_count = image_count;
    for (uint32_t i = 0u; i < image_count; i++) {
        const VkImageView atts[2] = { color_views[i], s->depth_view };
        const VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = s->render_pass,
            .attachmentCount = 2u,
            .pAttachments = atts,
            .width = extent.width,
            .height = extent.height,
            .layers = 1u,
        };
        if (s->vk.CreateFramebuffer(s->device, &fbci, NULL, &s->framebuffers[i]) != VK_SUCCESS) {
            scene3d_vk_destroy_swapchain(s);
            return false;
        }
    }
    return true;
}

void scene3d_vk_destroy(Scene3DVk *s) {
    if (!s) return;
    scene3d_vk_destroy_swapchain(s);
    for (uint32_t i = 0u; i < SCENE3D_FRAMES; i++) {
        if (s->inst_mem[i] != VK_NULL_HANDLE) {
            if (s->inst_mapped[i]) s->vk.UnmapMemory(s->device, s->inst_mem[i]);
            s->vk.FreeMemory(s->device, s->inst_mem[i], NULL);
        }
        if (s->inst_vb[i] != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->inst_vb[i], NULL);
    }
    if (s->mesh_ib_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->mesh_ib_mem, NULL);
    if (s->mesh_ib != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->mesh_ib, NULL);
    if (s->mesh_vb_mem != VK_NULL_HANDLE) s->vk.FreeMemory(s->device, s->mesh_vb_mem, NULL);
    if (s->mesh_vb != VK_NULL_HANDLE) s->vk.DestroyBuffer(s->device, s->mesh_vb, NULL);
    if (s->pipeline != VK_NULL_HANDLE) s->vk.DestroyPipeline(s->device, s->pipeline, NULL);
    if (s->render_pass != VK_NULL_HANDLE) s->vk.DestroyRenderPass(s->device, s->render_pass, NULL);
    if (s->pipeline_layout != VK_NULL_HANDLE) s->vk.DestroyPipelineLayout(s->device, s->pipeline_layout, NULL);
    free(s);
}

static float s3d_lin_to_srgb(float l) {
    if (l <= 0.0f) return 0.0f;
    return l <= 0.0031308f ? l * 12.92f : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f;
}

void scene3d_vk_record(
    Scene3DVk *s,
    VkCommandBuffer cmd,
    uint32_t frame_idx,
    uint32_t img_idx,
    uint32_t rot_bits) {
    if (!s || img_idx >= s->fb_count || s->render_pass == VK_NULL_HANDLE || s->pipeline == VK_NULL_HANDLE) return;
    uint32_t fi = frame_idx % SCENE3D_FRAMES;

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
        .renderPass = s->render_pass,
        .framebuffer = s->framebuffers[img_idx],
        .renderArea = { .extent = s->extent },
        .clearValueCount = 2u,
        .pClearValues = clears,
    };
    s->vk.CmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    if (g_inst_count > 0u) {
        // Bucket instances by shape (0=box, 1=sphere, 2=capsule) for 3 instanced draws.
        uint32_t counts[3] = { 0u, 0u, 0u };
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t sh = g_insts[i].shape & 0xFFu;
            if (sh < 3u) counts[sh]++;
        }
        uint32_t offsets[3] = { 0u, counts[0], counts[0] + counts[1] };
        uint32_t cursor[3] = { offsets[0], offsets[1], offsets[2] };
        Scene3DInstance *dst = s->inst_mapped[fi];
        for (uint32_t i = 0u; i < g_inst_count; i++) {
            uint32_t sh = g_insts[i].shape & 0xFFu;
            if (sh < 3u) dst[cursor[sh]++] = g_insts[i];
        }

        const VkViewport vp = { 0.0f, 0.0f, (float)s->extent.width, (float)s->extent.height, 0.0f, 1.0f };
        const VkRect2D sc = { .extent = s->extent };
        s->vk.CmdSetViewport(cmd, 0u, 1u, &vp);
        s->vk.CmdSetScissor(cmd, 0u, 1u, &sc);
        s->vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->pipeline);

        S3DPushConstants pc;
        memcpy(pc.view_proj, g_cam.view_proj, sizeof(pc.view_proj));
        pc.eye_and_flags[0] = g_cam.eye[0];
        pc.eye_and_flags[1] = g_cam.eye[1];
        pc.eye_and_flags[2] = g_cam.eye[2];
        uint32_t flags = (rot_bits & 3u) | (s->encoded ? 4u : 0u);
        memcpy(&pc.eye_and_flags[3], &flags, sizeof(uint32_t));
        memcpy(pc.light_dir_amb, g_cam.light_dir, sizeof(pc.light_dir_amb));
        s->vk.CmdPushConstants(cmd, s->pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0u, sizeof(pc), &pc);

        const VkBuffer vbs[2] = { s->mesh_vb, s->inst_vb[fi] };
        const VkDeviceSize voffs[2] = { 0u, 0u };
        s->vk.CmdBindVertexBuffers(cmd, 0u, 2u, vbs, voffs);
        s->vk.CmdBindIndexBuffer(cmd, s->mesh_ib, 0u, VK_INDEX_TYPE_UINT16);

        for (uint32_t sh = 0u; sh < 3u; sh++) {
            if (counts[sh] == 0u) continue;
            s->vk.CmdDrawIndexed(cmd, s->mesh[sh].index_count, counts[sh],
                s->mesh[sh].first_index, s->mesh[sh].vertex_offset, offsets[sh]);
        }
    }

    s->vk.CmdEndRenderPass(cmd);
}
