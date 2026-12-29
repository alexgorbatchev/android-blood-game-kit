// Compiled shaders kept on disk between launches, so that only the first start after an install or
// update has to compile them.
#pragma once

#include <stdbool.h>

#ifndef VK_USE_PLATFORM_ANDROID_KHR
#define VK_USE_PLATFORM_ANDROID_KHR
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

typedef struct PipelineCacheVk PipelineCacheVk;

typedef struct PipelineCacheFns {
    PFN_vkCreatePipelineCache CreatePipelineCache;
    PFN_vkDestroyPipelineCache DestroyPipelineCache;
    PFN_vkGetPipelineCacheData GetPipelineCacheData;
} PipelineCacheFns;

// `dir` may be NULL or empty: the cache then lives only as long as the device. Never fails harder
// than returning NULL, which every function below accepts.
PipelineCacheVk *pipeline_cache_open(
    VkDevice device, const VkPhysicalDeviceProperties *props, const PipelineCacheFns *fns, const char *dir);

VkPipelineCache pipeline_cache_handle(const PipelineCacheVk *c);

// Writes what was compiled since the last write. Any thread may call it while others compile.
void pipeline_cache_save(PipelineCacheVk *c);

// Call before the device goes, with nothing compiling any more.
void pipeline_cache_close(PipelineCacheVk *c);
