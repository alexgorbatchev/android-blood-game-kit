#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "pipeline_cache_vk.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PIPELINE_CACHE_MAGIC     0x31435042u // "BPC1"
#define PIPELINE_CACHE_MAX_BYTES (64u << 20)

// A driver may crash on data it did not write, so the file names its driver and carries a checksum.
typedef struct PipelineCacheHeader {
    uint32_t magic, vendor, device, driver;
    uint8_t uuid[VK_UUID_SIZE];
    uint64_t size, sum;
} PipelineCacheHeader;

struct PipelineCacheVk {
    VkDevice device;
    PipelineCacheFns fns;
    VkPipelineCache cache;
    PipelineCacheHeader id;
    size_t saved_size;
    pthread_mutex_t mu;
    char path[512];
};

static uint64_t cache_sum(const uint8_t *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325uLL;
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x100000001b3uLL;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001b3uLL;
    return h;
}

static bool cache_read_all(int fd, void *out, size_t n) {
    for (size_t at = 0u; at < n;) {
        ssize_t got = read(fd, (uint8_t *)out + at, n - at);
        if (got <= 0) return false;
        at += (size_t)got;
    }
    return true;
}

static bool cache_write_all(int fd, const void *p, size_t n) {
    for (size_t at = 0u; at < n;) {
        ssize_t put = write(fd, (const uint8_t *)p + at, n - at);
        if (put <= 0) return false;
        at += (size_t)put;
    }
    return true;
}

static uint8_t *cache_load(PipelineCacheVk *c, size_t *out_size) {
    int fd = open(c->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    PipelineCacheHeader h;
    uint8_t *data = NULL;
    if (cache_read_all(fd, &h, sizeof(h)) && h.magic == c->id.magic && h.vendor == c->id.vendor &&
        h.device == c->id.device && h.driver == c->id.driver &&
        memcmp(h.uuid, c->id.uuid, sizeof(h.uuid)) == 0 && h.size > 0u && h.size <= PIPELINE_CACHE_MAX_BYTES) {
        data = malloc((size_t)h.size);
        if (data != NULL && (!cache_read_all(fd, data, (size_t)h.size) || cache_sum(data, (size_t)h.size) != h.sum)) {
            free(data);
            data = NULL;
        }
    }
    close(fd);
    if (data == NULL) {
        (void)unlink(c->path);
        return NULL;
    }
    *out_size = (size_t)h.size;
    return data;
}

PipelineCacheVk *pipeline_cache_open(
    VkDevice device, const VkPhysicalDeviceProperties *props, const PipelineCacheFns *fns, const char *dir) {
    if (device == VK_NULL_HANDLE || props == NULL || fns == NULL || fns->CreatePipelineCache == NULL ||
        fns->DestroyPipelineCache == NULL || fns->GetPipelineCacheData == NULL) return NULL;
    PipelineCacheVk *c = calloc(1u, sizeof(*c));
    if (c == NULL) return NULL;
    c->device = device;
    c->fns = *fns;
    c->id = (PipelineCacheHeader){
        .magic = PIPELINE_CACHE_MAGIC, .vendor = props->vendorID,
        .device = props->deviceID, .driver = props->driverVersion,
    };
    memcpy(c->id.uuid, props->pipelineCacheUUID, sizeof(c->id.uuid));
    pthread_mutex_init(&c->mu, NULL);

    uint8_t *data = NULL;
    size_t size = 0u;
    if (dir != NULL && dir[0] != '\0') {
        (void)mkdir(dir, 0700);
        int n = snprintf(c->path, sizeof(c->path), "%s/pipelines.bin", dir);
        if (n <= 0 || (size_t)n >= sizeof(c->path)) c->path[0] = '\0';
        else data = cache_load(c, &size);
    }
    VkPipelineCacheCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, .initialDataSize = size, .pInitialData = data,
    };
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkResult rc = c->fns.CreatePipelineCache(device, &ci, NULL, &cache);
    if (rc != VK_SUCCESS && data != NULL) {
        ci.initialDataSize = 0u;
        ci.pInitialData = NULL;
        size = 0u;
        cache = VK_NULL_HANDLE;
        rc = c->fns.CreatePipelineCache(device, &ci, NULL, &cache);
    }
    free(data);
    if (rc != VK_SUCCESS) {
        pthread_mutex_destroy(&c->mu);
        free(c);
        return NULL;
    }
    c->cache = cache;
    c->saved_size = size;
    return c;
}

VkPipelineCache pipeline_cache_handle(const PipelineCacheVk *c) { return c != NULL ? c->cache : VK_NULL_HANDLE; }

void pipeline_cache_save(PipelineCacheVk *c) {
    if (c == NULL || c->path[0] == '\0') return;
    pthread_mutex_lock(&c->mu);
    size_t size = 0u;
    uint8_t *data = NULL;
    if (c->fns.GetPipelineCacheData(c->device, c->cache, &size, NULL) == VK_SUCCESS &&
        size > 0u && size <= PIPELINE_CACHE_MAX_BYTES && size != c->saved_size && (data = malloc(size)) != NULL &&
        c->fns.GetPipelineCacheData(c->device, c->cache, &size, data) == VK_SUCCESS) {
        PipelineCacheHeader h = c->id;
        h.size = size;
        h.sum = cache_sum(data, size);
        char tmp[sizeof(c->path) + 8u];
        snprintf(tmp, sizeof(tmp), "%s.new", c->path);
        int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd >= 0) {
            bool ok = cache_write_all(fd, &h, sizeof(h)) && cache_write_all(fd, data, size);
            ok = close(fd) == 0 && ok;
            if (ok && rename(tmp, c->path) == 0) c->saved_size = size;
            else (void)unlink(tmp);
        }
    }
    free(data);
    pthread_mutex_unlock(&c->mu);
}

void pipeline_cache_close(PipelineCacheVk *c) {
    if (c == NULL) return;
    pipeline_cache_save(c);
    c->fns.DestroyPipelineCache(c->device, c->cache, NULL);
    pthread_mutex_destroy(&c->mu);
    free(c);
}
