// Turns an uploaded picture into the square mip chain of a material layer. Kept apart from the
// renderer so that it runs on worker threads and in host tests.
//
// Every mip is made from the one before it, so the chain is built in ordinary memory. Mapped GPU
// memory is uncached on some phones: reading it back there made one start take over a second longer.
#ifndef BLOOD_KIT_PBR_MIPS_H
#define BLOOD_KIT_PBR_MIPS_H

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PBR_TEX_DIM  512u
#define PBR_TEX_MIPS 10u

// Texels before mip `mip`; with PBR_TEX_MIPS, the texels of the whole chain.
static size_t pbr_mip_texels(uint32_t mip) {
    size_t texels = 0u;
    for (uint32_t m = 0u; m < mip; m++) texels += (size_t)(PBR_TEX_DIM >> m) * (PBR_TEX_DIM >> m);
    return texels;
}

static float g_pbr_srgb_to_lin[256];
static pthread_once_t g_pbr_srgb_once = PTHREAD_ONCE_INIT;

static void pbr_init_srgb(void) {
    for (uint32_t i = 0u; i < 256u; i++) {
        const float c = (float)i / 255.0f;
        g_pbr_srgb_to_lin[i] = c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
    }
}

static uint8_t pbr_lin_to_srgb(float lin) {
    if (lin <= 0.0f) return 0u;
    if (lin >= 1.0f) return 255u;
    const float v = lin <= 0.0031308f ? lin * 12.92f : 1.055f * powf(lin, 1.0f / 2.4f) - 0.055f;
    return (uint8_t)(v * 255.0f + 0.5f);
}

static void pbr_resample(
    const uint8_t *src, uint32_t sw, uint32_t sh,
    uint8_t *dst, uint32_t dw, uint32_t dh) {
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

// The chain of a `w` by `h` RGBA8 picture, or NULL without memory. The caller frees it.
static uint8_t *pbr_build_chain(const uint8_t *rgba, uint32_t w, uint32_t h, bool is_srgb) {
    uint8_t *chain = malloc(pbr_mip_texels(PBR_TEX_MIPS) * 4u);
    if (!chain) return NULL;
    (void)pthread_once(&g_pbr_srgb_once, pbr_init_srgb);
    pbr_resample(rgba, w, h, chain, PBR_TEX_DIM, PBR_TEX_DIM);
    const uint8_t *src = chain;
    for (uint32_t m = 1u; m < PBR_TEX_MIPS; m++) {
        const size_t from = PBR_TEX_DIM >> (m - 1u), dim = PBR_TEX_DIM >> m;
        uint8_t *dst = chain + pbr_mip_texels(m) * 4u;
        for (size_t y = 0u; y < dim; y++) {
            for (size_t x = 0u; x < dim; x++) {
                const uint8_t *a = src + (y * 2u * from + x * 2u) * 4u, *b = a + 4u;
                const uint8_t *c = a + from * 4u, *d = c + 4u;
                uint8_t *o = dst + (y * dim + x) * 4u;
                for (int k = 0; k < 4; k++) {
                    o[k] = is_srgb && k < 3
                        ? pbr_lin_to_srgb(0.25f * (g_pbr_srgb_to_lin[a[k]] + g_pbr_srgb_to_lin[b[k]] +
                              g_pbr_srgb_to_lin[c[k]] + g_pbr_srgb_to_lin[d[k]]))
                        : (uint8_t)(((uint32_t)a[k] + b[k] + c[k] + d[k] + 2u) >> 2u);
                }
            }
        }
        src = dst;
    }
    return chain;
}

#endif
