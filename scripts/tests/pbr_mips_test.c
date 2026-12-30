// Host test of the material mip chain (`just test-host`).
#include "../../pkg/game_android/android/host/pbr_mips.h"

#include <assert.h>
#include <stdio.h>

static const uint8_t *texel(const uint8_t *chain, uint32_t mip, uint32_t x, uint32_t y) {
    return chain + (pbr_mip_texels(mip) + (size_t)y * (PBR_TEX_DIM >> mip) + x) * 4u;
}

int main(void) {
    assert(PBR_TEX_DIM >> (PBR_TEX_MIPS - 1u) == 1u);
    assert(pbr_mip_texels(1u) == (size_t)PBR_TEX_DIM * PBR_TEX_DIM);

    // One colour stays that colour in every mip, whatever the size of the picture.
    const uint8_t flat[2 * 4] = { 10, 100, 200, 77, 10, 100, 200, 77 };
    for (int srgb = 0; srgb < 2; srgb++) {
        uint8_t *chain = pbr_build_chain(flat, 2u, 1u, srgb != 0);
        assert(chain);
        for (size_t i = 0u; i < pbr_mip_texels(PBR_TEX_MIPS); i++) {
            for (int k = 0; k < 4; k++) assert(chain[i * 4u + (size_t)k] == flat[k]);
        }
        free(chain);
    }

    // A black and white check: half the light is 188 in sRGB, half the value is 128. Alpha is a value.
    uint8_t *check = malloc((size_t)PBR_TEX_DIM * PBR_TEX_DIM * 4u);
    assert(check);
    for (uint32_t y = 0u; y < PBR_TEX_DIM; y++) {
        for (uint32_t x = 0u; x < PBR_TEX_DIM; x++) {
            memset(check + ((size_t)y * PBR_TEX_DIM + x) * 4u, ((x ^ y) & 1u) != 0u ? 255 : 0, 4u);
        }
    }
    uint8_t *light = pbr_build_chain(check, PBR_TEX_DIM, PBR_TEX_DIM, true);
    uint8_t *value = pbr_build_chain(check, PBR_TEX_DIM, PBR_TEX_DIM, false);
    assert(light && value);
    assert(memcmp(light, check, (size_t)PBR_TEX_DIM * PBR_TEX_DIM * 4u) == 0);
    assert(texel(light, 1u, 3u, 5u)[0] == 188u && texel(light, 1u, 3u, 5u)[3] == 128u);
    assert(texel(value, 1u, 3u, 5u)[0] == 128u);
    assert(texel(light, PBR_TEX_MIPS - 1u, 0u, 0u)[0] == 188u);
    free(light);
    free(value);
    free(check);

    // ORMH gradient encoding: flat height encodes exact zero (128) in .r and .a at every mip.
    uint8_t *ormh_flat = pbr_build_ormh_chain(flat, 2u, 1u);
    assert(ormh_flat);
    for (size_t i = 0u; i < pbr_mip_texels(PBR_TEX_MIPS); i++) {
        assert(ormh_flat[i * 4u + 0u] == 128u);
        assert(ormh_flat[i * 4u + 1u] == flat[1]);
        assert(ormh_flat[i * 4u + 2u] == flat[2]);
        assert(ormh_flat[i * 4u + 3u] == 128u);
    }
    free(ormh_flat);

    // Linear ramp along X (+2 per texel) gives dh/du = +2 (130), dh/dv = 0 (128) in interior.
    uint8_t *ramp = malloc((size_t)PBR_TEX_DIM * PBR_TEX_DIM * 4u);
    assert(ramp);
    for (uint32_t y = 0u; y < PBR_TEX_DIM; y++) {
        for (uint32_t x = 0u; x < PBR_TEX_DIM; x++) {
            uint8_t *p = ramp + ((size_t)y * PBR_TEX_DIM + x) * 4u;
            p[0] = (uint8_t)((x < 100u) ? (x * 2u) : 200u);
            p[1] = 150u; p[2] = 220u; p[3] = 255u;
        }
    }
    uint8_t *ormh_ramp = pbr_build_ormh_chain(ramp, PBR_TEX_DIM, PBR_TEX_DIM);
    assert(ormh_ramp);
    assert(texel(ormh_ramp, 0u, 10u, 10u)[0] == 130u && texel(ormh_ramp, 0u, 10u, 10u)[3] == 128u);
    assert(texel(ormh_ramp, 1u, 5u, 5u)[0] == 130u && texel(ormh_ramp, 1u, 5u, 5u)[3] == 128u);
    free(ormh_ramp);
    free(ramp);
    puts("ok: pbr_mips");
    return 0;
}
