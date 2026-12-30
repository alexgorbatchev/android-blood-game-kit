// Deterministic periodic 3D cloud noise (64^3 RGBA8) and 2D weather/ocean noise (256^2 RGBA8).
//
// `pkg/game_android/android/host` and `pkg/game_mac/mac` hold the same file; `just test-host` compares them.
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define SKY_NOISE_3D_DIM 64u
#define SKY_NOISE_2D_DIM 256u

static inline uint32_t sky_hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

static inline float sky_hash2(int x, int y, uint32_t seed) {
    uint32_t h = sky_hash_u32((uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float sky_hash3(int x, int y, int z, uint32_t seed) {
    uint32_t h = sky_hash_u32(
        (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + (uint32_t)z * 2147483647u + seed * 1442695041u);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline uint8_t sky_u8(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return (uint8_t)(v * 255.0f + 0.5f);
}

static inline float sky_vnoise2_p(float x, float y, int period, uint32_t seed) {
    int ix = (int)floorf(x), iy = (int)floorf(y);
    float fx = x - (float)ix, fy = y - (float)iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    int x0 = ((ix % period) + period) % period;
    int y0 = ((iy % period) + period) % period;
    int x1 = (x0 + 1) % period;
    int y1 = (y0 + 1) % period;
    float a = sky_hash2(x0, y0, seed);
    float b = sky_hash2(x1, y0, seed);
    float c = sky_hash2(x0, y1, seed);
    float d = sky_hash2(x1, y1, seed);
    float ab = a + (b - a) * ux;
    float cd = c + (d - c) * ux;
    return ab + (cd - ab) * uy;
}

static inline float sky_vnoise3_p(float x, float y, float z, int period, uint32_t seed) {
    int ix = (int)floorf(x), iy = (int)floorf(y), iz = (int)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    int x0 = ((ix % period) + period) % period;
    int y0 = ((iy % period) + period) % period;
    int z0 = ((iz % period) + period) % period;
    int x1 = (x0 + 1) % period;
    int y1 = (y0 + 1) % period;
    int z1 = (z0 + 1) % period;
    float n000 = sky_hash3(x0, y0, z0, seed);
    float n100 = sky_hash3(x1, y0, z0, seed);
    float n010 = sky_hash3(x0, y1, z0, seed);
    float n110 = sky_hash3(x1, y1, z0, seed);
    float n001 = sky_hash3(x0, y0, z1, seed);
    float n101 = sky_hash3(x1, y0, z1, seed);
    float n011 = sky_hash3(x0, y1, z1, seed);
    float n111 = sky_hash3(x1, y1, z1, seed);
    float nx00 = n000 + (n100 - n000) * ux;
    float nx10 = n010 + (n110 - n010) * ux;
    float nx01 = n001 + (n101 - n001) * ux;
    float nx11 = n011 + (n111 - n011) * ux;
    float nxy0 = nx00 + (nx10 - nx00) * uy;
    float nxy1 = nx01 + (nx11 - nx01) * uy;
    return nxy0 + (nxy1 - nxy0) * uz;
}

// Builds 64x64x64 RGBA8 seamless 3D cloud noise:
// .r = 3-octave value fBM (base period 4), .g = 1 - worley3 (period 8),
// .b = 1-octave value noise (period 16),   .a = 1 - worley3 (period 16).
static inline uint8_t *sky_build_noise_3d(void) {
    const uint32_t dim = SKY_NOISE_3D_DIM;
    uint8_t *out = (uint8_t *)malloc((size_t)dim * dim * dim * 4u);
    if (!out) return NULL;

    // Precompute Worley feature points for periods 8 and 16 so the inner loop does zero hashes.
    float pts8[8][8][8][3];
    for (int z = 0; z < 8; z++)
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++) {
                pts8[z][y][x][0] = sky_hash3(x, y, z, 11u);
                pts8[z][y][x][1] = sky_hash3(x, y, z, 12u);
                pts8[z][y][x][2] = sky_hash3(x, y, z, 13u);
            }
    float pts16[16][16][16][3];
    for (int z = 0; z < 16; z++)
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                pts16[z][y][x][0] = sky_hash3(x, y, z, 21u);
                pts16[z][y][x][1] = sky_hash3(x, y, z, 22u);
                pts16[z][y][x][2] = sky_hash3(x, y, z, 23u);
            }

    const float inv_dim = 1.0f / (float)dim;
    for (uint32_t z = 0u; z < dim; z++) {
        float vz = ((float)z + 0.5f) * inv_dim;
        for (uint32_t y = 0u; y < dim; y++) {
            float vy = ((float)y + 0.5f) * inv_dim;
            for (uint32_t x = 0u; x < dim; x++) {
                float vx = ((float)x + 0.5f) * inv_dim;

                // .r: 3-octave periodic value fBM (periods 4, 8, 16)
                float fbm = 0.5f * sky_vnoise3_p(vx * 4.0f, vy * 4.0f, vz * 4.0f, 4, 1u)
                          + 0.25f * sky_vnoise3_p(vx * 8.0f, vy * 8.0f, vz * 8.0f, 8, 2u)
                          + 0.125f * sky_vnoise3_p(vx * 16.0f, vy * 16.0f, vz * 16.0f, 16, 3u);
                fbm *= (1.0f / 0.875f);

                // .g: 1 - worley3 (period 8)
                float wx = vx * 8.0f, wy = vy * 8.0f, wz = vz * 8.0f;
                int cx = (int)wx, cy = (int)wy, cz = (int)wz;
                float fx = wx - (float)cx, fy = wy - (float)cy, fz = wz - (float)cz;
                float md8 = 8.0f;
                for (int kz = -1; kz <= 1; kz++) {
                    int nz = (cz + kz) & 7;
                    for (int ky = -1; ky <= 1; ky++) {
                        int ny = (cy + ky) & 7;
                        for (int kx = -1; kx <= 1; kx++) {
                            int nx = (cx + kx) & 7;
                            const float *o = pts8[nz][ny][nx];
                            float dx = (float)kx + o[0] - fx;
                            float dy = (float)ky + o[1] - fy;
                            float dz = (float)kz + o[2] - fz;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < md8) md8 = d2;
                        }
                    }
                }
                float w8 = 1.0f - fminf(sqrtf(md8), 1.0f);

                // .b: 1-octave value noise (period 16)
                float wisp = sky_vnoise3_p(vx * 16.0f, vy * 16.0f, vz * 16.0f, 16, 7u);

                // .a: 1 - worley3 (period 16)
                float qx = vx * 16.0f, qy = vy * 16.0f, qz = vz * 16.0f;
                int qcx = (int)qx, qcy = (int)qy, qcz = (int)qz;
                float qfx = qx - (float)qcx, qfy = qy - (float)qcy, qfz = qz - (float)qcz;
                float md16 = 8.0f;
                for (int kz = -1; kz <= 1; kz++) {
                    int nz = (qcz + kz) & 15;
                    for (int ky = -1; ky <= 1; ky++) {
                        int ny = (qcy + ky) & 15;
                        for (int kx = -1; kx <= 1; kx++) {
                            int nx = (qcx + kx) & 15;
                            const float *o = pts16[nz][ny][nx];
                            float dx = (float)kx + o[0] - qfx;
                            float dy = (float)ky + o[1] - qfy;
                            float dz = (float)kz + o[2] - qfz;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 < md16) md16 = d2;
                        }
                    }
                }
                float w16 = 1.0f - fminf(sqrtf(md16), 1.0f);

                size_t idx = ((size_t)z * dim * dim + (size_t)y * dim + x) * 4u;
                out[idx + 0u] = sky_u8(fbm);
                out[idx + 1u] = sky_u8(w8);
                out[idx + 2u] = sky_u8(wisp);
                out[idx + 3u] = sky_u8(w16);
            }
        }
    }
    return out;
}

// Builds 256x256 RGBA8 seamless 2D weather/ocean noise:
// .r = 4-octave value fBM (periods 8,16,32,64),
// .g = ridged weather noise (period 16),
// .b = 1 - worley2 (period 16),
// .a = 3-octave value fBM (periods 8,16,32).
static inline uint8_t *sky_build_noise_2d(void) {
    const uint32_t dim = SKY_NOISE_2D_DIM;
    uint8_t *out = (uint8_t *)malloc((size_t)dim * dim * 4u);
    if (!out) return NULL;

    float pts[16][16][2];
    for (int y = 0; y < 16; y++)
        for (int x = 0; x < 16; x++) {
            pts[y][x][0] = sky_hash2(x, y, 31u);
            pts[y][x][1] = sky_hash2(x, y, 32u);
        }

    const float inv_dim = 1.0f / (float)dim;
    for (uint32_t y = 0u; y < dim; y++) {
        float vy = ((float)y + 0.5f) * inv_dim;
        for (uint32_t x = 0u; x < dim; x++) {
            float vx = ((float)x + 0.5f) * inv_dim;
            float n0 = sky_vnoise2_p(vx * 8.0f,  vy * 8.0f,  8,  41u);
            float n1 = sky_vnoise2_p(vx * 16.0f, vy * 16.0f, 16, 42u);
            float n2 = sky_vnoise2_p(vx * 32.0f, vy * 32.0f, 32, 43u);
            float n3 = sky_vnoise2_p(vx * 64.0f, vy * 64.0f, 64, 44u);
            float fbm3 = (0.5f * n0 + 0.25f * n1 + 0.125f * n2) * (1.0f / 0.875f);
            float fbm4 = (0.5f * n0 + 0.25f * n1 + 0.125f * n2 + 0.0625f * n3) * (1.0f / 0.9375f);

            float rv = sky_vnoise2_p(vx * 16.0f, vy * 16.0f, 16, 45u);
            float ridge = 1.0f - fabsf(rv * 2.0f - 1.0f);

            float wx = vx * 16.0f, wy = vy * 16.0f;
            int cx = (int)wx, cy = (int)wy;
            float fx = wx - (float)cx, fy = wy - (float)cy;
            float md = 8.0f;
            for (int ky = -1; ky <= 1; ky++) {
                int ny = (cy + ky) & 15;
                for (int kx = -1; kx <= 1; kx++) {
                    int nx = (cx + kx) & 15;
                    const float *o = pts[ny][nx];
                    float dx = (float)kx + o[0] - fx;
                    float dy = (float)ky + o[1] - fy;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < md) md = d2;
                }
            }
            float w2 = 1.0f - fminf(sqrtf(md), 1.0f);

            size_t idx = ((size_t)y * dim + x) * 4u;
            out[idx + 0u] = sky_u8(fbm4);
            out[idx + 1u] = sky_u8(ridge);
            out[idx + 2u] = sky_u8(w2);
            out[idx + 3u] = sky_u8(fbm3);
        }
    }
    return out;
}
