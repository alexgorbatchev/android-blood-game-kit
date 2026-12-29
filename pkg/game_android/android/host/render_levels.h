// The levels of detail at which the 3D scene can be drawn.
//
// `pkg/game_android/android/host` and `pkg/game_mac/mac` hold the same file; `just test-host` compares them.
#pragma once

#include <stdint.h>

enum {
    RENDER_CUT_SSGI   = 1u, // no light bounced between surfaces
    RENDER_CUT_SSR    = 2u, // no reflections of what is on screen; the reflection map stays
    RENDER_CUT_SIMPLE = 4u, // fewer samples for shadows, clouds and textures
};

typedef struct RenderLevel {
    float scale; // share of the screen's resolution
    uint32_t cuts;
} RenderLevel;

// What costs least to lose goes first.
static const RenderLevel k_render_levels[] = {
    { 1.0f, 0u },
    { 0.85f, 0u },
    { 0.7f, 0u },
    { 0.7f, RENDER_CUT_SSGI },
    { 0.7f, RENDER_CUT_SSGI | RENDER_CUT_SIMPLE },
    { 0.6f, RENDER_CUT_SSGI | RENDER_CUT_SIMPLE },
    { 0.5f, RENDER_CUT_SSGI | RENDER_CUT_SIMPLE | RENDER_CUT_SSR },
    { 0.42f, RENDER_CUT_SSGI | RENDER_CUT_SIMPLE | RENDER_CUT_SSR },
    { 0.35f, RENDER_CUT_SSGI | RENDER_CUT_SIMPLE | RENDER_CUT_SSR },
};
#define RENDER_LEVELS ((uint32_t)(sizeof(k_render_levels) / sizeof(k_render_levels[0])))

// `Scene3D.set_detail` counts the other way: 1 is the least detail and RENDER_LEVELS all of it.
static inline uint32_t render_level_of_step(uint32_t step) {
    return step == 0u || step > RENDER_LEVELS ? 0u : RENDER_LEVELS - step;
}
static inline uint32_t render_step_of_level(uint32_t level) { return RENDER_LEVELS - level; }
