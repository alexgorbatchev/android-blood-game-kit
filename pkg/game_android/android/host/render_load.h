// Picks how much of the 3D scene's detail to give up on a GPU that cannot keep 60 frames a second.
//
// A plain function over measured times, so that a test can run it without a GPU.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define RENDER_LOAD_WINDOW     12u   // frames averaged per decision
#define RENDER_LOAD_SETTLE     4u    // frames ignored after a change: they were drawn before it
#define RENDER_LOAD_LATE_MS    18.0f // slower than this is not 60 fps
#define RENDER_LOAD_OVER_MS    15.0f
#define RENDER_LOAD_AIM_MS     13.0f
#define RENDER_LOAD_SPARE_MS   10.5f // what one level up may be expected to cost
#define RENDER_LOAD_UP_WINDOWS 8u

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

typedef struct RenderLoad {
    uint32_t level;
    float gpu_sum, interval_sum;
    uint32_t frames, settle, calm, since_up, up_wait;
} RenderLoad;

#define RENDER_LOAD_INIT { .since_up = 1000u, .up_wait = RENDER_LOAD_UP_WINDOWS }

static inline float render_load_scale(uint32_t level, float cap) {
    const float scale = k_render_levels[level].scale;
    return scale < cap ? scale : cap;
}

// Roughly how the levels compare, measured on the showcase's scenes: a part that stays, and one that
// goes with the number of pixels.
static inline float render_load_cost(uint32_t level, float cap) {
    const float scale = render_load_scale(level, cap);
    const uint32_t cuts = k_render_levels[level].cuts;
    const float pixel = 1.0f - ((cuts & RENDER_CUT_SSGI) ? 0.15f : 0.0f) - ((cuts & RENDER_CUT_SIMPLE) ? 0.3f : 0.0f);
    return 0.15f + pixel * scale * scale;
}

// `cap` is the resolution the game asked for. Returns true when the level changed.
static inline bool render_load_frame(RenderLoad *l, float gpu_ms, float interval_ms, float cap) {
    // A gap that long is the app coming back, not a slow frame.
    if (!(interval_ms > 0.0f) || interval_ms > 1000.0f) {
        l->frames = 0u;
        l->gpu_sum = l->interval_sum = 0.0f;
        return false;
    }
    if (l->settle > 0u) { l->settle--; return false; }
    l->gpu_sum += gpu_ms;
    l->interval_sum += interval_ms;
    // A frame that takes a tenth of a second needs no dozen of them to be recognised.
    if (++l->frames < RENDER_LOAD_WINDOW && l->interval_sum < 400.0f) return false;
    const float gpu = l->gpu_sum / (float)l->frames, interval = l->interval_sum / (float)l->frames;
    l->frames = 0u;
    l->gpu_sum = l->interval_sum = 0.0f;
    if (l->since_up < 1000u) l->since_up++;

    const float per_cost = gpu / render_load_cost(l->level, cap);
    if (gpu > RENDER_LOAD_OVER_MS && interval > RENDER_LOAD_LATE_MS) {
        l->calm = 0u;
        // The last step up was a mistake: wait longer before the next one.
        if (l->since_up <= 4u && l->up_wait < 512u) l->up_wait *= 4u;
        l->since_up = 1000u;
        if (l->level + 1u >= RENDER_LEVELS) return false;
        do {
            l->level++;
        } while (l->level + 1u < RENDER_LEVELS && per_cost * render_load_cost(l->level, cap) > RENDER_LOAD_AIM_MS);
        l->settle = RENDER_LOAD_SETTLE;
        return true;
    }

    if (l->level == 0u || interval > RENDER_LOAD_LATE_MS ||
        per_cost * render_load_cost(l->level - 1u, cap) > RENDER_LOAD_SPARE_MS) {
        l->calm = 0u;
        return false;
    }
    if (++l->calm < l->up_wait) return false;
    l->calm = 0u;
    l->since_up = 0u;
    l->level--;
    l->settle = RENDER_LOAD_SETTLE;
    return true;
}
