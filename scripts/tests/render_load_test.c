// Runs the detail governor against made-up GPUs.
#include "../../pkg/game_android/android/host/render_load.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

typedef struct Run {
    float seconds, gpu_ms, interval_ms;
    uint32_t changes;
} Run;

// A GPU that needs `full_ms` for every detail, behind a 60 Hz display.
static Run play(RenderLoad *l, float full_ms, float cpu_ms, float cap, float seconds) {
    Run r = { 0 };
    while (r.seconds < seconds) {
        r.gpu_ms = full_ms * render_load_cost(l->level, cap) / render_load_cost(0u, 1.0f);
        r.interval_ms = r.gpu_ms > cpu_ms ? r.gpu_ms : cpu_ms;
        if (r.interval_ms < 16.7f) r.interval_ms = 16.7f;
        if (render_load_frame(l, r.gpu_ms, r.interval_ms, cap)) r.changes++;
        r.seconds += r.interval_ms / 1000.0f;
    }
    return r;
}

int main(void) {
    { // A quick GPU keeps every detail.
        RenderLoad l = RENDER_LOAD_INIT;
        CHECK(play(&l, 9.0f, 4.0f, 1.0f, 60.0f).changes == 0u && l.level == 0u);
    }
    { // A slower one finds its level at once and stays there.
        RenderLoad l = RENDER_LOAD_INIT;
        const Run found = play(&l, 40.0f, 4.0f, 1.0f, 1.5f);
        CHECK(l.level > 0u && found.interval_ms < RENDER_LOAD_LATE_MS);
        CHECK(play(&l, 40.0f, 4.0f, 1.0f, 60.0f).changes == 0u);
    }
    { // One that never gets there gives up all it can, quickly.
        RenderLoad l = RENDER_LOAD_INIT;
        (void)play(&l, 300.0f, 4.0f, 1.0f, 3.0f);
        CHECK(l.level == RENDER_LEVELS - 1u);
        CHECK(play(&l, 300.0f, 4.0f, 1.0f, 10.0f).changes == 0u);
        // The detail comes back with a scene that is easy to draw.
        (void)play(&l, 6.0f, 4.0f, 1.0f, 30.0f);
        CHECK(l.level == 0u);
    }
    { // Late frames that are not the GPU's fault cost no detail.
        RenderLoad l = RENDER_LOAD_INIT;
        CHECK(play(&l, 5.0f, 45.0f, 1.0f, 10.0f).changes == 0u);
    }
    { // Coming back from another app is not a slow frame.
        RenderLoad l = RENDER_LOAD_INIT;
        for (uint32_t i = 0u; i < 100u; i++) CHECK(!render_load_frame(&l, 30.0f, 5000.0f, 1.0f));
    }
    { // The game's own limit holds, and no level draws more than the one before it.
        for (uint32_t i = 0u; i < RENDER_LEVELS; i++) {
            CHECK(render_load_scale(i, 0.6f) <= 0.6f);
            CHECK(i == 0u || render_load_cost(i, 1.0f) < render_load_cost(i - 1u, 1.0f));
        }
    }
    { // A step up that turns out too much is not tried again every few seconds.
        RenderLoad l = RENDER_LOAD_INIT;
        uint32_t changes = 0u;
        for (uint32_t i = 0u; i < 60u * 120u; i++) {
            const float gpu = l.level >= 2u ? 5.0f : 25.0f;
            if (render_load_frame(&l, gpu, gpu > 16.7f ? gpu : 16.7f, 1.0f)) changes++;
        }
        CHECK(changes < 14u);
    }
    { // A level that the player holds stays, and letting go finds the right one at once.
        RenderLoad l = RENDER_LOAD_INIT;
        render_load_pin(&l, render_level_of_step(RENDER_LEVELS));
        CHECK(play(&l, 300.0f, 4.0f, 1.0f, 10.0f).changes == 0u && l.level == 0u);
        render_load_release(&l);
        CHECK(play(&l, 300.0f, 4.0f, 1.0f, 3.0f).changes > 0u && l.level == RENDER_LEVELS - 1u);
        render_load_pin(&l, render_level_of_step(1u));
        CHECK(play(&l, 6.0f, 4.0f, 1.0f, 30.0f).changes == 0u && l.level == RENDER_LEVELS - 1u);
        render_load_release(&l);
        CHECK(play(&l, 6.0f, 4.0f, 1.0f, 1.0f).changes == 0u && l.level == 0u);
        // Letting go twice does not restart the measurement.
        l.calm = 3u;
        render_load_release(&l);
        CHECK(l.calm == 3u);
    }
    { // Steps count from the least detail up, and `DETAIL_FULL` in render.blood names the last one.
        CHECK(RENDER_LEVELS == 9u);
        for (uint32_t i = 0u; i < RENDER_LEVELS; i++) CHECK(render_level_of_step(render_step_of_level(i)) == i);
        CHECK(render_level_of_step(99u) == 0u);
    }
    puts("ok: render_load");
    return 0;
}
