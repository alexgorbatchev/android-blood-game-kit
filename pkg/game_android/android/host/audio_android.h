#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Lifecycle hooks called by native_activity.c on pause/resume/destroy.
void game_audio_pause(void);
void game_audio_resume(void);

// Blood FFI entrypoints for game_audio.AudioOut.
bool game_audio_start(uint32_t sample_rate);
void game_audio_stop(void);
uint32_t game_audio_push(const float *samples, size_t float_count);
uint32_t game_audio_queued_frames(void);

#ifdef __cplusplus
}
#endif
