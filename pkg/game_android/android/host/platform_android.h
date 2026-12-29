#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__ANDROID__)
#include <android/looper.h>
#include <android/native_activity.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GameSensorState {
    float accel_x;
    float accel_y;
    float accel_z;
    float gyro_x;
    float gyro_y;
    float gyro_z;
    uint32_t has_accel;
    uint32_t has_gyro;
} GameSensorState;

_Static_assert(sizeof(GameSensorState) == 32u, "GameSensorState must be 32 bytes");

#if defined(__ANDROID__)
// Lifecycle hooks invoked from native_activity.c on the Android UI thread.
void platform_android_init(ANativeActivity *activity, ALooper *looper);
void platform_android_on_resume(ANativeActivity *activity);
void platform_android_on_pause(void);
void platform_android_destroy(void);
void platform_android_sync_keep_screen_on(ANativeActivity *activity);
#endif

void platform_android_set_audio_focus(bool focused);
bool platform_android_back_intercept_enabled(void);
void platform_android_note_back_pressed(void);
bool platform_android_take_back_intercepted_press(void);

// Blood FFI entrypoints (frozen ABI matching pkg/game_platform).
int64_t game_host_save_size(const uint8_t *key, size_t key_len);
int64_t game_host_save_read(const uint8_t *key, size_t key_len, uint8_t *out, size_t out_len);
bool    game_host_save_write(const uint8_t *key, size_t key_len, const uint8_t *data, size_t data_len);
bool    game_host_save_delete(const uint8_t *key, size_t key_len);

int64_t game_host_asset_size(const uint8_t *path, size_t path_len);
int64_t game_host_asset_read(const uint8_t *path, size_t path_len, uint8_t *out, size_t out_len);

void    game_host_haptic(uint32_t kind, float strength);
void    game_host_keep_screen_on(bool on);
void    game_host_sensors_enabled(bool on);
void    game_host_poll_sensors(GameSensorState *out);
void    game_host_set_back_intercept(bool enabled);
bool    game_host_poll_back_pressed(void);
bool    game_host_has_audio_focus(void);

#ifdef __cplusplus
}
#endif
