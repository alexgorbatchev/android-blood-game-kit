#pragma once

#include <stdbool.h>
#include <stdint.h>

#if defined(__ANDROID__)
#include <android/input.h>
#include <android/native_activity.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GAME_BTN_A      (1u << 0)
#define GAME_BTN_B      (1u << 1)
#define GAME_BTN_X      (1u << 2)
#define GAME_BTN_Y      (1u << 3)
#define GAME_BTN_L1     (1u << 4)
#define GAME_BTN_R1     (1u << 5)
#define GAME_BTN_START  (1u << 6)
#define GAME_BTN_SELECT (1u << 7)
#define GAME_BTN_UP     (1u << 8)
#define GAME_BTN_DOWN   (1u << 9)
#define GAME_BTN_LEFT   (1u << 10)
#define GAME_BTN_RIGHT  (1u << 11)

typedef struct GameHostInput {
    float left_x;
    float left_y;
    float right_x;
    float right_y;
    float l_trigger;
    float r_trigger;
    uint32_t buttons;
    float pinch_scale;
    float pan_x;
    float pan_y;
} GameHostInput;

_Static_assert(sizeof(GameHostInput) == 40u, "GameHostInput must be 40 bytes");

#if defined(__ANDROID__)
void game_host_query_window_insets(ANativeActivity *activity, float scale);
// Returns true if the event was consumed by pinch or joystick handling.
bool game_host_handle_motion_ext(const AInputEvent *ev, float scale);
// Returns true if the event was a gamepad button consumed by the game layer.
bool game_host_handle_key_ext(const AInputEvent *ev);
#endif

void game_host_reset_ext_input(void);

// Blood FFI entrypoints
void game_host_poll_input(GameHostInput *out);
float game_host_left_inset_dp(void);
float game_host_right_inset_dp(void);

#ifdef __cplusplus
}
#endif
