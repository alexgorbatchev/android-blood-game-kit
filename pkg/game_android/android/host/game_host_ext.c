// Extended Android game host utilities:
// - Real WindowInsets + DisplayCutout safe-area query via JNI (API 28+)
// - Multi-touch two-finger pinch-to-zoom tracking
// - Gamepad / joystick analog axes and buttons
#include "game_host_ext.h"
#include "scene3d_vk.h"

#include <math.h>
#include <string.h>

static GameHostInput g_input = { .pinch_scale = 1.0f };
static bool g_pinching = false;
static bool g_pinch_wait_release = false;
static float g_pinch_prev_span = 0.0f;
static float g_pinch_prev_mx = 0.0f;
static float g_pinch_prev_my = 0.0f;
static float g_inset_left_dp = 0.0f;
static float g_inset_right_dp = 0.0f;

static float apply_deadzone(float v, float dz) {
    if (!isfinite(v)) return 0.0f;
    float a = fabsf(v);
    if (a < dz) return 0.0f;
    float out = (a - dz) / (1.0f - dz);
    if (out > 1.0f) out = 1.0f;
    return v < 0.0f ? -out : out;
}

void game_host_reset_ext_input(void) {
    g_pinching = false;
    g_pinch_wait_release = false;
    g_pinch_prev_span = 0.0f;
    g_pinch_prev_mx = 0.0f;
    g_pinch_prev_my = 0.0f;
    g_input.pinch_scale = 1.0f;
    g_input.pan_x = 0.0f;
    g_input.pan_y = 0.0f;
    g_input.buttons = 0u;
    g_input.left_x = 0.0f;
    g_input.left_y = 0.0f;
    g_input.right_x = 0.0f;
    g_input.right_y = 0.0f;
    g_input.l_trigger = 0.0f;
    g_input.r_trigger = 0.0f;
}

void game_host_poll_input(GameHostInput *out) {
    if (!out) return;
    *out = g_input;
    g_input.pinch_scale = 1.0f;
    g_input.pan_x = 0.0f;
    g_input.pan_y = 0.0f;
}

float game_host_left_inset_dp(void) { return g_inset_left_dp; }
float game_host_right_inset_dp(void) { return g_inset_right_dp; }

#if defined(__ANDROID__)
#include <jni.h>

static bool jni_clear_ex(JNIEnv *env) {
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return true;
    }
    return false;
}

void game_host_query_window_insets(ANativeActivity *activity, float scale) {
    if (!activity || !activity->vm || !activity->clazz) return;
    float s = (isfinite(scale) && scale > 0.0f) ? scale : 1.0f;

    JNIEnv *env = NULL;
    bool attached = false;
    jint rc = (*activity->vm)->GetEnv(activity->vm, (void **)&env, JNI_VERSION_1_6);
    if (rc == JNI_EDETACHED) {
        if ((*activity->vm)->AttachCurrentThread(activity->vm, &env, NULL) != JNI_OK || !env) return;
        attached = true;
    } else if (rc != JNI_OK || !env) {
        return;
    }

    jobject window = NULL, decor = NULL, insets = NULL, cutout = NULL;
    jclass act_cls = (*env)->GetObjectClass(env, activity->clazz);
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_get_win = (*env)->GetMethodID(env, act_cls, "getWindow", "()Landroid/view/Window;");
    if (!m_get_win || jni_clear_ex(env)) goto done;
    window = (*env)->CallObjectMethod(env, activity->clazz, m_get_win);
    if (!window || jni_clear_ex(env)) goto done;

    jclass win_cls = (*env)->GetObjectClass(env, window);
    jmethodID m_decor = win_cls ? (*env)->GetMethodID(env, win_cls, "getDecorView", "()Landroid/view/View;") : NULL;
    if (!m_decor || jni_clear_ex(env)) goto done;
    decor = (*env)->CallObjectMethod(env, window, m_decor);
    if (!decor || jni_clear_ex(env)) goto done;

    jclass view_cls = (*env)->GetObjectClass(env, decor);
    jmethodID m_insets = view_cls ? (*env)->GetMethodID(env, view_cls, "getRootWindowInsets", "()Landroid/view/WindowInsets;") : NULL;
    if (!m_insets || jni_clear_ex(env)) goto done;
    insets = (*env)->CallObjectMethod(env, decor, m_insets);
    if (!insets || jni_clear_ex(env)) goto done;

    jclass ins_cls = (*env)->GetObjectClass(env, insets);
    if (!ins_cls || jni_clear_ex(env)) goto done;

    jint top = 0, bottom = 0, left = 0, right = 0;
    jmethodID m_top = (*env)->GetMethodID(env, ins_cls, "getSystemWindowInsetTop", "()I");
    jmethodID m_bot = (*env)->GetMethodID(env, ins_cls, "getSystemWindowInsetBottom", "()I");
    jmethodID m_lft = (*env)->GetMethodID(env, ins_cls, "getSystemWindowInsetLeft", "()I");
    jmethodID m_rgt = (*env)->GetMethodID(env, ins_cls, "getSystemWindowInsetRight", "()I");
    if (!jni_clear_ex(env) && m_top && m_bot && m_lft && m_rgt) {
        top = (*env)->CallIntMethod(env, insets, m_top);
        bottom = (*env)->CallIntMethod(env, insets, m_bot);
        left = (*env)->CallIntMethod(env, insets, m_lft);
        right = (*env)->CallIntMethod(env, insets, m_rgt);
        (void)jni_clear_ex(env);
    }

    jmethodID m_cut = (*env)->GetMethodID(env, ins_cls, "getDisplayCutout", "()Landroid/view/DisplayCutout;");
    if (!jni_clear_ex(env) && m_cut) {
        cutout = (*env)->CallObjectMethod(env, insets, m_cut);
        if (cutout && !jni_clear_ex(env)) {
            jclass cut_cls = (*env)->GetObjectClass(env, cutout);
            if (cut_cls && !jni_clear_ex(env)) {
                jmethodID ct = (*env)->GetMethodID(env, cut_cls, "getSafeInsetTop", "()I");
                jmethodID cb = (*env)->GetMethodID(env, cut_cls, "getSafeInsetBottom", "()I");
                jmethodID cl = (*env)->GetMethodID(env, cut_cls, "getSafeInsetLeft", "()I");
                jmethodID cr = (*env)->GetMethodID(env, cut_cls, "getSafeInsetRight", "()I");
                if (!jni_clear_ex(env) && ct && cb && cl && cr) {
                    jint t2 = (*env)->CallIntMethod(env, cutout, ct);
                    jint b2 = (*env)->CallIntMethod(env, cutout, cb);
                    jint l2 = (*env)->CallIntMethod(env, cutout, cl);
                    jint r2 = (*env)->CallIntMethod(env, cutout, cr);
                    if (!jni_clear_ex(env)) {
                        if (t2 > top) top = t2;
                        if (b2 > bottom) bottom = b2;
                        if (l2 > left) left = l2;
                        if (r2 > right) right = r2;
                    }
                }
                (*env)->DeleteLocalRef(env, cut_cls);
            }
        }
    }

    if (top > 0 || bottom > 0) {
        game_host_set_content_insets((float)top / s, (float)bottom / s);
    }
    g_inset_left_dp = left > 0 ? (float)left / s : 0.0f;
    g_inset_right_dp = right > 0 ? (float)right / s : 0.0f;

    (*env)->DeleteLocalRef(env, ins_cls);
done:
    if (cutout) (*env)->DeleteLocalRef(env, cutout);
    if (insets) (*env)->DeleteLocalRef(env, insets);
    if (decor) (*env)->DeleteLocalRef(env, decor);
    if (window) (*env)->DeleteLocalRef(env, window);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    if (attached) (*activity->vm)->DetachCurrentThread(activity->vm);
}

bool game_host_handle_motion_ext(const AInputEvent *ev, float scale) {
    if (!ev) return false;
    int32_t src = AInputEvent_getSource(ev);
    if ((src & AINPUT_SOURCE_JOYSTICK) == AINPUT_SOURCE_JOYSTICK) {
        g_input.left_x = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_X, 0), 0.12f);
        g_input.left_y = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_Y, 0), 0.12f);
        g_input.right_x = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_Z, 0), 0.12f);
        g_input.right_y = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_RZ, 0), 0.12f);
        g_input.l_trigger = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_LTRIGGER, 0), 0.05f);
        g_input.r_trigger = apply_deadzone(AMotionEvent_getAxisValue(ev, AMOTION_EVENT_AXIS_RTRIGGER, 0), 0.05f);
        return true;
    }

    int32_t raw_action = AMotionEvent_getAction(ev);
    int32_t action = raw_action & AMOTION_EVENT_ACTION_MASK;
    size_t count = AMotionEvent_getPointerCount(ev);
    float s = (isfinite(scale) && scale > 0.0f) ? scale : 1.0f;

    if (action == AMOTION_EVENT_ACTION_DOWN) {
        g_pinching = false;
        g_pinch_wait_release = false;
        g_pinch_prev_span = 0.0f;
        return false;
    }

    if (count >= 2u && (action == AMOTION_EVENT_ACTION_POINTER_DOWN || action == AMOTION_EVENT_ACTION_MOVE)) {
        float x0 = AMotionEvent_getX(ev, 0) / s;
        float y0 = AMotionEvent_getY(ev, 0) / s;
        float x1 = AMotionEvent_getX(ev, 1) / s;
        float y1 = AMotionEvent_getY(ev, 1) / s;
        float mx = (x0 + x1) * 0.5f;
        float my = (y0 + y1) * 0.5f;
        float span = hypotf(x1 - x0, y1 - y0);
        if (!g_pinching) {
            g_pinching = true;
            g_pinch_wait_release = false;
            g_pinch_prev_span = span;
            g_pinch_prev_mx = mx;
            g_pinch_prev_my = my;
        } else {
            g_input.pan_x += (mx - g_pinch_prev_mx);
            g_input.pan_y += (my - g_pinch_prev_my);
            if (span > 24.0f && g_pinch_prev_span > 24.0f) {
                float ratio = span / g_pinch_prev_span;
                if (ratio < 0.5f) ratio = 0.5f;
                if (ratio > 2.0f) ratio = 2.0f;
                g_input.pinch_scale *= ratio;
            }
            g_pinch_prev_span = span;
            g_pinch_prev_mx = mx;
            g_pinch_prev_my = my;
        }
        return true;
    }

    if ((g_pinching || g_pinch_wait_release) &&
        (action == AMOTION_EVENT_ACTION_POINTER_UP || action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_CANCEL)) {
        if (action == AMOTION_EVENT_ACTION_POINTER_UP && count >= 2u) {
            // Suppress remaining single-finger drag until full release so lifting one finger never snaps orbit.
            g_pinching = false;
            g_pinch_wait_release = true;
            g_pinch_prev_span = 0.0f;
        } else {
            g_pinching = false;
            g_pinch_wait_release = false;
            g_pinch_prev_span = 0.0f;
        }
        return true;
    }

    if (g_pinch_wait_release) {
        return true;
    }

    return false;
}

static uint32_t map_gamepad_key(int32_t code) {
    switch (code) {
        case AKEYCODE_BUTTON_A:      return GAME_BTN_A;
        case AKEYCODE_BUTTON_B:      return GAME_BTN_B;
        case AKEYCODE_BUTTON_X:      return GAME_BTN_X;
        case AKEYCODE_BUTTON_Y:      return GAME_BTN_Y;
        case AKEYCODE_BUTTON_L1:     return GAME_BTN_L1;
        case AKEYCODE_BUTTON_R1:     return GAME_BTN_R1;
        case AKEYCODE_BUTTON_START:  return GAME_BTN_START;
        case AKEYCODE_BUTTON_SELECT: return GAME_BTN_SELECT;
        case AKEYCODE_DPAD_UP:       return GAME_BTN_UP;
        case AKEYCODE_DPAD_DOWN:     return GAME_BTN_DOWN;
        case AKEYCODE_DPAD_LEFT:     return GAME_BTN_LEFT;
        case AKEYCODE_DPAD_RIGHT:    return GAME_BTN_RIGHT;
        default:                     return 0u;
    }
}

bool game_host_handle_key_ext(const AInputEvent *ev) {
    if (!ev) return false;
    int32_t src = AInputEvent_getSource(ev);
    if ((src & (AINPUT_SOURCE_GAMEPAD | AINPUT_SOURCE_JOYSTICK)) == 0) return false;
    uint32_t bit = map_gamepad_key(AKeyEvent_getKeyCode(ev));
    if (bit == 0u) return false;
    int32_t act = AKeyEvent_getAction(ev);
    if (act == AKEY_EVENT_ACTION_DOWN) g_input.buttons |= bit;
    else if (act == AKEY_EVENT_ACTION_UP) g_input.buttons &= ~bit;
    return true;
}
#endif
