// Extended Android game host utilities:
// - Real WindowInsets + DisplayCutout safe-area query via JNI (API 28+)
// - Multi-touch two-finger pinch-to-zoom tracking
// - Gamepad / joystick analog axes and buttons
#include "game_host_ext.h"
#include "scene3d_vk.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static GameHostInput g_input = { .pinch_scale = 1.0f };
static bool g_pinching = false;
static bool g_pinch_wait_release = false;
static float g_pinch_prev_span = 0.0f;
static float g_pinch_prev_mx = 0.0f;
static float g_pinch_prev_my = 0.0f;
static float g_inset_left_dp = 0.0f;
static float g_inset_right_dp = 0.0f;

static char g_gpu_label[128] = "";
static _Atomic uint64_t g_gpu_time_ns = 0u;
static _Atomic uint32_t g_gpu_supported = 0u;
static _Atomic uint32_t g_target_w = 0u;
static _Atomic uint32_t g_target_h = 0u;
static _Atomic uint32_t g_is_shared = 1u;
static _Atomic uint32_t g_msaa = 1u;
static _Atomic uint32_t g_render_ms_bits = 0u;
static _Atomic uint32_t g_ui_ms_bits = 0u;
static _Atomic uint32_t g_copy_ms_bits = 0u;
static _Atomic uintptr_t g_java_vm = 0u;
static _Atomic uintptr_t g_activity_ref = 0u;

void game_host_set_activity(void *vm, void *activity) {
    atomic_store_explicit(&g_java_vm, (uintptr_t)vm, memory_order_release);
    atomic_store_explicit(&g_activity_ref, (uintptr_t)activity, memory_order_release);
}

static char g_shader_cache_dir[480];

void game_host_set_shader_cache_dir(const char *internal_data_path) {
    g_shader_cache_dir[0] = '\0';
    const char *slash = internal_data_path ? strrchr(internal_data_path, '/') : NULL;
    if (slash == NULL || slash == internal_data_path) return;
    int n = snprintf(g_shader_cache_dir, sizeof(g_shader_cache_dir), "%.*s/code_cache",
        (int)(slash - internal_data_path), internal_data_path);
    if (n <= 0 || (size_t)n >= sizeof(g_shader_cache_dir)) g_shader_cache_dir[0] = '\0';
}

const char *game_host_shader_cache_dir(void) { return g_shader_cache_dir; }

uint64_t game_host_vm_ptr(void) {
    return (uint64_t)atomic_load_explicit(&g_java_vm, memory_order_acquire);
}

uint64_t game_host_activity_ptr(void) {
    return (uint64_t)atomic_load_explicit(&g_activity_ref, memory_order_acquire);
}

static uint32_t float_to_bits(float v) {
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof(b));
    return b;
}

static float bits_to_float(uint32_t b) {
    float v = 0.0f;
    memcpy(&v, &b, sizeof(v));
    return v;
}

void game_host_set_gpu_info(const char *name, const char *backend) {
    if (!name || !name[0]) return;
    if (backend && backend[0]) {
        snprintf(g_gpu_label, sizeof(g_gpu_label), "%s  %s", name, backend);
    } else {
        snprintf(g_gpu_label, sizeof(g_gpu_label), "%s", name);
    }
}

void game_host_set_gpu_supported(bool supported) {
    atomic_store_explicit(&g_gpu_supported, supported ? 1u : 0u, memory_order_relaxed);
}

void game_host_add_gpu_time_ns(uint64_t dt_ns) {
    if (dt_ns > 0u && dt_ns < 2000000000uLL) {
        atomic_fetch_add_explicit(&g_gpu_time_ns, dt_ns, memory_order_relaxed);
    }
}

void game_host_record_render_stats(
    uint32_t target_w,
    uint32_t target_h,
    float render_ms,
    float ui_ms,
    float copy_ms,
    uint32_t is_shared,
    uint32_t msaa) {
    atomic_store_explicit(&g_target_w, target_w, memory_order_relaxed);
    atomic_store_explicit(&g_target_h, target_h, memory_order_relaxed);
    atomic_store_explicit(&g_render_ms_bits, float_to_bits(render_ms), memory_order_relaxed);
    atomic_store_explicit(&g_ui_ms_bits, float_to_bits(ui_ms), memory_order_relaxed);
    atomic_store_explicit(&g_copy_ms_bits, float_to_bits(copy_ms), memory_order_relaxed);
    atomic_store_explicit(&g_is_shared, is_shared, memory_order_relaxed);
    atomic_store_explicit(&g_msaa, msaa > 0u ? msaa : 1u, memory_order_relaxed);
}

static uint64_t clock_ns(clockid_t clk) {
    struct timespec ts = { 0 };
    if (clock_gettime(clk, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000000uLL + (uint64_t)ts.tv_nsec;
}

static void read_proc_status(uint64_t *rss_bytes, uint32_t *threads) {
    *rss_bytes = 0u;
    *threads = 0u;
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return;
    char line[256];
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + 6, "%lu", &kb) == 1) *rss_bytes = (uint64_t)kb * 1024uLL;
        } else if (strncmp(line, "Threads:", 8) == 0) {
            unsigned int t = 0;
            if (sscanf(line + 8, "%u", &t) == 1) *threads = t;
        }
    }
    fclose(fp);
}

void game_host_telemetry(GameHostTelemetry *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->process_cpu_ns = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    out->thread_cpu_ns = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    read_proc_status(&out->rss_bytes, &out->threads);
    long cores = sysconf(_SC_NPROCESSORS_CONF);
    out->cpu_cores = cores > 0 ? (uint32_t)cores : 1u;
    out->gpu_time_ns = atomic_load_explicit(&g_gpu_time_ns, memory_order_relaxed);
    out->gpu_supported = atomic_load_explicit(&g_gpu_supported, memory_order_relaxed);
    out->target_w = atomic_load_explicit(&g_target_w, memory_order_relaxed);
    out->target_h = atomic_load_explicit(&g_target_h, memory_order_relaxed);
    out->render_ms = bits_to_float(atomic_load_explicit(&g_render_ms_bits, memory_order_relaxed));
    out->ui_ms = bits_to_float(atomic_load_explicit(&g_ui_ms_bits, memory_order_relaxed));
    out->copy_ms = bits_to_float(atomic_load_explicit(&g_copy_ms_bits, memory_order_relaxed));
    out->is_shared_route = atomic_load_explicit(&g_is_shared, memory_order_relaxed);
    out->msaa_samples = atomic_load_explicit(&g_msaa, memory_order_relaxed);
}

uint32_t game_host_gpu_name(uint8_t *out, size_t len) {
    if (!out || len == 0u) return 0u;
    size_t n = strlen(g_gpu_label);
    if (n > len) n = len;
    if (n > 0u) memcpy(out, g_gpu_label, n);
    return (uint32_t)n;
}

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
