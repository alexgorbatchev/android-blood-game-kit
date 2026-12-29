// Android native platform backend for persistent atomic saves, bundled APK assets,
// haptics, accelerometer/gyroscope sensors, Back button interception, keep-screen-on,
// and audio focus tracking.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "platform_android.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__ANDROID__)
#include <android/asset_manager.h>
#include <android/sensor.h>
#include <jni.h>
#endif

#define PLATFORM_MAX_KEY_LEN  128u
#define PLATFORM_MAX_PATH_LEN 512u
#define PLATFORM_BUF_LEN      1024u
#define PLATFORM_SENSOR_RATE_US 16667
#define PLATFORM_LIFECYCLE_CAP  16u
#define PLATFORM_MAX_CRASH_LOG_BYTES (4u * 1024u * 1024u)
#define ANDROID_FLAG_KEEP_SCREEN_ON 128
#define ANDROID_STREAM_MUSIC 3
#define ANDROID_AUDIOFOCUS_GAIN 1
#define ANDROID_AUDIOFOCUS_REQUEST_GRANTED 1
#define PLATFORM_AUDIO_FOCUS_FULL   1.0f
#define PLATFORM_AUDIO_FOCUS_DUCKED 0.25f
#define PLATFORM_AUDIO_FOCUS_NONE   0.0f

static pthread_mutex_t g_state_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_asset_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sensor_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_touch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_lifecycle_mu = PTHREAD_MUTEX_INITIALIZER;

static char g_save_dir[PLATFORM_BUF_LEN] = "";
static char g_package_name[256] = "";
static char g_crash_log_path[PLATFORM_BUF_LEN] = "";
static _Atomic bool g_crash_log_ready = false;

static const int k_crash_signals[4] = { SIGSEGV, SIGABRT, SIGBUS, SIGFPE };
static struct sigaction g_prev_crash_actions[4];
static _Atomic bool g_crash_handlers_installed = false;
static volatile sig_atomic_t g_in_crash_handler = 0;

static GameTouchPoint g_touches[GAME_MAX_TOUCH_POINTS];
static uint32_t g_touch_count = 0u;

static uint32_t g_lifecycle_ring[PLATFORM_LIFECYCLE_CAP];
static uint32_t g_lifecycle_head = 0u;
static uint32_t g_lifecycle_count = 0u;

static _Atomic bool g_back_intercept = false;
static _Atomic bool g_back_pressed = false;
static _Atomic bool g_back_intercepted_press = false;
static _Atomic bool g_window_audio_focus = false;
static _Atomic bool g_os_audio_focus = false;
static _Atomic float g_audio_focus_level = PLATFORM_AUDIO_FOCUS_NONE;
static _Atomic bool g_keep_screen_on = false;
static _Atomic bool g_keep_screen_on_dirty = false;

static pthread_t g_ui_thread;
static _Atomic bool g_has_ui_thread = false;

#if defined(__ANDROID__)
static ANativeActivity *g_activity = NULL;
static AAssetManager *g_asset_manager = NULL;
static ALooper *g_ui_looper = NULL;

static ASensorManager *g_sensor_mgr = NULL;
static const ASensor *g_accel_sensor = NULL;
static const ASensor *g_gyro_sensor = NULL;
static ASensorEventQueue *g_sensor_queue = NULL;
static bool g_sensors_wanted = false;
static bool g_sensors_paused = true;
static bool g_sensors_active = false;
static GameSensorState g_sensor_state = { 0 };
#endif

// --- Path / key validation ---

static bool is_safe_key_char(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') ||
           c == '.' || c == '_' || c == '-';
}

static bool sanitize_save_key(const uint8_t *key, size_t key_len, char out[PLATFORM_MAX_KEY_LEN + 1u]) {
    if (!key || key_len == 0u || key_len > PLATFORM_MAX_KEY_LEN) return false;
    if (key_len == 1u && key[0] == '.') return false;
    for (size_t i = 0u; i < key_len; i++) {
        uint8_t c = key[i];
        if (!is_safe_key_char(c)) return false;
        if (c == '.' && i + 1u < key_len && key[i + 1u] == '.') return false;
        out[i] = (char)c;
    }
    out[key_len] = '\0';
    return true;
}

static bool sanitize_asset_path(const uint8_t *path, size_t path_len, char out[PLATFORM_MAX_PATH_LEN]) {
    if (!path || path_len == 0u || path_len >= PLATFORM_MAX_PATH_LEN) return false;
    if (path[0] == '/') return false;
    size_t seg_start = 0u;
    for (size_t i = 0u; i <= path_len; i++) {
        uint8_t c = (i < path_len) ? path[i] : (uint8_t)'/';
        if (i < path_len) {
            if (c == '\0' || c == '\\' || c < 0x20u) return false;
            out[i] = (char)c;
        }
        if (c == '/') {
            size_t seg_len = i - seg_start;
            if (seg_len == 2u && path[seg_start] == '.' && path[seg_start + 1u] == '.') {
                return false;
            }
            seg_start = i + 1u;
        }
    }
    out[path_len] = '\0';
    return true;
}

static bool mkdir_p(const char *dir, mode_t mode) {
    if (!dir || !dir[0]) return false;
    char tmp[PLATFORM_BUF_LEN];
    size_t len = strlen(dir);
    if (len == 0u || len >= sizeof(tmp)) return false;
    memcpy(tmp, dir, len + 1u);
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, mode) != 0 && errno != EEXIST) return false;
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return false;
    struct stat st;
    return stat(tmp, &st) == 0 && S_ISDIR(st.st_mode);
}

static bool build_save_paths(
    const uint8_t *key,
    size_t key_len,
    char dir_out[PLATFORM_BUF_LEN],
    char path_out[PLATFORM_BUF_LEN],
    char tmp_out[PLATFORM_BUF_LEN]) {
    char clean_key[PLATFORM_MAX_KEY_LEN + 1u];
    if (!sanitize_save_key(key, key_len, clean_key)) return false;

    pthread_mutex_lock(&g_state_mu);
    size_t dir_len = strlen(g_save_dir);
    if (dir_len == 0u || dir_len >= PLATFORM_BUF_LEN) {
        pthread_mutex_unlock(&g_state_mu);
        return false;
    }
    memcpy(dir_out, g_save_dir, dir_len + 1u);
    pthread_mutex_unlock(&g_state_mu);

    int n = snprintf(path_out, PLATFORM_BUF_LEN, "%s/%s.dat", dir_out, clean_key);
    if (n <= 0 || (size_t)n >= PLATFORM_BUF_LEN) return false;
    if (tmp_out) {
        int tn = snprintf(tmp_out, PLATFORM_BUF_LEN, "%s/%s.dat.tmp", dir_out, clean_key);
        if (tn <= 0 || (size_t)tn >= PLATFORM_BUF_LEN) return false;
    }
    return true;
}

// --- Atomic persistent saves (i1) ---

int64_t game_host_save_size(const uint8_t *key, size_t key_len) {
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_save_paths(key, key_len, dir, path, NULL)) return -1;
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return -1;
    return (int64_t)st.st_size;
}

int64_t game_host_save_read(const uint8_t *key, size_t key_len, uint8_t *out, size_t out_len) {
    if (!out && out_len > 0u) return -1;
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_save_paths(key, key_len, dir, path, NULL)) return -1;

    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;

    struct stat st;
    int fd = fileno(fp);
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        fclose(fp);
        return -1;
    }

    size_t total = 0u;
    while (total < out_len) {
        size_t got = fread(out + total, 1u, out_len - total, fp);
        total += got;
        if (got == 0u) {
            if (ferror(fp)) {
                fclose(fp);
                return -1;
            }
            break;
        }
    }
    fclose(fp);
    return (int64_t)total;
}

bool game_host_save_write(const uint8_t *key, size_t key_len, const uint8_t *data, size_t data_len) {
    if (!data && data_len > 0u) return false;
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    char tmp[PLATFORM_BUF_LEN];
    if (!build_save_paths(key, key_len, dir, path, tmp)) return false;

    pthread_mutex_lock(&g_save_mu);
    bool ok = false;
    FILE *fp = NULL;

    if (!mkdir_p(dir, 0700)) goto done;

    fp = fopen(tmp, "wb");
    if (!fp) goto done;

    if (data_len > 0u && fwrite(data, 1u, data_len, fp) != data_len) goto done;
    if (fflush(fp) != 0) goto done;

    int fd = fileno(fp);
    if (fd < 0 || fsync(fd) != 0) goto done;

    if (fclose(fp) != 0) {
        fp = NULL;
        goto done;
    }
    fp = NULL;

    if (rename(tmp, path) != 0) goto done;

    int dfd = open(dir, O_RDONLY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
    ok = true;

done:
    if (fp) fclose(fp);
    if (!ok) (void)unlink(tmp);
    pthread_mutex_unlock(&g_save_mu);
    return ok;
}

bool game_host_save_delete(const uint8_t *key, size_t key_len) {
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_save_paths(key, key_len, dir, path, NULL)) return false;

    pthread_mutex_lock(&g_save_mu);
    bool ok = (unlink(path) == 0 || errno == ENOENT);
    pthread_mutex_unlock(&g_save_mu);
    return ok;
}

// --- Back interception & audio focus state ---

#if defined(__ANDROID__)
static bool request_audio_focus_jni(ANativeActivity *activity);
#endif

static void update_audio_focus_level(void) {
    bool win = atomic_load_explicit(&g_window_audio_focus, memory_order_acquire);
#if defined(__ANDROID__)
    bool os = atomic_load_explicit(&g_os_audio_focus, memory_order_acquire);
    float level = PLATFORM_AUDIO_FOCUS_NONE;
    if (os) {
        level = win ? PLATFORM_AUDIO_FOCUS_FULL : PLATFORM_AUDIO_FOCUS_DUCKED;
    }
    atomic_store_explicit(&g_audio_focus_level, level, memory_order_release);
#else
    float level = win ? PLATFORM_AUDIO_FOCUS_FULL : PLATFORM_AUDIO_FOCUS_NONE;
    atomic_store_explicit(&g_audio_focus_level, level, memory_order_release);
#endif
}

void platform_android_set_audio_focus(bool focused) {
    bool prev = atomic_exchange_explicit(&g_window_audio_focus, focused, memory_order_acq_rel);
#if defined(__ANDROID__)
    if (focused && !prev) {
        pthread_mutex_lock(&g_state_mu);
        ANativeActivity *activity = g_activity;
        if (activity && !atomic_load_explicit(&g_os_audio_focus, memory_order_acquire)) {
            bool granted = request_audio_focus_jni(activity);
            atomic_store_explicit(&g_os_audio_focus, granted, memory_order_release);
        }
        pthread_mutex_unlock(&g_state_mu);
    }
#else
    (void)prev;
#endif
    update_audio_focus_level();
}

bool game_host_has_audio_focus(void) {
    bool win = atomic_load_explicit(&g_window_audio_focus, memory_order_acquire);
#if defined(__ANDROID__)
    bool os = atomic_load_explicit(&g_os_audio_focus, memory_order_acquire);
    return win && os;
#else
    return win;
#endif
}

float game_host_audio_focus_level(void) {
    return atomic_load_explicit(&g_audio_focus_level, memory_order_acquire);
}

// --- Multi-touch pointer snapshot ---

void platform_android_set_touches(const GameTouchPoint *points, size_t count) {
    pthread_mutex_lock(&g_touch_mu);
    memset(g_touches, 0, sizeof(g_touches));
    size_t n = count > GAME_MAX_TOUCH_POINTS ? GAME_MAX_TOUCH_POINTS : count;
    if (points && n > 0u) {
        memcpy(g_touches, points, n * sizeof(GameTouchPoint));
        for (size_t i = 0u; i < n; i++) {
            g_touches[i].active = 1u;
        }
    } else {
        n = 0u;
    }
    g_touch_count = (uint32_t)n;
    pthread_mutex_unlock(&g_touch_mu);
}

void platform_android_clear_touches(void) {
    pthread_mutex_lock(&g_touch_mu);
    memset(g_touches, 0, sizeof(g_touches));
    g_touch_count = 0u;
    pthread_mutex_unlock(&g_touch_mu);
}

uint32_t game_host_poll_touches(GameTouchPoint *out, size_t cap) {
    pthread_mutex_lock(&g_touch_mu);
    uint32_t avail = g_touch_count;
    if (avail > GAME_MAX_TOUCH_POINTS) avail = GAME_MAX_TOUCH_POINTS;
    uint32_t written = 0u;
    if (out && cap > 0u && avail > 0u) {
        size_t n = (size_t)avail < cap ? (size_t)avail : cap;
        memcpy(out, g_touches, n * sizeof(GameTouchPoint));
        written = (uint32_t)n;
    }
    pthread_mutex_unlock(&g_touch_mu);
    return written;
}

// --- Lifecycle event ring queue ---

void platform_android_push_lifecycle(uint32_t event) {
    if (event == GAME_LIFECYCLE_NONE) return;
    pthread_mutex_lock(&g_lifecycle_mu);
    if (g_lifecycle_count < PLATFORM_LIFECYCLE_CAP) {
        uint32_t tail = (g_lifecycle_head + g_lifecycle_count) % PLATFORM_LIFECYCLE_CAP;
        g_lifecycle_ring[tail] = event;
        g_lifecycle_count++;
    } else {
        g_lifecycle_ring[g_lifecycle_head] = event;
        g_lifecycle_head = (g_lifecycle_head + 1u) % PLATFORM_LIFECYCLE_CAP;
    }
    pthread_mutex_unlock(&g_lifecycle_mu);
}

static void platform_android_clear_lifecycle(void) {
    pthread_mutex_lock(&g_lifecycle_mu);
    g_lifecycle_head = 0u;
    g_lifecycle_count = 0u;
    memset(g_lifecycle_ring, 0, sizeof(g_lifecycle_ring));
    pthread_mutex_unlock(&g_lifecycle_mu);
}

uint32_t game_host_poll_lifecycle(void) {
    pthread_mutex_lock(&g_lifecycle_mu);
    if (g_lifecycle_count == 0u) {
        pthread_mutex_unlock(&g_lifecycle_mu);
        return GAME_LIFECYCLE_NONE;
    }
    uint32_t ev = g_lifecycle_ring[g_lifecycle_head];
    g_lifecycle_head = (g_lifecycle_head + 1u) % PLATFORM_LIFECYCLE_CAP;
    g_lifecycle_count--;
    pthread_mutex_unlock(&g_lifecycle_mu);
    return ev;
}

// --- Crash / diagnostic log persistence ---

static size_t crash_append_str(char *dst, size_t cap, size_t pos, const char *src) {
    if (!src) return pos;
    while (*src != '\0' && pos < cap) {
        dst[pos++] = *src++;
    }
    return pos;
}

static size_t crash_append_i64(char *dst, size_t cap, size_t pos, int64_t val) {
    char tmp[32];
    size_t len = 0u;
    uint64_t mag = 0u;
    if (val < 0) {
        if (pos < cap) dst[pos++] = '-';
        mag = (uint64_t)(-(val + 1)) + 1uLL;
    } else {
        mag = (uint64_t)val;
    }
    if (mag == 0u) {
        tmp[len++] = '0';
    } else {
        while (mag > 0u && len < sizeof(tmp)) {
            tmp[len++] = (char)('0' + (mag % 10u));
            mag /= 10u;
        }
    }
    while (len > 0u && pos < cap) {
        dst[pos++] = tmp[--len];
    }
    return pos;
}

static void crash_write_all_fd(int fd, const char *buf, size_t len) {
    size_t off = 0u;
    while (off < len) {
        ssize_t w = write(fd, buf + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (w == 0) break;
        off += (size_t)w;
    }
}

static void crash_signal_handler(int sig, siginfo_t *info, void *ucontext) {
    if (g_in_crash_handler == 0) {
        g_in_crash_handler = 1;
        if (atomic_load_explicit(&g_crash_log_ready, memory_order_acquire) &&
            g_crash_log_path[0] != '\0') {
            char msg[128];
            size_t pos = 0u;
            pos = crash_append_str(msg, sizeof(msg), pos, "signal=");
            pos = crash_append_i64(msg, sizeof(msg), pos, (int64_t)sig);
            pos = crash_append_str(msg, sizeof(msg), pos, " timestamp=");
            pos = crash_append_i64(msg, sizeof(msg), pos, (int64_t)time(NULL));
            pos = crash_append_str(msg, sizeof(msg), pos, "\n");
            int fd = open(g_crash_log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (fd >= 0) {
                crash_write_all_fd(fd, msg, pos);
                (void)close(fd);
            }
        }
    }

    for (size_t i = 0u; i < 4u; i++) {
        if (k_crash_signals[i] == sig) {
            const struct sigaction *prev = &g_prev_crash_actions[i];
            if ((prev->sa_flags & SA_SIGINFO) != 0 && prev->sa_sigaction != NULL) {
                (void)sigaction(sig, prev, NULL);
                prev->sa_sigaction(sig, info, ucontext);
            } else if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN &&
                       prev->sa_handler != NULL) {
                (void)sigaction(sig, prev, NULL);
                prev->sa_handler(sig);
            }
            break;
        }
    }

    struct sigaction dfl;
    memset(&dfl, 0, sizeof(dfl));
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    (void)sigaction(sig, &dfl, NULL);
    (void)raise(sig);
}

static void platform_install_crash_handlers(void) {
    if (atomic_exchange_explicit(&g_crash_handlers_installed, true, memory_order_acq_rel)) {
        return;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crash_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND | SA_NODEFER;
    for (size_t i = 0u; i < 4u; i++) {
        (void)sigaction(k_crash_signals[i], &sa, &g_prev_crash_actions[i]);
    }
}

static bool build_crash_log_path(char dir_out[PLATFORM_BUF_LEN], char path_out[PLATFORM_BUF_LEN]) {
    pthread_mutex_lock(&g_state_mu);
    size_t dir_len = strlen(g_save_dir);
    if (dir_len == 0u || dir_len >= PLATFORM_BUF_LEN) {
        pthread_mutex_unlock(&g_state_mu);
        return false;
    }
    memcpy(dir_out, g_save_dir, dir_len + 1u);
    pthread_mutex_unlock(&g_state_mu);

    int n = snprintf(path_out, PLATFORM_BUF_LEN, "%s/last_crash.log", dir_out);
    return n > 0 && (size_t)n < PLATFORM_BUF_LEN;
}

int64_t game_host_crash_log_size(void) {
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_crash_log_path(dir, path)) return -1;
    pthread_mutex_lock(&g_save_mu);
    struct stat st;
    int64_t size = -1;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
        size = (int64_t)st.st_size;
    }
    pthread_mutex_unlock(&g_save_mu);
    return size;
}

int64_t game_host_crash_log_read(uint8_t *out, size_t out_len) {
    if (!out && out_len > 0u) return -1;
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_crash_log_path(dir, path)) return -1;

    pthread_mutex_lock(&g_save_mu);
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        pthread_mutex_unlock(&g_save_mu);
        return -1;
    }
    struct stat st;
    int fd = fileno(fp);
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        fclose(fp);
        pthread_mutex_unlock(&g_save_mu);
        return -1;
    }
    size_t total = 0u;
    while (total < out_len) {
        size_t got = fread(out + total, 1u, out_len - total, fp);
        total += got;
        if (got == 0u) {
            if (ferror(fp)) {
                fclose(fp);
                pthread_mutex_unlock(&g_save_mu);
                return -1;
            }
            break;
        }
    }
    fclose(fp);
    pthread_mutex_unlock(&g_save_mu);
    return (int64_t)total;
}

bool game_host_crash_log_write(const uint8_t *msg, size_t msg_len) {
    if (!msg || msg_len == 0u || msg_len > PLATFORM_MAX_CRASH_LOG_BYTES) return false;
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_crash_log_path(dir, path)) return false;

    pthread_mutex_lock(&g_save_mu);
    bool ok = false;
    int fd = -1;
    if (!mkdir_p(dir, 0700)) goto done;

    struct stat st;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
        (uint64_t)st.st_size + (uint64_t)msg_len > PLATFORM_MAX_CRASH_LOG_BYTES) {
        goto done;
    }

    fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd < 0) goto done;

    size_t off = 0u;
    while (off < msg_len) {
        ssize_t w = write(fd, msg + off, msg_len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            goto done;
        }
        if (w == 0) goto done;
        off += (size_t)w;
    }
    (void)fsync(fd);
    if (close(fd) != 0) {
        fd = -1;
        goto done;
    }
    fd = -1;
    ok = true;

done:
    if (fd >= 0) (void)close(fd);
    pthread_mutex_unlock(&g_save_mu);
    return ok;
}

bool game_host_crash_log_clear(void) {
    char dir[PLATFORM_BUF_LEN];
    char path[PLATFORM_BUF_LEN];
    if (!build_crash_log_path(dir, path)) return false;

    pthread_mutex_lock(&g_save_mu);
    bool ok = (unlink(path) == 0 || errno == ENOENT);
    pthread_mutex_unlock(&g_save_mu);
    return ok;
}

void game_host_set_sim_tilt(float tx, float ty) {
    (void)tx;
    (void)ty;
}

void game_host_set_back_intercept(bool enabled) {
    atomic_store_explicit(&g_back_intercept, enabled, memory_order_release);
    if (!enabled) {
        atomic_store_explicit(&g_back_pressed, false, memory_order_release);
    }
}

bool game_host_poll_back_pressed(void) {
    return atomic_exchange_explicit(&g_back_pressed, false, memory_order_acq_rel);
}

bool platform_android_back_intercept_enabled(void) {
    return atomic_load_explicit(&g_back_intercept, memory_order_acquire);
}

void platform_android_note_back_pressed(void) {
    atomic_store_explicit(&g_back_pressed, true, memory_order_release);
    atomic_store_explicit(&g_back_intercepted_press, true, memory_order_release);
}

bool platform_android_take_back_intercepted_press(void) {
    return atomic_exchange_explicit(&g_back_intercepted_press, false, memory_order_acq_rel);
}

#if defined(__ANDROID__)

// --- JNI helpers ---

static bool jni_clear_ex(JNIEnv *env) {
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return true;
    }
    return false;
}

static JNIEnv *jni_attach(JavaVM *vm, bool *attached) {
    *attached = false;
    if (!vm) return NULL;
    void *raw = NULL;
    jint rc = (*vm)->GetEnv(vm, &raw, JNI_VERSION_1_6);
    if (rc == JNI_OK) return (JNIEnv *)raw;
    if (rc != JNI_EDETACHED) return NULL;
    JNIEnv *env = NULL;
    if ((*vm)->AttachCurrentThread(vm, &env, NULL) != JNI_OK || !env) return NULL;
    *attached = true;
    return env;
}

static void jni_detach(JavaVM *vm, bool attached) {
    if (attached && vm) (void)(*vm)->DetachCurrentThread(vm);
}

static void query_package_name(ANativeActivity *activity) {
    g_package_name[0] = '\0';
    if (!activity || !activity->vm || !activity->clazz) return;
    bool attached = false;
    JNIEnv *env = jni_attach(activity->vm, &attached);
    if (!env) return;

    jclass act_cls = (*env)->GetObjectClass(env, activity->clazz);
    jstring pkg_str = NULL;
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_pkg = (*env)->GetMethodID(env, act_cls, "getPackageName", "()Ljava/lang/String;");
    if (!m_pkg || jni_clear_ex(env)) goto done;

    pkg_str = (jstring)(*env)->CallObjectMethod(env, activity->clazz, m_pkg);
    if (!pkg_str || jni_clear_ex(env)) goto done;

    const char *utf = (*env)->GetStringUTFChars(env, pkg_str, NULL);
    if (utf) {
        snprintf(g_package_name, sizeof(g_package_name), "%s", utf);
        (*env)->ReleaseStringUTFChars(env, pkg_str, utf);
    }

done:
    if (pkg_str) (*env)->DeleteLocalRef(env, pkg_str);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    jni_detach(activity->vm, attached);
}

static void apply_keep_screen_on_jni(ANativeActivity *activity, bool on) {
    if (!activity || !activity->vm || !activity->clazz) return;
    bool attached = false;
    JNIEnv *env = jni_attach(activity->vm, &attached);
    if (!env) return;

    jclass act_cls = NULL;
    jobject window = NULL;
    jclass win_cls = NULL;

    act_cls = (*env)->GetObjectClass(env, activity->clazz);
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_win = (*env)->GetMethodID(env, act_cls, "getWindow", "()Landroid/view/Window;");
    if (!m_win || jni_clear_ex(env)) goto done;

    window = (*env)->CallObjectMethod(env, activity->clazz, m_win);
    if (!window || jni_clear_ex(env)) goto done;

    win_cls = (*env)->GetObjectClass(env, window);
    if (!win_cls || jni_clear_ex(env)) goto done;

    const char *method_name = on ? "addFlags" : "clearFlags";
    jmethodID m_flags = (*env)->GetMethodID(env, win_cls, method_name, "(I)V");
    if (!m_flags || jni_clear_ex(env)) goto done;

    (*env)->CallVoidMethod(env, window, m_flags, (jint)ANDROID_FLAG_KEEP_SCREEN_ON);
    (void)jni_clear_ex(env);

done:
    if (win_cls) (*env)->DeleteLocalRef(env, win_cls);
    if (window) (*env)->DeleteLocalRef(env, window);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    jni_detach(activity->vm, attached);
}

static bool request_audio_focus_jni(ANativeActivity *activity) {
    if (!activity || !activity->vm || !activity->clazz) return false;
    bool attached = false;
    JNIEnv *env = jni_attach(activity->vm, &attached);
    if (!env) return false;

    bool granted = false;
    jclass act_cls = NULL;
    jstring svc_name = NULL;
    jobject audio_mgr = NULL;
    jclass audio_cls = NULL;

    act_cls = (*env)->GetObjectClass(env, activity->clazz);
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_svc = (*env)->GetMethodID(
        env, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
    if (!m_svc || jni_clear_ex(env)) goto done;

    svc_name = (*env)->NewStringUTF(env, "audio");
    if (!svc_name || jni_clear_ex(env)) goto done;

    audio_mgr = (*env)->CallObjectMethod(env, activity->clazz, m_svc, svc_name);
    if (!audio_mgr || jni_clear_ex(env)) goto done;

    audio_cls = (*env)->GetObjectClass(env, audio_mgr);
    if (!audio_cls || jni_clear_ex(env)) goto done;

    jmethodID m_req = (*env)->GetMethodID(
        env,
        audio_cls,
        "requestAudioFocus",
        "(Landroid/media/AudioManager$OnAudioFocusChangeListener;II)I");
    if (!m_req || jni_clear_ex(env)) goto done;

    jint res = (*env)->CallIntMethod(
        env,
        audio_mgr,
        m_req,
        (jobject)NULL,
        (jint)ANDROID_STREAM_MUSIC,
        (jint)ANDROID_AUDIOFOCUS_GAIN);
    if (!jni_clear_ex(env)) {
        granted = (res == ANDROID_AUDIOFOCUS_REQUEST_GRANTED);
    }

done:
    if (audio_cls) (*env)->DeleteLocalRef(env, audio_cls);
    if (audio_mgr) (*env)->DeleteLocalRef(env, audio_mgr);
    if (svc_name) (*env)->DeleteLocalRef(env, svc_name);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    jni_detach(activity->vm, attached);
    return granted;
}

static void abandon_audio_focus_jni(ANativeActivity *activity) {
    if (!activity || !activity->vm || !activity->clazz) return;
    bool attached = false;
    JNIEnv *env = jni_attach(activity->vm, &attached);
    if (!env) return;

    jclass act_cls = NULL;
    jstring svc_name = NULL;
    jobject audio_mgr = NULL;
    jclass audio_cls = NULL;

    act_cls = (*env)->GetObjectClass(env, activity->clazz);
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_svc = (*env)->GetMethodID(
        env, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
    if (!m_svc || jni_clear_ex(env)) goto done;

    svc_name = (*env)->NewStringUTF(env, "audio");
    if (!svc_name || jni_clear_ex(env)) goto done;

    audio_mgr = (*env)->CallObjectMethod(env, activity->clazz, m_svc, svc_name);
    if (!audio_mgr || jni_clear_ex(env)) goto done;

    audio_cls = (*env)->GetObjectClass(env, audio_mgr);
    if (!audio_cls || jni_clear_ex(env)) goto done;

    jmethodID m_abandon = (*env)->GetMethodID(
        env,
        audio_cls,
        "abandonAudioFocus",
        "(Landroid/media/AudioManager$OnAudioFocusChangeListener;)I");
    if (!m_abandon || jni_clear_ex(env)) goto done;

    (void)(*env)->CallIntMethod(env, audio_mgr, m_abandon, (jobject)NULL);
    (void)jni_clear_ex(env);

done:
    if (audio_cls) (*env)->DeleteLocalRef(env, audio_cls);
    if (audio_mgr) (*env)->DeleteLocalRef(env, audio_mgr);
    if (svc_name) (*env)->DeleteLocalRef(env, svc_name);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    jni_detach(activity->vm, attached);
}

// --- Sensors (i3) ---

static void sensor_drain_locked(void) {
    if (!g_sensor_queue || !g_sensors_active) return;
    ASensorEvent events[16];
    ssize_t n = 0;
    while ((n = ASensorEventQueue_getEvents(g_sensor_queue, events, 16u)) > 0) {
        for (ssize_t i = 0; i < n; i++) {
            const ASensorEvent *ev = &events[i];
            if (ev->type == ASENSOR_TYPE_ACCELEROMETER) {
                g_sensor_state.accel_x = ev->acceleration.x;
                g_sensor_state.accel_y = ev->acceleration.y;
                g_sensor_state.accel_z = ev->acceleration.z;
                g_sensor_state.has_accel = 1u;
            } else if (ev->type == ASENSOR_TYPE_GYROSCOPE) {
                g_sensor_state.gyro_x = ev->gyro.x;
                g_sensor_state.gyro_y = ev->gyro.y;
                g_sensor_state.gyro_z = ev->gyro.z;
                g_sensor_state.has_gyro = 1u;
            }
        }
    }
}

static int sensor_looper_cb(int fd, int events, void *data) {
    (void)fd;
    (void)events;
    (void)data;
    pthread_mutex_lock(&g_sensor_mu);
    sensor_drain_locked();
    pthread_mutex_unlock(&g_sensor_mu);
    return 1;
}

static void sensor_sync_locked(void) {
    bool should_run = g_sensors_wanted && !g_sensors_paused && g_ui_looper != NULL;
    if (should_run && !g_sensors_active) {
        if (!g_sensor_mgr) {
            const char *pkg = g_package_name[0] ? g_package_name : NULL;
            g_sensor_mgr = ASensorManager_getInstanceForPackage(pkg);
            if (g_sensor_mgr) {
                g_accel_sensor = ASensorManager_getDefaultSensor(g_sensor_mgr, ASENSOR_TYPE_ACCELEROMETER);
                g_gyro_sensor = ASensorManager_getDefaultSensor(g_sensor_mgr, ASENSOR_TYPE_GYROSCOPE);
            }
        }
        if (g_sensor_mgr && !g_sensor_queue) {
            g_sensor_queue = ASensorManager_createEventQueue(
                g_sensor_mgr, g_ui_looper, ALOOPER_POLL_CALLBACK, sensor_looper_cb, NULL);
        }
        if (g_sensor_queue) {
            bool any_ok = false;
            if (g_accel_sensor) {
                if (ASensorEventQueue_enableSensor(g_sensor_queue, g_accel_sensor) == 0) {
                    int32_t min_d = ASensor_getMinDelay(g_accel_sensor);
                    int32_t rate = min_d > PLATFORM_SENSOR_RATE_US ? min_d : PLATFORM_SENSOR_RATE_US;
                    (void)ASensorEventQueue_setEventRate(g_sensor_queue, g_accel_sensor, rate);
                    g_sensor_state.has_accel = 1u;
                    any_ok = true;
                }
            }
            if (g_gyro_sensor) {
                if (ASensorEventQueue_enableSensor(g_sensor_queue, g_gyro_sensor) == 0) {
                    int32_t min_d = ASensor_getMinDelay(g_gyro_sensor);
                    int32_t rate = min_d > PLATFORM_SENSOR_RATE_US ? min_d : PLATFORM_SENSOR_RATE_US;
                    (void)ASensorEventQueue_setEventRate(g_sensor_queue, g_gyro_sensor, rate);
                    g_sensor_state.has_gyro = 1u;
                    any_ok = true;
                }
            }
            g_sensors_active = any_ok;
        }
    } else if (!should_run && g_sensors_active) {
        if (g_sensor_queue) {
            if (g_accel_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_accel_sensor);
            if (g_gyro_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_gyro_sensor);
        }
        g_sensors_active = false;
        if (!g_sensors_wanted) {
            memset(&g_sensor_state, 0, sizeof(g_sensor_state));
        }
    }
}

void game_host_sensors_enabled(bool on) {
    pthread_mutex_lock(&g_sensor_mu);
    g_sensors_wanted = on;
    if (!on) {
        memset(&g_sensor_state, 0, sizeof(g_sensor_state));
    }
    sensor_sync_locked();
    pthread_mutex_unlock(&g_sensor_mu);
}

void game_host_poll_sensors(GameSensorState *out) {
    if (!out) return;
    pthread_mutex_lock(&g_sensor_mu);
    sensor_drain_locked();
    *out = g_sensor_state;
    pthread_mutex_unlock(&g_sensor_mu);
}

// --- Lifecycle hooks ---

void platform_android_init(ANativeActivity *activity, ALooper *looper) {
    g_ui_thread = pthread_self();
    atomic_store_explicit(&g_has_ui_thread, true, memory_order_release);

    atomic_store_explicit(&g_back_intercept, false, memory_order_release);
    atomic_store_explicit(&g_back_pressed, false, memory_order_release);
    atomic_store_explicit(&g_back_intercepted_press, false, memory_order_release);
    atomic_store_explicit(&g_window_audio_focus, false, memory_order_release);
    atomic_store_explicit(&g_os_audio_focus, false, memory_order_release);
    atomic_store_explicit(&g_audio_focus_level, PLATFORM_AUDIO_FOCUS_NONE, memory_order_release);
    atomic_store_explicit(&g_keep_screen_on, false, memory_order_release);
    atomic_store_explicit(&g_keep_screen_on_dirty, false, memory_order_release);
    platform_android_clear_touches();
    platform_android_clear_lifecycle();

    pthread_mutex_lock(&g_state_mu);
    g_activity = activity;
    atomic_store_explicit(&g_crash_log_ready, false, memory_order_release);
    if (activity && activity->internalDataPath && activity->internalDataPath[0]) {
        snprintf(g_save_dir, sizeof(g_save_dir), "%s/saves", activity->internalDataPath);
        (void)mkdir_p(g_save_dir, 0700);
        int cn = snprintf(g_crash_log_path, sizeof(g_crash_log_path), "%s/last_crash.log", g_save_dir);
        if (cn > 0 && (size_t)cn < sizeof(g_crash_log_path)) {
            atomic_store_explicit(&g_crash_log_ready, true, memory_order_release);
        }
    } else {
        g_save_dir[0] = '\0';
        g_crash_log_path[0] = '\0';
    }
    query_package_name(activity);
    pthread_mutex_unlock(&g_state_mu);

    platform_install_crash_handlers();

    pthread_mutex_lock(&g_asset_mu);
    g_asset_manager = activity ? activity->assetManager : NULL;
    pthread_mutex_unlock(&g_asset_mu);

    pthread_mutex_lock(&g_sensor_mu);
    if (g_sensor_queue && g_sensor_mgr) {
        if (g_accel_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_accel_sensor);
        if (g_gyro_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_gyro_sensor);
        (void)ASensorManager_destroyEventQueue(g_sensor_mgr, g_sensor_queue);
        g_sensor_queue = NULL;
    }
    if (g_ui_looper) {
        ALooper_release(g_ui_looper);
        g_ui_looper = NULL;
    }
    if (looper) {
        ALooper_acquire(looper);
        g_ui_looper = looper;
    }
    g_sensors_paused = true;
    g_sensors_active = false;
    g_sensors_wanted = false;
    memset(&g_sensor_state, 0, sizeof(g_sensor_state));
    pthread_mutex_unlock(&g_sensor_mu);
}

void platform_android_on_resume(ANativeActivity *activity) {
    bool granted = request_audio_focus_jni(activity);
    atomic_store_explicit(&g_os_audio_focus, granted, memory_order_release);
    update_audio_focus_level();

    pthread_mutex_lock(&g_sensor_mu);
    g_sensors_paused = false;
    sensor_sync_locked();
    pthread_mutex_unlock(&g_sensor_mu);

    platform_android_sync_keep_screen_on(activity);
}

void platform_android_on_pause(void) {
    platform_android_clear_touches();

    pthread_mutex_lock(&g_state_mu);
    ANativeActivity *activity = g_activity;
    if (activity) {
        abandon_audio_focus_jni(activity);
    }
    pthread_mutex_unlock(&g_state_mu);
    atomic_store_explicit(&g_os_audio_focus, false, memory_order_release);
    update_audio_focus_level();

    pthread_mutex_lock(&g_sensor_mu);
    g_sensors_paused = true;
    sensor_sync_locked();
    pthread_mutex_unlock(&g_sensor_mu);
}

void platform_android_destroy(void) {
    atomic_store_explicit(&g_window_audio_focus, false, memory_order_release);
    atomic_store_explicit(&g_audio_focus_level, PLATFORM_AUDIO_FOCUS_NONE, memory_order_release);
    atomic_store_explicit(&g_back_pressed, false, memory_order_release);
    atomic_store_explicit(&g_back_intercepted_press, false, memory_order_release);
    platform_android_clear_touches();
    platform_android_clear_lifecycle();

    pthread_mutex_lock(&g_asset_mu);
    g_asset_manager = NULL;
    pthread_mutex_unlock(&g_asset_mu);

    pthread_mutex_lock(&g_sensor_mu);
    g_sensors_paused = true;
    g_sensors_wanted = false;
    if (g_sensor_queue && g_sensor_mgr) {
        if (g_accel_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_accel_sensor);
        if (g_gyro_sensor) (void)ASensorEventQueue_disableSensor(g_sensor_queue, g_gyro_sensor);
        (void)ASensorManager_destroyEventQueue(g_sensor_mgr, g_sensor_queue);
        g_sensor_queue = NULL;
    }
    g_sensors_active = false;
    memset(&g_sensor_state, 0, sizeof(g_sensor_state));
    if (g_ui_looper) {
        ALooper_release(g_ui_looper);
        g_ui_looper = NULL;
    }
    pthread_mutex_unlock(&g_sensor_mu);

    pthread_mutex_lock(&g_state_mu);
    bool had_os_focus = atomic_exchange_explicit(&g_os_audio_focus, false, memory_order_acq_rel);
    if (had_os_focus && g_activity) {
        abandon_audio_focus_jni(g_activity);
    }
    g_activity = NULL;
    pthread_mutex_unlock(&g_state_mu);
}

void platform_android_sync_keep_screen_on(ANativeActivity *activity) {
    if (!activity) return;
    bool on = atomic_load_explicit(&g_keep_screen_on, memory_order_acquire);
    bool dirty = atomic_exchange_explicit(&g_keep_screen_on_dirty, false, memory_order_acq_rel);
    if (dirty || on) {
        apply_keep_screen_on_jni(activity, on);
    }
}

// --- Bundled assets (i2) ---

int64_t game_host_asset_size(const uint8_t *path, size_t path_len) {
    char clean[PLATFORM_MAX_PATH_LEN];
    if (!sanitize_asset_path(path, path_len, clean)) return -1;

    pthread_mutex_lock(&g_asset_mu);
    int64_t result = -1;
    if (g_asset_manager) {
        AAsset *asset = AAssetManager_open(g_asset_manager, clean, AASSET_MODE_BUFFER);
        if (asset) {
            off64_t len = AAsset_getLength64(asset);
            if (len >= 0) result = (int64_t)len;
            AAsset_close(asset);
        }
    }
    pthread_mutex_unlock(&g_asset_mu);
    return result;
}

int64_t game_host_asset_read(const uint8_t *path, size_t path_len, uint8_t *out, size_t out_len) {
    if (!out && out_len > 0u) return -1;
    char clean[PLATFORM_MAX_PATH_LEN];
    if (!sanitize_asset_path(path, path_len, clean)) return -1;

    pthread_mutex_lock(&g_asset_mu);
    int64_t result = -1;
    if (g_asset_manager) {
        AAsset *asset = AAssetManager_open(g_asset_manager, clean, AASSET_MODE_BUFFER);
        if (asset) {
            off64_t total_len = AAsset_getLength64(asset);
            if (total_len >= 0) {
                size_t to_read = ((uint64_t)total_len > (uint64_t)out_len) ? out_len : (size_t)total_len;
                size_t got = 0u;
                bool ok = true;
                while (got < to_read) {
                    int r = AAsset_read(asset, out + got, to_read - got);
                    if (r < 0) {
                        ok = false;
                        break;
                    }
                    if (r == 0) break;
                    got += (size_t)r;
                }
                if (ok) result = (int64_t)got;
            }
            AAsset_close(asset);
        }
    }
    pthread_mutex_unlock(&g_asset_mu);
    return result;
}

// --- Haptics (i3) ---

void game_host_haptic(uint32_t kind, float strength) {
    jlong duration_ms = 10;
    int base_amp = 80;
    switch (kind) {
        case 0u: duration_ms = 10; base_amp = 80;  break; // Tap
        case 1u: duration_ms = 14; base_amp = 110; break; // Light
        case 2u: duration_ms = 22; base_amp = 170; break; // Medium
        case 3u: duration_ms = 36; base_amp = 240; break; // Heavy
        case 4u: duration_ms = 18; base_amp = 180; break; // Success
        case 5u: duration_ms = 48; base_amp = 255; break; // Error
        default: duration_ms = 10; base_amp = 80;  break;
    }

    float s = isfinite(strength) ? strength : 1.0f;
    if (s < 0.1f) s = 0.1f;
    if (s > 1.0f) s = 1.0f;
    int amp = (int)lroundf((float)base_amp * s);
    if (amp < 1) amp = 1;
    if (amp > 255) amp = 255;

    pthread_mutex_lock(&g_state_mu);
    ANativeActivity *activity = g_activity;
    if (!activity || !activity->vm || !activity->clazz) {
        pthread_mutex_unlock(&g_state_mu);
        return;
    }

    bool attached = false;
    JNIEnv *env = jni_attach(activity->vm, &attached);
    if (!env) {
        pthread_mutex_unlock(&g_state_mu);
        return;
    }

    jclass act_cls = NULL;
    jstring svc_name = NULL;
    jobject vibrator = NULL;
    jclass vib_cls = NULL;
    jclass ve_cls = NULL;
    jobject effect = NULL;

    act_cls = (*env)->GetObjectClass(env, activity->clazz);
    if (!act_cls || jni_clear_ex(env)) goto done;

    jmethodID m_svc = (*env)->GetMethodID(
        env, act_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
    if (!m_svc || jni_clear_ex(env)) goto done;

    svc_name = (*env)->NewStringUTF(env, "vibrator");
    if (!svc_name || jni_clear_ex(env)) goto done;

    vibrator = (*env)->CallObjectMethod(env, activity->clazz, m_svc, svc_name);
    if (!vibrator || jni_clear_ex(env)) goto done;

    vib_cls = (*env)->GetObjectClass(env, vibrator);
    if (!vib_cls || jni_clear_ex(env)) goto done;

    jmethodID m_has = (*env)->GetMethodID(env, vib_cls, "hasVibrator", "()Z");
    if (!jni_clear_ex(env) && m_has) {
        jboolean has = (*env)->CallBooleanMethod(env, vibrator, m_has);
        if (jni_clear_ex(env) || has != JNI_TRUE) goto done;
    }

    ve_cls = (*env)->FindClass(env, "android/os/VibrationEffect");
    if (!ve_cls || jni_clear_ex(env)) goto done;

    jmethodID m_one_shot = (*env)->GetStaticMethodID(
        env, ve_cls, "createOneShot", "(JI)Landroid/os/VibrationEffect;");
    if (!m_one_shot || jni_clear_ex(env)) goto done;

    effect = (*env)->CallStaticObjectMethod(env, ve_cls, m_one_shot, duration_ms, (jint)amp);
    if (!effect || jni_clear_ex(env)) goto done;

    jmethodID m_vibrate = (*env)->GetMethodID(
        env, vib_cls, "vibrate", "(Landroid/os/VibrationEffect;)V");
    if (!m_vibrate || jni_clear_ex(env)) goto done;

    (*env)->CallVoidMethod(env, vibrator, m_vibrate, effect);
    (void)jni_clear_ex(env);

done:
    if (effect) (*env)->DeleteLocalRef(env, effect);
    if (ve_cls) (*env)->DeleteLocalRef(env, ve_cls);
    if (vib_cls) (*env)->DeleteLocalRef(env, vib_cls);
    if (vibrator) (*env)->DeleteLocalRef(env, vibrator);
    if (svc_name) (*env)->DeleteLocalRef(env, svc_name);
    if (act_cls) (*env)->DeleteLocalRef(env, act_cls);
    jni_detach(activity->vm, attached);
    pthread_mutex_unlock(&g_state_mu);
}

// --- Keep screen on (i3) ---

void game_host_keep_screen_on(bool on) {
    atomic_store_explicit(&g_keep_screen_on, on, memory_order_release);
    atomic_store_explicit(&g_keep_screen_on_dirty, true, memory_order_release);

    if (!atomic_load_explicit(&g_has_ui_thread, memory_order_acquire) ||
        pthread_equal(pthread_self(), g_ui_thread) == 0) {
        return;
    }

    pthread_mutex_lock(&g_state_mu);
    ANativeActivity *activity = g_activity;
    if (activity) {
        atomic_store_explicit(&g_keep_screen_on_dirty, false, memory_order_release);
        apply_keep_screen_on_jni(activity, on);
    }
    pthread_mutex_unlock(&g_state_mu);
}

#else

int64_t game_host_asset_size(const uint8_t *path, size_t path_len) {
    (void)path;
    (void)path_len;
    return -1;
}

int64_t game_host_asset_read(const uint8_t *path, size_t path_len, uint8_t *out, size_t out_len) {
    (void)path;
    (void)path_len;
    (void)out;
    (void)out_len;
    return -1;
}

void game_host_haptic(uint32_t kind, float strength) {
    (void)kind;
    (void)strength;
}

void game_host_keep_screen_on(bool on) {
    atomic_store_explicit(&g_keep_screen_on, on, memory_order_release);
}

void game_host_sensors_enabled(bool on) {
    (void)on;
}

void game_host_poll_sensors(GameSensorState *out) {
    if (out) memset(out, 0, sizeof(*out));
}

#endif
