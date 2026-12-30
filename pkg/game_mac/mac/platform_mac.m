// macOS native platform backend implementing the frozen game_platform C ABI:
// - i1: atomic persistent saves under $GAME_SAVE_DIR or ~/Library/Application Support/blood-game-kit/<proc>/saves/
// - i2: bundled asset reads from CWD, bundle Resources, or ~/.local/share/blood-game-kit/assets/
// - i3: haptics/keep-screen-on/Back stubs, simulated sensors, multi-touch, lifecycle ring, crash log
#import <Foundation/Foundation.h>

#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define PLATFORM_MAX_KEY_LEN  128u
#define PLATFORM_MAX_PATH_LEN 512u
#define PLATFORM_BUF_LEN      1024u
#define PLATFORM_LIFECYCLE_CAP 16u
#define PLATFORM_MAX_CRASH_LOG_BYTES (4u * 1024u * 1024u)
#define GAME_MAX_TOUCH_POINTS 8u
#define PLATFORM_GRAVITY_MPS2 9.80665f
#define PLATFORM_AUDIO_FOCUS_FULL   1.0f
#define PLATFORM_AUDIO_FOCUS_DUCKED 0.25f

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

typedef struct GameTouchPoint {
    int32_t id;
    float x;
    float y;
    uint32_t active;
} GameTouchPoint;

_Static_assert(sizeof(GameTouchPoint) == 16u, "GameTouchPoint must be 16 bytes");

enum {
    GAME_LIFECYCLE_NONE         = 0u,
    GAME_LIFECYCLE_PAUSED       = 1u,
    GAME_LIFECYCLE_RESUMED      = 2u,
    GAME_LIFECYCLE_BACKGROUNDED = 3u,
    GAME_LIFECYCLE_FOREGROUNDED = 4u,
    GAME_LIFECYCLE_LOW_MEMORY   = 5u,
};

static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sensor_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_touch_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_lifecycle_mu = PTHREAD_MUTEX_INITIALIZER;

static bool g_sensors_enabled = false;
static bool g_sim_tilt_active = false;
static float g_sim_tx = 0.0f;
static float g_sim_ty = 0.0f;

static GameTouchPoint g_touches[GAME_MAX_TOUCH_POINTS];
static uint32_t g_touch_count = 0u;

static uint32_t g_lifecycle_ring[PLATFORM_LIFECYCLE_CAP];
static uint32_t g_lifecycle_head = 0u;
static uint32_t g_lifecycle_count = 0u;
static id g_resign_observer = nil;
static id g_become_observer = nil;
static _Atomic float g_audio_focus_level = PLATFORM_AUDIO_FOCUS_FULL;

static char g_crash_log_path[PLATFORM_BUF_LEN] = "";
static _Atomic bool g_crash_log_ready = false;
static const int k_crash_signals[4] = { SIGSEGV, SIGABRT, SIGBUS, SIGFPE };
static struct sigaction g_prev_crash_actions[4];
static _Atomic bool g_crash_handlers_installed = false;
static volatile sig_atomic_t g_in_crash_handler = 0;

// --- Validation & filesystem helpers ---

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

static void sanitized_process_name(char out[128]) {
    const char *raw = getprogname();
    size_t w = 0u;
    if (raw) {
        for (size_t i = 0u; raw[i] != '\0' && w < 127u; i++) {
            uint8_t c = (uint8_t)raw[i];
            out[w++] = is_safe_key_char(c) ? (char)c : '_';
        }
    }
    out[w] = '\0';
    if (w == 0u || strcmp(out, ".") == 0 || strcmp(out, "..") == 0) {
        snprintf(out, 128u, "app");
    }
}

static bool resolve_save_dir(char dir_out[PLATFORM_BUF_LEN]) {
    const char *env_dir = getenv("GAME_SAVE_DIR");
    if (env_dir && env_dir[0]) {
        size_t len = strlen(env_dir);
        if (len >= PLATFORM_BUF_LEN) return false;
        memcpy(dir_out, env_dir, len + 1u);
        while (len > 1u && dir_out[len - 1u] == '/') {
            dir_out[--len] = '\0';
        }
        return true;
    }

    const char *home = getenv("HOME");
    if (!home || !home[0]) return false;
    char proc[128];
    sanitized_process_name(proc);
    int n = snprintf(
        dir_out,
        PLATFORM_BUF_LEN,
        "%s/Library/Application Support/blood-game-kit/%s/saves",
        home,
        proc);
    return n > 0 && (size_t)n < PLATFORM_BUF_LEN;
}

static bool build_save_paths(
    const uint8_t *key,
    size_t key_len,
    char dir_out[PLATFORM_BUF_LEN],
    char path_out[PLATFORM_BUF_LEN],
    char tmp_out[PLATFORM_BUF_LEN]) {
    char clean_key[PLATFORM_MAX_KEY_LEN + 1u];
    if (!sanitize_save_key(key, key_len, clean_key)) return false;
    if (!resolve_save_dir(dir_out)) return false;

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

// --- Bundled assets (i2) ---

static bool resolve_asset_file(
    const uint8_t *path,
    size_t path_len,
    char found_out[PLATFORM_BUF_LEN],
    struct stat *st_out) {
    char clean[PLATFORM_MAX_PATH_LEN];
    if (!sanitize_asset_path(path, path_len, clean)) return false;

    char candidates[5][PLATFORM_BUF_LEN];
    size_t count = 0u;

    int n = snprintf(candidates[count], PLATFORM_BUF_LEN, "android/assets/%s", clean);
    if (n > 0 && (size_t)n < PLATFORM_BUF_LEN) count++;

    n = snprintf(candidates[count], PLATFORM_BUF_LEN, "assets/%s", clean);
    if (n > 0 && (size_t)n < PLATFORM_BUF_LEN) count++;

    char exe_buf[PLATFORM_BUF_LEN];
    uint32_t exe_sz = (uint32_t)sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        char *slash = strrchr(exe_buf, '/');
        if (slash) {
            *slash = '\0';
            n = snprintf(candidates[count], PLATFORM_BUF_LEN, "%s/../Resources/%s", exe_buf, clean);
            if (n > 0 && (size_t)n < PLATFORM_BUF_LEN) count++;
        }
    }

    const char *kit_root = getenv("BLOOD_GAME_KIT_ROOT");
    if (kit_root && kit_root[0]) {
        n = snprintf(candidates[count], PLATFORM_BUF_LEN, "%s/android/assets/%s", kit_root, clean);
        if (n > 0 && (size_t)n < PLATFORM_BUF_LEN) count++;
    }

    const char *home = getenv("HOME");
    if (home && home[0]) {
        n = snprintf(
            candidates[count],
            PLATFORM_BUF_LEN,
            "%s/.local/share/blood-game-kit/assets/%s",
            home,
            clean);
        if (n > 0 && (size_t)n < PLATFORM_BUF_LEN) count++;
    }

    for (size_t i = 0u; i < count; i++) {
        struct stat st;
        if (stat(candidates[i], &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
            memcpy(found_out, candidates[i], PLATFORM_BUF_LEN);
            if (st_out) *st_out = st;
            return true;
        }
    }

    // What only one of the example apps needs lies beside its Android entrypoint, where packaging finds it.
    char pattern[PLATFORM_BUF_LEN];
    n = snprintf(pattern, sizeof(pattern), "examples/*_android/assets/%s", clean);
    if (n <= 0 || (size_t)n >= sizeof(pattern)) return false;
    glob_t hits;
    bool ok = false;
    if (glob(pattern, 0, NULL, &hits) == 0) {
        struct stat st;
        for (size_t i = 0u; i < hits.gl_pathc && !ok; i++) {
            if (strlen(hits.gl_pathv[i]) >= PLATFORM_BUF_LEN || stat(hits.gl_pathv[i], &st) != 0 || !S_ISREG(st.st_mode)) continue;
            snprintf(found_out, PLATFORM_BUF_LEN, "%s", hits.gl_pathv[i]);
            if (st_out) *st_out = st;
            ok = true;
        }
    }
    globfree(&hits);
    return ok;
}

int64_t game_host_asset_size(const uint8_t *path, size_t path_len) {
    char found[PLATFORM_BUF_LEN];
    struct stat st;
    if (!resolve_asset_file(path, path_len, found, &st)) return -1;
    return (int64_t)st.st_size;
}

int64_t game_host_asset_read(const uint8_t *path, size_t path_len, uint8_t *out, size_t out_len) {
    if (!out && out_len > 0u) return -1;
    char found[PLATFORM_BUF_LEN];
    if (!resolve_asset_file(path, path_len, found, NULL)) return -1;

    FILE *fp = fopen(found, "rb");
    if (!fp) return -1;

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

// --- Device / platform hooks & simulators ---

static float clamp_unit_f(float v) {
    if (!isfinite(v)) return 0.0f;
    if (v < -1.0f) return -1.0f;
    if (v > 1.0f) return 1.0f;
    return v;
}

void game_host_haptic(uint32_t kind, float strength) {
    (void)kind;
    (void)strength;
}

void game_host_keep_screen_on(bool on) {
    (void)on;
}

void game_host_sensors_enabled(bool on) {
    pthread_mutex_lock(&g_sensor_mu);
    g_sensors_enabled = on;
    pthread_mutex_unlock(&g_sensor_mu);
}

void game_host_set_sim_tilt(float tx, float ty) {
    pthread_mutex_lock(&g_sensor_mu);
    g_sim_tx = clamp_unit_f(tx);
    g_sim_ty = clamp_unit_f(ty);
    g_sim_tilt_active = true;
    pthread_mutex_unlock(&g_sensor_mu);
}

void game_host_poll_sensors(GameSensorState *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_sensor_mu);
    if (g_sensors_enabled && (g_sim_tilt_active || g_sim_tx != 0.0f || g_sim_ty != 0.0f)) {
        float tx = g_sim_tx;
        float ty = g_sim_ty;
        float rem = 1.0f - tx * tx - ty * ty;
        if (rem < 0.0f) rem = 0.0f;
        out->accel_x = tx * PLATFORM_GRAVITY_MPS2;
        out->accel_y = ty * PLATFORM_GRAVITY_MPS2;
        out->accel_z = sqrtf(rem) * PLATFORM_GRAVITY_MPS2;
        out->has_accel = 1u;
    }
    pthread_mutex_unlock(&g_sensor_mu);
}

void game_host_set_back_intercept(bool enabled) {
    (void)enabled;
}

bool game_host_poll_back_pressed(void) {
    return false;
}

bool game_host_has_audio_focus(void) {
    return true;
}

static void ensure_lifecycle_observers(void);

float game_host_audio_focus_level(void) {
    ensure_lifecycle_observers();
    return atomic_load_explicit(&g_audio_focus_level, memory_order_acquire);
}

// --- Multi-touch pointer snapshot ---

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

static void platform_mac_push_lifecycle(uint32_t event) {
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

static void ensure_lifecycle_observers(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
            g_resign_observer = [nc addObserverForName:@"NSApplicationDidResignActiveNotification"
                                                object:nil
                                                 queue:nil
                                            usingBlock:^(NSNotification *note) {
                                                (void)note;
                                                atomic_store_explicit(
                                                    &g_audio_focus_level,
                                                    PLATFORM_AUDIO_FOCUS_DUCKED,
                                                    memory_order_release);
                                                platform_mac_push_lifecycle(GAME_LIFECYCLE_PAUSED);
                                            }];
            g_become_observer = [nc addObserverForName:@"NSApplicationDidBecomeActiveNotification"
                                                object:nil
                                                 queue:nil
                                            usingBlock:^(NSNotification *note) {
                                                (void)note;
                                                atomic_store_explicit(
                                                    &g_audio_focus_level,
                                                    PLATFORM_AUDIO_FOCUS_FULL,
                                                    memory_order_release);
                                                platform_mac_push_lifecycle(GAME_LIFECYCLE_RESUMED);
                                            }];
        }
    });
}

uint32_t game_host_poll_lifecycle(void) {
    ensure_lifecycle_observers();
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

static void platform_mac_refresh_crash_path(bool create_dir) {
    char dir[PLATFORM_BUF_LEN];
    if (!resolve_save_dir(dir)) return;
    if (create_dir) {
        (void)mkdir_p(dir, 0700);
    }
    char path[PLATFORM_BUF_LEN];
    int n = snprintf(path, sizeof(path), "%s/last_crash.log", dir);
    if (n > 0 && (size_t)n < sizeof(path)) {
        atomic_store_explicit(&g_crash_log_ready, false, memory_order_release);
        memcpy(g_crash_log_path, path, (size_t)n + 1u);
        atomic_store_explicit(&g_crash_log_ready, true, memory_order_release);
    }
}

static void platform_mac_install_crash_handlers(void) {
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

__attribute__((constructor))
static void platform_mac_init(void) {
    platform_mac_refresh_crash_path(true);
    platform_mac_install_crash_handlers();
    ensure_lifecycle_observers();
}

static bool build_crash_log_path(char dir_out[PLATFORM_BUF_LEN], char path_out[PLATFORM_BUF_LEN]) {
    if (!resolve_save_dir(dir_out)) return false;
    int n = snprintf(path_out, PLATFORM_BUF_LEN, "%s/last_crash.log", dir_out);
    if (n <= 0 || (size_t)n >= PLATFORM_BUF_LEN) return false;
    return true;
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
    platform_mac_refresh_crash_path(false);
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
