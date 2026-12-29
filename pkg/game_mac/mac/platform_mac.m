// macOS native platform backend implementing the frozen game_platform C ABI:
// - i1: atomic persistent saves under $GAME_SAVE_DIR or ~/Library/Application Support/blood-game-kit/<proc>/saves/
// - i2: bundled asset reads from CWD, bundle Resources, or ~/.local/share/blood-game-kit/assets/
// - i3: clean stubs for haptics, keep-screen-on, sensors, Back interception, and audio focus
#import <Foundation/Foundation.h>

#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PLATFORM_MAX_KEY_LEN  128u
#define PLATFORM_MAX_PATH_LEN 512u
#define PLATFORM_BUF_LEN      1024u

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

static pthread_mutex_t g_save_mu = PTHREAD_MUTEX_INITIALIZER;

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
    return false;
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

// --- Device / platform stubs (i3) ---

void game_host_haptic(uint32_t kind, float strength) {
    (void)kind;
    (void)strength;
}

void game_host_keep_screen_on(bool on) {
    (void)on;
}

void game_host_sensors_enabled(bool on) {
    (void)on;
}

void game_host_poll_sensors(GameSensorState *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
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
