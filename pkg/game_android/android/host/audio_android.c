// Low-latency Android AAudio output driver backed by a lock-free SPSC stereo ring buffer.
// Loads libaaudio.so dynamically via dlopen so builds require no extra link libraries.
#include "audio_android.h"

#include <pthread.h>
#include <stdatomic.h>
#include <string.h>

#define AUDIO_RING_FRAMES 16384u
#define AUDIO_RING_MASK   (AUDIO_RING_FRAMES - 1u)

static float g_ring[AUDIO_RING_FRAMES * 2u];
static _Atomic uint32_t g_read_idx = 0u;
static _Atomic uint32_t g_write_idx = 0u;
static _Atomic bool g_paused = false;

static uint32_t ring_avail_read(void) {
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_acquire);
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_relaxed);
    return w - r;
}

uint32_t game_audio_queued_frames(void) {
    return ring_avail_read();
}

uint32_t game_audio_push(const float *samples, size_t float_count) {
    if (!samples || float_count < 2u) return 0u;
    uint32_t frames = (uint32_t)(float_count / 2u);
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_relaxed);
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_acquire);
    uint32_t free_frames = AUDIO_RING_FRAMES - (w - r);
    if (frames > free_frames) frames = free_frames;
    for (uint32_t i = 0u; i < frames; i++) {
        uint32_t slot = (w + i) & AUDIO_RING_MASK;
        g_ring[slot * 2u] = samples[i * 2u];
        g_ring[slot * 2u + 1u] = samples[i * 2u + 1u];
    }
    atomic_store_explicit(&g_write_idx, w + frames, memory_order_release);
    return frames;
}

#if defined(__ANDROID__)
#include <aaudio/AAudio.h>
#include <dlfcn.h>

typedef aaudio_result_t (*PFN_createBuilder)(AAudioStreamBuilder **);
typedef aaudio_result_t (*PFN_deleteBuilder)(AAudioStreamBuilder *);
typedef void (*PFN_setDirection)(AAudioStreamBuilder *, aaudio_direction_t);
typedef void (*PFN_setSampleRate)(AAudioStreamBuilder *, int32_t);
typedef void (*PFN_setChannelCount)(AAudioStreamBuilder *, int32_t);
typedef void (*PFN_setFormat)(AAudioStreamBuilder *, aaudio_format_t);
typedef void (*PFN_setPerfMode)(AAudioStreamBuilder *, aaudio_performance_mode_t);
typedef void (*PFN_setDataCb)(AAudioStreamBuilder *, AAudioStream_dataCallback, void *);
typedef aaudio_result_t (*PFN_openStream)(AAudioStreamBuilder *, AAudioStream **);
typedef aaudio_result_t (*PFN_reqStart)(AAudioStream *);
typedef aaudio_result_t (*PFN_reqStop)(AAudioStream *);
typedef aaudio_result_t (*PFN_close)(AAudioStream *);

static void *g_aaudio_lib = NULL;
// Starting and closing a stream each took a phone up to 0.2 s, so one worker does both and the UI
// thread only says what it wants.
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_changed = PTHREAD_COND_INITIALIZER;
static bool g_has_worker = false;
static uint32_t g_sample_rate = 48000u;
static bool g_want_running = false;  // the app started audio
static bool g_want_stream = false;   // and it is in front
static uint32_t g_wants = 0u;        // counts changes, so that a failed start waits for the next one

static PFN_createBuilder p_createBuilder;
static PFN_deleteBuilder p_deleteBuilder;
static PFN_setDirection p_setDirection;
static PFN_setSampleRate p_setSampleRate;
static PFN_setChannelCount p_setChannelCount;
static PFN_setFormat p_setFormat;
static PFN_setPerfMode p_setPerfMode;
static PFN_setDataCb p_setDataCb;
static PFN_openStream p_openStream;
static PFN_reqStart p_reqStart;
static PFN_reqStop p_reqStop;
static PFN_close p_close;

static bool load_aaudio(void) {
    if (g_aaudio_lib) return true;
    g_aaudio_lib = dlopen("libaaudio.so", RTLD_NOW | RTLD_LOCAL);
    if (!g_aaudio_lib) return false;
#define LOAD_SYM(var, name) do { var = (typeof(var))dlsym(g_aaudio_lib, #name); if (!var) return false; } while (0)
    LOAD_SYM(p_createBuilder, AAudio_createStreamBuilder);
    LOAD_SYM(p_deleteBuilder, AAudioStreamBuilder_delete);
    LOAD_SYM(p_setDirection, AAudioStreamBuilder_setDirection);
    LOAD_SYM(p_setSampleRate, AAudioStreamBuilder_setSampleRate);
    LOAD_SYM(p_setChannelCount, AAudioStreamBuilder_setChannelCount);
    LOAD_SYM(p_setFormat, AAudioStreamBuilder_setFormat);
    LOAD_SYM(p_setPerfMode, AAudioStreamBuilder_setPerformanceMode);
    LOAD_SYM(p_setDataCb, AAudioStreamBuilder_setDataCallback);
    LOAD_SYM(p_openStream, AAudioStreamBuilder_openStream);
    LOAD_SYM(p_reqStart, AAudioStream_requestStart);
    LOAD_SYM(p_reqStop, AAudioStream_requestStop);
    LOAD_SYM(p_close, AAudioStream_close);
#undef LOAD_SYM
    return true;
}

static aaudio_data_callback_result_t aaudio_cb(
    AAudioStream *stream, void *user_data, void *audio_data, int32_t num_frames) {
    (void)stream;
    (void)user_data;
    float *out = (float *)audio_data;
    if (num_frames <= 0) return AAUDIO_CALLBACK_RESULT_CONTINUE;
    uint32_t want = (uint32_t)num_frames;
    if (atomic_load_explicit(&g_paused, memory_order_relaxed)) {
        memset(out, 0, (size_t)want * 2u * sizeof(float));
        return AAUDIO_CALLBACK_RESULT_CONTINUE;
    }
    uint32_t r = atomic_load_explicit(&g_read_idx, memory_order_relaxed);
    uint32_t w = atomic_load_explicit(&g_write_idx, memory_order_acquire);
    uint32_t avail = w - r;
    uint32_t take = avail < want ? avail : want;
    for (uint32_t i = 0u; i < take; i++) {
        uint32_t slot = (r + i) & AUDIO_RING_MASK;
        out[i * 2u] = g_ring[slot * 2u];
        out[i * 2u + 1u] = g_ring[slot * 2u + 1u];
    }
    if (take < want) {
        memset(out + take * 2u, 0, (size_t)(want - take) * 2u * sizeof(float));
    }
    atomic_store_explicit(&g_read_idx, r + take, memory_order_release);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static AAudioStream *open_stream(uint32_t sample_rate) {
    AAudioStreamBuilder *b = NULL;
    if (p_createBuilder(&b) != AAUDIO_OK || !b) return NULL;
    p_setDirection(b, AAUDIO_DIRECTION_OUTPUT);
    p_setSampleRate(b, (int32_t)sample_rate);
    p_setChannelCount(b, 2);
    p_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
    p_setPerfMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    p_setDataCb(b, aaudio_cb, NULL);
    AAudioStream *s = NULL;
    aaudio_result_t rc = p_openStream(b, &s);
    p_deleteBuilder(b);
    if (rc != AAUDIO_OK || !s) return NULL;
    if (p_reqStart(s) != AAUDIO_OK) {
        p_close(s);
        return NULL;
    }
    return s;
}

static void *stream_worker(void *arg) {
    (void)arg;
    AAudioStream *stream = NULL;
    uint32_t done = 0u;
    (void)pthread_mutex_lock(&g_lock);
    for (;;) {
        while (done == g_wants) (void)pthread_cond_wait(&g_changed, &g_lock);
        done = g_wants;
        const bool want = g_want_stream, stopped = !g_want_running;
        const uint32_t rate = g_sample_rate;
        (void)pthread_mutex_unlock(&g_lock);
        if (want && !stream) stream = open_stream(rate);
        if (!want && stream) {
            p_reqStop(stream);
            p_close(stream);
            stream = NULL;
        }
        if (stopped) {
            // Nothing plays any more: drop what is left of the old sound.
            atomic_store_explicit(&g_read_idx, atomic_load_explicit(&g_write_idx, memory_order_acquire),
                memory_order_release);
        }
        (void)pthread_mutex_lock(&g_lock);
    }
    return NULL;
}

static void want_stream(bool running, bool front) {
    (void)pthread_mutex_lock(&g_lock);
    g_want_running = running;
    g_want_stream = running && front;
    g_wants++;
    (void)pthread_cond_signal(&g_changed);
    (void)pthread_mutex_unlock(&g_lock);
}

bool game_audio_start(uint32_t sample_rate) {
    if (!load_aaudio()) return false;
    if (!g_has_worker) {
        pthread_t worker;
        if (pthread_create(&worker, NULL, stream_worker, NULL) != 0) return false;
        (void)pthread_detach(worker);
        g_has_worker = true;
    }
    (void)pthread_mutex_lock(&g_lock);
    g_sample_rate = sample_rate > 0u ? sample_rate : 48000u;
    (void)pthread_mutex_unlock(&g_lock);
    atomic_store_explicit(&g_paused, false, memory_order_release);
    want_stream(true, true);
    return true;
}

void game_audio_stop(void) {
    want_stream(false, false);
}

void game_audio_pause(void) {
    atomic_store_explicit(&g_paused, true, memory_order_release);
    want_stream(g_want_running, false);
}

void game_audio_resume(void) {
    atomic_store_explicit(&g_paused, false, memory_order_release);
    want_stream(g_want_running, true);
}

#else
bool game_audio_start(uint32_t sample_rate) { (void)sample_rate; return false; }
void game_audio_stop(void) {}
void game_audio_pause(void) { atomic_store_explicit(&g_paused, true, memory_order_release); }
void game_audio_resume(void) { atomic_store_explicit(&g_paused, false, memory_order_release); }
#endif
