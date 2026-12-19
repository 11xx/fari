#ifndef FARI_GUI_PCM_STREAM_H
#define FARI_GUI_PCM_STREAM_H

#include "skin.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define FARI_PCM_MAGIC "FARIPCM1"
#define FARI_PCM_DEFAULT_CAP_BYTES (UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))

typedef enum pcm_state {
    PCM_FILLING = 0,
    PCM_COMPLETE,
    PCM_FAILED,
} pcm_state;

typedef struct pcm_stream {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint32_t sample_rate;
    uint16_t channels;
    uint16_t sample_width;
    uint32_t flags;
    uint8_t *buf;
    size_t len;
    size_t cap;
    size_t max_bytes;
    pcm_state state;
    bool cancelled;
    float *peaks;
    size_t peak_count;
    size_t peak_cap;
    uint32_t bin_samples;
    uint32_t bin_accum_count;
    float bin_accum_peak;
    /* Per-bin peaks of three crossover bands (low < 400 Hz < mid < 2.5 kHz < high), 3 floats per bin. */
    float *bands;
    float band_accum[3];
    float lp_low;
    float lp_mid;
    float lp_k_low;
    float lp_k_mid;
} pcm_stream;

typedef enum fari_theme_mode {
    FARI_THEME_SYSTEM = 0,
    FARI_THEME_DARK = 1,
    FARI_THEME_LIGHT = 2,
} fari_theme_mode;

enum {
    FARI_THEME_MODE_COUNT = FARI_THEME_LIGHT + 1,
    FARI_ACCENT_COUNT = 6,
};

typedef struct player_appearance {
    fari_skin_id skin;
    bool accent_follows_skin;
    bool radius_follows_skin;
    fari_theme_mode theme_mode;
    bool system_prefers_light;
    uint32_t accent_index;
    float opacity;
    float scale;
    uint32_t width;
    uint32_t height;
    int32_t bottom_margin;
    float corner_radius;
    uint32_t bg_rgba;
    uint32_t surface_rgba;
    uint32_t accent_rgba;
    uint32_t text_rgba;
    uint32_t muted_rgba;
    uint32_t border_rgba;
    bool dark_theme;
    bool reduced_motion;
} player_appearance;

bool pcm_stream_init(pcm_stream *s, uint32_t sample_rate, uint16_t channels, uint16_t sample_width, size_t max_bytes);
void pcm_stream_deinit(pcm_stream *s);

/* Reads the 20-byte FARIPCM1 header from fd and initializes stream parameters. */
bool pcm_stream_read_header_fd(int fd, uint32_t *out_rate, uint16_t *out_ch, uint16_t *out_width, uint32_t *out_flags);
/* Pumps framed PCM chunks from fd until EOF (0-length frame) or error; updates state and wakes readers. */
void pcm_stream_pump_fd(pcm_stream *s, int fd);

bool pcm_stream_append(pcm_stream *s, const uint8_t *data, size_t n);
void pcm_stream_finish(pcm_stream *s, bool ok);
void pcm_stream_cancel(pcm_stream *s);

/* Blocks while filling if offset >= len; returns 0 at complete EOF, -1 on failed/cancelled. */
int64_t pcm_stream_read(pcm_stream *s, uint64_t offset, uint8_t *out, size_t n);
/* Fails (-1) when seeking past written extent rather than blocking. */
int64_t pcm_stream_seek(pcm_stream *s, int64_t offset);
double pcm_stream_buffered_seconds(pcm_stream *s);
bool pcm_stream_is_complete(pcm_stream *s);
size_t pcm_stream_peak_count(pcm_stream *s);
size_t pcm_stream_copy_peaks(pcm_stream *s, float *dst, size_t max_bins);
/* Copies up to MAX_BINS un-downsampled peak bins starting at START_BIN and reports bin duration. */
size_t pcm_stream_copy_peaks_range(pcm_stream *s, size_t start_bin, float *dst, size_t max_bins,
                                   double *out_bin_seconds);
/* Envelope at a playback position: overall peak and the three band peaks of the 20 ms bin under
 * SECONDS. Returns false when that bin has not been written yet. */
bool pcm_stream_level_at(pcm_stream *s, double seconds, float *out_level, float out_bands[3]);

/* Overlay speed ($XDG_STATE_HOME/fari/player.json) and appearance ($XDG_STATE_HOME/fari/appearance.toml). */
double player_load_saved_speed(double fallback);
bool player_save_speed(double speed);
bool player_reset_saved_speed(void);
player_appearance player_appearance_default(void);
const char *player_theme_mode_name(fari_theme_mode mode);
const char *player_theme_mode_label(fari_theme_mode mode);
bool player_theme_mode_from_name(const char *name, fari_theme_mode *out);
void player_appearance_resolve_palette(player_appearance *cfg);
bool player_appearance_set_theme_mode(player_appearance *cfg, fari_theme_mode mode);
bool player_appearance_set_system_light(player_appearance *cfg, bool prefers_light);
uint32_t player_appearance_accent_swatch(uint32_t accent_index);
bool player_appearance_apply_accent(player_appearance *cfg, uint32_t accent_index);
/* Hands the accent back to the skin's own primary. */
void player_appearance_follow_skin_accent(player_appearance *cfg);
bool player_appearance_set_skin(player_appearance *cfg, fari_skin_id skin);
uint32_t player_appearance_bg_with_opacity(const player_appearance *cfg);
bool player_appearance_load(player_appearance *out);
bool player_appearance_save(const player_appearance *cfg);
bool player_appearance_reset(player_appearance *out, bool system_prefers_light);

#endif
