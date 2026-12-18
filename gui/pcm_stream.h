#ifndef TTS_GUI_PCM_STREAM_H
#define TTS_GUI_PCM_STREAM_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define TTS_PCM_MAGIC "TTSPCM01"
#define TTS_PCM_DEFAULT_CAP_BYTES (UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))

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
} pcm_stream;

typedef struct player_appearance {
    uint32_t width;
    uint32_t height;
    int32_t bottom_margin;
    float corner_radius;
    uint32_t bg_rgba;
    uint32_t accent_rgba;
    uint32_t text_rgba;
    bool dark_theme;
    bool reduced_motion;
} player_appearance;

bool pcm_stream_init(pcm_stream *s, uint32_t sample_rate, uint16_t channels, uint16_t sample_width, size_t max_bytes);
void pcm_stream_deinit(pcm_stream *s);

/* Reads the 20-byte TTSPCM01 header from fd and initializes stream parameters. */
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
size_t pcm_stream_copy_peaks(pcm_stream *s, float *dst, size_t max_bins);

/* Speed persistence ($XDG_STATE_HOME/tts/player.json) and appearance ($XDG_CONFIG_HOME/tts/player-appearance.toml). */
double player_load_saved_speed(double fallback);
bool player_save_speed(double speed);
player_appearance player_appearance_default(void);
bool player_appearance_load(player_appearance *out);
bool player_appearance_save(const player_appearance *cfg);

#endif
