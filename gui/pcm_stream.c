#define _POSIX_C_SOURCE 200809L

#include "pcm_stream.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t read_u32_le(const uint8_t p[4]) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8U) | ((uint32_t)p[2] << 16U) | ((uint32_t)p[3] << 24U);
}

static uint16_t read_u16_le(const uint8_t p[2]) {
    return (uint16_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8U));
}

static bool read_exact_fd(int fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, dst + got, n - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (r == 0) {
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

bool pcm_stream_init(pcm_stream *s, uint32_t sample_rate, uint16_t channels, uint16_t sample_width, size_t max_bytes) {
    if (s == NULL || sample_rate == 0U || channels == 0U || sample_width != 2U) {
        return false;
    }
    *s = (pcm_stream){
        .sample_rate = sample_rate,
        .channels = channels,
        .sample_width = sample_width,
        .max_bytes = (max_bytes > 0U) ? max_bytes : (size_t)TTS_PCM_DEFAULT_CAP_BYTES,
        .state = PCM_FILLING,
        .bin_samples = (sample_rate / 50U > 0U) ? (sample_rate / 50U) : 1U, /* 20 ms bins */
    };
    if (pthread_mutex_init(&s->mu, NULL) != 0) {
        return false;
    }
    if (pthread_cond_init(&s->cv, NULL) != 0) {
        pthread_mutex_destroy(&s->mu);
        return false;
    }
    return true;
}

void pcm_stream_deinit(pcm_stream *s) {
    if (s == NULL) {
        return;
    }
    pthread_mutex_destroy(&s->mu);
    pthread_cond_destroy(&s->cv);
    free(s->buf);
    free(s->peaks);
    *s = (pcm_stream){0};
}

bool pcm_stream_read_header_fd(int fd, uint32_t *out_rate, uint16_t *out_ch, uint16_t *out_width, uint32_t *out_flags) {
    uint8_t hdr[20];
    if (!read_exact_fd(fd, hdr, sizeof hdr)) {
        return false;
    }
    if (memcmp(hdr, TTS_PCM_MAGIC, 8U) != 0) {
        return false;
    }
    uint32_t rate = read_u32_le(hdr + 8);
    uint16_t ch = read_u16_le(hdr + 12);
    uint16_t width = read_u16_le(hdr + 14);
    uint32_t flags = read_u32_le(hdr + 16);
    if (rate == 0U || ch == 0U || width != 2U) {
        return false;
    }
    *out_rate = rate;
    *out_ch = ch;
    *out_width = width;
    if (out_flags != NULL) {
        *out_flags = flags;
    }
    return true;
}

static bool push_peak_bin_locked(pcm_stream *s, float peak) {
    if (s->peak_count >= s->peak_cap) {
        size_t next_cap = (s->peak_cap == 0U) ? 256U : s->peak_cap * 2U;
        float *grown = realloc(s->peaks, next_cap * sizeof *grown);
        if (grown == NULL) {
            return false;
        }
        s->peaks = grown;
        s->peak_cap = next_cap;
    }
    s->peaks[s->peak_count++] = peak;
    return true;
}

static void update_peaks_locked(pcm_stream *s, const uint8_t *data, size_t n) {
    size_t samples = n / 2U;
    for (size_t i = 0; i < samples; ++i) {
        uint16_t raw = read_u16_le(data + i * 2U);
        int16_t sv = 0;
        memcpy(&sv, &raw, sizeof sv);
        float amp = fabsf((float)sv) / 32768.0f;
        if (amp > s->bin_accum_peak) {
            s->bin_accum_peak = amp;
        }
        s->bin_accum_count += 1U;
        if (s->bin_accum_count >= s->bin_samples) {
            (void)push_peak_bin_locked(s, s->bin_accum_peak);
            s->bin_accum_peak = 0.0f;
            s->bin_accum_count = 0U;
        }
    }
}

bool pcm_stream_append(pcm_stream *s, const uint8_t *data, size_t n) {
    if (s == NULL || (n > 0U && data == NULL)) {
        return false;
    }
    if (n == 0U) {
        return true;
    }
    pthread_mutex_lock(&s->mu);
    if (s->cancelled || s->state != PCM_FILLING) {
        pthread_mutex_unlock(&s->mu);
        return false;
    }
    if (n > s->max_bytes || s->len > s->max_bytes - n) {
        /* Explicit RAM cap reached; refuse additional bytes cleanly. */
        s->state = PCM_COMPLETE;
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
        return false;
    }
    size_t need = s->len + n;
    if (need > s->cap) {
        size_t new_cap = (s->cap == 0U) ? 65536U : s->cap;
        while (new_cap < need) {
            if (new_cap > s->max_bytes / 2U) {
                new_cap = s->max_bytes;
                break;
            }
            new_cap *= 2U;
        }
        if (new_cap < need) {
            new_cap = need;
        }
        uint8_t *grown = realloc(s->buf, new_cap);
        if (grown == NULL) {
            s->state = PCM_FAILED;
            pthread_cond_broadcast(&s->cv);
            pthread_mutex_unlock(&s->mu);
            return false;
        }
        s->buf = grown;
        s->cap = new_cap;
    }
    memcpy(s->buf + s->len, data, n);
    s->len += n;
    update_peaks_locked(s, data, n);
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
    return true;
}

void pcm_stream_finish(pcm_stream *s, bool ok) {
    if (s == NULL) {
        return;
    }
    pthread_mutex_lock(&s->mu);
    if (s->bin_accum_count > 0U) {
        (void)push_peak_bin_locked(s, s->bin_accum_peak);
        s->bin_accum_count = 0U;
        s->bin_accum_peak = 0.0f;
    }
    if (s->state == PCM_FILLING) {
        s->state = ok ? PCM_COMPLETE : PCM_FAILED;
    }
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

void pcm_stream_cancel(pcm_stream *s) {
    if (s == NULL) {
        return;
    }
    pthread_mutex_lock(&s->mu);
    s->cancelled = true;
    if (s->state == PCM_FILLING) {
        s->state = PCM_FAILED;
    }
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

void pcm_stream_pump_fd(pcm_stream *s, int fd) {
    uint8_t len_buf[4];
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;
    bool clean_eof = false;

    while (read_exact_fd(fd, len_buf, 4U)) {
        uint32_t frame_len = read_u32_le(len_buf);
        if (frame_len == 0U) {
            clean_eof = true;
            break;
        }
        if (frame_len > 32U * 1024U * 1024U) {
            break;
        }
        if ((size_t)frame_len > scratch_cap) {
            uint8_t *grown = realloc(scratch, (size_t)frame_len);
            if (grown == NULL) {
                break;
            }
            scratch = grown;
            scratch_cap = (size_t)frame_len;
        }
        if (!read_exact_fd(fd, scratch, (size_t)frame_len)) {
            break;
        }
        if (!pcm_stream_append(s, scratch, (size_t)frame_len)) {
            break;
        }
    }
    free(scratch);
    pcm_stream_finish(s, clean_eof);
}

int64_t pcm_stream_read(pcm_stream *s, uint64_t offset, uint8_t *out, size_t n) {
    if (s == NULL || out == NULL) {
        return -1;
    }
    pthread_mutex_lock(&s->mu);
    while (!s->cancelled && s->state == PCM_FILLING && offset >= (uint64_t)s->len) {
        pthread_cond_wait(&s->cv, &s->mu);
    }
    if (s->cancelled) {
        pthread_mutex_unlock(&s->mu);
        return -1;
    }
    if (offset < (uint64_t)s->len) {
        size_t avail = s->len - (size_t)offset;
        size_t take = (n < avail) ? n : avail;
        memcpy(out, s->buf + (size_t)offset, take);
        pthread_mutex_unlock(&s->mu);
        return (int64_t)take;
    }
    int64_t rc = (s->state == PCM_COMPLETE) ? 0 : -1;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

int64_t pcm_stream_seek(pcm_stream *s, int64_t offset) {
    if (s == NULL || offset < 0) {
        return -1;
    }
    pthread_mutex_lock(&s->mu);
    int64_t rc = ((uint64_t)offset <= (uint64_t)s->len) ? offset : -1;
    pthread_mutex_unlock(&s->mu);
    return rc;
}

double pcm_stream_buffered_seconds(pcm_stream *s) {
    if (s == NULL) {
        return 0.0;
    }
    pthread_mutex_lock(&s->mu);
    double denom = (double)s->sample_rate * (double)s->channels * (double)s->sample_width;
    double secs = (denom > 0.0) ? ((double)s->len / denom) : 0.0;
    pthread_mutex_unlock(&s->mu);
    return secs;
}

size_t pcm_stream_copy_peaks(pcm_stream *s, float *dst, size_t max_bins) {
    if (s == NULL || dst == NULL || max_bins == 0U) {
        return 0U;
    }
    pthread_mutex_lock(&s->mu);
    size_t count = s->peak_count;
    if (count == 0U) {
        pthread_mutex_unlock(&s->mu);
        return 0U;
    }
    if (count <= max_bins) {
        memcpy(dst, s->peaks, count * sizeof *dst);
        pthread_mutex_unlock(&s->mu);
        return count;
    }
    /* Downsample peak envelope across max_bins by taking the max per bucket. */
    for (size_t b = 0; b < max_bins; ++b) {
        size_t start = (b * count) / max_bins;
        size_t end = ((b + 1U) * count) / max_bins;
        if (end <= start) {
            end = start + 1U;
        }
        float mx = 0.0f;
        for (size_t i = start; i < end && i < count; ++i) {
            if (s->peaks[i] > mx) {
                mx = s->peaks[i];
            }
        }
        dst[b] = mx;
    }
    pthread_mutex_unlock(&s->mu);
    return max_bins;
}

static void mkdir_parent(const char *path) {
    char copy[4096];
    snprintf(copy, sizeof copy, "%s", path);
    char *slash = strrchr(copy, '/');
    if (slash == NULL || slash == copy) {
        return;
    }
    *slash = '\0';
    for (char *p = copy + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(copy, 0755);
            *p = '/';
        }
    }
    mkdir(copy, 0755);
}

static void player_state_path(char *buf, size_t cap) {
    const char *xdg = getenv("XDG_STATE_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        snprintf(buf, cap, "%s/tts/player.json", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.local/state/tts/player.json", home != NULL ? home : ".");
}

double player_load_saved_speed(double fallback) {
    char path[4096];
    player_state_path(path, sizeof path);
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return fallback;
    }
    char buf[512] = "";
    size_t n = fread(buf, 1U, sizeof buf - 1U, fp);
    fclose(fp);
    buf[n] = '\0';
    const char *key = strstr(buf, "\"speed\"");
    if (key == NULL) {
        return fallback;
    }
    const char *colon = strchr(key, ':');
    if (colon == NULL) {
        return fallback;
    }
    double val = strtod(colon + 1, NULL);
    return (val >= 0.25 && val <= 4.0) ? val : fallback;
}

bool player_save_speed(double speed) {
    if (speed < 0.25 || speed > 4.0) {
        return false;
    }
    char path[3840];
    player_state_path(path, sizeof path);
    mkdir_parent(path);
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL) {
        return false;
    }
    fprintf(fp, "{\n  \"speed\": %.3f\n}\n", speed);
    fclose(fp);
    return rename(tmp, path) == 0;
}

player_appearance player_appearance_default(void) {
    return (player_appearance){
        .width = 460U,
        .height = 96U,
        .bottom_margin = 28,
        .corner_radius = 18.0f,
        .bg_rgba = 0xE61F1D2EU,
        .accent_rgba = 0xFF77C1F6U,
        .text_rgba = 0xFFF4EFE0U,
        .dark_theme = true,
        .reduced_motion = false,
    };
}

static void appearance_path(char *buf, size_t cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        snprintf(buf, cap, "%s/tts/player-appearance.toml", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.config/tts/player-appearance.toml", home != NULL ? home : ".");
}

bool player_appearance_load(player_appearance *out) {
    if (out == NULL) {
        return false;
    }
    *out = player_appearance_default();
    char path[4096];
    appearance_path(path, sizeof path);
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return true;
    }
    char line[256];
    while (fgets(line, sizeof line, fp) != NULL) {
        unsigned int u = 0;
        int d = 0;
        float f = 0.0f;
        if (sscanf(line, "width = %u", &u) == 1 && u >= 240U && u <= 1200U) {
            out->width = u;
        } else if (sscanf(line, "height = %u", &u) == 1 && u >= 64U && u <= 320U) {
            out->height = u;
        } else if (sscanf(line, "bottom_margin = %d", &d) == 1 && d >= 0 && d <= 400) {
            out->bottom_margin = d;
        } else if (sscanf(line, "corner_radius = %f", &f) == 1 && f >= 0.0f && f <= 48.0f) {
            out->corner_radius = f;
        } else if (sscanf(line, "bg_rgba = %u", &u) == 1) {
            out->bg_rgba = u;
        } else if (sscanf(line, "accent_rgba = %u", &u) == 1) {
            out->accent_rgba = u;
        } else if (sscanf(line, "dark_theme = %d", &d) == 1) {
            out->dark_theme = d != 0;
        } else if (sscanf(line, "reduced_motion = %d", &d) == 1) {
            out->reduced_motion = d != 0;
        }
    }
    fclose(fp);
    return true;
}

bool player_appearance_save(const player_appearance *cfg) {
    if (cfg == NULL) {
        return false;
    }
    char path[3840];
    appearance_path(path, sizeof path);
    mkdir_parent(path);
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL) {
        return false;
    }
    fprintf(fp,
            "width = %u\nheight = %u\nbottom_margin = %d\ncorner_radius = %.1f\n"
            "bg_rgba = %u\naccent_rgba = %u\ndark_theme = %d\nreduced_motion = %d\n",
            cfg->width, cfg->height, cfg->bottom_margin, cfg->corner_radius, cfg->bg_rgba, cfg->accent_rgba,
            cfg->dark_theme ? 1 : 0, cfg->reduced_motion ? 1 : 0);
    fclose(fp);
    return rename(tmp, path) == 0;
}
