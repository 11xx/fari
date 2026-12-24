#define _POSIX_C_SOURCE 200809L

#include "pcm_stream.h"

#include <errno.h>
#include <math.h>
#include <poll.h>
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
        .max_bytes = (max_bytes > 0U) ? max_bytes : (size_t)FARI_PCM_DEFAULT_CAP_BYTES,
        .state = PCM_FILLING,
        .bin_samples = (sample_rate / 50U > 0U) ? (sample_rate / 50U) : 1U, /* 20 ms bins */
        /* One-pole low-pass coefficients for the 400 Hz and 2.5 kHz crossovers. */
        .lp_k_low = 1.0f - expf(-6.2831853f * 400.0f / (float)sample_rate),
        .lp_k_mid = 1.0f - expf(-6.2831853f * 2500.0f / (float)sample_rate),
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
    free(s->bands);
    *s = (pcm_stream){0};
}

bool pcm_stream_read_header_fd(int fd, uint32_t *out_rate, uint16_t *out_ch, uint16_t *out_width, uint32_t *out_flags) {
    uint8_t hdr[20];
    if (!read_exact_fd(fd, hdr, sizeof hdr)) {
        return false;
    }
    if (memcmp(hdr, FARI_PCM_MAGIC, 8U) != 0) {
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
        float *grown_bands = realloc(s->bands, next_cap * 3U * sizeof *grown_bands);
        if (grown_bands == NULL) {
            return false;
        }
        s->bands = grown_bands;
        s->peak_cap = next_cap;
    }
    memcpy(s->bands + s->peak_count * 3U, s->band_accum, sizeof s->band_accum);
    s->peaks[s->peak_count++] = peak;
    s->band_accum[0] = s->band_accum[1] = s->band_accum[2] = 0.0f;
    return true;
}

static void update_peaks_locked(pcm_stream *s, const uint8_t *data, size_t n) {
    size_t samples = n / 2U;
    for (size_t i = 0; i < samples; ++i) {
        uint16_t raw = read_u16_le(data + i * 2U);
        int16_t sv = 0;
        memcpy(&sv, &raw, sizeof sv);
        float x = (float)sv / 32768.0f;
        float amp = fabsf(x);
        if (amp > s->bin_accum_peak) {
            s->bin_accum_peak = amp;
        }
        s->lp_low += s->lp_k_low * (x - s->lp_low);
        s->lp_mid += s->lp_k_mid * (x - s->lp_mid);
        float b[3] = {fabsf(s->lp_low), fabsf(s->lp_mid - s->lp_low), fabsf(x - s->lp_mid)};
        for (int k = 0; k < 3; ++k) {
            if (b[k] > s->band_accum[k]) {
                s->band_accum[k] = b[k];
            }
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

static bool stream_is_cancelled(pcm_stream *s) {
    pthread_mutex_lock(&s->mu);
    bool cancelled = s->cancelled;
    pthread_mutex_unlock(&s->mu);
    return cancelled;
}

static bool read_exact_cancellable(pcm_stream *s, int fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        if (stream_is_cancelled(s)) {
            return false;
        }
        struct pollfd pfd = {.fd = fd, .events = POLLIN};
        int pr = poll(&pfd, 1, 40);
        if (pr < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (pr == 0) {
            continue;
        }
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

void pcm_stream_pump_fd(pcm_stream *s, int fd) {
    uint8_t len_buf[4];
    uint8_t *scratch = NULL;
    size_t scratch_cap = 0;
    bool clean_eof = false;

    while (read_exact_cancellable(s, fd, len_buf, 4U)) {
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
        if (!read_exact_cancellable(s, fd, scratch, (size_t)frame_len)) {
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

bool pcm_stream_is_complete(pcm_stream *s) {
    if (s == NULL) {
        return false;
    }
    pthread_mutex_lock(&s->mu);
    bool done = (s->state == PCM_COMPLETE || s->state == PCM_FAILED);
    pthread_mutex_unlock(&s->mu);
    return done;
}

size_t pcm_stream_peak_count(pcm_stream *s) {
    if (s == NULL) {
        return 0U;
    }
    pthread_mutex_lock(&s->mu);
    size_t count = s->peak_count;
    pthread_mutex_unlock(&s->mu);
    return count;
}

size_t pcm_stream_copy_peaks_range(pcm_stream *s, size_t start_bin, float *dst, size_t max_bins,
                                   double *out_bin_seconds) {
    if (s == NULL) {
        return 0U;
    }
    pthread_mutex_lock(&s->mu);
    if (out_bin_seconds != NULL) {
        *out_bin_seconds =
            (s->sample_rate > 0U && s->bin_samples > 0U) ? ((double)s->bin_samples / (double)s->sample_rate) : 0.02;
    }
    if (dst == NULL || max_bins == 0U || start_bin >= s->peak_count || s->peaks == NULL) {
        pthread_mutex_unlock(&s->mu);
        return 0U;
    }
    size_t avail = s->peak_count - start_bin;
    size_t take = (avail < max_bins) ? avail : max_bins;
    memcpy(dst, s->peaks + start_bin, take * sizeof *dst);
    pthread_mutex_unlock(&s->mu);
    return take;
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

bool pcm_stream_level_at(pcm_stream *s, double seconds, float *out_level, float out_bands[3]) {
    if (s == NULL || !(seconds >= 0.0) || s->bin_samples == 0U) {
        return false;
    }
    pthread_mutex_lock(&s->mu);
    double bin = seconds * (double)s->sample_rate / (double)s->bin_samples;
    bool ok = bin < (double)s->peak_count && s->peaks != NULL && s->bands != NULL;
    if (ok) {
        size_t i = (size_t)bin;
        if (out_level != NULL) {
            *out_level = s->peaks[i];
        }
        if (out_bands != NULL) {
            memcpy(out_bands, s->bands + i * 3U, 3U * sizeof *out_bands);
        }
    }
    pthread_mutex_unlock(&s->mu);
    return ok;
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
        snprintf(buf, cap, "%s/fari/player.json", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.local/state/fari/player.json", home != NULL ? home : ".");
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

bool player_reset_saved_speed(void) {
    char path[4096];
    player_state_path(path, sizeof path);
    if (unlink(path) == 0 || errno == ENOENT) {
        return true;
    }
    return false;
}

static uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (uint32_t)r | ((uint32_t)g << 8U) | ((uint32_t)b << 16U) | ((uint32_t)a << 24U);
}

typedef struct theme_palette {
    uint8_t bg_r, bg_g, bg_b;
    uint32_t surface_rgba;
    uint32_t text_rgba;
    uint32_t muted_rgba;
    uint32_t border_rgba;
} theme_palette;

static uint32_t accent_swatch_for(uint32_t accent_index) {
    switch (accent_index) {
    case 0U:
        return pack_rgba(0x4DU, 0xA6U, 0xE8U, 0xFFU); /* Ice */
    case 1U:
        return pack_rgba(0xE8U, 0xA8U, 0x49U, 0xFFU); /* Amber */
    case 2U:
        return pack_rgba(0xDFU, 0x7AU, 0x92U, 0xFFU); /* Rose */
    case 3U:
        return pack_rgba(0x38U, 0xBFU, 0xA8U, 0xFFU); /* Mint */
    case 4U:
        return pack_rgba(0x7CU, 0x6AU, 0xF2U, 0xFFU); /* Violet */
    case 5U:
        return pack_rgba(0xEBU, 0x6FU, 0x5CU, 0xFFU); /* Coral */
    default:
        return pack_rgba(0x4DU, 0xA6U, 0xE8U, 0xFFU);
    }
}

static theme_palette palette_for(bool dark_theme) {
    if (dark_theme) {
        return (theme_palette){
            .bg_r = 0x16U,
            .bg_g = 0x18U,
            .bg_b = 0x1DU,
            .surface_rgba = pack_rgba(0x20U, 0x24U, 0x2CU, 0xF5U),
            .text_rgba = pack_rgba(0xEFU, 0xF2U, 0xF7U, 0xFFU),
            .muted_rgba = pack_rgba(0x9AU, 0xA4U, 0xB2U, 0xFFU),
            .border_rgba = pack_rgba(0xFFU, 0xFFU, 0xFFU, 0x29U),
        };
    }
    return (theme_palette){
        .bg_r = 0xF5U,
        .bg_g = 0xF6U,
        .bg_b = 0xF8U,
        .surface_rgba = pack_rgba(0xFFU, 0xFFU, 0xFFU, 0xFAU),
        .text_rgba = pack_rgba(0x18U, 0x1CU, 0x24U, 0xFFU),
        .muted_rgba = pack_rgba(0x59U, 0x62U, 0x73U, 0xFFU),
        .border_rgba = pack_rgba(0x18U, 0x1CU, 0x24U, 0x29U),
    };
}

static uint32_t with_alpha(uint32_t rgba, float opacity) {
    if (opacity < 0.60f) {
        opacity = 0.60f;
    }
    if (opacity > 1.0f) {
        opacity = 1.0f;
    }
    uint32_t a = (uint32_t)lroundf(opacity * 255.0f);
    if (a > 255U) {
        a = 255U;
    }
    return (rgba & 0x00FFFFFFU) | (a << 24U);
}

const char *player_theme_mode_name(fari_theme_mode mode) {
    switch (mode) {
    case FARI_THEME_SYSTEM:
        return "system";
    case FARI_THEME_DARK:
        return "dark";
    case FARI_THEME_LIGHT:
        return "light";
    }
    return "system";
}

const char *player_theme_mode_label(fari_theme_mode mode) {
    switch (mode) {
    case FARI_THEME_SYSTEM:
        return "System";
    case FARI_THEME_DARK:
        return "Dark";
    case FARI_THEME_LIGHT:
        return "Light";
    }
    return "System";
}

bool player_theme_mode_from_name(const char *name, fari_theme_mode *out) {
    if (name == NULL || out == NULL) {
        return false;
    }
    if (strcmp(name, "system") == 0) {
        *out = FARI_THEME_SYSTEM;
        return true;
    }
    if (strcmp(name, "dark") == 0) {
        *out = FARI_THEME_DARK;
        return true;
    }
    if (strcmp(name, "light") == 0) {
        *out = FARI_THEME_LIGHT;
        return true;
    }
    return false;
}

uint32_t player_appearance_accent_swatch(uint32_t accent_index) {
    return accent_swatch_for((accent_index < (uint32_t)FARI_ACCENT_COUNT) ? accent_index : 0U);
}

void player_appearance_resolve_palette(player_appearance *cfg) {
    if (cfg == NULL) {
        return;
    }
    bool dark = true;
    switch (cfg->theme_mode) {
    case FARI_THEME_SYSTEM:
        dark = !cfg->system_prefers_light;
        break;
    case FARI_THEME_DARK:
        dark = true;
        break;
    case FARI_THEME_LIGHT:
        dark = false;
        break;
    }
    theme_palette pal = palette_for(dark);
    cfg->dark_theme = dark;
    cfg->bg_rgba = with_alpha(pack_rgba(pal.bg_r, pal.bg_g, pal.bg_b, 0xFFU), cfg->opacity);
    cfg->surface_rgba = pal.surface_rgba;
    cfg->text_rgba = pal.text_rgba;
    cfg->muted_rgba = pal.muted_rgba;
    cfg->border_rgba = pal.border_rgba;
    cfg->accent_rgba = player_appearance_accent_swatch(cfg->accent_index);
}

bool player_appearance_set_theme_mode(player_appearance *cfg, fari_theme_mode mode) {
    if (cfg == NULL || (uint32_t)mode >= (uint32_t)FARI_THEME_MODE_COUNT) {
        return false;
    }
    cfg->theme_mode = mode;
    player_appearance_resolve_palette(cfg);
    return true;
}

bool player_appearance_set_system_light(player_appearance *cfg, bool prefers_light) {
    if (cfg == NULL) {
        return false;
    }
    bool prev_dark = cfg->dark_theme;
    cfg->system_prefers_light = prefers_light;
    player_appearance_resolve_palette(cfg);
    return cfg->dark_theme != prev_dark;
}

bool player_appearance_apply_accent(player_appearance *cfg, uint32_t accent_index) {
    if (cfg == NULL || accent_index >= (uint32_t)FARI_ACCENT_COUNT) {
        return false;
    }
    cfg->accent_follows_skin = false;
    cfg->accent_index = accent_index;
    cfg->accent_rgba = player_appearance_accent_swatch(accent_index);
    return true;
}

void player_appearance_follow_skin_accent(player_appearance *cfg) {
    if (cfg != NULL) {
        cfg->accent_follows_skin = true;
    }
}

bool player_appearance_set_skin(player_appearance *cfg, fari_skin_id skin) {
    if (cfg == NULL || (uint32_t)skin >= (uint32_t)FARI_SKIN_COUNT) {
        return false;
    }
    bool changed = cfg->skin != skin;
    cfg->skin = skin;
    return changed;
}

uint32_t player_appearance_bg_with_opacity(const player_appearance *cfg) {
    if (cfg == NULL) {
        return pack_rgba(0x16U, 0x18U, 0x1DU, 0xF0U);
    }
    return with_alpha(cfg->bg_rgba, cfg->opacity);
}

player_appearance player_appearance_default(void) {
    player_appearance cfg = {
        .skin = FARI_SKIN_DEFAULT,
        .accent_follows_skin = true,
        .radius_follows_skin = true,
        .theme_mode = FARI_THEME_SYSTEM,
        .system_prefers_light = false,
        .accent_index = 0U,
        .opacity = 1.0f,
        .scale = 1.0f,
        .width = 360U,
        .height = 64U,
        .bottom_margin = 28,
        .corner_radius = 14.0f,
        .reduced_motion = false,
    };
    player_appearance_resolve_palette(&cfg);
    return cfg;
}

static void appearance_state_path(char *buf, size_t cap) {
    const char *xdg = getenv("XDG_STATE_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        snprintf(buf, cap, "%s/fari/appearance.toml", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.local/state/fari/appearance.toml", home != NULL ? home : ".");
}

static void appearance_legacy_config_path(char *buf, size_t cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        snprintf(buf, cap, "%s/fari/appearance.toml", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.config/fari/appearance.toml", home != NULL ? home : ".");
}

static bool parse_appearance_file(FILE *fp, player_appearance *out, bool legacy) {
    bool explicit_mode = false;
    bool has_skin_key = false;
    bool has_accent_key = false;
    bool has_radius_key = false;
    char line[256];
    while (fgets(line, sizeof line, fp) != NULL) {
        unsigned int u = 0;
        int d = 0;
        float f = 0.0f;
        char str[32] = "";
        fari_theme_mode parsed_mode = FARI_THEME_SYSTEM;
        fari_skin_id parsed_skin = FARI_SKIN_STUDIO;
        if (sscanf(line, "theme_mode = \"%31[^\"]\"", str) == 1 && player_theme_mode_from_name(str, &parsed_mode)) {
            out->theme_mode = parsed_mode;
            explicit_mode = true;
        } else if (sscanf(line, "skin = \"%31[^\"]\"", str) == 1) {
            has_skin_key = true;
            if (fari_skin_from_name(str, &parsed_skin)) {
                out->skin = parsed_skin;
            }
        } else if (sscanf(line, "accent = \"%31[^\"]\"", str) == 1) {
            has_accent_key = true;
            out->accent_follows_skin = strcmp(str, "skin") == 0;
        } else if (sscanf(line, "radius = \"%31[^\"]\"", str) == 1) {
            has_radius_key = true;
            out->radius_follows_skin = strcmp(str, "skin") == 0;
        } else if (legacy && !explicit_mode && sscanf(line, "preset = \"%31[^\"]\"", str) == 1) {
            out->theme_mode = (strcmp(str, "paper") == 0) ? FARI_THEME_LIGHT : FARI_THEME_DARK;
        } else if (sscanf(line, "accent_index = %u", &u) == 1 && u < (unsigned int)FARI_ACCENT_COUNT) {
            out->accent_index = u;
        } else if (sscanf(line, "opacity = %f", &f) == 1 && f >= 0.60f && f <= 1.0f) {
            out->opacity = f;
        } else if (sscanf(line, "scale = %f", &f) == 1 && f >= 0.80f && f <= 1.35f) {
            out->scale = f;
        } else if (sscanf(line, "width = %u", &u) == 1 && u >= 240U && u <= 1200U) {
            out->width = u;
        } else if (sscanf(line, "height = %u", &u) == 1 && u >= 48U && u <= 320U) {
            out->height = u;
        } else if (sscanf(line, "bottom_margin = %d", &d) == 1 && d >= 0 && d <= 400) {
            out->bottom_margin = d;
        } else if (sscanf(line, "corner_radius = %f", &f) == 1 && f >= 0.0f && f <= 48.0f) {
            out->corner_radius = f;
        } else if (legacy && !explicit_mode && sscanf(line, "dark_theme = %d", &d) == 1) {
            out->theme_mode = (d != 0) ? FARI_THEME_DARK : FARI_THEME_LIGHT;
        } else if (sscanf(line, "reduced_motion = %d", &d) == 1) {
            out->reduced_motion = d != 0;
        }
    }
    /* Files written before skins existed: the old defaults hand control to the skin. */
    if (!has_accent_key) {
        out->accent_follows_skin = (out->accent_index == 0U);
    }
    if (!has_radius_key) {
        out->radius_follows_skin = fabsf(out->corner_radius - 14.0f) < 0.05f;
    }
    if (!has_skin_key && fabsf(out->opacity - 0.94f) < 0.005f) {
        out->opacity = 1.0f;
    }
    player_appearance_resolve_palette(out);
    return true;
}

bool player_appearance_load(player_appearance *out) {
    if (out == NULL) {
        return false;
    }
    bool prev_sys_light = out->system_prefers_light;
    *out = player_appearance_default();
    out->system_prefers_light = prev_sys_light;
    player_appearance_resolve_palette(out);

    char state_path[4096];
    appearance_state_path(state_path, sizeof state_path);
    FILE *fp = fopen(state_path, "r");
    if (fp != NULL) {
        (void)parse_appearance_file(fp, out, false);
        fclose(fp);
        return true;
    }

    /* One-time migration from legacy ~/.config/fari/appearance.toml into $XDG_STATE_HOME/fari/. */
    char legacy_path[4096];
    appearance_legacy_config_path(legacy_path, sizeof legacy_path);
    fp = fopen(legacy_path, "r");
    if (fp != NULL) {
        (void)parse_appearance_file(fp, out, true);
        fclose(fp);
        (void)player_appearance_save(out);
    }
    return true;
}

bool player_appearance_save(const player_appearance *cfg) {
    if (cfg == NULL) {
        return false;
    }
    char path[3840];
    appearance_state_path(path, sizeof path);
    mkdir_parent(path);
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL) {
        return false;
    }
    fprintf(fp,
            "skin = \"%s\"\ntheme_mode = \"%s\"\naccent = \"%s\"\naccent_index = %u\nopacity = %.3f\nscale = %.3f\n"
            "width = %u\nheight = %u\nbottom_margin = %d\nradius = \"%s\"\ncorner_radius = %.1f\n"
            "reduced_motion = %d\n",
            fari_skin_id_name(cfg->skin), player_theme_mode_name(cfg->theme_mode),
            cfg->accent_follows_skin ? "skin" : "custom", cfg->accent_index, cfg->opacity, cfg->scale, cfg->width,
            cfg->height, cfg->bottom_margin, cfg->radius_follows_skin ? "skin" : "custom", cfg->corner_radius,
            cfg->reduced_motion ? 1 : 0);
    fclose(fp);
    return rename(tmp, path) == 0;
}

bool player_appearance_reset(player_appearance *out, bool system_prefers_light) {
    if (out == NULL) {
        return false;
    }
    *out = player_appearance_default();
    out->system_prefers_light = system_prefers_light;
    player_appearance_resolve_palette(out);
    return player_appearance_save(out);
}
