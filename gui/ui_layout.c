#define _POSIX_C_SOURCE 200809L

#include "ui_layout.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint32_t u32_min(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

static uint32_t u32_max(uint32_t a, uint32_t b) {
    return (a > b) ? a : b;
}

static uint32_t u32_clamp(uint32_t v, uint32_t lo, uint32_t hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static int32_t i32_clamp(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static float f_clamp(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static void resolve_output_dims(uint32_t *ow, uint32_t *oh) {
    if (*ow == 0U) {
        *ow = FARI_DEFAULT_OUTPUT_W;
    }
    if (*oh == 0U) {
        *oh = FARI_DEFAULT_OUTPUT_H;
    }
}

const char *fari_mode_name(fari_ui_mode mode) {
    switch (mode) {
    case FARI_MODE_COMPOSE:
        return "compose";
    case FARI_MODE_CAPTURE_HANDOFF:
        return "capture_handoff";
    case FARI_MODE_PLAYBACK:
        return "playback";
    case FARI_MODE_SETTINGS:
        return "settings";
    case FARI_MODE_NOWPLAYING:
        return "nowplaying";
    }
    return "unknown";
}

const char *fari_settings_tab_name(fari_settings_tab tab) {
    switch (tab) {
    case FARI_SETTINGS_TAB_APPEARANCE:
        return "appearance";
    case FARI_SETTINGS_TAB_PREP:
        return "prep";
    case FARI_SETTINGS_TAB_SPEECH:
        return "speech";
    case FARI_SETTINGS_TAB_PRIVACY:
        return "privacy";
    case FARI_SETTINGS_TAB_STORAGE:
        return "storage";
    case FARI_SETTINGS_TAB_OUTPUT:
        return "output";
    case FARI_SETTINGS_TAB_COUNT:
        break;
    }
    return "appearance";
}

bool fari_settings_tab_from_name(const char *name, fari_settings_tab *out) {
    if (name == NULL || out == NULL) {
        return false;
    }
    if (strcmp(name, "appearance") == 0 || strcmp(name, "0") == 0) {
        *out = FARI_SETTINGS_TAB_APPEARANCE;
        return true;
    }
    if (strcmp(name, "prep") == 0 || strcmp(name, "1") == 0) {
        *out = FARI_SETTINGS_TAB_PREP;
        return true;
    }
    if (strcmp(name, "speech") == 0 || strcmp(name, "2") == 0) {
        *out = FARI_SETTINGS_TAB_SPEECH;
        return true;
    }
    if (strcmp(name, "privacy") == 0 || strcmp(name, "3") == 0) {
        *out = FARI_SETTINGS_TAB_PRIVACY;
        return true;
    }
    if (strcmp(name, "output") == 0 || strcmp(name, "5") == 0) {
        *out = FARI_SETTINGS_TAB_OUTPUT;
        return true;
    }
    if (strcmp(name, "storage") == 0 || strcmp(name, "4") == 0) {
        *out = FARI_SETTINGS_TAB_STORAGE;
        return true;
    }
    return false;
}

const char *fari_setting_key_name(fari_setting_key_id key) {
    switch (key) {
    case FARI_SETKEY_PREP_ENABLED:
        return "prep.enabled";
    case FARI_SETKEY_PREP_ENTRY:
        return "prep.entry";
    case FARI_SETKEY_PREP_FALLBACK:
        return "prep.fallback_entry";
    case FARI_SETKEY_SPEECH_FALLBACK_ROUTE:
        return "speech.fallback_route";
    case FARI_SETKEY_SPEECH_LOCAL_FALLBACK:
        return "speech.local_fallback";
    case FARI_SETKEY_SPEECH_EXPRESSION:
        return "speech.expression";
    case FARI_SETKEY_SPEECH_SOUND_EFFECTS:
        return "speech.sound_effects";
    case FARI_SETKEY_SPEECH_HORIZON_SECONDS:
        return "speech.horizon_seconds";
    case FARI_SETKEY_SPEECH_MAX_IN_FLIGHT:
        return "speech.max_in_flight";
    case FARI_SETKEY_ROUTING_ZDR:
        return "routing.zdr";
    case FARI_SETKEY_ROUTING_TRAINING:
        return "routing.training";
    case FARI_SETKEY_ROUTING_MAX_COST:
        return "routing.max_cost_usd";
    case FARI_SETKEY_LIBRARY_KEEP:
        return "library.keep";
    case FARI_SETKEY_LOGS_KEEP:
        return "logs.keep";
    case FARI_SETKEY_LIBRARY_PRUNE_AUDIO_DAYS:
        return "library.prune_audio_days";
    case FARI_SETKEY_REGION_THEN:
        return "region.then";
    case FARI_SETKEY_REGION_NEXT:
        return "region.next";
    case FARI_SETKEY_NONE:
    case FARI_SETKEY_COUNT:
        break;
    }
    return "";
}

fari_setting_key_id fari_setting_key_from_name(const char *name) {
    if (name == NULL) {
        return FARI_SETKEY_NONE;
    }
    for (int i = 0; i < (int)FARI_SETKEY_COUNT; ++i) {
        if (strcmp(name, fari_setting_key_name((fari_setting_key_id)i)) == 0) {
            return (fari_setting_key_id)i;
        }
    }
    return FARI_SETKEY_NONE;
}

const char *fari_job_state_name(fari_job_state state) {
    switch (state) {
    case FARI_JOB_IDLE:
        return "idle";
    case FARI_JOB_LOADING:
        return "loading";
    case FARI_JOB_CAPTURING:
        return "capturing";
    case FARI_JOB_PLAYING:
        return "playing";
    case FARI_JOB_REFUSED:
        return "refused";
    case FARI_JOB_FAILED:
        return "failed";
    }
    return "unknown";
}

bool fari_mode_wants_keyboard(fari_ui_mode mode) {
    return mode == FARI_MODE_COMPOSE || mode == FARI_MODE_SETTINGS || mode == FARI_MODE_NOWPLAYING;
}

bool fari_mode_is_resizable(fari_ui_mode mode) {
    return mode == FARI_MODE_COMPOSE || mode == FARI_MODE_SETTINGS || mode == FARI_MODE_NOWPLAYING;
}

fari_size_bounds fari_mode_bounds(fari_ui_mode mode, uint32_t output_w, uint32_t output_h) {
    resolve_output_dims(&output_w, &output_h);
    uint32_t avail_w = (output_w > (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) ? (output_w - (uint32_t)(2 * FARI_VIEWPORT_MARGIN))
                                                                         : u32_max(1U, output_w);
    uint32_t avail_h = (output_h > (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) ? (output_h - (uint32_t)(2 * FARI_VIEWPORT_MARGIN))
                                                                         : u32_max(1U, output_h);

    fari_size_bounds b = {0};
    switch (mode) {
    case FARI_MODE_PLAYBACK:
    case FARI_MODE_CAPTURE_HANDOFF:
        b.min_w = 300U;
        b.min_h = 52U;
        b.max_w = 560U;
        b.max_h = 180U;
        b.default_w = 360U;
        b.default_h = 64U;
        break;
    case FARI_MODE_COMPOSE: {
        uint32_t cap_w = (uint32_t)((double)output_w * 0.65);
        uint32_t cap_h = (uint32_t)((double)output_h * 0.60);
        b.min_w = 360U;
        b.min_h = 180U;
        b.max_w = u32_min(720U, u32_max(1U, cap_w));
        /* From 400 up, a short output still fits the text, the instruction, its voice choice and every control. */
        b.max_h = u32_min(540U, u32_max((output_h >= 400U) ? u32_min(avail_h, 450U) : 1U, cap_h));
        b.default_w = 460U;
        b.default_h = 240U;
        break;
    }
    case FARI_MODE_NOWPLAYING: {
        uint32_t cap_w = (uint32_t)((double)output_w * 0.65);
        uint32_t cap_h = (uint32_t)((double)output_h * 0.70);
        b.min_w = 360U;
        b.min_h = 220U;
        b.max_w = u32_min(760U, u32_max(1U, cap_w));
        b.max_h = u32_min(640U, u32_max(1U, cap_h));
        b.default_w = 470U;
        b.default_h = 300U;
        break;
    }
    case FARI_MODE_SETTINGS: {
        uint32_t cap_w = (uint32_t)((double)output_w * 0.65);
        uint32_t cap_h = (uint32_t)((double)output_h * 0.70);
        b.min_w = 340U;
        b.min_h = 240U;
        b.max_w = u32_min(760U, u32_max(1U, cap_w));
        b.max_h = u32_min(640U, u32_max(1U, cap_h));
        b.default_w = 460U;
        b.default_h = 420U;
        break;
    }
    }

    b.max_w = u32_min(b.max_w, avail_w);
    b.max_h = u32_min(b.max_h, avail_h);
    if (b.max_w == 0U) {
        b.max_w = 1U;
    }
    if (b.max_h == 0U) {
        b.max_h = 1U;
    }
    b.min_w = u32_min(b.min_w, b.max_w);
    b.min_h = u32_min(b.min_h, b.max_h);
    b.default_w = u32_clamp(b.default_w, b.min_w, b.max_w);
    b.default_h = u32_clamp(b.default_h, b.min_h, b.max_h);
    return b;
}

fari_geom fari_clamp_geometry(fari_ui_mode mode, fari_geom geom, uint32_t output_w, uint32_t output_h) {
    resolve_output_dims(&output_w, &output_h);
    fari_size_bounds b = fari_mode_bounds(mode, output_w, output_h);
    geom.width = u32_clamp(geom.width, b.min_w, b.max_w);
    geom.height = u32_clamp(geom.height, b.min_h, b.max_h);

    if (output_w > geom.width + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        int32_t max_left = (int32_t)(output_w - geom.width) - FARI_VIEWPORT_MARGIN;
        geom.margin_left = i32_clamp(geom.margin_left, FARI_VIEWPORT_MARGIN, max_left);
    } else if (output_w >= geom.width + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        geom.margin_left = FARI_VIEWPORT_MARGIN;
    } else {
        geom.margin_left = 0;
    }

    if (output_h > geom.height + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        int32_t max_top = (int32_t)(output_h - geom.height) - FARI_VIEWPORT_MARGIN;
        geom.margin_top = i32_clamp(geom.margin_top, FARI_VIEWPORT_MARGIN, max_top);
    } else if (output_h >= geom.height + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        geom.margin_top = FARI_VIEWPORT_MARGIN;
    } else {
        geom.margin_top = 0;
    }
    return geom;
}

fari_geom fari_default_geometry(fari_ui_mode mode, uint32_t output_w, uint32_t output_h) {
    resolve_output_dims(&output_w, &output_h);
    fari_size_bounds b = fari_mode_bounds(mode, output_w, output_h);
    int32_t cx = (output_w > b.default_w) ? (int32_t)((output_w - b.default_w) / 2U) : FARI_VIEWPORT_MARGIN;
    int32_t bottom_pad = (mode == FARI_MODE_PLAYBACK) ? 36 : 72;
    int32_t ty = (output_h > b.default_h + (uint32_t)bottom_pad)
                     ? (int32_t)(output_h - b.default_h) - bottom_pad
                     : FARI_VIEWPORT_MARGIN;
    fari_geom g = {
        .margin_left = cx,
        .margin_top = ty,
        .width = b.default_w,
        .height = b.default_h,
    };
    return fari_clamp_geometry(mode, g, output_w, output_h);
}

fari_geom fari_morph_target_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w, uint32_t target_h,
                                     uint32_t output_w, uint32_t output_h) {
    resolve_output_dims(&output_w, &output_h);
    fari_size_bounds b = fari_mode_bounds(target_mode, output_w, output_h);
    uint32_t w = (target_w > 0U) ? u32_clamp(target_w, b.min_w, b.max_w) : b.default_w;
    uint32_t h = (target_h > 0U) ? u32_clamp(target_h, b.min_h, b.max_h) : b.default_h;

    /* Preserve horizontal centre and bottom anchor so expansion near screen edges shifts smoothly inward. */
    int32_t center_x = current.margin_left + (int32_t)(current.width / 2U);
    int32_t bottom_y = current.margin_top + (int32_t)current.height;
    fari_geom next = {
        .margin_left = center_x - (int32_t)(w / 2U),
        .margin_top = bottom_y - (int32_t)h,
        .width = w,
        .height = h,
    };
    return fari_clamp_geometry(target_mode, next, output_w, output_h);
}

fari_geom fari_drawer_toggle_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w,
                                      uint32_t target_h, uint32_t output_w, uint32_t output_h, bool *in_out_shifted,
                                      int32_t *in_out_saved_top) {
    resolve_output_dims(&output_w, &output_h);
    fari_size_bounds b = fari_mode_bounds(target_mode, output_w, output_h);
    uint32_t w = (target_w > 0U) ? u32_clamp(target_w, b.min_w, b.max_w) : b.default_w;
    uint32_t h = (target_h > 0U) ? u32_clamp(target_h, b.min_h, b.max_h) : b.default_h;

    int32_t center_x = current.margin_left + (int32_t)(current.width / 2U);
    int32_t want_top = current.margin_top;
    if (target_mode == FARI_MODE_PLAYBACK) {
        if (in_out_shifted != NULL && *in_out_shifted && in_out_saved_top != NULL) {
            want_top = *in_out_saved_top;
        }
        if (in_out_shifted != NULL) {
            *in_out_shifted = false;
        }
    }
    fari_geom next = {
        .margin_left = center_x - (int32_t)(w / 2U),
        .margin_top = want_top,
        .width = w,
        .height = h,
    };
    fari_geom clamped = fari_clamp_geometry(target_mode, next, output_w, output_h);
    if (target_mode == FARI_MODE_NOWPLAYING && in_out_shifted != NULL && in_out_saved_top != NULL) {
        if (clamped.margin_top != current.margin_top) {
            *in_out_shifted = true;
            *in_out_saved_top = current.margin_top;
        } else {
            *in_out_shifted = false;
        }
    }
    return clamped;
}

fari_geom fari_top_anchored_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w,
                                     uint32_t target_h, uint32_t output_w, uint32_t output_h,
                                     bool *in_out_shifted, int32_t *in_out_saved_top) {
    resolve_output_dims(&output_w, &output_h);
    fari_size_bounds b = fari_mode_bounds(target_mode, output_w, output_h);
    uint32_t w = (target_w > 0U) ? u32_clamp(target_w, b.min_w, b.max_w) : b.default_w;
    uint32_t h = (target_h > 0U) ? u32_clamp(target_h, b.min_h, b.max_h) : b.default_h;

    int32_t center_x = current.margin_left + (int32_t)(current.width / 2U);
    int32_t want_top = current.margin_top;
    bool restoring = false;
    if (h < current.height && in_out_shifted != NULL && *in_out_shifted && in_out_saved_top != NULL) {
        want_top = *in_out_saved_top;
        restoring = true;
    }
    fari_geom next = {
        .margin_left = center_x - (int32_t)(w / 2U),
        .margin_top = want_top,
        .width = w,
        .height = h,
    };
    fari_geom clamped = fari_clamp_geometry(target_mode, next, output_w, output_h);
    if (in_out_shifted != NULL && in_out_saved_top != NULL) {
        if (h > current.height) {
            if (clamped.margin_top != current.margin_top && !*in_out_shifted) {
                *in_out_shifted = true;
                *in_out_saved_top = current.margin_top;
            }
        } else if (restoring && clamped.margin_top == *in_out_saved_top) {
            *in_out_shifted = false;
        }
    }
    return clamped;
}

fari_geom fari_compose_resize_geometry(fari_geom current, uint32_t target_w, uint32_t target_h, uint32_t output_w,
                                       uint32_t output_h, bool *in_out_shifted, int32_t *in_out_saved_top) {
    return fari_top_anchored_geometry(current, FARI_MODE_COMPOSE, target_w, target_h, output_w, output_h,
                                      in_out_shifted, in_out_saved_top);
}

void fari_morph_start(fari_morph *m, fari_geom from, fari_geom to, uint64_t now_ms, bool reduced_motion) {
    if (m == NULL) {
        return;
    }
    m->from = from;
    m->to = to;
    m->start_ms = now_ms;
    m->duration_ms = reduced_motion ? 0U : 180U;
    m->active = (m->duration_ms > 0U) &&
                (from.margin_left != to.margin_left || from.margin_top != to.margin_top ||
                 from.width != to.width || from.height != to.height);
}

fari_geom fari_morph_sample(fari_morph *m, fari_ui_mode mode, uint64_t now_ms, uint32_t output_w, uint32_t output_h) {
    if (m == NULL) {
        return fari_default_geometry(mode, output_w, output_h);
    }
    if (!m->active || m->duration_ms == 0U || now_ms >= m->start_ms + (uint64_t)m->duration_ms) {
        m->active = false;
        return fari_clamp_geometry(mode, m->to, output_w, output_h);
    }
    double elapsed = (now_ms > m->start_ms) ? (double)(now_ms - m->start_ms) : 0.0;
    double t = elapsed / (double)m->duration_ms;
    if (t < 0.0) {
        t = 0.0;
    }
    if (t > 1.0) {
        t = 1.0;
    }
    /* Cubic ease-out */
    double inv = 1.0 - t;
    double e = 1.0 - inv * inv * inv;

    fari_geom cur = {
        .margin_left = (int32_t)llround((double)m->from.margin_left + ((double)m->to.margin_left - (double)m->from.margin_left) * e),
        .margin_top = (int32_t)llround((double)m->from.margin_top + ((double)m->to.margin_top - (double)m->from.margin_top) * e),
        .width = (uint32_t)llround((double)m->from.width + ((double)m->to.width - (double)m->from.width) * e),
        .height = (uint32_t)llround((double)m->from.height + ((double)m->to.height - (double)m->from.height) * e),
    };
    /* Clamp against viewport safety margin without forcing final mode's min/max mid-transition. */
    resolve_output_dims(&output_w, &output_h);
    uint32_t max_avail_w = (output_w > (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) ? (output_w - (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) : u32_max(1U, output_w);
    uint32_t max_avail_h = (output_h > (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) ? (output_h - (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) : u32_max(1U, output_h);
    cur.width = u32_clamp(cur.width, 1U, max_avail_w);
    cur.height = u32_clamp(cur.height, 1U, max_avail_h);
    if (output_w >= cur.width + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        cur.margin_left = i32_clamp(cur.margin_left, FARI_VIEWPORT_MARGIN,
                                    (int32_t)(output_w - cur.width) - FARI_VIEWPORT_MARGIN);
    } else {
        cur.margin_left = 0;
    }
    if (output_h >= cur.height + (uint32_t)(2 * FARI_VIEWPORT_MARGIN)) {
        cur.margin_top = i32_clamp(cur.margin_top, FARI_VIEWPORT_MARGIN,
                                   (int32_t)(output_h - cur.height) - FARI_VIEWPORT_MARGIN);
    } else {
        cur.margin_top = 0;
    }
    return cur;
}

bool fari_ui_anim_step(fari_ui_anim *anim, float target, uint64_t now_ms, uint32_t dur_ms, bool snap) {
    if (anim == NULL) {
        return false;
    }
    if (!anim->initialized || snap || dur_ms == 0U) {
        anim->from = target;
        anim->to = target;
        anim->current = target;
        anim->start_ms = now_ms;
        anim->dur_ms = dur_ms;
        anim->active = false;
        anim->initialized = true;
        return false;
    }
    if (fabsf(target - anim->to) > 0.0005f) {
        if (anim->active) {
            uint64_t elapsed = (now_ms > anim->start_ms) ? (now_ms - anim->start_ms) : 0U;
            if (anim->dur_ms == 0U || elapsed >= (uint64_t)anim->dur_ms) {
                anim->current = anim->to;
            } else {
                float u = (float)elapsed / (float)anim->dur_ms;
                float inv = 1.0f - u;
                float ease = 1.0f - inv * inv * inv;
                anim->current = anim->from + (anim->to - anim->from) * ease;
            }
        }
        if (fabsf(target - anim->current) <= 0.0005f) {
            anim->from = target;
            anim->to = target;
            anim->current = target;
            anim->active = false;
            return false;
        }
        anim->from = anim->current;
        anim->to = target;
        anim->start_ms = now_ms;
        anim->dur_ms = dur_ms;
        anim->active = true;
        return true;
    }
    if (!anim->active) {
        anim->current = target;
        return false;
    }
    uint64_t elapsed = (now_ms > anim->start_ms) ? (now_ms - anim->start_ms) : 0U;
    if (anim->dur_ms == 0U || elapsed >= (uint64_t)anim->dur_ms) {
        anim->current = anim->to;
        anim->active = false;
        return false;
    }
    float u = (float)elapsed / (float)anim->dur_ms;
    float inv = 1.0f - u;
    float ease = 1.0f - inv * inv * inv;
    anim->current = anim->from + (anim->to - anim->from) * ease;
    return true;
}

bool fari_rect_contains(fari_rect r, float x, float y) {
    return r.w > 0.0f && r.h > 0.0f && x >= r.x && x < (r.x + r.w) && y >= r.y && y < (r.y + r.h);
}

/* Speak is the main action: its part of the row it shares with Region. */
static const float FARI_SPEAK_SHARE = 0.62f;

static float text_w(fari_font f, float s, size_t chars) {
    return f.size * s * 0.58f * (float)chars;
}

static fari_skin_metrics metrics_for(const fari_skin *skin, float s) {
    const fari_skin *k = (skin != NULL) ? skin : fari_skin_get(FARI_SKIN_STUDIO);
    return fari_skin_metrics_scaled(&k->metrics, s);
}

static const fari_skin *skin_or_default(const fari_skin *skin) {
    return (skin != NULL) ? skin : fari_skin_get(FARI_SKIN_STUDIO);
}

static float prep_chip_width(const fari_skin *skin, float s) {
    fari_skin_metrics m = metrics_for(skin, s);
    float em = ((fari_player_style)skin->metrics.player == FARI_PLAYER_CONSOLE) ? 0.68f : 0.58f;
    /* The "Prep" legend sits over the active model's short name in 7 px type; the column fits
     * the wider of the two, up to about 16 characters of the small type. */
    float label_w = fmaxf(skin->type.chip_name.size * s * em * 4.0f, 7.0f * s * em * 16.0f);
    switch ((fari_switch_style)m.toggle) {
    case FARI_SWITCH_IOS:
        return 14.0f * s + label_w + 6.0f * s + 46.0f * s + 6.0f * s;
    case FARI_SWITCH_BOX:
        return 2.0f * m.chip_pad_x + 10.0f * s + 7.0f * s + label_w + 6.0f * s;
    case FARI_SWITCH_PILL:
    default:
        return 2.0f * m.chip_pad_x + 24.0f * s + 7.0f * s + label_w + 6.0f * s;
    }
}

typedef struct recent_metrics {
    float top_gap;
    float collapsed_h;
    float hdr_h;
    float row_h;
    float row_gap;
    float box_pad_top;
    float box_pad_bot;
    float box_pad_x;
} recent_metrics;

fari_text_action_metrics fari_compose_text_action_metrics(const fari_skin_metrics *m, float s) {
    if (m == NULL) {
        m = &fari_skin_get(FARI_SKIN_STUDIO)->metrics;
    }
    if (!(s > 0.0f) || !isfinite(s)) {
        s = 1.0f;
    }
    bool liquid = (m->header == FARI_HEADER_SHEET);
    bool reader = (m->field == FARI_FIELD_RULE);
    float pill_h_u = roundf(f_clamp(m->btn_h * 0.42f + 8.0f, 21.0f, 28.0f));
    float lane_h_u = pill_h_u + (pill_h_u >= 24.0f ? 8.0f : 7.0f);
    float icon_btn_w_u = pill_h_u + 2.0f;
    float action_icon_u = roundf(pill_h_u * 0.47f * 2.0f) * 0.5f;
    float close_icon_u = fmaxf(9.0f, roundf(pill_h_u * 0.41f * 2.0f) * 0.5f);
    float paste_pad_l_u = roundf(pill_h_u * (liquid ? 0.39f : 0.38f));
    float paste_pad_r_u = roundf(pill_h_u * 0.34f);
    float icon_gap_u = roundf(pill_h_u * 0.18f * 2.0f) * 0.5f;
    float sep_h_u = roundf(pill_h_u * 0.55f);
    float sep_space_u = roundf(pill_h_u * 0.21f);
    float pill_inset_r_u = liquid ? 9.0f : (reader ? 2.0f : 6.0f);
    float hint_pad_l_u = reader ? 0.0f : fmaxf(8.0f, m->field_pad_x);
    return (fari_text_action_metrics){
        .lane_h = lane_h_u * s,
        .lane_gap = 2.0f * s,
        .pill_h = pill_h_u * s,
        .pill_inset_b = 4.0f * s,
        .pill_inset_r = pill_inset_r_u * s,
        .hint_pad_l = hint_pad_l_u * s,
        .hint_gap_r = 8.0f * s,
        .pad_out = 2.0f * s,
        .paste_pad_l = paste_pad_l_u * s,
        .paste_pad_r = paste_pad_r_u * s,
        .icon_gap = icon_gap_u * s,
        .paste_icon_sz = action_icon_u * s,
        .select_icon_sz = action_icon_u * s,
        .close_icon_sz = close_icon_u * s,
        .sep_h = sep_h_u * s,
        .sep_w = fmaxf(1.0f, s),
        .sep_space = sep_space_u * s,
        .icon_btn_w = icon_btn_w_u * s,
        .icon_btn_gap = 2.0f * s,
    };
}

static float compose_field_pad_v(const fari_skin_metrics *m, const fari_text_action_metrics *tm) {
    return m->field_pad_y + tm->lane_gap + tm->lane_h;
}

static float paste_label_em(const fari_skin *skin) {
    bool console = ((fari_player_style)skin->metrics.player == FARI_PLAYER_CONSOLE);
    return console ? 0.68f : ((skin->metrics.select == FARI_SELECT_TALLY) ? 0.49f : 0.56f);
}

/* The hint and its Undo take what the text actions leave of their lane. */
static void layout_text_hint(const fari_skin *skin, const fari_text_action_metrics *tm, float s,
                             fari_compose_layout *L) {
    float x = L->text_action_lane.x + tm->hint_pad_l;
    float w = fmaxf(0.0f, L->text_action_pill.x - tm->hint_gap_r - x);
    L->text_action_hint = (fari_rect){x, L->text_action_lane.y, w, L->text_action_lane.h};
    float undo_w = fminf(w, fmaxf(40.0f, ceilf(skin->type.pill_small.size * paste_label_em(skin) * 4.0f) + 18.0f) * s);
    L->btn_undo = (fari_rect){x + w - undo_w, L->btn_text_steer.y, undo_w, L->btn_text_steer.h};
}

static void layout_compose_text_actions(const fari_skin *skin, const fari_text_action_metrics *tm, float s,
                                        fari_compose_layout *L) {
    float lane_h = tm->lane_h;
    float lane_y = L->text_area.y + L->text_area.h - lane_h;
    L->text_action_lane = (fari_rect){L->text_area.x, lane_y, L->text_area.w, lane_h};

    bool console = ((fari_player_style)skin->metrics.player == FARI_PLAYER_CONSOLE);
    float paste_em = paste_label_em(skin);
    float paste_extra = console ? 4.0f : 2.0f;
    float label_w = fmaxf(26.0f, ceilf(skin->type.pill_small.size * paste_em * 5.0f) + paste_extra) * s;
    float paste_w = tm->paste_pad_l + tm->paste_icon_sz + tm->icon_gap + label_w + tm->paste_pad_r;
    float pill_w =
        tm->pad_out + 4.0f * tm->icon_btn_w + 2.0f * tm->sep_space + paste_w + 2.0f * tm->icon_btn_gap + tm->pad_out;

    float max_pill_w = fmaxf(0.0f, L->text_action_lane.w - tm->pill_inset_r);
    if (pill_w > max_pill_w) {
        pill_w = max_pill_w;
    }
    float pill_x = L->text_action_lane.x + L->text_action_lane.w - tm->pill_inset_r - pill_w;
    float pill_y = L->text_action_lane.y + L->text_action_lane.h - tm->pill_inset_b - tm->pill_h;
    L->text_action_pill = (fari_rect){pill_x, pill_y, pill_w, tm->pill_h};

    float btn_y = pill_y + 1.0f * s;
    float btn_h = fmaxf(1.0f, tm->pill_h - 2.0f * s);
    L->btn_text_steer = (fari_rect){pill_x + tm->pad_out, btn_y, tm->icon_btn_w, btn_h};
    L->btn_text_ghost =
        (fari_rect){L->btn_text_steer.x + tm->icon_btn_w + tm->icon_btn_gap, btn_y, tm->icon_btn_w, btn_h};
    L->btn_text_paste =
        (fari_rect){L->btn_text_ghost.x + tm->icon_btn_w + tm->sep_space, btn_y, paste_w, btn_h};
    L->btn_text_select_all = (fari_rect){L->btn_text_paste.x + paste_w + tm->sep_space, btn_y, tm->icon_btn_w, btn_h};
    L->btn_text_clear =
        (fari_rect){L->btn_text_select_all.x + tm->icon_btn_w + tm->icon_btn_gap, btn_y, tm->icon_btn_w, btn_h};

    layout_text_hint(skin, tm, s, L);
}

void fari_compose_add_capture(const fari_skin *skin, float s, bool scroll, bool picture, fari_compose_layout *L) {
    skin = skin_or_default(skin);
    fari_text_action_metrics tm = fari_compose_text_action_metrics(&skin->metrics, s);
    fari_rect *const slots[2] = {picture ? &L->btn_text_picture : NULL, scroll ? &L->btn_text_scroll : NULL};
    float gap = tm.sep_space;
    for (size_t i = 0U; i < 2U; ++i) {
        fari_rect *pill = &L->text_action_pill;
        float w = tm.icon_btn_w + gap;
        if (slots[i] == NULL || pill->x - w < L->text_action_lane.x) {
            continue;
        }
        pill->x -= w;
        pill->w += w;
        *slots[i] = (fari_rect){pill->x + tm.pad_out, L->btn_text_steer.y, tm.icon_btn_w, L->btn_text_steer.h};
        gap = tm.icon_btn_gap;
    }
    layout_text_hint(skin, &tm, s, L);
}

bool fari_text_hint_step(float *alpha, uint64_t *last_ms, char *text_buf, size_t text_cap,
                         const char *target_text, uint64_t now_ms, bool snap) {
    if (alpha == NULL || last_ms == NULL || text_buf == NULL || text_cap == 0U) {
        return false;
    }
    bool want = (target_text != NULL && target_text[0] != '\0');
    float target = want ? 1.0f : 0.0f;
    if (want) {
        (void)snprintf(text_buf, text_cap, "%s", target_text);
    }
    if (*alpha < 0.0f) {
        *alpha = 0.0f;
    } else if (*alpha > 1.0f) {
        *alpha = 1.0f;
    }
    if (snap) {
        *alpha = target;
        *last_ms = 0U;
        if (!want) {
            text_buf[0] = '\0';
        }
        return false;
    }
    if (fabsf(*alpha - target) <= 0.001f) {
        *alpha = target;
        *last_ms = 0U;
        if (!want) {
            text_buf[0] = '\0';
        }
        return false;
    }
    if (*last_ms == 0U || now_ms <= *last_ms) {
        *last_ms = now_ms;
        return true;
    }
    float dt_ms = (float)(now_ms - *last_ms);
    *last_ms = now_ms;
    float dur_ms = want ? 130.0f : 150.0f;
    float step = dt_ms / dur_ms;
    if (want) {
        *alpha = fminf(1.0f, *alpha + step);
    } else {
        *alpha = fmaxf(0.0f, *alpha - step);
    }
    if (fabsf(*alpha - target) <= 0.001f) {
        *alpha = target;
        *last_ms = 0U;
        if (!want) {
            text_buf[0] = '\0';
        }
        return false;
    }
    return true;
}

size_t fari_utf8_char_count(const char *s, size_t byte_len) {
    if (s == NULL || byte_len == 0U) {
        return 0U;
    }
    size_t count = 0U;
    for (size_t i = 0U; i < byte_len; ++i) {
        if (((unsigned char)s[i] & 0xC0U) != 0x80U) {
            ++count;
        }
    }
    return count;
}

static double lookup_prep_usd_per_1k(const fari_route_catalog *cat, const char *backend, const char *model) {
    if (cat == NULL || backend == NULL || backend[0] == '\0' || strcmp(backend, "none") == 0) {
        return 0.0;
    }
    bool have_model = (model != NULL && model[0] != '\0');
    if (have_model) {
        for (size_t i = 0U; i < cat->prep_entry_count; ++i) {
            const fari_prep_entry *e = &cat->prep_entries[i];
            if (e->has_usd_per_1k && strcmp(e->backend, backend) == 0 && strcmp(e->model, model) == 0) {
                return (e->usd_per_1k > 0.0 && isfinite(e->usd_per_1k)) ? e->usd_per_1k : 0.0;
            }
        }
    }
    int32_t pi_idx = fari_prep_find(cat, backend);
    if (pi_idx >= 0) {
        const fari_prep_item *pi = &cat->prep_items[pi_idx];
        if (have_model) {
            for (size_t m = 0U; m < pi->model_count; ++m) {
                if (pi->models[m].has_usd_per_1k && strcmp(pi->models[m].id, model) == 0) {
                    double r = pi->models[m].usd_per_1k;
                    return (r > 0.0 && isfinite(r)) ? r : 0.0;
                }
            }
        }
        if (pi->has_usd_per_1k) {
            return (pi->usd_per_1k > 0.0 && isfinite(pi->usd_per_1k)) ? pi->usd_per_1k : 0.0;
        }
    }
    return 0.0;
}

bool fari_compose_cost_estimate(const fari_route_catalog *cat, size_t selected_idx, bool prep_enabled,
                                const char *prep_backend, const char *prep_model, size_t text_chars,
                                bool lowercase, char *out, size_t cap, bool *out_over_limit) {
    if (out_over_limit != NULL) {
        *out_over_limit = false;
    }
    if (out != NULL && cap > 0U) {
        out[0] = '\0';
    }
    if (cat == NULL || cat->count == 0U || text_chars == 0U || out == NULL || cap == 0U) {
        return false;
    }
    size_t idx = (selected_idx < cat->count) ? selected_idx : 0U;
    const fari_route_item *item = &cat->items[idx];
    double route_rate = 0.0;
    if (item->has_effective_price) {
        route_rate = item->effective_usd_per_1k;
    } else if (strcmp(item->tier, "free") == 0) {
        route_rate = 0.0;
    } else {
        route_rate = item->price_per_1k;
    }
    if (!(route_rate > 0.0) || !isfinite(route_rate)) {
        route_rate = 0.0;
    }
    bool is_local = item->has_is_local ? item->is_local
                                       : (strncmp(item->route, "local:", 6U) == 0 || strcmp(item->badge, "local") == 0);
    double prep_rate = prep_enabled ? lookup_prep_usd_per_1k(cat, prep_backend, prep_model) : 0.0;
    double synth_usd = ((double)text_chars / 1000.0) * route_rate;
    double prep_usd = prep_enabled ? (((double)text_chars / 1000.0) * prep_rate) : 0.0;
    double total_usd = synth_usd + prep_usd;
    double retry_headroom = (cat->retry_headroom >= 1.0 && isfinite(cat->retry_headroom)) ? cat->retry_headroom : 1.5;
    double max_cost_usd = (cat->settings.routing_max_cost_usd.value > 0.0 &&
                           isfinite(cat->settings.routing_max_cost_usd.value))
                              ? cat->settings.routing_max_cost_usd.value
                              : 0.0;
    bool over_limit = (total_usd > 0.0) && (max_cost_usd > 0.0) && (total_usd * retry_headroom > max_cost_usd);
    if (out_over_limit != NULL) {
        *out_over_limit = over_limit;
    }

    if (is_local && prep_usd <= 0.0) {
        (void)snprintf(out, cap, "%s", lowercase ? "free (on device)" : "Free (on device)");
    } else if (total_usd <= 0.0) {
        (void)snprintf(out, cap, "%s", lowercase ? "est. free" : "Est. free");
    } else if (over_limit) {
        if (total_usd < 0.01) {
            (void)snprintf(out, cap, "%s", lowercase ? "est. <$0.01 (over limit)" : "Est. <$0.01 (over limit)");
        } else if (max_cost_usd < 0.01) {
            (void)snprintf(out, cap, lowercase ? "est. $%.2f (over $%.4f limit)" : "Est. $%.2f (over $%.4f limit)",
                           total_usd, max_cost_usd);
        } else {
            (void)snprintf(out, cap, lowercase ? "est. $%.2f (over $%.2f limit)" : "Est. $%.2f (over $%.2f limit)",
                           total_usd, max_cost_usd);
        }
    } else if (synth_usd > 0.0 && prep_usd > 0.0) {
        if (total_usd < 0.005) {
            (void)snprintf(out, cap, "%s", lowercase ? "est. <$0.01" : "Est. <$0.01");
        } else if (prep_usd >= 0.005) {
            (void)snprintf(out, cap,
                           lowercase ? "est. $%.2f (tts $%.2f, prep $%.2f)" : "Est. $%.2f (TTS $%.2f, prep $%.2f)",
                           total_usd, synth_usd, prep_usd);
        } else {
            (void)snprintf(out, cap, lowercase ? "est. $%.2f (+prep)" : "Est. $%.2f (+prep)", total_usd);
        }
    } else if (prep_usd > 0.0 && synth_usd <= 0.0) {
        if (prep_usd < 0.005) {
            (void)snprintf(out, cap, "%s", lowercase ? "est. <$0.01 (prep)" : "Est. <$0.01 (prep)");
        } else {
            (void)snprintf(out, cap, lowercase ? "est. $%.2f (prep)" : "Est. $%.2f (prep)", prep_usd);
        }
    } else if (total_usd < 0.005) {
        (void)snprintf(out, cap, "%s", lowercase ? "est. <$0.01" : "Est. <$0.01");
    } else {
        (void)snprintf(out, cap, lowercase ? "est. $%.2f" : "Est. $%.2f", total_usd);
    }
    return true;
}

static recent_metrics recent_metrics_for(const fari_skin *skin, float s) {
    skin = skin_or_default(skin);
    bool liquid = (skin->metrics.header == FARI_HEADER_SHEET);
    bool glass = (skin->metrics.player == FARI_PLAYER_GLASS);
    bool console = (skin->metrics.header == FARI_HEADER_PROMPT);
    bool reader = (skin->metrics.player == FARI_PLAYER_READER);
    if (liquid) {
        return (recent_metrics){
            .top_gap = 8.0f * s,
            .collapsed_h = 32.0f * s,
            .hdr_h = 28.0f * s,
            .row_h = 44.0f * s,
            .row_gap = 2.0f * s,
            .box_pad_top = 2.0f * s,
            .box_pad_bot = 4.0f * s,
            .box_pad_x = 4.0f * s,
        };
    }
    if (glass) {
        return (recent_metrics){
            .top_gap = 10.0f * s,
            .collapsed_h = 32.0f * s,
            .hdr_h = 26.0f * s,
            .row_h = 44.0f * s,
            .row_gap = 2.0f * s,
            .box_pad_top = 3.0f * s,
            .box_pad_bot = 4.0f * s,
            .box_pad_x = 4.0f * s,
        };
    }
    if (console) {
        return (recent_metrics){
            .top_gap = 10.0f * s,
            .collapsed_h = 24.0f * s,
            .hdr_h = 22.0f * s,
            .row_h = 38.0f * s,
            .row_gap = 0.0f,
            .box_pad_top = 4.0f * s,
            .box_pad_bot = 0.0f,
            .box_pad_x = 0.0f,
        };
    }
    if (reader) {
        return (recent_metrics){
            .top_gap = 12.0f * s,
            .collapsed_h = 30.0f * s,
            .hdr_h = 28.0f * s,
            .row_h = 44.0f * s,
            .row_gap = 0.0f,
            .box_pad_top = 4.0f * s,
            .box_pad_bot = 0.0f,
            .box_pad_x = 0.0f,
        };
    }
    /* Studio */
    return (recent_metrics){
        .top_gap = 11.0f * s,
        .collapsed_h = 28.0f * s,
        .hdr_h = 26.0f * s,
        .row_h = 42.0f * s,
        .row_gap = 0.0f,
        .box_pad_top = 4.0f * s,
        .box_pad_bot = 0.0f,
        .box_pad_x = 0.0f,
    };
}

static float recent_expanded_box_h(const recent_metrics *rm, size_t rows) {
    if (rows == 0U) {
        return 0.0f;
    }
    return rm->box_pad_top + rm->hdr_h + (float)rows * rm->row_h +
           ((rows > 1U) ? (float)(rows - 1U) * rm->row_gap : 0.0f) + rm->box_pad_bot;
}

typedef struct steer_metrics {
    float first_h; /* the line with one row of text, as tall as the chips below it */
    float line_h;
    float inset;   /* between the box and the chip standing in it */
    float gap;     /* between the box and the chip row */
    float who_h;
    float accents_h;
    float note_h;
    float row_gap;
    float tray_pad;
} steer_metrics;

static steer_metrics steer_metrics_for(const fari_skin *skin, const fari_skin_metrics *m, float s) {
    float line_h = skin->type.editor.size * s * 1.35f;
    return (steer_metrics){
        .first_h = fmaxf(m->chip_h, line_h + 8.0f * s),
        .line_h = line_h,
        .inset = 5.0f * s,
        .gap = m->row_gap,
        .who_h = 30.0f * s,
        .accents_h = 28.0f * s,
        .note_h = 16.0f * s,
        .row_gap = 8.0f * s,
        .tray_pad = 10.0f * s,
    };
}

static float steer_text_box_h(const steer_metrics *t, float text_h) {
    float extra = text_h - t->line_h * 1.25f;
    return t->first_h + ((extra > 0.0f) ? text_h - t->line_h + t->inset : 0.0f);
}

/* Height the voice choice adds below the text with its first ROWS rows. */
static float steer_tray_h(const steer_metrics *t, int rows) {
    float h = (rows > 0) ? t->who_h + t->tray_pad : 0.0f;
    h += (rows > 1) ? t->row_gap + t->accents_h : 0.0f;
    return h + ((rows > 2) ? t->row_gap + t->note_h : 0.0f);
}

static float steer_total_h(const steer_metrics *t, fari_steer_slot slot) {
    return (slot.text_h > 0.0f) ? steer_text_box_h(t, slot.text_h) + steer_tray_h(t, slot.tray ? 3 : 0) + t->gap : 0.0f;
}

float fari_steer_height(const fari_skin *skin, float s, fari_steer_slot steer) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    steer_metrics t = steer_metrics_for(skin, &m, s);
    return steer_total_h(&t, steer);
}

/* Stands the instruction line in BOX, below the text. Its placement is decided here alone. REST_H is the height
 * the box has when it is not moving: a moving box uncovers or hides what already stands in place. */
static void layout_steer_line(const steer_metrics *t, const fari_skin *skin, const fari_skin_metrics *m, float s,
                              fari_rect box, float rest_h, fari_steer_slot slot, fari_compose_layout *L) {
    float text_box = steer_text_box_h(t, slot.text_h);
    int rows = slot.tray ? 3 : 0;
    while (rows > 0 && t->first_h + steer_tray_h(t, rows) > rest_h + 0.5f) {
        --rows;
    }
    text_box = fmaxf(t->first_h, fminf(text_box, rest_h - steer_tray_h(t, rows)));
    L->steer_box = box;
    float pad = fmaxf(m->chip_pad_x, 10.0f * s);
    float icon = 15.0f * s;
    L->steer_icon = (fari_rect){box.x + pad, box.y, icon, t->first_h};
    float chip_h = t->first_h - 2.0f * t->inset;
    float voice_w = (slot.voice_w > 0.0f) ? slot.voice_w : text_w(skin->type.pill_small, s, 11U) + 34.0f * s;
    voice_w = fminf(voice_w, box.w * 0.52f);
    L->btn_steer_voice = (fari_rect){box.x + box.w - t->inset - voice_w, box.y + t->inset, voice_w, chip_h};
    float right = L->btn_steer_voice.x - 6.0f * s;
    if (slot.has_text) {
        float w = 22.0f * s;
        L->btn_steer_clear = (fari_rect){right - w, box.y + t->inset, w, chip_h};
        right -= w + 2.0f * s;
    }
    float x = L->steer_icon.x + icon + 9.0f * s;
    /* One row stands in the middle of the line, and more rows grow down from there. */
    float row_h = (slot.text_h > t->line_h * 1.25f) ? t->line_h : slot.text_h;
    float pad_y = fmaxf(0.0f, (t->first_h - row_h) * 0.5f);
    L->steer_inner = (fari_rect){x, box.y + pad_y, fmaxf(24.0f, right - x), text_box - 2.0f * pad_y};
    float y = box.y + text_box;
    float in = 10.0f * s;
    if (rows > 0) {
        float gap = 2.0f * s;
        /* The last choice has the longest name. */
        float unit = (box.w - 2.0f * in - 3.0f * gap) / 4.6f;
        float sx = box.x + in;
        for (int i = 0; i < FARI_STEER_VOICES; ++i) {
            float w = (i + 1 == FARI_STEER_VOICES) ? unit * 1.6f : unit;
            L->steer_who[i] = (fari_rect){sx, y, w, t->who_h};
            sx += w + gap;
        }
        y += t->who_h + t->row_gap;
    }
    if (rows > 1) {
        L->steer_accents = (fari_rect){box.x + in, y, box.w - 2.0f * in, t->accents_h};
        y += t->accents_h + t->row_gap;
    }
    if (rows > 2) {
        L->steer_note = (fari_rect){box.x + in + 6.0f * s, y, box.w - 2.0f * in - 12.0f * s, t->note_h};
    }
}

float fari_layout_accent_strip(const fari_skin *skin, float s, fari_rect strip, const fari_accent_choices *choices,
                               float scroll, fari_rect out[FARI_MAX_ACCENTS + 3]) {
    skin = skin_or_default(skin);
    float x = strip.x - scroll;
    float gap = 6.0f * s;
    for (size_t i = 0U; choices != NULL && i < choices->count; ++i) {
        float w = text_w(skin->type.pill_small, s, strlen(choices->items[i].label)) + 22.0f * s;
        out[i] = (fari_rect){x, strip.y, w, strip.h};
        x += w + gap;
    }
    return (choices != NULL && choices->count > 0U) ? x - gap + scroll - strip.x : 0.0f;
}

fari_compose_layout fari_layout_compose_recent(const fari_skin *skin, float s, float width, float height,
                                               bool has_audio, size_t recent_count, bool recent_expanded) {
    return fari_layout_compose_steer(skin, s, width, height, has_audio, recent_count, recent_expanded,
                                     (fari_steer_slot){0});
}

fari_compose_layout fari_layout_compose_steer(const fari_skin *skin, float s, float width, float height,
                                              bool has_audio, size_t recent_count, bool recent_expanded,
                                              fari_steer_slot steer) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_compose_layout L = {0};
    const float inner_w = fmaxf(40.0f, width - 2.0f * m.pad_x);
    const float gap = 8.0f * s;

    L.header = (fari_rect){m.pad_x, m.pad_top, inner_w, m.header_h};
    if (m.header == FARI_HEADER_SHEET) {
        /* Close sits at the far right, beside the way back to the player, away from the title. */
        float d = m.header_h;
        L.btn_customize = (fari_rect){m.pad_x, m.pad_top, d, d};
        L.btn_close = (fari_rect){width - m.pad_x - d, m.pad_top, d, d};
        if (has_audio) {
            L.btn_back_playback = (fari_rect){L.btn_close.x - gap - d, m.pad_top, d, d};
        }
        float tx = L.btn_customize.x + d + gap;
        float tr = (has_audio ? L.btn_back_playback.x : L.btn_close.x) - gap;
        float half = fminf(width * 0.5f - tx, tr - width * 0.5f);
        L.title = (fari_rect){width * 0.5f - half, m.pad_top, 2.0f * fmaxf(10.0f, half), d};
    } else {
        bool prompt = (m.header == FARI_HEADER_PROMPT);
        float close_w = prompt ? 22.0f * s : m.header_h;
        float em = prompt ? 0.68f : 0.58f;
        float cust_w = skin->type.hbtn.size * s * em * 8.0f + 2.0f * m.hbtn_pad_x + 4.0f * s;
        float back_w = text_w(skin->type.hbtn, s, 6U) + 2.0f * m.hbtn_pad_x;
        float bh = m.header_h;
        L.btn_close = (fari_rect){width - m.pad_x - close_w, m.pad_top, close_w, bh};
        L.btn_customize = (fari_rect){L.btn_close.x - 6.0f * s - cust_w, m.pad_top, cust_w, bh};
        float left_edge = L.btn_customize.x;
        if (has_audio) {
            L.btn_back_playback = (fari_rect){L.btn_customize.x - 6.0f * s - back_w, m.pad_top, back_w, bh};
            left_edge = L.btn_back_playback.x;
        }
        L.title = (fari_rect){m.pad_x, m.pad_top, fmaxf(20.0f, left_edge - m.pad_x - gap), bh};
    }

    float text_y = m.pad_top + m.header_h + m.header_gap;
    fari_text_action_metrics tm = fari_compose_text_action_metrics(&skin->metrics, s);
    float field_pad_v = compose_field_pad_v(&m, &tm);
    float min_text_h = fmaxf(44.0f * s, field_pad_v + 16.0f * s);
    steer_metrics tl = steer_metrics_for(skin, &m, s);
    float steer_h = steer_total_h(&tl, steer);
    float steer_rest_h = 0.0f;
    if (steer_h > 0.0f) {
        /* On a short card the instruction gives up its extra lines, then the end of its voice choice, before the
         * text gives up its own room. */
        float text_line_h = fmaxf(min_text_h, field_pad_v + tl.line_h);
        float room = height - (text_y + text_line_h + m.field_gap + m.chip_h + m.row_gap + m.btn_h + m.pad_bottom);
        float least = tl.first_h + tl.gap;
        /* While the line moves, its content keeps the places it has at rest. */
        float rest_h = fmaxf(least, fminf(steer_h, room));
        if (steer.tray && rest_h < steer_h) {
            /* A choice that shows fewer rows is only as tall as those, and the text keeps the rest. */
            int rows = 3;
            while (rows > 0 && least + steer_tray_h(&tl, rows) > rest_h + 0.5f) {
                --rows;
            }
            rest_h = fminf(rest_h, steer_text_box_h(&tl, steer.text_h) + steer_tray_h(&tl, rows) + tl.gap);
        }
        steer_rest_h = (steer.moving_h > 0.0f) ? steer_h : rest_h;
        steer_h = (steer.moving_h > 0.0f) ? steer.moving_h : steer_rest_h;
    }
    float recent_total_h = 0.0f;
    size_t want = (recent_count > (size_t)FARI_MAX_RECENT_READINGS) ? (size_t)FARI_MAX_RECENT_READINGS : recent_count;
    if (want > 0U) {
        recent_metrics rm = recent_metrics_for(skin, s);
        float default_lh = skin->type.editor.size * s * 1.25f;
        float comf_text_h = fmaxf(min_text_h, field_pad_v + 2.0f * default_lh);
        float fixed_above_comf = steer_h + text_y + comf_text_h + m.field_gap + m.chip_h + m.row_gap + m.btn_h + m.pad_bottom;
        float fixed_above_min = steer_h + text_y + min_text_h + m.field_gap + m.chip_h + m.row_gap + m.btn_h + m.pad_bottom;
        float avail_comf = height - fixed_above_comf;
        float avail_min = height - fixed_above_min;

        if (recent_expanded) {
            size_t shown = 0U;
            for (size_t k = want; k >= 1U; --k) {
                float need = rm.top_gap + recent_expanded_box_h(&rm, k);
                if (need <= avail_comf + 0.5f) {
                    shown = k;
                    break;
                }
            }
            if (shown == 0U) {
                for (size_t k = want; k >= 1U; --k) {
                    float need = rm.top_gap + recent_expanded_box_h(&rm, k);
                    if (need <= avail_min + 0.5f) {
                        shown = k;
                        break;
                    }
                }
            }
            if (shown > 0U) {
                float box_h = recent_expanded_box_h(&rm, shown);
                recent_total_h = rm.top_gap + box_h;
                L.recent_visible = true;
                L.recent_expanded = true;
                L.recent_shown = shown;
            } else if (rm.top_gap + rm.collapsed_h <= avail_min + 0.5f) {
                recent_total_h = rm.top_gap + rm.collapsed_h;
                L.recent_visible = true;
                L.recent_expanded = false;
                L.recent_shown = 0U;
            }
        } else {
            float need = rm.top_gap + rm.collapsed_h;
            if (need <= avail_min + 0.5f) {
                recent_total_h = need;
                L.recent_visible = true;
                L.recent_expanded = false;
                L.recent_shown = 0U;
            }
        }
    }

    float btn_y = height - m.pad_bottom - recent_total_h - m.btn_h;
    float chips_y = btn_y - m.row_gap - m.chip_h;
    float text_h = chips_y - m.field_gap - steer_h - text_y;
    text_h = fmaxf((steer_h > 0.0f) ? field_pad_v + 12.0f * s : min_text_h, text_h);
    L.text_area = (fari_rect){m.pad_x, text_y, inner_w, text_h};
    layout_compose_text_actions(skin, &tm, s, &L);
    float inner_h = fmaxf(16.0f * s, (L.text_action_lane.y - tm.lane_gap) - (text_y + m.field_pad_y));
    if (m.field == FARI_FIELD_RULE) {
        L.text_inner = (fari_rect){m.pad_x, text_y + m.field_pad_y, inner_w, inner_h};
    } else {
        L.text_inner = (fari_rect){m.pad_x + m.field_pad_x, text_y + m.field_pad_y,
                                   fmaxf(16.0f, inner_w - 2.0f * m.field_pad_x), inner_h};
    }

    if (steer_h > 0.0f) {
        float gap_now = tl.gap * fminf(1.0f, steer_h / (tl.first_h + tl.gap));
        float box_h = steer_h - gap_now;
        layout_steer_line(&tl, skin, &m, s, (fari_rect){m.pad_x, chips_y - steer_h, inner_w, box_h},
                          steer_rest_h - tl.gap, steer, &L);
    }

    float prep_w = fminf(prep_chip_width(skin, s), inner_w * 0.45f);
    float route_w = fmaxf(60.0f, inner_w - prep_w - gap);
    L.route_picker = (fari_rect){m.pad_x, chips_y, route_w, m.chip_h};
    L.prep_toggle = (fari_rect){m.pad_x + route_w + gap, chips_y, prep_w, m.chip_h};
    if ((fari_switch_style)m.toggle == FARI_SWITCH_IOS) {
        float sw_w = fminf(prep_w * 0.55f, 46.0f * s + 12.0f * s);
        L.prep_switch = (fari_rect){L.prep_toggle.x + prep_w - sw_w, chips_y, sw_w, m.chip_h};
        L.prep_label = (fari_rect){L.prep_toggle.x, chips_y, fmaxf(12.0f, prep_w - sw_w), m.chip_h};
    } else {
        float sw_glyph = ((fari_switch_style)m.toggle == FARI_SWITCH_BOX) ? 10.0f * s : 24.0f * s;
        float sw_w = fminf(prep_w * 0.48f, m.chip_pad_x + sw_glyph + 4.0f * s);
        L.prep_switch = (fari_rect){L.prep_toggle.x, chips_y, sw_w, m.chip_h};
        L.prep_label = (fari_rect){L.prep_toggle.x + sw_w, chips_y, fmaxf(12.0f, prep_w - sw_w), m.chip_h};
    }

    float speak_w = (inner_w - gap) * FARI_SPEAK_SHARE;
    L.btn_speak = (fari_rect){m.pad_x, btn_y, speak_w, m.btn_h};
    L.btn_region = (fari_rect){m.pad_x + speak_w + gap, btn_y, fmaxf(24.0f, inner_w - speak_w - gap), m.btn_h};

    if (L.recent_visible) {
        recent_metrics rm = recent_metrics_for(skin, s);
        float ry0 = btn_y + m.btn_h + rm.top_gap;
        if (L.recent_expanded && L.recent_shown > 0U) {
            float box_h = recent_expanded_box_h(&rm, L.recent_shown);
            L.recent_box = (fari_rect){m.pad_x, ry0, inner_w, box_h};
            float rx = L.recent_box.x + rm.box_pad_x;
            float rw = fmaxf(40.0f, inner_w - 2.0f * rm.box_pad_x);
            L.recent_toggle = (fari_rect){rx, L.recent_box.y + rm.box_pad_top, rw, rm.hdr_h};
            for (size_t i = 0U; i < L.recent_shown; ++i) {
                float y = L.recent_toggle.y + rm.hdr_h + (float)i * (rm.row_h + rm.row_gap);
                L.recent_rows[i] = (fari_rect){rx, y, rw, rm.row_h};
            }
        } else {
            L.recent_box = (fari_rect){m.pad_x, ry0, inner_w, rm.collapsed_h};
            L.recent_toggle = L.recent_box;
        }
    }
    return L;
}

static fari_rect rect_lerp(fari_rect a, fari_rect b, float t) {
    return (fari_rect){
        .x = a.x + (b.x - a.x) * t,
        .y = a.y + (b.y - a.y) * t,
        .w = a.w + (b.w - a.w) * t,
        .h = a.h + (b.h - a.h) * t,
    };
}

fari_compose_layout fari_layout_compose_recent_morph(const fari_skin *skin, float s, float width, float height,
                                                     bool has_audio, size_t recent_count, float from_h,
                                                     bool from_expanded, float to_h, bool to_expanded,
                                                     float expanded_h, float progress, fari_rect *out_recent_clip,
                                                     bool *out_draw_expanded) {
    return fari_layout_compose_steer_morph(skin, s, width, height, has_audio, recent_count, from_h, from_expanded,
                                           to_h, to_expanded, expanded_h, progress, out_recent_clip,
                                           out_draw_expanded, (fari_steer_slot){0});
}

fari_compose_layout fari_layout_compose_steer_morph(const fari_skin *skin, float s, float width, float height,
                                                    bool has_audio, size_t recent_count, float from_h,
                                                    bool from_expanded, float to_h, bool to_expanded,
                                                    float expanded_h, float progress, fari_rect *out_recent_clip,
                                                    bool *out_draw_expanded, fari_steer_slot steer) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    float t = f_clamp(progress, 0.0f, 1.0f);

    if (out_recent_clip != NULL) {
        *out_recent_clip = (fari_rect){0};
    }
    if (out_draw_expanded != NULL) {
        *out_draw_expanded = false;
    }

    fari_compose_layout L_from =
        fari_layout_compose_steer(skin, s, width, from_h, has_audio, recent_count, from_expanded, steer);
    fari_compose_layout L_to =
        fari_layout_compose_steer(skin, s, width, to_h, has_audio, recent_count, to_expanded, steer);

    fari_compose_layout L = {0};
    L.header = L_to.header;
    L.title = L_to.title;
    L.btn_back_playback = L_to.btn_back_playback;
    L.btn_customize = L_to.btn_customize;
    L.btn_close = L_to.btn_close;

    L.text_area = rect_lerp(L_from.text_area, L_to.text_area, t);
    L.text_inner = rect_lerp(L_from.text_inner, L_to.text_inner, t);
    L.text_action_lane = rect_lerp(L_from.text_action_lane, L_to.text_action_lane, t);
    L.text_action_hint = rect_lerp(L_from.text_action_hint, L_to.text_action_hint, t);
    L.text_action_pill = rect_lerp(L_from.text_action_pill, L_to.text_action_pill, t);
    L.btn_undo = rect_lerp(L_from.btn_undo, L_to.btn_undo, t);
    L.btn_text_steer = rect_lerp(L_from.btn_text_steer, L_to.btn_text_steer, t);
    L.steer_box = rect_lerp(L_from.steer_box, L_to.steer_box, t);
    L.steer_inner = rect_lerp(L_from.steer_inner, L_to.steer_inner, t);
    L.steer_icon = rect_lerp(L_from.steer_icon, L_to.steer_icon, t);
    L.btn_steer_voice = rect_lerp(L_from.btn_steer_voice, L_to.btn_steer_voice, t);
    for (int i = 0; i < FARI_STEER_VOICES; ++i) {
        L.steer_who[i] = rect_lerp(L_from.steer_who[i], L_to.steer_who[i], t);
    }
    L.steer_accents = rect_lerp(L_from.steer_accents, L_to.steer_accents, t);
    L.steer_note = rect_lerp(L_from.steer_note, L_to.steer_note, t);
    L.btn_steer_clear = rect_lerp(L_from.btn_steer_clear, L_to.btn_steer_clear, t);
    L.btn_text_ghost = rect_lerp(L_from.btn_text_ghost, L_to.btn_text_ghost, t);
    L.btn_text_paste = rect_lerp(L_from.btn_text_paste, L_to.btn_text_paste, t);
    L.btn_text_select_all = rect_lerp(L_from.btn_text_select_all, L_to.btn_text_select_all, t);
    L.btn_text_clear = rect_lerp(L_from.btn_text_clear, L_to.btn_text_clear, t);
    L.route_picker = rect_lerp(L_from.route_picker, L_to.route_picker, t);
    L.prep_toggle = rect_lerp(L_from.prep_toggle, L_to.prep_toggle, t);
    L.prep_switch = rect_lerp(L_from.prep_switch, L_to.prep_switch, t);
    L.prep_label = rect_lerp(L_from.prep_label, L_to.prep_label, t);
    L.btn_speak = rect_lerp(L_from.btn_speak, L_to.btn_speak, t);
    L.btn_region = rect_lerp(L_from.btn_region, L_to.btn_region, t);

    size_t want = (recent_count > (size_t)FARI_MAX_RECENT_READINGS) ? (size_t)FARI_MAX_RECENT_READINGS : recent_count;
    if (want == 0U) {
        return L;
    }

    recent_metrics rm = recent_metrics_for(skin, s);
    float inner_w = fmaxf(40.0f, width - 2.0f * m.pad_x);
    float ry0 = L.btn_speak.y + m.btn_h + rm.top_gap;
    float vis_h = fmaxf(0.0f, height - m.pad_bottom - ry0);

    if (vis_h > rm.collapsed_h + 1.0f) {
        fari_compose_layout L_exp =
            fari_layout_compose_steer(skin, s, width, expanded_h, has_audio, recent_count, true, steer);
        if (L_exp.recent_visible && L_exp.recent_expanded && L_exp.recent_shown > 0U) {
            float dy = ry0 - L_exp.recent_box.y;
            float box_h = fminf(vis_h, L_exp.recent_box.h);
            L.recent_visible = true;
            L.recent_expanded = true;
            L.recent_shown = L_exp.recent_shown;
            L.recent_box = (fari_rect){L_exp.recent_box.x, ry0, L_exp.recent_box.w, box_h};
            L.recent_toggle = L_exp.recent_toggle;
            L.recent_toggle.y += dy;
            for (size_t i = 0U; i < L_exp.recent_shown; ++i) {
                L.recent_rows[i] = L_exp.recent_rows[i];
                L.recent_rows[i].y += dy;
            }
            if (out_recent_clip != NULL) {
                *out_recent_clip = L.recent_box;
            }
            if (out_draw_expanded != NULL) {
                *out_draw_expanded = true;
            }
            return L;
        }
    }

    if (vis_h > 0.0f) {
        float coll_h = fminf(vis_h, rm.collapsed_h);
        L.recent_visible = true;
        L.recent_expanded = false;
        L.recent_shown = 0U;
        L.recent_box = (fari_rect){m.pad_x, ry0, inner_w, coll_h};
        L.recent_toggle = L.recent_box;
    }
    return L;
}

fari_compose_layout fari_layout_compose(const fari_skin *skin, float s, float width, float height, bool has_audio) {
    return fari_layout_compose_recent(skin, s, width, height, has_audio, 0U, false);
}

/* --- Model picker --- */

static bool ascii_icontains(const char *hay, const char *needle, size_t nlen) {
    if (nlen == 0U) {
        return true;
    }
    size_t hlen = strlen(hay);
    for (size_t i = 0U; i + nlen <= hlen; ++i) {
        size_t j = 0U;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) {
            ++j;
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

static bool picker_item_matches(const fari_route_item *it, const char *filter) {
    if (filter == NULL || filter[0] == '\0') {
        return true;
    }
    const char *p = filter;
    while (*p != '\0') {
        while (*p == ' ') {
            ++p;
        }
        const char *e = p;
        while (*e != '\0' && *e != ' ') {
            ++e;
        }
        size_t n = (size_t)(e - p);
        if (n > 0U && !ascii_icontains(it->name, p, n) && !ascii_icontains(it->route, p, n) &&
            !ascii_icontains(it->id, p, n) && !ascii_icontains(it->group, p, n) &&
            !ascii_icontains(it->subtitle, p, n) && !ascii_icontains(it->tier, p, n)) {
            return false;
        }
        p = e;
    }
    return true;
}

void fari_picker_build(const fari_route_catalog *cat, const char *filter, const fari_skin *skin, float s,
                       fari_picker_model *out) {
    if (out == NULL) {
        return;
    }
    *out = (fari_picker_model){0};
    if (cat == NULL) {
        return;
    }
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    /* Groups in order of first appearance; the snapshot already orders items by group. */
    size_t group_first[FARI_MAX_PICKER_GROUPS];
    size_t group_count = 0U;
    for (size_t i = 0U; i < cat->count; ++i) {
        bool seen = false;
        for (size_t g = 0U; g < group_count; ++g) {
            if (strcmp(cat->items[group_first[g]].group, cat->items[i].group) == 0) {
                seen = true;
                break;
            }
        }
        if (!seen && group_count < (size_t)FARI_MAX_PICKER_GROUPS) {
            group_first[group_count++] = i;
        }
    }
    float y = 0.0f;
    bool first_group = true;
    for (size_t g = 0U; g < group_count; ++g) {
        const char *gname = cat->items[group_first[g]].group;
        size_t header_at = out->count;
        bool header_added = false;
        for (size_t i = 0U; i < cat->count && out->count < (size_t)FARI_MAX_PICKER_ENTRIES; ++i) {
            const fari_route_item *it = &cat->items[i];
            if (strcmp(it->group, gname) != 0 || !picker_item_matches(it, filter)) {
                continue;
            }
            if (!header_added) {
                float gh = m.group_h + ((!first_group && m.group_rules) ? m.group_gap : 0.0f);
                out->entries[out->count++] = (fari_picker_entry){
                    .kind = FARI_PICKER_GROUP,
                    .first = first_group ? 1U : 0U,
                    .index = (uint16_t)group_first[g],
                    .y = y,
                    .h = gh,
                };
                y += gh;
                header_added = true;
                first_group = false;
                (void)header_at;
                if (out->count >= (size_t)FARI_MAX_PICKER_ENTRIES) {
                    break;
                }
            }
            out->entries[out->count++] = (fari_picker_entry){
                .kind = FARI_PICKER_ITEM,
                .index = (uint16_t)i,
                .y = y,
                .h = m.row_h,
            };
            y += m.row_h;
            out->item_count += 1U;
        }
    }
    out->content_h = y;
}

fari_picker_layout fari_layout_picker(const fari_skin *skin, float s, float card_w, float card_h, float content_h,
                                      float room_above, float room_below, fari_rect anchor) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_picker_layout L = {0};
    float chrome = 2.0f * m.menu_pad + m.search_h + m.search_gap;
    float desired = chrome + fmaxf(content_h, m.row_h);
    float min_h = chrome + fminf(desired - chrome, 2.0f * m.row_h);
    float x = 0.0f;
    float w = card_w;
    float y = 0.0f;
    float panel_h = 0.0f;
    room_above -= m.menu_gap;
    room_below -= m.menu_gap;
    if (anchor.w > 0.0f && anchor.h > 0.0f) {
        L.attached = true;
        L.above = (room_above + m.menu_gap >= desired) || (room_above >= room_below);
        float room = (L.above ? room_above : room_below) + m.menu_gap;
        panel_h = fmaxf(fminf(desired, room), fminf(min_h, fmaxf(room, chrome)));
        y = L.above ? anchor.y - panel_h : anchor.y + anchor.h;
        x = anchor.x;
        w = anchor.w;
    } else {
        L.above = (room_above >= desired) || (room_above >= room_below) || (room_above >= min_h && room_below < min_h);
        float room = L.above ? room_above : room_below;
        panel_h = fmaxf(fminf(desired, room), fminf(min_h, fmaxf(room, chrome)));
        y = L.above ? -(m.menu_gap + panel_h) : (card_h + m.menu_gap);
    }
    L.panel = (fari_rect){x, y, w, panel_h};
    L.search = (fari_rect){x + m.menu_pad, y + m.menu_pad, fmaxf(20.0f, w - 2.0f * m.menu_pad), m.search_h};
    float list_y = L.search.y + m.search_h + m.search_gap;
    L.list = (fari_rect){x + m.menu_pad, list_y, L.search.w, fmaxf(0.0f, y + panel_h - m.menu_pad - list_y)};
    return L;
}

int32_t fari_prep_find(const fari_route_catalog *cat, const char *backend) {
    if (cat == NULL || backend == NULL || backend[0] == '\0') {
        return -1;
    }
    for (size_t i = 0U; i < cat->prep_count; ++i) {
        if (strcmp(cat->prep_items[i].backend, backend) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

int32_t fari_picker_entry_at(const fari_picker_model *model, float list_y) {
    if (model == NULL || list_y < 0.0f) {
        return -1;
    }
    for (size_t i = 0U; i < model->count; ++i) {
        const fari_picker_entry *e = &model->entries[i];
        if (list_y >= e->y && list_y < e->y + e->h) {
            return (int32_t)i;
        }
    }
    return -1;
}

/* --- Playback pill --- */

void fari_playback_size(const fari_skin *skin, float s, uint32_t *w, uint32_t *h) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    if (w != NULL) {
        *w = (uint32_t)lroundf(m.pill_w);
    }
    if (h != NULL) {
        *h = (uint32_t)lroundf(m.pill_h);
    }
}

static void split_speed_rects(float s, float right_x, float cy, float h, fari_rect *all, fari_rect *dec, fari_rect *mid,
                              fari_rect *inc) {
    /* Sized so "2.25×" fits cleanly in the middle segment across all five skins, including Console's monospace face. */
    float side = 15.0f * s;
    float mid_w = 44.0f * s;
    float sw = mid_w + 2.0f * side;
    fari_rect r = {right_x - sw, cy - h * 0.5f, sw, h};
    *all = r;
    *dec = (fari_rect){r.x, r.y, side, r.h};
    *mid = (fari_rect){r.x + side, r.y, mid_w, r.h};
    *inc = (fari_rect){r.x + side + mid_w, r.y, side, r.h};
}

void fari_widget_size(const fari_skin *skin, float s, float *w, float *h) {
    skin = skin_or_default(skin);
    fari_player_style style = (fari_player_style)skin->metrics.player;
    bool band = style == FARI_PLAYER_LIQUID || style == FARI_PLAYER_GLASS;
    if (w != NULL) {
        *w = (band ? 58.0f : 44.0f) * s;
    }
    if (h != NULL) {
        *h = (band ? 40.0f : 44.0f) * s;
    }
}

static float time_label_width(const fari_skin *skin, float s) {
    /* Room for "12:34 / 12:34" (13 chars); Console's monospace face runs wider per em. */
    float em = ((fari_player_style)skin->metrics.player == FARI_PLAYER_CONSOLE) ? 0.68f : 0.58f;
    return fmaxf(74.0f * s, skin->type.pill_time.size * s * em * 13.0f);
}

/* One pill for every skin: widget, title over a thin seek bar with the time, split speed control,
 * play/pause and close. Skins differ in how each part is drawn, not where it sits. */
fari_playback_layout fari_layout_playback(const fari_skin *skin, float s, float width, float height) {
    skin = skin_or_default(skin);
    fari_playback_layout L = {0};
    float ww = 0.0f;
    float wh = 0.0f;
    fari_widget_size(skin, s, &ww, &wh);
    const float pad_l = 11.0f * s;
    const float pad_r = 12.0f * s;
    const float d = 32.0f * s;
    L.widget = (fari_rect){pad_l, (height - wh) * 0.5f, ww, wh};
    L.btn_close = (fari_rect){width - pad_r - d, (height - d) * 0.5f, d, d};
    L.btn_play_pause = (fari_rect){L.btn_close.x - 8.0f * s - d, L.btn_close.y, d, d};
    float sh = 30.0f * s;
    split_speed_rects(s, L.btn_play_pause.x - 10.0f * s, height * 0.5f, sh, &L.btn_speed, &L.btn_speed_dec,
                      &L.btn_speed_mid, &L.btn_speed_inc);
    float x0 = L.widget.x + ww + 12.0f * s;
    float x1 = fmaxf(x0 + 40.0f * s, L.btn_speed.x - 12.0f * s);
    L.label = (fari_rect){x0, height * 0.5f - 17.0f * s, x1 - x0, 18.0f * s};
    float tw = time_label_width(skin, s);
    float row_y = height * 0.5f + 3.0f * s;
    L.time_label = (fari_rect){x1 - tw, row_y, tw, 12.0f * s};
    L.progress = (fari_rect){x0, row_y, fmaxf(20.0f * s, L.time_label.x - 8.0f * s - x0), 12.0f * s};
    L.status = L.time_label;
    return L;
}

/* Lines needed for the voices of FACTS in WIDTH: none for a single voice, two at most. */
static int fact_cast_lines(const fari_skin *skin, float s, float width, const fari_reading_facts *facts) {
    if (facts->cast_count < 2U) {
        return 0;
    }
    size_t chars = 0U;
    for (size_t i = 0U; i < facts->cast_count; ++i) {
        const fari_fact_voice *v = &facts->cast[i];
        chars += strlen(v->speaker) + strlen(v->voice) + 3U;
        chars += (v->accent[0] != '\0') ? strlen(v->accent) + 3U : 0U;
    }
    return (text_w(skin->type.group_note, s, chars) <= width) ? 1 : 2;
}

fari_nowplaying_layout fari_layout_nowplaying(const fari_skin *skin, float s, float width, float height, bool badge) {
    return fari_layout_nowplaying_facts(skin, s, width, height, badge, NULL);
}

fari_nowplaying_layout fari_layout_nowplaying_facts(const fari_skin *skin, float s, float width, float height,
                                                    bool badge, const fari_reading_facts *facts) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_nowplaying_layout L = {0};
    float ww = 0.0f;
    float wh = 0.0f;
    fari_widget_size(skin, s, &ww, &wh);
    const float pad_l = 11.0f * s;
    const float pad_r = 12.0f * s;
    const float pad = 18.0f * s;
    const float d = 32.0f * s;
    /* Align play/pause and close to the exact same top-right position as the compact pill. */
    const float pill_h = m.pill_h;
    const float btn_y = (pill_h - d) * 0.5f;
    const float hcy = btn_y + d * 0.5f;
    L.widget = (fari_rect){pad_l, hcy - wh * 0.5f, ww, wh};
    L.btn_close = (fari_rect){width - pad_r - d, btn_y, d, d};
    L.btn_play_pause = (fari_rect){L.btn_close.x - 8.0f * s - d, btn_y, d, d};
    float nw = fmaxf(52.0f * s, text_w(skin->type.hbtn, s, 4U) + 2.0f * m.hbtn_pad_x + 10.0f * s);
    L.btn_new = (fari_rect){L.btn_play_pause.x - 10.0f * s - nw, btn_y, nw, d};
    float tx = L.widget.x + ww + 12.0f * s;
    float tw = fmaxf(40.0f * s, L.btn_new.x - 12.0f * s - tx);
    L.title = (fari_rect){tx, hcy - 20.0f * s, tw, 20.0f * s};
    L.subtitle = (fari_rect){tx, hcy + 1.0f * s, tw, 16.0f * s};
    float foot_h = 32.0f * s;
    float foot_y = height - 16.0f * s - foot_h;
    float sh = 30.0f * s;
    float speed_right = width - pad;
    if (badge) {
        L.btn_forget = (fari_rect){width - pad - sh, foot_y + (foot_h - sh) * 0.5f, sh, sh};
        speed_right = L.btn_forget.x - 8.0f * s;
    }
    split_speed_rects(s, speed_right, foot_y + foot_h * 0.5f, sh, &L.btn_speed, &L.btn_speed_dec,
                      &L.btn_speed_mid, &L.btn_speed_inc);
    float tlw = time_label_width(skin, s);
    L.time_label = (fari_rect){L.btn_speed.x - 12.0f * s - tlw, foot_y + (foot_h - 14.0f * s) * 0.5f, tlw, 14.0f * s};
    L.progress = (fari_rect){pad, L.time_label.y, fmaxf(20.0f * s, L.time_label.x - 8.0f * s - pad), 14.0f * s};
    float body_y = fmaxf(pill_h + 6.0f * s, L.widget.y + L.widget.h + 12.0f * s);
    if (facts != NULL) {
        float y = body_y;
        float avail_w = width - 2.0f * pad;
        float line = 16.0f * s;
        /* The spoken text keeps three lines before the voices take any. */
        float body_min = 3.0f * skin->type.pill_reading.size * s * 1.75f;
        bool drawn = false;
        for (size_t i = 0U; i < facts->cast_count; ++i) {
            drawn = drawn || facts->cast[i].drawn;
        }
        float who_h = (drawn || fari_reading_language(facts->language) != NULL) ? 26.0f * s : 0.0f;
        if (facts->altered) {
            /* A summary too long for the room beside its mark continues on a second line. */
            float beside = avail_w - text_w(skin->type.group_note, s, 7U) - 26.0f * s;
            bool wraps = text_w(skin->type.group_note, s, strlen(facts->change_summary)) > beside;
            /* The names of the speakers come before the rest of a long summary. */
            float below = y + 22.0f * s + line + 6.0f * s + (float)fact_cast_lines(skin, s, avail_w, facts) * line;
            wraps = wraps && (facts->cast_count < 2U || foot_y - 12.0f * s - (below + who_h + 9.0f * s) >= body_min);
            L.altered = (fari_rect){pad, y, avail_w, wraps ? 22.0f * s + line : 22.0f * s};
            y += L.altered.h + 6.0f * s;
        }
        int lines = fact_cast_lines(skin, s, avail_w, facts);
        /* Several speakers are named before one of them is described. */
        float named = (facts->cast_count > 1U) ? line : 0.0f;
        who_h = (foot_y - 12.0f * s - (y + named + who_h + 6.0f * s) < body_min) ? 0.0f : who_h;
        body_min += who_h;
        while (lines > 0 && foot_y - 12.0f * s - (y + (float)lines * line + 6.0f * s) < body_min) {
            --lines;
        }
        if (lines > 0) {
            L.cast = (fari_rect){pad, y, avail_w, (float)lines * line};
            L.cast_lines = lines;
            y += L.cast.h;
        }
        if (who_h > 0.0f) {
            y += (y > body_y) ? 3.0f * s : 0.0f;
            L.who = (fari_rect){pad, y, avail_w, who_h};
            y += who_h;
        }
        if (who_h > 0.0f && drawn) {
            y = L.who.y;
            /* The marks stand smaller than their buttons, so the last one lines up with the margin. */
            L.btn_avoid = (fari_rect){pad + avail_w - who_h + 6.0f * s, y, who_h, who_h};
            L.btn_keep = (fari_rect){L.btn_avoid.x - 1.0f * s - who_h, y, who_h, who_h};
            float undo_w = text_w(skin->type.pill_small, s, 4U) + 22.0f * s;
            L.btn_undo = (fari_rect){pad + avail_w - undo_w, y + 1.0f * s, undo_w, who_h - 2.0f * s};
            y += who_h;
        }
        body_y = (y > body_y) ? y + 6.0f * s : body_y;
    }
    L.body = (fari_rect){pad, body_y, width - 2.0f * pad, fmaxf(20.0f * s, foot_y - 12.0f * s - body_y)};
    return L;
}

/* A control labelled "Scroll" on a card. */
static float scroll_button_width(const fari_skin *skin, float s) {
    return fmaxf(60.0f * s, text_w(skin->type.pill_small, s, 6U) + 22.0f * s);
}

bool fari_job_error_shows_privacy(fari_job_state state, const char *error_class) {
    if (state == FARI_JOB_REFUSED) {
        return true;
    }
    if (error_class == NULL || error_class[0] == '\0') {
        return false;
    }
    return (strcmp(error_class, "PolicyError") == 0 || strcmp(error_class, "AuthenticationError") == 0 ||
            strcmp(error_class, "MissingCredentialError") == 0);
}

bool fari_job_error_is_cost_limit(fari_job_state state, const char *error_class) {
    return (state == FARI_JOB_REFUSED && error_class != NULL && strcmp(error_class, "CostLimitError") == 0);
}

bool fari_job_error_is_cost_bypassable(fari_job_state state, const char *error_class, bool has_cost_details,
                                       double required_ceiling_usd) {
    return fari_job_error_is_cost_limit(state, error_class) && has_cost_details && required_ceiling_usd > 0.0 &&
           isfinite(required_ceiling_usd);
}

double fari_cost_bypass_ceiling(double required_ceiling_usd) {
    if (!(required_ceiling_usd > 0.0) || !isfinite(required_ceiling_usd)) {
        return 0.0;
    }
    double rounded_up = ceil(required_ceiling_usd * 100.0) / 100.0 + 0.01;
    return floor(rounded_up * 100.0 + 0.5) / 100.0;
}

static void format_usd_amount(double v, bool is_limit, char *buf, size_t cap) {
    if (!(v > 0.0) || !isfinite(v)) {
        (void)snprintf(buf, cap, "$0.00");
        return;
    }
    if (is_limit && v < 0.01) {
        (void)snprintf(buf, cap, "$%.4f", v);
        return;
    }
    if (!is_limit && v < 0.005) {
        (void)snprintf(buf, cap, "<$0.01");
        return;
    }
    (void)snprintf(buf, cap, "$%.2f", v);
}

void fari_job_error_format_header(fari_job_state state, const char *error_class, bool lowercase, char *out,
                                  size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    bool is_refused = (state == FARI_JOB_REFUSED);
    if (is_refused && error_class != NULL && strcmp(error_class, "CostLimitError") == 0) {
        (void)snprintf(out, cap, "%s", lowercase ? "cost limit reached" : "Cost limit reached");
        return;
    }
    if (is_refused && error_class != NULL && strcmp(error_class, "PrepayExhaustedError") == 0) {
        (void)snprintf(out, cap, "%s", lowercase ? "balance exhausted" : "Balance exhausted");
        return;
    }
    const char *kind_label = is_refused ? "Refused" : "Failed";
    if (error_class != NULL && error_class[0] != '\0') {
        (void)snprintf(out, cap, "%s: %s", kind_label, error_class);
    } else {
        (void)snprintf(out, cap, "%s", kind_label);
    }
}

void fari_job_error_format_body(fari_job_state state, const char *error_class, const fari_cost_refusal_info *cost,
                                const char *route_label, const char *fallback_msg, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (fari_job_error_is_cost_bypassable(state, error_class, cost != NULL && cost->has_details,
                                          cost != NULL ? cost->required_ceiling_usd : 0.0)) {
        double total = (cost->estimated_total_usd > 0.0 && isfinite(cost->estimated_total_usd))
                           ? cost->estimated_total_usd
                           : (cost->estimated_synth_usd + cost->estimated_prep_usd);
        char tot_s[24];
        char synth_s[24];
        char prep_s[24];
        char retry_s[24];
        char lim_s[24];
        format_usd_amount(total, false, tot_s, sizeof tot_s);
        format_usd_amount(cost->estimated_synth_usd, false, synth_s, sizeof synth_s);
        format_usd_amount(cost->estimated_prep_usd, false, prep_s, sizeof prep_s);
        format_usd_amount(cost->required_ceiling_usd, false, retry_s, sizeof retry_s);
        format_usd_amount(cost->max_cost_usd, true, lim_s, sizeof lim_s);
        if (cost->estimated_prep_usd > 0.0 && cost->estimated_synth_usd > 0.0) {
            (void)snprintf(out, cap, "Est. %s (TTS %s, prep %s; %s w/ retry) exceeds %s limit.",
                           tot_s, synth_s, prep_s, retry_s, lim_s);
        } else if (cost->estimated_prep_usd > 0.0) {
            (void)snprintf(out, cap, "Est. %s (prep; %s w/ retry) exceeds %s limit.", tot_s, retry_s, lim_s);
        } else if (route_label != NULL && route_label[0] != '\0') {
            (void)snprintf(out, cap, "Est. %s (%s w/ retry) exceeds %s limit for %s.",
                           tot_s, retry_s, lim_s, route_label);
        } else {
            (void)snprintf(out, cap, "Est. %s (%s w/ retry) exceeds %s limit.", tot_s, retry_s, lim_s);
        }
        return;
    }
    (void)snprintf(out, cap, "%s",
                   (fallback_msg != NULL && fallback_msg[0] != '\0') ? fallback_msg : "Job failed");
}

uint32_t fari_job_error_height(const fari_skin *skin, float s, int wrapped_lines) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    if (wrapped_lines < 1) {
        wrapped_lines = 1;
    } else if (wrapped_lines > 3) {
        wrapped_lines = 3;
    }
    bool capsule = (m.pill_radius < 0.0f);
    float py = capsule ? fmaxf(m.pill_pad_y, 12.0f * s) : m.pill_pad_y;
    float bh = fmaxf(24.0f * s, m.pbtn_h);
    float header_h = fmaxf(17.0f * s, skin->type.pill_label.size * 1.25f * s);
    float line_h = fmaxf(16.0f * s, skin->type.row_sub.size * 1.32f * s);
    float gap_above_btns = capsule ? 10.0f * s : 8.0f * s;
    float need = py + header_h + 3.0f * s + (float)wrapped_lines * line_h + gap_above_btns + bh + py;
    float floor_h = (76.0f + (float)wrapped_lines * 20.0f) * s;
    return (uint32_t)ceilf(fmaxf(need, floor_h));
}

fari_job_layout fari_layout_job_status_full(const fari_skin *skin, float s, float width, float height,
                                            fari_job_state state, const char *error_class, bool cost_bypassable) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_job_layout L = {0};
    bool show_retry = (state == FARI_JOB_REFUSED || state == FARI_JOB_FAILED);
    bool is_cost_limit = fari_job_error_is_cost_limit(state, error_class);
    bool show_bypass = is_cost_limit && cost_bypassable;
    bool capsule = (m.pill_radius < 0.0f);
    const float px = m.pill_pad_x + (capsule ? 8.0f * s : 0.0f);
    const float py = (show_retry && capsule) ? fmaxf(m.pill_pad_y, 12.0f * s) : m.pill_pad_y;
    const float gap = 6.0f * s;
    const float inner_w = fmaxf(60.0f, width - 2.0f * px);
    const float bh = fminf(m.pbtn_h < 24.0f * s ? 24.0f * s : m.pbtn_h, fmaxf(18.0f, height - 2.0f * py));
    float close_w = bh;
    float action_w = (state == FARI_JOB_CAPTURING)
                         ? fmaxf(68.0f * s, text_w(skin->type.pill_small, s, 6U) + 28.0f * s)
                         : fmaxf(52.0f * s, text_w(skin->type.pill_small, s, 4U) + 24.0f * s);

    if (!show_retry) {
        /* Place the idle widget and close button at the exact playback pill coordinates. */
        float ww = 0.0f;
        float wh = 0.0f;
        fari_widget_size(skin, s, &ww, &wh);
        const float pad_l = 11.0f * s;
        const float pad_r = 12.0f * s;
        const float d = 32.0f * s;
        L.status_bar = (fari_rect){pad_l, (height - wh) * 0.5f, ww, wh};
        L.btn_close = (fari_rect){width - pad_r - d, (height - d) * 0.5f, d, d};
        L.btn_back = (fari_rect){L.btn_close.x - 8.0f * s - action_w, (height - d) * 0.5f, action_w, d};
        float tx = L.status_bar.x + ww + 12.0f * s;
        float tw = fmaxf(40.0f * s, L.btn_back.x - 10.0f * s - tx);
        L.message_area = (fari_rect){tx, height * 0.5f - 17.0f * s, tw, 18.0f * s};
        L.elapsed_label = (fari_rect){tx, height * 0.5f + 2.0f * s, tw, 16.0f * s};
        return L;
    }

    float lower_y = height - py - bh;
    L.message_area = (fari_rect){px, py, inner_w, fmaxf(16.0f, lower_y - py - 6.0f * s)};
    float retry_w = show_bypass ? fmaxf(98.0f * s, text_w(skin->type.pill_small, s, 12U) + 28.0f * s)
                                : fmaxf(56.0f * s, text_w(skin->type.pill_small, s, 5U) + 30.0f * s);
    L.btn_retry = (fari_rect){px, lower_y, retry_w, bh};
    L.btn_back = (fari_rect){px + retry_w + gap, lower_y, action_w, bh};
    L.btn_close = (fari_rect){width - px - close_w, lower_y, close_w, bh};
    L.show_bypass_cost = show_bypass;
    L.show_limit_label = is_cost_limit;
    L.show_privacy = fari_job_error_shows_privacy(state, error_class);
    if (L.show_privacy) {
        size_t label_chars = is_cost_limit ? 5U : 7U;
        float min_pw = is_cost_limit ? 54.0f * s : 62.0f * s;
        float privacy_w = fmaxf(min_pw, text_w(skin->type.pill_small, s, label_chars) + 26.0f * s);
        float max_pw = fmaxf(40.0f * s, L.btn_close.x - gap - (L.btn_back.x + L.btn_back.w + gap));
        L.btn_privacy = (fari_rect){L.btn_back.x + L.btn_back.w + gap, lower_y, fminf(privacy_w, max_pw), bh};
    }
    return L;
}

fari_job_layout fari_layout_job_status_ex(const fari_skin *skin, float s, float width, float height,
                                          fari_job_state state, const char *error_class) {
    return fari_layout_job_status_full(skin, s, width, height, state, error_class, false);
}

fari_job_layout fari_layout_job_status_for(const fari_skin *skin, float s, float width, float height,
                                           fari_job_state state) {
    return fari_layout_job_status_ex(skin, s, width, height, state, NULL);
}

fari_job_layout fari_layout_job_status(const fari_skin *skin, float s, float width, float height, bool show_retry) {
    return fari_layout_job_status_ex(skin, s, width, height, show_retry ? FARI_JOB_FAILED : FARI_JOB_LOADING, NULL);
}

fari_job_layout fari_layout_job_offer(const fari_skin *skin, float s, float width, float height,
                                      fari_job_state state, bool scroll) {
    skin = skin_or_default(skin);
    fari_job_layout L = fari_layout_job_status_for(skin, s, width, height, state);
    if (scroll && state == FARI_JOB_LOADING) {
        float w = scroll_button_width(skin, s);
        L.btn_scroll = (fari_rect){L.btn_back.x - 6.0f * s - w, L.btn_back.y, w, L.btn_back.h};
        float text_right = L.btn_scroll.x - 10.0f * s;
        L.message_area.w = fmaxf(40.0f * s, text_right - L.message_area.x);
        L.elapsed_label.w = L.message_area.w;
    }
    return L;
}

fari_nowplaying_layout fari_layout_nowplaying_offer(const fari_skin *skin, float s, float width, float height,
                                                    bool badge, const fari_reading_facts *facts, bool scroll) {
    skin = skin_or_default(skin);
    fari_nowplaying_layout L = fari_layout_nowplaying_facts(skin, s, width, height, badge, facts);
    if (scroll) {
        float w = scroll_button_width(skin, s);
        L.btn_scroll = (fari_rect){L.btn_new.x - 6.0f * s - w, L.btn_new.y, w, L.btn_new.h};
        L.title.w = fmaxf(40.0f * s, L.btn_scroll.x - 12.0f * s - L.title.x);
        L.subtitle.w = L.title.w;
    }
    return L;
}

void fari_nowplaying_add_picture(fari_nowplaying_layout *L, float s) {
    float h = L->btn_speed.h;
    float w = h + 8.0f * s;
    L->btn_picture = (fari_rect){L->btn_speed.x + L->btn_speed.w - h, L->btn_speed.y, h, h};
    L->btn_speed.x -= w;
    L->btn_speed_dec.x -= w;
    L->btn_speed_mid.x -= w;
    L->btn_speed_inc.x -= w;
    L->time_label.x -= w;
    L->progress.w = fmaxf(20.0f * s, L->progress.w - w);
}

static int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

fari_capture_dodge_result fari_dodge_capture_region(fari_geom cur, int32_t out_x, int32_t out_y, uint32_t out_w,
                                                    uint32_t out_h, int32_t rx, int32_t ry, uint32_t rw, uint32_t rh,
                                                    int32_t pad) {
    fari_capture_dodge_result res = {.geom = cur};
    if (rw == 0U || rh == 0U) {
        return res;
    }
    resolve_output_dims(&out_w, &out_h);
    int64_t p = (pad > 0) ? (int64_t)pad : 0;
    int64_t cap_x0 = (int64_t)rx - (int64_t)out_x - p;
    int64_t cap_y0 = (int64_t)ry - (int64_t)out_y - p;
    int64_t cap_x1 = (int64_t)rx - (int64_t)out_x + (int64_t)rw + p;
    int64_t cap_y1 = (int64_t)ry - (int64_t)out_y + (int64_t)rh + p;

    int64_t cur_x0 = (int64_t)cur.margin_left;
    int64_t cur_y0 = (int64_t)cur.margin_top;
    int64_t cw = (int64_t)cur.width;
    int64_t ch = (int64_t)cur.height;
    int64_t cur_x1 = cur_x0 + cw;
    int64_t cur_y1 = cur_y0 + ch;

    if (cur_x1 <= cap_x0 || cap_x1 <= cur_x0 || cur_y1 <= cap_y0 || cap_y1 <= cur_y0) {
        return res;
    }

    res.overlaps = true;
    int64_t margin = (int64_t)FARI_VIEWPORT_MARGIN;
    int64_t min_x = margin;
    int64_t max_x = (int64_t)out_w - margin - cw;
    int64_t min_y = margin;
    int64_t max_y = (int64_t)out_h - margin - ch;
    if (max_x < min_x || max_y < min_y) {
        res.hide_needed = true;
        return res;
    }

    const int64_t cand_x[4] = {
        clamp_i64(cur_x0, min_x, max_x),
        clamp_i64(cur_x0, min_x, max_x),
        cap_x1,
        cap_x0 - cw,
    };
    const int64_t cand_y[4] = {
        cap_y0 - ch,
        cap_y1,
        clamp_i64(cur_y0, min_y, max_y),
        clamp_i64(cur_y0, min_y, max_y),
    };

    bool found = false;
    int64_t best_x = cur_x0;
    int64_t best_y = cur_y0;
    int64_t best_d2 = 0;
    for (int i = 0; i < 4; ++i) {
        int64_t cx = cand_x[i];
        int64_t cy = cand_y[i];
        if (cx < min_x || cx > max_x || cy < min_y || cy > max_y) {
            continue;
        }
        int64_t cx1 = cx + cw;
        int64_t cy1 = cy + ch;
        if (!(cx1 <= cap_x0 || cap_x1 <= cx || cy1 <= cap_y0 || cap_y1 <= cy)) {
            continue;
        }
        int64_t dx = cx - cur_x0;
        int64_t dy = cy - cur_y0;
        int64_t d2 = dx * dx + dy * dy;
        if (!found || d2 < best_d2) {
            found = true;
            best_x = cx;
            best_y = cy;
            best_d2 = d2;
        }
    }
    if (!found) {
        res.hide_needed = true;
        return res;
    }
    res.moved = true;
    res.geom.margin_left = (int32_t)best_x;
    res.geom.margin_top = (int32_t)best_y;
    return res;
}

static bool areas_meet(fari_area a, fari_area b) {
    return (int64_t)a.x < (int64_t)b.x + b.w && (int64_t)b.x < (int64_t)a.x + a.w &&
           (int64_t)a.y < (int64_t)b.y + b.h && (int64_t)b.y < (int64_t)a.y + a.h;
}

static bool place_beside_on(fari_area out, fari_area region, fari_area card, int32_t w, int32_t h, int32_t gap,
                            fari_area *place) {
    int64_t min_x = (int64_t)out.x + gap;
    int64_t min_y = (int64_t)out.y + gap;
    int64_t max_x = (int64_t)out.x + out.w - gap - w;
    int64_t max_y = (int64_t)out.y + out.h - gap - h;
    if (max_x < min_x || max_y < min_y) {
        return false;
    }
    int64_t right = (int64_t)region.x + region.w;
    int64_t bottom = (int64_t)region.y + region.h;
    int64_t along_x = clamp_i64(right - w, min_x, max_x);
    int64_t along_y = clamp_i64(bottom - h, min_y, max_y);
    int64_t start_x = clamp_i64(region.x, min_x, max_x);
    const int64_t at[][2] = {
        {along_x, bottom + gap},
        {along_x, (int64_t)region.y - gap - h},
        {right + gap, along_y},
        {(int64_t)region.x - gap - w, along_y},
        /* The card may hold the places above. */
        {start_x, bottom + gap},
        {start_x, (int64_t)region.y - gap - h},
    };
    for (size_t i = 0U; i < sizeof at / sizeof at[0]; ++i) {
        if (at[i][0] < min_x || at[i][0] > max_x || at[i][1] < min_y || at[i][1] > max_y) {
            continue;
        }
        fari_area a = {(int32_t)at[i][0], (int32_t)at[i][1], w, h};
        if (!areas_meet(a, region) && !areas_meet(a, card)) {
            *place = a;
            return true;
        }
    }
    return false;
}

int32_t fari_place_beside_region(const fari_area *outputs, size_t count, fari_area region, fari_area card, int32_t w,
                                 int32_t h, int32_t gap, fari_area *place) {
    if (outputs == NULL || place == NULL || region.w <= 0 || region.h <= 0 || w <= 0 || h <= 0) {
        return -1;
    }
    /* The output under the corner where a drag usually ends comes first. */
    int64_t cx = (int64_t)region.x + region.w - 1;
    int64_t cy = (int64_t)region.y + region.h - 1;
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0U; i < count; ++i) {
            fari_area o = outputs[i];
            bool corner = cx >= o.x && cx < (int64_t)o.x + o.w && cy >= o.y && cy < (int64_t)o.y + o.h;
            if (corner == (pass == 0) && areas_meet(o, region) && place_beside_on(o, region, card, w, h, gap, place)) {
                return (int32_t)i;
            }
        }
    }
    return -1;
}

void fari_scroll_float_size(const fari_skin *skin, float s, float *w, float *h) {
    skin = skin_or_default(skin);
    *h = 36.0f * s;
    *w = ceilf(fmaxf(88.0f * s, text_w(skin->type.button, s, 6U) + 48.0f * s));
}

fari_customize_layout fari_layout_customize(const fari_skin *skin, float s, float width, float height, bool has_back) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_customize_layout L = {0};
    const float inner_w = fmaxf(60.0f, width - 2.0f * m.pad_x);
    const float gap = 6.0f * s;
    L.header = (fari_rect){m.pad_x, m.pad_top, inner_w, m.header_h};
    if (m.header == FARI_HEADER_SHEET) {
        float d = m.header_h;
        if (has_back) {
            L.btn_back = (fari_rect){m.pad_x, m.pad_top, d, d};
            L.btn_close = (fari_rect){width - m.pad_x - d, m.pad_top, d, d};
        } else {
            L.btn_close = (fari_rect){width - m.pad_x - d, m.pad_top, d, d};
        }
        L.title = (fari_rect){m.pad_x + d + gap, m.pad_top, fmaxf(10.0f, inner_w - 2.0f * (d + gap)), d};
    } else {
        bool prompt = (m.header == FARI_HEADER_PROMPT);
        float close_w = prompt ? 22.0f * s : m.header_h;
        L.btn_close = (fari_rect){width - m.pad_x - close_w, m.pad_top, close_w, m.header_h};
        float right = L.btn_close.x;
        if (has_back) {
            float back_w = text_w(skin->type.hbtn, s, 4U) + 2.0f * m.hbtn_pad_x;
            L.btn_back = (fari_rect){L.btn_close.x - gap - back_w, m.pad_top, back_w, m.header_h};
            right = L.btn_back.x;
        }
        L.title = (fari_rect){m.pad_x, m.pad_top, fmaxf(20.0f, right - m.pad_x - gap), m.header_h};
    }

    float body_top = m.pad_top + m.header_h + m.header_gap;
    float reset_h = fminf(m.btn_h, 34.0f * s);
    float tile_h = 50.0f * s;
    float seg_h = fminf(m.chip_h, 34.0f * s);
    float sw = 22.0f * s;
    float slider_h = 22.0f * s;
    float fixed = tile_h + seg_h + sw + 3.0f * slider_h + reset_h;
    float avail = height - m.pad_bottom - body_top;
    float step_gap = fmaxf(4.0f * s, (avail - fixed) / 6.0f);
    float y = body_top;

    float tgap = 6.0f * s;
    float tile_w = (inner_w - (float)(FARI_SKIN_COUNT - 1) * tgap) / (float)FARI_SKIN_COUNT;
    for (uint32_t i = 0U; i < (uint32_t)FARI_SKIN_COUNT; ++i) {
        L.skins[i] = (fari_rect){m.pad_x + (float)i * (tile_w + tgap), y, tile_w, tile_h};
    }
    y += tile_h + step_gap;

    float p_w = (inner_w - 2.0f * gap) / (float)FARI_THEME_MODE_COUNT;
    for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
        L.theme_modes[i] = (fari_rect){m.pad_x + (float)i * (p_w + gap), y, p_w, seg_h};
    }
    y += seg_h + step_gap;

    float label_w = 72.0f * s;
    L.label_x = m.pad_x;
    float sw_x = m.pad_x + label_w;
    float sw_gap = 8.0f * s;
    for (uint32_t i = 0U; i <= (uint32_t)FARI_ACCENT_COUNT; ++i) {
        L.accents[i] = (fari_rect){sw_x + (float)i * (sw + sw_gap), y, sw, sw};
    }
    y += sw + step_gap;

    float val_w = 50.0f * s;
    float track_w = fmaxf(60.0f, inner_w - label_w - val_w);
    L.slider_opacity = (fari_rect){sw_x, y, track_w, slider_h};
    y += slider_h + step_gap;
    L.slider_scale = (fari_rect){sw_x, y, track_w, slider_h};
    y += slider_h + step_gap;
    L.slider_radius = (fari_rect){sw_x, y, track_w, slider_h};
    L.btn_reset_defaults = (fari_rect){m.pad_x, height - m.pad_bottom - reset_h, inner_w, reset_h};
    return L;
}

/* --- Settings view layouts --- */

static bool settings_uses_sheet_header(const fari_skin *skin) {
    return skin->metrics.header == FARI_HEADER_SHEET || skin->metrics.player == FARI_PLAYER_GLASS;
}

/* Left edge of the reset mark on a switch row, matching draw_settings_switch_row: sheet rows
 * are inset panels with 12 px padding, and an iOS switch sits at the right end before the mark. */
static float settings_switch_reset_x(const fari_skin *skin, fari_skin_metrics m, fari_rect row, float rsz, float s) {
    float right = row.x + row.w - (settings_uses_sheet_header(skin) ? 12.0f * s : 0.0f);
    if ((fari_switch_style)m.toggle == FARI_SWITCH_IOS) {
        right -= 46.0f * s + 8.0f * s;
    }
    return right - rsz;
}

fari_sink_layout fari_layout_sinks(fari_rect body, float scale, size_t count, float scroll) {
    float header = 52.0f * scale;
    fari_sink_layout layout = {
        .list = {body.x, body.y + header, body.w, fmaxf(0.0f, body.h - header)},
        .row_h = 38.0f * scale,
    };
    layout.max_scroll = fmaxf(0.0f, layout.row_h * (float)count - layout.list.h);
    layout.scroll = fminf(layout.max_scroll, fmaxf(0.0f, scroll));
    return layout;
}

fari_capture_choice_layout fari_layout_capture_choice(const fari_skin *skin, float s, fari_rect body,
                                                      const fari_route_catalog *cat) {
    skin = skin_or_default(skin);
    bool sheet = settings_uses_sheet_header(skin);
    fari_capture_choice_layout L = {0};
    float reset = 20.0f * s;
    L.group = (fari_rect){body.x, body.y, body.w, 24.0f * s};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.region_then)) {
        L.reset = (fari_rect){body.x + body.w - reset, body.y + 2.0f * s, reset, reset};
    }
    float inset = sheet ? 2.0f * s : 0.0f;
    float gap = sheet ? 2.0f * s : 6.0f * s;
    float y = body.y + 30.0f * s;
    float h = 27.0f * s;
    float w = (fmaxf(60.0f, body.w - 2.0f * inset) - gap) * 0.5f;
    L.segs[0] = (fari_rect){body.x + inset, y, w, h};
    L.segs[1] = (fari_rect){body.x + inset + w + gap, y, w, h};
    float used = 30.0f * s + h + 10.0f * s;
    y = body.y + used;
    float next_w = fmaxf(60.0f, body.w * 0.64f - inset) - gap;
    float replace_w = next_w * 0.44f;
    L.next_segs[1] = (fari_rect){body.x + body.w - inset - replace_w, y, replace_w, h};
    L.next_segs[0] = (fari_rect){L.next_segs[1].x - gap - (next_w - replace_w), y, next_w - replace_w, h};
    L.next_title = (fari_rect){body.x, y, L.next_segs[0].x - 10.0f * s - body.x, h};
    L.next_applies = cat == NULL || strcmp(cat->settings.region_then.value, "read") != 0;
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.region_next)) {
        L.next_reset = (fari_rect){L.next_title.x + L.next_title.w - reset, y + (h - reset) * 0.5f, reset, reset};
    }
    used += h + 12.0f * s;
    float btn_w = fmaxf(64.0f * s, text_w(skin->type.tag, s, 6U) + 24.0f * s);
    float btn_h = 25.0f * s;
    y = body.y + used;
    L.reader_btn = (fari_rect){body.x + body.w - inset - btn_w, y + 7.0f * s, btn_w, btn_h};
    L.reader_title = (fari_rect){body.x, y, L.reader_btn.x - 10.0f * s - body.x, 20.0f * s};
    L.reader_note = (fari_rect){body.x, y + 20.0f * s, L.reader_title.w, 18.0f * s};
    used += 38.0f * s + 14.0f * s;
    L.outputs = (fari_rect){body.x, body.y + used, body.w, fmaxf(0.0f, body.h - used)};
    return L;
}

static float settings_tab_slot_w(const fari_skin *skin, float s, fari_settings_tab idx, bool active) {
    static const size_t lens[FARI_SETTINGS_TAB_COUNT] = {5U, 4U, 6U, 7U, 7U, 6U};
    size_t ch = (idx < FARI_SETTINGS_TAB_COUNT) ? lens[idx] : 6U;
    fari_header_style hs = (fari_header_style)skin->metrics.header;
    if (hs == FARI_HEADER_PROMPT) {
        float w = skin->type.hbtn.size * s * 0.65f * (float)ch;
        return w + (active ? 9.0f * s : 1.0f * s);
    }
    bool studio = (skin->metrics.select == FARI_SELECT_TALLY);
    if (active) {
        float em = studio ? 0.74f : 0.54f;
        float extra = studio ? 13.0f * s : 2.0f * s;
        return skin->type.title.size * s * em * (float)ch + extra;
    }
    float inact_em = studio ? 0.51f : 0.57f;
    return skin->type.hbtn.size * s * inact_em * (float)ch + 2.0f * s;
}

fari_settings_header_layout fari_layout_settings_header(const fari_skin *skin, float s, float width, float height,
                                                        fari_settings_tab active_tab, bool has_back, bool in_drill) {
    (void)has_back;
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_header_layout L = {0};
    L.in_drill = in_drill;
    const float inner_w = fmaxf(60.0f, width - 2.0f * m.pad_x);
    const float gap = 6.0f * s;
    L.header = (fari_rect){m.pad_x, m.pad_top, inner_w, m.header_h};

    if (settings_uses_sheet_header(skin)) {
        float d = m.header_h;
        if (in_drill) {
            float drill_h = fmaxf(d, 40.0f * s + fmaxf(0.0f, (skin->type.title.size - 16.0f) * s));
            float btn_y = m.pad_top + (drill_h - d) * 0.5f;
            L.header.h = drill_h;
            L.btn_back = (fari_rect){m.pad_x, btn_y, d, d};
            float tx = m.pad_x + d + gap;
            float tw = fmaxf(20.0f, inner_w - 2.0f * (d + gap));
            L.title = (fari_rect){tx, m.pad_top - 1.0f * s, tw, drill_h * 0.58f};
            L.subtitle = (fari_rect){tx, m.pad_top + drill_h * 0.54f, tw, drill_h * 0.46f};
        } else {
            /* Sheet top level: back circle on the left, capsule tab switch beside it. */
            L.btn_back = (fari_rect){m.pad_x, m.pad_top, d, d};
            float after_back = L.btn_back.x + d + 6.0f * s;
            float max_bar_w = fmaxf(120.0f * s, (m.pad_x + inner_w) - after_back);
            float bar_w = fminf(392.0f * s, max_bar_w);
            float bar_h = fminf(d, 30.0f * s);
            float bar_x = m.pad_x + (inner_w - bar_w) * 0.5f;
            if (bar_x < after_back) {
                bar_x = after_back;
                bar_w = fmaxf(100.0f, (m.pad_x + inner_w) - bar_x);
            }
            L.tab_bar = (fari_rect){bar_x, m.pad_top + (d - bar_h) * 0.5f, bar_w, bar_h};
            static const float weights[FARI_SETTINGS_TAB_COUNT] = {0.14f, 0.13f, 0.17f, 0.19f, 0.19f, 0.18f};
            float pad = 2.0f * s;
            float inner_bw = fmaxf(40.0f, L.tab_bar.w - 2.0f * pad);
            float x = L.tab_bar.x + pad;
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                float sw = inner_bw * weights[i];
                L.tabs[i] = (fari_rect){x, L.tab_bar.y + pad, sw, fmaxf(12.0f, L.tab_bar.h - 2.0f * pad)};
                x += sw;
            }
        }
    } else {
        bool prompt = (m.header == FARI_HEADER_PROMPT);
        float em = prompt ? 0.68f : 0.58f;
        float back_w = skin->type.hbtn.size * s * em * 4.0f + 2.0f * m.hbtn_pad_x + 2.0f * s;
        L.btn_back = (fari_rect){width - m.pad_x - back_w, m.pad_top, back_w, m.header_h};
        float right = L.btn_back.x;
        float left_w = fmaxf(40.0f, right - m.pad_x - gap);
        L.title = (fari_rect){m.pad_x, m.pad_top, left_w, m.header_h};
        if (!in_drill) {
            float x = m.pad_x;
            if (prompt && width >= 450.0f * s) {
                /* Reserve room for "fari ~ " before the tabs. */
                float prompt_w = skin->type.wordmark.size * s * 0.68f * 4.0f +
                                 skin->type.hbtn.size * s * 0.68f * 2.5f + 6.0f * s;
                x += prompt_w;
            }
            float tgap = prompt ? 5.0f * s : 8.0f * s;
            float raw_w[FARI_SETTINGS_TAB_COUNT];
            float tot = 0.0f;
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                raw_w[i] = settings_tab_slot_w(skin, s, (fari_settings_tab)i, (fari_settings_tab)i == active_tab);
                tot += raw_w[i];
            }
            float avail_tabs = fmaxf(40.0f, right - gap - x);
            float tot_gaps = tgap * (float)(FARI_SETTINGS_TAB_COUNT - 1);
            if (tot + tot_gaps > avail_tabs && tgap > 3.0f * s) {
                float tightened = fmaxf(3.0f * s, (avail_tabs - tot) / (float)(FARI_SETTINGS_TAB_COUNT - 1));
                tgap = tightened;
                tot_gaps = tgap * (float)(FARI_SETTINGS_TAB_COUNT - 1);
            }
            float shrink = (tot + tot_gaps > avail_tabs && tot > 1.0f)
                               ? fmaxf(0.0f, (avail_tabs - tot_gaps) / tot)
                               : 1.0f;
            L.tab_bar = (fari_rect){x, m.pad_top, avail_tabs, m.header_h};
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                float tw = raw_w[i] * shrink;
                L.tabs[i] = (fari_rect){x, m.pad_top, tw, m.header_h};
                x += tw + tgap;
            }
        }
    }

    float body_top = m.pad_top + L.header.h + m.header_gap;
    L.body = (fari_rect){m.pad_x, body_top, inner_w, fmaxf(40.0f, height - m.pad_bottom - body_top)};
    return L;
}

fari_settings_prep_layout fari_layout_settings_prep(const fari_skin *skin, float s, fari_rect body,
                                                    const fari_route_catalog *cat, bool show_hidden) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_prep_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);
    float sw_h = sheet ? 40.0f * s : 28.0f * s;
    float y = body.y;
    L.sw_row = (fari_rect){body.x, y, body.w, sw_h};
    if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.prep_enabled)) {
        float rsz = 20.0f * s;
        float rx = settings_switch_reset_x(skin, m, L.sw_row, rsz, s);
        L.sw_reset = (fari_rect){rx, L.sw_row.y + (L.sw_row.h - rsz) * 0.5f, rsz, rsz};
    }
    y += sw_h + 10.0f * s;

    L.group_hdr = (fari_rect){body.x, y, body.w, 20.0f * s};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.prep_entry)) {
        float rsz = 20.0f * s;
        L.entry_reset = (fari_rect){L.group_hdr.x + L.group_hdr.w - rsz, L.group_hdr.y, rsz, rsz};
    }
    y += L.group_hdr.h + 6.0f * s;

    if (cat != NULL && cat->prep_error[0] != '\0') {
        float err_h = 34.0f * s;
        L.error_banner = (fari_rect){body.x, y, body.w, err_h};
        y += err_h + 6.0f * s;
    }

    float foot_h = 32.0f * s;
    float foot_y = body.y + body.h - foot_h;
    L.list = (fari_rect){body.x, y, body.w, fmaxf(44.0f * s, foot_y - 10.0f * s - y)};
    L.row_h = fminf(m.row_h, 46.0f * s);
    L.chevron_w = 24.0f * s;
    L.unhide_w = 54.0f * s;

    if (cat != NULL) {
        for (size_t i = 0U; i < cat->prep_entry_count && L.visible_count < (size_t)FARI_MAX_PREP_ENTRIES; ++i) {
            if (cat->prep_entries[i].hidden) {
                L.hidden_count += 1U;
                if (!show_hidden) {
                    continue;
                }
            }
            L.visible_indices[L.visible_count++] = (int32_t)i;
        }
    }
    L.content_h = (float)L.visible_count * L.row_h;

    float add_w = 108.0f * s;
    L.btn_add = (fari_rect){body.x, foot_y, add_w, foot_h};
    if (L.hidden_count > 0U) {
        float hid_w = 114.0f * s;
        L.btn_hidden = (fari_rect){L.btn_add.x + L.btn_add.w + 10.0f * s, foot_y, hid_w, foot_h};
    }
    if (m.kbd_hints) {
        float hx = (L.btn_hidden.w > 0.0f) ? (L.btn_hidden.x + L.btn_hidden.w + 8.0f * s)
                                           : (L.btn_add.x + L.btn_add.w + 8.0f * s);
        float hw = fmaxf(0.0f, body.x + body.w - hx);
        L.kbd_hint = (fari_rect){hx, foot_y, hw, foot_h};
    }
    return L;
}

fari_settings_entry_layout fari_layout_settings_entry(const fari_skin *skin, float s, fari_rect body,
                                                      const fari_route_catalog *cat, int32_t entry_idx,
                                                      size_t prov_count) {
    skin = skin_or_default(skin);
    fari_settings_entry_layout L = {0};
    const fari_prep_entry *e = (cat != NULL && entry_idx >= 0 && (size_t)entry_idx < cat->prep_entry_count)
                                   ? &cat->prep_entries[entry_idx]
                                   : NULL;
    L.has_providers = (e != NULL && strcmp(e->backend, "openrouter") == 0);
    L.is_custom = (e != NULL && strcmp(e->origin, "custom") == 0);
    bool sheet = settings_uses_sheet_header(skin);
    fari_skin_metrics m = metrics_for(skin, s);

    float note_h = 26.0f * s;
    float effort_grp_h = 16.0f * s;
    float effort_gap = 4.0f * s;
    float seg_h = 26.0f * s;
    float seg_after_gap = 8.0f * s;
    float row_h = sheet ? 32.0f * s : 28.0f * s;
    float row_gap = sheet ? 2.0f * s : 4.0f * s;
    float y = body.y;
    if (L.has_providers) {
        L.prov_group = (fari_rect){body.x, y, body.w, 18.0f * s};
        y += L.prov_group.h + 5.0f * s;
        L.prov_row_h = 40.0f * s;
        size_t rows = prov_count + 1U; /* providers + "Fastest available" */
        L.prov_content_h = (float)rows * L.prov_row_h;
        float below_h = 4.0f * s + note_h + 4.0f * s + effort_grp_h + effort_gap + seg_h + seg_after_gap +
                        3.0f * row_h + 2.0f * row_gap;
        float avail_list_h = fmaxf(44.0f * s, (body.y + body.h) - y - below_h);
        L.prov_list = (fari_rect){body.x, y, body.w, avail_list_h};
        y += L.prov_list.h + 4.0f * s;
        L.prov_note = (fari_rect){body.x, y, body.w, note_h};
        y += L.prov_note.h + 4.0f * s;
    }

    L.effort_group = (fari_rect){body.x, y, body.w, effort_grp_h};
    y += L.effort_group.h + effort_gap;
    float seg_gap = sheet ? 2.0f * s : 6.0f * s;
    float seg_w = (body.w - 2.0f * seg_gap) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        L.effort_segs[i] = (fari_rect){body.x + (float)i * (seg_w + seg_gap), y, seg_w, seg_h};
    }
    y += seg_h + seg_after_gap;

    L.sw_enabled = (fari_rect){body.x, y, body.w, row_h};
    y += row_h + row_gap;

    L.sw_fallback = (fari_rect){body.x, y, body.w, row_h};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.prep_fallback_entry)) {
        float rsz = 20.0f * s;
        float rx = settings_switch_reset_x(skin, m, L.sw_fallback, rsz, s);
        L.sw_fallback_reset = (fari_rect){rx, L.sw_fallback.y + (row_h - rsz) * 0.5f, rsz, rsz};
    }
    y += row_h + row_gap;
    if (L.is_custom) {
        L.btn_remove = (fari_rect){body.x, y, fminf(120.0f * s, body.w), row_h};
    } else {
        L.sw_hide = (fari_rect){body.x, y, body.w, row_h};
    }
    return L;
}

fari_settings_add_layout fari_layout_settings_add(const fari_skin *skin, float s, fari_rect body,
                                                  const fari_route_catalog *cat, int32_t selected_backend) {
    skin = skin_or_default(skin);
    fari_settings_add_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);

    if (cat != NULL) {
        for (size_t i = 0U; i < cat->prep_count && L.avail_count < (size_t)FARI_MAX_PREP_ITEMS; ++i) {
            if (cat->prep_items[i].available) {
                L.avail_backends[L.avail_count++] = (int32_t)i;
            }
        }
        if (L.avail_count == 0U) {
            for (size_t i = 0U; i < cat->prep_count && L.avail_count < (size_t)FARI_MAX_PREP_ITEMS; ++i) {
                L.avail_backends[L.avail_count++] = (int32_t)i;
            }
        }
    }

    const fari_prep_item *sel =
        (cat != NULL && selected_backend >= 0 && (size_t)selected_backend < cat->prep_count)
            ? &cat->prep_items[selected_backend]
            : ((cat != NULL && L.avail_count > 0U) ? &cat->prep_items[L.avail_backends[0]] : NULL);
    L.is_cli = (sel != NULL && strcmp(sel->group, "Subscription CLI") == 0);
    L.suggestion_count = (sel != NULL) ? sel->model_count : 0U;

    float y = body.y;
    L.backend_group = (fari_rect){body.x, y, body.w, 16.0f * s};
    y += L.backend_group.h + 4.0f * s;
    L.backend_cols = (L.avail_count > 6U) ? 3U : 2U;
    L.backend_row_h = (L.avail_count > 6U) ? 26.0f * s : 28.0f * s;
    size_t b_rows = (L.avail_count + L.backend_cols - 1U) / L.backend_cols;
    if (b_rows < 1U) {
        b_rows = 1U;
    }
    if (b_rows > 4U) {
        b_rows = 4U;
    }
    float b_h = (float)b_rows * (L.backend_row_h + 4.0f * s) - 4.0f * s;
    L.backend_list = (fari_rect){body.x, y, body.w, b_h};
    y += b_h + 8.0f * s;

    L.model_group = (fari_rect){body.x, y, body.w, 16.0f * s};
    y += L.model_group.h + 4.0f * s;
    float foot_h = 30.0f * s;
    float effort_block_h = 16.0f * s + 4.0f * s + 26.0f * s;
    float avail_model = fmaxf(36.0f * s, (body.y + body.h - foot_h - 8.0f * s - effort_block_h - 8.0f * s) - y);
    L.model_row_h = 28.0f * s;
    float inp_h = 30.0f * s;
    L.model_input = (fari_rect){body.x, y, body.w, inp_h};
    L.model_input_inner = (fari_rect){body.x + 8.0f * s, y + 4.0f * s, fmaxf(20.0f, body.w - 16.0f * s),
                                      fmaxf(16.0f, inp_h - 8.0f * s)};
    y += inp_h + 6.0f * s;
    float rem = fmaxf(0.0f, avail_model - inp_h - 6.0f * s);
    L.model_list = (fari_rect){body.x, y, body.w, rem};
    y += rem + 8.0f * s;

    L.effort_group = (fari_rect){body.x, y, body.w, 16.0f * s};
    y += L.effort_group.h + 4.0f * s;
    float seg_h = 26.0f * s;
    float seg_gap = sheet ? 2.0f * s : 6.0f * s;
    float seg_w = (body.w - 2.0f * seg_gap) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        L.effort_segs[i] = (fari_rect){body.x + (float)i * (seg_w + seg_gap), y, seg_w, seg_h};
    }

    L.btn_save = (fari_rect){body.x, body.y + body.h - foot_h, fminf(140.0f * s, body.w), foot_h};
    return L;
}

static void layout_stepper_controls(fari_rect row, const fari_skin_metrics *m, bool sheet, float s, bool can_reset,
                                    fari_setting_origin origin, fari_rect *out_dec, fari_rect *out_val,
                                    fari_rect *out_inc, fari_rect *out_reset) {
    float step_w = 26.0f * s;
    float val_w = 64.0f * s;
    float sh = 26.0f * s;
    float rsz = 20.0f * s;
    float sy = row.y + (row.h - sh) * 0.5f;
    float right = row.x + row.w - (sheet ? 12.0f * s : 4.0f * s);
    /* Every stepper row reserves the same trailing slot, sized for the widest origin badge,
     * so steppers in one group share a right edge whatever trails them. The reset mark sits
     * at the slot's right end. */
    float slot = (m != NULL && m->tag == FARI_TAG_BRACKET) ? 106.0f * s : 92.0f * s;
    *out_reset = (fari_rect){0};
    if (can_reset) {
        *out_reset = (fari_rect){right - rsz, row.y + (row.h - rsz) * 0.5f, rsz, rsz};
    }
    (void)origin;
    right -= slot;
    *out_inc = (fari_rect){right - step_w, sy, step_w, sh};
    *out_val = (fari_rect){out_inc->x - 4.0f * s - val_w, sy, val_w, sh};
    *out_dec = (fari_rect){out_val->x - 4.0f * s - step_w, sy, step_w, sh};
}

static float estimate_wrapped_hint_h(const fari_skin *skin, float s, float width, const char *text) {
    if (text == NULL || text[0] == '\0' || width <= 8.0f) {
        return 0.0f;
    }
    float lh = skin->type.group_note.size * s * 1.32f;
    float em = (skin->metrics.header == FARI_HEADER_PROMPT) ? 0.64f : 0.54f;
    float char_w = fmaxf(4.0f, skin->type.group_note.size * s * em);
    size_t cpl = (size_t)fmaxf(12.0f, floorf(width / char_w));
    size_t lines = 1U;
    size_t col = 0U;
    const char *p = text;
    while (*p != '\0') {
        while (*p == ' ') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        size_t wlen = 0U;
        while (p[wlen] != '\0' && p[wlen] != ' ') {
            ++wlen;
        }
        if (col > 0U && col + 1U + wlen > cpl) {
            ++lines;
            col = wlen;
        } else {
            col += (col > 0U ? 1U : 0U) + wlen;
        }
        p += wlen;
    }
    if (lines > 4U) {
        lines = 4U;
    }
    return (float)lines * lh + 2.0f * s;
}

static const char *const voice_choice_hints[3] = {
    "One voice for everything you hear.",
    "A new voice for each text, by accent and gender.",
    "A new voice for each text, and it can be anyone.",
};

const char *fari_voice_choice_hint(fari_voice_choice choice) {
    return voice_choice_hints[choice];
}

/* A label on the left and a value between two arrows on the right. */
static void layout_choice_row(float s, bool sheet, fari_rect row, fari_rect *dec, fari_rect *val, fari_rect *inc) {
    float pad = sheet ? 12.0f * s : 4.0f * s;
    float bh = 26.0f * s;
    float by = row.y + (row.h - bh) * 0.5f;
    float val_w = fminf(104.0f * s, row.w * 0.30f);
    *inc = (fari_rect){row.x + row.w - pad - bh, by, bh, bh};
    *val = (fari_rect){inc->x - 4.0f * s - val_w, by, val_w, bh};
    *dec = (fari_rect){val->x - 4.0f * s - bh, by, bh, bh};
}

/* Lays the voice preferences out from Y down and returns the next free Y. */
static float layout_settings_voices(const fari_skin *skin, float s, fari_rect body, float y,
                                    const fari_route_catalog *cat, fari_speech_view view,
                                    fari_settings_voices_layout *V) {
    V->family = -1;
    V->home = -1;
    if (cat == NULL) {
        return y;
    }
    const fari_voice_prefs *vp = &cat->voice_prefs;
    bool own_prefs = vp->has_voices || vp->has_accents;
    const fari_cast_family *home = own_prefs ? fari_cast_active_family(cat, view.home) : NULL;
    if (!vp->accent.present && !vp->gender.present && home == NULL && !vp->variety.present) {
        return y;
    }
    bool sheet = settings_uses_sheet_header(skin);
    float row_h = sheet ? 46.0f * s : 42.0f * s;
    float gap = 4.0f * s;
    V->group = (fari_rect){body.x, y, body.w, 18.0f * s};
    y += V->group.h + 5.0f * s;
    V->choice = fari_voice_choice_for(vp, view.route, (home != NULL) ? home->id : NULL);
    if (vp->variety.present) {
        float inset = sheet ? 2.0f * s : 0.0f;
        float seg_gap = sheet ? 2.0f * s : 6.0f * s;
        float seg_w = (body.w - 2.0f * inset - 2.0f * seg_gap) / 3.0f;
        for (int i = 0; i < 3; ++i) {
            V->choice_segs[i] = (fari_rect){body.x + inset + (float)i * (seg_w + seg_gap), y, seg_w, 28.0f * s};
        }
        y += 28.0f * s + 6.0f * s;
        float hint_h =
            estimate_wrapped_hint_h(skin, s, fmaxf(40.0f, body.w - 6.0f * s), voice_choice_hints[V->choice]);
        V->choice_hint = (fari_rect){body.x + 2.0f * s, y, fmaxf(40.0f, body.w - 4.0f * s), hint_h};
        y += hint_h + 6.0f * s;
    }
    if (home != NULL) {
        V->home = (int32_t)(home - cat->cast.families);
        if (vp->has_voices && (V->choice == FARI_VOICE_SAME || !vp->variety.present)) {
            V->home_voice_row = (fari_rect){body.x, y, body.w, row_h};
            y += row_h + gap;
        }
    }
    if (V->choice == FARI_VOICE_MATCHING || !vp->variety.present) {
        if (vp->accent.present) {
            V->accent_row = (fari_rect){body.x, y, body.w, row_h};
            layout_choice_row(s, sheet, V->accent_row, &V->accent_dec, &V->accent_val, &V->accent_inc);
            y += row_h + gap;
        }
        if (vp->gender.present) {
            V->gender_row = (fari_rect){body.x, y, body.w, row_h};
            layout_choice_row(s, sheet, V->gender_row, &V->gender_dec, &V->gender_val, &V->gender_inc);
            y += row_h + gap;
        }
        if (home != NULL && V->accent_row.h + V->gender_row.h > 0.0f) {
            V->match_note = (fari_rect){body.x + (sheet ? 12.0f * s : 4.0f * s), y, body.w - 16.0f * s, 18.0f * s};
            y += V->match_note.h + 2.0f * gap;
        }
    }
    if (vp->avoided_count > 0U) {
        V->avoided_row = (fari_rect){body.x, y, body.w, row_h};
        y += row_h + gap;
        V->avoided_shown = view.avoided ? vp->avoided_count : 0U;
        for (size_t i = 0U; i < V->avoided_shown; ++i) {
            float h = 34.0f * s;
            float bw = text_w(skin->type.pill_small, s, 5U) + 22.0f * s;
            V->avoided_rows[i] = (fari_rect){body.x, y, body.w, h};
            V->allow_btns[i] = (fari_rect){body.x + body.w - (sheet ? 12.0f * s : 4.0f * s) - bw, y + 4.0f * s, bw,
                                           h - 8.0f * s};
            y += h;
        }
        y += view.avoided ? gap : 0.0f;
    }
    if (home != NULL) {
        V->per_model_row = (fari_rect){body.x, y, body.w, row_h};
        y += row_h + gap;
    }
    const fari_cast_family *fam = (home != NULL && view.per_model) ? fari_cast_active_family(cat, view.family) : NULL;
    if (fam != NULL) {
        V->family = (int32_t)(fam - cat->cast.families);
        V->fam_count = fari_cast_active_family_count(cat);
        if (V->fam_count > 1U) {
            float seg_gap = sheet ? 2.0f * s : 6.0f * s;
            float seg_w = (body.w - seg_gap * (float)(V->fam_count - 1U)) / (float)V->fam_count;
            y += 2.0f * s;
            for (size_t i = 0U; i < V->fam_count; ++i) {
                V->fam_segs[i] = (fari_rect){body.x + (float)i * (seg_w + seg_gap), y, seg_w, 28.0f * s};
            }
            y += 28.0f * s + 2.0f * gap;
        }
        if (vp->has_voices) {
            V->voice_row = (fari_rect){body.x, y, body.w, row_h};
            y += row_h + gap;
        }
        if (vp->has_accents) {
            V->fam_accent_row = (fari_rect){body.x, y, body.w, row_h};
            layout_choice_row(s, sheet, V->fam_accent_row, &V->fam_accent_dec, &V->fam_accent_val, &V->fam_accent_inc);
            y += row_h + gap;
        }
    }
    return y;
}

static fari_settings_speech_layout layout_settings_speech_inner(const fari_skin *skin, float s, fari_rect body,
                                                                fari_rect full_body, const fari_route_catalog *cat,
                                                                fari_speech_view view) {
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_speech_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);
    float y = layout_settings_voices(skin, s, body, body.y + 2.0f * s, cat, view, &L.voices);
    y += (L.voices.group.h > 0.0f) ? 12.0f * s : 0.0f;
    L.group_hdr = (fari_rect){body.x, y, body.w, 18.0f * s};
    L.then_try_lbl = (fari_rect){body.x + fminf(150.0f * s, body.w * 0.5f), y,
                                 fmaxf(20.0f, body.w - fminf(150.0f * s, body.w * 0.5f)), 18.0f * s};
    y += L.group_hdr.h + 5.0f * s;
    L.route_chip = (fari_rect){body.x, y, body.w, 42.0f * s};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.speech_fallback_route)) {
        float rsz = 20.0f * s;
        L.route_reset = (fari_rect){L.route_chip.x + L.route_chip.w - 26.0f * s - rsz,
                                    L.route_chip.y + (L.route_chip.h - rsz) * 0.5f, rsz, rsz};
    }
    y += L.route_chip.h + 8.0f * s;

    float kokoro_h = fmaxf(sheet ? 56.0f * s : 52.0f * s, 25.0f * s + 2.0f * skin->type.group_note.size * s * 1.32f);
    L.kokoro_row = (fari_rect){body.x, y, body.w, kokoro_h};
    if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.speech_local_fallback)) {
        float rsz = 20.0f * s;
        float rx = settings_switch_reset_x(skin, m, L.kokoro_row, rsz, s);
        L.kokoro_reset = (fari_rect){rx, L.kokoro_row.y + (L.kokoro_row.h - rsz) * 0.5f, rsz, rsz};
    }
    y = L.kokoro_row.y + L.kokoro_row.h;

    /* 2. Expression group: segmented Clean / Voices / Directed + wrapped hint. */
    y += 12.0f * s;
    L.expr_group = (fari_rect){body.x, y, body.w, 18.0f * s};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.speech_expression)) {
        float rsz = 20.0f * s;
        L.expr_reset = (fari_rect){L.expr_group.x + L.expr_group.w - rsz,
                                   L.expr_group.y + (L.expr_group.h - rsz) * 0.5f, rsz, rsz};
    }
    y += L.expr_group.h + 5.0f * s;

    float seg_h = 28.0f * s;
    float seg_inset = sheet ? 2.0f * s : 0.0f;
    float seg_gap = sheet ? 2.0f * s : 6.0f * s;
    float seg_avail = fmaxf(60.0f, body.w - 2.0f * seg_inset);
    float seg_w = (seg_avail - 2.0f * seg_gap) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        L.expr_segs[i] = (fari_rect){body.x + seg_inset + (float)i * (seg_w + seg_gap), y, seg_w, seg_h};
    }
    y += seg_h;

    const char *expr_val = (cat != NULL && cat->settings.speech_expression.value[0] != '\0')
                               ? cat->settings.speech_expression.value
                               : "directed";
    const char *ehint = fari_cast_expression_hint(cat, expr_val);
    float ehint_h = estimate_wrapped_hint_h(skin, s, fmaxf(40.0f, body.w - 6.0f * s), ehint);
    if (ehint_h > 0.0f) {
        y += 6.0f * s;
        L.expr_hint = (fari_rect){body.x + 2.0f * s, y, fmaxf(40.0f, body.w - 4.0f * s), ehint_h};
        y += ehint_h;
    }

    /* 3. Cast drill-in row. */
    y += 8.0f * s;
    L.cast_row = (fari_rect){body.x, y, body.w, sheet ? 46.0f * s : 42.0f * s};
    y = L.cast_row.y + L.cast_row.h;

    /* 4. Sound effects (conditional on an sfx-capable key). */
    const fari_key_record *sfx_key = fari_catalog_find_key_with_capability(cat, "sfx");
    L.has_sfx_key = (sfx_key != NULL);
    if (L.has_sfx_key) {
        y += 8.0f * s;
        L.sfx_row = (fari_rect){body.x, y, body.w, kokoro_h};
        if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.speech_sound_effects)) {
            float rsz = 20.0f * s;
            float rx = settings_switch_reset_x(skin, m, L.sfx_row, rsz, s);
            L.sfx_reset = (fari_rect){rx, L.sfx_row.y + (L.sfx_row.h - rsz) * 0.5f, rsz, rsz};
        }
        y = L.sfx_row.y + L.sfx_row.h;
    }

    /* 5. Rendering group (cloud parallel render window controls). */
    y += 12.0f * s;
    L.render_group = (fari_rect){body.x, y, body.w, 18.0f * s};
    y += L.render_group.h + 6.0f * s;

    float step_row_h = sheet ? 36.0f * s : 30.0f * s;
    float step_gap = sheet ? 4.0f * s : 6.0f * s;

    L.horizon_row = (fari_rect){body.x, y, body.w, step_row_h};
    layout_stepper_controls(L.horizon_row, &m, sheet, s,
                            cat != NULL && fari_setting_double_can_reset(&cat->settings.speech_horizon_seconds),
                            cat != NULL ? cat->settings.speech_horizon_seconds.origin : FARI_ORIGIN_DEFAULT,
                            &L.horizon_dec, &L.horizon_val, &L.horizon_inc, &L.horizon_reset);
    y += step_row_h + step_gap;

    L.in_flight_row = (fari_rect){body.x, y, body.w, step_row_h};
    layout_stepper_controls(L.in_flight_row, &m, sheet, s,
                            cat != NULL && fari_setting_int_can_reset(&cat->settings.speech_max_in_flight),
                            cat != NULL ? cat->settings.speech_max_in_flight.origin : FARI_ORIGIN_DEFAULT,
                            &L.in_flight_dec, &L.in_flight_val, &L.in_flight_inc, &L.in_flight_reset);
    y += step_row_h + 4.0f * s;
    L.content_h = fmaxf(0.0f, y - body.y);

    if (cat != NULL) {
        for (size_t i = 0U; i < cat->count && L.cloud_count < (size_t)FARI_MAX_CATALOG_ITEMS; ++i) {
            const fari_route_item *it = &cat->items[i];
            if (it->is_setup || strncmp(it->route, "local:", 6U) == 0) {
                continue;
            }
            L.cloud_routes[L.cloud_count++] = (int32_t)i;
        }
    }
    L.picker_row_h = fminf(m.row_h, 44.0f * s);
    L.picker_content_h = (float)(L.cloud_count + 1U) * L.picker_row_h; /* "None" + cloud routes */
    /* The open list needs the room below its chip, so the view moves up until the chip leads it. */
    L.fallback_scroll = L.group_hdr.y - (body.y + 2.0f * s);
    float py = L.route_chip.y - L.fallback_scroll + L.route_chip.h + 4.0f * s;
    float max_ph = fmaxf(L.picker_row_h + 2.0f * m.menu_pad, (full_body.y + full_body.h) - py);
    float desired_ph = L.picker_content_h + 2.0f * m.menu_pad;
    float ph = fminf(desired_ph, max_ph);
    L.picker_panel = (fari_rect){full_body.x, py, full_body.w, ph};
    L.picker_list = (fari_rect){L.picker_panel.x + m.menu_pad, L.picker_panel.y + m.menu_pad,
                                fmaxf(20.0f, L.picker_panel.w - 2.0f * m.menu_pad),
                                fmaxf(20.0f, L.picker_panel.h - 2.0f * m.menu_pad)};
    return L;
}

fari_settings_speech_layout fari_layout_settings_speech(const fari_skin *skin, float s, fari_rect body,
                                                        const fari_route_catalog *cat) {
    return fari_layout_settings_speech_view(skin, s, body, cat, (fari_speech_view){0});
}

fari_settings_speech_layout fari_layout_settings_speech_view(const fari_skin *skin, float s, fari_rect body,
                                                             const fari_route_catalog *cat, fari_speech_view view) {
    skin = skin_or_default(skin);
    fari_settings_speech_layout L = layout_settings_speech_inner(skin, s, body, body, cat, view);
    if (L.content_h > body.h + 1.0f && body.w > 120.0f * s) {
        fari_rect inset = {body.x, body.y, body.w - 8.0f * s, body.h};
        L = layout_settings_speech_inner(skin, s, inset, body, cat, view);
    }
    return L;
}

static bool cast_last_reading_has_speaker(const fari_cast_snapshot *cast, const char *speaker) {
    if (cast == NULL || !cast->has_last_reading || speaker == NULL) {
        return false;
    }
    for (size_t i = 0U; i < cast->last_speaker_count; ++i) {
        if (strcmp(cast->last_speakers[i].name, speaker) == 0) {
            return true;
        }
    }
    return false;
}

fari_settings_cast_layout fari_layout_settings_cast(const fari_skin *skin, float s, fari_rect body,
                                                    const fari_route_catalog *cat, int32_t active_fam_idx) {
    skin = skin_or_default(skin);
    fari_settings_cast_layout L = {0};
    L.selected_family_idx = -1;
    L.selected_catalog_family = -1;
    bool sheet = settings_uses_sheet_header(skin);

    if (cat != NULL) {
        for (size_t i = 0U; i < cat->cast.family_count && L.active_family_count < (size_t)FARI_MAX_CAST_FAMILIES; ++i) {
            if (cat->cast.families[i].active) {
                L.active_families[L.active_family_count++] = (int32_t)i;
            }
        }
        if (L.active_family_count == 0U) {
            for (size_t i = 0U; i < cat->cast.family_count && L.active_family_count < (size_t)FARI_MAX_CAST_FAMILIES;
                 ++i) {
                L.active_families[L.active_family_count++] = (int32_t)i;
            }
        }
    }

    if (L.active_family_count > 0U) {
        if (active_fam_idx < 0 || (size_t)active_fam_idx >= L.active_family_count) {
            active_fam_idx = 0;
        }
        L.selected_family_idx = active_fam_idx;
        L.selected_catalog_family = L.active_families[active_fam_idx];
    }

    float y = body.y + 2.0f * s;
    if (L.active_family_count > 1U) {
        float seg_h = 28.0f * s;
        float seg_inset = sheet ? 2.0f * s : 0.0f;
        float seg_gap = sheet ? 2.0f * s : 6.0f * s;
        L.fam_bar = (fari_rect){body.x, y, body.w, seg_h};
        float avail = fmaxf(40.0f, body.w - 2.0f * seg_inset);
        float sw = (avail - seg_gap * (float)(L.active_family_count - 1U)) / (float)L.active_family_count;
        for (size_t i = 0U; i < L.active_family_count; ++i) {
            L.fam_segs[i] = (fari_rect){body.x + seg_inset + (float)i * (sw + seg_gap), y, sw, seg_h};
        }
        y += seg_h + 12.0f * s;
    }

    L.list = (fari_rect){body.x, y, body.w, fmaxf(40.0f * s, (body.y + body.h) - y)};
    L.row_h = sheet ? 46.0f * s : 42.0f * s;

    const char *fam_id = (cat != NULL && L.selected_catalog_family >= 0)
                             ? cat->cast.families[L.selected_catalog_family].id
                             : "";

    float cy = 0.0f;
    float hint_pad = sheet ? 4.0f * s : 2.0f * s;
    float hint_w = fmaxf(40.0f, L.list.w - 2.0f * hint_pad);
    if (cat != NULL && cat->cast.has_last_reading && cat->cast.last_speaker_count > 0U) {
        L.has_last_reading = true;
        L.last_group = (fari_rect){0.0f, cy, L.list.w, 18.0f * s};
        cy += L.last_group.h + 6.0f * s;
        L.last_count = cat->cast.last_speaker_count;
        L.last_panel = (fari_rect){0.0f, cy, L.list.w, (float)L.last_count * L.row_h};
        for (size_t i = 0U; i < L.last_count; ++i) {
            L.last_rows[i] = (fari_rect){0.0f, cy, L.list.w, L.row_h};
            cy += L.row_h;
        }
        cy += 8.0f * s;
        const char *hint =
            "Pin a speaker to give them the same voice in every reading. "
            "The others get a voice per reading, never one another's.";
        float hh = estimate_wrapped_hint_h(skin, s, hint_w, hint);
        L.hint_rect = (fari_rect){hint_pad, cy, hint_w, hh};
        cy += hh + 12.0f * s;
    } else {
        L.has_last_reading = false;
        const char *hint = "Speakers appear here after a reading with Voices or Directed.";
        float hh = estimate_wrapped_hint_h(skin, s, hint_w, hint);
        L.hint_rect = (fari_rect){hint_pad, cy, hint_w, hh};
        cy += hh + 12.0f * s;
    }

    if (cat != NULL && fam_id[0] != '\0') {
        for (size_t i = 0U; i < cat->cast.pin_count && L.pinned_count < (size_t)FARI_MAX_CAST_PINS; ++i) {
            const fari_cast_pin *pin = &cat->cast.pins[i];
            if (cast_last_reading_has_speaker(&cat->cast, pin->speaker)) {
                continue;
            }
            const char *v = fari_cast_pin_find(cat, pin->speaker, fam_id);
            if (v == NULL || v[0] == '\0') {
                continue;
            }
            L.pinned_indices[L.pinned_count++] = (int32_t)i;
        }
    }

    if (L.pinned_count > 0U) {
        L.pinned_group = (fari_rect){0.0f, cy, L.list.w, 18.0f * s};
        cy += L.pinned_group.h + 6.0f * s;
        L.pinned_panel = (fari_rect){0.0f, cy, L.list.w, (float)L.pinned_count * L.row_h};
        for (size_t i = 0U; i < L.pinned_count; ++i) {
            L.pinned_rows[i] = (fari_rect){0.0f, cy, L.list.w, L.row_h};
            cy += L.row_h;
        }
    }
    L.content_h = cy + 4.0f * s;
    return L;
}

fari_settings_voice_layout fari_layout_settings_voice(const fari_skin *skin, float s, fari_rect body,
                                                      const fari_route_catalog *cat, int32_t active_fam_idx,
                                                      const char *speaker_name) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_voice_layout L = {0};
    L.catalog_family = -1;
    L.pinned_voice_idx = -1;
    L.narrator_voice_idx = -1;
    bool sheet = settings_uses_sheet_header(skin);
    bool prompt = (m.header == FARI_HEADER_PROMPT);

    const fari_cast_family *fam = fari_cast_active_family(cat, active_fam_idx);
    if (fam != NULL && cat != NULL) {
        L.catalog_family = (int32_t)(fam - cat->cast.families);
        L.family = fam;
        L.voice_count = fam->voice_count;
        L.is_narrator_speaker = fari_cast_speaker_is_narrator(cat, speaker_name);
        L.row_count = (fam->filter[0] != '\0') ? fam->match_count : fam->voice_count + 1U;
        L.pinned_voice_idx = fari_cast_voice_find(fam, fari_cast_pin_find(cat, speaker_name, fam->id));
        if (!L.is_narrator_speaker) {
            L.narrator_voice_idx = fari_cast_voice_find(fam, fari_cast_narrator_voice_id(cat, fam->id));
        }
    } else {
        L.row_count = 1U;
    }

    float y = body.y + 2.0f * s;
    L.group_hdr = (fari_rect){body.x, y, body.w, 18.0f * s};
    y += L.group_hdr.h + 6.0f * s;

    float bottom = body.y + body.h;
    if (m.kbd_hints) {
        float kh = 18.0f * s;
        L.kbd_hint = (fari_rect){body.x, bottom - kh, body.w, kh};
        L.kbd_divider_y = L.kbd_hint.y - 6.0f * s;
        bottom = L.kbd_divider_y - 6.0f * s;
    }

    const char *hint = "A preview plays one short line, one request on cloud voices";
    float hpad = sheet ? 4.0f * s : 2.0f * s;
    float hw = fmaxf(40.0f, body.w - 2.0f * hpad);
    float hh = estimate_wrapped_hint_h(skin, s, hw, hint);
    L.hint_rect = (fari_rect){body.x + hpad, bottom - hh, hw, hh};
    float list_bottom = L.hint_rect.y - 8.0f * s;

    L.list = (fari_rect){body.x, y, body.w, fmaxf(44.0f * s, list_bottom - y)};
    L.row_h = prompt ? 30.0f * s : (sheet ? 42.0f * s : 38.0f * s);
    L.content_h = (float)L.row_count * L.row_h;
    L.preview_w = 76.0f * s;
    return L;
}

int32_t fari_settings_voice_at_row(const fari_settings_voice_layout *L, size_t row) {
    if (L == NULL || row >= L->row_count) {
        return FARI_VOICE_NONE;
    }
    bool filtered = L->family != NULL && L->family->filter[0] != '\0';
    return filtered ? (int32_t)L->family->matches[row] : (int32_t)row - 1;
}

int32_t fari_settings_voice_row(const fari_settings_voice_layout *L, int32_t voice) {
    if (L == NULL || voice < FARI_VOICE_AUTO || voice >= (int32_t)L->voice_count) {
        return -1;
    }
    if (L->family == NULL || L->family->filter[0] == '\0') {
        return voice + 1;
    }
    size_t lo = 0U;
    size_t hi = L->row_count;
    while (voice >= 0 && lo < hi) {
        size_t mid = lo + (hi - lo) / 2U;
        if (L->family->matches[mid] < (uint32_t)voice) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return (voice >= 0 && lo < L->row_count && L->family->matches[lo] == (uint32_t)voice) ? (int32_t)lo : -1;
}

bool fari_settings_voice_pickable(const fari_settings_voice_layout *L, int32_t voice) {
    return fari_settings_voice_row(L, voice) >= 0 && (voice < 0 || voice != L->narrator_voice_idx);
}

int32_t fari_settings_voice_resolve(const fari_settings_voice_layout *L, int32_t voice) {
    if (fari_settings_voice_pickable(L, voice)) {
        return voice;
    }
    /* Only one row at most is barred, so the first pickable one is among the first two. */
    int32_t first = fari_settings_voice_at_row(L, 0U);
    int32_t second = fari_settings_voice_at_row(L, 1U);
    return fari_settings_voice_pickable(L, first) ? first : second;
}

int32_t fari_settings_voice_step(const fari_settings_voice_layout *L, int32_t voice, int delta) {
    int32_t cur = fari_settings_voice_resolve(L, voice);
    if (cur == FARI_VOICE_NONE || cur != voice || delta == 0) {
        return cur;
    }
    int64_t rows = (int64_t)L->row_count;
    int64_t dir = (delta < 0) ? -1 : 1;
    int64_t from = fari_settings_voice_row(L, cur);
    int64_t barred = (L->narrator_voice_idx >= 0) ? fari_settings_voice_row(L, L->narrator_voice_idx) : -1;
    int64_t to = from + (int64_t)delta;
    if (barred >= 0 && (barred - from) * dir > 0 && (to - barred) * dir >= 0) {
        to += dir;
    }
    if (delta == dir) {
        to = (to < 0) ? rows - 1 : ((to >= rows) ? 0 : to);
    } else {
        to = (to < 0) ? 0 : ((to >= rows) ? rows - 1 : to);
    }
    if (to == barred) {
        /* The barred row stands at an end: a single step goes round it, a long one stops before it. */
        to += (delta == dir) ? dir : -dir;
        to = (to < 0) ? rows - 1 : ((to >= rows) ? 0 : to);
    }
    return fari_settings_voice_at_row(L, (size_t)to);
}

float fari_settings_voice_clamp_scroll(const fari_settings_voice_layout *L, float scroll) {
    return fmaxf(0.0f, fminf(L->content_h - L->list.h, scroll));
}

float fari_settings_voice_reveal(const fari_settings_voice_layout *L, int32_t voice, float scroll) {
    int32_t row = fari_settings_voice_row(L, voice);
    if (row >= 0) {
        float top = (float)row * L->row_h;
        scroll = fmaxf(fminf(scroll, top), top + L->row_h - L->list.h);
    }
    return fari_settings_voice_clamp_scroll(L, scroll);
}

fari_rect fari_settings_voice_preview_rect(const fari_settings_voice_layout *L, const fari_skin *skin, float s,
                                           size_t voice_idx, float scroll) {
    if (L == NULL || voice_idx >= L->voice_count || (int32_t)voice_idx == L->narrator_voice_idx) {
        return (fari_rect){0};
    }
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    bool needs_scroll = L->content_h > L->list.h + 1.0f;
    float right_inset = needs_scroll ? 8.0f * s : 0.0f;
    int32_t row = fari_settings_voice_row(L, (int32_t)voice_idx);
    if (row < 0) {
        return (fari_rect){0};
    }
    float ry = L->list.y + (float)row * L->row_h - scroll;
    float right = L->list.x + L->list.w - right_inset - m.row_pad_x;
    if ((int32_t)voice_idx == L->pinned_voice_idx) {
        float tag_reserve = (m.tag == FARI_TAG_BRACKET) ? 74.0f * s : 64.0f * s;
        right -= tag_reserve;
    }
    float px = right - L->preview_w;
    if (px < L->list.x + 80.0f * s) {
        return (fari_rect){0};
    }
    return (fari_rect){px, ry + 2.0f * s, L->preview_w, fmaxf(14.0f, L->row_h - 4.0f * s)};
}

fari_settings_privacy_layout fari_layout_settings_privacy(const fari_skin *skin, float s, fari_rect body,
                                                          const fari_route_catalog *cat) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_privacy_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);
    float row_h = sheet ? 36.0f * s : 30.0f * s;
    float zdr_h = sheet ? 48.0f * s : 42.0f * s;
    float gap = sheet ? 4.0f * s : 6.0f * s;
    float y = body.y + 2.0f * s;
    float rsz = 20.0f * s;

    L.zdr_row = (fari_rect){body.x, y, body.w, zdr_h};
    if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.routing_zdr)) {
        float rx = settings_switch_reset_x(skin, m, L.zdr_row, rsz, s);
        L.zdr_reset = (fari_rect){rx, L.zdr_row.y + (zdr_h - rsz) * 0.5f, rsz, rsz};
    }
    y += zdr_h + gap;

    L.training_row = (fari_rect){body.x, y, body.w, row_h};
    if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.routing_training)) {
        float rx = settings_switch_reset_x(skin, m, L.training_row, rsz, s);
        L.training_reset = (fari_rect){rx, L.training_row.y + (row_h - rsz) * 0.5f, rsz, rsz};
    }
    y += row_h + gap + 2.0f * s;

    L.cost_row = (fari_rect){body.x, y, body.w, row_h};
    layout_stepper_controls(L.cost_row, &m, sheet, s,
                            cat != NULL && fari_setting_double_can_reset(&cat->settings.routing_max_cost_usd),
                            cat != NULL ? cat->settings.routing_max_cost_usd.origin : FARI_ORIGIN_DEFAULT,
                            &L.cost_dec, &L.cost_val, &L.cost_inc, &L.cost_reset);

    if (m.kbd_hints) {
        L.kbd_hint = (fari_rect){body.x, body.y + body.h - 18.0f * s, body.w, 18.0f * s};
    }

    y = L.cost_row.y + L.cost_row.h + 12.0f * s;
    L.keys_group = (fari_rect){body.x, y, body.w, 18.0f * s};
    y += L.keys_group.h + 4.0f * s;
    L.keys_cols = (fari_rect){body.x, y, body.w, 0.0f};

    float list_bottom = m.kbd_hints ? (L.kbd_hint.y - 6.0f * s) : (body.y + body.h);
    L.keys_list = (fari_rect){body.x, y, body.w, fmaxf(36.0f * s, list_bottom - y)};
    L.chevron_w = 20.0f * s;

    float pad_x = sheet ? 10.0f * s : 2.0f * s;
    float col_gap = 6.0f * s;
    float usable_w = fmaxf(120.0f * s, body.w - 2.0f * pad_x - 8.0f * s);
    L.keys_col_host_w = floorf(usable_w * 0.34f);
    L.keys_col_tier_w = floorf(usable_w * 0.15f);
    L.keys_col_tier_x = body.x + pad_x + L.keys_col_host_w + col_gap;
    L.keys_col_cando_x = L.keys_col_tier_x + L.keys_col_tier_w + col_gap;
    L.keys_col_cando_w = fmaxf(40.0f * s, (body.x + body.w - pad_x - 8.0f * s) - L.keys_col_cando_x);

    float base_rh = sheet ? 40.0f * s : 38.0f * s;
    float note_rh = 15.0f * s;
    float ky = 0.0f;
    if (cat != NULL) {
        size_t n = cat->key_count;
        if (n > (size_t)FARI_MAX_KEYS) {
            n = (size_t)FARI_MAX_KEYS;
        }
        L.keys_count = n;
        for (size_t i = 0U; i < n; ++i) {
            const fari_key_record *k = &cat->keys[i];
            bool has_note = (k->missing_perm_count > 0U || k->disabled_feat_count > 0U || k->warning[0] != '\0');
            float rh = base_rh + (has_note ? note_rh : 0.0f);
            L.keys_row_y[i] = ky;
            L.keys_row_h[i] = rh;
            ky += rh;
        }
    }
    L.keys_content_h = ky;
    return L;
}

fari_settings_key_layout fari_layout_settings_key(const fari_skin *skin, float s, fari_rect body,
                                                  const fari_key_record *key, bool show_rbw_tab,
                                                  size_t store_entry_count) {
    skin = skin_or_default(skin);
    fari_settings_key_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);
    L.configured = (key != NULL && key->configured);
    L.can_unbind = fari_key_can_unbind(key);
    L.has_warning = (key != NULL && (key->warning[0] != '\0' || key->missing_perm_count > 0U));
    L.show_rbw_tab = show_rbw_tab;

    float y = body.y + 2.0f * s;
    float status_h = L.has_warning ? 48.0f * s : 32.0f * s;
    L.status_card = (fari_rect){body.x, y, body.w, status_h};
    y += status_h + 6.0f * s;

    float paste_h = 30.0f * s;
    L.btn_paste = (fari_rect){body.x, y, body.w, paste_h};
    y += paste_h + 10.0f * s;

    L.show_tier = fari_key_tier_applicable(key);
    float track_pad = sheet ? 2.0f * s : 0.0f;
    float seg_gap = sheet ? 2.0f * s : 6.0f * s;
    float seg_h = 26.0f * s;
    float inline_row_h = 30.0f * s;

    if (L.show_tier) {
        L.tier_count = 2U;
        float pill_w = 136.0f * s;
        float seg_y = y + (inline_row_h - seg_h) * 0.5f;
        float segs_x = body.x + body.w - pill_w + track_pad;
        float seg_w = (pill_w - 2.0f * track_pad - seg_gap) * 0.5f;
        L.tier_segs[0] = (fari_rect){segs_x, seg_y, seg_w, seg_h};
        L.tier_segs[1] = (fari_rect){segs_x + seg_w + seg_gap, seg_y, seg_w, seg_h};
        L.tier_group = (fari_rect){body.x, y, fmaxf(40.0f * s, (body.x + body.w - pill_w) - body.x - 10.0f * s),
                                   inline_row_h};
        y += inline_row_h + 10.0f * s;
    }

    if (show_rbw_tab) {
        float tab_pill_w = 176.0f * s;
        float tab_y = y + (inline_row_h - seg_h) * 0.5f;
        float tabs_x = body.x + body.w - tab_pill_w + track_pad;
        float tw = (tab_pill_w - 2.0f * track_pad - seg_gap) * 0.5f;
        L.store_tabs[0] = (fari_rect){tabs_x, tab_y, tw, seg_h};
        L.store_tabs[1] = (fari_rect){tabs_x + tw + seg_gap, tab_y, tw, seg_h};
        L.store_group = (fari_rect){body.x, y, fmaxf(40.0f * s, (body.x + body.w - tab_pill_w) - body.x - 10.0f * s),
                                    inline_row_h};
        y += inline_row_h + 6.0f * s;
    } else {
        L.store_group = (fari_rect){body.x, y, body.w, 18.0f * s};
        y += L.store_group.h + 4.0f * s;
    }

    float bottom_y = body.y + body.h;
    float msg_h = 16.0f * s;
    L.status_msg = (fari_rect){body.x, bottom_y - msg_h, body.w, msg_h};
    float list_bottom = L.status_msg.y - 4.0f * s;
    if (L.can_unbind) {
        float unbind_h = 28.0f * s;
        L.btn_unbind = (fari_rect){body.x, list_bottom - unbind_h, fminf(150.0f * s, body.w), unbind_h};
        list_bottom = L.btn_unbind.y - 6.0f * s;
    }

    L.store_row_h = 26.0f * s;
    L.store_content_h = (float)store_entry_count * L.store_row_h;
    L.store_list = (fari_rect){body.x, y, body.w, fmaxf(0.0f, list_bottom - y)};
    return L;
}

fari_settings_storage_layout fari_layout_settings_storage(const fari_skin *skin, float s, fari_rect body,
                                                          const fari_route_catalog *cat, fari_clear_target armed) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    fari_settings_storage_layout L = {0};
    bool sheet = settings_uses_sheet_header(skin);
    bool ios_sw = ((fari_switch_style)m.toggle == FARI_SWITCH_IOS);
    /* Liquid's card has spare height, so its two-line rows get room above and below the hint. */
    bool roomy = sheet && ios_sw;
    float pad_x = sheet ? 12.0f * s : 0.0f;
    float rsz = 20.0f * s;
    float y = body.y + 2.0f * s;

    /* 1. After a reading: group header + 3-segment control + per-level hint. */
    float keep_top = y;
    float keep_x = body.x + pad_x;
    float keep_w = fmaxf(60.0f, body.w - 2.0f * pad_x);
    if (sheet) {
        y += roomy ? 8.0f * s : 6.0f * s;
    }
    L.keep_group = (fari_rect){keep_x, y, keep_w, 17.0f * s};
    if (cat != NULL && fari_setting_str_can_reset(&cat->settings.library_keep)) {
        L.keep_reset = (fari_rect){L.keep_group.x + L.keep_group.w - rsz,
                                   L.keep_group.y + (L.keep_group.h - rsz) * 0.5f, rsz, rsz};
    }
    y += L.keep_group.h + (roomy ? 6.0f * s : 4.0f * s);

    float seg_h = sheet ? 26.0f * s : 27.0f * s;
    float seg_inset = sheet ? 2.0f * s : 0.0f;
    float seg_gap = sheet ? 2.0f * s : 6.0f * s;
    float seg_avail = fmaxf(60.0f, keep_w - 2.0f * seg_inset);
    float seg_w = (seg_avail - 2.0f * seg_gap) / 3.0f;
    for (int i = 0; i < 3; ++i) {
        L.keep_segs[i] = (fari_rect){keep_x + seg_inset + (float)i * (seg_w + seg_gap), y, seg_w, seg_h};
    }
    y += seg_h + 4.0f * s;

    const char *kval = (cat != NULL && cat->settings.library_keep.value[0] != '\0')
                           ? cat->settings.library_keep.value
                           : "everything";
    const char *khint = fari_keep_level_hint(fari_keep_level_index(kval));
    float hint_line_h = skin->type.group_note.size * s * 1.32f;
    float kh = fmaxf(15.0f * s, hint_line_h);
    if (m.header == FARI_HEADER_PROMPT && strlen(khint) > 54U) {
        kh = fmaxf(kh, 2.0f * hint_line_h);
    }
    L.keep_hint = (fari_rect){keep_x + (sheet ? 0.0f : 2.0f * s), y, fmaxf(40.0f, keep_w - (sheet ? 0.0f : 4.0f * s)),
                              kh};
    y += kh;
    if (sheet) {
        y += 6.0f * s;
        L.keep_card = (fari_rect){body.x, keep_top, body.w, y - keep_top};
    }

    /* 2. Cost and timing log toggle row. */
    y += sheet ? 6.0f * s : 6.0f * s;
    float logs_h = roomy ? 46.0f * s : 38.0f * s;
    L.logs_row = (fari_rect){body.x, y, body.w, logs_h};
    if (cat != NULL && fari_setting_bool_can_reset(&cat->settings.logs_keep)) {
        float rx = settings_switch_reset_x(skin, m, L.logs_row, rsz, s);
        L.logs_reset = (fari_rect){rx, L.logs_row.y + (L.logs_row.h - rsz) * 0.5f, rsz, rsz};
    }
    y += logs_h;

    /* 3. Space section: header + stacked bar + 3 rows + inline error slot. */
    y += sheet ? 7.0f * s : 8.0f * s;
    L.space_group = (fari_rect){body.x + (sheet ? 2.0f * s : 0.0f), y,
                                fmaxf(60.0f, body.w - (sheet ? 4.0f * s : 0.0f)), 17.0f * s};
    y += L.space_group.h + 4.0f * s;

    float space_top = y;
    float bar_x = body.x + pad_x;
    float bar_w = fmaxf(60.0f, body.w - 2.0f * pad_x);
    float bar_h = sheet ? 10.0f * s : 9.0f * s;
    if (sheet) {
        y += 7.0f * s;
    }
    L.bar_track = (fari_rect){bar_x, y, bar_w, bar_h};
    y += bar_h + (sheet ? 5.0f * s : 8.0f * s);

    float row_h = roomy ? 32.0f * s : 30.0f * s;
    L.row_lib = (fari_rect){body.x, y, body.w, row_h};
    y += row_h;
    L.row_audio = (fari_rect){body.x, y, body.w, row_h};
    y += row_h;
    L.row_prep = (fari_rect){body.x, y, body.w, row_h};
    y += row_h;
    if (sheet) {
        y += 3.0f * s;
        L.space_card = (fari_rect){body.x, space_top, body.w, y - space_top};
    }

    float btn_h = 22.0f * s;
    float btn_w_norm = sheet ? 56.0f * s : 52.0f * s;
    float btn_w_arm = sheet ? 108.0f * s : 102.0f * s;
    float btn_right = body.x + body.w - (sheet ? 12.0f * s : 2.0f * s);
    float aw = (armed == FARI_CLEAR_AUDIO) ? btn_w_arm : btn_w_norm;
    float pw = (armed == FARI_CLEAR_PREP) ? btn_w_arm : btn_w_norm;
    L.btn_clear_audio = (fari_rect){btn_right - aw, L.row_audio.y + (L.row_audio.h - btn_h) * 0.5f, aw, btn_h};
    L.btn_clear_prep = (fari_rect){btn_right - pw, L.row_prep.y + (L.row_prep.h - btn_h) * 0.5f, pw, btn_h};

    L.space_error = (fari_rect){body.x + (sheet ? 4.0f * s : 2.0f * s), y + 2.0f * s,
                                fmaxf(40.0f, body.w - (sheet ? 8.0f * s : 4.0f * s)), 15.0f * s};

    /* 4. Drop old audio: toggle + day stepper (1 to 365). */
    y += sheet ? 6.0f * s : 8.0f * s;
    float prune_h = roomy ? 46.0f * s : (sheet ? 38.0f * s : 40.0f * s);
    L.prune_row = (fari_rect){body.x, y, body.w, prune_h};

    float st_btn_w = 22.0f * s;
    float st_val_w = 72.0f * s;
    float st_h = 24.0f * s;
    float st_gap = 4.0f * s;
    float st_y = L.prune_row.y + (L.prune_row.h - st_h) * 0.5f;
    float p_right = L.prune_row.x + L.prune_row.w - (sheet ? 12.0f * s : 2.0f * s);
    bool prune_can_reset = (cat != NULL && fari_setting_int_can_reset(&cat->settings.library_prune_audio_days));

    if (ios_sw) {
        /* Liquid: label+hint left, stepper, then iOS toggle on far right. */
        float sw_x = p_right - 46.0f * s;
        float step_right = sw_x - 8.0f * s;
        L.prune_inc = (fari_rect){step_right - st_btn_w, st_y, st_btn_w, st_h};
        L.prune_val = (fari_rect){L.prune_inc.x - st_gap - st_val_w, st_y, st_val_w, st_h};
        L.prune_dec = (fari_rect){L.prune_val.x - st_gap - st_btn_w, st_y, st_btn_w, st_h};
        if (prune_can_reset) {
            L.prune_reset =
                (fari_rect){L.prune_dec.x - 4.0f * s - rsz, L.prune_row.y + (L.prune_row.h - rsz) * 0.5f, rsz, rsz};
        }
        L.prune_toggle = (fari_rect){L.prune_row.x, L.prune_row.y, L.prune_row.w, L.prune_row.h};
    } else {
        /* Leading switch on left, label+hint, stepper on right. */
        float step_right = p_right;
        if (prune_can_reset) {
            L.prune_reset = (fari_rect){step_right - rsz, L.prune_row.y + (L.prune_row.h - rsz) * 0.5f, rsz, rsz};
            step_right = L.prune_reset.x - 4.0f * s;
        }
        L.prune_inc = (fari_rect){step_right - st_btn_w, st_y, st_btn_w, st_h};
        L.prune_val = (fari_rect){L.prune_inc.x - st_gap - st_val_w, st_y, st_val_w, st_h};
        L.prune_dec = (fari_rect){L.prune_val.x - st_gap - st_btn_w, st_y, st_btn_w, st_h};
        L.prune_toggle =
            (fari_rect){L.prune_row.x, L.prune_row.y, fmaxf(40.0f, L.prune_dec.x - L.prune_row.x - 4.0f * s), prune_h};
    }
    y += prune_h;

    if (m.kbd_hints) {
        float kh_y = fmaxf(y + 6.0f * s, body.y + body.h - 18.0f * s);
        L.kbd_hint = (fari_rect){body.x, kh_y, body.w, 18.0f * s};
        y = kh_y + 18.0f * s;
    }

    L.content_h = fmaxf(0.0f, y - body.y);
    return L;
}

/* --- Hit testing --- */

static fari_hit_result hit(fari_hit_kind kind, int32_t index) {
    return (fari_hit_result){.kind = kind, .item_index = index};
}

static fari_hit_result hit_picker(const fari_hit_ctx *c, float px, float py, bool *inside) {
    *inside = false;
    if (!c->picker_open || c->picker == NULL || !fari_rect_contains(c->picker->panel, px, py)) {
        return hit(FARI_HIT_NONE, -1);
    }
    *inside = true;
    if (c->picker->search.h > 0.0f && fari_rect_contains(c->picker->search, px, py)) {
        return hit(FARI_HIT_PICKER_SEARCH, -1);
    }
    if (c->model != NULL && fari_rect_contains(c->picker->list, px, py)) {
        int32_t e = fari_picker_entry_at(c->model, py - c->picker->list.y + c->picker_scroll);
        if (e >= 0 && c->model->entries[e].kind == FARI_PICKER_ITEM) {
            return hit(FARI_HIT_ROUTE_ITEM, (int32_t)c->model->entries[e].index);
        }
    }
    return hit(FARI_HIT_PICKER_PANEL, -1);
}

static fari_hit_result hit_job(const fari_hit_ctx *c, float px, float py) {
    bool retry = (c->job_state == FARI_JOB_REFUSED || c->job_state == FARI_JOB_FAILED);
    fari_job_layout L = fari_layout_job_status_full(c->skin, c->scale, c->width, c->height, c->job_state,
                                                    c->job_error_class, c->job_cost_bypassable);
    if (retry && fari_rect_contains(L.btn_retry, px, py)) {
        return hit(L.show_bypass_cost ? FARI_HIT_BTN_BYPASS_COST : FARI_HIT_BTN_RETRY, -1);
    }
    if (retry && L.show_privacy && fari_rect_contains(L.btn_privacy, px, py)) {
        return hit(FARI_HIT_BTN_ERROR_PRIVACY, -1);
    }
    if (c->scroll_offered &&
        fari_rect_contains(fari_layout_job_offer(c->skin, c->scale, c->width, c->height, c->job_state, true).btn_scroll,
                           px, py)) {
        return hit(FARI_HIT_BTN_SCROLL, -1);
    }
    if (fari_rect_contains(L.btn_back, px, py)) {
        return hit(c->job_state == FARI_JOB_CAPTURING ? FARI_HIT_BTN_FINISH_CAPTURE : FARI_HIT_BTN_BACK_COMPOSE, -1);
    }
    if (fari_rect_contains(L.btn_close, px, py)) {
        return hit(FARI_HIT_BTN_CLOSE, -1);
    }
    return hit(FARI_HIT_DRAG, -1);
}

static fari_hit_result hit_speed(fari_rect sp, fari_rect dec, fari_rect inc, float px, float py, bool *found) {
    *found = fari_rect_contains(sp, px, py);
    if (!*found) {
        return hit(FARI_HIT_NONE, -1);
    }
    if (fari_rect_contains(dec, px, py)) {
        return hit(FARI_HIT_BTN_SPEED_DEC, -1);
    }
    if (fari_rect_contains(inc, px, py)) {
        return hit(FARI_HIT_BTN_SPEED_INC, -1);
    }
    return hit(FARI_HIT_BTN_SPEED_RESET, -1);
}

static fari_hit_result hit_playback(const fari_hit_ctx *c, float px, float py) {
    fari_playback_layout L = fari_layout_playback(c->skin, c->scale, c->width, c->height);
    if (fari_rect_contains(L.btn_close, px, py)) {
        return hit(FARI_HIT_BTN_CLOSE, -1);
    }
    if (fari_rect_contains(L.btn_play_pause, px, py)) {
        return hit(FARI_HIT_BTN_PLAY_PAUSE, -1);
    }
    bool in_speed = false;
    fari_hit_result sh = hit_speed(L.btn_speed, L.btn_speed_dec, L.btn_speed_inc, px, py, &in_speed);
    if (in_speed) {
        return sh;
    }
    if (c->has_audio && fari_rect_contains(L.progress, px, py)) {
        return hit(FARI_HIT_WAVEFORM, -1);
    }
    if (fari_rect_contains(L.label, px, py)) {
        return hit(FARI_HIT_TITLE, -1);
    }
    return hit(FARI_HIT_DRAG, -1);
}

uint32_t fari_compose_auto_height_recent(const fari_skin *skin, float s, float content_h_logical,
                                         float line_h_logical, uint32_t manual_floor_h, uint32_t output_h,
                                         size_t recent_count, bool recent_expanded) {
    return fari_compose_auto_height_steer(skin, s, content_h_logical, line_h_logical, manual_floor_h, output_h,
                                          recent_count, recent_expanded, (fari_steer_slot){0});
}

uint32_t fari_compose_auto_height_steer(const fari_skin *skin, float s, float content_h_logical, float line_h_logical,
                                        uint32_t manual_floor_h, uint32_t output_h, size_t recent_count,
                                        bool recent_expanded, fari_steer_slot steer) {
    skin = skin_or_default(skin);
    fari_skin_metrics m = metrics_for(skin, s);
    float floor_lh = skin->type.editor.size * s * 1.25f;
    float lh = (line_h_logical > 4.0f) ? fmaxf(line_h_logical, floor_lh) : (skin->type.editor.size * s * 1.35f);
    float least = 2.0f * lh;
    float most = 7.0f * lh;
    float inner_h = f_clamp(content_h_logical, least, most);
    fari_text_action_metrics tm = fari_compose_text_action_metrics(&skin->metrics, s);
    float field_pad_v = compose_field_pad_v(&m, &tm);
    float chrome = m.pad_top + m.header_h + m.header_gap + m.field_gap + m.chip_h + m.row_gap + m.btn_h +
                   m.pad_bottom + field_pad_v;
    float recent_h = 0.0f;
    size_t want = (recent_count > (size_t)FARI_MAX_RECENT_READINGS) ? (size_t)FARI_MAX_RECENT_READINGS : recent_count;
    if (want > 0U) {
        recent_metrics rm = recent_metrics_for(skin, s);
        if (recent_expanded) {
            recent_h = rm.top_gap + recent_expanded_box_h(&rm, want);
        } else {
            recent_h = rm.top_gap + rm.collapsed_h;
        }
    }
    uint32_t target_h = (uint32_t)lroundf(chrome + inner_h + recent_h);
    if (manual_floor_h > target_h) {
        target_h = manual_floor_h;
    }
    /* The line adds its own height, so opening it never squeezes the text and closing it gives the room back. */
    steer_metrics tl = steer_metrics_for(skin, &m, s);
    target_h += (uint32_t)lroundf(steer_total_h(&tl, steer));
    fari_size_bounds b = fari_mode_bounds(FARI_MODE_COMPOSE, FARI_DEFAULT_OUTPUT_W, output_h);
    if (!steer.tray) {
        /* The last of the height a short output allows is for the voice choice alone. */
        uint32_t usual = u32_max((output_h >= 400U) ? 340U : 1U, (uint32_t)((float)output_h * 0.6f));
        b.max_h = u32_min(b.max_h, u32_max(b.min_h, usual));
    }
    return u32_clamp(target_h, b.min_h, b.max_h);
}

uint32_t fari_compose_auto_height(const fari_skin *skin, float s, float content_h_logical, float line_h_logical,
                                  uint32_t manual_floor_h, uint32_t output_h) {
    return fari_compose_auto_height_recent(skin, s, content_h_logical, line_h_logical, manual_floor_h, output_h, 0U,
                                           false);
}

bool fari_drag_exceeds_threshold(double x0, double y0, double x1, double y1) {
    return hypot(x1 - x0, y1 - y0) >= 4.0;
}

int fari_player_wheel_steps(fari_ui_mode mode, bool over_speed, bool over_body, double axis_value,
                            int32_t axis_discrete) {
    int steps = 0;
    if (axis_discrete != 0) {
        steps = -axis_discrete;
    } else if (axis_value < 0.0) {
        steps = 1;
    } else if (axis_value > 0.0) {
        steps = -1;
    }
    if (mode == FARI_MODE_NOWPLAYING && !over_speed && over_body) {
        steps = -steps;
    }
    return steps;
}

int fari_player_wheel_accum_steps(double *accum, fari_ui_mode mode, bool over_speed, bool over_body, double axis_value,
                                  int32_t axis_discrete) {
    int steps = 0;
    if (axis_discrete != 0) {
        if (accum != NULL) {
            *accum = 0.0;
        }
        steps = -axis_discrete;
    } else if (accum != NULL && isfinite(axis_value) && axis_value != 0.0) {
        if (*accum != 0.0 && ((*accum > 0.0) != (axis_value > 0.0))) {
            *accum = 0.0;
        }
        *accum += axis_value;
        int whole = (int)(*accum / FARI_WHEEL_DETENT_VALUE);
        *accum -= (double)whole * FARI_WHEEL_DETENT_VALUE;
        steps = -whole;
    } else if (axis_value < 0.0) {
        steps = 1;
    } else if (axis_value > 0.0) {
        steps = -1;
    }
    if (mode == FARI_MODE_NOWPLAYING && !over_speed && over_body) {
        steps = -steps;
    }
    return steps;
}

static fari_hit_result hit_nowplaying(const fari_hit_ctx *c, float px, float py) {
    fari_nowplaying_layout L =
        fari_layout_nowplaying_offer(c->skin, c->scale, c->width, c->height, c->footer_badge, c->facts,
                                     c->scroll_offered);
    if (c->picture_shown) {
        fari_nowplaying_add_picture(&L, c->scale);
    }
    if (fari_rect_contains(L.btn_picture, px, py)) {
        return hit(FARI_HIT_BTN_PICTURE, -1);
    }
    if (fari_rect_contains(L.btn_close, px, py)) {
        return hit(FARI_HIT_BTN_CLOSE, -1);
    }
    if (fari_rect_contains(L.btn_play_pause, px, py)) {
        return hit(FARI_HIT_BTN_PLAY_PAUSE, -1);
    }
    if (fari_rect_contains(L.btn_new, px, py)) {
        return hit(FARI_HIT_BTN_NEW, -1);
    }
    if (fari_rect_contains(L.btn_scroll, px, py)) {
        return hit(FARI_HIT_BTN_SCROLL, -1);
    }
    if (fari_rect_contains(L.title, px, py)) {
        return hit(FARI_HIT_TITLE, -1);
    }
    if (c->voice_acted) {
        if (fari_rect_contains(L.btn_undo, px, py)) {
            return hit(FARI_HIT_VOICE_UNDO, -1);
        }
    } else if (fari_rect_contains(L.btn_keep, px, py)) {
        return hit(FARI_HIT_VOICE_KEEP, -1);
    } else if (fari_rect_contains(L.btn_avoid, px, py)) {
        return hit(FARI_HIT_VOICE_AVOID, -1);
    }
    if (c->forget_visible && fari_rect_contains(L.btn_forget, px, py)) {
        return hit(FARI_HIT_BTN_FORGET, -1);
    }
    bool in_speed = false;
    fari_hit_result sh = hit_speed(L.btn_speed, L.btn_speed_dec, L.btn_speed_inc, px, py, &in_speed);
    if (in_speed) {
        return sh;
    }
    if (c->has_audio && fari_rect_contains(L.progress, px, py)) {
        return hit(FARI_HIT_WAVEFORM, -1);
    }
    return hit(FARI_HIT_DRAG, -1);
}

fari_hit_result fari_hit_test(const fari_hit_ctx *c, float px, float py) {
    if (c == NULL) {
        return hit(FARI_HIT_NONE, -1);
    }
    if (c->mode == FARI_MODE_COMPOSE) {
        bool in_picker = false;
        fari_hit_result ph = hit_picker(c, px, py, &in_picker);
        if (in_picker) {
            return ph;
        }
    }
    float width = c->width;
    float height = c->height;
    if (px < 0.0f || py < 0.0f || px >= width || py >= height) {
        return hit(FARI_HIT_NONE, -1);
    }

    /* Bounded resize handles on right/bottom edges and bottom-right corner in Compose / Customize. */
    if (fari_mode_is_resizable(c->mode)) {
        const float corner = 14.0f;
        const float edge = 7.0f;
        if (px >= width - corner && py >= height - corner) {
            return hit(FARI_HIT_RESIZE_CORNER, -1);
        }
        if (px >= width - edge) {
            return hit(FARI_HIT_RESIZE_RIGHT, -1);
        }
        if (py >= height - edge) {
            return hit(FARI_HIT_RESIZE_BOTTOM, -1);
        }
    }

    if (c->mode == FARI_MODE_COMPOSE) {
        fari_compose_layout L = fari_layout_compose_steer(c->skin, c->scale, width, height, c->has_audio,
                                                          c->recent_count, c->recent_expanded, c->steer);
        fari_compose_add_capture(c->skin, c->scale, c->scroll_offered, c->picture_shown, &L);
        if (!c->picker_open) {
            if (fari_rect_contains(L.btn_text_scroll, px, py)) {
                return hit(FARI_HIT_BTN_SCROLL, -1);
            }
            if (fari_rect_contains(L.btn_text_picture, px, py)) {
                return hit(FARI_HIT_BTN_PICTURE, -1);
            }
            if (c->undo_visible && fari_rect_contains(L.btn_undo, px, py)) {
                return hit(FARI_HIT_BTN_UNDO, -1);
            }
            if (fari_rect_contains(L.btn_text_steer, px, py)) {
                return hit(FARI_HIT_BTN_TEXT_STEER, -1);
            }
            if (fari_rect_contains(L.btn_text_ghost, px, py)) {
                return hit(FARI_HIT_BTN_TEXT_GHOST, -1);
            }
            if (fari_rect_contains(L.btn_text_paste, px, py)) {
                return hit(FARI_HIT_BTN_TEXT_PASTE, -1);
            }
            if (fari_rect_contains(L.btn_text_select_all, px, py)) {
                return hit(FARI_HIT_BTN_TEXT_SELECT_ALL, -1);
            }
            if (fari_rect_contains(L.btn_text_clear, px, py)) {
                return hit(FARI_HIT_BTN_TEXT_CLEAR, -1);
            }
        }
        if (fari_rect_contains(L.text_area, px, py)) {
            return hit(FARI_HIT_TEXT_AREA, -1);
        }
        if (fari_rect_contains(L.btn_steer_voice, px, py)) {
            return hit(FARI_HIT_STEER_VOICE, -1);
        }
        if (fari_rect_contains(L.btn_steer_clear, px, py)) {
            return hit(FARI_HIT_STEER_CLEAR, -1);
        }
        if (fari_rect_contains(L.steer_box, px, py)) {
            for (int32_t i = 0; i < (int32_t)FARI_STEER_VOICES; ++i) {
                if (fari_rect_contains(L.steer_who[i], px, py)) {
                    return hit(FARI_HIT_STEER_WHO, i);
                }
            }
            if (c->accent_choices != NULL && fari_rect_contains(L.steer_accents, px, py)) {
                fari_rect pills[FARI_MAX_ACCENTS + 3];
                (void)fari_layout_accent_strip(c->skin, c->scale, L.steer_accents, c->accent_choices, c->accent_scroll,
                                               pills);
                for (size_t i = 0U; i < c->accent_choices->count; ++i) {
                    if (fari_rect_contains(pills[i], px, py)) {
                        return hit(FARI_HIT_STEER_ACCENT, (int32_t)i);
                    }
                }
            }
            bool below = L.steer_who[0].h > 0.0f && py >= L.steer_who[0].y;
            return hit(below ? FARI_HIT_STEER_TRAY : FARI_HIT_STEER_TEXT, -1);
        }
        if (fari_rect_contains(L.btn_speak, px, py)) {
            return hit(FARI_HIT_BTN_SPEAK, -1);
        }
        if (fari_rect_contains(L.btn_region, px, py)) {
            return hit(FARI_HIT_BTN_REGION, -1);
        }
        if (c->picker_open && c->chip_widened) {
            fari_rect chip_row = {
                L.route_picker.x,
                L.route_picker.y,
                (L.prep_toggle.x + L.prep_toggle.w) - L.route_picker.x,
                L.route_picker.h,
            };
            if (fari_rect_contains(chip_row, px, py)) {
                return hit(FARI_HIT_ROUTE_PICKER, -1);
            }
        }
        if (fari_rect_contains(L.route_picker, px, py)) {
            return hit(FARI_HIT_ROUTE_PICKER, -1);
        }
        if (fari_rect_contains(L.prep_switch, px, py)) {
            return hit(FARI_HIT_PREP_TOGGLE, -1);
        }
        if (fari_rect_contains(L.prep_label, px, py)) {
            return hit(FARI_HIT_PREP_SETTINGS, -1);
        }
        if (fari_rect_contains(L.prep_toggle, px, py)) {
            return hit(FARI_HIT_PREP_TOGGLE, -1);
        }
        if (L.recent_visible) {
            if (fari_rect_contains(L.recent_toggle, px, py)) {
                return hit(FARI_HIT_RECENT_TOGGLE, -1);
            }
            if (L.recent_expanded) {
                for (size_t i = 0U; i < L.recent_shown; ++i) {
                    if (fari_rect_contains(fari_recent_delete_rect(L.recent_rows[i], c->scale), px, py)) {
                        return hit(FARI_HIT_RECENT_DELETE, (int32_t)i);
                    }
                    if (fari_rect_contains(L.recent_rows[i], px, py)) {
                        return hit(FARI_HIT_RECENT_ROW, (int32_t)i);
                    }
                }
            }
        }
        if (fari_rect_contains(L.btn_customize, px, py)) {
            return hit(FARI_HIT_BTN_CUSTOMIZE, -1);
        }
        if (c->has_audio && fari_rect_contains(L.btn_back_playback, px, py)) {
            return hit(FARI_HIT_BTN_BACK_PLAYBACK, -1);
        }
        if (fari_rect_contains(L.btn_close, px, py)) {
            return hit(FARI_HIT_BTN_CLOSE, -1);
        }
        return hit(FARI_HIT_DRAG, -1);
    }

    if (c->mode == FARI_MODE_PLAYBACK) {
        if (c->job_state == FARI_JOB_LOADING || c->job_state == FARI_JOB_CAPTURING ||
            c->job_state == FARI_JOB_REFUSED || c->job_state == FARI_JOB_FAILED) {
            return hit_job(c, px, py);
        }
        return hit_playback(c, px, py);
    }

    if (c->mode == FARI_MODE_NOWPLAYING) {
        return hit_nowplaying(c, px, py);
    }

    if (c->mode == FARI_MODE_SETTINGS) {
        bool in_drill = (c->settings_sub != FARI_SETTINGS_SUB_NONE);
        fari_settings_header_layout H = fari_layout_settings_header(c->skin, c->scale, width, height, c->settings_tab,
                                                                    c->has_back, in_drill);
        if (fari_rect_contains(H.btn_back, px, py)) {
            return hit(FARI_HIT_BTN_BACK, -1);
        }
        if (!in_drill) {
            for (int32_t i = 0; i < (int32_t)FARI_SETTINGS_TAB_COUNT; ++i) {
                if (fari_rect_contains(H.tabs[i], px, py)) {
                    return hit(FARI_HIT_SETTINGS_TAB, i);
                }
            }
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_OUTPUT) {
            fari_capture_choice_layout C = fari_layout_capture_choice(c->skin, c->scale, H.body, c->catalog);
            if (fari_rect_contains(C.reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_REGION_THEN);
            }
            for (int32_t i = 0; i < 2; ++i) {
                if (fari_rect_contains(C.segs[i], px, py)) {
                    return hit(FARI_HIT_SETTINGS_CAPTURE_THEN, i);
                }
                if (C.next_applies && fari_rect_contains(C.next_segs[i], px, py)) {
                    return hit(FARI_HIT_SETTINGS_CAPTURE_NEXT, i);
                }
            }
            if (fari_rect_contains(C.next_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_REGION_NEXT);
            }
            if (c->reader_button && fari_rect_contains(C.reader_btn, px, py)) {
                return hit(FARI_HIT_SETTINGS_TEXT_READER, -1);
            }
            fari_sink_layout layout = fari_layout_sinks(C.outputs, c->scale, c->output_rows, c->settings_scroll);
            if (fari_rect_contains(layout.list, px, py)) {
                int32_t i = (int32_t)((py - layout.list.y + layout.scroll) / layout.row_h);
                if (i >= 0 && (size_t)i < c->output_rows) {
                    return hit(FARI_HIT_SETTINGS_OUTPUT, i);
                }
            }
            return hit(FARI_HIT_NONE, -1);
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_APPEARANCE) {
            fari_customize_layout L = fari_layout_customize(c->skin, c->scale, width, height, c->has_back);
            for (int32_t i = 0; i < (int32_t)FARI_SKIN_COUNT; ++i) {
                if (fari_rect_contains(L.skins[i], px, py)) {
                    return hit(FARI_HIT_SKIN, i);
                }
            }
            for (int32_t i = 0; i < (int32_t)FARI_THEME_MODE_COUNT; ++i) {
                if (fari_rect_contains(L.theme_modes[i], px, py)) {
                    return hit(FARI_HIT_THEME_MODE, i);
                }
            }
            for (int32_t i = 0; i <= (int32_t)FARI_ACCENT_COUNT; ++i) {
                if (fari_rect_contains(L.accents[i], px, py)) {
                    return hit(FARI_HIT_ACCENT, i);
                }
            }
            if (fari_rect_contains(L.slider_opacity, px, py)) {
                return hit(FARI_HIT_SLIDER_OPACITY, -1);
            }
            if (fari_rect_contains(L.slider_scale, px, py)) {
                return hit(FARI_HIT_SLIDER_SCALE, -1);
            }
            if (fari_rect_contains(L.slider_radius, px, py)) {
                return hit(FARI_HIT_SLIDER_RADIUS, -1);
            }
            if (fari_rect_contains(L.btn_reset_defaults, px, py)) {
                return hit(FARI_HIT_BTN_RESET_DEFAULTS, -1);
            }
            return hit(FARI_HIT_DRAG, -1);
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_PREP) {
            if (c->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
                fari_settings_entry_layout E = fari_layout_settings_entry(
                    c->skin, c->scale, H.body, c->catalog, c->settings_entry_idx, c->settings_prov_count);
                if (E.has_providers && fari_rect_contains(E.prov_list, px, py)) {
                    float ly = py - E.prov_list.y + c->settings_prov_scroll;
                    int32_t r = (E.prov_row_h > 0.0f) ? (int32_t)floorf(ly / E.prov_row_h) : -1;
                    if (r >= 0 && (size_t)r < c->settings_prov_count) {
                        return hit(FARI_HIT_SETTINGS_PROVIDER, r);
                    }
                    if (r >= 0 && (size_t)r == c->settings_prov_count) {
                        return hit(FARI_HIT_SETTINGS_PROVIDER, -1);
                    }
                }
                for (int32_t i = 0; i < 3; ++i) {
                    if (fari_rect_contains(E.effort_segs[i], px, py)) {
                        return hit(FARI_HIT_SETTINGS_EFFORT, i);
                    }
                }
                if (fari_rect_contains(E.sw_enabled, px, py)) {
                    return hit(FARI_HIT_SETTINGS_ENTRY_ENABLED, -1);
                }
                if (fari_rect_contains(E.sw_fallback_reset, px, py)) {
                    return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_PREP_FALLBACK);
                }
                if (fari_rect_contains(E.sw_fallback, px, py)) {
                    return hit(FARI_HIT_SETTINGS_USE_FALLBACK, -1);
                }
                if (E.is_custom) {
                    if (fari_rect_contains(E.btn_remove, px, py)) {
                        return hit(FARI_HIT_SETTINGS_REMOVE_ENTRY, -1);
                    }
                } else if (fari_rect_contains(E.sw_hide, px, py)) {
                    return hit(FARI_HIT_SETTINGS_HIDE_ENTRY, -1);
                }
                return hit(FARI_HIT_DRAG, -1);
            }
            if (c->settings_sub == FARI_SETTINGS_SUB_ADD) {
                fari_settings_add_layout A =
                    fari_layout_settings_add(c->skin, c->scale, H.body, c->catalog, c->settings_add_backend);
                if (fari_rect_contains(A.backend_list, px, py) && A.avail_count > 0U && A.backend_cols > 0U) {
                    float gap = 6.0f * c->scale;
                    size_t cols = A.backend_cols;
                    float col_w = (A.backend_list.w - gap * (float)(cols - 1U)) / (float)cols;
                    int col = (int)floorf((px - A.backend_list.x) / (col_w + gap));
                    if (col < 0) {
                        col = 0;
                    }
                    if ((size_t)col >= cols) {
                        col = (int)cols - 1;
                    }
                    int row = (int)floorf((py - A.backend_list.y) / (A.backend_row_h + 4.0f * c->scale));
                    if (row >= 0) {
                        size_t idx = (size_t)row * cols + (size_t)col;
                        if (idx < A.avail_count) {
                            return hit(FARI_HIT_SETTINGS_ADD_BACKEND, A.avail_backends[idx]);
                        }
                    }
                }
                if (fari_rect_contains(A.model_input, px, py)) {
                    return hit(FARI_HIT_SETTINGS_ADD_MODEL_INPUT, -1);
                }
                if (fari_rect_contains(A.model_list, px, py) && A.suggestion_count > 0U) {
                    float max_s = fmaxf(0.0f, (float)A.suggestion_count * A.model_row_h - A.model_list.h);
                    float ly = py - A.model_list.y + f_clamp(c->settings_scroll, 0.0f, max_s);
                    int32_t r = (A.model_row_h > 0.0f) ? (int32_t)floorf(ly / A.model_row_h) : -1;
                    if (r >= 0 && (size_t)r < A.suggestion_count) {
                        return hit(FARI_HIT_SETTINGS_ADD_SUGGESTION, r);
                    }
                }
                for (int32_t i = 0; i < 3; ++i) {
                    if (fari_rect_contains(A.effort_segs[i], px, py)) {
                        return hit(FARI_HIT_SETTINGS_ADD_EFFORT, i);
                    }
                }
                if (fari_rect_contains(A.btn_save, px, py)) {
                    return hit(FARI_HIT_SETTINGS_ADD_SUBMIT, -1);
                }
                return hit(FARI_HIT_DRAG, -1);
            }
            fari_settings_prep_layout P =
                fari_layout_settings_prep(c->skin, c->scale, H.body, c->catalog, c->settings_show_hidden);
            if (fari_rect_contains(P.sw_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_PREP_ENABLED);
            }
            if (fari_rect_contains(P.sw_row, px, py)) {
                return hit(FARI_HIT_SETTINGS_PREP_ENABLED, -1);
            }
            if (fari_rect_contains(P.entry_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_PREP_ENTRY);
            }
            if (fari_rect_contains(P.list, px, py) && P.visible_count > 0U && P.row_h > 0.0f) {
                float max_s = fmaxf(0.0f, P.content_h - P.list.h);
                float ly = py - P.list.y + f_clamp(c->settings_scroll, 0.0f, max_s);
                int32_t row = (int32_t)floorf(ly / P.row_h);
                if (row >= 0 && (size_t)row < P.visible_count) {
                    int32_t ei = P.visible_indices[row];
                    bool scroll = P.content_h > P.list.h + 1.0f;
                    float right = P.list.x + P.list.w - (scroll ? 8.0f * c->scale : 0.0f);
                    if (px >= right - P.chevron_w) {
                        return hit(FARI_HIT_SETTINGS_ENTRY_DETAIL, ei);
                    }
                    if (c->catalog != NULL && ei >= 0 && (size_t)ei < c->catalog->prep_entry_count &&
                        c->catalog->prep_entries[ei].hidden && px >= right - P.chevron_w - P.unhide_w) {
                        return hit(FARI_HIT_SETTINGS_ENTRY_UNHIDE, ei);
                    }
                    return hit(FARI_HIT_SETTINGS_ENTRY_SELECT, ei);
                }
            }
            if (fari_rect_contains(P.btn_add, px, py)) {
                return hit(FARI_HIT_SETTINGS_ADD_MODEL, -1);
            }
            if (fari_rect_contains(P.btn_hidden, px, py)) {
                return hit(FARI_HIT_SETTINGS_SHOW_HIDDEN, -1);
            }
            return hit(FARI_HIT_DRAG, -1);
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_SPEECH) {
            if (c->settings_sub == FARI_SETTINGS_SUB_CAST) {
                fari_settings_cast_layout C =
                    fari_layout_settings_cast(c->skin, c->scale, H.body, c->catalog, c->settings_cast_family);
                if (C.active_family_count > 1U) {
                    for (size_t i = 0U; i < C.active_family_count; ++i) {
                        if (fari_rect_contains(C.fam_segs[i], px, py)) {
                            return hit(FARI_HIT_SETTINGS_CAST_FAMILY, (int32_t)i);
                        }
                    }
                }
                if (fari_rect_contains(C.list, px, py)) {
                    float max_s = fmaxf(0.0f, C.content_h - C.list.h);
                    float scroll = fmaxf(0.0f, fminf(max_s, c->settings_scroll));
                    float lx = px - C.list.x;
                    float ly = py - C.list.y + scroll;
                    if (C.has_last_reading) {
                        for (size_t i = 0U; i < C.last_count; ++i) {
                            if (fari_rect_contains(C.last_rows[i], lx, ly)) {
                                return hit(FARI_HIT_SETTINGS_CAST_SPEAKER, (int32_t)i);
                            }
                        }
                    }
                    for (size_t i = 0U; i < C.pinned_count; ++i) {
                        if (fari_rect_contains(C.pinned_rows[i], lx, ly)) {
                            return hit(FARI_HIT_SETTINGS_CAST_PINNED_SPEAKER, C.pinned_indices[i]);
                        }
                    }
                }
                return hit(FARI_HIT_DRAG, -1);
            }
            if (c->settings_sub == FARI_SETTINGS_SUB_VOICE) {
                fari_settings_voice_layout VL = fari_layout_settings_voice(
                    c->skin, c->scale, H.body, c->catalog, c->settings_cast_family, c->settings_cast_speaker);
                if (fari_rect_contains(VL.list, px, py) && VL.row_h > 0.0f) {
                    float scroll = fari_settings_voice_clamp_scroll(&VL, c->settings_scroll);
                    float ly = py - VL.list.y + scroll;
                    int32_t vi = fari_settings_voice_at_row(&VL, (size_t)fmaxf(0.0f, floorf(ly / VL.row_h)));
                    if (fari_settings_voice_pickable(&VL, vi)) {
                        if (vi >= 0 && fari_rect_contains(fari_settings_voice_preview_rect(&VL, c->skin, c->scale,
                                                                                          (size_t)vi, scroll),
                                                          px, py)) {
                            return hit(FARI_HIT_SETTINGS_VOICE_PREVIEW, vi);
                        }
                        return hit(FARI_HIT_SETTINGS_VOICE_PICK, vi);
                    }
                }
                return hit(FARI_HIT_DRAG, -1);
            }
            fari_settings_speech_layout S = fari_layout_settings_speech_view(
                c->skin, c->scale, H.body, c->catalog, c->speech_view);
            if (c->settings_fallback_open && fari_rect_contains(S.picker_panel, px, py)) {
                if (fari_rect_contains(S.picker_list, px, py) && S.picker_row_h > 0.0f) {
                    float ly = py - S.picker_list.y + c->settings_scroll;
                    int32_t row = (int32_t)floorf(ly / S.picker_row_h);
                    if (row == 0) {
                        return hit(FARI_HIT_SETTINGS_FALLBACK_ITEM, -1);
                    }
                    if (row > 0 && (size_t)(row - 1) < S.cloud_count) {
                        return hit(FARI_HIT_SETTINGS_FALLBACK_ITEM, S.cloud_routes[row - 1]);
                    }
                }
                return hit(FARI_HIT_SETTINGS_FALLBACK_PANEL, -1);
            }
            float scroll = c->settings_fallback_open ? S.fallback_scroll : 0.0f;
            if (!c->settings_fallback_open && S.content_h > H.body.h + 1.0f) {
                float max_s = fmaxf(0.0f, S.content_h - H.body.h);
                scroll = fmaxf(0.0f, fminf(max_s, c->settings_scroll));
            }
            if (!fari_rect_contains(H.body, px, py)) {
                return hit(FARI_HIT_DRAG, -1);
            }
            float sy = py + scroll;
            if (fari_rect_contains(S.route_reset, px, sy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_FALLBACK_ROUTE);
            }
            if (fari_rect_contains(S.route_chip, px, sy)) {
                return hit(FARI_HIT_SETTINGS_FALLBACK_ROUTE, -1);
            }
            if (fari_rect_contains(S.kokoro_reset, px, sy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_LOCAL_FALLBACK);
            }
            if (fari_rect_contains(S.kokoro_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_LOCAL_FALLBACK, -1);
            }
            if (fari_rect_contains(S.expr_reset, px, sy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_EXPRESSION);
            }
            for (int32_t i = 0; i < 3; ++i) {
                if (fari_rect_contains(S.expr_segs[i], px, sy)) {
                    return hit(FARI_HIT_SETTINGS_EXPRESSION, i);
                }
            }
            const fari_settings_voices_layout *V = &S.voices;
            for (int32_t i = 0; i < 3; ++i) {
                if (fari_rect_contains(V->choice_segs[i], px, sy)) {
                    return hit(FARI_HIT_SETTINGS_VOICE_CHOICE, i);
                }
            }
            if (fari_rect_contains(V->home_voice_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_DEFAULT_VOICE, 0);
            }
            if (fari_rect_contains(V->gender_dec, px, sy)) {
                return hit(FARI_HIT_SETTINGS_GENDER, 0);
            }
            if (fari_rect_contains(V->gender_inc, px, sy) || fari_rect_contains(V->gender_val, px, sy)) {
                return hit(FARI_HIT_SETTINGS_GENDER, 1);
            }
            if (fari_rect_contains(V->avoided_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_AVOIDED, -1);
            }
            for (size_t i = 0U; i < V->avoided_shown; ++i) {
                if (fari_rect_contains(V->allow_btns[i], px, sy)) {
                    return hit(FARI_HIT_SETTINGS_ALLOW, (int32_t)i);
                }
            }
            if (fari_rect_contains(V->per_model_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_PER_MODEL, -1);
            }
            if (fari_rect_contains(V->accent_dec, px, sy)) {
                return hit(FARI_HIT_SETTINGS_ACCENT, 0);
            }
            if (fari_rect_contains(V->accent_inc, px, sy) || fari_rect_contains(V->accent_val, px, sy)) {
                return hit(FARI_HIT_SETTINGS_ACCENT, 1);
            }
            for (size_t i = 0U; V->fam_count > 1U && i < V->fam_count; ++i) {
                if (fari_rect_contains(V->fam_segs[i], px, sy)) {
                    return hit(FARI_HIT_SETTINGS_VOICES_FAMILY, (int32_t)i);
                }
            }
            if (fari_rect_contains(V->voice_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_DEFAULT_VOICE, 1);
            }
            if (fari_rect_contains(V->fam_accent_dec, px, sy)) {
                return hit(FARI_HIT_SETTINGS_FAMILY_ACCENT, 0);
            }
            if (fari_rect_contains(V->fam_accent_inc, px, sy) || fari_rect_contains(V->fam_accent_val, px, sy)) {
                return hit(FARI_HIT_SETTINGS_FAMILY_ACCENT, 1);
            }
            if (fari_rect_contains(S.cast_row, px, sy)) {
                return hit(FARI_HIT_SETTINGS_CAST_OPEN, -1);
            }
            if (S.has_sfx_key) {
                if (fari_rect_contains(S.sfx_reset, px, sy)) {
                    return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_SOUND_EFFECTS);
                }
                if (fari_rect_contains(S.sfx_row, px, sy)) {
                    return hit(FARI_HIT_SETTINGS_SOUND_EFFECTS, -1);
                }
            }
            if (fari_rect_contains(S.horizon_reset, px, sy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_HORIZON_SECONDS);
            }
            if (fari_rect_contains(S.horizon_dec, px, sy)) {
                return hit(FARI_HIT_SETTINGS_HORIZON_DEC, -1);
            }
            if (fari_rect_contains(S.horizon_inc, px, sy)) {
                return hit(FARI_HIT_SETTINGS_HORIZON_INC, -1);
            }
            if (fari_rect_contains(S.in_flight_reset, px, sy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_SPEECH_MAX_IN_FLIGHT);
            }
            if (fari_rect_contains(S.in_flight_dec, px, sy)) {
                return hit(FARI_HIT_SETTINGS_IN_FLIGHT_DEC, -1);
            }
            if (fari_rect_contains(S.in_flight_inc, px, sy)) {
                return hit(FARI_HIT_SETTINGS_IN_FLIGHT_INC, -1);
            }
            return hit(FARI_HIT_DRAG, -1);
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_PRIVACY) {
            if (c->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
                const fari_key_record *key = (c->catalog != NULL && c->settings_key_idx >= 0 &&
                                              (size_t)c->settings_key_idx < c->catalog->key_count)
                                                 ? &c->catalog->keys[c->settings_key_idx]
                                                 : NULL;
                fari_settings_key_layout K = fari_layout_settings_key(
                    c->skin, c->scale, H.body, key, c->settings_key_show_rbw, c->settings_key_store_count);
                if (fari_rect_contains(K.btn_paste, px, py)) {
                    return hit(FARI_HIT_SETTINGS_KEY_PASTE, -1);
                }
                if (K.configured && K.show_tier) {
                    for (int32_t i = 0; i < (int32_t)K.tier_count; ++i) {
                        if (fari_rect_contains(K.tier_segs[i], px, py)) {
                            return hit(FARI_HIT_SETTINGS_KEY_TIER, i);
                        }
                    }
                }
                if (K.show_rbw_tab) {
                    for (int32_t i = 0; i < 2; ++i) {
                        if (fari_rect_contains(K.store_tabs[i], px, py)) {
                            return hit(FARI_HIT_SETTINGS_KEY_STORE_TAB, i);
                        }
                    }
                }
                if (fari_rect_contains(K.store_list, px, py) && c->settings_key_store_count > 0U &&
                    K.store_row_h > 0.0f) {
                    float max_s = fmaxf(0.0f, K.store_content_h - K.store_list.h);
                    float scroll = f_clamp(c->settings_key_store_scroll, 0.0f, max_s);
                    float ly = py - K.store_list.y + scroll;
                    int32_t r = (int32_t)floorf(ly / K.store_row_h);
                    if (r >= 0 && (size_t)r < c->settings_key_store_count) {
                        return hit(FARI_HIT_SETTINGS_KEY_STORE_ENTRY, r);
                    }
                }
                if (K.can_unbind && fari_rect_contains(K.btn_unbind, px, py)) {
                    return hit(FARI_HIT_SETTINGS_KEY_UNBIND, -1);
                }
                return hit(FARI_HIT_DRAG, -1);
            }
            fari_settings_privacy_layout V = fari_layout_settings_privacy(c->skin, c->scale, H.body, c->catalog);
            if (fari_rect_contains(V.zdr_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_ROUTING_ZDR);
            }
            if (fari_rect_contains(V.zdr_row, px, py)) {
                return hit(FARI_HIT_SETTINGS_ZDR, -1);
            }
            if (fari_rect_contains(V.training_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_ROUTING_TRAINING);
            }
            if (fari_rect_contains(V.training_row, px, py)) {
                return hit(FARI_HIT_SETTINGS_TRAINING, -1);
            }
            if (fari_rect_contains(V.cost_reset, px, py)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_ROUTING_MAX_COST);
            }
            if (fari_rect_contains(V.cost_dec, px, py)) {
                return hit(FARI_HIT_SETTINGS_COST_DEC, -1);
            }
            if (fari_rect_contains(V.cost_inc, px, py)) {
                return hit(FARI_HIT_SETTINGS_COST_INC, -1);
            }
            if (fari_rect_contains(V.keys_list, px, py) && V.keys_count > 0U) {
                float max_s = fmaxf(0.0f, V.keys_content_h - V.keys_list.h);
                float scroll = f_clamp(c->settings_scroll, 0.0f, max_s);
                float ly = py - V.keys_list.y + scroll;
                for (size_t i = 0U; i < V.keys_count; ++i) {
                    if (ly >= V.keys_row_y[i] && ly < V.keys_row_y[i] + V.keys_row_h[i]) {
                        return hit(FARI_HIT_SETTINGS_KEY_ROW, (int32_t)i);
                    }
                }
            }
            return hit(FARI_HIT_DRAG, -1);
        }

        if (c->settings_tab == FARI_SETTINGS_TAB_STORAGE) {
            fari_settings_storage_layout ST =
                fari_layout_settings_storage(c->skin, c->scale, H.body, c->catalog, c->settings_clear_armed);
            float max_s = fmaxf(0.0f, ST.content_h - H.body.h);
            float sc = (ST.content_h > H.body.h + 1.0f) ? f_clamp(c->settings_scroll, 0.0f, max_s) : 0.0f;
            float qy = py + sc;
            if (!fari_rect_contains(H.body, px, py)) {
                return hit(FARI_HIT_DRAG, -1);
            }
            if (fari_rect_contains(ST.keep_reset, px, qy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_LIBRARY_KEEP);
            }
            for (int32_t i = 0; i < 3; ++i) {
                if (fari_rect_contains(ST.keep_segs[i], px, qy)) {
                    return hit(FARI_HIT_SETTINGS_KEEP, i);
                }
            }
            if (fari_rect_contains(ST.logs_reset, px, qy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_LOGS_KEEP);
            }
            if (fari_rect_contains(ST.logs_row, px, qy)) {
                return hit(FARI_HIT_SETTINGS_LOGS_KEEP, -1);
            }
            if (fari_rect_contains(ST.btn_clear_audio, px, qy)) {
                return hit(FARI_HIT_SETTINGS_CLEAR_AUDIO, -1);
            }
            if (fari_rect_contains(ST.btn_clear_prep, px, qy)) {
                return hit(FARI_HIT_SETTINGS_CLEAR_PREP, -1);
            }
            if (fari_rect_contains(ST.prune_reset, px, qy)) {
                return hit(FARI_HIT_SETTINGS_RESET, (int32_t)FARI_SETKEY_LIBRARY_PRUNE_AUDIO_DAYS);
            }
            if (fari_rect_contains(ST.prune_dec, px, qy)) {
                return hit(FARI_HIT_SETTINGS_PRUNE_DEC, -1);
            }
            if (fari_rect_contains(ST.prune_inc, px, qy)) {
                return hit(FARI_HIT_SETTINGS_PRUNE_INC, -1);
            }
            if (fari_rect_contains(ST.prune_val, px, qy)) {
                return hit(FARI_HIT_DRAG, -1);
            }
            if (fari_rect_contains(ST.prune_toggle, px, qy)) {
                return hit(FARI_HIT_SETTINGS_PRUNE_TOGGLE, -1);
            }
            return hit(FARI_HIT_DRAG, -1);
        }
        return hit(FARI_HIT_DRAG, -1);
    }
    return hit(FARI_HIT_DRAG, -1);
}

fari_rect fari_recent_delete_rect(fari_rect row, float s) {
    float w = fminf(36.0f * s, row.w);
    return (fari_rect){row.x + row.w - w, row.y, w, row.h};
}

fari_cursor_hint fari_cursor_for_hit(fari_hit_kind kind, bool dragging) {
    if (dragging) {
        return FARI_CURSOR_GRABBING;
    }
    switch (kind) {
    case FARI_HIT_NONE:
        return FARI_CURSOR_DEFAULT;
    case FARI_HIT_DRAG:
        return FARI_CURSOR_GRAB;
    case FARI_HIT_TEXT_AREA:
    case FARI_HIT_STEER_TEXT:
    case FARI_HIT_SETTINGS_ADD_MODEL_INPUT:
        return FARI_CURSOR_TEXT;
    case FARI_HIT_RESIZE_RIGHT:
        return FARI_CURSOR_EW_RESIZE;
    case FARI_HIT_RESIZE_BOTTOM:
        return FARI_CURSOR_NS_RESIZE;
    case FARI_HIT_RESIZE_CORNER:
        return FARI_CURSOR_NWSE_RESIZE;
    default:
        return FARI_CURSOR_POINTER;
    }
}

float fari_slider_value_from_x(fari_rect track, float px, float min_val, float max_val) {
    if (track.w <= 0.0f) {
        return min_val;
    }
    float t = f_clamp((px - track.x) / track.w, 0.0f, 1.0f);
    return min_val + t * (max_val - min_val);
}

double fari_speed_clamp(double speed) {
    if (!isfinite(speed)) {
        return 1.0;
    }
    if (speed < 0.25) {
        return 0.25;
    }
    if (speed > 4.0) {
        return 4.0;
    }
    return speed;
}

double fari_speed_snap(double speed) {
    double clamped = fari_speed_clamp(speed);
    double snapped = round(clamped * 20.0) / 20.0;
    return fari_speed_clamp(snapped);
}

double fari_speed_cycle(double speed) {
    static const double presets[] = {1.0, 1.25, 1.5, 2.0, 0.75};
    const size_t n = sizeof presets / sizeof presets[0];
    for (size_t i = 0U; i < n; ++i) {
        if (fabs(speed - presets[i]) < 0.01) {
            return presets[(i + 1U) % n];
        }
    }
    return 1.0;
}

double fari_speed_step(double speed, int delta_tenths) {
    double base = fari_speed_snap(speed);
    return fari_speed_snap(base + 0.1 * (double)delta_tenths);
}

void fari_format_speed(double speed, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    double v = fari_speed_snap(speed);
    double tenths = v * 10.0;
    if (fabs(tenths - round(tenths)) < 0.01) {
        snprintf(out, cap, "%.1f\xC3\x97", v);
    } else {
        snprintf(out, cap, "%.2f\xC3\x97", v);
    }
}

/* --- Sentence splitting and audio-envelope highlight alignment --- */

static bool is_sentence_punct(char c) {
    return c == '.' || c == '!' || c == '?' || c == ';';
}

static bool is_closing_punct(char c) {
    return c == '"' || c == '\'' || c == ')' || c == ']';
}

size_t fari_split_sentences(const char *passage, size_t len, fari_sentence_timing *out, size_t max_out) {
    if (passage == NULL || len == 0U || out == NULL || max_out == 0U) {
        return 0U;
    }
    size_t count = 0U;
    size_t i = 0U;
    while (i < len && isspace((unsigned char)passage[i])) {
        ++i;
    }
    size_t start = i;
    while (i < len) {
        if (count + 1U < max_out && is_sentence_punct(passage[i])) {
            size_t end = i + 1U;
            while (end < len && (is_sentence_punct(passage[end]) || is_closing_punct(passage[end]))) {
                ++end;
            }
            if (end < len && isspace((unsigned char)passage[end])) {
                size_t next = end;
                while (next < len && isspace((unsigned char)passage[next])) {
                    ++next;
                }
                if (next < len) {
                    out[count++] = (fari_sentence_timing){
                        .off = start,
                        .len = end - start,
                        .start_s = 0.0,
                        .end_s = 0.0,
                    };
                    start = next;
                    i = next;
                    continue;
                }
            }
        }
        ++i;
    }
    size_t end = len;
    while (end > start && isspace((unsigned char)passage[end - 1U])) {
        --end;
    }
    if (end > start && count < max_out) {
        out[count++] = (fari_sentence_timing){
            .off = start,
            .len = end - start,
            .start_s = 0.0,
            .end_s = 0.0,
        };
    }
    return count;
}

typedef struct silence_gap {
    size_t gs;
    size_t ge;
    float prominence;
    double v_frac;
} silence_gap;

static int cmp_gap_prom_desc(const void *a, const void *b) {
    const silence_gap *ga = a;
    const silence_gap *gb = b;
    if (ga->prominence > gb->prominence) {
        return -1;
    }
    if (ga->prominence < gb->prominence) {
        return 1;
    }
    return (ga->gs < gb->gs) ? -1 : ((ga->gs > gb->gs) ? 1 : 0);
}

static int cmp_gap_pos_asc(const void *a, const void *b) {
    const silence_gap *ga = a;
    const silence_gap *gb = b;
    return (ga->gs < gb->gs) ? -1 : ((ga->gs > gb->gs) ? 1 : 0);
}

static void assign_linear_boundaries(fari_sentence_timing *out, size_t n, const double *c_frac, double start_s,
                                     double span_s) {
    out[0].start_s = start_s;
    for (size_t k = 0U; k + 1U < n; ++k) {
        double t = start_s + c_frac[k] * span_s;
        out[k].end_s = t;
        out[k + 1U].start_s = t;
    }
    out[n - 1U].end_s = start_s + span_s;
}

size_t fari_align_passage_sentences(const char *passage, size_t len, double start_seconds, double span_seconds,
                                    const float *peaks, size_t peak_count, double bin_seconds,
                                    fari_sentence_timing *out, size_t max_out, bool *out_used_gaps) {
    if (out_used_gaps != NULL) {
        *out_used_gaps = false;
    }
    size_t n = fari_split_sentences(passage, len, out, max_out);
    if (n == 0U) {
        return 0U;
    }
    double eff_span = (span_seconds > 0.0) ? span_seconds : ((bin_seconds > 0.0) ? (double)peak_count * bin_seconds : 0.0);
    if (n == 1U) {
        out[0].start_s = start_seconds;
        out[0].end_s = start_seconds + eff_span;
        return 1U;
    }

    /* Cumulative character fractions at each of the N-1 boundaries. */
    double c_frac[FARI_MAX_SENTENCES_PER_CHUNK];
    size_t cap_n = (n < (size_t)FARI_MAX_SENTENCES_PER_CHUNK) ? n : (size_t)FARI_MAX_SENTENCES_PER_CHUNK;
    size_t total_chars = 0U;
    for (size_t i = 0U; i < cap_n; ++i) {
        total_chars += (out[i].len > 0U) ? out[i].len : 1U;
    }
    size_t accum_chars = 0U;
    for (size_t k = 0U; k + 1U < cap_n; ++k) {
        accum_chars += (out[k].len > 0U) ? out[k].len : 1U;
        c_frac[k] = (total_chars > 0U) ? ((double)accum_chars / (double)total_chars) : ((double)(k + 1U) / (double)cap_n);
    }

    if (peaks == NULL || peak_count < 4U || !(bin_seconds > 0.0)) {
        assign_linear_boundaries(out, cap_n, c_frac, start_seconds, eff_span);
        return cap_n;
    }

    float max_p = 0.0f;
    for (size_t i = 0U; i < peak_count; ++i) {
        if (peaks[i] > max_p) {
            max_p = peaks[i];
        }
    }
    if (max_p < 0.005f) {
        assign_linear_boundaries(out, cap_n, c_frac, start_seconds, eff_span);
        return cap_n;
    }

    float thresh = fmaxf(0.012f, 0.08f * max_p);
    size_t first_v = peak_count;
    size_t last_v = 0U;
    size_t total_voiced = 0U;
    for (size_t i = 0U; i < peak_count; ++i) {
        if (peaks[i] > thresh) {
            if (first_v == peak_count) {
                first_v = i;
            }
            last_v = i;
            total_voiced += 1U;
        }
    }
    if (total_voiced == 0U || first_v >= last_v) {
        assign_linear_boundaries(out, cap_n, c_frac, start_seconds, eff_span);
        return cap_n;
    }

    /* Collect interior silent gaps strictly inside (first_v, last_v). */
    enum { MAX_GAPS = 256 };
    silence_gap gaps[MAX_GAPS];
    size_t gap_count = 0U;
    size_t voiced_so_far = 0U;
    size_t idx = first_v;
    while (idx <= last_v) {
        if (peaks[idx] > thresh) {
            voiced_so_far += 1U;
            ++idx;
            continue;
        }
        size_t gs = idx;
        float sum_p = 0.0f;
        while (idx <= last_v && peaks[idx] <= thresh) {
            sum_p += peaks[idx];
            ++idx;
        }
        size_t ge = idx;
        size_t dur = ge - gs;
        /* Ignore micro-dips shorter than 60 ms (3 bins at 20 ms), typical of consonant closures. */
        if (dur >= 3U && gap_count < (size_t)MAX_GAPS) {
            float mean_p = sum_p / (float)dur;
            float depth = f_clamp(1.0f - (mean_p / thresh), 0.0f, 1.0f);
            gaps[gap_count++] = (silence_gap){
                .gs = gs,
                .ge = ge,
                .prominence = (float)dur * (0.5f + 0.5f * depth),
                .v_frac = (double)voiced_so_far / (double)total_voiced,
            };
        }
    }

    size_t need = cap_n - 1U;
    bool use_gaps = false;
    silence_gap chosen[FARI_MAX_SENTENCES_PER_CHUNK];
    if (gap_count >= need) {
        qsort(gaps, gap_count, sizeof gaps[0], cmp_gap_prom_desc);
        bool distinct = (gap_count == need) || (gaps[need - 1U].prominence >= 1.15f * gaps[need].prominence);
        if (distinct) {
            memcpy(chosen, gaps, need * sizeof chosen[0]);
            qsort(chosen, need, sizeof chosen[0], cmp_gap_pos_asc);
            bool plausible = true;
            double prev_v = 0.0;
            for (size_t k = 0U; k < need; ++k) {
                if (fabs(chosen[k].v_frac - c_frac[k]) > 0.35 || chosen[k].v_frac <= prev_v + 1e-6) {
                    plausible = false;
                    break;
                }
                prev_v = chosen[k].v_frac;
            }
            if (plausible && prev_v < 1.0 - 1e-6) {
                use_gaps = true;
            }
        }
    }

    out[0].start_s = start_seconds;
    if (use_gaps) {
        if (out_used_gaps != NULL) {
            *out_used_gaps = true;
        }
        for (size_t k = 0U; k < need; ++k) {
            double mid_bin = 0.5 * (double)(chosen[k].gs + chosen[k].ge);
            double t = start_seconds + mid_bin * bin_seconds;
            if (t < out[k].start_s) {
                t = out[k].start_s;
            }
            out[k].end_s = t;
            out[k + 1U].start_s = t;
        }
    } else {
        /* Fallback: place boundaries by cumulative voiced-time proportion inside [first_v, last_v]. */
        size_t scan = first_v;
        size_t v_seen = 0U;
        for (size_t k = 0U; k < need; ++k) {
            double want_v = c_frac[k] * (double)total_voiced;
            while (scan < last_v && (double)v_seen < want_v) {
                if (peaks[scan] > thresh) {
                    v_seen += 1U;
                }
                ++scan;
            }
            double boundary_bin = (double)scan;
            /* If we landed right on a silent pause, snap to its midpoint. */
            if (scan <= last_v && peaks[scan] <= thresh) {
                size_t ps = scan;
                while (ps > first_v && peaks[ps - 1U] <= thresh) {
                    --ps;
                }
                size_t pe = scan;
                while (pe <= last_v && peaks[pe] <= thresh) {
                    ++pe;
                }
                boundary_bin = 0.5 * (double)(ps + pe);
            }
            double t = start_seconds + boundary_bin * bin_seconds;
            if (t < out[k].start_s) {
                t = out[k].start_s;
            }
            out[k].end_s = t;
            out[k + 1U].start_s = t;
        }
    }
    double final_end = start_seconds + eff_span;
    if (final_end < out[cap_n - 1U].start_s) {
        final_end = out[cap_n - 1U].start_s;
    }
    out[cap_n - 1U].end_s = final_end;
    return cap_n;
}

size_t fari_sentence_index_at(const fari_sentence_timing *sentences, size_t count, double playhead_seconds) {
    if (sentences == NULL || count == 0U) {
        return 0U;
    }
    for (size_t i = 0U; i < count; ++i) {
        if (playhead_seconds < sentences[i].end_s || i + 1U == count) {
            return i;
        }
    }
    return count - 1U;
}

static bool sentence_is_seekable(const fari_sentence_timing *s, double max_seconds) {
    return max_seconds <= 0.0 || s->start_s <= 0.0 || s->start_s < max_seconds - 0.01;
}

fari_highlight_step_result fari_step_sentence_target(const fari_sentence_chunk_view *chunks, size_t chunk_count,
                                                     bool has_anchor, size_t anchor_chunk, size_t anchor_sentence,
                                                     double base_seconds, int steps, bool burst_active,
                                                     double backward_snap_s, double max_seconds) {
    fari_highlight_step_result none = {0};
    if (chunks == NULL || chunk_count == 0U || steps == 0) {
        return none;
    }
    size_t cur_c = SIZE_MAX;
    size_t cur_s = 0U;
    bool from_anchor = false;
    if (has_anchor && anchor_chunk < chunk_count && chunks[anchor_chunk].sentences != NULL &&
        anchor_sentence < chunks[anchor_chunk].count) {
        cur_c = anchor_chunk;
        cur_s = anchor_sentence;
        from_anchor = true;
    } else {
        for (size_t i = 0U; i < chunk_count; ++i) {
            if (chunks[i].sentences == NULL || chunks[i].count == 0U) {
                continue;
            }
            if (cur_c == SIZE_MAX || chunks[i].start_s <= base_seconds + 0.05) {
                cur_c = i;
            } else {
                break;
            }
        }
        if (cur_c == SIZE_MAX) {
            return none;
        }
        cur_s = fari_sentence_index_at(chunks[cur_c].sentences, chunks[cur_c].count, base_seconds);
    }

    int remaining = steps;
    if (!from_anchor && remaining < 0 && !burst_active) {
        double in_sent = base_seconds - chunks[cur_c].sentences[cur_s].start_s;
        if (in_sent > backward_snap_s) {
            /* First backward notch from noticeably inside a sentence jumps to its start. */
            remaining += 1;
        }
    }

    while (remaining > 0) {
        size_t nc = cur_c;
        size_t ns = cur_s + 1U;
        if (ns >= chunks[nc].count) {
            ns = 0U;
            nc += 1U;
            while (nc < chunk_count && (chunks[nc].sentences == NULL || chunks[nc].count == 0U)) {
                nc += 1U;
            }
        }
        if (nc >= chunk_count || !sentence_is_seekable(&chunks[nc].sentences[ns], max_seconds)) {
            break;
        }
        cur_c = nc;
        cur_s = ns;
        remaining -= 1;
    }

    while (remaining < 0) {
        size_t pc = cur_c;
        size_t ps = cur_s;
        if (ps > 0U) {
            ps -= 1U;
        } else {
            bool found_prev = false;
            while (pc > 0U) {
                pc -= 1U;
                if (chunks[pc].sentences != NULL && chunks[pc].count > 0U) {
                    ps = chunks[pc].count - 1U;
                    found_prev = true;
                    break;
                }
            }
            if (!found_prev) {
                break;
            }
        }
        cur_c = pc;
        cur_s = ps;
        remaining += 1;
    }

    double target = chunks[cur_c].sentences[cur_s].start_s;
    if (target < 0.0) {
        target = 0.0;
    }
    if (max_seconds > 0.0 && target > max_seconds) {
        target = max_seconds;
    }
    return (fari_highlight_step_result){
        .found = true,
        .target_s = target,
        .chunk_idx = cur_c,
        .sentence_idx = cur_s,
    };
}

fari_spoken_scroll_metrics fari_spoken_scroll_metrics_for(float body_y, float oy, float raw_lh, float scroll,
                                                          float scale_y) {
    float sy = (isfinite(scale_y) && scale_y > 0.0f) ? scale_y : 1.0f;
    float lh_px = fmaxf(1.0f, roundf(raw_lh * sy));
    float scroll_px = roundf(scroll * sy);
    float base_y_px = roundf((body_y + oy) * sy);
    float mark_off_px = roundf(lh_px * 0.1f);
    float mark_h_px = fmaxf(1.0f, roundf(lh_px * 0.82f));
    return (fari_spoken_scroll_metrics){
        .line_h = lh_px / sy,
        .scroll_draw = scroll_px / sy,
        .base_y_px = base_y_px,
        .lh_px = lh_px,
        .scroll_px = scroll_px,
        .mark_off_y = mark_off_px / sy,
        .mark_h = mark_h_px / sy,
    };
}

float fari_spoken_line_y(const fari_spoken_scroll_metrics *metrics, size_t line_idx, float oy, float scale_y) {
    if (metrics == NULL) {
        return 0.0f;
    }
    float sy = (isfinite(scale_y) && scale_y > 0.0f) ? scale_y : 1.0f;
    return (metrics->base_y_px + (float)line_idx * metrics->lh_px - metrics->scroll_px) / sy - oy;
}

static bool point_in_output(const fari_output_rect *o, double gx, double gy, double inset) {
    if (o == NULL || o->w == 0U || o->h == 0U) {
        return false;
    }
    double x0 = (double)o->x + inset;
    double y0 = (double)o->y + inset;
    double x1 = (double)o->x + (double)o->w - inset;
    double y1 = (double)o->y + (double)o->h - inset;
    if (x1 <= x0) {
        x0 = (double)o->x;
        x1 = (double)o->x + (double)o->w;
    }
    if (y1 <= y0) {
        y0 = (double)o->y;
        y1 = (double)o->y + (double)o->h;
    }
    return gx >= x0 && gx < x1 && gy >= y0 && gy < y1;
}

fari_drag_transfer fari_drag_check_output_transfer(const fari_output_rect *outputs, size_t count, size_t cur_idx,
                                                   fari_ui_mode mode, fari_geom geom, int32_t dx, int32_t dy,
                                                   double ptr_card_x, double ptr_card_y) {
    fari_drag_transfer none = {.switched = false};
    if (outputs == NULL || count < 2U || cur_idx >= count) {
        return none;
    }
    const fari_output_rect *cur = &outputs[cur_idx];
    if (cur->w == 0U || cur->h == 0U) {
        return none;
    }

    int32_t prop_left = geom.margin_left + dx;
    int32_t prop_top = geom.margin_top + dy;
    bool pushed_edge = prop_left < FARI_VIEWPORT_MARGIN ||
                       prop_left + (int32_t)geom.width > (int32_t)cur->w - FARI_VIEWPORT_MARGIN ||
                       prop_top < FARI_VIEWPORT_MARGIN ||
                       prop_top + (int32_t)geom.height > (int32_t)cur->h - FARI_VIEWPORT_MARGIN;
    if (!pushed_edge) {
        return none;
    }

    double ptr_gx = (double)cur->x + (double)geom.margin_left + ptr_card_x;
    double ptr_gy = (double)cur->y + (double)geom.margin_top + ptr_card_y;
    double mid_gx = (double)cur->x + (double)prop_left + 0.5 * (double)geom.width;
    double mid_gy = (double)cur->y + (double)prop_top + 0.5 * (double)geom.height;

    size_t target = count;
    /* Check if the pointer lies on another output (evaluated on drag release, so no seam hysteresis). */
    for (size_t i = 0U; i < count; ++i) {
        if (i == cur_idx) {
            continue;
        }
        if (point_in_output(&outputs[i], ptr_gx, ptr_gy, 0.0)) {
            target = i;
            break;
        }
    }
    if (target == count) {
        for (size_t i = 0U; i < count; ++i) {
            if (i == cur_idx) {
                continue;
            }
            if (point_in_output(&outputs[i], mid_gx, mid_gy, 0.0)) {
                target = i;
                break;
            }
        }
    }
    if (target == count) {
        return none;
    }

    const fari_output_rect *dst = &outputs[target];
    fari_geom req = {
        .margin_left = (cur->x + prop_left) - dst->x,
        .margin_top = (cur->y + prop_top) - dst->y,
        .width = geom.width,
        .height = geom.height,
    };
    return (fari_drag_transfer){
        .switched = true,
        .target_index = target,
        .new_geom = fari_clamp_geometry(mode, req, dst->w, dst->h),
    };
}

/* --- Minimal zero-dependency JSON helpers for catalog snapshot and ui-state.json --- */

static const char *skip_ws(const char *p) {
    while (p != NULL && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        ++p;
    }
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

static void put_byte(char *out, size_t cap, size_t *i, unsigned v) {
    if (out != NULL && *i + 1U < cap) {
        out[(*i)++] = (char)(unsigned char)v;
    }
}

static bool parse_json_str(const char **pp, char *out, size_t cap) {
    const char *p = skip_ws(*pp);
    if (*p != '"') {
        return false;
    }
    ++p;
    size_t i = 0U;
    while (*p != '\0' && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p != '\0') {
            char esc = *p++;
            if (esc == 'u') {
                unsigned cp = 0U;
                bool ok = true;
                for (int k = 0; k < 4; ++k) {
                    int hv = hex_val(*p);
                    if (hv < 0) {
                        ok = false;
                        break;
                    }
                    cp = cp * 16U + (unsigned)hv;
                    ++p;
                }
                if (!ok) {
                    continue;
                }
                if (cp >= 0xD800U && cp < 0xDC00U && p[0] == '\\' && p[1] == 'u') {
                    /* High surrogate: combine with the following low surrogate. */
                    unsigned lo = 0U;
                    bool lo_ok = true;
                    for (int k = 0; k < 4; ++k) {
                        int hv = hex_val(p[2 + k]);
                        if (hv < 0) {
                            lo_ok = false;
                            break;
                        }
                        lo = lo * 16U + (unsigned)hv;
                    }
                    if (lo_ok && lo >= 0xDC00U && lo < 0xE000U) {
                        p += 6;
                        cp = 0x10000U + ((cp - 0xD800U) << 10U) + (lo - 0xDC00U);
                    }
                }
                if (cp >= 0xD800U && cp < 0xE000U) {
                    cp = 0xFFFDU; /* unpaired surrogate */
                }
                if (cp < 0x80U) {
                    put_byte(out, cap, &i, cp < 0x20U ? (unsigned)' ' : cp);
                } else if (cp < 0x800U) {
                    put_byte(out, cap, &i, 0xC0U | (cp >> 6U));
                    put_byte(out, cap, &i, 0x80U | (cp & 0x3FU));
                } else if (cp < 0x10000U) {
                    put_byte(out, cap, &i, 0xE0U | (cp >> 12U));
                    put_byte(out, cap, &i, 0x80U | ((cp >> 6U) & 0x3FU));
                    put_byte(out, cap, &i, 0x80U | (cp & 0x3FU));
                } else {
                    put_byte(out, cap, &i, 0xF0U | (cp >> 18U));
                    put_byte(out, cap, &i, 0x80U | ((cp >> 12U) & 0x3FU));
                    put_byte(out, cap, &i, 0x80U | ((cp >> 6U) & 0x3FU));
                    put_byte(out, cap, &i, 0x80U | (cp & 0x3FU));
                }
                continue;
            }
            if (esc == 'n') {
                c = '\n';
            } else if (esc == 't') {
                c = '\t';
            } else if (esc == 'r' || esc == 'b' || esc == 'f') {
                c = ' ';
            } else {
                c = esc;
            }
        }
        put_byte(out, cap, &i, (unsigned)(unsigned char)c);
    }
    if (*p != '"') {
        return false;
    }
    if (out != NULL && cap > 0U) {
        /* A value cut at the buffer edge must not end inside a UTF-8 sequence. */
        size_t j = i;
        while (j > 0U && ((unsigned char)out[j - 1U] & 0xC0U) == 0x80U) {
            --j;
        }
        if (j > 0U && ((unsigned char)out[j - 1U] & 0x80U) != 0U) {
            unsigned char lead = (unsigned char)out[j - 1U];
            size_t need = (lead >= 0xF0U) ? 4U : (lead >= 0xE0U) ? 3U : 2U;
            if (i - (j - 1U) < need) {
                i = j - 1U;
            }
        }
        out[i] = '\0';
    }
    *pp = p + 1;
    return true;
}

static bool extract_obj_string(const char *obj_start, const char *obj_end, const char *key, char *out, size_t cap) {
    char pat[80];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pat_len = strlen(pat);
    const char *p = obj_start;
    while (p < obj_end) {
        const char *found = strstr(p, pat);
        if (found == NULL || found >= obj_end) {
            return false;
        }
        const char *after = skip_ws(found + pat_len);
        if (after < obj_end && *after == ':') {
            after = skip_ws(after + 1);
            if (after < obj_end && *after == '"') {
                return parse_json_str(&after, out, cap);
            }
            return false;
        }
        p = found + pat_len;
    }
    return false;
}

static bool extract_obj_double(const char *obj_start, const char *obj_end, const char *key, double *out) {
    char pat[80];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pat_len = strlen(pat);
    const char *p = obj_start;
    while (p < obj_end) {
        const char *found = strstr(p, pat);
        if (found == NULL || found >= obj_end) {
            return false;
        }
        const char *after = skip_ws(found + pat_len);
        if (after < obj_end && *after == ':') {
            after = skip_ws(after + 1);
            if (after < obj_end && (isdigit((unsigned char)*after) || *after == '-' || *after == '+')) {
                char *endp = NULL;
                double v = strtod(after, &endp);
                if (endp != after) {
                    *out = v;
                    return true;
                }
            }
            return false;
        }
        p = found + pat_len;
    }
    return false;
}

static const char *find_matching_brace(const char *open_brace) {
    int depth = 0;
    bool in_str = false;
    for (const char *p = open_brace; *p != '\0'; ++p) {
        if (*p == '"' && (p == open_brace || p[-1] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') {
                ++depth;
            } else if (*p == '}') {
                --depth;
                if (depth == 0) {
                    return p;
                }
            }
        }
    }
    return NULL;
}

static bool extract_obj_bool(const char *obj_start, const char *obj_end, const char *key, bool *out) {
    char pat[80];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    size_t pat_len = strlen(pat);
    const char *p = obj_start;
    while (p < obj_end) {
        const char *found = strstr(p, pat);
        if (found == NULL || found >= obj_end) {
            return false;
        }
        const char *after = skip_ws(found + pat_len);
        if (after < obj_end && *after == ':') {
            after = skip_ws(after + 1);
            if (after + 4 <= obj_end && strncmp(after, "true", 4U) == 0) {
                *out = true;
                return true;
            }
            if (after + 5 <= obj_end && strncmp(after, "false", 5U) == 0) {
                *out = false;
                return true;
            }
            return false;
        }
        p = found + pat_len;
    }
    return false;
}

static void parse_reading_facts(const char *obj, const char *obj_end, fari_reading_facts *out);
static const char *find_obj_field(const char *obj_start, const char *obj_end, const char *key);
static bool extract_direct_double(const char *obj, const char *obj_end, const char *key, double *out);

bool fari_status_parse_line(const char *line, fari_status_event *out) {
    if (line == NULL || out == NULL) {
        return false;
    }
    const char *start = skip_ws(line);
    if (*start != '{') {
        return false;
    }
    const char *end = find_matching_brace(start);
    if (end == NULL) {
        return false;
    }

    char ev_name[32] = "";
    if (!extract_obj_string(start, end, "event", ev_name, sizeof ev_name) || ev_name[0] == '\0') {
        return false;
    }

    fari_status_event parsed = {0};
    parsed.chunk_index = -1;
    if (strcmp(ev_name, "accepted") == 0) {
        parsed.kind = FARI_STATUS_ACCEPTED;
    } else if (strcmp(ev_name, "refused") == 0) {
        parsed.kind = FARI_STATUS_REFUSED;
    } else if (strcmp(ev_name, "selecting") == 0) {
        parsed.kind = FARI_STATUS_SELECTING;
    } else if (strcmp(ev_name, "capture_region") == 0) {
        parsed.kind = FARI_STATUS_CAPTURE_REGION;
    } else if (strcmp(ev_name, "capturing") == 0) {
        parsed.kind = FARI_STATUS_CAPTURING;
    } else if (strcmp(ev_name, "ocr") == 0) {
        parsed.kind = FARI_STATUS_OCR;
    } else if (strcmp(ev_name, "recognized") == 0) {
        parsed.kind = FARI_STATUS_RECOGNIZED;
    } else if (strcmp(ev_name, "prepping") == 0) {
        parsed.kind = FARI_STATUS_PREPPING;
    } else if (strcmp(ev_name, "synthesizing") == 0) {
        parsed.kind = FARI_STATUS_SYNTHESIZING;
    } else if (strcmp(ev_name, "first_audio") == 0) {
        parsed.kind = FARI_STATUS_FIRST_AUDIO;
    } else if (strcmp(ev_name, "playing") == 0) {
        parsed.kind = FARI_STATUS_PLAYING;
    } else if (strcmp(ev_name, "text") == 0) {
        parsed.kind = FARI_STATUS_TEXT;
    } else if (strcmp(ev_name, "notice") == 0) {
        parsed.kind = FARI_STATUS_NOTICE;
    } else if (strcmp(ev_name, "complete") == 0) {
        parsed.kind = FARI_STATUS_COMPLETE;
    } else if (strcmp(ev_name, "failed") == 0) {
        parsed.kind = FARI_STATUS_FAILED;
    } else if (strcmp(ev_name, "cancelled") == 0) {
        parsed.kind = FARI_STATUS_CANCELLED;
    } else {
        return false;
    }

    (void)extract_obj_string(start, end, "route", parsed.route, sizeof parsed.route);
    (void)extract_obj_string(start, end, "from_route", parsed.from_route, sizeof parsed.from_route);
    (void)extract_obj_string(start, end, "prep_backend", parsed.prep_backend, sizeof parsed.prep_backend);
    (void)extract_obj_string(start, end, "error_class", parsed.error_class, sizeof parsed.error_class);
    (void)extract_obj_string(start, end, "reason", parsed.reason, sizeof parsed.reason);
    (void)extract_obj_string(start, end, "short", parsed.short_text, sizeof parsed.short_text);
    (void)extract_obj_string(start, end, "geometry", parsed.geometry, sizeof parsed.geometry);
    (void)extract_obj_string(start, end, "mode", parsed.capture_mode, sizeof parsed.capture_mode);
    if (!extract_obj_string(start, end, "message", parsed.message, sizeof parsed.message) &&
        parsed.reason[0] != '\0') {
        snprintf(parsed.message, sizeof parsed.message, "%s", parsed.reason);
    }
    double chunk_idx = -1.0;
    if (extract_obj_double(start, end, "chunk_index", &chunk_idx) && chunk_idx >= 0.0 &&
        chunk_idx <= (double)INT32_MAX) {
        parsed.chunk_index = (int32_t)chunk_idx;
    }
    (void)extract_obj_bool(start, end, "stopped", &parsed.stopped);
    (void)extract_obj_bool(start, end, "scroll", &parsed.scroll);
    (void)extract_obj_bool(start, end, "clear", &parsed.clear);
    if (parsed.kind == FARI_STATUS_RECOGNIZED) {
        (void)extract_obj_string(start, end, "capture", parsed.capture, sizeof parsed.capture);
        (void)extract_obj_string(start, end, "text_path", parsed.text_path, sizeof parsed.text_path);
        (void)extract_obj_string(start, end, "picture_path", parsed.picture_path, sizeof parsed.picture_path);
        const char *warnings = find_obj_field(start, end, "warnings");
        if (warnings != NULL && *warnings == '[') {
            ++warnings;
            (void)parse_json_str(&warnings, parsed.warning, sizeof parsed.warning);
        }
        if (parsed.capture[0] == '\0' || parsed.text_path[0] == '\0') {
            return false;
        }
    }
    char keep[16] = "";
    (void)extract_obj_string(start, end, "reading_id", parsed.reading_id, sizeof parsed.reading_id);
    (void)extract_obj_string(start, end, "keep", keep, sizeof keep);
    parsed.unkept = parsed.reading_id[0] == '\0' && strcmp(keep, "nothing") == 0;
    parse_reading_facts(start, end, &parsed.facts);
    double pace = 0.0;
    if (extract_direct_double(start, end, "speed", &pace) && isfinite(pace) && pace > 0.0) {
        parsed.speed = pace;
    }
    if (parsed.kind == FARI_STATUS_REFUSED) {
        double v = 0.0;
        if (extract_obj_double(start, end, "estimated_synth_usd", &v) && isfinite(v)) {
            parsed.cost.estimated_synth_usd = v;
        }
        if (extract_obj_double(start, end, "estimated_prep_usd", &v) && isfinite(v)) {
            parsed.cost.estimated_prep_usd = v;
        }
        if (extract_obj_double(start, end, "estimated_total_usd", &v) && isfinite(v)) {
            parsed.cost.estimated_total_usd = v;
        }
        if (extract_obj_double(start, end, "max_cost_usd", &v) && isfinite(v)) {
            parsed.cost.max_cost_usd = v;
        }
        if (extract_obj_double(start, end, "retry_headroom", &v) && isfinite(v)) {
            parsed.cost.retry_headroom = v;
        }
        if (extract_obj_double(start, end, "required_ceiling_usd", &v) && v > 0.0 && isfinite(v)) {
            parsed.cost.required_ceiling_usd = v;
            parsed.cost.has_details = true;
        }
    }
    if (parsed.kind == FARI_STATUS_TEXT) {
        if (!extract_obj_string(start, end, "text", parsed.text, sizeof parsed.text) || parsed.text[0] == '\0') {
            return false;
        }
        (void)extract_obj_string(start, end, "title", parsed.title, sizeof parsed.title);
        double start_sample = -1.0;
        double rate = 0.0;
        double start_seconds = -1.0;
        bool has_sample = extract_obj_double(start, end, "start_sample", &start_sample);
        bool has_rate = extract_obj_double(start, end, "sample_rate", &rate);
        bool has_secs = extract_obj_double(start, end, "start_seconds", &start_seconds);
        if (has_sample && has_rate && rate > 0.0 && start_sample >= 0.0) {
            parsed.start_seconds = start_sample / rate;
        } else if (has_secs && start_seconds >= 0.0) {
            parsed.start_seconds = start_seconds;
        } else {
            parsed.start_seconds = 0.0;
        }
    }
    *out = parsed;
    return true;
}

const char *fari_catalog_route_display_name(const fari_route_catalog *cat, const char *route_id) {
    if (route_id == NULL || route_id[0] == '\0') {
        return "";
    }
    if (cat != NULL) {
        for (size_t i = 0U; i < cat->count; ++i) {
            const fari_route_item *it = &cat->items[i];
            if (!it->is_setup && (strcmp(it->route, route_id) == 0 || strcmp(it->id, route_id) == 0) &&
                it->name[0] != '\0') {
                return it->name;
            }
        }
        for (size_t i = 0U; i < cat->count; ++i) {
            const fari_route_item *it = &cat->items[i];
            if ((strcmp(it->route, route_id) == 0 || strcmp(it->id, route_id) == 0) && it->name[0] != '\0') {
                return it->name;
            }
        }
    }
    return route_id;
}

static void sanitize_notice_ws(char *s) {
    for (char *p = s; *p != '\0'; ++p) {
        if (*p == '\n' || *p == '\r' || *p == '\t') {
            *p = ' ';
        }
    }
}

static bool ascii_icontains_cstr(const char *hay, const char *needle) {
    return hay != NULL && needle != NULL && ascii_icontains(hay, needle, strlen(needle));
}

static void route_short_name(const fari_route_catalog *cat, const char *route_id, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (route_id == NULL || route_id[0] == '\0') {
        return;
    }
    const char *disp = fari_catalog_route_display_name(cat, route_id);
    if (strcmp(route_id, "local:kokoro") == 0 || strncmp(disp, "Kokoro", 6U) == 0) {
        snprintf(out, cap, "Kokoro");
        return;
    }
    const char *colon = strchr(disp, ':');
    if (colon != NULL && colon[1] != '\0') {
        snprintf(out, cap, "%s", colon + 1);
        return;
    }
    snprintf(out, cap, "%s", disp);
    size_t n = strlen(out);
    if (n > 4U && strcmp(out + n - 4U, " TTS") == 0) {
        out[n - 4U] = '\0';
    }
}

static void notice_short_reason(const char *reason, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (reason == NULL || reason[0] == '\0') {
        snprintf(out, cap, "Voice failed");
        return;
    }
    if (ascii_icontains_cstr(reason, "cost ceiling") || ascii_icontains_cstr(reason, "cost limit")) {
        snprintf(out, cap, "Cost limit");
        return;
    }
    if (ascii_icontains_cstr(reason, "rejected api key")) {
        snprintf(out, cap, "Key rejected");
        return;
    }
    if (ascii_icontains_cstr(reason, "missing api key")) {
        snprintf(out, cap, "Key missing");
        return;
    }
    if (ascii_icontains_cstr(reason, "quota")) {
        snprintf(out, cap, "Quota hit");
        return;
    }
    if (ascii_icontains_cstr(reason, "rate limit")) {
        snprintf(out, cap, "Rate limited");
        return;
    }
    if (ascii_icontains_cstr(reason, "timed out") || ascii_icontains_cstr(reason, "timeout")) {
        snprintf(out, cap, "Timed out");
        return;
    }
    if (ascii_icontains_cstr(reason, "network error")) {
        snprintf(out, cap, "Network error");
        return;
    }
    if (ascii_icontains_cstr(reason, "provider error") || ascii_icontains_cstr(reason, "unavailable")) {
        snprintf(out, cap, "Voice failed");
        return;
    }
    const char *paren = strchr(reason, '(');
    size_t len = (paren != NULL) ? (size_t)(paren - reason) : strlen(reason);
    while (len > 0U && (reason[len - 1U] == ' ' || reason[len - 1U] == '\t')) {
        --len;
    }
    if (len == 0U) {
        snprintf(out, cap, "Voice failed");
        return;
    }
    if (len >= cap) {
        len = cap - 1U;
    }
    memcpy(out, reason, len);
    out[len] = '\0';
    if (out[0] >= 'a' && out[0] <= 'z') {
        out[0] = (char)(out[0] - ('a' - 'A'));
    }
}

bool fari_notice_format(const fari_route_catalog *cat, const fari_status_event *ev, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return false;
    }
    out[0] = '\0';
    if (ev == NULL) {
        return false;
    }
    if (ev->route[0] != '\0') {
        const char *name = fari_catalog_route_display_name(cat, ev->route);
        if (ev->reason[0] != '\0') {
            snprintf(out, cap, "Continuing on %s: %s", name, ev->reason);
        } else if (ev->message[0] != '\0') {
            snprintf(out, cap, "%s", ev->message);
        } else {
            snprintf(out, cap, "Continuing on %s", name);
        }
    } else if (ev->message[0] != '\0') {
        snprintf(out, cap, "%s", ev->message);
    } else if (ev->reason[0] != '\0') {
        snprintf(out, cap, "%s", ev->reason);
    } else {
        return false;
    }
    sanitize_notice_ws(out);
    return out[0] != '\0';
}

bool fari_notice_format_short(const fari_route_catalog *cat, const fari_status_event *ev, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return false;
    }
    out[0] = '\0';
    if (ev == NULL) {
        return false;
    }
    if (ev->short_text[0] != '\0') {
        snprintf(out, cap, "%s", ev->short_text);
        sanitize_notice_ws(out);
        return out[0] != '\0';
    }
    if (ev->route[0] != '\0') {
        char rshort[96] = "";
        char why[96] = "";
        route_short_name(cat, ev->route, rshort, sizeof rshort);
        notice_short_reason(ev->reason, why, sizeof why);
        snprintf(out, cap, "%s, now %s", why, rshort[0] != '\0' ? rshort : ev->route);
        sanitize_notice_ws(out);
        return out[0] != '\0';
    }
    return fari_notice_format(cat, ev, out, cap);
}

void fari_notice_set_forms(fari_run_notice *notice, const char *text, const char *short_text, uint64_t now_ms) {
    if (notice == NULL) {
        return;
    }
    if (text == NULL || text[0] == '\0') {
        fari_notice_clear(notice);
        return;
    }
    snprintf(notice->text, sizeof notice->text, "%s", text);
    const char *st = (short_text != NULL && short_text[0] != '\0') ? short_text : text;
    snprintf(notice->short_text, sizeof notice->short_text, "%s", st);
    notice->arrived_ms = now_ms;
    notice->expires_ms = now_ms + (uint64_t)FARI_NOTICE_DURATION_MS;
}

void fari_notice_set(fari_run_notice *notice, const char *text, uint64_t now_ms) {
    fari_notice_set_forms(notice, text, text, now_ms);
}

void fari_notice_clear(fari_run_notice *notice) {
    if (notice == NULL) {
        return;
    }
    notice->text[0] = '\0';
    notice->short_text[0] = '\0';
    notice->arrived_ms = 0U;
    notice->expires_ms = 0U;
}

bool fari_notice_is_active(const fari_run_notice *notice, uint64_t now_ms) {
    return notice != NULL && notice->text[0] != '\0' && now_ms < notice->expires_ms;
}

const char *fari_notice_active_text(const fari_run_notice *notice, uint64_t now_ms) {
    return fari_notice_is_active(notice, now_ms) ? notice->text : "";
}

const char *fari_notice_active_short_text(const fari_run_notice *notice, uint64_t now_ms) {
    if (!fari_notice_is_active(notice, now_ms)) {
        return "";
    }
    return (notice->short_text[0] != '\0') ? notice->short_text : notice->text;
}

const char *fari_notice_latest_text(const fari_run_notice *notice) {
    return (notice != NULL && notice->text[0] != '\0') ? notice->text : "";
}

static const char *find_matching_bracket(const char *open_br) {
    int depth = 0;
    bool in_str = false;
    for (const char *p = open_br; *p != '\0'; ++p) {
        if (*p == '"' && (p == open_br || p[-1] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '[') {
                ++depth;
            } else if (*p == ']') {
                --depth;
                if (depth == 0) {
                    return p;
                }
            }
        }
    }
    return NULL;
}

/* Derives display fields an older snapshot leaves out from the route id, badge and price. */
void fari_catalog_fill_display(fari_route_item *item) {
    if (item == NULL) {
        return;
    }
    const char *colon = strchr(item->route, ':');
    char provider[32] = "";
    if (colon != NULL) {
        size_t n = (size_t)(colon - item->route);
        if (n >= sizeof provider) {
            n = sizeof provider - 1U;
        }
        memcpy(provider, item->route, n);
        provider[n] = '\0';
    }
    if (item->group[0] == '\0') {
        if (item->is_setup) {
            snprintf(item->group, sizeof item->group, "Your setups");
        } else if (strcmp(provider, "local") == 0) {
            snprintf(item->group, sizeof item->group, "On this computer");
        } else if (strcmp(provider, "gemini") == 0) {
            snprintf(item->group, sizeof item->group, "Google");
        } else if (strcmp(provider, "openrouter") == 0) {
            snprintf(item->group, sizeof item->group, "OpenRouter");
        } else if (strcmp(provider, "openai") == 0) {
            snprintf(item->group, sizeof item->group, "OpenAI");
        } else if (strcmp(provider, "elevenlabs") == 0) {
            snprintf(item->group, sizeof item->group, "ElevenLabs");
        } else if (provider[0] != '\0') {
            snprintf(item->group, sizeof item->group, "%c%s", toupper((unsigned char)provider[0]), provider + 1);
        } else {
            snprintf(item->group, sizeof item->group, "Models");
        }
    }
    if (item->name[0] == '\0') {
        const char *base = item->is_setup ? item->label : ((colon != NULL) ? colon + 1 : item->label);
        snprintf(item->name, sizeof item->name, "%.63s", base[0] != '\0' ? base : item->id);
        if (!item->is_setup && item->name[0] != '\0') {
            item->name[0] = (char)toupper((unsigned char)item->name[0]);
        }
    }
    if (item->subtitle[0] == '\0' && item->is_setup) {
        snprintf(item->subtitle, sizeof item->subtitle, "%s", item->route);
    }
    if (item->tier[0] == '\0') {
        snprintf(item->tier, sizeof item->tier, "%s", (item->price_per_1k > 0.0) ? "paid" : "free");
    }
}

void fari_settings_init_defaults(fari_settings_snapshot *out) {
    if (out == NULL) {
        return;
    }
    *out = (fari_settings_snapshot){0};
    out->prep_enabled.value = false;
    out->prep_enabled.config_value = false;
    out->prep_enabled.origin = FARI_ORIGIN_DEFAULT;
    out->speech_local_fallback.value = true;
    out->speech_local_fallback.config_value = true;
    out->speech_local_fallback.origin = FARI_ORIGIN_DEFAULT;
    snprintf(out->speech_expression.value, sizeof out->speech_expression.value, "directed");
    snprintf(out->speech_expression.config_value, sizeof out->speech_expression.config_value, "directed");
    out->speech_expression.origin = FARI_ORIGIN_DEFAULT;
    out->speech_sound_effects.value = false;
    out->speech_sound_effects.config_value = false;
    out->speech_sound_effects.origin = FARI_ORIGIN_DEFAULT;
    out->speech_horizon_seconds.value = 90.0;
    out->speech_horizon_seconds.config_value = 90.0;
    out->speech_horizon_seconds.origin = FARI_ORIGIN_DEFAULT;
    out->speech_max_in_flight.value = 3;
    out->speech_max_in_flight.config_value = 3;
    out->speech_max_in_flight.origin = FARI_ORIGIN_DEFAULT;
    out->routing_zdr.value = true;
    out->routing_zdr.config_value = true;
    out->routing_zdr.origin = FARI_ORIGIN_DEFAULT;
    out->routing_training.value = false;
    out->routing_training.config_value = false;
    out->routing_training.origin = FARI_ORIGIN_DEFAULT;
    out->routing_max_cost_usd.value = 0.25;
    out->routing_max_cost_usd.config_value = 0.25;
    out->routing_max_cost_usd.origin = FARI_ORIGIN_DEFAULT;
    snprintf(out->library_keep.value, sizeof out->library_keep.value, "everything");
    snprintf(out->library_keep.config_value, sizeof out->library_keep.config_value, "everything");
    out->library_keep.origin = FARI_ORIGIN_DEFAULT;
    out->logs_keep.value = true;
    out->logs_keep.config_value = true;
    out->logs_keep.origin = FARI_ORIGIN_DEFAULT;
    out->library_prune_audio_days.value = 0;
    out->library_prune_audio_days.config_value = 0;
    out->library_prune_audio_days.origin = FARI_ORIGIN_DEFAULT;
    snprintf(out->region_then.value, sizeof out->region_then.value, "text");
    snprintf(out->region_then.config_value, sizeof out->region_then.config_value, "text");
    out->region_then.origin = FARI_ORIGIN_DEFAULT;
    snprintf(out->region_next.value, sizeof out->region_next.value, "add");
    snprintf(out->region_next.config_value, sizeof out->region_next.config_value, "add");
    out->region_next.origin = FARI_ORIGIN_DEFAULT;
}

bool fari_setting_origin_readonly(fari_setting_origin origin) {
    return origin == FARI_ORIGIN_ENV || origin == FARI_ORIGIN_CLI;
}

bool fari_setting_bool_can_reset(const fari_setting_bool *s) {
    return s != NULL && s->origin == FARI_ORIGIN_SETTINGS && s->value != s->config_value;
}

bool fari_setting_str_can_reset(const fari_setting_str *s) {
    return s != NULL && s->origin == FARI_ORIGIN_SETTINGS && strcmp(s->value, s->config_value) != 0;
}

bool fari_setting_double_can_reset(const fari_setting_double *s) {
    return s != NULL && s->origin == FARI_ORIGIN_SETTINGS && fabs(s->value - s->config_value) > 1e-6;
}

bool fari_setting_int_can_reset(const fari_setting_int *s) {
    return s != NULL && s->origin == FARI_ORIGIN_SETTINGS && s->value != s->config_value;
}

double fari_horizon_step(double current, int dir) {
    static const double steps[] = {30.0, 60.0, 90.0, 120.0, 300.0};
    const size_t n = sizeof steps / sizeof steps[0];
    if (!isfinite(current) || current < 0.0) {
        current = 90.0;
    }
    if (dir > 0) {
        for (size_t i = 0U; i < n; ++i) {
            if (steps[i] > current + 0.5) {
                return steps[i];
            }
        }
        return steps[n - 1U];
    }
    if (dir < 0) {
        for (size_t i = n; i > 0U; --i) {
            if (steps[i - 1U] < current - 0.5) {
                return steps[i - 1U];
            }
        }
        return steps[0];
    }
    return current;
}

int32_t fari_in_flight_step(int32_t current, int dir) {
    int32_t next = current + ((dir > 0) ? 1 : (dir < 0 ? -1 : 0));
    if (next < 1) {
        next = 1;
    }
    if (next > 4) {
        next = 4;
    }
    return next;
}

void fari_format_horizon(double seconds, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (!isfinite(seconds) || seconds < 0.0) {
        seconds = 0.0;
    }
    int sec = (int)llround(seconds);
    if (sec >= 120 && (sec % 60) == 0) {
        snprintf(out, cap, "%d min", sec / 60);
    } else {
        snprintf(out, cap, "%d s", sec);
    }
}

double fari_cost_step(double current, int dir) {
    if (!isfinite(current) || current < 0.0) {
        current = 0.0;
    }
    double next = current;
    if (dir > 0) {
        if (current < 0.095) {
            next = round((current + 0.01) * 100.0) / 100.0;
        } else {
            next = round((current + 0.05) * 20.0) / 20.0;
        }
    } else if (dir < 0) {
        if (current > 0.105) {
            next = round((current - 0.05) * 20.0) / 20.0;
            if (next < 0.10) {
                next = 0.10;
            }
        } else if (current > 0.005) {
            next = round((current - 0.01) * 100.0) / 100.0;
        } else {
            next = 0.0;
        }
    }
    if (next < 0.0) {
        next = 0.0;
    }
    if (next > 10.0) {
        next = 10.0;
    }
    return next;
}

int32_t fari_prep_entry_find(const fari_route_catalog *cat, const char *entry_id) {
    if (cat == NULL || entry_id == NULL || entry_id[0] == '\0') {
        return -1;
    }
    for (size_t i = 0U; i < cat->prep_entry_count; ++i) {
        if (strcmp(cat->prep_entries[i].id, entry_id) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

void fari_catalog_init_fallback(fari_route_catalog *cat) {
    if (cat == NULL) {
        return;
    }
    *cat = (fari_route_catalog){0};
    fari_settings_init_defaults(&cat->settings);
    cat->retry_headroom = 1.5;
    snprintf(cat->default_route, sizeof cat->default_route, "local:kokoro");
    snprintf(cat->default_prep, sizeof cat->default_prep, "none");
    cat->items[0] = (fari_route_item){
        .is_setup = false,
        .first_audio_ms = -1,
        .price_per_1k = 0.0,
        .has_effective_price = true,
        .effective_usd_per_1k = 0.0,
        .has_is_local = true,
        .is_local = true,
    };
    snprintf(cat->items[0].cost_basis, sizeof cat->items[0].cost_basis, "local");
    snprintf(cat->items[0].id, sizeof cat->items[0].id, "local:kokoro");
    snprintf(cat->items[0].label, sizeof cat->items[0].label, "local:kokoro");
    snprintf(cat->items[0].route, sizeof cat->items[0].route, "local:kokoro");
    snprintf(cat->items[0].badge, sizeof cat->items[0].badge, "local");
    fari_catalog_fill_display(&cat->items[0]);
    cat->count = 1U;
}

/* Copies SRC into DST, cutting at a UTF-8 character boundary when it does not fit. */
static void copy_text(char *dst, size_t cap, const char *src) {
    if (dst == NULL || cap == 0U) {
        return;
    }
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1U;
        while (n > 0U && ((unsigned char)src[n] & 0xC0U) == 0x80U) {
            --n;
        }
    }
    memcpy(dst, src, n);
    dst[n] = '\0';
}

/* Reads the curated prep backends. Item fields are read with the nested "models" array blanked
 * out, so a model's "name" never stands in for the item's. */
static void parse_prep_items(const char *root, const char *root_end, fari_route_catalog *out) {
    const char *key = strstr(root, "\"prep_items\"");
    if (key == NULL || key >= root_end) {
        return;
    }
    const char *br = strchr(key, '[');
    const char *arr_end = (br != NULL && br < root_end) ? find_matching_bracket(br) : NULL;
    if (arr_end == NULL) {
        return;
    }
    const char *p = br + 1;
    while (p < arr_end && out->prep_count < (size_t)FARI_MAX_PREP_ITEMS) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *obj_end = find_matching_brace(p);
        if (obj_end == NULL || obj_end > arr_end) {
            break;
        }
        char obj[8192];
        size_t len = (size_t)(obj_end - p) + 1U;
        if (len >= sizeof obj) {
            p = obj_end + 1;
            continue;
        }
        memcpy(obj, p, len);
        obj[len] = '\0';
        const char *oe = obj + len - 1U;
        fari_prep_item item = {0};
        const char *mkey = strstr(obj, "\"models\"");
        if (mkey != NULL) {
            char *mbr = strchr(mkey, '[');
            const char *mend = (mbr != NULL) ? find_matching_bracket(mbr) : NULL;
            if (mend != NULL) {
                const char *q = mbr + 1;
                while (q < mend && item.model_count < (size_t)FARI_MAX_PREP_MODELS) {
                    q = skip_ws(q);
                    if (q >= mend || *q != '{') {
                        if (q < mend && *q == ',') {
                            ++q;
                            continue;
                        }
                        break;
                    }
                    const char *me = find_matching_brace(q);
                    if (me == NULL || me > mend) {
                        break;
                    }
                    fari_prep_model pm = {0};
                    (void)extract_obj_string(q, me, "id", pm.id, sizeof pm.id);
                    (void)extract_obj_string(q, me, "name", pm.name, sizeof pm.name);
                    (void)extract_obj_string(q, me, "short", pm.short_name, sizeof pm.short_name);
                    if (extract_obj_double(q, me, "usd_per_1k", &pm.usd_per_1k) && isfinite(pm.usd_per_1k)) {
                        pm.has_usd_per_1k = true;
                    }
                    if (pm.id[0] != '\0') {
                        if (pm.name[0] == '\0') {
                            copy_text(pm.name, sizeof pm.name, pm.id);
                        }
                        if (pm.short_name[0] == '\0') {
                            copy_text(pm.short_name, sizeof pm.short_name, pm.name);
                        }
                        item.models[item.model_count++] = pm;
                    }
                    q = me + 1;
                }
                memset(mbr, ' ', (size_t)(mend - mbr) + 1U);
            }
        }
        (void)extract_obj_string(obj, oe, "backend", item.backend, sizeof item.backend);
        (void)extract_obj_string(obj, oe, "name", item.name, sizeof item.name);
        (void)extract_obj_string(obj, oe, "short", item.short_name, sizeof item.short_name);
        (void)extract_obj_string(obj, oe, "provider", item.provider, sizeof item.provider);
        (void)extract_obj_string(obj, oe, "group", item.group, sizeof item.group);
        (void)extract_obj_string(obj, oe, "badge", item.badge, sizeof item.badge);
        (void)extract_obj_string(obj, oe, "reason", item.reason, sizeof item.reason);
        (void)extract_obj_string(obj, oe, "model", item.model, sizeof item.model);
        if (extract_obj_double(obj, oe, "usd_per_1k", &item.usd_per_1k) && isfinite(item.usd_per_1k)) {
            item.has_usd_per_1k = true;
        }
        bool avail = true;
        (void)extract_obj_bool(obj, oe, "available", &avail);
        item.available = avail;
        if (item.backend[0] != '\0' && strcmp(item.backend, "none") != 0) {
            if (item.name[0] == '\0') {
                copy_text(item.name, sizeof item.name, item.backend);
            }
            if (item.short_name[0] == '\0') {
                copy_text(item.short_name, sizeof item.short_name, item.name);
            }
            out->prep_items[out->prep_count++] = item;
        }
        p = obj_end + 1;
    }
}

/* Skips one JSON value starting at P within [P, END), returning the pointer after it. */
static const char *skip_json_value(const char *p, const char *end) {
    p = skip_ws(p);
    if (p >= end) {
        return end;
    }
    if (*p == '{') {
        const char *m = find_matching_brace(p);
        return (m != NULL && m < end) ? (m + 1) : end;
    }
    if (*p == '[') {
        const char *m = find_matching_bracket(p);
        return (m != NULL && m < end) ? (m + 1) : end;
    }
    if (*p == '"') {
        const char *q = p;
        if (parse_json_str(&q, NULL, 0U) && q <= end) {
            return q;
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) {
        ++p;
    }
    return p;
}

/* Locates a direct child field named KEY inside JSON object [OBJ_START, OBJ_END], returning
 * a pointer to the start of its value (after ':'), or NULL if absent. */
static const char *find_obj_field(const char *obj_start, const char *obj_end, const char *key) {
    if (obj_start == NULL || obj_end == NULL || key == NULL || *obj_start != '{') {
        return NULL;
    }
    const char *p = obj_start + 1;
    while (p < obj_end) {
        p = skip_ws(p);
        if (p >= obj_end || *p == '}') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '"') {
            break;
        }
        char kbuf[128] = "";
        if (!parse_json_str(&p, kbuf, sizeof kbuf)) {
            break;
        }
        p = skip_ws(p);
        if (p >= obj_end || *p != ':') {
            break;
        }
        p = skip_ws(p + 1);
        if (strcmp(kbuf, key) == 0) {
            return p;
        }
        p = skip_json_value(p, obj_end);
    }
    return NULL;
}

static fari_setting_origin parse_origin_str(const char *s) {
    if (s == NULL) {
        return FARI_ORIGIN_DEFAULT;
    }
    if (strcmp(s, "config") == 0) {
        return FARI_ORIGIN_CONFIG;
    }
    if (strcmp(s, "settings") == 0) {
        return FARI_ORIGIN_SETTINGS;
    }
    if (strcmp(s, "env") == 0) {
        return FARI_ORIGIN_ENV;
    }
    if (strcmp(s, "cli") == 0) {
        return FARI_ORIGIN_CLI;
    }
    return FARI_ORIGIN_DEFAULT;
}

static bool parse_bool_or_training_val(const char *val, const char *obj_end, bool *out) {
    if (val == NULL || val >= obj_end) {
        return false;
    }
    if (val + 4 <= obj_end && strncmp(val, "true", 4U) == 0) {
        *out = true;
        return true;
    }
    if (val + 5 <= obj_end && strncmp(val, "false", 5U) == 0) {
        *out = false;
        return true;
    }
    if (*val == '"') {
        char buf[32] = "";
        const char *q = val;
        if (parse_json_str(&q, buf, sizeof buf)) {
            *out = (strcmp(buf, "allow") == 0 || strcmp(buf, "true") == 0);
            return true;
        }
    }
    return false;
}

static void parse_setting_bool_entry(const char *settings_obj, const char *settings_end, const char *key,
                                     fari_setting_bool *out) {
    const char *v = find_obj_field(settings_obj, settings_end, key);
    if (v == NULL || *v != '{') {
        return;
    }
    const char *ve = find_matching_brace(v);
    if (ve == NULL || ve > settings_end) {
        return;
    }
    char orig[24] = "";
    const char *fv = find_obj_field(v, ve, "value");
    const char *fc = find_obj_field(v, ve, "config_value");
    const char *fo = find_obj_field(v, ve, "origin");
    if (fo != NULL && *fo == '"') {
        const char *q = fo;
        if (parse_json_str(&q, orig, sizeof orig)) {
            out->origin = parse_origin_str(orig);
        }
    }
    if (parse_bool_or_training_val(fv, ve, &out->value)) {
        out->present = true;
    }
    (void)parse_bool_or_training_val(fc, ve, &out->config_value);
}

static void parse_setting_str_entry(const char *settings_obj, const char *settings_end, const char *key,
                                    fari_setting_str *out) {
    const char *v = find_obj_field(settings_obj, settings_end, key);
    if (v == NULL || *v != '{') {
        return;
    }
    const char *ve = find_matching_brace(v);
    if (ve == NULL || ve > settings_end) {
        return;
    }
    char orig[24] = "";
    const char *fv = find_obj_field(v, ve, "value");
    const char *fc = find_obj_field(v, ve, "config_value");
    const char *fo = find_obj_field(v, ve, "origin");
    if (fo != NULL && *fo == '"') {
        const char *q = fo;
        if (parse_json_str(&q, orig, sizeof orig)) {
            out->origin = parse_origin_str(orig);
        }
    }
    if (fv != NULL && *fv == '"') {
        const char *q = fv;
        if (parse_json_str(&q, out->value, sizeof out->value)) {
            out->present = true;
        }
    }
    if (fc != NULL && *fc == '"') {
        const char *q = fc;
        (void)parse_json_str(&q, out->config_value, sizeof out->config_value);
    }
}

static void parse_setting_double_entry(const char *settings_obj, const char *settings_end, const char *key,
                                       fari_setting_double *out) {
    const char *v = find_obj_field(settings_obj, settings_end, key);
    if (v == NULL || *v != '{') {
        return;
    }
    const char *ve = find_matching_brace(v);
    if (ve == NULL || ve > settings_end) {
        return;
    }
    char orig[24] = "";
    const char *fv = find_obj_field(v, ve, "value");
    const char *fc = find_obj_field(v, ve, "config_value");
    const char *fo = find_obj_field(v, ve, "origin");
    if (fo != NULL && *fo == '"') {
        const char *q = fo;
        if (parse_json_str(&q, orig, sizeof orig)) {
            out->origin = parse_origin_str(orig);
        }
    }
    if (fv != NULL && (isdigit((unsigned char)*fv) || *fv == '-' || *fv == '+')) {
        char *ep = NULL;
        double d = strtod(fv, &ep);
        if (ep != fv) {
            out->value = d;
            out->present = true;
        }
    }
    if (fc != NULL && (isdigit((unsigned char)*fc) || *fc == '-' || *fc == '+')) {
        char *ep = NULL;
        double d = strtod(fc, &ep);
        if (ep != fc) {
            out->config_value = d;
        }
    }
}

static void parse_setting_int_entry(const char *settings_obj, const char *settings_end, const char *key,
                                    fari_setting_int *out) {
    const char *v = find_obj_field(settings_obj, settings_end, key);
    if (v == NULL || *v != '{') {
        return;
    }
    const char *ve = find_matching_brace(v);
    if (ve == NULL || ve > settings_end) {
        return;
    }
    char orig[24] = "";
    const char *fv = find_obj_field(v, ve, "value");
    const char *fc = find_obj_field(v, ve, "config_value");
    const char *fo = find_obj_field(v, ve, "origin");
    if (fo != NULL && *fo == '"') {
        const char *q = fo;
        if (parse_json_str(&q, orig, sizeof orig)) {
            out->origin = parse_origin_str(orig);
        }
    }
    if (fv != NULL && (isdigit((unsigned char)*fv) || *fv == '-' || *fv == '+')) {
        char *ep = NULL;
        long lv = strtol(fv, &ep, 10);
        if (ep != fv) {
            out->value = (int32_t)lv;
            out->present = true;
        }
    }
    if (fc != NULL && (isdigit((unsigned char)*fc) || *fc == '-' || *fc == '+')) {
        char *ep = NULL;
        long lc = strtol(fc, &ep, 10);
        if (ep != fc) {
            out->config_value = (int32_t)lc;
        }
    }
}

static void parse_settings_snapshot(const char *root, const char *root_end, fari_settings_snapshot *out) {
    const char *sval = find_obj_field(root, root_end, "settings");
    if (sval == NULL || *sval != '{') {
        return;
    }
    const char *send = find_matching_brace(sval);
    if (send == NULL || send > root_end) {
        return;
    }
    parse_setting_bool_entry(sval, send, "prep.enabled", &out->prep_enabled);
    parse_setting_str_entry(sval, send, "prep.entry", &out->prep_entry);
    parse_setting_str_entry(sval, send, "prep.fallback_entry", &out->prep_fallback_entry);
    parse_setting_str_entry(sval, send, "speech.fallback_route", &out->speech_fallback_route);
    parse_setting_bool_entry(sval, send, "speech.local_fallback", &out->speech_local_fallback);
    parse_setting_str_entry(sval, send, "speech.expression", &out->speech_expression);
    parse_setting_bool_entry(sval, send, "speech.sound_effects", &out->speech_sound_effects);
    parse_setting_double_entry(sval, send, "speech.horizon_seconds", &out->speech_horizon_seconds);
    parse_setting_int_entry(sval, send, "speech.max_in_flight", &out->speech_max_in_flight);
    parse_setting_bool_entry(sval, send, "routing.zdr", &out->routing_zdr);
    parse_setting_bool_entry(sval, send, "routing.training", &out->routing_training);
    parse_setting_double_entry(sval, send, "routing.max_cost_usd", &out->routing_max_cost_usd);
    parse_setting_str_entry(sval, send, "library.keep", &out->library_keep);
    parse_setting_bool_entry(sval, send, "logs.keep", &out->logs_keep);
    parse_setting_int_entry(sval, send, "library.prune_audio_days", &out->library_prune_audio_days);
    parse_setting_str_entry(sval, send, "region.then", &out->region_then);
    parse_setting_str_entry(sval, send, "region.next", &out->region_next);
}

static bool extract_direct_string(const char *obj, const char *obj_end, const char *key, char *out, size_t cap) {
    const char *v = find_obj_field(obj, obj_end, key);
    if (v == NULL || *v != '"') {
        return false;
    }
    return parse_json_str(&v, out, cap);
}

bool fari_capture_record_picture(const char *json, const char *dir, char *out, size_t cap) {
    if (json == NULL || dir == NULL || out == NULL || cap == 0U) {
        return false;
    }
    out[0] = '\0';
    char path[512] = "";
    const char *start = skip_ws(json);
    const char *end = (*start == '{') ? find_matching_brace(start) : NULL;
    if (end == NULL || !extract_direct_string(start, end, "path", path, sizeof path) || path[0] == '\0') {
        return false;
    }
    int n = (path[0] == '/') ? snprintf(out, cap, "%s", path) : snprintf(out, cap, "%s/%s", dir, path);
    if (n < 0 || (size_t)n >= cap) {
        out[0] = '\0';
        return false;
    }
    return true;
}

static bool extract_direct_bool(const char *obj, const char *obj_end, const char *key, bool *out) {
    const char *v = find_obj_field(obj, obj_end, key);
    if (v == NULL) {
        return false;
    }
    if (v + 4 <= obj_end && strncmp(v, "true", 4U) == 0) {
        *out = true;
        return true;
    }
    if (v + 5 <= obj_end && strncmp(v, "false", 5U) == 0) {
        *out = false;
        return true;
    }
    return false;
}

static bool extract_direct_double(const char *obj, const char *obj_end, const char *key, double *out) {
    const char *v = find_obj_field(obj, obj_end, key);
    if (v == NULL || (!isdigit((unsigned char)*v) && *v != '-' && *v != '+')) {
        return false;
    }
    char *ep = NULL;
    double d = strtod(v, &ep);
    if (ep == v) {
        return false;
    }
    *out = d;
    return true;
}

static void parse_prep_entries(const char *root, const char *root_end, fari_route_catalog *out) {
    const char *arr = find_obj_field(root, root_end, "prep_entries");
    if (arr == NULL || *arr != '[') {
        return;
    }
    const char *arr_end = find_matching_bracket(arr);
    if (arr_end == NULL || arr_end > root_end) {
        return;
    }
    const char *p = arr + 1;
    while (p < arr_end && out->prep_entry_count < (size_t)FARI_MAX_PREP_ENTRIES) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *oe = find_matching_brace(p);
        if (oe == NULL || oe > arr_end) {
            break;
        }
        fari_prep_entry e = {.enabled = true, .default_enabled = true, .available = true};
        (void)extract_direct_string(p, oe, "id", e.id, sizeof e.id);
        (void)extract_direct_string(p, oe, "backend", e.backend, sizeof e.backend);
        (void)extract_direct_string(p, oe, "model", e.model, sizeof e.model);
        (void)extract_direct_string(p, oe, "effort", e.effort, sizeof e.effort);
        (void)extract_direct_string(p, oe, "label", e.label, sizeof e.label);
        (void)extract_direct_string(p, oe, "short", e.short_name, sizeof e.short_name);
        (void)extract_direct_string(p, oe, "provider", e.provider, sizeof e.provider);
        (void)extract_direct_string(p, oe, "group", e.group, sizeof e.group);
        (void)extract_direct_string(p, oe, "origin", e.origin, sizeof e.origin);
        (void)extract_direct_string(p, oe, "badge", e.badge, sizeof e.badge);
        (void)extract_direct_string(p, oe, "reason", e.reason, sizeof e.reason);
        (void)extract_direct_string(p, oe, "note", e.note, sizeof e.note);
        (void)extract_direct_bool(p, oe, "enabled", &e.enabled);
        (void)extract_direct_bool(p, oe, "default_enabled", &e.default_enabled);
        (void)extract_direct_bool(p, oe, "hidden", &e.hidden);
        (void)extract_direct_bool(p, oe, "available", &e.available);
        (void)extract_direct_bool(p, oe, "effort_supported", &e.effort_supported);
        if (extract_direct_double(p, oe, "usd_per_1k", &e.usd_per_1k) && isfinite(e.usd_per_1k)) {
            e.has_usd_per_1k = true;
        }
        const char *pv = find_obj_field(p, oe, "pin");
        if (pv != NULL && *pv == '{') {
            const char *pe = find_matching_brace(pv);
            if (pe != NULL && pe <= oe) {
                (void)extract_direct_string(pv, pe, "tag", e.pin.tag, sizeof e.pin.tag);
                (void)extract_direct_double(pv, pe, "prompt_usd_per_mtok", &e.pin.prompt_usd_per_mtok);
                (void)extract_direct_double(pv, pe, "completion_usd_per_mtok", &e.pin.completion_usd_per_mtok);
                (void)extract_direct_double(pv, pe, "discount", &e.pin.discount);
                (void)extract_direct_string(pv, pe, "set_at", e.pin.set_at, sizeof e.pin.set_at);
                (void)extract_direct_string(pv, pe, "state", e.pin.state, sizeof e.pin.state);
                if (e.pin.state[0] == '\0') {
                    copy_text(e.pin.state, sizeof e.pin.state, "active");
                }
                e.pin.active = (e.pin.tag[0] != '\0');
            }
        }
        if (e.id[0] != '\0' && e.backend[0] != '\0') {
            if (e.effort[0] == '\0') {
                copy_text(e.effort, sizeof e.effort, "lowest");
            }
            if (e.label[0] == '\0') {
                copy_text(e.label, sizeof e.label, e.model[0] != '\0' ? e.model : e.id);
            }
            if (e.short_name[0] == '\0') {
                copy_text(e.short_name, sizeof e.short_name, e.label);
            }
            if (e.origin[0] == '\0') {
                copy_text(e.origin, sizeof e.origin, "curated");
            }
            out->prep_entries[out->prep_entry_count++] = e;
        }
        p = oe + 1;
    }
}

bool fari_providers_parse_json(const char *json, fari_or_provider *out, size_t cap, size_t *out_count) {
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (json == NULL || out == NULL || cap == 0U) {
        return false;
    }
    const char *start = skip_ws(json);
    if (*start == '{') {
        const char *obj_end = find_matching_brace(start);
        if (obj_end == NULL) {
            return false;
        }
        bool ok_val = false;
        if (extract_direct_bool(start, obj_end, "ok", &ok_val) && !ok_val) {
            return false;
        }
        const char *res = find_obj_field(start, obj_end, "result");
        if (res == NULL || *res != '[') {
            return false;
        }
        start = res;
    }
    if (*start != '[') {
        return false;
    }
    const char *arr_end = find_matching_bracket(start);
    if (arr_end == NULL) {
        return false;
    }
    size_t count = 0U;
    const char *p = start + 1;
    while (p < arr_end && count < cap) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *oe = find_matching_brace(p);
        if (oe == NULL || oe > arr_end) {
            break;
        }
        fari_or_provider ep = {.zdr = true};
        (void)extract_direct_string(p, oe, "tag", ep.tag, sizeof ep.tag);
        (void)extract_direct_string(p, oe, "provider_name", ep.provider_name, sizeof ep.provider_name);
        (void)extract_direct_bool(p, oe, "zdr", &ep.zdr);
        (void)extract_direct_double(p, oe, "prompt_usd_per_mtok", &ep.prompt_usd_per_mtok);
        (void)extract_direct_double(p, oe, "completion_usd_per_mtok", &ep.completion_usd_per_mtok);
        (void)extract_direct_double(p, oe, "discount", &ep.discount);
        ep.has_est_seconds = extract_direct_double(p, oe, "estimated_seconds", &ep.estimated_seconds);
        ep.has_tps = extract_direct_double(p, oe, "throughput_tps", &ep.throughput_tps);
        (void)extract_direct_double(p, oe, "estimated_cost_usd", &ep.estimated_cost_usd);
        if (ep.tag[0] != '\0') {
            out[count++] = ep;
        }
        p = oe + 1;
    }
    if (out_count != NULL) {
        *out_count = count;
    }
    return true;
}

static bool extract_direct_u64(const char *obj, const char *obj_end, const char *key, uint64_t *out) {
    const char *v = find_obj_field(obj, obj_end, key);
    if (v == NULL || v >= obj_end || !isdigit((unsigned char)*v)) {
        return false;
    }
    char *ep = NULL;
    unsigned long long parsed = strtoull(v, &ep, 10);
    if (ep == v || ep > obj_end) {
        return false;
    }
    *out = (uint64_t)parsed;
    return true;
}

int32_t fari_keep_level_index(const char *val) {
    if (val == NULL) {
        return 2;
    }
    if (strcasecmp(val, "nothing") == 0) {
        return 0;
    }
    if (strcasecmp(val, "text") == 0) {
        return 1;
    }
    return 2;
}

const char *fari_keep_level_value(int32_t idx) {
    switch (idx) {
    case 0:
        return "nothing";
    case 1:
        return "text";
    default:
        return "everything";
    }
}

const char *fari_keep_level_hint(int32_t idx) {
    switch (idx) {
    case 0:
        return "Nothing is saved once playback ends.";
    case 1:
        return "Script and source stay; audio is dropped.";
    default:
        return "Audio, script and source stay in your library, ready to replay.";
    }
}

int32_t fari_prune_days_clamp(int32_t days) {
    if (days < (int32_t)FARI_PRUNE_DAYS_MIN) {
        return (int32_t)FARI_PRUNE_DAYS_MIN;
    }
    if (days > (int32_t)FARI_PRUNE_DAYS_MAX) {
        return (int32_t)FARI_PRUNE_DAYS_MAX;
    }
    return days;
}

int32_t fari_prune_days_step(int32_t current, int dir) {
    int32_t clamped = fari_prune_days_clamp(current);
    int32_t delta = (dir > 0) ? 1 : ((dir < 0) ? -1 : 0);
    return fari_prune_days_clamp(clamped + delta);
}

void fari_format_bytes(uint64_t bytes, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (bytes < 1024ULL) {
        snprintf(out, cap, "%llu B", (unsigned long long)bytes);
        return;
    }
    static const char *const units[3] = {"KB", "MB", "GB"};
    double val = (double)bytes / 1024.0;
    size_t u = 0U;
    while (u < 2U && val >= 1024.0) {
        val /= 1024.0;
        ++u;
    }
    double tenths = floor(val * 10.0 + 0.5) / 10.0;
    if (u < 2U && tenths >= 1024.0) {
        val = tenths / 1024.0;
        ++u;
        tenths = floor(val * 10.0 + 0.5) / 10.0;
    }
    if (tenths >= 10.0) {
        double whole = floor(val + 0.5);
        if (u < 2U && whole >= 1024.0) {
            whole /= 1024.0;
            ++u;
            tenths = floor(whole * 10.0 + 0.5) / 10.0;
            if (tenths < 10.0 && fabs(tenths - floor(tenths)) >= 0.05) {
                snprintf(out, cap, "%.1f %s", tenths, units[u]);
                return;
            }
            snprintf(out, cap, "%.0f %s", tenths, units[u]);
            return;
        }
        snprintf(out, cap, "%.0f %s", whole, units[u]);
        return;
    }
    if (fabs(tenths - floor(tenths)) < 0.05) {
        snprintf(out, cap, "%.0f %s", tenths, units[u]);
    } else {
        snprintf(out, cap, "%.1f %s", tenths, units[u]);
    }
}

void fari_storage_bar_shares(uint64_t library_bytes, uint64_t audio_bytes, uint64_t prep_bytes, float track_w,
                             float min_share_px, float out_widths[3]) {
    if (out_widths == NULL) {
        return;
    }
    out_widths[0] = 0.0f;
    out_widths[1] = 0.0f;
    out_widths[2] = 0.0f;
    if (track_w <= 0.0f) {
        return;
    }
    uint64_t vals[3] = {library_bytes, audio_bytes, prep_bytes};
    uint64_t total = library_bytes + audio_bytes + prep_bytes;
    int nonzero = 0;
    int last_nz = -1;
    for (int i = 0; i < 3; ++i) {
        if (vals[i] > 0ULL) {
            ++nonzero;
            last_nz = i;
        }
    }
    if (nonzero == 0 || total == 0ULL) {
        return;
    }
    if (nonzero == 1) {
        out_widths[last_nz] = track_w;
        return;
    }
    float min_px = (min_share_px > 0.0f) ? fminf(min_share_px, track_w / (float)nonzero) : 0.0f;
    bool clamped[3] = {false, false, false};
    for (int iter = 0; iter < 4; ++iter) {
        float clamped_w = 0.0f;
        uint64_t free_bytes = 0ULL;
        for (int i = 0; i < 3; ++i) {
            if (vals[i] == 0ULL) {
                out_widths[i] = 0.0f;
            } else if (clamped[i]) {
                out_widths[i] = min_px;
                clamped_w += min_px;
            } else {
                free_bytes += vals[i];
            }
        }
        float rem_w = fmaxf(0.0f, track_w - clamped_w);
        bool added_clamp = false;
        for (int i = 0; i < 3; ++i) {
            if (vals[i] > 0ULL && !clamped[i]) {
                float w = (free_bytes > 0ULL) ? (float)((double)vals[i] / (double)free_bytes) * rem_w : 0.0f;
                if (w < min_px) {
                    clamped[i] = true;
                    out_widths[i] = min_px;
                    added_clamp = true;
                } else {
                    out_widths[i] = w;
                }
            }
        }
        if (!added_clamp) {
            break;
        }
    }
    float sum = out_widths[0] + out_widths[1] + out_widths[2];
    int adjust_idx = last_nz;
    for (int i = 0; i < 3; ++i) {
        if (vals[i] > 0ULL && !clamped[i]) {
            adjust_idx = i;
        }
    }
    if (adjust_idx >= 0) {
        out_widths[adjust_idx] = fmaxf(min_px, out_widths[adjust_idx] + (track_w - sum));
    }
}

bool fari_storage_parse_json(const char *json, fari_storage_info *out, char *err_buf, size_t err_cap) {
    if (err_buf != NULL && err_cap > 0U) {
        err_buf[0] = '\0';
    }
    if (json == NULL || out == NULL) {
        return false;
    }
    *out = (fari_storage_info){0};
    snprintf(out->keep, sizeof out->keep, "everything");
    out->logs_keep = true;

    const char *start = skip_ws(json);
    if (*start != '{') {
        return false;
    }
    const char *end = find_matching_brace(start);
    if (end == NULL) {
        return false;
    }

    const char *obj = start;
    const char *obj_end = end;
    bool ok_val = false;
    if (extract_direct_bool(start, end, "ok", &ok_val)) {
        if (!ok_val) {
            const char *err_obj = find_obj_field(start, end, "error");
            if (err_obj != NULL && *err_obj == '{') {
                const char *err_end = find_matching_brace(err_obj);
                if (err_end != NULL && err_end <= end && err_buf != NULL && err_cap > 0U) {
                    (void)extract_direct_string(err_obj, err_end, "message", err_buf, err_cap);
                }
            }
            return false;
        }
        const char *res = find_obj_field(start, end, "result");
        if (res == NULL || *res != '{') {
            return false;
        }
        const char *res_end = find_matching_brace(res);
        if (res_end == NULL || res_end > end) {
            return false;
        }
        obj = res;
        obj_end = res_end;
    }

    const char *lib = find_obj_field(obj, obj_end, "library");
    const char *ac = find_obj_field(obj, obj_end, "audio_cache");
    const char *pc = find_obj_field(obj, obj_end, "prep_cache");
    if (lib == NULL || *lib != '{' || ac == NULL || *ac != '{' || pc == NULL || *pc != '{') {
        return false;
    }
    const char *lib_end = find_matching_brace(lib);
    const char *ac_end = find_matching_brace(ac);
    const char *pc_end = find_matching_brace(pc);
    if (lib_end == NULL || lib_end > obj_end || ac_end == NULL || ac_end > obj_end || pc_end == NULL ||
        pc_end > obj_end) {
        return false;
    }

    (void)extract_direct_string(obj, obj_end, "root", out->root, sizeof out->root);
    (void)extract_direct_string(obj, obj_end, "root_source", out->root_source, sizeof out->root_source);

    bool ok_lib = extract_direct_u64(lib, lib_end, "bytes", &out->library_bytes);
    (void)extract_direct_u64(lib, lib_end, "readings", &out->library_readings);
    (void)extract_direct_u64(lib, lib_end, "takes", &out->library_takes);

    bool ok_ac = extract_direct_u64(ac, ac_end, "bytes", &out->audio_cache_bytes);
    (void)extract_direct_u64(ac, ac_end, "entries", &out->audio_cache_entries);
    (void)extract_direct_u64(ac, ac_end, "max_bytes", &out->audio_cache_max_bytes);

    bool ok_pc = extract_direct_u64(pc, pc_end, "bytes", &out->prep_cache_bytes);
    (void)extract_direct_u64(pc, pc_end, "entries", &out->prep_cache_entries);
    (void)extract_direct_u64(pc, pc_end, "max_bytes", &out->prep_cache_max_bytes);

    if (!ok_lib || !ok_ac || !ok_pc) {
        return false;
    }

    if (!extract_direct_u64(obj, obj_end, "total_bytes", &out->total_bytes)) {
        out->total_bytes = out->library_bytes + out->audio_cache_bytes + out->prep_cache_bytes;
    }
    (void)extract_direct_string(obj, obj_end, "keep", out->keep, sizeof out->keep);
    (void)extract_direct_bool(obj, obj_end, "logs_keep", &out->logs_keep);
    uint64_t pdays = 0ULL;
    if (extract_direct_u64(obj, obj_end, "prune_audio_days", &pdays)) {
        out->prune_audio_days = (pdays > (uint64_t)FARI_PRUNE_DAYS_MAX) ? (int32_t)FARI_PRUNE_DAYS_MAX : (int32_t)pdays;
    }
    out->valid = true;
    return true;
}

fari_clear_action fari_clear_arm_press(fari_clear_arm_state *st, fari_clear_target target, uint64_t now_ms) {
    if (st == NULL || target == FARI_CLEAR_NONE) {
        return FARI_CLEAR_ACT_NONE;
    }
    if (st->armed == target && now_ms >= st->armed_at_ms &&
        (now_ms - st->armed_at_ms) < (uint64_t)FARI_CLEAR_ARM_TIMEOUT_MS) {
        st->armed = FARI_CLEAR_NONE;
        st->armed_at_ms = 0U;
        return FARI_CLEAR_ACT_CONFIRM;
    }
    st->armed = target;
    st->armed_at_ms = now_ms;
    return FARI_CLEAR_ACT_ARMED;
}

bool fari_clear_arm_tick(fari_clear_arm_state *st, uint64_t now_ms) {
    if (st == NULL || st->armed == FARI_CLEAR_NONE) {
        return false;
    }
    if (now_ms >= st->armed_at_ms && (now_ms - st->armed_at_ms) >= (uint64_t)FARI_CLEAR_ARM_TIMEOUT_MS) {
        st->armed = FARI_CLEAR_NONE;
        st->armed_at_ms = 0U;
        return true;
    }
    return false;
}

bool fari_clear_arm_disarm(fari_clear_arm_state *st) {
    if (st == NULL || st->armed == FARI_CLEAR_NONE) {
        return false;
    }
    st->armed = FARI_CLEAR_NONE;
    st->armed_at_ms = 0U;
    return true;
}

bool fari_clear_arm_is_armed(const fari_clear_arm_state *st, fari_clear_target target, uint64_t now_ms) {
    if (st == NULL || target == FARI_CLEAR_NONE || st->armed != target) {
        return false;
    }
    return now_ms >= st->armed_at_ms && (now_ms - st->armed_at_ms) < (uint64_t)FARI_CLEAR_ARM_TIMEOUT_MS;
}

/* --- Recent readings: JSON parser, formatting, and focus movement --- */

bool fari_recent_parse_json(const char *json, fari_recent_list *out, char *err_buf, size_t err_cap) {
    if (err_buf != NULL && err_cap > 0U) {
        err_buf[0] = '\0';
    }
    if (json == NULL || out == NULL) {
        return false;
    }
    *out = (fari_recent_list){0};

    const char *start = skip_ws(json);
    const char *arr = NULL;
    const char *arr_end = NULL;
    if (*start == '{') {
        const char *end = find_matching_brace(start);
        if (end == NULL) {
            return false;
        }
        bool ok_val = false;
        if (!extract_direct_bool(start, end, "ok", &ok_val)) {
            return false;
        }
        if (!ok_val) {
            const char *err_obj = find_obj_field(start, end, "error");
            if (err_obj != NULL && *err_obj == '{') {
                const char *err_end = find_matching_brace(err_obj);
                if (err_end != NULL && err_end <= end && err_buf != NULL && err_cap > 0U) {
                    (void)extract_direct_string(err_obj, err_end, "message", err_buf, err_cap);
                }
            }
            return false;
        }
        arr = find_obj_field(start, end, "result");
        if (arr == NULL || *arr != '[') {
            return false;
        }
        arr_end = find_matching_bracket(arr);
        if (arr_end == NULL || arr_end > end) {
            return false;
        }
    } else if (*start == '[') {
        arr = start;
        arr_end = find_matching_bracket(arr);
        if (arr_end == NULL) {
            return false;
        }
    } else {
        return false;
    }

    const char *p = arr + 1;
    while (p < arr_end && out->count < (size_t)FARI_MAX_RECENT_READINGS) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            return false;
        }
        const char *oe = find_matching_brace(p);
        if (oe == NULL || oe > arr_end) {
            return false;
        }
        fari_recent_reading item = {0};
        item.speakers = 1;
        snprintf(item.kind, sizeof item.kind, "speak");
        if (extract_direct_string(p, oe, "id", item.id, sizeof item.id) && item.id[0] != '\0') {
            (void)extract_direct_string(p, oe, "title", item.title, sizeof item.title);
            char kind_tmp[24] = "";
            if (extract_direct_string(p, oe, "kind", kind_tmp, sizeof kind_tmp) && kind_tmp[0] != '\0') {
                snprintf(item.kind, sizeof item.kind, "%s", kind_tmp);
            }
            (void)extract_direct_string(p, oe, "created_at", item.created_at, sizeof item.created_at);
            (void)extract_direct_string(p, oe, "voice", item.voice, sizeof item.voice);
            double spk = 0.0;
            if (extract_direct_double(p, oe, "speakers", &spk) && isfinite(spk) && spk >= 1.0) {
                item.speakers = (spk > 99.0) ? 99 : (int32_t)llround(spk);
            }
            bool ha = false;
            if (extract_direct_bool(p, oe, "has_audio", &ha)) {
                item.has_audio = ha;
            }
            double secs = 0.0;
            if (extract_direct_double(p, oe, "audio_seconds", &secs) && isfinite(secs) && secs >= 0.0) {
                item.has_duration = true;
                item.audio_seconds = secs;
            }
            out->items[out->count++] = item;
        }
        p = oe + 1;
    }
    return true;
}

void fari_recent_format_duration(bool has_duration, double audio_seconds, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (!has_duration || !isfinite(audio_seconds) || audio_seconds < 0.0) {
        return;
    }
    long long total = llround(audio_seconds);
    if (total < 0) {
        total = 0;
    }
    long long hours = total / 3600;
    long long mins = (total % 3600) / 60;
    long long secs = total % 60;
    if (hours > 0) {
        snprintf(out, cap, "%lld:%02lld:%02lld", hours, mins, secs);
    } else {
        snprintf(out, cap, "%lld:%02lld", mins, secs);
    }
}

/* Civil calendar day index (days since 1970-01-01) from proleptic Gregorian Y-M-D. */
static int64_t civil_days(int64_t y, unsigned m, unsigned d) {
    y -= (m <= 2U) ? 1 : 0;
    int64_t era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = (unsigned)(y - era * 400);
    unsigned doy = (153U * (m + (m > 2U ? (unsigned)-3 : 9U)) + 2U) / 5U + d - 1U;
    unsigned doe = yoe * 365U + yoe / 4U - yoe / 100U + doy;
    return era * 146097 + (int64_t)doe - 719468;
}

static bool parse_2digits(const char *s, int *out) {
    if (!isdigit((unsigned char)s[0]) || !isdigit((unsigned char)s[1])) {
        return false;
    }
    *out = (s[0] - '0') * 10 + (s[1] - '0');
    return true;
}

static bool parse_iso8601_epoch(const char *s, int64_t *out_epoch) {
    if (s == NULL || strlen(s) < 19U) {
        return false;
    }
    int y_hi = 0;
    int y_lo = 0;
    int mo = 0;
    int da = 0;
    int ho = 0;
    int mi = 0;
    int se = 0;
    if (!parse_2digits(s, &y_hi) || !parse_2digits(s + 2, &y_lo) || s[4] != '-' || !parse_2digits(s + 5, &mo) ||
        s[7] != '-' || !parse_2digits(s + 8, &da) || (s[10] != 'T' && s[10] != 't' && s[10] != ' ') ||
        !parse_2digits(s + 11, &ho) || s[13] != ':' || !parse_2digits(s + 14, &mi) || s[16] != ':' ||
        !parse_2digits(s + 17, &se)) {
        return false;
    }
    if (mo < 1 || mo > 12 || da < 1 || da > 31 || ho < 0 || ho > 23 || mi < 0 || mi > 59 || se < 0 || se > 60) {
        return false;
    }
    const char *p = s + 19;
    if (*p == '.') {
        ++p;
        while (isdigit((unsigned char)*p)) {
            ++p;
        }
    }
    int64_t tz_offset = 0;
    if (*p == 'Z' || *p == 'z' || *p == '\0') {
        tz_offset = 0;
    } else if (*p == '+' || *p == '-') {
        int sign = (*p == '+') ? 1 : -1;
        ++p;
        int tzh = 0;
        int tzm = 0;
        if (!parse_2digits(p, &tzh)) {
            return false;
        }
        p += 2;
        if (*p == ':') {
            ++p;
        }
        if (*p != '\0') {
            if (!parse_2digits(p, &tzm)) {
                return false;
            }
        }
        tz_offset = (int64_t)sign * ((int64_t)tzh * 3600 + (int64_t)tzm * 60);
    } else {
        return false;
    }
    int64_t year = (int64_t)(y_hi * 100 + y_lo);
    int64_t days = civil_days(year, (unsigned)mo, (unsigned)da);
    *out_epoch = days * 86400 + (int64_t)ho * 3600 + (int64_t)mi * 60 + (int64_t)se - tz_offset;
    return true;
}

static void append_meta_part(char *out, size_t cap, size_t *io_len, const char *part) {
    if (part == NULL || part[0] == '\0' || *io_len + 1U >= cap) {
        return;
    }
    if (*io_len > 0U) {
        int n = snprintf(out + *io_len, cap - *io_len, ", ");
        if (n > 0) {
            size_t adv = (size_t)n;
            *io_len += (adv < cap - *io_len) ? adv : (cap - *io_len - 1U);
        }
    }
    int n = snprintf(out + *io_len, cap - *io_len, "%s", part);
    if (n > 0) {
        size_t adv = (size_t)n;
        *io_len += (adv < cap - *io_len) ? adv : (cap - *io_len - 1U);
    }
}

void fari_recent_format_meta(const fari_recent_reading *item, int64_t now_epoch, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (item == NULL) {
        return;
    }
    size_t len = 0U;

    int64_t item_epoch = 0;
    if (parse_iso8601_epoch(item->created_at, &item_epoch)) {
        time_t t_item = (time_t)item_epoch;
        time_t t_now = (time_t)now_epoch;
        struct tm tm_item = {0};
        struct tm tm_now = {0};
        if (localtime_r(&t_item, &tm_item) != NULL && localtime_r(&t_now, &tm_now) != NULL) {
            int64_t d_item = civil_days((int64_t)tm_item.tm_year + 1900, (unsigned)(tm_item.tm_mon + 1),
                                        (unsigned)tm_item.tm_mday);
            int64_t d_now =
                civil_days((int64_t)tm_now.tm_year + 1900, (unsigned)(tm_now.tm_mon + 1), (unsigned)tm_now.tm_mday);
            int64_t diff = d_now - d_item;
            char when[32] = "";
            if (diff == 0) {
                snprintf(when, sizeof when, "Today %02d:%02d", tm_item.tm_hour, tm_item.tm_min);
            } else if (diff == 1) {
                snprintf(when, sizeof when, "Yesterday %02d:%02d", tm_item.tm_hour, tm_item.tm_min);
            } else {
                static const char *const MONTHS[12] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
                int m_idx = (tm_item.tm_mon >= 0 && tm_item.tm_mon < 12) ? tm_item.tm_mon : 0;
                snprintf(when, sizeof when, "%s %d", MONTHS[m_idx], tm_item.tm_mday);
            }
            append_meta_part(out, cap, &len, when);
        }
    }

    bool is_region = (strcmp(item->kind, "region") == 0);
    if (!item->has_audio) {
        if (is_region) {
            append_meta_part(out, cap, &len, "screen capture");
        }
        append_meta_part(out, cap, &len, "text only");
        return;
    }

    if (item->voice[0] != '\0') {
        append_meta_part(out, cap, &len, item->voice);
    }
    if (item->speakers > 1) {
        char spk_buf[32];
        snprintf(spk_buf, sizeof spk_buf, "%d voices", (int)item->speakers);
        append_meta_part(out, cap, &len, spk_buf);
    } else if (is_region) {
        append_meta_part(out, cap, &len, "screen capture");
    }
}

int32_t fari_recent_focus_move(int32_t current_focus, size_t shown_count, int dir) {
    if (shown_count == 0U) {
        return -1;
    }
    int32_t max_idx = (int32_t)shown_count - 1;
    if (current_focus > max_idx) {
        current_focus = max_idx;
    }
    if (current_focus < -1) {
        current_focus = -1;
    }
    if (dir > 0) {
        if (current_focus < 0) {
            return 0;
        }
        return (current_focus < max_idx) ? (current_focus + 1) : max_idx;
    }
    if (dir < 0) {
        if (current_focus <= 0) {
            return -1;
        }
        return current_focus - 1;
    }
    return current_focus;
}

static size_t parse_json_str_array(const char *obj, const char *obj_end, const char *field, char *dst_base,
                                   size_t max_items, size_t item_cap) {
    const char *arr = find_obj_field(obj, obj_end, field);
    if (arr == NULL || *arr != '[') {
        return 0U;
    }
    const char *arr_end = find_matching_bracket(arr);
    if (arr_end == NULL || arr_end > obj_end) {
        return 0U;
    }
    size_t count = 0U;
    const char *p = arr + 1;
    while (p < arr_end && count < max_items) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '"') {
            break;
        }
        char *slot = dst_base + count * item_cap;
        if (parse_json_str(&p, slot, item_cap) && slot[0] != '\0') {
            ++count;
        }
    }
    return count;
}

static void parse_keys_snapshot(const char *root, const char *root_end, fari_route_catalog *out) {
    const char *arr = find_obj_field(root, root_end, "keys");
    if (arr == NULL || *arr != '[') {
        return;
    }
    const char *arr_end = find_matching_bracket(arr);
    if (arr_end == NULL || arr_end > root_end) {
        return;
    }
    const char *p = arr + 1;
    while (p < arr_end && out->key_count < (size_t)FARI_MAX_KEYS) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *oe = find_matching_brace(p);
        if (oe == NULL || oe > arr_end) {
            break;
        }
        fari_key_record k = {0};
        (void)extract_direct_string(p, oe, "host", k.host, sizeof k.host);
        (void)extract_direct_string(p, oe, "provider", k.provider, sizeof k.provider);
        (void)extract_direct_string(p, oe, "source", k.source, sizeof k.source);
        (void)extract_direct_string(p, oe, "source_kind", k.source_kind, sizeof k.source_kind);
        (void)extract_direct_string(p, oe, "fingerprint_short", k.fingerprint_short, sizeof k.fingerprint_short);
        (void)extract_direct_string(p, oe, "tier", k.tier, sizeof k.tier);
        (void)extract_direct_string(p, oe, "warning", k.warning, sizeof k.warning);
        (void)extract_direct_bool(p, oe, "configured", &k.configured);
        bool has_tier_app = extract_direct_bool(p, oe, "tier_applicable", &k.tier_applicable);
        const char *at_field = find_obj_field(p, oe, "available_tiers");
        if (at_field != NULL && *at_field == '[') {
            k.available_tier_count = parse_json_str_array(p, oe, "available_tiers", &k.available_tiers[0][0], 4U,
                                                          sizeof k.available_tiers[0]);
        }
        if (!has_tier_app) {
            if (strcasecmp(k.provider, "gemini") == 0 || strcasecmp(k.provider, "elevenlabs") == 0) {
                k.tier_applicable = true;
            } else {
                k.tier_applicable = false;
            }
        }
        if (!k.tier_applicable) {
            k.available_tier_count = 0U;
        } else if (at_field == NULL || k.available_tier_count == 0U) {
            copy_text(k.available_tiers[0], sizeof k.available_tiers[0], "free");
            copy_text(k.available_tiers[1], sizeof k.available_tiers[1], "paid");
            k.available_tier_count = 2U;
        }
        k.capability_count = parse_json_str_array(p, oe, "capabilities", &k.capabilities[0][0],
                                                  (size_t)FARI_MAX_KEY_ITEMS, sizeof k.capabilities[0]);
        k.missing_perm_count = parse_json_str_array(p, oe, "missing_permissions", &k.missing_permissions[0][0],
                                                    (size_t)FARI_MAX_KEY_ITEMS, sizeof k.missing_permissions[0]);
        k.disabled_feat_count = parse_json_str_array(p, oe, "disabled_features", &k.disabled_features[0][0],
                                                     (size_t)FARI_MAX_KEY_ITEMS, sizeof k.disabled_features[0]);
        const char *av = find_obj_field(p, oe, "allowance");
        if (av != NULL && *av == '{') {
            const char *ae = find_matching_brace(av);
            if (ae != NULL && ae <= oe) {
                double rem = 0.0;
                double lim = 0.0;
                double cnt = 0.0;
                bool has_rem = extract_direct_double(av, ae, "remaining", &rem);
                bool has_lim = extract_direct_double(av, ae, "character_limit", &lim);
                bool has_cnt = extract_direct_double(av, ae, "character_count", &cnt);
                if (has_rem || has_lim) {
                    k.has_allowance = true;
                    k.allowance_limit = has_lim ? (int64_t)llround(lim) : 0;
                    k.allowance_count = has_cnt ? (int64_t)llround(cnt) : 0;
                    if (has_rem) {
                        k.allowance_remaining = (int64_t)llround(rem);
                    } else {
                        int64_t diff = k.allowance_limit - k.allowance_count;
                        k.allowance_remaining = (diff > 0) ? diff : 0;
                    }
                }
            }
        }
        if (k.host[0] != '\0' || k.provider[0] != '\0') {
            out->keys[out->key_count++] = k;
        }
        p = oe + 1;
    }
}

bool fari_key_tier_applicable(const fari_key_record *key) {
    if (key == NULL) {
        return false;
    }
    return key->tier_applicable;
}

bool fari_key_has_capability(const fari_key_record *key, const char *cap) {
    if (key == NULL || cap == NULL || cap[0] == '\0') {
        return false;
    }
    for (size_t i = 0U; i < key->capability_count; ++i) {
        const char *c = key->capabilities[i];
        if (strcasecmp(c, cap) == 0) {
            return true;
        }
        if (strcasecmp(cap, "sfx") == 0 &&
            (strcasecmp(c, "sound_effects") == 0 || strcasecmp(c, "sound_generation") == 0)) {
            return true;
        }
        if (strcasecmp(cap, "tts") == 0 &&
            (strcasecmp(c, "speech") == 0 || strcasecmp(c, "text_to_speech") == 0)) {
            return true;
        }
    }
    return false;
}

const fari_key_record *fari_catalog_find_key_with_capability(const fari_route_catalog *cat, const char *cap) {
    if (cat == NULL || cap == NULL || cap[0] == '\0') {
        return NULL;
    }
    for (size_t i = 0U; i < cat->key_count; ++i) {
        if (fari_key_has_capability(&cat->keys[i], cap)) {
            return &cat->keys[i];
        }
    }
    return NULL;
}

bool fari_key_may_train(const fari_key_record *key) {
    if (key == NULL || strcasecmp(key->tier, "free") != 0) {
        return false;
    }
    return strcasecmp(key->provider, "gemini") == 0 || strstr(key->host, "generativelanguage") != NULL;
}

static void append_token_unique(char *out, size_t cap, const char *tok) {
    if (out == NULL || cap == 0U || tok == NULL || tok[0] == '\0') {
        return;
    }
    size_t tlen = strlen(tok);
    const char *p = out;
    while ((p = strstr(p, tok)) != NULL) {
        bool left_ok = (p == out || p[-1] == ' ');
        bool right_ok = (p[tlen] == '\0' || p[tlen] == ' ');
        if (left_ok && right_ok) {
            return;
        }
        p += tlen;
    }
    size_t cur = strlen(out);
    if (cur > 0U && cur + 1U < cap) {
        out[cur++] = ' ';
        out[cur] = '\0';
    }
    if (cur < cap) {
        snprintf(out + cur, cap - cur, "%s", tok);
    }
}

void fari_key_format_can_do(const fari_route_catalog *cat, const fari_key_record *key, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (key == NULL) {
        return;
    }
    if (key->capability_count > 0U) {
        for (size_t i = 0U; i < key->capability_count; ++i) {
            const char *c = key->capabilities[i];
            if (strcasecmp(c, "tts") == 0 || strcasecmp(c, "text_to_speech") == 0) {
                append_token_unique(out, cap, "speech");
            } else if (strcasecmp(c, "sfx") == 0 || strcasecmp(c, "sound_effects") == 0 ||
                       strcasecmp(c, "sound_generation") == 0) {
                append_token_unique(out, cap, "sfx");
            } else {
                append_token_unique(out, cap, c);
            }
        }
        return;
    }
    bool has_prep = false;
    bool has_speech = false;
    const char *prov = key->provider;
    if (strcasecmp(prov, "openrouter") == 0 || strcasecmp(prov, "gemini") == 0 || strcasecmp(prov, "openai") == 0) {
        has_prep = true;
        has_speech = true;
    } else if (strcasecmp(prov, "elevenlabs") == 0) {
        has_speech = true;
    } else if (strcasecmp(prov, "groq") == 0) {
        has_prep = true;
    }
    if (cat != NULL && prov[0] != '\0') {
        size_t plen = strlen(prov);
        for (size_t i = 0U; i < cat->count; ++i) {
            const fari_route_item *it = &cat->items[i];
            if (!it->is_setup && strncasecmp(it->route, prov, plen) == 0 && it->route[plen] == ':') {
                has_speech = true;
                break;
            }
        }
        for (size_t i = 0U; i < cat->prep_count; ++i) {
            if (strcasecmp(cat->prep_items[i].backend, prov) == 0) {
                has_prep = true;
                break;
            }
        }
        for (size_t i = 0U; i < cat->prep_entry_count; ++i) {
            if (strcasecmp(cat->prep_entries[i].backend, prov) == 0) {
                has_prep = true;
                break;
            }
        }
    }
    if (has_prep && has_speech) {
        snprintf(out, cap, "prep speech");
    } else if (has_speech) {
        snprintf(out, cap, "speech");
    } else if (has_prep) {
        snprintf(out, cap, "prep");
    }
}

void fari_key_format_allowance(const fari_key_record *key, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (key == NULL || !key->has_allowance) {
        return;
    }
    int64_t rem = (key->allowance_remaining > 0) ? key->allowance_remaining : 0;
    if (rem >= 1000000) {
        if (rem % 1000000 == 0) {
            snprintf(out, cap, "%lldm left", (long long)(rem / 1000000));
        } else {
            snprintf(out, cap, "%.1fm left", (double)rem / 1000000.0);
        }
    } else if (rem >= 1000) {
        if (rem % 1000 == 0) {
            snprintf(out, cap, "%lldk left", (long long)(rem / 1000));
        } else {
            snprintf(out, cap, "%.1fk left", (double)rem / 1000.0);
        }
    } else {
        snprintf(out, cap, "%lld left", (long long)rem);
    }
}

static bool key_list_contains(const char arr[][32], size_t count, const char *val) {
    for (size_t i = 0U; i < count; ++i) {
        if (strcasecmp(arr[i], val) == 0) {
            return true;
        }
    }
    return false;
}

void fari_key_format_note(const fari_key_record *key, bool lowercase, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (key == NULL || (key->missing_perm_count == 0U && key->disabled_feat_count == 0U)) {
        return;
    }
    size_t pos = 0U;
    if (key->missing_perm_count > 0U) {
        int w = snprintf(out + pos, cap - pos, "%s", lowercase ? "missing: " : "Missing: ");
        if (w > 0 && (size_t)w < cap - pos) {
            pos += (size_t)w;
        }
        for (size_t i = 0U; i < key->missing_perm_count && pos + 2U < cap; ++i) {
            w = snprintf(out + pos, cap - pos, "%s%s", (i > 0U) ? ", " : "", key->missing_permissions[i]);
            if (w > 0 && (size_t)w < cap - pos) {
                pos += (size_t)w;
            }
        }
    }
    bool extra_disabled = false;
    for (size_t i = 0U; i < key->disabled_feat_count; ++i) {
        if (!key_list_contains(key->missing_permissions, key->missing_perm_count, key->disabled_features[i])) {
            extra_disabled = true;
            break;
        }
    }
    if (extra_disabled && pos + 4U < cap) {
        int w = snprintf(out + pos, cap - pos, "%s%s", (pos > 0U) ? "; " : "",
                         (lowercase || pos > 0U) ? "disabled: " : "Disabled: ");
        if (w > 0 && (size_t)w < cap - pos) {
            pos += (size_t)w;
        }
        bool first = true;
        for (size_t i = 0U; i < key->disabled_feat_count && pos + 2U < cap; ++i) {
            if (key_list_contains(key->missing_permissions, key->missing_perm_count, key->disabled_features[i])) {
                continue;
            }
            w = snprintf(out + pos, cap - pos, "%s%s", first ? "" : ", ", key->disabled_features[i]);
            first = false;
            if (w > 0 && (size_t)w < cap - pos) {
                pos += (size_t)w;
            }
        }
    }
}

const char *fari_key_provider_display_name(const fari_key_record *key) {
    if (key == NULL) {
        return "";
    }
    if (strcasecmp(key->provider, "openrouter") == 0) {
        return "OpenRouter";
    }
    if (strcasecmp(key->provider, "gemini") == 0) {
        return "Gemini";
    }
    if (strcasecmp(key->provider, "openai") == 0) {
        return "OpenAI";
    }
    if (strcasecmp(key->provider, "groq") == 0) {
        return "Groq";
    }
    if (strcasecmp(key->provider, "elevenlabs") == 0) {
        return "ElevenLabs";
    }
    return (key->provider[0] != '\0') ? key->provider : key->host;
}

bool fari_key_can_unbind(const fari_key_record *key) {
    if (key == NULL || !key->configured) {
        return false;
    }
    return (strcmp(key->source_kind, "keyring") == 0 || strcmp(key->source_kind, "pass") == 0 ||
            strcmp(key->source_kind, "rbw") == 0);
}

void fari_key_format_provenance(const fari_key_record *key, bool lowercase, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (key == NULL || !key->configured || key->source_kind[0] == '\0' || strcmp(key->source_kind, "none") == 0) {
        snprintf(out, cap, "%s", lowercase ? "not set" : "Not set");
        return;
    }
    char base[144] = "";
    if (strcmp(key->source_kind, "keyring") == 0) {
        copy_text(base, sizeof base, "keyring");
    } else if (strcmp(key->source_kind, "rbw") == 0) {
        copy_text(base, sizeof base, "rbw");
    } else if (strcmp(key->source_kind, "authinfo") == 0) {
        copy_text(base, sizeof base, "legacy authinfo");
    } else if (key->source[0] != '\0') {
        copy_text(base, sizeof base, key->source);
    } else {
        copy_text(base, sizeof base, key->source_kind);
    }
    if (key->fingerprint_short[0] != '\0') {
        snprintf(out, cap, "%s #%.12s", base, key->fingerprint_short);
    } else {
        snprintf(out, cap, "%s", base);
    }
}

bool fari_key_browse_parse_json(const char *json, char *status_out, size_t status_cap,
                                fari_key_browse_entry *entries, size_t cap, size_t *out_count,
                                char *err_out, size_t err_cap) {
    if (status_out != NULL && status_cap > 0U) {
        status_out[0] = '\0';
    }
    if (out_count != NULL) {
        *out_count = 0U;
    }
    if (err_out != NULL && err_cap > 0U) {
        err_out[0] = '\0';
    }
    if (json == NULL) {
        return false;
    }
    const char *start = skip_ws(json);
    if (*start != '{') {
        return false;
    }
    const char *obj_end = find_matching_brace(start);
    if (obj_end == NULL) {
        return false;
    }
    const char *payload = start;
    const char *payload_end = obj_end;
    bool ok_val = false;
    if (extract_direct_bool(start, obj_end, "ok", &ok_val)) {
        if (!ok_val) {
            const char *eobj = find_obj_field(start, obj_end, "error");
            if (eobj != NULL && *eobj == '{' && err_out != NULL && err_cap > 0U) {
                const char *ee = find_matching_brace(eobj);
                if (ee != NULL && ee <= obj_end) {
                    (void)extract_direct_string(eobj, ee, "message", err_out, err_cap);
                }
            }
            return false;
        }
        const char *res = find_obj_field(start, obj_end, "result");
        if (res != NULL && *res == '{') {
            const char *re = find_matching_brace(res);
            if (re != NULL && re <= obj_end) {
                payload = res;
                payload_end = re;
            }
        }
    }
    if (status_out != NULL && status_cap > 0U) {
        (void)extract_direct_string(payload, payload_end, "status", status_out, status_cap);
    }
    if (err_out != NULL && err_cap > 0U) {
        (void)extract_direct_string(payload, payload_end, "error", err_out, err_cap);
    }
    if (entries == NULL || cap == 0U) {
        return true;
    }
    const char *arr = find_obj_field(payload, payload_end, "entries");
    if (arr == NULL || *arr != '[') {
        return true;
    }
    const char *arr_end = find_matching_bracket(arr);
    if (arr_end == NULL || arr_end > payload_end) {
        return false;
    }
    size_t count = 0U;
    const char *p = arr + 1;
    while (p < arr_end && count < cap) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p == '"') {
            char name[160] = "";
            if (!parse_json_str(&p, name, sizeof name)) {
                break;
            }
            if (name[0] != '\0') {
                fari_key_browse_entry *slot = &entries[count++];
                *slot = (fari_key_browse_entry){0};
                copy_text(slot->id, sizeof slot->id, name);
                copy_text(slot->label, sizeof slot->label, name);
            }
        } else if (*p == '{') {
            const char *oe = find_matching_brace(p);
            if (oe == NULL || oe > arr_end) {
                break;
            }
            char id[128] = "";
            char name[128] = "";
            char folder[128] = "";
            (void)extract_direct_string(p, oe, "id", id, sizeof id);
            (void)extract_direct_string(p, oe, "name", name, sizeof name);
            (void)extract_direct_string(p, oe, "folder", folder, sizeof folder);
            if (id[0] != '\0' || name[0] != '\0') {
                fari_key_browse_entry *slot = &entries[count++];
                *slot = (fari_key_browse_entry){0};
                copy_text(slot->id, sizeof slot->id, id[0] != '\0' ? id : name);
                if (folder[0] != '\0' && name[0] != '\0') {
                    snprintf(slot->label, sizeof slot->label, "%s/%s", folder, name);
                } else {
                    copy_text(slot->label, sizeof slot->label, name[0] != '\0' ? name : id);
                }
            }
            p = oe + 1;
        } else {
            p = skip_json_value(p, arr_end);
        }
    }
    if (out_count != NULL) {
        *out_count = count;
    }
    return true;
}

static void parse_cast_family_voice_map(const char *obj, const char *obj_end, fari_cast_family_voice *out, size_t cap,
                                        size_t *out_count) {
    *out_count = 0U;
    if (obj == NULL || obj_end == NULL || *obj != '{') {
        return;
    }
    const char *p = obj + 1;
    while (p < obj_end && *out_count < cap) {
        p = skip_ws(p);
        if (p >= obj_end || *p == '}') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '"') {
            break;
        }
        char fam[32] = "";
        if (!parse_json_str(&p, fam, sizeof fam)) {
            break;
        }
        p = skip_ws(p);
        if (p >= obj_end || *p != ':') {
            break;
        }
        p = skip_ws(p + 1);
        if (p < obj_end && *p == '"') {
            char voice[FARI_VOICE_ID_BYTES] = "";
            if (parse_json_str(&p, voice, sizeof voice) && fam[0] != '\0' && voice[0] != '\0') {
                fari_cast_family_voice *slot = &out[(*out_count)++];
                copy_text(slot->family, sizeof slot->family, fam);
                copy_text(slot->voice, sizeof slot->voice, voice);
            }
        } else {
            p = skip_json_value(p, obj_end);
        }
    }
}

/* Reads a table setting's `value` object. Unlike a voice, an empty accent is a choice of its own. */
static bool parse_pref_table(const char *settings, const char *settings_end, const char *key,
                             fari_cast_family_voice *out, size_t *out_count, bool *out_readonly) {
    const char *entry = find_obj_field(settings, settings_end, key);
    const char *entry_end = (entry != NULL && *entry == '{') ? find_matching_brace(entry) : NULL;
    const char *value = (entry_end != NULL) ? find_obj_field(entry, entry_end, "value") : NULL;
    const char *value_end = (value != NULL && *value == '{') ? find_matching_brace(value) : NULL;
    if (value_end == NULL) {
        return false;
    }
    char origin[16] = "";
    (void)extract_direct_string(entry, entry_end, "origin", origin, sizeof origin);
    *out_readonly = strcmp(origin, "env") == 0 || strcmp(origin, "cli") == 0;
    const char *p = skip_ws(value + 1);
    while (p < value_end && *p == '"' && *out_count < (size_t)FARI_MAX_VOICE_PREFS) {
        fari_cast_family_voice slot = {0};
        if (!parse_json_str(&p, slot.family, sizeof slot.family)) {
            break;
        }
        p = skip_ws(p);
        if (p >= value_end || *p != ':') {
            break;
        }
        p = skip_ws(p + 1);
        if (*p == '"') {
            if (!parse_json_str(&p, slot.voice, sizeof slot.voice)) {
                break;
            }
            out[(*out_count)++] = slot;
        } else {
            p = skip_json_value(p, value_end);
        }
        p = skip_ws(p);
        p = (p < value_end && *p == ',') ? skip_ws(p + 1) : p;
    }
    return true;
}

/* Reads `speech.voices_avoided`: a table of family to a list of voices. */
static void parse_avoided_voices(const char *settings, const char *settings_end, fari_voice_prefs *out) {
    const char *entry = find_obj_field(settings, settings_end, "speech.voices_avoided");
    const char *entry_end = (entry != NULL && *entry == '{') ? find_matching_brace(entry) : NULL;
    const char *value = (entry_end != NULL) ? find_obj_field(entry, entry_end, "value") : NULL;
    const char *value_end = (value != NULL && *value == '{') ? find_matching_brace(value) : NULL;
    if (value_end == NULL) {
        return;
    }
    const char *p = skip_ws(value + 1);
    while (p < value_end && *p == '"') {
        char family[32] = "";
        if (!parse_json_str(&p, family, sizeof family)) {
            return;
        }
        p = skip_ws(p);
        if (p >= value_end || *p != ':') {
            return;
        }
        p = skip_ws(p + 1);
        const char *list_end = (*p == '[') ? find_matching_bracket(p) : NULL;
        if (list_end == NULL) {
            p = skip_json_value(p, value_end);
        } else {
            for (p = skip_ws(p + 1); p < list_end && *p == '"';) {
                char voice[FARI_VOICE_ID_BYTES] = "";
                if (!parse_json_str(&p, voice, sizeof voice)) {
                    return;
                }
                fari_voice_avoid_put(out, family, voice, true);
                p = skip_ws(p);
                p = (p < list_end && *p == ',') ? skip_ws(p + 1) : p;
            }
            p = list_end + 1;
        }
        p = skip_ws(p);
        p = (p < value_end && *p == ',') ? skip_ws(p + 1) : p;
    }
}

static void parse_voice_prefs(const char *root, const char *root_end, fari_voice_prefs *out) {
    const char *settings = find_obj_field(root, root_end, "settings");
    const char *end = (settings != NULL && *settings == '{') ? find_matching_brace(settings) : NULL;
    if (end == NULL || end > root_end) {
        return;
    }
    parse_setting_str_entry(settings, end, "speech.accent", &out->accent);
    parse_setting_str_entry(settings, end, "speech.voice_gender", &out->gender);
    parse_setting_str_entry(settings, end, "speech.voice_variety", &out->variety);
    parse_avoided_voices(settings, end, out);
    out->has_accents = parse_pref_table(settings, end, "speech.accents", out->accents, &out->accent_count,
                                        &out->accents_readonly);
    for (size_t i = 0U; i < out->accent_count; ++i) {
        if (out->accents[i].voice[0] == '\0') {
            copy_text(out->accents[i].voice, sizeof out->accents[i].voice, FARI_ACCENT_NATURAL);
        }
    }
    out->has_voices =
        parse_pref_table(settings, end, "speech.voices", out->voices, &out->voice_count, &out->voices_readonly);
}

/* The object at or after P in the array that closes at ARR_END, or NULL when there is none. */
static const char *next_array_object(const char *p, const char *arr_end, const char **out_end) {
    p = skip_ws(p);
    if (p < arr_end && *p == ',') {
        p = skip_ws(p + 1);
    }
    if (p >= arr_end || *p != '{') {
        return NULL;
    }
    *out_end = find_matching_brace(p);
    return (*out_end != NULL && *out_end < arr_end) ? p : NULL;
}

bool fari_accents_parse_json(const char *json, fari_accent_list *out) {
    if (json == NULL || out == NULL) {
        return false;
    }
    out->count = 0U;
    const char *root = skip_ws(json);
    const char *root_end = (*root == '{') ? find_matching_brace(root) : NULL;
    if (root_end == NULL) {
        return false;
    }
    const char *result = find_obj_field(root, root_end, "result");
    const char *result_end = (result != NULL && *result == '{') ? find_matching_brace(result) : NULL;
    if (result_end != NULL) {
        root = result;
        root_end = result_end;
    }
    const char *arr = find_obj_field(root, root_end, "accents");
    const char *arr_end = (arr != NULL && *arr == '[') ? find_matching_bracket(arr) : NULL;
    if (arr_end == NULL) {
        return true;
    }
    const char *end = NULL;
    for (const char *p = next_array_object(arr + 1, arr_end, &end); p != NULL && out->count < (size_t)FARI_MAX_ACCENTS;
         p = next_array_object(end + 1, arr_end, &end)) {
        fari_accent a = {0};
        (void)extract_direct_string(p, end, "id", a.id, sizeof a.id);
        (void)extract_direct_string(p, end, "label", a.label, sizeof a.label);
        (void)extract_direct_string(p, end, "support", a.support, sizeof a.support);
        if (a.id[0] != '\0' && strcmp(a.id, FARI_ACCENT_NATURAL) != 0) {
            out->items[out->count++] = a;
        }
    }
    return true;
}

bool fari_text_reader_parse_json(const char *json, fari_text_reader *out) {
    const char *root = (json != NULL) ? skip_ws(json) : "";
    const char *root_end = (*root == '{') ? find_matching_brace(root) : NULL;
    const char *res = (root_end != NULL) ? find_obj_field(root, root_end, "result") : NULL;
    const char *end = (res != NULL && *res == '{') ? find_matching_brace(res) : NULL;
    fari_text_reader r = {.known = true};
    if (end == NULL || !extract_direct_string(res, end, "state", r.state, sizeof r.state)) {
        return false;
    }
    (void)extract_direct_bool(res, end, "rotulus", &r.rotulus);
    (void)extract_direct_bool(res, end, "settings", &r.settings);
    (void)extract_direct_string(res, end, "reader", r.reader, sizeof r.reader);
    (void)extract_direct_string(res, end, "label", r.label, sizeof r.label);
    (void)extract_direct_string(res, end, "network", r.network, sizeof r.network);
    const char *better = find_obj_field(res, end, "suggested");
    const char *better_end = (better != NULL && *better == '{') ? find_matching_brace(better) : NULL;
    if (better_end != NULL) {
        (void)extract_direct_string(better, better_end, "label", r.suggested, sizeof r.suggested);
        (void)extract_direct_double(better, better_end, "download_bytes", &r.suggested_bytes);
    }
    *out = r;
    return true;
}

static void parse_reading_facts(const char *obj, const char *obj_end, fari_reading_facts *out) {
    (void)extract_direct_string(obj, obj_end, "language", out->language, sizeof out->language);
    out->has_altered = extract_direct_bool(obj, obj_end, "altered", &out->altered);
    (void)extract_direct_string(obj, obj_end, "change_summary", out->change_summary, sizeof out->change_summary);
    const char *arr = find_obj_field(obj, obj_end, "cast");
    const char *arr_end = (arr != NULL && *arr == '[') ? find_matching_bracket(arr) : NULL;
    if (arr_end == NULL) {
        return;
    }
    out->has_cast = true;
    const char *end = NULL;
    for (const char *p = next_array_object(arr + 1, arr_end, &end);
         p != NULL && out->cast_count < (size_t)FARI_MAX_FACT_VOICES; p = next_array_object(end + 1, arr_end, &end)) {
        fari_fact_voice v = {0};
        (void)extract_direct_string(p, end, "speaker", v.speaker, sizeof v.speaker);
        (void)extract_direct_string(p, end, "voice", v.voice, sizeof v.voice);
        (void)extract_direct_string(p, end, "accent", v.accent, sizeof v.accent);
        (void)extract_direct_string(p, end, "label", v.label, sizeof v.label);
        (void)extract_direct_string(p, end, "about", v.about, sizeof v.about);
        (void)extract_direct_bool(p, end, "drawn", &v.drawn);
        if (v.speaker[0] != '\0' || v.voice[0] != '\0') {
            out->cast[out->cast_count++] = v;
        }
    }
}

const char *fari_saved_voice(const fari_voice_prefs *prefs, const char *route, const char *family) {
    const char *own = fari_voice_pref_find(prefs->voices, prefs->voice_count, route);
    if (own == NULL || own[0] == '\0') {
        own = fari_voice_pref_find(prefs->voices, prefs->voice_count, family);
    }
    return (own != NULL && own[0] != '\0') ? own : NULL;
}

fari_voice_choice fari_voice_choice_for(const fari_voice_prefs *prefs, const char *route, const char *family) {
    if (fari_saved_voice(prefs, route, family) != NULL || strcmp(prefs->variety.value, "off") == 0) {
        return FARI_VOICE_SAME;
    }
    return (strcmp(prefs->variety.value, "any") == 0) ? FARI_VOICE_SURPRISE : FARI_VOICE_MATCHING;
}

static size_t avoided_find(const fari_voice_prefs *prefs, const char *family, const char *voice) {
    size_t i = 0U;
    while (i < prefs->avoided_count && (strcmp(prefs->avoided[i].family, family) != 0 ||
                                        strcasecmp(prefs->avoided[i].voice, voice) != 0)) {
        ++i;
    }
    return i;
}

bool fari_voice_avoided(const fari_voice_prefs *prefs, const char *family, const char *voice) {
    return prefs != NULL && avoided_find(prefs, family, voice) < prefs->avoided_count;
}

void fari_voice_avoid_put(fari_voice_prefs *prefs, const char *family, const char *voice, bool avoid) {
    size_t at = avoided_find(prefs, family, voice);
    if (!avoid && at < prefs->avoided_count) {
        --prefs->avoided_count;
        memmove(&prefs->avoided[at], &prefs->avoided[at + 1U], (prefs->avoided_count - at) * sizeof prefs->avoided[0]);
    } else if (avoid && at == prefs->avoided_count && at < (size_t)FARI_MAX_AVOIDED && voice[0] != '\0') {
        copy_text(prefs->avoided[at].family, sizeof prefs->avoided[at].family, family);
        copy_text(prefs->avoided[at].voice, sizeof prefs->avoided[at].voice, voice);
        ++prefs->avoided_count;
    }
}

bool fari_voice_match_count(const fari_cast_family *fam, const fari_accent_list *accents, const fari_voice_prefs *prefs,
                            const char *accent, const char *gender, size_t *out) {
    *out = 0U;
    if (fam == NULL || fam->voice_count == 0U) {
        return false;
    }
    bool any_accent = accent == NULL || accent[0] == '\0' || strcmp(accent, FARI_ACCENT_NATURAL) == 0;
    bool any_gender = gender == NULL || gender[0] == '\0';
    const fari_accent *a = any_accent ? NULL : fari_accent_find(accents, accent);
    size_t of_gender = 0U;
    size_t native = 0U;
    bool says_gender = false;
    bool says_accent = false;
    for (size_t i = 0U; i < fam->voice_count; ++i) {
        const fari_cast_voice *v = &fam->voices[i];
        says_gender = says_gender || v->gender[0] != '\0';
        says_accent = says_accent || v->accent[0] != '\0';
        if ((!any_gender && strcasecmp(v->gender, gender) != 0) || fari_voice_avoided(prefs, fam->id, v->id)) {
            continue;
        }
        ++of_gender;
        native += (!any_accent && (strcasecmp(v->accent, accent) == 0 ||
                                   (a != NULL && a->label[0] != '\0' && strcasecmp(v->accent, a->label) == 0)))
                      ? 1U
                      : 0U;
    }
    bool on_request = a != NULL && (strcmp(a->support, "directed") == 0 || strcmp(a->support, "unverified") == 0);
    if ((!any_gender && !says_gender) || (!any_accent && !says_accent && !on_request)) {
        return false;
    }
    *out = (any_accent || (native == 0U && on_request)) ? of_gender : native;
    return true;
}

const char *fari_voice_pref_find(const fari_cast_family_voice *entries, size_t count, const char *family) {
    for (size_t i = 0U; family != NULL && i < count; ++i) {
        if (strcmp(entries[i].family, family) == 0) {
            return entries[i].voice;
        }
    }
    return NULL;
}

void fari_voice_pref_put(fari_cast_family_voice *entries, size_t *count, const char *family, const char *value) {
    size_t i = 0U;
    while (i < *count && strcmp(entries[i].family, family) != 0) {
        ++i;
    }
    if (value == NULL) {
        if (i < *count) {
            entries[i] = entries[--*count];
        }
        return;
    }
    if (i == *count) {
        if (*count >= (size_t)FARI_MAX_VOICE_PREFS) {
            return;
        }
        ++*count;
        copy_text(entries[i].family, sizeof entries[i].family, family);
    }
    copy_text(entries[i].voice, sizeof entries[i].voice, value);
}

/* False only when memory runs out, so a list is never shown with voices missing. */
static bool parse_cast_snapshot(const char *root, const char *root_end, fari_cast_snapshot *out) {
    const char *cval = find_obj_field(root, root_end, "cast");
    if (cval == NULL || *cval != '{') {
        return true;
    }
    const char *cend = find_matching_brace(cval);
    if (cend == NULL || cend > root_end) {
        return true;
    }
    out->present = true;

    /* 1. families */
    const char *fams = find_obj_field(cval, cend, "families");
    if (fams != NULL && *fams == '[') {
        const char *fend = find_matching_bracket(fams);
        if (fend != NULL && fend <= cend) {
            const char *p = fams + 1;
            while (p < fend && out->family_count < (size_t)FARI_MAX_CAST_FAMILIES) {
                p = skip_ws(p);
                if (p >= fend || *p == ']') {
                    break;
                }
                if (*p == ',') {
                    ++p;
                    continue;
                }
                if (*p != '{') {
                    break;
                }
                const char *oe = find_matching_brace(p);
                if (oe == NULL || oe > fend) {
                    break;
                }
                fari_cast_family fam = {0};
                size_t voice_cap = 0U;
                (void)extract_direct_string(p, oe, "id", fam.id, sizeof fam.id);
                (void)extract_direct_string(p, oe, "label", fam.label, sizeof fam.label);
                (void)extract_direct_bool(p, oe, "active", &fam.active);
                if (fam.label[0] == '\0') {
                    copy_text(fam.label, sizeof fam.label, fam.id);
                }
                const char *varr = find_obj_field(p, oe, "voices");
                if (varr != NULL && *varr == '[') {
                    const char *vend = find_matching_bracket(varr);
                    if (vend != NULL && vend <= oe) {
                        const char *q = varr + 1;
                        while (q < vend) {
                            q = skip_ws(q);
                            if (q >= vend || *q == ']') {
                                break;
                            }
                            if (*q == ',') {
                                ++q;
                                continue;
                            }
                            if (*q != '{') {
                                break;
                            }
                            const char *voe = find_matching_brace(q);
                            if (voe == NULL || voe > vend) {
                                break;
                            }
                            fari_cast_voice v = {0};
                            (void)extract_direct_string(q, voe, "id", v.id, sizeof v.id);
                            (void)extract_direct_string(q, voe, "label", v.label, sizeof v.label);
                            (void)extract_direct_string(q, voe, "description", v.description, sizeof v.description);
                            (void)extract_direct_string(q, voe, "gender", v.gender, sizeof v.gender);
                            (void)extract_direct_string(q, voe, "accent", v.accent, sizeof v.accent);
                            if (v.id[0] != '\0') {
                                if (v.label[0] == '\0') {
                                    copy_text(v.label, sizeof v.label, v.id);
                                }
                                if (fam.voice_count == voice_cap) {
                                    size_t ncap = (voice_cap == 0U) ? 32U : voice_cap * 2U;
                                    fari_cast_voice *grown = realloc(fam.voices, ncap * sizeof *grown);
                                    if (grown == NULL) {
                                        free(fam.voices);
                                        return false;
                                    }
                                    fam.voices = grown;
                                    voice_cap = ncap;
                                }
                                fam.voices[fam.voice_count++] = v;
                            }
                            q = voe + 1;
                        }
                    }
                }
                if (fam.id[0] != '\0') {
                    out->families[out->family_count++] = fam;
                } else {
                    free(fam.voices);
                }
                p = oe + 1;
            }
        }
    }

    /* 2. summary: {family: "<one line>"} */
    const char *sum = find_obj_field(cval, cend, "summary");
    if (sum != NULL && *sum == '{') {
        const char *send = find_matching_brace(sum);
        if (send != NULL && send <= cend) {
            const char *p = sum + 1;
            while (p < send) {
                p = skip_ws(p);
                if (p >= send || *p == '}') {
                    break;
                }
                if (*p == ',') {
                    ++p;
                    continue;
                }
                if (*p != '"') {
                    break;
                }
                char fam_id[32] = "";
                if (!parse_json_str(&p, fam_id, sizeof fam_id)) {
                    break;
                }
                p = skip_ws(p);
                if (p >= send || *p != ':') {
                    break;
                }
                p = skip_ws(p + 1);
                if (p < send && *p == '"') {
                    char line[160] = "";
                    if (parse_json_str(&p, line, sizeof line) && line[0] != '\0') {
                        if (out->fallback_summary[0] == '\0') {
                            copy_text(out->fallback_summary, sizeof out->fallback_summary, line);
                        }
                        for (size_t i = 0U; i < out->family_count; ++i) {
                            if (strcmp(out->families[i].id, fam_id) == 0) {
                                copy_text(out->families[i].summary, sizeof out->families[i].summary, line);
                                break;
                            }
                        }
                    }
                } else {
                    p = skip_json_value(p, send);
                }
            }
        }
    }

    /* 3. pins: {"<Speaker>": {"<family>": "<voice id>"}} */
    const char *pins = find_obj_field(cval, cend, "pins");
    if (pins != NULL && *pins == '{') {
        const char *pend = find_matching_brace(pins);
        if (pend != NULL && pend <= cend) {
            const char *p = pins + 1;
            while (p < pend && out->pin_count < (size_t)FARI_MAX_CAST_PINS) {
                p = skip_ws(p);
                if (p >= pend || *p == '}') {
                    break;
                }
                if (*p == ',') {
                    ++p;
                    continue;
                }
                if (*p != '"') {
                    break;
                }
                char spk[64] = "";
                if (!parse_json_str(&p, spk, sizeof spk)) {
                    break;
                }
                p = skip_ws(p);
                if (p >= pend || *p != ':') {
                    break;
                }
                p = skip_ws(p + 1);
                if (p < pend && *p == '{') {
                    const char *oe = find_matching_brace(p);
                    if (oe == NULL || oe > pend) {
                        break;
                    }
                    fari_cast_pin pin = {0};
                    copy_text(pin.speaker, sizeof pin.speaker, spk);
                    parse_cast_family_voice_map(p, oe, pin.voices, (size_t)FARI_MAX_CAST_FAMILIES, &pin.voice_count);
                    if (pin.speaker[0] != '\0' && pin.voice_count > 0U) {
                        out->pins[out->pin_count++] = pin;
                    }
                    p = oe + 1;
                } else {
                    p = skip_json_value(p, pend);
                }
            }
        }
    }

    /* 4. last_reading: {run_id, speakers: [{name, is_narrator, voices, pinned_families}]} or null */
    const char *lr = find_obj_field(cval, cend, "last_reading");
    if (lr != NULL && *lr == '{') {
        const char *lrend = find_matching_brace(lr);
        if (lrend != NULL && lrend <= cend) {
            out->has_last_reading = true;
            (void)extract_direct_string(lr, lrend, "run_id", out->last_reading_run_id,
                                        sizeof out->last_reading_run_id);
            const char *sarr = find_obj_field(lr, lrend, "speakers");
            if (sarr != NULL && *sarr == '[') {
                const char *send = find_matching_bracket(sarr);
                if (send != NULL && send <= lrend) {
                    const char *p = sarr + 1;
                    while (p < send && out->last_speaker_count < (size_t)FARI_MAX_CAST_SPEAKERS) {
                        p = skip_ws(p);
                        if (p >= send || *p == ']') {
                            break;
                        }
                        if (*p == ',') {
                            ++p;
                            continue;
                        }
                        if (*p != '{') {
                            break;
                        }
                        const char *oe = find_matching_brace(p);
                        if (oe == NULL || oe > send) {
                            break;
                        }
                        fari_cast_speaker sp = {0};
                        (void)extract_direct_string(p, oe, "name", sp.name, sizeof sp.name);
                        (void)extract_direct_bool(p, oe, "is_narrator", &sp.is_narrator);
                        const char *vmap = find_obj_field(p, oe, "voices");
                        if (vmap != NULL && *vmap == '{') {
                            const char *vmend = find_matching_brace(vmap);
                            if (vmend != NULL && vmend <= oe) {
                                parse_cast_family_voice_map(vmap, vmend, sp.voices, (size_t)FARI_MAX_CAST_FAMILIES,
                                                            &sp.voice_count);
                            }
                        }
                        const char *pf = find_obj_field(p, oe, "pinned_families");
                        if (pf != NULL && *pf == '[') {
                            const char *pfend = find_matching_bracket(pf);
                            if (pfend != NULL && pfend <= oe) {
                                const char *q = pf + 1;
                                while (q < pfend && sp.pinned_count < (size_t)FARI_MAX_CAST_FAMILIES) {
                                    q = skip_ws(q);
                                    if (q >= pfend || *q == ']') {
                                        break;
                                    }
                                    if (*q == ',') {
                                        ++q;
                                        continue;
                                    }
                                    if (*q == '"') {
                                        char fb[32] = "";
                                        if (parse_json_str(&q, fb, sizeof fb) && fb[0] != '\0') {
                                            copy_text(sp.pinned_families[sp.pinned_count++], 32U, fb);
                                        }
                                    } else {
                                        q = skip_json_value(q, pfend);
                                    }
                                }
                            }
                        }
                        if (sp.name[0] != '\0') {
                            out->last_speakers[out->last_speaker_count++] = sp;
                        }
                        p = oe + 1;
                    }
                }
            }
        }
    }

    /* 5. expression_hints: {clean, speakers, directed} */
    const char *eh = find_obj_field(cval, cend, "expression_hints");
    if (eh != NULL && *eh == '{') {
        const char *ehend = find_matching_brace(eh);
        if (ehend != NULL && ehend <= cend) {
            (void)extract_direct_string(eh, ehend, "clean", out->hint_clean, sizeof out->hint_clean);
            (void)extract_direct_string(eh, ehend, "speakers", out->hint_speakers, sizeof out->hint_speakers);
            (void)extract_direct_string(eh, ehend, "directed", out->hint_directed, sizeof out->hint_directed);
        }
    }
    return true;
}

bool fari_cast_pin_key(const char *speaker, const char *family, char *out, size_t cap) {
    if (speaker == NULL || speaker[0] == '\0' || family == NULL || family[0] == '\0' || out == NULL || cap < 16U) {
        return false;
    }
    if (strcmp(speaker, FARI_DEFAULT_VOICE_SPEAKER) == 0) {
        int k = snprintf(out, cap, "speech.voices.%s", family);
        return k > 0 && (size_t)k < cap;
    }
    int n = snprintf(out, cap, "cast.\"");
    if (n < 0 || (size_t)n >= cap) {
        return false;
    }
    size_t pos = (size_t)n;
    for (const char *p = speaker; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') {
            if (pos + 2U >= cap) {
                return false;
            }
            out[pos++] = '\\';
            out[pos++] = *p;
        } else {
            if (pos + 1U >= cap) {
                return false;
            }
            out[pos++] = *p;
        }
    }
    int m = snprintf(out + pos, cap - pos, "\".voices.%s", family);
    return (m > 0 && pos + (size_t)m < cap);
}

int32_t fari_cast_expression_index(const char *val) {
    if (val == NULL || val[0] == '\0') {
        return 2;
    }
    if (strcmp(val, "clean") == 0) {
        return 0;
    }
    if (strcmp(val, "speakers") == 0) {
        return 1;
    }
    return 2;
}

const char *fari_cast_expression_hint(const fari_route_catalog *cat, const char *val) {
    if (cat == NULL) {
        return "";
    }
    int32_t idx = fari_cast_expression_index(val);
    if (idx == 0) {
        return cat->cast.hint_clean;
    }
    if (idx == 1) {
        return cat->cast.hint_speakers;
    }
    return cat->cast.hint_directed;
}

const fari_cast_family *fari_cast_first_active_family(const fari_route_catalog *cat) {
    if (cat == NULL || cat->cast.family_count == 0U) {
        return NULL;
    }
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        if (cat->cast.families[i].active) {
            return &cat->cast.families[i];
        }
    }
    return &cat->cast.families[0];
}

const char *fari_cast_summary_line(const fari_route_catalog *cat) {
    if (cat == NULL) {
        return "";
    }
    const fari_cast_family *first = fari_cast_first_active_family(cat);
    if (first != NULL && first->summary[0] != '\0') {
        return first->summary;
    }
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        if (cat->cast.families[i].summary[0] != '\0') {
            return cat->cast.families[i].summary;
        }
    }
    return cat->cast.fallback_summary;
}

size_t fari_cast_active_family_count(const fari_route_catalog *cat) {
    if (cat == NULL) {
        return 0U;
    }
    size_t n = 0U;
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        if (cat->cast.families[i].active) {
            ++n;
        }
    }
    return (n > 0U) ? n : cat->cast.family_count;
}

const fari_cast_family *fari_cast_active_family(const fari_route_catalog *cat, int32_t active_idx) {
    if (cat == NULL || cat->cast.family_count == 0U) {
        return NULL;
    }
    size_t active_n = 0U;
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        if (cat->cast.families[i].active) {
            ++active_n;
        }
    }
    if (active_n > 0U) {
        if (active_idx < 0 || (size_t)active_idx >= active_n) {
            active_idx = 0;
        }
        int32_t seen = 0;
        for (size_t i = 0U; i < cat->cast.family_count; ++i) {
            if (!cat->cast.families[i].active) {
                continue;
            }
            if (seen == active_idx) {
                return &cat->cast.families[i];
            }
            ++seen;
        }
        return NULL;
    }
    if (active_idx < 0 || (size_t)active_idx >= cat->cast.family_count) {
        active_idx = 0;
    }
    return &cat->cast.families[active_idx];
}

int32_t fari_cast_find_active_family(const fari_route_catalog *cat, const char *query) {
    if (cat == NULL || query == NULL || query[0] == '\0') {
        return -1;
    }
    size_t n = fari_cast_active_family_count(cat);
    for (size_t i = 0U; i < n; ++i) {
        const fari_cast_family *fam = fari_cast_active_family(cat, (int32_t)i);
        if (fam != NULL && (strcasecmp(fam->id, query) == 0 || strcasecmp(fam->label, query) == 0)) {
            return (int32_t)i;
        }
    }
    return -1;
}

const char *fari_cast_pin_find(const fari_route_catalog *cat, const char *speaker, const char *family) {
    if (cat == NULL || speaker == NULL || speaker[0] == '\0' || family == NULL || family[0] == '\0') {
        return NULL;
    }
    if (strcmp(speaker, FARI_DEFAULT_VOICE_SPEAKER) == 0) {
        return fari_voice_pref_find(cat->voice_prefs.voices, cat->voice_prefs.voice_count, family);
    }
    for (size_t i = 0U; i < cat->cast.pin_count; ++i) {
        const fari_cast_pin *pin = &cat->cast.pins[i];
        if (strcmp(pin->speaker, speaker) != 0) {
            continue;
        }
        for (size_t j = 0U; j < pin->voice_count; ++j) {
            if (strcmp(pin->voices[j].family, family) == 0 && pin->voices[j].voice[0] != '\0') {
                return pin->voices[j].voice;
            }
        }
    }
    return NULL;
}

const char *fari_cast_speaker_voice_id(const fari_route_catalog *cat, const fari_cast_speaker *sp, const char *family) {
    if (sp == NULL || family == NULL || family[0] == '\0') {
        return NULL;
    }
    const char *pinned = fari_cast_pin_find(cat, sp->name, family);
    if (pinned != NULL && pinned[0] != '\0') {
        return pinned;
    }
    for (size_t i = 0U; i < sp->voice_count; ++i) {
        if (strcmp(sp->voices[i].family, family) == 0 && sp->voices[i].voice[0] != '\0') {
            return sp->voices[i].voice;
        }
    }
    return NULL;
}

int32_t fari_cast_voice_find(const fari_cast_family *fam, const char *name) {
    int32_t by_label = -1;
    if (fam == NULL || name == NULL || name[0] == '\0') {
        return -1;
    }
    for (size_t i = 0U; i < fam->voice_count; ++i) {
        if (strcmp(fam->voices[i].id, name) == 0) {
            return (int32_t)i;
        }
        if (by_label < 0 && strcmp(fam->voices[i].label, name) == 0) {
            by_label = (int32_t)i;
        }
    }
    return by_label;
}

const char *fari_cast_voice_label(const fari_cast_family *fam, const char *voice_id) {
    int32_t i = fari_cast_voice_find(fam, voice_id);
    if (i < 0) {
        return (voice_id != NULL) ? voice_id : "";
    }
    return fam->voices[i].label[0] != '\0' ? fam->voices[i].label : fam->voices[i].id;
}

static bool word_byte(char c) {
    return isalnum((unsigned char)c) != 0 || ((unsigned char)c & 0x80U) != 0U;
}

/* Matching from the start of a word keeps "male" from finding "female". */
static bool starts_a_word(const char *text, const char *word, size_t n) {
    for (const char *p = text; *p != '\0'; ++p) {
        if ((p == text || !word_byte(p[-1])) && strncasecmp(p, word, n) == 0) {
            return true;
        }
    }
    return false;
}

bool fari_cast_voice_matches(const fari_cast_voice *v, const char *filter) {
    if (v == NULL) {
        return false;
    }
    for (const char *p = (filter != NULL) ? filter : ""; *p != '\0';) {
        size_t n = strcspn(p, " ");
        if (n > 0U && !starts_a_word(v->label, p, n) && !starts_a_word(v->id, p, n) &&
            !starts_a_word(v->gender, p, n) && !starts_a_word(v->accent, p, n) &&
            !starts_a_word(v->description, p, n)) {
            return false;
        }
        p += n;
        p += strspn(p, " ");
    }
    return true;
}

void fari_cast_family_set_filter(fari_cast_family *fam, const char *filter) {
    if (fam == NULL) {
        return;
    }
    filter = (filter != NULL) ? filter + strspn(filter, " ") : "";
    if (strcmp(fam->filter, filter) == 0) {
        return;
    }
    fam->filter[0] = '\0';
    fam->match_count = 0U;
    if (filter[0] == '\0') {
        return;
    }
    if (fam->matches == NULL && fam->voice_count > 0U) {
        fam->matches = malloc(fam->voice_count * sizeof *fam->matches);
        if (fam->matches == NULL) {
            return; /* unfiltered, but complete */
        }
    }
    copy_text(fam->filter, sizeof fam->filter, filter);
    for (size_t i = 0U; i < fam->voice_count; ++i) {
        if (fari_cast_voice_matches(&fam->voices[i], fam->filter)) {
            fam->matches[fam->match_count++] = (uint32_t)i;
        }
    }
}

void fari_cast_voice_detail(const fari_cast_voice *v, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    out[0] = '\0';
    if (v == NULL) {
        return;
    }
    snprintf(out, cap, "%s%s%s", v->accent, (v->accent[0] != '\0' && v->gender[0] != '\0') ? ", " : "", v->gender);
    bool says_more = false;
    for (const char *p = v->description; *p != '\0' && !says_more;) {
        size_t n = strcspn(p, " ,;");
        says_more = n > 0U && !starts_a_word(out, p, n);
        p += n;
        p += strspn(p, " ,;");
    }
    if (says_more) {
        size_t len = strlen(out);
        snprintf(out + len, cap - len, "%s%s", (len > 0U) ? ", " : "", v->description);
    }
}

void fari_args_add(fari_args *a, const char *value) {
    if (a->failed) {
        return;
    }
    if (a->count + 1U >= a->cap) {
        size_t ncap = (a->cap == 0U) ? 32U : a->cap * 2U;
        char **grown = realloc(a->items, ncap * sizeof *grown);
        if (grown == NULL) {
            a->failed = true;
            return;
        }
        a->items = grown;
        a->cap = ncap;
    }
    char *copy = (value != NULL) ? strdup(value) : NULL;
    if (copy == NULL) {
        a->failed = true;
        return;
    }
    a->items[a->count++] = copy;
    a->items[a->count] = NULL;
}

void fari_args_option(fari_args *a, const char *name, const char *value) {
    if (value == NULL || value[0] == '\0') {
        return;
    }
    if (value[0] != '-') {
        fari_args_add(a, name);
        fari_args_add(a, value);
        return;
    }
    /* The CLI reads a separate value with a leading dash as another option. */
    size_t cap = strlen(name) + strlen(value) + 2U;
    char *joined = malloc(cap);
    if (joined == NULL) {
        a->failed = true;
        return;
    }
    snprintf(joined, cap, "%s=%s", name, value);
    fari_args_add(a, joined);
    free(joined);
}

char *const *fari_args_argv(const fari_args *a) {
    return (a->failed || a->count == 0U) ? NULL : a->items;
}

void fari_args_free(fari_args *a) {
    for (size_t i = 0U; i < a->count; ++i) {
        free(a->items[i]);
    }
    free(a->items);
    *a = (fari_args){0};
}

bool fari_cast_speaker_is_narrator(const fari_route_catalog *cat, const char *speaker) {
    if (cat == NULL || speaker == NULL || speaker[0] == '\0') {
        return false;
    }
    if (strcmp(speaker, FARI_DEFAULT_VOICE_SPEAKER) == 0) {
        return true;
    }
    if (cat->cast.has_last_reading) {
        for (size_t i = 0U; i < cat->cast.last_speaker_count; ++i) {
            if (cat->cast.last_speakers[i].is_narrator && strcmp(cat->cast.last_speakers[i].name, speaker) == 0) {
                return true;
            }
        }
    }
    return false;
}

const char *fari_cast_narrator_voice_id(const fari_route_catalog *cat, const char *family) {
    if (cat == NULL || family == NULL || family[0] == '\0') {
        return NULL;
    }
    if (cat->cast.has_last_reading) {
        for (size_t i = 0U; i < cat->cast.last_speaker_count; ++i) {
            if (cat->cast.last_speakers[i].is_narrator) {
                return fari_cast_speaker_voice_id(cat, &cat->cast.last_speakers[i], family);
            }
        }
    }
    return fari_cast_pin_find(cat, "Narrator", family);
}

bool fari_cast_is_narrator_voice_for_speaker(const fari_route_catalog *cat, const char *family, const char *speaker,
                                             const char *voice_id) {
    if (cat == NULL || family == NULL || voice_id == NULL || voice_id[0] == '\0') {
        return false;
    }
    if (fari_cast_speaker_is_narrator(cat, speaker)) {
        return false;
    }
    const char *nv = fari_cast_narrator_voice_id(cat, family);
    if (nv == NULL || nv[0] == '\0') {
        return false;
    }
    if (strcmp(nv, voice_id) == 0) {
        return true;
    }
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        if (strcmp(cat->cast.families[i].id, family) != 0) {
            continue;
        }
        const fari_cast_family *fam = &cat->cast.families[i];
        int32_t narrator = fari_cast_voice_find(fam, nv);
        return narrator >= 0 && narrator == fari_cast_voice_find(fam, voice_id);
    }
    return false;
}

bool fari_cast_speaker_is_pinned(const fari_route_catalog *cat, const char *speaker, const char *family) {
    if (cat == NULL || speaker == NULL || speaker[0] == '\0' || family == NULL || family[0] == '\0') {
        return false;
    }
    if (fari_cast_pin_find(cat, speaker, family) != NULL) {
        return true;
    }
    if (cat->cast.has_last_reading) {
        for (size_t i = 0U; i < cat->cast.last_speaker_count; ++i) {
            const fari_cast_speaker *sp = &cat->cast.last_speakers[i];
            if (strcmp(sp->name, speaker) != 0) {
                continue;
            }
            for (size_t j = 0U; j < sp->pinned_count; ++j) {
                if (strcmp(sp->pinned_families[j], family) == 0) {
                    return true;
                }
            }
        }
    }
    return false;
}

void fari_catalog_deinit(fari_route_catalog *cat) {
    if (cat == NULL) {
        return;
    }
    for (size_t i = 0U; i < cat->cast.family_count; ++i) {
        free(cat->cast.families[i].voices);
        cat->cast.families[i].voices = NULL;
        cat->cast.families[i].voice_count = 0U;
        free(cat->cast.families[i].matches);
        cat->cast.families[i].matches = NULL;
        cat->cast.families[i].match_count = 0U;
        cat->cast.families[i].filter[0] = '\0';
    }
}

bool fari_catalog_parse_json(const char *json, fari_route_catalog *out) {
    if (json == NULL || out == NULL) {
        return false;
    }
    fari_route_catalog *parsed = calloc(1U, sizeof *parsed);
    if (parsed == NULL) {
        return false;
    }
    fari_settings_init_defaults(&parsed->settings);
    parsed->retry_headroom = 1.5;
    snprintf(parsed->default_route, sizeof parsed->default_route, "local:kokoro");
    snprintf(parsed->default_prep, sizeof parsed->default_prep, "none");

    const char *start = skip_ws(json);
    const char *arr_start = NULL;
    const char *arr_end = NULL;

    if (*start == '{') {
        const char *root_end = find_matching_brace(start);
        if (root_end == NULL) {
            free(parsed);
            return false;
        }
        (void)extract_direct_string(start, root_end, "default_route", parsed->default_route,
                                    sizeof parsed->default_route);
        (void)extract_direct_string(start, root_end, "default_setup", parsed->default_setup,
                                    sizeof parsed->default_setup);
        (void)extract_direct_string(start, root_end, "default_prep", parsed->default_prep, sizeof parsed->default_prep);
        if (extract_direct_string(start, root_end, "prep_on_backend", parsed->prep_on_backend,
                                  sizeof parsed->prep_on_backend) &&
            strcmp(parsed->prep_on_backend, "none") == 0) {
            parsed->prep_on_backend[0] = '\0';
        }
        (void)extract_direct_string(start, root_end, "prep_default_backend", parsed->prep_default_backend,
                                    sizeof parsed->prep_default_backend);
        (void)extract_direct_string(start, root_end, "prep_default_model", parsed->prep_default_model,
                                    sizeof parsed->prep_default_model);
        (void)extract_direct_string(start, root_end, "prep_entry", parsed->prep_entry, sizeof parsed->prep_entry);
        (void)extract_direct_string(start, root_end, "prep_fallback_entry", parsed->prep_fallback_entry,
                                    sizeof parsed->prep_fallback_entry);
        double rh = 0.0;
        if (extract_direct_double(start, root_end, "retry_headroom", &rh) && rh >= 1.0 && isfinite(rh)) {
            parsed->retry_headroom = rh;
        }
        const char *prep_obj = find_obj_field(start, root_end, "prep");
        if (prep_obj != NULL && *prep_obj == '{') {
            const char *prep_end = find_matching_brace(prep_obj);
            if (prep_end != NULL && prep_end <= root_end) {
                (void)extract_direct_string(prep_obj, prep_end, "error", parsed->prep_error,
                                            sizeof parsed->prep_error);
            }
        }
        if (parsed->prep_error[0] == '\0') {
            (void)extract_direct_string(start, root_end, "prep_error", parsed->prep_error, sizeof parsed->prep_error);
        }
        parse_prep_items(start, root_end, parsed);
        parse_prep_entries(start, root_end, parsed);
        parse_settings_snapshot(start, root_end, &parsed->settings);
        parse_keys_snapshot(start, root_end, parsed);
        if (!parse_cast_snapshot(start, root_end, &parsed->cast)) {
            fari_catalog_deinit(parsed);
            free(parsed);
            return false;
        }
        parse_voice_prefs(start, root_end, &parsed->voice_prefs);
        /* Fallback when an older snapshot omits prep_entries: synthesize from prep_items. */
        if (parsed->prep_entry_count == 0U && parsed->prep_count > 0U) {
            for (size_t i = 0U; i < parsed->prep_count && parsed->prep_entry_count < (size_t)FARI_MAX_PREP_ENTRIES;
                 ++i) {
                const fari_prep_item *pi = &parsed->prep_items[i];
                size_t mcount = (pi->model_count > 0U) ? pi->model_count : 1U;
                for (size_t m = 0U; m < mcount && parsed->prep_entry_count < (size_t)FARI_MAX_PREP_ENTRIES; ++m) {
                    const char *mid = (pi->model_count > 0U) ? pi->models[m].id : pi->model;
                    const char *mname = (pi->model_count > 0U) ? pi->models[m].name : pi->name;
                    const char *mshort = (pi->model_count > 0U) ? pi->models[m].short_name : pi->short_name;
                    fari_prep_entry e = {.enabled = true, .default_enabled = true, .available = pi->available};
                    snprintf(e.id, sizeof e.id, "%s:%s", pi->backend, mid);
                    copy_text(e.backend, sizeof e.backend, pi->backend);
                    copy_text(e.model, sizeof e.model, mid);
                    copy_text(e.effort, sizeof e.effort, "lowest");
                    copy_text(e.label, sizeof e.label, mname[0] != '\0' ? mname : pi->name);
                    copy_text(e.short_name, sizeof e.short_name, mshort[0] != '\0' ? mshort : e.label);
                    copy_text(e.provider, sizeof e.provider, pi->provider);
                    copy_text(e.group, sizeof e.group, pi->group);
                    copy_text(e.origin, sizeof e.origin, "curated");
                    copy_text(e.badge, sizeof e.badge, pi->badge);
                    copy_text(e.reason, sizeof e.reason, pi->reason);
                    if (pi->model_count > 0U && pi->models[m].has_usd_per_1k) {
                        e.has_usd_per_1k = true;
                        e.usd_per_1k = pi->models[m].usd_per_1k;
                    } else if (pi->has_usd_per_1k) {
                        e.has_usd_per_1k = true;
                        e.usd_per_1k = pi->usd_per_1k;
                    }
                    parsed->prep_entries[parsed->prep_entry_count++] = e;
                }
            }
        }

        const char *items_val = find_obj_field(start, root_end, "items");
        if (items_val != NULL && *items_val == '[') {
            arr_start = items_val;
            arr_end = find_matching_bracket(items_val);
        }
    } else if (*start == '[') {
        /* Fallback compatibility with plain `fari models --json` array output. */
        arr_start = start;
        arr_end = find_matching_bracket(start);
    }

    if (arr_start == NULL || arr_end == NULL) {
        fari_catalog_deinit(parsed);
        free(parsed);
        return false;
    }

    const char *p = arr_start + 1;
    while (p < arr_end && parsed->count < (size_t)FARI_MAX_CATALOG_ITEMS) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *obj_end = find_matching_brace(p);
        if (obj_end == NULL || obj_end > arr_end) {
            break;
        }
        fari_route_item item = {.first_audio_ms = -1};
        char kind[24] = "route";
        (void)extract_obj_string(p, obj_end, "kind", kind, sizeof kind);
        item.is_setup = (strcmp(kind, "setup") == 0);
        (void)extract_obj_string(p, obj_end, "route", item.route, sizeof item.route);
        if (!extract_obj_string(p, obj_end, "id", item.id, sizeof item.id)) {
            snprintf(item.id, sizeof item.id, "%s", item.route);
        }
        if (!extract_obj_string(p, obj_end, "label", item.label, sizeof item.label)) {
            snprintf(item.label, sizeof item.label, "%s", item.id);
        }
        if (!extract_obj_string(p, obj_end, "badge", item.badge, sizeof item.badge)) {
            char provider[32] = "";
            char training[32] = "";
            char retention[32] = "";
            (void)extract_obj_string(p, obj_end, "provider", provider, sizeof provider);
            (void)extract_obj_string(p, obj_end, "training", training, sizeof training);
            (void)extract_obj_string(p, obj_end, "retention", retention, sizeof retention);
            if (strcmp(provider, "local") == 0) {
                snprintf(item.badge, sizeof item.badge, "local");
            } else if (strcmp(training, "none") == 0 && strcmp(retention, "zero") == 0) {
                snprintf(item.badge, sizeof item.badge, "ZDR");
            } else {
                snprintf(item.badge, sizeof item.badge, "cloud");
            }
        }
        (void)extract_obj_string(p, obj_end, "prep_backend", item.prep_backend, sizeof item.prep_backend);
        if (!extract_obj_double(p, obj_end, "price_per_1k", &item.price_per_1k)) {
            (void)extract_obj_double(p, obj_end, "standard_usd_per_1k_chars", &item.price_per_1k);
        }
        if (extract_obj_double(p, obj_end, "effective_usd_per_1k", &item.effective_usd_per_1k) &&
            isfinite(item.effective_usd_per_1k)) {
            item.has_effective_price = true;
        }
        if (extract_obj_bool(p, obj_end, "is_local", &item.is_local)) {
            item.has_is_local = true;
        }
        (void)extract_obj_string(p, obj_end, "cost_basis", item.cost_basis, sizeof item.cost_basis);
        (void)extract_obj_string(p, obj_end, "name", item.name, sizeof item.name);
        (void)extract_obj_string(p, obj_end, "subtitle", item.subtitle, sizeof item.subtitle);
        (void)extract_obj_string(p, obj_end, "group", item.group, sizeof item.group);
        (void)extract_obj_string(p, obj_end, "group_note", item.group_note, sizeof item.group_note);
        (void)extract_obj_string(p, obj_end, "tier", item.tier, sizeof item.tier);
        (void)extract_obj_bool(p, obj_end, "zdr_blocked", &item.zdr_blocked);
        double fa = -1.0;
        item.first_audio_ms = (extract_obj_double(p, obj_end, "first_audio_ms", &fa) && fa >= 0.0)
                                  ? (int32_t)llround(fa)
                                  : -1;
        fari_catalog_fill_display(&item);
        if (item.id[0] != '\0') {
            parsed->items[parsed->count++] = item;
        }
        p = obj_end + 1;
    }

    if (parsed->count == 0U) {
        fari_catalog_deinit(parsed);
        free(parsed);
        return false;
    }
    *out = *parsed;
    free(parsed);
    return true;
}

bool fari_catalog_load_file(const char *path, fari_route_catalog *out) {
    if (path == NULL || path[0] == '\0' || out == NULL) {
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st = {0};
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > 2L * 1024L * 1024L) {
        close(fd);
        return false;
    }
    size_t sz = (size_t)st.st_size;
    long page_sz = sysconf(_SC_PAGESIZE);
    /* Prefer read-only mmap from page cache when a trailing zero byte sits inside the last page. */
    if (page_sz > 0 && (sz % (size_t)page_sz) != 0U) {
        void *mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped != MAP_FAILED) {
            bool ok = fari_catalog_parse_json((const char *)mapped, out);
            munmap(mapped, sz);
            return ok;
        }
        return false;
    }
    char *buf = malloc(sz + 1U);
    if (buf == NULL) {
        close(fd);
        return false;
    }
    size_t got = 0U;
    while (got < sz) {
        ssize_t r = read(fd, buf + got, sz - got);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return false;
        }
        if (r == 0) {
            break;
        }
        got += (size_t)r;
    }
    close(fd);
    buf[got] = '\0';
    bool ok = fari_catalog_parse_json(buf, out);
    free(buf);
    return ok;
}

size_t fari_catalog_find_selection(const fari_route_catalog *cat, const char *route, const char *setup) {
    if (cat == NULL || cat->count == 0U) {
        return 0U;
    }
    if (setup != NULL && setup[0] != '\0') {
        for (size_t i = 0U; i < cat->count; ++i) {
            if (cat->items[i].is_setup && strcmp(cat->items[i].id, setup) == 0) {
                return i;
            }
        }
    }
    if (route != NULL && route[0] != '\0') {
        for (size_t i = 0U; i < cat->count; ++i) {
            if (!cat->items[i].is_setup && strcmp(cat->items[i].route, route) == 0) {
                return i;
            }
        }
    }
    if (cat->default_setup[0] != '\0') {
        for (size_t i = 0U; i < cat->count; ++i) {
            if (cat->items[i].is_setup && strcmp(cat->items[i].id, cat->default_setup) == 0) {
                return i;
            }
        }
    }
    for (size_t i = 0U; i < cat->count; ++i) {
        if (!cat->items[i].is_setup && strcmp(cat->items[i].route, cat->default_route) == 0) {
            return i;
        }
    }
    return 0U;
}

void fari_catalog_format_price(const fari_route_item *item, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (item == NULL || item->price_per_1k <= 0.0) {
        snprintf(out, cap, "free");
        return;
    }
    if (item->price_per_1k < 0.01) {
        snprintf(out, cap, "$%.4f/1k", item->price_per_1k);
    } else {
        snprintf(out, cap, "$%.3f/1k", item->price_per_1k);
    }
}

/* --- Per-output UI state persistence ($XDG_STATE_HOME/fari/ui-state.json) --- */

static void mkdir_parent_state(const char *path) {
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

static void ui_state_path(char *buf, size_t cap) {
    const char *xdg = getenv("XDG_STATE_HOME");
    if (xdg != NULL && xdg[0] != '\0') {
        snprintf(buf, cap, "%s/fari/ui-state.json", xdg);
        return;
    }
    const char *home = getenv("HOME");
    snprintf(buf, cap, "%s/.local/state/fari/ui-state.json", home != NULL ? home : ".");
}

void fari_ui_state_load(fari_ui_state_store *store) {
    if (store == NULL) {
        return;
    }
    *store = (fari_ui_state_store){.prune_audio_days_last = (int32_t)FARI_PRUNE_DAYS_DEFAULT};
    char path[4096];
    ui_state_path(path, sizeof path);
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return;
    }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 256L * 1024L) {
        fclose(fp);
        return;
    }
    rewind(fp);
    char *buf = malloc((size_t)sz + 1U);
    if (buf == NULL) {
        fclose(fp);
        return;
    }
    size_t got = fread(buf, 1U, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';

    const char *outputs = strstr(buf, "\"outputs\"");
    const char *top_end = (outputs != NULL) ? outputs : (buf + got);
    if (extract_obj_string(buf, top_end, "choice_route", store->choice_route, sizeof store->choice_route) &&
        store->choice_route[0] != '\0') {
        store->has_choice_route = true;
    }
    if (extract_obj_string(buf, top_end, "choice_setup", store->choice_setup, sizeof store->choice_setup) &&
        store->choice_setup[0] != '\0') {
        store->has_choice_route = true;
        store->choice_is_setup = true;
    }
    bool is_setup_flag = false;
    if (extract_obj_bool(buf, top_end, "choice_is_setup", &is_setup_flag)) {
        store->choice_is_setup = is_setup_flag;
    }
    double prune_last = 0.0;
    if (extract_obj_double(buf, top_end, "prune_audio_days_last", &prune_last) && prune_last >= 1.0) {
        store->prune_audio_days_last = fari_prune_days_clamp((int32_t)llround(prune_last));
    }
    bool rec_exp = false;
    if (extract_obj_bool(buf, top_end, "recent_expanded", &rec_exp)) {
        store->recent_expanded = rec_exp;
    }
    (void)extract_obj_string(buf, top_end, "preferred_sink", store->preferred_sink, sizeof store->preferred_sink);
    (void)extract_obj_bool(buf, top_end, "keep_nothing", &store->keep_nothing);

    if (outputs == NULL) {
        free(buf);
        return;
    }
    const char *arr = strchr(outputs, '[');
    const char *arr_end = (arr != NULL) ? find_matching_bracket(arr) : NULL;
    if (arr == NULL || arr_end == NULL) {
        free(buf);
        return;
    }
    const char *p = arr + 1;
    while (p < arr_end && store->count < (size_t)FARI_MAX_SAVED_OUTPUTS) {
        p = skip_ws(p);
        if (p >= arr_end || *p == ']') {
            break;
        }
        if (*p == ',') {
            ++p;
            continue;
        }
        if (*p != '{') {
            break;
        }
        const char *obj_end = find_matching_brace(p);
        if (obj_end == NULL || obj_end > arr_end) {
            break;
        }
        fari_output_state st = {0};
        double v = 0.0;
        if (extract_obj_string(p, obj_end, "output", st.output_name, sizeof st.output_name) &&
            st.output_name[0] != '\0') {
            if (extract_obj_double(p, obj_end, "margin_left", &v)) {
                st.margin_left = (int32_t)llround(v);
                st.has_position = true;
            }
            if (extract_obj_double(p, obj_end, "margin_top", &v)) {
                st.margin_top = (int32_t)llround(v);
                st.has_position = true;
            }
            if (extract_obj_double(p, obj_end, "compose_w", &v) && v > 0.0) {
                st.compose_w = (uint32_t)llround(v);
            }
            if (extract_obj_double(p, obj_end, "compose_h", &v) && v > 0.0) {
                st.compose_h = (uint32_t)llround(v);
            }
            if (extract_obj_double(p, obj_end, "customize_w", &v) && v > 0.0) {
                st.customize_w = (uint32_t)llround(v);
            }
            if (extract_obj_double(p, obj_end, "customize_h", &v) && v > 0.0) {
                st.customize_h = (uint32_t)llround(v);
            }
            if (extract_obj_double(p, obj_end, "playback_w", &v) && v > 0.0) {
                st.playback_w = (uint32_t)llround(v);
            }
            if (extract_obj_double(p, obj_end, "playback_h", &v) && v > 0.0) {
                st.playback_h = (uint32_t)llround(v);
            }
            store->entries[store->count++] = st;
        }
        p = obj_end + 1;
    }
    free(buf);
}

static void write_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', fp);
        }
        fputc(*p, fp);
    }
    fputc('"', fp);
}

bool fari_ui_state_save(const fari_ui_state_store *store) {
    if (store == NULL) {
        return false;
    }
    char path[3840];
    ui_state_path(path, sizeof path);
    mkdir_parent_state(path);
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", path, (int)getpid());
    FILE *fp = fopen(tmp, "w");
    if (fp == NULL) {
        return false;
    }
    fputs("{\n", fp);
    if (store->has_choice_route) {
        fputs("  \"choice_route\": ", fp);
        write_json_escaped(fp, store->choice_route);
        fputs(",\n  \"choice_setup\": ", fp);
        write_json_escaped(fp, store->choice_setup);
        fprintf(fp, ",\n  \"choice_is_setup\": %s,\n", store->choice_is_setup ? "true" : "false");
    }
    if (store->prune_audio_days_last >= (int32_t)FARI_PRUNE_DAYS_MIN) {
        fprintf(fp, "  \"prune_audio_days_last\": %d,\n",
                (int)fari_prune_days_clamp(store->prune_audio_days_last));
    }
    fprintf(fp, "  \"recent_expanded\": %s,\n", store->recent_expanded ? "true" : "false");
    fputs("  \"preferred_sink\": ", fp);
    write_json_escaped(fp, store->preferred_sink);
    fputs(",\n", fp);
    fprintf(fp, "  \"keep_nothing\": %s,\n", store->keep_nothing ? "true" : "false");
    fputs("  \"outputs\": [\n", fp);
    for (size_t i = 0U; i < store->count; ++i) {
        const fari_output_state *e = &store->entries[i];
        fputs("    {\"output\": ", fp);
        write_json_escaped(fp, e->output_name[0] != '\0' ? e->output_name : "default");
        fprintf(fp,
                ", \"margin_left\": %d, \"margin_top\": %d, \"compose_w\": %u, \"compose_h\": %u, "
                "\"customize_w\": %u, \"customize_h\": %u, \"playback_w\": %u, \"playback_h\": %u}%s\n",
                e->margin_left, e->margin_top, e->compose_w, e->compose_h, e->customize_w, e->customize_h,
                e->playback_w, e->playback_h, (i + 1U < store->count) ? "," : "");
    }
    fputs("  ]\n}\n", fp);
    fclose(fp);
    return rename(tmp, path) == 0;
}

bool fari_ui_state_reset(fari_ui_state_store *store) {
    if (store != NULL) {
        *store = (fari_ui_state_store){.prune_audio_days_last = (int32_t)FARI_PRUNE_DAYS_DEFAULT};
    }
    char path[4096];
    ui_state_path(path, sizeof path);
    if (unlink(path) == 0 || errno == ENOENT) {
        return true;
    }
    return false;
}

const fari_output_state *fari_ui_state_find(const fari_ui_state_store *store, const char *output_name) {
    if (store == NULL) {
        return NULL;
    }
    const char *key = (output_name != NULL && output_name[0] != '\0') ? output_name : "default";
    for (size_t i = 0U; i < store->count; ++i) {
        if (strcmp(store->entries[i].output_name, key) == 0) {
            return &store->entries[i];
        }
    }
    return NULL;
}

void fari_ui_state_upsert(fari_ui_state_store *store, const fari_output_state *entry) {
    if (store == NULL || entry == NULL) {
        return;
    }
    const char *key = (entry->output_name[0] != '\0') ? entry->output_name : "default";
    for (size_t i = 0U; i < store->count; ++i) {
        if (strcmp(store->entries[i].output_name, key) == 0) {
            store->entries[i] = *entry;
            snprintf(store->entries[i].output_name, sizeof store->entries[i].output_name, "%s", key);
            return;
        }
    }
    if (store->count < (size_t)FARI_MAX_SAVED_OUTPUTS) {
        store->entries[store->count] = *entry;
        snprintf(store->entries[store->count].output_name, sizeof store->entries[store->count].output_name, "%s", key);
        store->count += 1U;
    } else {
        store->entries[store->count - 1U] = *entry;
        snprintf(store->entries[store->count - 1U].output_name, sizeof store->entries[store->count - 1U].output_name,
                 "%s", key);
    }
}
