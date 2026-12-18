#define _POSIX_C_SOURCE 200809L

#include "ui_layout.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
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
    case FARI_MODE_CUSTOMIZE:
        return "customize";
    }
    return "unknown";
}

const char *fari_job_state_name(fari_job_state state) {
    switch (state) {
    case FARI_JOB_IDLE:
        return "idle";
    case FARI_JOB_LOADING:
        return "loading";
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
    return mode == FARI_MODE_COMPOSE || mode == FARI_MODE_CUSTOMIZE;
}

bool fari_mode_is_resizable(fari_ui_mode mode) {
    return mode == FARI_MODE_COMPOSE || mode == FARI_MODE_CUSTOMIZE;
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
        b.max_h = 112U;
        b.default_w = 360U;
        b.default_h = 64U;
        break;
    case FARI_MODE_COMPOSE: {
        uint32_t cap_w = (uint32_t)((double)output_w * 0.65);
        uint32_t cap_h = (uint32_t)((double)output_h * 0.60);
        b.min_w = 360U;
        b.min_h = 180U;
        b.max_w = u32_min(720U, u32_max(1U, cap_w));
        b.max_h = u32_min(540U, u32_max(1U, cap_h));
        b.default_w = 460U;
        b.default_h = 240U;
        break;
    }
    case FARI_MODE_CUSTOMIZE: {
        uint32_t cap_w = (uint32_t)((double)output_w * 0.55);
        uint32_t cap_h = (uint32_t)((double)output_h * 0.55);
        b.min_w = 340U;
        b.min_h = 240U;
        b.max_w = u32_min(460U, u32_max(1U, cap_w));
        b.max_h = u32_min(380U, u32_max(1U, cap_h));
        b.default_w = 400U;
        b.default_h = 300U;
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

bool fari_rect_contains(fari_rect r, float x, float y) {
    return r.w > 0.0f && r.h > 0.0f && x >= r.x && x < (r.x + r.w) && y >= r.y && y < (r.y + r.h);
}

fari_compose_layout fari_layout_compose(float width, float height, bool has_audio, bool dropdown_open,
                                        size_t route_count) {
    fari_compose_layout L = {0};
    const float pad = 12.0f;
    const float gap = 8.0f;
    const float inner_w = fmaxf(40.0f, width - 2.0f * pad);

    const float header_h = 24.0f;
    const float knobs_h = 26.0f;
    const float actions_h = 28.0f;

    L.header = (fari_rect){pad, pad, inner_w, header_h};
    float rx = width - pad;
    L.btn_close = (fari_rect){rx - 24.0f, pad, 24.0f, header_h};
    rx -= 28.0f;
    L.btn_customize = (fari_rect){rx - 28.0f, pad, 28.0f, header_h};
    rx -= 32.0f;
    if (has_audio) {
        L.btn_back_playback = (fari_rect){rx - 52.0f, pad, 52.0f, header_h};
    }

    float actions_y = height - pad - actions_h;
    float knobs_y = actions_y - gap - knobs_h;
    float text_y = pad + header_h + gap;
    float text_h = fmaxf(44.0f, knobs_y - gap - text_y);

    L.text_area = (fari_rect){pad, text_y, inner_w, text_h};
    L.text_inner = (fari_rect){pad + 8.0f, text_y + 6.0f, fmaxf(16.0f, inner_w - 16.0f), fmaxf(20.0f, text_h - 12.0f)};

    float prep_w = f_clamp(inner_w * 0.36f, 110.0f, 176.0f);
    float route_w = fmaxf(60.0f, inner_w - prep_w - gap);
    L.route_picker = (fari_rect){pad, knobs_y, route_w, knobs_h};
    L.prep_toggle = (fari_rect){pad + route_w + gap, knobs_y, prep_w, knobs_h};

    float speak_w = fmaxf(64.0f, (inner_w - 2.0f * gap) * 0.44f);
    float secondary_w = fmaxf(48.0f, (inner_w - 2.0f * gap - speak_w) * 0.5f);
    L.btn_speak = (fari_rect){pad, actions_y, speak_w, actions_h};
    L.btn_region = (fari_rect){pad + speak_w + gap, actions_y, secondary_w, actions_h};
    L.btn_scroll = (fari_rect){pad + speak_w + gap + secondary_w + gap, actions_y,
                               fmaxf(32.0f, inner_w - speak_w - secondary_w - 2.0f * gap), actions_h};

    if (dropdown_open && route_count > 0U) {
        uint32_t vis = (uint32_t)((route_count < (size_t)FARI_MAX_DROPDOWN_VISIBLE) ? route_count
                                                                                    : (size_t)FARI_MAX_DROPDOWN_VISIBLE);
        float item_h = 24.0f;
        float max_panel_h = fmaxf(item_h + 8.0f, knobs_y - text_y - 4.0f);
        while (vis > 1U && ((float)vis * item_h + 8.0f) > max_panel_h) {
            vis -= 1U;
        }
        float panel_h = (float)vis * item_h + 8.0f;
        float panel_y = knobs_y - 4.0f - panel_h;
        if (panel_y < text_y) {
            panel_y = text_y;
        }
        L.dropdown_panel = (fari_rect){pad, panel_y, inner_w, panel_h};
        L.dropdown_visible_count = vis;
        for (uint32_t i = 0U; i < vis; ++i) {
            L.dropdown_items[i] = (fari_rect){pad + 4.0f, panel_y + 4.0f + (float)i * item_h,
                                              fmaxf(16.0f, inner_w - 8.0f), item_h - 2.0f};
        }
    }
    return L;
}

fari_playback_layout fari_layout_playback(float width, float height) {
    fari_playback_layout L = {0};
    const float pad_x = 10.0f;
    const float pad_y = 6.0f;
    const float gap = 4.0f;
    const float inner_w = fmaxf(60.0f, width - 2.0f * pad_x);
    const float inner_h = fmaxf(24.0f, height - 2.0f * pad_y);
    const float upper_h = floorf(inner_h * 0.46f);
    const float lower_y = pad_y + upper_h + 4.0f;
    const float lower_h = fmaxf(16.0f, height - pad_y - lower_y);

    /* Top row: waveform scrubber, time readout, Expand (left of Close), Close (top-right). */
    const float top_btn_w = 24.0f;
    L.btn_close = (fari_rect){width - pad_x - top_btn_w, pad_y, top_btn_w, upper_h};
    L.btn_compose = (fari_rect){L.btn_close.x - gap - top_btn_w, pad_y, top_btn_w, upper_h};

    float time_w = (inner_w < 220.0f) ? 46.0f : 60.0f;
    L.time_label = (fari_rect){L.btn_compose.x - gap - time_w, pad_y, time_w, upper_h};
    float wave_w = fmaxf(40.0f, L.time_label.x - gap - pad_x);
    L.waveform = (fari_rect){pad_x, pad_y, wave_w, upper_h};

    /* Bottom row: Play/Pause, segmented speed (- | 1.0x | +), Replay, and route/prep readout. */
    const float row_gap = 5.0f;
    float play_w = (inner_w < 260.0f) ? 40.0f : 48.0f;
    float speed_w = f_clamp(inner_w * 0.28f, 85.0f, 110.0f);
    float replay_w = 26.0f;
    float x = pad_x;

    L.btn_play_pause = (fari_rect){x, lower_y, play_w, lower_h};
    x += play_w + row_gap;

    L.btn_speed = (fari_rect){x, lower_y, speed_w, lower_h};
    float fifth = speed_w * 0.2f;
    L.btn_speed_dec = (fari_rect){L.btn_speed.x, lower_y, fifth, lower_h};
    L.btn_speed_mid = (fari_rect){L.btn_speed.x + fifth, lower_y, speed_w * 0.6f, lower_h};
    L.btn_speed_inc = (fari_rect){L.btn_speed.x + speed_w * 0.8f, lower_y, fifth, lower_h};
    x += speed_w + row_gap;

    L.btn_replay = (fari_rect){x, lower_y, replay_w, lower_h};
    x += replay_w + row_gap + 2.0f;

    float badge_w = width - pad_x - x;
    if (badge_w > 12.0f) {
        L.route_badge = (fari_rect){x, lower_y, badge_w, lower_h};
    }
    return L;
}

fari_job_layout fari_layout_job_status(float width, float height, bool show_retry) {
    fari_job_layout L = {0};
    const float pad_x = 10.0f;
    const float pad_y = 6.0f;
    const float gap = 6.0f;
    const float inner_w = fmaxf(60.0f, width - 2.0f * pad_x);
    const float inner_h = fmaxf(24.0f, height - 2.0f * pad_y);

    if (!show_retry) {
        const float upper_h = floorf(inner_h * 0.46f);
        const float lower_y = pad_y + upper_h + 4.0f;
        const float lower_h = fmaxf(16.0f, height - pad_y - lower_y);
        float elapsed_w = (inner_w < 180.0f) ? 40.0f : 52.0f;
        L.status_bar = (fari_rect){pad_x, pad_y, fmaxf(40.0f, inner_w - elapsed_w - gap), upper_h};
        L.elapsed_label = (fari_rect){L.status_bar.x + L.status_bar.w + gap, pad_y, elapsed_w, upper_h};
        float close_w = 28.0f;
        float back_w = 52.0f;
        L.btn_close = (fari_rect){width - pad_x - close_w, lower_y, close_w, lower_h};
        L.btn_back = (fari_rect){L.btn_close.x - gap - back_w, lower_y, back_w, lower_h};
        float msg_w = fmaxf(40.0f, L.btn_back.x - gap - pad_x);
        L.message_area = (fari_rect){pad_x, lower_y, msg_w, lower_h};
        return L;
    }

    const float btn_h = f_clamp(inner_h * 0.32f, 20.0f, 26.0f);
    const float lower_y = height - pad_y - btn_h;
    const float msg_h = fmaxf(16.0f, lower_y - pad_y - 4.0f);
    L.message_area = (fari_rect){pad_x, pad_y, inner_w, msg_h};
    float retry_w = 72.0f;
    float back_w = 64.0f;
    float close_w = 28.0f;
    L.btn_retry = (fari_rect){pad_x, lower_y, retry_w, btn_h};
    L.btn_back = (fari_rect){pad_x + retry_w + gap, lower_y, back_w, btn_h};
    L.btn_close = (fari_rect){width - pad_x - close_w, lower_y, close_w, btn_h};
    return L;
}

fari_customize_layout fari_layout_customize(float width, float height, bool has_back) {
    fari_customize_layout L = {0};
    const float pad = 14.0f;
    const float inner_w = fmaxf(60.0f, width - 2.0f * pad);
    const float header_h = 24.0f;

    L.header = (fari_rect){pad, pad, inner_w, header_h};
    L.btn_close = (fari_rect){width - pad - 24.0f, pad, 24.0f, header_h};
    if (has_back) {
        L.btn_back = (fari_rect){width - pad - 24.0f - 54.0f, pad, 48.0f, header_h};
    }

    float body_top = pad + header_h + 10.0f;
    float body_h = fmaxf(140.0f, height - body_top - pad);
    float row_step = body_h / 6.0f;

    /* Row 0: System / Dark / Light theme mode pills */
    float p_gap = 6.0f;
    float p_w = fmaxf(28.0f, (inner_w - 2.0f * p_gap) / (float)FARI_THEME_MODE_COUNT);
    float p_h = f_clamp(row_step * 0.72f, 22.0f, 30.0f);
    for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
        L.theme_modes[i] = (fari_rect){pad + (float)i * (p_w + p_gap), body_top, p_w, p_h};
    }

    /* Row 1: 6 accent palette swatches */
    float acc_y = body_top + row_step;
    float label_w = 68.0f;
    float sw_area_x = pad + label_w;
    float sw_area_w = fmaxf(60.0f, inner_w - label_w);
    float sw_gap = 8.0f;
    float sw_size = f_clamp((sw_area_w - 5.0f * sw_gap) / (float)FARI_ACCENT_COUNT, 16.0f, 24.0f);
    for (uint32_t i = 0U; i < (uint32_t)FARI_ACCENT_COUNT; ++i) {
        L.accents[i] = (fari_rect){sw_area_x + (float)i * (sw_size + sw_gap), acc_y + 2.0f, sw_size, sw_size};
    }

    /* Rows 2..4: Opacity, Scale, Corner Radius sliders */
    float val_w = 46.0f;
    float track_x = pad + label_w;
    float track_w = fmaxf(60.0f, inner_w - label_w - val_w);
    float track_h = 22.0f;

    L.slider_opacity = (fari_rect){track_x, body_top + 2.0f * row_step + 2.0f, track_w, track_h};
    L.slider_scale = (fari_rect){track_x, body_top + 3.0f * row_step + 2.0f, track_w, track_h};
    L.slider_radius = (fari_rect){track_x, body_top + 4.0f * row_step + 2.0f, track_w, track_h};

    /* Row 5: Reset all saved overlay choices to config defaults */
    float reset_h = f_clamp(row_step * 0.72f, 22.0f, 28.0f);
    L.btn_reset_defaults = (fari_rect){pad, height - pad - reset_h, inner_w, reset_h};
    return L;
}

fari_hit_result fari_hit_test(fari_ui_mode mode, float width, float height, float px, float py, bool has_audio,
                              bool dropdown_open, size_t route_count, bool has_back) {
    fari_hit_result res = {.kind = FARI_HIT_NONE, .item_index = -1};
    if (px < 0.0f || py < 0.0f || px >= width || py >= height) {
        return res;
    }

    /* Bounded resize handles on right/bottom edges and bottom-right corner in Compose / Customize. */
    if (fari_mode_is_resizable(mode)) {
        const float corner = 14.0f;
        const float edge = 7.0f;
        if (px >= width - corner && py >= height - corner) {
            res.kind = FARI_HIT_RESIZE_CORNER;
            return res;
        }
        if (px >= width - edge) {
            res.kind = FARI_HIT_RESIZE_RIGHT;
            return res;
        }
        if (py >= height - edge) {
            res.kind = FARI_HIT_RESIZE_BOTTOM;
            return res;
        }
    }

    if (mode == FARI_MODE_COMPOSE) {
        fari_compose_layout L = fari_layout_compose(width, height, has_audio, dropdown_open, route_count);
        if (dropdown_open && fari_rect_contains(L.dropdown_panel, px, py)) {
            for (uint32_t i = 0U; i < L.dropdown_visible_count; ++i) {
                if (fari_rect_contains(L.dropdown_items[i], px, py)) {
                    res.kind = FARI_HIT_ROUTE_ITEM;
                    res.item_index = (int32_t)i;
                    return res;
                }
            }
            res.kind = FARI_HIT_ROUTE_PICKER;
            return res;
        }
        if (fari_rect_contains(L.text_area, px, py)) {
            res.kind = FARI_HIT_TEXT_AREA;
            return res;
        }
        if (fari_rect_contains(L.btn_speak, px, py)) {
            res.kind = FARI_HIT_BTN_SPEAK;
            return res;
        }
        if (fari_rect_contains(L.btn_region, px, py)) {
            res.kind = FARI_HIT_BTN_REGION;
            return res;
        }
        if (fari_rect_contains(L.btn_scroll, px, py)) {
            res.kind = FARI_HIT_BTN_SCROLL;
            return res;
        }
        if (fari_rect_contains(L.route_picker, px, py)) {
            res.kind = FARI_HIT_ROUTE_PICKER;
            return res;
        }
        if (fari_rect_contains(L.prep_toggle, px, py)) {
            res.kind = FARI_HIT_PREP_TOGGLE;
            return res;
        }
        if (fari_rect_contains(L.btn_customize, px, py)) {
            res.kind = FARI_HIT_BTN_CUSTOMIZE;
            return res;
        }
        if (has_audio && fari_rect_contains(L.btn_back_playback, px, py)) {
            res.kind = FARI_HIT_BTN_BACK_PLAYBACK;
            return res;
        }
        if (fari_rect_contains(L.btn_close, px, py)) {
            res.kind = FARI_HIT_BTN_CLOSE;
            return res;
        }
        res.kind = FARI_HIT_DRAG;
        return res;
    }

    if (mode == FARI_MODE_PLAYBACK) {
        fari_playback_layout L = fari_layout_playback(width, height);
        if (fari_rect_contains(L.waveform, px, py)) {
            res.kind = FARI_HIT_WAVEFORM;
            return res;
        }
        if (fari_rect_contains(L.btn_close, px, py)) {
            res.kind = FARI_HIT_BTN_CLOSE;
            return res;
        }
        if (fari_rect_contains(L.btn_compose, px, py)) {
            res.kind = FARI_HIT_BTN_COMPOSE;
            return res;
        }
        if (fari_rect_contains(L.btn_play_pause, px, py)) {
            res.kind = FARI_HIT_BTN_PLAY_PAUSE;
            return res;
        }
        if (fari_rect_contains(L.btn_speed, px, py)) {
            float rel = (px - L.btn_speed.x) / L.btn_speed.w;
            if (rel < 0.2f) {
                res.kind = FARI_HIT_BTN_SPEED_DEC;
            } else if (rel < 0.8f) {
                res.kind = FARI_HIT_BTN_SPEED_RESET;
            } else {
                res.kind = FARI_HIT_BTN_SPEED_INC;
            }
            return res;
        }
        if (fari_rect_contains(L.btn_replay, px, py)) {
            res.kind = FARI_HIT_BTN_REPLAY;
            return res;
        }
        res.kind = FARI_HIT_DRAG;
        return res;
    }

    if (mode == FARI_MODE_CUSTOMIZE) {
        fari_customize_layout L = fari_layout_customize(width, height, has_back);
        if (fari_rect_contains(L.btn_close, px, py)) {
            res.kind = FARI_HIT_BTN_CLOSE;
            return res;
        }
        if (has_back && fari_rect_contains(L.btn_back, px, py)) {
            res.kind = FARI_HIT_BTN_BACK;
            return res;
        }
        for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
            if (fari_rect_contains(L.theme_modes[i], px, py)) {
                res.kind = FARI_HIT_THEME_MODE;
                res.item_index = (int32_t)i;
                return res;
            }
        }
        for (uint32_t i = 0U; i < (uint32_t)FARI_ACCENT_COUNT; ++i) {
            if (fari_rect_contains(L.accents[i], px, py)) {
                res.kind = FARI_HIT_ACCENT;
                res.item_index = (int32_t)i;
                return res;
            }
        }
        if (fari_rect_contains(L.slider_opacity, px, py)) {
            res.kind = FARI_HIT_SLIDER_OPACITY;
            return res;
        }
        if (fari_rect_contains(L.slider_scale, px, py)) {
            res.kind = FARI_HIT_SLIDER_SCALE;
            return res;
        }
        if (fari_rect_contains(L.slider_radius, px, py)) {
            res.kind = FARI_HIT_SLIDER_RADIUS;
            return res;
        }
        if (fari_rect_contains(L.btn_reset_defaults, px, py)) {
            res.kind = FARI_HIT_BTN_RESET_DEFAULTS;
            return res;
        }
        res.kind = FARI_HIT_DRAG;
        return res;
    }

    res.kind = FARI_HIT_DRAG;
    return res;
}

fari_hit_result fari_hit_test_job(fari_job_state job_state, float width, float height, float px, float py) {
    fari_hit_result res = {.kind = FARI_HIT_NONE, .item_index = -1};
    if (px < 0.0f || py < 0.0f || px >= width || py >= height) {
        return res;
    }
    if (job_state == FARI_JOB_LOADING) {
        fari_job_layout L = fari_layout_job_status(width, height, false);
        if (fari_rect_contains(L.btn_close, px, py)) {
            res.kind = FARI_HIT_BTN_CLOSE;
            return res;
        }
        if (fari_rect_contains(L.btn_back, px, py)) {
            res.kind = FARI_HIT_BTN_BACK_COMPOSE;
            return res;
        }
        res.kind = FARI_HIT_DRAG;
        return res;
    }
    if (job_state == FARI_JOB_REFUSED || job_state == FARI_JOB_FAILED) {
        fari_job_layout L = fari_layout_job_status(width, height, true);
        if (fari_rect_contains(L.btn_retry, px, py)) {
            res.kind = FARI_HIT_BTN_RETRY;
            return res;
        }
        if (fari_rect_contains(L.btn_back, px, py)) {
            res.kind = FARI_HIT_BTN_BACK_COMPOSE;
            return res;
        }
        if (fari_rect_contains(L.btn_close, px, py)) {
            res.kind = FARI_HIT_BTN_CLOSE;
            return res;
        }
        res.kind = FARI_HIT_DRAG;
        return res;
    }
    return fari_hit_test(FARI_MODE_PLAYBACK, width, height, px, py, true, false, 0U, false);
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

double fari_speed_step(double speed, int delta_tenths) {
    double base = fari_speed_clamp(speed);
    double stepped = round((base + 0.1 * (double)delta_tenths) * 100.0) / 100.0;
    return fari_speed_clamp(stepped);
}

/* --- Minimal zero-dependency JSON helpers for catalog snapshot and ui-state.json --- */

static const char *skip_ws(const char *p) {
    while (p != NULL && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        ++p;
    }
    return p;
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
            if (esc == 'n') {
                c = '\n';
            } else if (esc == 't') {
                c = '\t';
            } else {
                c = esc;
            }
        }
        if (out != NULL && i + 1U < cap) {
            out[i++] = c;
        }
    }
    if (*p != '"') {
        return false;
    }
    if (out != NULL && cap > 0U) {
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
    if (strcmp(ev_name, "accepted") == 0) {
        parsed.kind = FARI_STATUS_ACCEPTED;
    } else if (strcmp(ev_name, "refused") == 0) {
        parsed.kind = FARI_STATUS_REFUSED;
    } else if (strcmp(ev_name, "prepping") == 0) {
        parsed.kind = FARI_STATUS_PREPPING;
    } else if (strcmp(ev_name, "synthesizing") == 0) {
        parsed.kind = FARI_STATUS_SYNTHESIZING;
    } else if (strcmp(ev_name, "first_audio") == 0) {
        parsed.kind = FARI_STATUS_FIRST_AUDIO;
    } else if (strcmp(ev_name, "playing") == 0) {
        parsed.kind = FARI_STATUS_PLAYING;
    } else if (strcmp(ev_name, "complete") == 0) {
        parsed.kind = FARI_STATUS_COMPLETE;
    } else if (strcmp(ev_name, "failed") == 0) {
        parsed.kind = FARI_STATUS_FAILED;
    } else {
        return false;
    }

    (void)extract_obj_string(start, end, "route", parsed.route, sizeof parsed.route);
    (void)extract_obj_string(start, end, "prep_backend", parsed.prep_backend, sizeof parsed.prep_backend);
    (void)extract_obj_string(start, end, "error_class", parsed.error_class, sizeof parsed.error_class);
    if (!extract_obj_string(start, end, "message", parsed.message, sizeof parsed.message)) {
        (void)extract_obj_string(start, end, "reason", parsed.message, sizeof parsed.message);
    }
    (void)extract_obj_bool(start, end, "stopped", &parsed.stopped);
    *out = parsed;
    return true;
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

void fari_catalog_init_fallback(fari_route_catalog *cat) {
    if (cat == NULL) {
        return;
    }
    *cat = (fari_route_catalog){0};
    snprintf(cat->default_route, sizeof cat->default_route, "local:kokoro");
    snprintf(cat->default_prep, sizeof cat->default_prep, "none");
    cat->items[0] = (fari_route_item){
        .is_setup = false,
        .price_per_1k = 0.0,
    };
    snprintf(cat->items[0].id, sizeof cat->items[0].id, "local:kokoro");
    snprintf(cat->items[0].label, sizeof cat->items[0].label, "local:kokoro");
    snprintf(cat->items[0].route, sizeof cat->items[0].route, "local:kokoro");
    snprintf(cat->items[0].badge, sizeof cat->items[0].badge, "local");
    cat->count = 1U;
}

bool fari_catalog_parse_json(const char *json, fari_route_catalog *out) {
    if (json == NULL || out == NULL) {
        return false;
    }
    fari_route_catalog parsed = {0};
    snprintf(parsed.default_route, sizeof parsed.default_route, "local:kokoro");
    snprintf(parsed.default_prep, sizeof parsed.default_prep, "none");

    const char *start = skip_ws(json);
    const char *arr_start = NULL;
    const char *arr_end = NULL;

    if (*start == '{') {
        const char *root_end = find_matching_brace(start);
        if (root_end == NULL) {
            return false;
        }
        (void)extract_obj_string(start, root_end, "default_route", parsed.default_route, sizeof parsed.default_route);
        (void)extract_obj_string(start, root_end, "default_setup", parsed.default_setup, sizeof parsed.default_setup);
        (void)extract_obj_string(start, root_end, "default_prep", parsed.default_prep, sizeof parsed.default_prep);
        if (extract_obj_string(start, root_end, "prep_on_backend", parsed.prep_on_backend,
                               sizeof parsed.prep_on_backend) &&
            strcmp(parsed.prep_on_backend, "none") == 0) {
            parsed.prep_on_backend[0] = '\0';
        }

        const char *items_key = strstr(start, "\"items\"");
        if (items_key != NULL && items_key < root_end) {
            const char *br = strchr(items_key, '[');
            if (br != NULL && br < root_end) {
                arr_start = br;
                arr_end = find_matching_bracket(br);
            }
        }
    } else if (*start == '[') {
        /* Fallback compatibility with plain `fari models --json` array output. */
        arr_start = start;
        arr_end = find_matching_bracket(start);
    }

    if (arr_start == NULL || arr_end == NULL) {
        return false;
    }

    const char *p = arr_start + 1;
    while (p < arr_end && parsed.count < (size_t)FARI_MAX_CATALOG_ITEMS) {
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
        fari_route_item item = {0};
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
        if (item.id[0] != '\0') {
            parsed.items[parsed.count++] = item;
        }
        p = obj_end + 1;
    }

    if (parsed.count == 0U) {
        return false;
    }
    *out = parsed;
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
    *store = (fari_ui_state_store){0};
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
    bool prep_flag = false;
    if (extract_obj_bool(buf, top_end, "choice_prep_enabled", &prep_flag)) {
        store->has_choice_prep = true;
        store->choice_prep_enabled = prep_flag;
    }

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
    if (store->has_choice_prep) {
        fprintf(fp, "  \"choice_prep_enabled\": %s,\n", store->choice_prep_enabled ? "true" : "false");
    }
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
        *store = (fari_ui_state_store){0};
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
