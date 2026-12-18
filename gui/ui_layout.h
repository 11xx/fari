#ifndef FARI_GUI_UI_LAYOUT_H
#define FARI_GUI_UI_LAYOUT_H

#include "pcm_stream.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    FARI_VIEWPORT_MARGIN = 12,
    FARI_DEFAULT_OUTPUT_W = 1920,
    FARI_DEFAULT_OUTPUT_H = 1080,
    FARI_MAX_CATALOG_ITEMS = 64,
    FARI_MAX_DROPDOWN_VISIBLE = 6,
    FARI_MAX_SAVED_OUTPUTS = 16,
};

typedef enum fari_ui_mode {
    FARI_MODE_COMPOSE = 0,
    FARI_MODE_CAPTURE_HANDOFF = 1,
    FARI_MODE_PLAYBACK = 2,
    FARI_MODE_CUSTOMIZE = 3,
} fari_ui_mode;

typedef enum fari_job_state {
    FARI_JOB_IDLE = 0,
    FARI_JOB_LOADING,
    FARI_JOB_PLAYING,
    FARI_JOB_REFUSED,
    FARI_JOB_FAILED,
} fari_job_state;

typedef enum fari_status_event_kind {
    FARI_STATUS_UNKNOWN = 0,
    FARI_STATUS_ACCEPTED,
    FARI_STATUS_REFUSED,
    FARI_STATUS_PREPPING,
    FARI_STATUS_SYNTHESIZING,
    FARI_STATUS_FIRST_AUDIO,
    FARI_STATUS_PLAYING,
    FARI_STATUS_COMPLETE,
    FARI_STATUS_FAILED,
} fari_status_event_kind;

typedef struct fari_status_event {
    fari_status_event_kind kind;
    char route[96];
    char prep_backend[32];
    char error_class[64];
    char message[256];
    bool stopped;
} fari_status_event;

typedef enum fari_hit_kind {
    FARI_HIT_NONE = 0,
    FARI_HIT_DRAG,
    FARI_HIT_RESIZE_RIGHT,
    FARI_HIT_RESIZE_BOTTOM,
    FARI_HIT_RESIZE_CORNER,
    /* Compose controls */
    FARI_HIT_TEXT_AREA,
    FARI_HIT_BTN_SPEAK,
    FARI_HIT_BTN_REGION,
    FARI_HIT_BTN_SCROLL,
    FARI_HIT_BTN_CUSTOMIZE,
    FARI_HIT_BTN_BACK_PLAYBACK,
    FARI_HIT_ROUTE_PICKER,
    FARI_HIT_ROUTE_ITEM,
    FARI_HIT_PREP_TOGGLE,
    /* Playback controls */
    FARI_HIT_WAVEFORM,
    FARI_HIT_BTN_PLAY_PAUSE,
    FARI_HIT_BTN_SPEED_DEC,
    FARI_HIT_BTN_SPEED_RESET,
    FARI_HIT_BTN_SPEED_INC,
    FARI_HIT_BTN_REPLAY,
    FARI_HIT_BTN_COMPOSE,
    FARI_HIT_BTN_RETRY,
    FARI_HIT_BTN_BACK_COMPOSE,
    /* Customize controls */
    FARI_HIT_THEME_MODE,
    FARI_HIT_ACCENT,
    FARI_HIT_SLIDER_OPACITY,
    FARI_HIT_SLIDER_SCALE,
    FARI_HIT_SLIDER_RADIUS,
    FARI_HIT_BTN_RESET_DEFAULTS,
    FARI_HIT_BTN_BACK,
    /* Shared */
    FARI_HIT_BTN_CLOSE,
} fari_hit_kind;

typedef enum fari_cursor_hint {
    FARI_CURSOR_DEFAULT = 0,
    FARI_CURSOR_POINTER,
    FARI_CURSOR_TEXT,
    FARI_CURSOR_GRAB,
    FARI_CURSOR_GRABBING,
    FARI_CURSOR_EW_RESIZE,
    FARI_CURSOR_NS_RESIZE,
    FARI_CURSOR_NWSE_RESIZE,
} fari_cursor_hint;

typedef struct fari_rect {
    float x;
    float y;
    float w;
    float h;
} fari_rect;

typedef struct fari_size_bounds {
    uint32_t min_w;
    uint32_t min_h;
    uint32_t max_w;
    uint32_t max_h;
    uint32_t default_w;
    uint32_t default_h;
} fari_size_bounds;

typedef struct fari_geom {
    int32_t margin_left;
    int32_t margin_top;
    uint32_t width;
    uint32_t height;
} fari_geom;

typedef struct fari_morph {
    bool active;
    fari_geom from;
    fari_geom to;
    uint64_t start_ms;
    uint32_t duration_ms;
} fari_morph;

typedef struct fari_hit_result {
    fari_hit_kind kind;
    int32_t item_index;
} fari_hit_result;

typedef struct fari_compose_layout {
    fari_rect header;
    fari_rect btn_back_playback;
    fari_rect btn_customize;
    fari_rect btn_close;
    fari_rect text_area;
    fari_rect text_inner;
    fari_rect route_picker;
    fari_rect prep_toggle;
    fari_rect btn_speak;
    fari_rect btn_region;
    fari_rect btn_scroll;
    fari_rect dropdown_panel;
    fari_rect dropdown_items[FARI_MAX_DROPDOWN_VISIBLE];
    uint32_t dropdown_visible_count;
} fari_compose_layout;

typedef struct fari_playback_layout {
    fari_rect waveform;
    fari_rect time_label;
    fari_rect btn_compose;
    fari_rect btn_close;
    fari_rect btn_play_pause;
    fari_rect btn_speed;
    fari_rect btn_speed_dec;
    fari_rect btn_speed_mid;
    fari_rect btn_speed_inc;
    fari_rect btn_replay;
    fari_rect route_badge;
} fari_playback_layout;

typedef struct fari_job_layout {
    fari_rect status_bar;
    fari_rect elapsed_label;
    fari_rect message_area;
    fari_rect btn_retry;
    fari_rect btn_back;
    fari_rect btn_close;
} fari_job_layout;

typedef struct fari_customize_layout {
    fari_rect header;
    fari_rect btn_back;
    fari_rect btn_close;
    fari_rect theme_modes[FARI_THEME_MODE_COUNT];
    fari_rect accents[FARI_ACCENT_COUNT];
    fari_rect slider_opacity;
    fari_rect slider_scale;
    fari_rect slider_radius;
    fari_rect btn_reset_defaults;
} fari_customize_layout;

typedef struct fari_route_item {
    bool is_setup;
    char id[96];
    char label[96];
    char route[96];
    char badge[32];
    char prep_backend[32];
    double price_per_1k;
} fari_route_item;

typedef struct fari_route_catalog {
    fari_route_item items[FARI_MAX_CATALOG_ITEMS];
    size_t count;
    char default_route[96];
    char default_setup[96];
    char default_prep[32];
    char prep_on_backend[32];
} fari_route_catalog;

typedef struct fari_output_state {
    char output_name[64];
    int32_t margin_left;
    int32_t margin_top;
    uint32_t compose_w;
    uint32_t compose_h;
    uint32_t customize_w;
    uint32_t customize_h;
    uint32_t playback_w;
    uint32_t playback_h;
    bool has_position;
} fari_output_state;

typedef struct fari_ui_state_store {
    bool has_choice_route;
    bool choice_is_setup;
    char choice_route[96];
    char choice_setup[96];
    bool has_choice_prep;
    bool choice_prep_enabled;
    fari_output_state entries[FARI_MAX_SAVED_OUTPUTS];
    size_t count;
} fari_ui_state_store;

/* Mode helpers */
const char *fari_mode_name(fari_ui_mode mode);
const char *fari_job_state_name(fari_job_state state);
bool fari_mode_wants_keyboard(fari_ui_mode mode);
bool fari_mode_is_resizable(fari_ui_mode mode);

/* Taste bounds and strict viewport clamping */
fari_size_bounds fari_mode_bounds(fari_ui_mode mode, uint32_t output_w, uint32_t output_h);
fari_geom fari_clamp_geometry(fari_ui_mode mode, fari_geom geom, uint32_t output_w, uint32_t output_h);
fari_geom fari_default_geometry(fari_ui_mode mode, uint32_t output_w, uint32_t output_h);
fari_geom fari_morph_target_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w, uint32_t target_h,
                                     uint32_t output_w, uint32_t output_h);

/* Smooth cubic ease-out morph interpolation with per-frame viewport clamping */
void fari_morph_start(fari_morph *m, fari_geom from, fari_geom to, uint64_t now_ms, bool reduced_motion);
fari_geom fari_morph_sample(fari_morph *m, fari_ui_mode mode, uint64_t now_ms, uint32_t output_w, uint32_t output_h);

/* Layout calculation & hit testing */
bool fari_rect_contains(fari_rect r, float x, float y);
fari_compose_layout fari_layout_compose(float width, float height, bool has_audio, bool dropdown_open,
                                        size_t route_count);
fari_playback_layout fari_layout_playback(float width, float height);
fari_job_layout fari_layout_job_status(float width, float height, bool show_retry);
fari_customize_layout fari_layout_customize(float width, float height, bool has_back);

fari_hit_result fari_hit_test(fari_ui_mode mode, float width, float height, float px, float py, bool has_audio,
                              bool dropdown_open, size_t route_count, bool has_back);
fari_hit_result fari_hit_test_job(fari_job_state job_state, float width, float height, float px, float py);
fari_cursor_hint fari_cursor_for_hit(fari_hit_kind kind, bool dragging);
float fari_slider_value_from_x(fari_rect track, float px, float min_val, float max_val);
double fari_speed_clamp(double speed);
double fari_speed_step(double speed, int delta_tenths);

/* Status channel NDJSON line parser */
bool fari_status_parse_line(const char *line, fari_status_event *out);

/* Catalog snapshot parsing (supports fari open --snapshot JSON and fari models --json) */
void fari_catalog_init_fallback(fari_route_catalog *cat);
bool fari_catalog_parse_json(const char *json, fari_route_catalog *out);
bool fari_catalog_load_file(const char *path, fari_route_catalog *out);
size_t fari_catalog_find_selection(const fari_route_catalog *cat, const char *route, const char *setup);
void fari_catalog_format_price(const fari_route_item *item, char *out, size_t cap);

/* Per-output UI state and overlay choices ($XDG_STATE_HOME/fari/ui-state.json) */
void fari_ui_state_load(fari_ui_state_store *store);
bool fari_ui_state_save(const fari_ui_state_store *store);
bool fari_ui_state_reset(fari_ui_state_store *store);
const fari_output_state *fari_ui_state_find(const fari_ui_state_store *store, const char *output_name);
void fari_ui_state_upsert(fari_ui_state_store *store, const fari_output_state *entry);

#endif
