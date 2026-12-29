#ifndef FARI_GUI_UI_LAYOUT_H
#define FARI_GUI_UI_LAYOUT_H

#include "pcm_stream.h"
#include "reading.h"
#include "skin.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    FARI_VIEWPORT_MARGIN = 12,
    FARI_DEFAULT_OUTPUT_W = 1920,
    FARI_DEFAULT_OUTPUT_H = 1080,
    FARI_MAX_CATALOG_ITEMS = 64,
    FARI_MAX_PICKER_GROUPS = 12,
    FARI_MAX_PICKER_ENTRIES = FARI_MAX_CATALOG_ITEMS + FARI_MAX_PICKER_GROUPS,
    FARI_MAX_PREP_ITEMS = 12,
    FARI_MAX_PREP_MODELS = 8,
    FARI_MAX_PREP_ENTRIES = 32,
    FARI_MAX_OPENROUTER_PROVIDERS = 24,
    FARI_MAX_KEYS = 16,
    FARI_MAX_KEY_ITEMS = 8,
    FARI_MAX_CAST_FAMILIES = 6,
    FARI_MAX_CAST_PINS = 24,
    FARI_MAX_VOICE_PREFS = 16,
    FARI_MAX_CAST_SPEAKERS = 24,
    FARI_VOICE_ID_BYTES = 96,
    FARI_MAX_AVOIDED = 48,
    FARI_STEER_VOICES = 4, /* usual, female, male, surprise */
    FARI_PICKER_FILTER_BYTES = 64,
    FARI_SHADOW_GUTTER = 12,
    FARI_LEGEND_KEYS = 5,
    FARI_MAX_SAVED_OUTPUTS = 16,
    FARI_MAX_SENTENCES_PER_CHUNK = 64,
    FARI_MAX_RECENT_READINGS = 5,
    FARI_MAX_UI_ANIMS = 24,
    FARI_UI_ANIM_SWITCH_MS = 150,
    FARI_UI_ANIM_SEG_MS = 170,
};

typedef struct fari_ui_anim {
    uint32_t id;
    float from;
    float to;
    float current;
    uint64_t start_ms;
    uint32_t dur_ms;
    bool active;
    bool initialized;
} fari_ui_anim;

typedef enum fari_ui_mode {
    FARI_MODE_COMPOSE = 0,
    FARI_MODE_CAPTURE_HANDOFF = 1,
    FARI_MODE_PLAYBACK = 2,
    FARI_MODE_SETTINGS = 3,
    FARI_MODE_NOWPLAYING = 4, /* expanded player: the spoken text, seek bar and controls */
} fari_ui_mode;

typedef enum fari_settings_tab {
    FARI_SETTINGS_TAB_APPEARANCE = 0,
    FARI_SETTINGS_TAB_PREP = 1,
    FARI_SETTINGS_TAB_SPEECH = 2,
    FARI_SETTINGS_TAB_PRIVACY = 3,
    FARI_SETTINGS_TAB_STORAGE = 4,
    FARI_SETTINGS_TAB_OUTPUT = 5,
    FARI_SETTINGS_TAB_COUNT = 6,
} fari_settings_tab;

typedef enum fari_settings_sub {
    FARI_SETTINGS_SUB_NONE = 0,
    FARI_SETTINGS_SUB_ENTRY,
    FARI_SETTINGS_SUB_ADD,
    FARI_SETTINGS_SUB_CAST,
    FARI_SETTINGS_SUB_VOICE,
    FARI_SETTINGS_SUB_KEY_DETAIL,
} fari_settings_sub;

typedef enum fari_key_store_kind {
    FARI_KEY_STORE_PASS = 0,
    FARI_KEY_STORE_RBW = 1,
} fari_key_store_kind;

typedef enum fari_key_browse_state {
    FARI_KEY_BROWSE_IDLE = 0,
    FARI_KEY_BROWSE_LOADING,
    FARI_KEY_BROWSE_AVAILABLE,
    FARI_KEY_BROWSE_UNLOCKED,
    FARI_KEY_BROWSE_LOCKED,
    FARI_KEY_BROWSE_ABSENT,
    FARI_KEY_BROWSE_ERROR,
} fari_key_browse_state;

typedef struct fari_key_browse_entry {
    char id[128];
    char label[160];
} fari_key_browse_entry;

typedef enum fari_setting_key_id {
    FARI_SETKEY_NONE = -1,
    FARI_SETKEY_PREP_ENABLED = 0,
    FARI_SETKEY_PREP_ENTRY = 1,
    FARI_SETKEY_PREP_FALLBACK = 2,
    FARI_SETKEY_SPEECH_FALLBACK_ROUTE = 3,
    FARI_SETKEY_SPEECH_LOCAL_FALLBACK = 4,
    FARI_SETKEY_SPEECH_EXPRESSION = 5,
    FARI_SETKEY_SPEECH_SOUND_EFFECTS = 6,
    FARI_SETKEY_SPEECH_HORIZON_SECONDS = 7,
    FARI_SETKEY_SPEECH_MAX_IN_FLIGHT = 8,
    FARI_SETKEY_ROUTING_ZDR = 9,
    FARI_SETKEY_ROUTING_TRAINING = 10,
    FARI_SETKEY_ROUTING_MAX_COST = 11,
    FARI_SETKEY_LIBRARY_KEEP = 12,
    FARI_SETKEY_LOGS_KEEP = 13,
    FARI_SETKEY_LIBRARY_PRUNE_AUDIO_DAYS = 14,
    FARI_SETKEY_REGION_THEN = 15,
    FARI_SETKEY_REGION_NEXT = 16,
    FARI_SETKEY_COUNT = 17,
} fari_setting_key_id;

typedef enum fari_job_state {
    FARI_JOB_IDLE = 0,
    FARI_JOB_LOADING,
    FARI_JOB_CAPTURING,
    FARI_JOB_PLAYING,
    FARI_JOB_REFUSED,
    FARI_JOB_FAILED,
} fari_job_state;

typedef enum fari_status_event_kind {
    FARI_STATUS_UNKNOWN = 0,
    FARI_STATUS_ACCEPTED,
    FARI_STATUS_REFUSED,
    FARI_STATUS_SELECTING,
    FARI_STATUS_CAPTURE_REGION,
    FARI_STATUS_CAPTURING,
    FARI_STATUS_OCR,
    FARI_STATUS_RECOGNIZED,
    FARI_STATUS_PREPPING,
    FARI_STATUS_SYNTHESIZING,
    FARI_STATUS_FIRST_AUDIO,
    FARI_STATUS_PLAYING,
    FARI_STATUS_TEXT,
    FARI_STATUS_NOTICE,
    FARI_STATUS_COMPLETE,
    FARI_STATUS_FAILED,
    FARI_STATUS_CANCELLED,
} fari_status_event_kind;

enum {
    FARI_STATUS_TEXT_BYTES = 12800,
    FARI_NOTICE_BYTES = 256,
    FARI_NOTICE_DURATION_MS = 6000,
};

typedef struct fari_cost_refusal_info {
    bool has_details;
    double estimated_synth_usd;
    double estimated_prep_usd;
    double estimated_total_usd;
    double required_ceiling_usd;
    double max_cost_usd;
    double retry_headroom;
} fari_cost_refusal_info;

typedef struct fari_status_event {
    fari_status_event_kind kind;
    char route[96];
    char from_route[96];
    char prep_backend[32];
    char error_class[64];
    char reason[256];
    char message[256];
    char short_text[FARI_NOTICE_BYTES];
    char geometry[64];
    char capture_mode[16];
    int32_t chunk_index; /* -1 when omitted */
    bool stopped;
    bool clear;  /* capture_region: the picture cannot be taken without what covers it */
    bool scroll; /* capture_region: scrolling on from this geometry may be offered, and its picture is taken */
    /* FARI_STATUS_RECOGNIZED: a capture whose text goes to the compose box. */
    char capture[64];
    char text_path[512];
    char picture_path[512];
    char warning[256]; /* the first thing to know about how the text was read */
    fari_cost_refusal_info cost;
    /* FARI_STATUS_TEXT: one spoken chunk (post-prep) and where its audio starts. */
    char title[128];
    char text[FARI_STATUS_TEXT_BYTES];
    double start_seconds;
    char reading_id[64]; /* the library reading this run belongs to, empty when there is none */
    bool unkept;         /* the run leaves nothing in the library */
    fari_reading_facts facts;
    double speed; /* pace asked for by this reading alone, 0 when omitted */
} fari_status_event;

typedef struct fari_run_notice {
    char text[FARI_NOTICE_BYTES];
    char short_text[FARI_NOTICE_BYTES];
    uint64_t arrived_ms;
    uint64_t expires_ms;
} fari_run_notice;

typedef enum fari_hit_kind {
    FARI_HIT_NONE = 0,
    FARI_HIT_DRAG,
    FARI_HIT_RESIZE_RIGHT,
    FARI_HIT_RESIZE_BOTTOM,
    FARI_HIT_RESIZE_CORNER,
    /* Compose controls */
    FARI_HIT_TEXT_AREA,
    FARI_HIT_BTN_TEXT_STEER,
    FARI_HIT_BTN_TEXT_GHOST,
    FARI_HIT_BTN_TEXT_PASTE,
    FARI_HIT_BTN_TEXT_SELECT_ALL,
    FARI_HIT_BTN_TEXT_CLEAR,
    FARI_HIT_BTN_PICTURE, /* shows the picture the text was read from */
    FARI_HIT_BTN_UNDO,
    FARI_HIT_STEER_TEXT,
    FARI_HIT_STEER_VOICE,  /* the voice of this reading: opens and closes its choice */
    FARI_HIT_STEER_WHO,    /* item 0 keeps the usual voice, then female, male and surprise */
    FARI_HIT_STEER_ACCENT, /* item indexes the offered accents */
    FARI_HIT_STEER_TRAY,   /* the choice between its controls */
    FARI_HIT_STEER_CLEAR,
    FARI_HIT_BTN_SPEAK,
    FARI_HIT_BTN_REGION,
    FARI_HIT_BTN_CUSTOMIZE,
    FARI_HIT_BTN_BACK_PLAYBACK,
    FARI_HIT_ROUTE_PICKER,
    FARI_HIT_ROUTE_ITEM,
    FARI_HIT_PICKER_SEARCH,
    FARI_HIT_PICKER_PANEL,
    FARI_HIT_PREP_TOGGLE,
    FARI_HIT_PREP_SETTINGS, /* clicking the model label on the compose prep chip opens Settings at Prep */
    FARI_HIT_RECENT_TOGGLE,
    FARI_HIT_RECENT_ROW,
    FARI_HIT_RECENT_DELETE,
    FARI_HIT_BTN_FORGET,
    /* Playback controls */
    FARI_HIT_WAVEFORM,
    FARI_HIT_BTN_PLAY_PAUSE,
    FARI_HIT_BTN_SPEED_DEC,
    FARI_HIT_BTN_SPEED_RESET,
    FARI_HIT_BTN_SPEED_INC,
    FARI_HIT_BTN_SPEED_CYCLE,
    FARI_HIT_SEEK_BACK,
    FARI_HIT_SEEK_FWD,
    FARI_HIT_BTN_REPLAY,
    FARI_HIT_BTN_COMPOSE,
    FARI_HIT_BTN_RETRY,
    FARI_HIT_BTN_BYPASS_COST,
    FARI_HIT_BTN_ERROR_PRIVACY,
    FARI_HIT_BTN_BACK_COMPOSE,
    FARI_HIT_BTN_FINISH_CAPTURE,
    FARI_HIT_BTN_SCROLL,    /* reads the region again, the whole page this time */
    FARI_HIT_TITLE,         /* pill or expanded player title: toggles expanded view */
    FARI_HIT_BTN_NEW,       /* expanded player to compose */
    FARI_HIT_VOICE_KEEP,    /* the voice being heard becomes the family's own */
    FARI_HIT_VOICE_AVOID,   /* the voice being heard is never drawn again */
    FARI_HIT_VOICE_UNDO,
    FARI_HIT_CAST_NAME,     /* a speaker named above the text */
    /* Settings / Appearance controls */
    FARI_HIT_SKIN,
    FARI_HIT_THEME_MODE,
    FARI_HIT_ACCENT,
    FARI_HIT_SLIDER_OPACITY,
    FARI_HIT_SLIDER_SCALE,
    FARI_HIT_SLIDER_RADIUS,
    FARI_HIT_BTN_RESET_DEFAULTS,
    FARI_HIT_BTN_BACK,
    FARI_HIT_SETTINGS_TAB,
    FARI_HIT_SETTINGS_OUTPUT,
    FARI_HIT_SETTINGS_RESET,
    FARI_HIT_SETTINGS_PREP_ENABLED,
    FARI_HIT_SETTINGS_ENTRY_SELECT,
    FARI_HIT_SETTINGS_ENTRY_DETAIL,
    FARI_HIT_SETTINGS_ENTRY_UNHIDE,
    FARI_HIT_SETTINGS_ADD_MODEL,
    FARI_HIT_SETTINGS_SHOW_HIDDEN,
    FARI_HIT_SETTINGS_PROVIDER,
    FARI_HIT_SETTINGS_EFFORT,
    FARI_HIT_SETTINGS_ENTRY_ENABLED,
    FARI_HIT_SETTINGS_USE_FALLBACK,
    FARI_HIT_SETTINGS_HIDE_ENTRY,
    FARI_HIT_SETTINGS_REMOVE_ENTRY,
    FARI_HIT_SETTINGS_ADD_BACKEND,
    FARI_HIT_SETTINGS_ADD_SUGGESTION,
    FARI_HIT_SETTINGS_ADD_MODEL_INPUT,
    FARI_HIT_SETTINGS_ADD_EFFORT,
    FARI_HIT_SETTINGS_ADD_SUBMIT,
    FARI_HIT_SETTINGS_FALLBACK_ROUTE,
    FARI_HIT_SETTINGS_FALLBACK_ITEM,
    FARI_HIT_SETTINGS_FALLBACK_PANEL,
    FARI_HIT_SETTINGS_LOCAL_FALLBACK,
    FARI_HIT_SETTINGS_EXPRESSION,
    FARI_HIT_SETTINGS_VOICE_CHOICE,  /* item is a fari_voice_choice */
    FARI_HIT_SETTINGS_GENDER,        /* item 0 steps back, 1 forward */
    FARI_HIT_SETTINGS_AVOIDED,       /* shows and hides the voices that are never drawn */
    FARI_HIT_SETTINGS_ALLOW,         /* item indexes the avoided voices */
    FARI_HIT_SETTINGS_PER_MODEL,     /* shows and hides each family's own voice and accent */
    FARI_HIT_SETTINGS_ACCENT,        /* accent for every voice; item 0 steps back, 1 forward */
    FARI_HIT_SETTINGS_FAMILY_ACCENT, /* the shown family's own accent, stepped the same way */
    FARI_HIT_SETTINGS_VOICES_FAMILY,
    FARI_HIT_SETTINGS_DEFAULT_VOICE, /* item 0 is the family in use, 1 the family shown under "Per model" */
    FARI_HIT_SETTINGS_CAST_OPEN,
    FARI_HIT_SETTINGS_CAST_FAMILY,
    FARI_HIT_SETTINGS_CAST_SPEAKER,
    FARI_HIT_SETTINGS_CAST_PINNED_SPEAKER,
    FARI_HIT_SETTINGS_VOICE_PICK,
    FARI_HIT_SETTINGS_VOICE_PREVIEW,
    FARI_HIT_SETTINGS_SOUND_EFFECTS,
    FARI_HIT_SETTINGS_HORIZON_DEC,
    FARI_HIT_SETTINGS_HORIZON_INC,
    FARI_HIT_SETTINGS_IN_FLIGHT_DEC,
    FARI_HIT_SETTINGS_IN_FLIGHT_INC,
    FARI_HIT_SETTINGS_ZDR,
    FARI_HIT_SETTINGS_TRAINING,
    FARI_HIT_SETTINGS_COST_DEC,
    FARI_HIT_SETTINGS_COST_INC,
    FARI_HIT_SETTINGS_KEY_ROW,
    FARI_HIT_SETTINGS_KEY_PASTE,
    FARI_HIT_SETTINGS_KEY_TIER,
    FARI_HIT_SETTINGS_KEY_STORE_TAB,
    FARI_HIT_SETTINGS_KEY_STORE_ENTRY,
    FARI_HIT_SETTINGS_KEY_UNBIND,
    FARI_HIT_SETTINGS_KEEP,
    FARI_HIT_SETTINGS_CAPTURE_THEN,
    FARI_HIT_SETTINGS_CAPTURE_NEXT,
    FARI_HIT_SETTINGS_TEXT_READER,
    FARI_HIT_SETTINGS_LOGS_KEEP,
    FARI_HIT_SETTINGS_CLEAR_AUDIO,
    FARI_HIT_SETTINGS_CLEAR_PREP,
    FARI_HIT_SETTINGS_PRUNE_TOGGLE,
    FARI_HIT_SETTINGS_PRUNE_DEC,
    FARI_HIT_SETTINGS_PRUNE_INC,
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

/* Scaled metrics for the compose text-box quick-action lane and floating pill. */
typedef struct fari_text_action_metrics {
    float lane_h;
    float lane_gap;
    float pill_h;
    float pill_inset_b;
    float pill_inset_r;
    float hint_pad_l;
    float hint_gap_r;
    float pad_out;
    float paste_pad_l;
    float paste_pad_r;
    float icon_gap;
    float paste_icon_sz;
    float select_icon_sz;
    float close_icon_sz;
    float sep_h;
    float sep_w;
    float sep_space;
    float icon_btn_w;
    float icon_btn_gap;
} fari_text_action_metrics;

/* Computes scaled quick-action pill and lane metrics from unscaled skin metrics M and scale S. */
fari_text_action_metrics fari_compose_text_action_metrics(const fari_skin_metrics *m, float s);

/* Compose card, in card-local logical pixels. */
typedef struct fari_compose_layout {
    fari_rect header;
    fari_rect title;
    fari_rect btn_back_playback;
    fari_rect btn_customize;
    fari_rect btn_close;
    fari_rect text_area;
    fari_rect text_inner;
    fari_rect text_action_lane;
    fari_rect text_action_hint;
    fari_rect text_action_pill;
    fari_rect btn_undo;       /* right end of the hint lane, shown while a deletion can be undone */
    /* One-reading instruction. The box is empty while the line is closed. */
    fari_rect btn_text_steer;
    fari_rect steer_box;
    fari_rect steer_inner;
    fari_rect steer_icon;
    fari_rect btn_steer_clear; /* empties the instruction, present while it holds text */
    fari_rect btn_steer_voice;
    /* The choice below the instruction, inside its box. Rows that do not fit are empty. */
    fari_rect steer_who[FARI_STEER_VOICES];
    fari_rect steer_accents;
    fari_rect steer_note;
    fari_rect btn_text_ghost; /* keep nothing of what is spoken next */
    fari_rect btn_text_paste;
    fari_rect btn_text_select_all;
    fari_rect btn_text_clear;
    fari_rect btn_text_scroll;  /* left of the others, empty unless scrolling on is offered */
    fari_rect btn_text_picture; /* left of the others, empty unless the box holds a capture */
    fari_rect route_picker;
    fari_rect prep_toggle; /* whole prep chip */
    fari_rect prep_switch; /* switch hit region inside the prep chip */
    fari_rect prep_label;  /* model label hit region inside the prep chip: opens Settings at Prep */
    fari_rect btn_speak;
    fari_rect btn_region;
    /* Recent readings section below the action row */
    bool recent_visible;
    bool recent_expanded;
    size_t recent_shown;
    fari_rect recent_box;
    fari_rect recent_toggle;
    fari_rect recent_rows[FARI_MAX_RECENT_READINGS];
} fari_compose_layout;

/* Room asked for by the open instruction line; zero TEXT_H means closed. */
typedef struct fari_steer_slot {
    float text_h;  /* height of its text, in logical pixels */
    float voice_w; /* width of the voice chip, 0 for a usual one */
    bool has_text; /* there is something to clear */
    bool tray;     /* the voice choice is open */
    float moving_h; /* height while it opens or closes, 0 at rest */
} fari_steer_slot;

typedef struct fari_recent_reading {
    char id[64];
    char title[256];
    char kind[24];
    char created_at[40];
    char voice[64];
    int32_t speakers;
    bool has_audio;
    bool has_duration;
    double audio_seconds;
} fari_recent_reading;

typedef struct fari_recent_list {
    fari_recent_reading items[FARI_MAX_RECENT_READINGS];
    size_t count;
} fari_recent_list;

typedef enum fari_picker_entry_kind {
    FARI_PICKER_GROUP = 0,
    FARI_PICKER_ITEM = 1,
} fari_picker_entry_kind;

/* One row of the model picker list; y is relative to the top of the list content. */
typedef struct fari_picker_entry {
    uint8_t kind;
    uint8_t first;   /* first group in the list (no separator above it) */
    uint16_t index;  /* catalog index for items, first catalog index of the group for headers */
    float y;
    float h;
} fari_picker_entry;

typedef struct fari_picker_model {
    fari_picker_entry entries[FARI_MAX_PICKER_ENTRIES];
    size_t count;
    size_t item_count;
    float content_h;
} fari_picker_model;

/* Picker panel placed above (or below) the compose card, in card-local coordinates. */
typedef struct fari_picker_layout {
    bool above;
    bool attached; /* panel hangs flush off the anchor row (the chip row) */
    fari_rect panel;
    fari_rect search;
    fari_rect list;
} fari_picker_layout;

typedef struct fari_playback_layout {
    fari_rect widget;       /* sound-reactive widget */
    fari_rect progress;     /* seek bar hit target (the drawn bar is thinner, centred in it) */
    fari_rect time_label;
    fari_rect label;
    fari_rect status;
    fari_rect reading;
    fari_rect art;
    fari_rect tally;
    fari_rect btn_play_pause;
    fari_rect btn_speed;
    fari_rect btn_speed_dec;
    fari_rect btn_speed_mid;
    fari_rect btn_speed_inc;
    fari_rect btn_replay;
    fari_rect btn_compose;
    fari_rect btn_close;
    fari_rect legend;
    fari_rect legend_keys[FARI_LEGEND_KEYS];
} fari_playback_layout;

/* Expanded player, in card-local logical pixels. */
typedef struct fari_nowplaying_layout {
    fari_rect widget;
    fari_rect title;
    fari_rect subtitle;
    fari_rect btn_new;
    fari_rect btn_scroll; /* empty unless scrolling on is offered */
    fari_rect btn_play_pause;
    fari_rect btn_close;
    fari_rect altered; /* changed-text mark and its summary, empty without one */
    fari_rect cast;    /* read-only voices, empty unless there are several */
    int cast_lines;
    fari_rect who;       /* who is reading, empty unless chance picked a voice */
    fari_rect btn_keep;
    fari_rect btn_avoid;
    fari_rect btn_undo;  /* takes the place of both once one was used */
    fari_rect body;
    fari_rect progress;
    fari_rect time_label;
    fari_rect btn_speed;
    fari_rect btn_speed_dec;
    fari_rect btn_speed_mid;
    fari_rect btn_speed_inc;
    fari_rect btn_forget;
    fari_rect btn_picture; /* empty unless the reading has a picture */
} fari_nowplaying_layout;

typedef struct fari_job_layout {
    fari_rect status_bar;
    fari_rect elapsed_label;
    fari_rect message_area;
    fari_rect btn_retry;
    fari_rect btn_privacy;
    fari_rect btn_scroll; /* empty unless scrolling on is offered */
    fari_rect btn_back;
    fari_rect btn_close;
    bool show_privacy;
    bool show_bypass_cost;
    bool show_limit_label;
} fari_job_layout;

typedef struct fari_customize_layout {
    fari_rect header;
    fari_rect title;
    fari_rect btn_back;
    fari_rect btn_close;
    fari_rect skins[FARI_SKIN_COUNT];
    fari_rect theme_modes[FARI_THEME_MODE_COUNT];
    fari_rect accents[FARI_ACCENT_COUNT + 1];
    fari_rect slider_opacity;
    fari_rect slider_scale;
    fari_rect slider_radius;
    fari_rect btn_reset_defaults;
    float label_x;
} fari_customize_layout;

typedef struct fari_settings_header_layout {
    fari_rect header;
    fari_rect body;
    fari_rect title;
    fari_rect subtitle;
    fari_rect btn_back;
    fari_rect btn_close;
    fari_rect tab_bar;
    fari_rect tabs[FARI_SETTINGS_TAB_COUNT];
    bool in_drill;
} fari_settings_header_layout;

typedef struct fari_settings_prep_layout {
    fari_rect sw_row;
    fari_rect sw_reset;
    fari_rect group_hdr;
    fari_rect entry_reset;
    fari_rect error_banner;
    fari_rect list;
    fari_rect btn_add;
    fari_rect btn_hidden;
    fari_rect kbd_hint;
    int32_t visible_indices[FARI_MAX_PREP_ENTRIES];
    size_t visible_count;
    size_t hidden_count;
    float row_h;
    float content_h;
    float chevron_w;
    float unhide_w;
} fari_settings_prep_layout;

typedef struct fari_settings_entry_layout {
    fari_rect prov_group;
    fari_rect prov_list;
    fari_rect prov_note;
    float prov_row_h;
    float prov_content_h;
    fari_rect effort_group;
    fari_rect effort_segs[3];
    fari_rect sw_enabled;
    fari_rect sw_fallback;
    fari_rect sw_fallback_reset;
    fari_rect sw_hide;
    fari_rect btn_remove;
    bool has_providers;
    bool is_custom;
} fari_settings_entry_layout;

typedef struct fari_settings_add_layout {
    fari_rect backend_group;
    fari_rect backend_list;
    int32_t avail_backends[FARI_MAX_PREP_ITEMS];
    size_t avail_count;
    size_t backend_cols;
    float backend_row_h;
    fari_rect model_group;
    fari_rect model_list;
    fari_rect model_input;
    fari_rect model_input_inner;
    float model_row_h;
    size_t suggestion_count;
    bool is_cli;
    fari_rect effort_group;
    fari_rect effort_segs[3];
    fari_rect btn_save;
} fari_settings_add_layout;

/* Which parts of the voice settings are shown. */
typedef struct fari_speech_view {
    int32_t home;   /* active family of the chosen model */
    const char *route; /* the chosen model, whose own saved voice goes before its family's */
    int32_t family; /* active family shown under "Per model" */
    bool per_model;
    bool avoided;
} fari_speech_view;

/* How voices are chosen. Each part is empty when the snapshot does not report its setting. */
typedef struct fari_settings_voices_layout {
    fari_rect group;
    fari_voice_choice choice;
    fari_rect choice_segs[3];
    fari_rect choice_hint;
    int32_t home; /* index into the cast families, -1 when none is known */
    fari_rect home_voice_row;
    fari_rect accent_row;
    fari_rect accent_dec;
    fari_rect accent_val;
    fari_rect accent_inc;
    fari_rect gender_row;
    fari_rect gender_dec;
    fari_rect gender_val;
    fari_rect gender_inc;
    fari_rect match_note;
    fari_rect avoided_row;
    fari_rect avoided_rows[FARI_MAX_AVOIDED];
    fari_rect allow_btns[FARI_MAX_AVOIDED];
    size_t avoided_shown;
    fari_rect per_model_row;
    int32_t family; /* index into the cast families, -1 when none is known */
    size_t fam_count;
    fari_rect fam_segs[FARI_MAX_CAST_FAMILIES];
    fari_rect voice_row;
    fari_rect fam_accent_row;
    fari_rect fam_accent_dec;
    fari_rect fam_accent_val;
    fari_rect fam_accent_inc;
} fari_settings_voices_layout;

typedef struct fari_settings_speech_layout {
    fari_settings_voices_layout voices;
    fari_rect group_hdr;
    fari_rect then_try_lbl;
    fari_rect route_chip;
    fari_rect route_reset;
    fari_rect picker_panel;
    fari_rect picker_list;
    float fallback_scroll; /* where the view stands while the fallback list is open */
    int32_t cloud_routes[FARI_MAX_CATALOG_ITEMS];
    size_t cloud_count;
    float picker_row_h;
    float picker_content_h;
    fari_rect kokoro_row;
    fari_rect kokoro_reset;
    fari_rect expr_group;
    fari_rect expr_reset;
    fari_rect expr_segs[3];
    fari_rect expr_hint;
    fari_rect cast_row;
    bool has_sfx_key;
    fari_rect sfx_row;
    fari_rect sfx_reset;
    fari_rect render_group;
    fari_rect horizon_row;
    fari_rect horizon_dec;
    fari_rect horizon_val;
    fari_rect horizon_inc;
    fari_rect horizon_reset;
    fari_rect in_flight_row;
    fari_rect in_flight_dec;
    fari_rect in_flight_val;
    fari_rect in_flight_inc;
    fari_rect in_flight_reset;
    float content_h;
} fari_settings_speech_layout;

typedef struct fari_settings_cast_layout {
    int32_t active_families[FARI_MAX_CAST_FAMILIES];
    size_t active_family_count;
    int32_t selected_family_idx;
    int32_t selected_catalog_family;
    fari_rect fam_bar;
    fari_rect fam_segs[FARI_MAX_CAST_FAMILIES];
    fari_rect list;
    bool has_last_reading;
    fari_rect last_group;
    fari_rect last_panel;
    fari_rect last_rows[FARI_MAX_CAST_SPEAKERS];
    size_t last_count;
    fari_rect hint_rect;
    int32_t pinned_indices[FARI_MAX_CAST_PINS];
    size_t pinned_count;
    fari_rect pinned_group;
    fari_rect pinned_panel;
    fari_rect pinned_rows[FARI_MAX_CAST_PINS];
    float row_h;
    float content_h;
} fari_settings_cast_layout;

enum {
    FARI_VOICE_AUTO = -1, /* the "auto" row, shown while no filter is typed */
    FARI_VOICE_NONE = -2, /* no row */
};

/* Voices are named by their index in the family; rows exist only for voices that match its filter.
 * Lists hold thousands of voices: every lookup below is constant or logarithmic. */
typedef struct fari_settings_voice_layout {
    int32_t catalog_family;
    const struct fari_cast_family *family; /* borrowed from the catalog */
    size_t voice_count;
    size_t row_count;
    bool is_narrator_speaker;
    int32_t pinned_voice_idx;
    int32_t narrator_voice_idx;
    fari_rect group_hdr;
    fari_rect list;
    fari_rect hint_rect;
    fari_rect kbd_hint;
    float kbd_divider_y;
    float row_h;
    float content_h;
    float preview_w;
} fari_settings_voice_layout;

typedef struct fari_settings_privacy_layout {
    fari_rect zdr_row;
    fari_rect zdr_reset;
    fari_rect training_row;
    fari_rect training_reset;
    fari_rect cost_row;
    fari_rect cost_dec;
    fari_rect cost_val;
    fari_rect cost_inc;
    fari_rect cost_reset;
    fari_rect keys_group;
    fari_rect keys_cols;
    fari_rect keys_list;
    float keys_col_host_w;
    float keys_col_tier_x;
    float keys_col_tier_w;
    float keys_col_cando_x;
    float keys_col_cando_w;
    float keys_row_y[FARI_MAX_KEYS];
    float keys_row_h[FARI_MAX_KEYS];
    float keys_content_h;
    float chevron_w;
    size_t keys_count;
    fari_rect kbd_hint;
} fari_settings_privacy_layout;

typedef struct fari_settings_key_layout {
    fari_rect status_card;
    fari_rect btn_paste;
    bool show_tier;
    size_t tier_count;
    fari_rect tier_group;
    fari_rect tier_segs[2];
    fari_rect store_group;
    fari_rect store_tabs[2];
    bool show_rbw_tab;
    fari_rect store_list;
    float store_row_h;
    float store_content_h;
    fari_rect btn_unbind;
    bool can_unbind;
    bool configured;
    bool has_warning;
    fari_rect status_msg;
} fari_settings_key_layout;

typedef enum fari_clear_target {
    FARI_CLEAR_NONE = 0,
    FARI_CLEAR_AUDIO = 1,
    FARI_CLEAR_PREP = 2,
} fari_clear_target;

typedef enum fari_clear_action {
    FARI_CLEAR_ACT_NONE = 0,
    FARI_CLEAR_ACT_ARMED = 1,
    FARI_CLEAR_ACT_CONFIRM = 2,
} fari_clear_action;

enum {
    FARI_CLEAR_ARM_TIMEOUT_MS = 4000,
    FARI_PRUNE_DAYS_MIN = 1,
    FARI_PRUNE_DAYS_MAX = 365,
    FARI_PRUNE_DAYS_DEFAULT = 30,
};

typedef struct fari_clear_arm_state {
    fari_clear_target armed;
    uint64_t armed_at_ms;
} fari_clear_arm_state;

typedef struct fari_storage_info {
    bool valid;
    char root[256];
    char root_source[32];
    uint64_t library_bytes;
    uint64_t library_readings;
    uint64_t library_takes;
    uint64_t audio_cache_bytes;
    uint64_t audio_cache_entries;
    uint64_t audio_cache_max_bytes;
    uint64_t prep_cache_bytes;
    uint64_t prep_cache_entries;
    uint64_t prep_cache_max_bytes;
    uint64_t total_bytes;
    char keep[16];
    bool logs_keep;
    int32_t prune_audio_days;
} fari_storage_info;

typedef struct fari_settings_storage_layout {
    fari_rect keep_card;
    fari_rect keep_group;
    fari_rect keep_reset;
    fari_rect keep_segs[3];
    fari_rect keep_hint;
    fari_rect logs_row;
    fari_rect logs_reset;
    fari_rect space_group;
    fari_rect space_card;
    fari_rect bar_track;
    fari_rect row_lib;
    fari_rect row_audio;
    fari_rect row_prep;
    fari_rect btn_clear_audio;
    fari_rect btn_clear_prep;
    fari_rect space_error;
    fari_rect prune_row;
    fari_rect prune_toggle;
    fari_rect prune_dec;
    fari_rect prune_val;
    fari_rect prune_inc;
    fari_rect prune_reset;
    fari_rect kbd_hint;
    float content_h;
} fari_settings_storage_layout;

struct fari_route_catalog;

/* Everything hit testing needs about the visible overlay. */
typedef struct fari_hit_ctx {
    fari_ui_mode mode;
    const fari_skin *skin;
    float scale;
    float width;
    float height;
    bool has_audio;
    bool has_back;
    fari_job_state job_state;
    const char *job_error_class;
    bool job_cost_bypassable;
    bool picker_open;
    const fari_picker_layout *picker;
    const fari_picker_model *model;
    float picker_scroll;
    bool chip_widened;     /* the open dropdown's chip covers the entire chip row */
    size_t recent_count;
    bool recent_expanded;
    bool undo_visible;
    fari_steer_slot steer;
    const fari_accent_choices *accent_choices;
    float accent_scroll;
    const fari_reading_facts *facts;
    bool voice_acted; /* the voice being heard was kept or refused, so only undo is offered */
    bool footer_badge; /* the expanded player's footer ends in Forget or the ghost */
    bool forget_visible;
    bool scroll_offered;
    bool picture_shown;
    /* Settings view state */
    fari_settings_tab settings_tab;
    fari_settings_sub settings_sub;
    bool settings_show_hidden;
    bool settings_fallback_open;
    float settings_scroll;
    size_t output_rows;
    bool reader_button; /* the text reader can be changed */
    float settings_prov_scroll;
    int32_t settings_entry_idx;
    int32_t settings_add_backend;
    size_t settings_prov_count;
    fari_speech_view speech_view;
    int32_t settings_cast_family;
    const char *settings_cast_speaker;
    int32_t settings_key_idx;
    bool settings_key_show_rbw;
    fari_key_store_kind settings_key_store_tab;
    size_t settings_key_store_count;
    float settings_key_store_scroll;
    fari_clear_target settings_clear_armed;
    const struct fari_route_catalog *catalog;
} fari_hit_ctx;

typedef struct fari_route_item {
    bool is_setup;
    char id[96];
    char label[96];
    char route[96];
    char badge[32];
    char prep_backend[32];
    char name[64];
    char subtitle[96];
    char group[48];
    char group_note[48];
    char tier[16];
    bool zdr_blocked;
    int32_t first_audio_ms; /* median from telemetry, -1 when unmeasured */
    double price_per_1k;
    bool has_effective_price;
    double effective_usd_per_1k;
    bool has_is_local;
    bool is_local;
    char cost_basis[16];
} fari_route_item;

typedef struct fari_prep_model {
    char id[96];
    char name[64];
    char short_name[24];
    bool has_usd_per_1k;
    double usd_per_1k;
} fari_prep_model;

/* One curated preparation backend with its best model and the alternatives it offers. */
typedef struct fari_prep_item {
    char backend[32];
    char name[64];
    char short_name[24];
    char provider[32];
    char group[24];
    char badge[16];
    char reason[64];
    bool available;
    char model[96];
    bool has_usd_per_1k;
    double usd_per_1k;
    fari_prep_model models[FARI_MAX_PREP_MODELS];
    size_t model_count;
} fari_prep_item;

typedef enum fari_setting_origin {
    FARI_ORIGIN_DEFAULT = 0,
    FARI_ORIGIN_CONFIG,
    FARI_ORIGIN_SETTINGS,
    FARI_ORIGIN_ENV,
    FARI_ORIGIN_CLI,
} fari_setting_origin;

typedef struct fari_setting_bool {
    bool value;
    bool config_value;
    fari_setting_origin origin;
    bool present;
} fari_setting_bool;

typedef struct fari_setting_str {
    char value[160];
    char config_value[160];
    fari_setting_origin origin;
    bool present;
} fari_setting_str;

typedef struct fari_setting_double {
    double value;
    double config_value;
    fari_setting_origin origin;
    bool present;
} fari_setting_double;

typedef struct fari_setting_int {
    int32_t value;
    int32_t config_value;
    fari_setting_origin origin;
    bool present;
} fari_setting_int;

typedef struct fari_settings_snapshot {
    fari_setting_bool prep_enabled;
    fari_setting_str prep_entry;
    fari_setting_str prep_fallback_entry;
    fari_setting_str speech_fallback_route;
    fari_setting_bool speech_local_fallback;
    fari_setting_str speech_expression;
    fari_setting_bool speech_sound_effects;
    fari_setting_double speech_horizon_seconds;
    fari_setting_int speech_max_in_flight;
    fari_setting_bool routing_zdr;
    fari_setting_bool routing_training; /* true = "allow", false = "forbid" */
    fari_setting_double routing_max_cost_usd;
    fari_setting_str library_keep;
    fari_setting_bool logs_keep;
    fari_setting_int library_prune_audio_days;
    fari_setting_str region_then; /* "text" or "read" */
    fari_setting_str region_next; /* "add" or "replace" */
} fari_settings_snapshot;

typedef struct fari_prep_pin {
    bool active;
    char tag[64];
    double prompt_usd_per_mtok;
    double completion_usd_per_mtok;
    double discount;
    char set_at[24];
    char state[24];
} fari_prep_pin;

typedef struct fari_prep_entry {
    char id[160];
    char backend[32];
    char model[96];
    char effort[16];
    char label[80];
    char short_name[32];
    char provider[32];
    char group[24];
    char origin[16];
    char badge[24];
    char reason[64];
    char note[96];
    bool enabled;
    bool default_enabled;
    bool hidden;
    bool available;
    bool effort_supported;
    bool has_usd_per_1k;
    double usd_per_1k;
    fari_prep_pin pin;
} fari_prep_entry;

typedef struct fari_or_provider {
    char tag[64];
    char provider_name[64];
    bool zdr;
    double prompt_usd_per_mtok;
    double completion_usd_per_mtok;
    double discount;
    bool has_est_seconds;
    double estimated_seconds;
    bool has_tps;
    double throughput_tps;
    double estimated_cost_usd;
} fari_or_provider;

typedef struct fari_key_record {
    char host[96];
    char provider[32];
    char source[128];
    char source_kind[16];
    char fingerprint_short[16];
    char tier[24];
    char warning[192];
    bool configured;
    bool tier_applicable;
    char available_tiers[4][24];
    size_t available_tier_count;
    char capabilities[FARI_MAX_KEY_ITEMS][24];
    size_t capability_count;
    char missing_permissions[FARI_MAX_KEY_ITEMS][32];
    size_t missing_perm_count;
    char disabled_features[FARI_MAX_KEY_ITEMS][32];
    size_t disabled_feat_count;
    bool has_allowance;
    int64_t allowance_remaining;
    int64_t allowance_limit;
    int64_t allowance_count;
} fari_key_record;

typedef struct fari_cast_voice {
    char id[FARI_VOICE_ID_BYTES];
    char label[40];
    char description[64];
    char gender[24]; /* empty when the voice data does not say */
    char accent[40]; /* empty when the voice data does not say */
} fari_cast_voice;

typedef struct fari_cast_family {
    char id[32];
    char label[40];
    bool active;
    fari_cast_voice *voices; /* owned by the catalog, released by fari_catalog_deinit */
    size_t voice_count;
    /* Indices of the voices that match `filter`, ascending; meaningful while `filter` is not empty.
     * They live with the voices they index, so replaced voices never meet rows of the old ones. */
    uint32_t *matches;
    size_t match_count;
    char filter[FARI_PICKER_FILTER_BYTES];
    char summary[160];
} fari_cast_family;

typedef struct fari_cast_family_voice {
    char family[96]; /* a family, or one exact route */
    char voice[FARI_VOICE_ID_BYTES];
} fari_cast_family_voice;

typedef struct fari_cast_pin {
    char speaker[64];
    fari_cast_family_voice voices[FARI_MAX_CAST_FAMILIES];
    size_t voice_count;
} fari_cast_pin;

typedef struct fari_cast_speaker {
    char name[64];
    bool is_narrator;
    fari_cast_family_voice voices[FARI_MAX_CAST_FAMILIES];
    size_t voice_count;
    char pinned_families[FARI_MAX_CAST_FAMILIES][32];
    size_t pinned_count;
} fari_cast_speaker;

typedef struct fari_cast_snapshot {
    bool present;
    fari_cast_family families[FARI_MAX_CAST_FAMILIES];
    size_t family_count;
    fari_cast_pin pins[FARI_MAX_CAST_PINS];
    size_t pin_count;
    bool has_last_reading;
    char last_reading_run_id[64];
    fari_cast_speaker last_speakers[FARI_MAX_CAST_SPEAKERS];
    size_t last_speaker_count;
    char fallback_summary[160];
    char hint_clean[256];
    char hint_speakers[256];
    char hint_directed[256];
} fari_cast_snapshot;

/* Saved voice preferences. A family entry is unset when it is missing. */
typedef struct fari_voice_prefs {
    fari_setting_str accent;
    fari_setting_str gender;
    fari_setting_str variety;
    bool has_accents;
    bool accents_readonly;
    fari_cast_family_voice accents[FARI_MAX_VOICE_PREFS];
    size_t accent_count;
    bool has_voices;
    bool voices_readonly;
    fari_cast_family_voice voices[FARI_MAX_VOICE_PREFS];
    size_t voice_count;
    fari_cast_family_voice avoided[FARI_MAX_AVOIDED]; /* one entry per voice */
    size_t avoided_count;
} fari_voice_prefs;

typedef struct fari_route_catalog {
    fari_route_item items[FARI_MAX_CATALOG_ITEMS];
    size_t count;
    char default_route[96];
    char default_setup[96];
    char default_prep[32];
    char prep_on_backend[32];
    char prep_default_backend[32];
    char prep_default_model[96];
    char prep_entry[160];
    char prep_fallback_entry[160];
    char prep_error[320];
    fari_prep_item prep_items[FARI_MAX_PREP_ITEMS];
    size_t prep_count;
    fari_prep_entry prep_entries[FARI_MAX_PREP_ENTRIES];
    size_t prep_entry_count;
    fari_key_record keys[FARI_MAX_KEYS];
    size_t key_count;
    fari_settings_snapshot settings;
    fari_cast_snapshot cast;
    fari_voice_prefs voice_prefs;
    double retry_headroom;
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
    int32_t prune_audio_days_last;
    bool recent_expanded;
    bool keep_nothing;
    char preferred_sink[256];
    fari_output_state entries[FARI_MAX_SAVED_OUTPUTS];
    size_t count;
} fari_ui_state_store;

/* Mode helpers */
const char *fari_mode_name(fari_ui_mode mode);
const char *fari_settings_tab_name(fari_settings_tab tab);
bool fari_settings_tab_from_name(const char *name, fari_settings_tab *out);
const char *fari_setting_key_name(fari_setting_key_id key);
fari_setting_key_id fari_setting_key_from_name(const char *name);
const char *fari_job_state_name(fari_job_state state);
bool fari_mode_wants_keyboard(fari_ui_mode mode);
bool fari_mode_is_resizable(fari_ui_mode mode);

/* Taste bounds and strict viewport clamping */
fari_size_bounds fari_mode_bounds(fari_ui_mode mode, uint32_t output_w, uint32_t output_h);
fari_geom fari_clamp_geometry(fari_ui_mode mode, fari_geom geom, uint32_t output_w, uint32_t output_h);
fari_geom fari_default_geometry(fari_ui_mode mode, uint32_t output_w, uint32_t output_h);
fari_geom fari_morph_target_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w, uint32_t target_h,
                                     uint32_t output_w, uint32_t output_h);
/* Toggles between playback pill and expanded drawer keeping the top edge (title row) fixed.
 * Shifts up by the minimum needed when opening near the bottom edge, and restores on collapse. */
fari_geom fari_drawer_toggle_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w,
                                      uint32_t target_h, uint32_t output_w, uint32_t output_h, bool *in_out_shifted,
                                      int32_t *in_out_saved_top);
/* Resizes or morphs a window keeping the top edge fixed (grows downward, shrinks upward).
 * Shifts up by the minimum needed when growing near the bottom edge, preserving the original
 * saved top across consecutive grows, and restores it on shrink while shift remains active. */
fari_geom fari_top_anchored_geometry(fari_geom current, fari_ui_mode target_mode, uint32_t target_w,
                                     uint32_t target_h, uint32_t output_w, uint32_t output_h,
                                     bool *in_out_shifted, int32_t *in_out_saved_top);
/* Resizes the compose card keeping the top edge (header and Recent toggle row) fixed.
 * Shifts up by the minimum needed when growing near the bottom edge, and restores the saved
 * top edge on shrink while the user has not moved the card manually. */
fari_geom fari_compose_resize_geometry(fari_geom current, uint32_t target_w, uint32_t target_h, uint32_t output_w,
                                       uint32_t output_h, bool *in_out_shifted, int32_t *in_out_saved_top);

/* Smooth cubic ease-out morph interpolation with per-frame viewport clamping */
void fari_morph_start(fari_morph *m, fari_geom from, fari_geom to, uint64_t now_ms, bool reduced_motion);
fari_geom fari_morph_sample(fari_morph *m, fari_ui_mode mode, uint64_t now_ms, uint32_t output_w, uint32_t output_h);
/* Steps a cubic ease-out scalar UI control animation toward target. Returns true while active. */
bool fari_ui_anim_step(fari_ui_anim *anim, float target, uint64_t now_ms, uint32_t dur_ms, bool snap);

/* Layout calculation & hit testing; S is the appearance scale. */
bool fari_rect_contains(fari_rect r, float x, float y);
fari_compose_layout fari_layout_compose(const fari_skin *skin, float s, float width, float height, bool has_audio);
fari_compose_layout fari_layout_compose_recent(const fari_skin *skin, float s, float width, float height,
                                               bool has_audio, size_t recent_count, bool recent_expanded);
/* Computes compose layout during a Recent drawer expand/collapse morph. Interpolates the upper
 * controls smoothly between (from_h, from_expanded) and (to_h, to_expanded) at progress in [0, 1],
 * and anchors expanded Recent rows below the action row clipped to the live visible drawer height. */
fari_compose_layout fari_layout_compose_recent_morph(const fari_skin *skin, float s, float width, float height,
                                                     bool has_audio, size_t recent_count, float from_h,
                                                     bool from_expanded, float to_h, bool to_expanded,
                                                     float expanded_h, float progress, fari_rect *out_recent_clip,
                                                     bool *out_draw_expanded);
/* The same layouts with room for the open instruction line. */
fari_compose_layout fari_layout_compose_steer(const fari_skin *skin, float s, float width, float height,
                                              bool has_audio, size_t recent_count, bool recent_expanded,
                                              fari_steer_slot steer);
fari_compose_layout fari_layout_compose_steer_morph(const fari_skin *skin, float s, float width, float height,
                                                    bool has_audio, size_t recent_count, float from_h,
                                                    bool from_expanded, float to_h, bool to_expanded,
                                                    float expanded_h, float progress, fari_rect *out_recent_clip,
                                                    bool *out_draw_expanded, fari_steer_slot steer);
/* Adds what a capture brings to the text actions. The row grows to the left, so what stands there keeps its place. */
void fari_compose_add_capture(const fari_skin *skin, float s, bool scroll, bool picture, fari_compose_layout *L);
/* Full height of the instruction line at rest, with the gap below it. */
float fari_steer_height(const fari_skin *skin, float s, fari_steer_slot steer);
/* Places the offered accents side by side in STRIP, scrolled by SCROLL, and returns their whole width. */
float fari_layout_accent_strip(const fari_skin *skin, float s, fari_rect strip, const fari_accent_choices *choices,
                               float scroll, fari_rect out[FARI_MAX_ACCENTS + 3]);
void fari_picker_build(const fari_route_catalog *cat, const char *filter, const fari_skin *skin, float s,
                       fari_picker_model *out);
/* Places the picker beside a compose card of CARD_W x CARD_H, preferring the side with room for its content. */
/* Dropdown for the chip row ANCHOR: it hangs flush off the row, above or below by the output
 * room ROOM_* beyond the row's edges. Without an anchor it spans the card outside its edges. */
fari_picker_layout fari_layout_picker(const fari_skin *skin, float s, float card_w, float card_h, float content_h,
                                      float room_above, float room_below, fari_rect anchor);
/* Index of the prep item for BACKEND, or -1. */
int32_t fari_prep_find(const fari_route_catalog *cat, const char *backend);
/* Entry under list-relative y (scrolled), or -1. */
int32_t fari_picker_entry_at(const fari_picker_model *model, float list_y);
fari_playback_layout fari_layout_playback(const fari_skin *skin, float s, float width, float height);
/* BADGE reserves the footer's far end for Forget or the ghost. */
fari_nowplaying_layout fari_layout_nowplaying(const fari_skin *skin, float s, float width, float height, bool badge);
/* The same with strips above the text for a changed reading and for the voices of FACTS. */
fari_nowplaying_layout fari_layout_nowplaying_facts(const fari_skin *skin, float s, float width, float height,
                                                    bool badge, const fari_reading_facts *facts);
/* The same, with a Scroll control beside New when SCROLL is offered. */
fari_nowplaying_layout fari_layout_nowplaying_offer(const fari_skin *skin, float s, float width, float height,
                                                    bool badge, const fari_reading_facts *facts, bool scroll);

/* Adds a way to the reading's picture left of the pace, which with the seek row gives it its room. */
void fari_nowplaying_add_picture(fari_nowplaying_layout *L, float s);
/* Logical size of the widget for SKIN: wide for light bands, square for the others. */
void fari_widget_size(const fari_skin *skin, float s, float *w, float *h);
bool fari_job_error_shows_privacy(fari_job_state state, const char *error_class);
bool fari_job_error_is_cost_limit(fari_job_state state, const char *error_class);
bool fari_job_error_is_cost_bypassable(fari_job_state state, const char *error_class, bool has_cost_details,
                                       double required_ceiling_usd);
double fari_cost_bypass_ceiling(double required_ceiling_usd);
void fari_job_error_format_header(fari_job_state state, const char *error_class, bool lowercase, char *out,
                                  size_t cap);
void fari_job_error_format_body(fari_job_state state, const char *error_class, const fari_cost_refusal_info *cost,
                                const char *route_label, const char *fallback_msg, char *out, size_t cap);
uint32_t fari_job_error_height(const fari_skin *skin, float s, int wrapped_lines);
fari_job_layout fari_layout_job_status(const fari_skin *skin, float s, float width, float height, bool show_retry);
fari_job_layout fari_layout_job_status_for(const fari_skin *skin, float s, float width, float height,
                                           fari_job_state state);
fari_job_layout fari_layout_job_status_ex(const fari_skin *skin, float s, float width, float height,
                                          fari_job_state state, const char *error_class);
fari_job_layout fari_layout_job_status_full(const fari_skin *skin, float s, float width, float height,
                                            fari_job_state state, const char *error_class, bool cost_bypassable);
/* The loading card, with a Scroll control beside Back when SCROLL is offered. */
fari_job_layout fari_layout_job_offer(const fari_skin *skin, float s, float width, float height,
                                      fari_job_state state, bool scroll);

typedef struct fari_capture_dodge_result {
    bool overlaps;
    bool moved;
    bool hide_needed;
    fari_geom geom;
} fari_capture_dodge_result;

fari_capture_dodge_result fari_dodge_capture_region(fari_geom cur, int32_t out_x, int32_t out_y, uint32_t out_w,
                                                    uint32_t out_h, int32_t rx, int32_t ry, uint32_t rw, uint32_t rh,
                                                    int32_t pad);

/* A box in the coordinates that all outputs share. */
typedef struct fari_area {
    int32_t x;
    int32_t y;
    int32_t w;
    int32_t h;
} fari_area;

/* Finds room for a W x H button GAP outside REGION: below its right corner, above, right, then left. PLACE never
 * meets REGION or CARD and lies whole on one output, whose index is returned, or -1 without such a place. */
int32_t fari_place_beside_region(const fari_area *outputs, size_t count, fari_area region, fari_area card, int32_t w,
                                 int32_t h, int32_t gap, fari_area *place);
/* Logical size of the floating Scroll button. */
void fari_scroll_float_size(const fari_skin *skin, float s, float *w, float *h);
fari_customize_layout fari_layout_customize(const fari_skin *skin, float s, float width, float height, bool has_back);
typedef struct fari_sink_layout {
    fari_rect list;
    float row_h;
    float scroll;
    float max_scroll;
} fari_sink_layout;

fari_sink_layout fari_layout_sinks(fari_rect body, float scale, size_t count, float scroll);

/* What reads a capture and what follows it, above the list of playback outputs. */
typedef struct fari_capture_choice_layout {
    fari_rect group;
    fari_rect reset;
    fari_rect segs[2]; /* into the box, read at once */
    fari_rect next_title;
    fari_rect next_reset;
    fari_rect next_segs[2]; /* add to the text, replace it */
    bool next_applies;      /* captures go to the box */
    fari_rect reader_title;
    fari_rect reader_note;
    fari_rect reader_btn;
    fari_rect outputs; /* what is left for the outputs */
} fari_capture_choice_layout;

fari_capture_choice_layout fari_layout_capture_choice(const fari_skin *skin, float s, fari_rect body,
                                                      const struct fari_route_catalog *cat);
fari_settings_header_layout fari_layout_settings_header(const fari_skin *skin, float s, float width, float height,
                                                        fari_settings_tab active_tab, bool has_back, bool in_drill);
fari_settings_prep_layout fari_layout_settings_prep(const fari_skin *skin, float s, fari_rect body,
                                                    const fari_route_catalog *cat, bool show_hidden);
fari_settings_entry_layout fari_layout_settings_entry(const fari_skin *skin, float s, fari_rect body,
                                                      const fari_route_catalog *cat, int32_t entry_idx,
                                                      size_t prov_count);
fari_settings_add_layout fari_layout_settings_add(const fari_skin *skin, float s, fari_rect body,
                                                  const fari_route_catalog *cat, int32_t selected_backend);
fari_settings_speech_layout fari_layout_settings_speech(const fari_skin *skin, float s, fari_rect body,
                                                        const fari_route_catalog *cat);
/* The same showing the parts VIEW asks for. */
fari_settings_speech_layout fari_layout_settings_speech_view(const fari_skin *skin, float s, fari_rect body,
                                                             const fari_route_catalog *cat, fari_speech_view view);
fari_settings_cast_layout fari_layout_settings_cast(const fari_skin *skin, float s, fari_rect body,
                                                    const fari_route_catalog *cat, int32_t active_fam_idx);
fari_settings_voice_layout fari_layout_settings_voice(const fari_skin *skin, float s, fari_rect body,
                                                      const fari_route_catalog *cat, int32_t active_fam_idx,
                                                      const char *speaker_name);
/* Voice index shown in `row`, FARI_VOICE_AUTO for the auto row, FARI_VOICE_NONE past the end. */
int32_t fari_settings_voice_at_row(const fari_settings_voice_layout *L, size_t row);
/* Row showing `voice` (an index or FARI_VOICE_AUTO), or -1 when the filter hides it. */
int32_t fari_settings_voice_row(const fari_settings_voice_layout *L, int32_t voice);
bool fari_settings_voice_pickable(const fari_settings_voice_layout *L, int32_t voice);
/* `voice` when it has a pickable row, otherwise the first pickable one. */
int32_t fari_settings_voice_resolve(const fari_settings_voice_layout *L, int32_t voice);
/* Moves `delta` pickable rows from `voice`; a single step wraps, a longer one stops at the ends. */
int32_t fari_settings_voice_step(const fari_settings_voice_layout *L, int32_t voice, int delta);
float fari_settings_voice_clamp_scroll(const fari_settings_voice_layout *L, float scroll);
/* The smallest change of `scroll` that shows the whole row of `voice`. */
float fari_settings_voice_reveal(const fari_settings_voice_layout *L, int32_t voice, float scroll);
fari_rect fari_settings_voice_preview_rect(const fari_settings_voice_layout *L, const fari_skin *skin, float s,
                                           size_t voice_idx, float scroll);
fari_settings_privacy_layout fari_layout_settings_privacy(const fari_skin *skin, float s, fari_rect body,
                                                          const fari_route_catalog *cat);
fari_settings_key_layout fari_layout_settings_key(const fari_skin *skin, float s, fari_rect body,
                                                  const fari_key_record *key, bool show_rbw_tab,
                                                  size_t store_entry_count);
fari_settings_storage_layout fari_layout_settings_storage(const fari_skin *skin, float s, fari_rect body,
                                                          const fari_route_catalog *cat, fari_clear_target armed);
/* Preferred playback pill size for SKIN at scale S. */
void fari_playback_size(const fari_skin *skin, float s, uint32_t *w, uint32_t *h);
/* Target compose card height from editor content height (logical px), clamped to [2, 7] lines plus
 * chrome, never shrinking below manual_floor_h when > 0. */
uint32_t fari_compose_auto_height(const fari_skin *skin, float s, float content_h_logical, float line_h_logical,
                                  uint32_t manual_floor_h, uint32_t output_h);
uint32_t fari_compose_auto_height_recent(const fari_skin *skin, float s, float content_h_logical,
                                         float line_h_logical, uint32_t manual_floor_h, uint32_t output_h,
                                         size_t recent_count, bool recent_expanded);
uint32_t fari_compose_auto_height_steer(const fari_skin *skin, float s, float content_h_logical, float line_h_logical,
                                        uint32_t manual_floor_h, uint32_t output_h, size_t recent_count,
                                        bool recent_expanded, fari_steer_slot steer);
/* Steps inline compose text-action hint opacity (130 ms fade-in, 150 ms fade-out). Returns true while animating. */
bool fari_text_hint_step(float *alpha, uint64_t *last_ms, char *text_buf, size_t text_cap,
                         const char *target_text, uint64_t now_ms, bool snap);
/* Counts UTF-8 Unicode codepoints in [S, S + BYTE_LEN), matching Python len(str). */
size_t fari_utf8_char_count(const char *s, size_t byte_len);
/* Formats the live compose cost estimate for the selected route and prep settings. */
bool fari_compose_cost_estimate(const fari_route_catalog *cat, size_t selected_idx, bool prep_enabled,
                                const char *prep_backend, const char *prep_model, size_t text_chars,
                                bool lowercase, char *out, size_t cap, bool *out_over_limit);
/* Recent readings helpers: JSON parsing, duration and meta formatting, and keyboard focus movement. */
bool fari_recent_parse_json(const char *json, fari_recent_list *out, char *err_buf, size_t err_cap);
void fari_recent_format_duration(bool has_duration, double audio_seconds, char *out, size_t cap);
void fari_recent_format_meta(const fari_recent_reading *item, int64_t now_epoch, char *out, size_t cap);
int32_t fari_recent_focus_move(int32_t current_focus, size_t shown_count, int dir);
/* Pointer travel past the click-vs-drag threshold (4 logical px). */
bool fari_drag_exceeds_threshold(double x0, double y0, double x1, double y1);
/* Wheel detent size (15 degrees per click in Wayland/libinput) when axis_discrete == 0. */
#define FARI_WHEEL_DETENT_VALUE 15.0
/* Backward wheel notch snaps to current sentence start when further than this past start. */
#define FARI_WHEEL_BACK_SNAP_S 0.35

/* Wheel step delta (+ forward/faster, - backward/slower) from Wayland axis sign (+ = down). */
int fari_player_wheel_steps(fari_ui_mode mode, bool over_speed, bool over_body, double axis_value,
                            int32_t axis_discrete);
/* Accumulates sub-detent continuous axis deltas when axis_discrete == 0 so hi-res wheels emit whole steps. */
int fari_player_wheel_accum_steps(double *accum, fari_ui_mode mode, bool over_speed, bool over_body, double axis_value,
                                  int32_t axis_discrete);

/* Trash target at the right end of the recent-reading row ROW, where the reading's length stands. */
fari_rect fari_recent_delete_rect(fari_rect row, float s);

fari_hit_result fari_hit_test(const fari_hit_ctx *ctx, float px, float py);
fari_cursor_hint fari_cursor_for_hit(fari_hit_kind kind, bool dragging);
float fari_slider_value_from_x(fari_rect track, float px, float min_val, float max_val);
double fari_speed_clamp(double speed);
double fari_speed_snap(double speed);
double fari_speed_step(double speed, int delta_tenths);
/* Next preset in the 1.0, 1.25, 1.5, 2.0, 0.75 speed cycle. */
double fari_speed_cycle(double speed);
void fari_format_speed(double speed, char *out, size_t cap);

/* Sentence alignment against per-20 ms audio peak envelopes */
typedef struct fari_sentence_timing {
    size_t off;
    size_t len;
    double start_s;
    double end_s;
} fari_sentence_timing;

typedef struct fari_sentence_chunk_view {
    const fari_sentence_timing *sentences;
    size_t count;
    double start_s;
} fari_sentence_chunk_view;

typedef struct fari_highlight_step_result {
    bool found;
    double target_s;
    size_t chunk_idx;
    size_t sentence_idx;
} fari_highlight_step_result;

typedef struct fari_spoken_scroll_metrics {
    float line_h;
    float scroll_draw;
    float base_y_px;
    float lh_px;
    float scroll_px;
    float mark_off_y;
    float mark_h;
} fari_spoken_scroll_metrics;

size_t fari_split_sentences(const char *passage, size_t len, fari_sentence_timing *out, size_t max_out);
size_t fari_align_passage_sentences(const char *passage, size_t len, double start_seconds, double span_seconds,
                                    const float *peaks, size_t peak_count, double bin_seconds,
                                    fari_sentence_timing *out, size_t max_out, bool *out_used_gaps);
size_t fari_sentence_index_at(const fari_sentence_timing *sentences, size_t count, double playhead_seconds);
/* Steps across aligned (or stored) sentence spans by whole wheel notches, crossing chunk boundaries. */
fari_highlight_step_result fari_step_sentence_target(const fari_sentence_chunk_view *chunks, size_t chunk_count,
                                                     bool has_anchor, size_t anchor_chunk, size_t anchor_sentence,
                                                     double base_seconds, int steps, bool burst_active,
                                                     double backward_snap_s, double max_seconds);
/* Device-pixel-snapped metrics for scrolling spoken lines so line pitch and highlight marks stay rigid. */
fari_spoken_scroll_metrics fari_spoken_scroll_metrics_for(float body_y, float oy, float raw_lh, float scroll,
                                                          float scale_y);
float fari_spoken_line_y(const fari_spoken_scroll_metrics *metrics, size_t line_idx, float oy, float scale_y);

/* Cross-monitor drag transfer using outputs' logical desktop layout */
typedef struct fari_output_rect {
    char name[64];
    int32_t x;
    int32_t y;
    uint32_t w;
    uint32_t h;
} fari_output_rect;

typedef struct fari_drag_transfer {
    bool switched;
    size_t target_index;
    fari_geom new_geom;
} fari_drag_transfer;

fari_drag_transfer fari_drag_check_output_transfer(const fari_output_rect *outputs, size_t count, size_t cur_idx,
                                                   fari_ui_mode mode, fari_geom geom, int32_t dx, int32_t dy,
                                                   double ptr_card_x, double ptr_card_y);

/* Status channel NDJSON line parser */
bool fari_status_parse_line(const char *line, fari_status_event *out);

/* The archived picture a capture record names, which may be relative to the record's own directory DIR. */
bool fari_capture_record_picture(const char *json, const char *dir, char *out, size_t cap);

/* Run notices: formatting against the catalog and 6-second active banner state */
const char *fari_catalog_route_display_name(const fari_route_catalog *cat, const char *route_id);
bool fari_notice_format(const fari_route_catalog *cat, const fari_status_event *ev, char *out, size_t cap);
bool fari_notice_format_short(const fari_route_catalog *cat, const fari_status_event *ev, char *out, size_t cap);
void fari_notice_set(fari_run_notice *notice, const char *text, uint64_t now_ms);
void fari_notice_set_forms(fari_run_notice *notice, const char *text, const char *short_text, uint64_t now_ms);
void fari_notice_clear(fari_run_notice *notice);
bool fari_notice_is_active(const fari_run_notice *notice, uint64_t now_ms);
const char *fari_notice_active_text(const fari_run_notice *notice, uint64_t now_ms);
const char *fari_notice_active_short_text(const fari_run_notice *notice, uint64_t now_ms);
const char *fari_notice_latest_text(const fari_run_notice *notice);

/* Catalog snapshot parsing (supports fari settings snapshot JSON and fari models --json) */
void fari_catalog_fill_display(fari_route_item *item);
void fari_catalog_init_fallback(fari_route_catalog *cat);
/* Writes a fresh catalog over `out` without releasing what it held. The result owns heap memory:
 * hand it over by assignment, never keep two copies, and release it with fari_catalog_deinit. */
bool fari_catalog_parse_json(const char *json, fari_route_catalog *out);
void fari_catalog_deinit(fari_route_catalog *cat);
bool fari_catalog_load_file(const char *path, fari_route_catalog *out);
size_t fari_catalog_find_selection(const fari_route_catalog *cat, const char *route, const char *setup);
void fari_catalog_format_price(const fari_route_item *item, char *out, size_t cap);

/* Settings snapshot, prep entries, and OpenRouter provider list helpers */
void fari_settings_init_defaults(fari_settings_snapshot *out);
bool fari_setting_origin_readonly(fari_setting_origin origin);
bool fari_setting_bool_can_reset(const fari_setting_bool *s);
bool fari_setting_str_can_reset(const fari_setting_str *s);
bool fari_setting_double_can_reset(const fari_setting_double *s);
bool fari_setting_int_can_reset(const fari_setting_int *s);
double fari_cost_step(double current, int dir);
double fari_horizon_step(double current, int dir);
int32_t fari_in_flight_step(int32_t current, int dir);
void fari_format_horizon(double seconds, char *out, size_t cap);
/* Storage tab helpers: keep levels, byte formatting, bar math, clear arm state machine, prune stepper. */
int32_t fari_keep_level_index(const char *val);
const char *fari_keep_level_value(int32_t idx);
const char *fari_keep_level_hint(int32_t idx);
int32_t fari_prune_days_clamp(int32_t days);
int32_t fari_prune_days_step(int32_t current, int dir);
void fari_format_bytes(uint64_t bytes, char *out, size_t cap);
void fari_storage_bar_shares(uint64_t library_bytes, uint64_t audio_bytes, uint64_t prep_bytes, float track_w,
                             float min_share_px, float out_widths[3]);
bool fari_storage_parse_json(const char *json, fari_storage_info *out, char *err_buf, size_t err_cap);
fari_clear_action fari_clear_arm_press(fari_clear_arm_state *st, fari_clear_target target, uint64_t now_ms);
bool fari_clear_arm_tick(fari_clear_arm_state *st, uint64_t now_ms);
bool fari_clear_arm_disarm(fari_clear_arm_state *st);
bool fari_clear_arm_is_armed(const fari_clear_arm_state *st, fari_clear_target target, uint64_t now_ms);
int32_t fari_prep_entry_find(const fari_route_catalog *cat, const char *entry_id);
bool fari_providers_parse_json(const char *json, fari_or_provider *out, size_t cap, size_t *out_count);
bool fari_key_has_capability(const fari_key_record *key, const char *cap);
bool fari_key_tier_applicable(const fari_key_record *key);
const fari_key_record *fari_catalog_find_key_with_capability(const fari_route_catalog *cat, const char *cap);
bool fari_key_may_train(const fari_key_record *key);
void fari_key_format_can_do(const fari_route_catalog *cat, const fari_key_record *key, char *out, size_t cap);
void fari_key_format_allowance(const fari_key_record *key, char *out, size_t cap);
void fari_key_format_note(const fari_key_record *key, bool lowercase, char *out, size_t cap);
const char *fari_key_provider_display_name(const fari_key_record *key);
void fari_key_format_provenance(const fari_key_record *key, bool lowercase, char *out, size_t cap);
bool fari_key_can_unbind(const fari_key_record *key);
bool fari_key_browse_parse_json(const char *json, char *status_out, size_t status_cap,
                                fari_key_browse_entry *entries, size_t cap, size_t *out_count,
                                char *err_out, size_t err_cap);

/* The speaker name under which the voice picker edits a family's default voice (`speech.voices.<family>`)
 * instead of a character's pin. */
#define FARI_DEFAULT_VOICE_SPEAKER "Default voice"
/* Saved entry for FAMILY, or NULL when unset. */
const char *fari_voice_pref_find(const fari_cast_family_voice *entries, size_t count, const char *family);
/* What CHOICE does, in a few plain words. */
const char *fari_voice_choice_hint(fari_voice_choice choice);
/* The voice saved for ROUTE itself, else for its FAMILY, or NULL. Either may be NULL. */
const char *fari_saved_voice(const fari_voice_prefs *prefs, const char *route, const char *family);
/* What happens on ROUTE: a saved voice always wins over drawing one. */
fari_voice_choice fari_voice_choice_for(const fari_voice_prefs *prefs, const char *route, const char *family);
bool fari_voice_avoided(const fari_voice_prefs *prefs, const char *family, const char *voice);
void fari_voice_avoid_put(fari_voice_prefs *prefs, const char *family, const char *voice, bool avoid);
/* Voices FAM can draw with ACCENT and GENDER, either of them empty for no preference. ACCENTS tells which
 * accents are spoken on request by any voice. False when the voice data cannot answer. */
bool fari_voice_match_count(const fari_cast_family *fam, const fari_accent_list *accents, const fari_voice_prefs *prefs,
                            const char *accent, const char *gender, size_t *out);
/* Stores VALUE for FAMILY, or removes the entry when VALUE is NULL. */
void fari_voice_pref_put(fari_cast_family_voice *entries, size_t *count, const char *family, const char *value);

/* Cast settings helpers */
bool fari_cast_pin_key(const char *speaker, const char *family, char *out, size_t cap);
int32_t fari_cast_expression_index(const char *val);
const char *fari_cast_expression_hint(const fari_route_catalog *cat, const char *val);
const fari_cast_family *fari_cast_first_active_family(const fari_route_catalog *cat);
const char *fari_cast_summary_line(const fari_route_catalog *cat);
size_t fari_cast_active_family_count(const fari_route_catalog *cat);
const fari_cast_family *fari_cast_active_family(const fari_route_catalog *cat, int32_t active_idx);
int32_t fari_cast_find_active_family(const fari_route_catalog *cat, const char *query);
const char *fari_cast_pin_find(const fari_route_catalog *cat, const char *speaker, const char *family);
const char *fari_cast_speaker_voice_id(const fari_route_catalog *cat, const fari_cast_speaker *sp, const char *family);
const char *fari_cast_voice_label(const fari_cast_family *fam, const char *voice_id);
/* Index of the voice with this id, or else with this label, or -1. */
int32_t fari_cast_voice_find(const fari_cast_family *fam, const char *name);
/* Keeps only the voices that match `filter`; an empty one shows all. */
void fari_cast_family_set_filter(fari_cast_family *fam, const char *filter);
/* True when every word of `filter` starts a word of the voice's name, id, gender, accent or description. */
bool fari_cast_voice_matches(const fari_cast_voice *v, const char *filter);
/* One line for a voice row: accent, gender, then the description when it says more. */
void fari_cast_voice_detail(const fari_cast_voice *v, char *out, size_t cap);

/* Growing argument vector for launching the CLI. Every value is copied whole. When memory runs out
 * the vector is marked failed and fari_args_argv returns NULL, so nothing starts with arguments missing. */
typedef struct fari_args {
    char **items;
    size_t count;
    size_t cap;
    bool failed;
} fari_args;

void fari_args_add(fari_args *a, const char *value);
/* Appends `name value`; nothing when `value` is NULL or empty. */
void fari_args_option(fari_args *a, const char *name, const char *value);
char *const *fari_args_argv(const fari_args *a);
void fari_args_free(fari_args *a);
bool fari_cast_speaker_is_narrator(const fari_route_catalog *cat, const char *speaker);
const char *fari_cast_narrator_voice_id(const fari_route_catalog *cat, const char *family);
bool fari_cast_is_narrator_voice_for_speaker(const fari_route_catalog *cat, const char *family, const char *speaker,
                                             const char *voice_id);
bool fari_cast_speaker_is_pinned(const fari_route_catalog *cat, const char *speaker, const char *family);

/* Per-output UI state and overlay choices ($XDG_STATE_HOME/fari/ui-state.json) */
void fari_ui_state_load(fari_ui_state_store *store);
bool fari_ui_state_save(const fari_ui_state_store *store);
bool fari_ui_state_reset(fari_ui_state_store *store);
const fari_output_state *fari_ui_state_find(const fari_ui_state_store *store, const char *output_name);
void fari_ui_state_upsert(fari_ui_state_store *store, const fari_output_state *entry);

#endif
