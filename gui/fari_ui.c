#define _GNU_SOURCE

#include "capture_box.h"
#include "forget.h"
#include "light.h"
#include "pcm_stream.h"
#include "ui_layout.h"
#include "widgets.h"

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <malloc.h>
#include <math.h>
#include <mpv/client.h>
#include <mpv/stream_cb.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <umber-shell/controls.h>
#include <umber-shell/host.h>
#include <umber-shell/layer.h>
#include <umber-shell/media.h>
#include <umber-shell/plat.h>
#include <umber.h>
#include <umber/cpu.h>
#include <unistd.h>

#if !defined(MPV_CLIENT_API_VERSION) || MPV_CLIENT_API_VERSION < MPV_MAKE_VERSION(2, 0)
#error "libmpv >= 2.0 (stream_cb.h) is required to build fari-ui"
#endif

enum {
    MAX_WAVE_BINS = 96,
    MAX_DRAW_CMDS = 2048,
    MAX_DRAW_CLIPS = 48,
    MAX_DRAW_LENSES = 8,
    MAX_DRAW_MATERIALS = 8,
    MAX_DRAW_PLACEMENTS = 8,
    TEXT_ARENA_BYTES = 16384,
    SPOKEN_MAX_CHUNKS = 512,
    SPOKEN_MAX_BYTES = 1U << 20,
    WIDGET_SLOT_A = 1U,
    WIDGET_SLOT_B = 2U,
    BACKDROP_SLOT = 3U,
    BTN_LEFT = 272U,
};

typedef enum fari_morph_kind {
    FARI_MORPH_NONE = 0,
    FARI_MORPH_RECENT_TOGGLE,
    FARI_MORPH_MODE_SWITCH,
    FARI_MORPH_PILL_RESIZE,
} fari_morph_kind;

typedef enum pointer_action {
    ACTION_NONE = 0,
    ACTION_PENDING_CLICK_OR_DRAG,
    ACTION_DRAG_SURFACE,
    ACTION_RESIZE_RIGHT,
    ACTION_RESIZE_BOTTOM,
    ACTION_RESIZE_CORNER,
    ACTION_TEXT_SELECT,
    ACTION_STEER_SELECT,
    ACTION_SCRUB_WAVEFORM,
    ACTION_SLIDER_OPACITY,
    ACTION_SLIDER_SCALE,
    ACTION_SLIDER_RADIUS,
} pointer_action;

typedef struct stream_cookie {
    pcm_stream *stream;
    uint64_t pos;
} stream_cookie;

static int64_t cb_size(void *cookie) {
    (void)cookie;
    /* Growing stream length is owned by the player, not mpv. */
    return MPV_ERROR_UNSUPPORTED;
}

static int64_t cb_read(void *cookie, char *buf, uint64_t nbytes) {
    stream_cookie *c = cookie;
    int64_t got = pcm_stream_read(c->stream, c->pos, (uint8_t *)buf, (size_t)nbytes);
    if (got > 0) {
        c->pos += (uint64_t)got;
        return got;
    }
    return (got == 0) ? 0 : -1;
}

static int64_t cb_seek(void *cookie, int64_t offset) {
    stream_cookie *c = cookie;
    int64_t rc = pcm_stream_seek(c->stream, offset);
    if (rc < 0) {
        return MPV_ERROR_GENERIC;
    }
    c->pos = (uint64_t)rc;
    return rc;
}

static void cb_cancel(void *cookie) {
    stream_cookie *c = cookie;
    pcm_stream_cancel(c->stream);
}

static void cb_close(void *cookie) {
    free(cookie);
}

static int cb_open(void *user_data, char *uri, mpv_stream_cb_info *info) {
    (void)uri;
    stream_cookie *c = calloc(1, sizeof *c);
    if (c == NULL) {
        return MPV_ERROR_NOMEM;
    }
    c->stream = user_data;
    c->pos = 0U;
    info->cookie = c;
    info->size_fn = cb_size;
    info->read_fn = cb_read;
    info->seek_fn = cb_seek;
    info->cancel_fn = cb_cancel;
    info->close_fn = cb_close;
    return 0;
}

typedef struct draw_ctx {
    umber_command cmds[MAX_DRAW_CMDS];
    uint32_t count;
    int32_t clips[MAX_DRAW_CLIPS * 4];
    uint32_t clip_count;
    umber_lens lenses[MAX_DRAW_LENSES];
    uint32_t lens_count;
    umber_material materials[MAX_DRAW_MATERIALS];
    uint32_t material_count;
    umber_material_placement placements[MAX_DRAW_PLACEMENTS];
    uint32_t placement_count;
    umber_studio studio;
    bool has_studio;
    char text_arena[TEXT_ARENA_BYTES];
    size_t text_used;
    float scale_x;
    float scale_y;
    float text_scale;
    float ox; /* card origin inside the surface, logical pixels */
    float oy;
    bool has_frame_clip;
    fari_rect frame_clip;
    fari_rect card; /* outline of the surface being drawn, logical pixels */
    float card_radius;
    umber *g;
} draw_ctx;

typedef struct pump_args {
    pcm_stream *stream;
    int fd;
    bool close_fd;
} pump_args;

typedef struct supervised_job {
    pid_t pid;
    int status_fd;
    int pcm_fd;
    int stderr_fd;
    int capture_ack_fd;
    fari_job_state state;
    char stage[64];
    char route_label[96];
    char error_class[64];
    char error_msg[256];
    fari_cost_refusal_info cost_refusal;
    uint64_t started_ms;
    char status_buf[32768];
    size_t status_buf_len;
    char stderr_buf[1024];
    size_t stderr_buf_len;
    bool got_terminal_event;
    bool got_first_audio;
    bool audio_started;
} supervised_job;

typedef struct mpv_api {
    void *handle;
    mpv_handle *(*create)(void);
    int (*initialize)(mpv_handle *);
    void (*terminate_destroy)(mpv_handle *);
    int (*set_option_string)(mpv_handle *, const char *, const char *);
    int (*set_property)(mpv_handle *, const char *, mpv_format, void *);
    int (*get_property)(mpv_handle *, const char *, mpv_format, void *);
    void (*free_node_contents)(mpv_node *);
    int (*command)(mpv_handle *, const char **);
    mpv_event *(*wait_event)(mpv_handle *, double);
    int (*stream_cb_add_ro)(mpv_handle *, const char *, void *, mpv_stream_cb_open_ro_fn);
    void (*set_wakeup_callback)(mpv_handle *, void (*cb)(void *d), void *d);
    int (*observe_property)(mpv_handle *, uint64_t, const char *, mpv_format);
} mpv_api;

enum { MAX_SINKS = 64 };

typedef struct sink_item {
    char id[256];
    char label[256];
} sink_item;

typedef struct sink_list {
    sink_item items[MAX_SINKS];
    size_t count;
} sink_list;

typedef struct sink_picker {
    mpv_api api;
    mpv_handle *player;
    int wake[2];
    bool active;
    bool save_failed;
    sink_list list;
} sink_picker;

typedef struct catalog_refresh {
    pid_t pid;
    int fd;
    char *buf;
    size_t len;
    size_t cap;
    bool started_once;
} catalog_refresh;

typedef enum settings_write_op {
    SETTINGS_OP_SET = 0,
    SETTINGS_OP_UNSET,
    SETTINGS_OP_PIN,
    SETTINGS_OP_UNPIN,
    SETTINGS_OP_VOICE_KEEP, /* key is the voice, value a route of its family */
    SETTINGS_OP_VOICE_AVOID,
    SETTINGS_OP_VOICE_ALLOW,
} settings_write_op;

typedef struct settings_write_item {
    settings_write_op op;
    char key[256];
    char value[160];
} settings_write_item;

typedef struct settings_writer {
    pid_t pid;
    int stderr_fd;
    char stderr_buf[512];
    size_t stderr_len;
    settings_write_item active;
    settings_write_item queue[16];
    size_t count;
    bool need_refresh;
} settings_writer;

typedef struct voice_preview_proc {
    pid_t pid;
    int stderr_fd;
    char stderr_buf[256];
    size_t stderr_len;
    char voice_id[FARI_VOICE_ID_BYTES];
} voice_preview_proc;

typedef enum providers_state {
    PROVIDERS_IDLE = 0,
    PROVIDERS_LOADING,
    PROVIDERS_READY,
    PROVIDERS_ERROR,
} providers_state;

typedef struct provider_fetch {
    pid_t pid;
    int stdout_fd;
    int stderr_fd;
    char model[96];
    char *buf;
    size_t len;
    size_t cap;
    char err_buf[256];
    size_t err_len;
    providers_state state;
    fari_or_provider items[FARI_MAX_OPENROUTER_PROVIDERS];
    size_t count;
} provider_fetch;

enum {
    FARI_MAX_KEY_BROWSE_ENTRIES = 128,
};

typedef struct key_browse_fetch {
    pid_t pid;
    int stdout_fd;
    int stderr_fd;
    char *buf;
    size_t len;
    size_t cap;
    char err_buf[256];
    size_t err_len;
    fari_key_browse_state state;
    fari_key_browse_entry entries[FARI_MAX_KEY_BROWSE_ENTRIES];
    size_t count;
} key_browse_fetch;

typedef struct key_action_job {
    pid_t pid;
    int stdin_fd;
    int stdout_fd;
    int stderr_fd;
    char *stdin_buf;
    size_t stdin_len;
    size_t stdin_off;
    char *buf;
    size_t len;
    size_t cap;
    char err_buf[256];
    size_t err_len;
    char ok_msg[96];
    char provider[32];
} key_action_job;

typedef enum storage_state {
    STORAGE_IDLE = 0,
    STORAGE_LOADING,
    STORAGE_READY,
    STORAGE_ERROR,
} storage_state;

typedef struct storage_fetch {
    pid_t pid;
    int stdout_fd;
    int stderr_fd;
    char *buf;
    size_t len;
    size_t cap;
    char err_buf[256];
    size_t err_len;
    storage_state state;
    bool has_data;
    fari_storage_info info;
} storage_fetch;

typedef enum recent_fetch_state {
    RECENT_IDLE = 0,
    RECENT_LOADING,
    RECENT_READY,
    RECENT_ERROR,
} recent_fetch_state;

typedef struct recent_fetch {
    pid_t pid;
    int stdout_fd;
    int stderr_fd;
    char *buf;
    size_t len;
    size_t cap;
    char err_buf[256];
    size_t err_len;
    recent_fetch_state state;
} recent_fetch;

typedef enum job_launch_kind {
    JOB_LAUNCH_SPEAK = 0,
    JOB_LAUNCH_REPLAY,
    JOB_LAUNCH_SCRIPT_RENDER,
    JOB_LAUNCH_REGION_READ,
    JOB_LAUNCH_REGION_SINGLE,
    JOB_LAUNCH_REGION_SCROLL,
} job_launch_kind;

typedef struct cache_clear_job {
    pid_t pid;
    int stdout_fd;
    int stderr_fd;
    fari_clear_target target;
    char out_buf[512];
    size_t out_len;
    char err_buf[256];
    size_t err_len;
} cache_clear_job;

typedef struct open_trace {
    const char *log_path;
    bool pending;
    bool is_wake;
    uint64_t start_ns;
    uint64_t catalog_ns;
    uint64_t vulkan_ns;
    uint64_t fonts_ns;
    uint64_t portal_ns;
    uint64_t surface_ns;
} open_trace;

typedef struct cached_font_list {
    umber_face faces[UMBER_MAX_FACES];
    char paths[UMBER_MAX_FACES][512];
    size_t count;
    bool loaded;
} cached_font_list;

/* System faces plus the active skin's vendored faces, in the order the CPU target opens them. */
typedef struct skin_face_set {
    umber_face faces[UMBER_MAX_FACES];
    char paths[FARI_SKIN_MAX_FACES][512];
    size_t count;
    int skin; /* fari_skin_id the set was built for, -1 when empty */
} skin_face_set;

typedef struct skin_trace {
    bool pending;
    uint64_t request_ns;
    char from[16];
    char to[16];
} skin_trace;

/* A passage of the spoken text and the stream time its audio starts at. */
typedef struct spoken_chunk {
    size_t off;
    size_t len;
    double start;
    double aligned_end;
    bool aligned_final;
    bool timings_stored; /* True when durable stored sentence timings replace live envelope alignment. */
    size_t aligned_bins;
    size_t sentence_count;
    fari_sentence_timing *sentences;
} spoken_chunk;

typedef enum heard_state {
    HEARD_OPEN = 0,
    HEARD_KEPT,
    HEARD_AVOIDED,
    HEARD_FAILED,
} heard_state;

/* A decision about a voice while it reads, with what undoing it needs. */
typedef struct heard_voice {
    char voice[64];
    char family[32];
    char route[96];
    heard_state state;
    /* What keeping it replaced: the voices saved for the family and for the exact route, empty when unset. */
    char own[FARI_VOICE_ID_BYTES];
    char route_own[FARI_VOICE_ID_BYTES];
    bool was_avoided;
} heard_voice;

/* Text the speak job reports as it synthesizes (post-prep when prep ran), plus its wrapped layout. */
typedef struct spoken_text {
    char *buf;
    size_t len;
    size_t cap;
    spoken_chunk chunks[SPOKEN_MAX_CHUNKS];
    size_t count;
    char title[128];
    size_t *lines; /* wrapped line start offsets into buf */
    size_t line_count;
    size_t line_cap;
    size_t wrap_len;
    float wrap_w;
    float wrap_ts;
    float wrap_scale;
    const fari_skin *wrap_skin;
    float scroll;
    bool scroll_animating;
    fari_reading_facts facts;
    char route[96];      /* the route that speaks, as the run reports it */
    heard_voice heard[FARI_MAX_FACT_VOICES]; /* what was decided about the voices of this reading */
    size_t heard_count;
    int32_t cast_focus;  /* speaker described above the text, counted from 1; 0 for the first drawn one */
    char reading_id[64]; /* the library reading being spoken, empty when unknown or unkept */
    bool unkept;
    char picture[FARI_CAPTURE_PATH_BYTES]; /* what the text was read from, empty when unknown */
    bool picture_kept; /* it is the library's own copy */
    uint64_t picture_look_ms; /* when the library was last asked for it */
} spoken_text;

/* Sound-reactive widget state: smoothed drive and a double-buffered image upload. */
typedef struct widget_state {
    fari_signal sig;
    fari_widget_scratch scratch;
    fari_light light;
    uint8_t *pixels;
    size_t pixels_cap;
    uint32_t slot;
    uint64_t last_ns;
} widget_state;

typedef enum offscreen_backdrop_kind {
    OFFSCREEN_BG_GRADIENT = 0,
    OFFSCREEN_BG_SOLID,
    OFFSCREEN_BG_IMAGE,
} offscreen_backdrop_kind;

typedef struct offscreen_state {
    bool enabled;
    uint32_t width;
    uint32_t height;
    float scale;
    char dump_path[512];
    offscreen_backdrop_kind bg_kind;
    uint32_t bg_colour;
    char bg_image_path[512];
    uint8_t *bg_rgba;
    int bg_w;
    int bg_h;
    bool bg_uploaded;
    bool settle_animations;
    umber_cpu *cpu;
    umber *measure;
    int loaded_skin; /* fari_skin_id loaded into cpu/measure, or -1 when empty */
    uint64_t frames_drawn;
} offscreen_state;

/* What the next reading alone is asked for. Compose edits it, a launch takes it, and a run that never
 * reached audio gives it back. */
typedef struct one_reading {
    char steer[FARI_STEER_MAX_BYTES + 1]; /* empty without an instruction */
    char accent[40];                      /* empty to keep the saved accent */
    char gender[8];                       /* empty to keep the saved gender */
    char variety[8];                      /* empty to keep the saved way of choosing a voice */
    bool surprise;                        /* any voice at all */
    bool taken;                           /* compose was cleared for it */
} one_reading;

enum { ACCENT_LIST_SLOTS = 6, ACCENT_RETRY_MS = 60000 };

/* Accents by route, fetched only while a visible control needs them. */
typedef struct accent_cache {
    fari_capture fetch;
    char fetch_route[96];
    fari_accent_list lists[ACCENT_LIST_SLOTS];
    size_t count;
    size_t next; /* slot reused once all are taken */
    uint64_t failed_ms;
} accent_cache;

/* The reader of captured text, asked for when Settings opens and when the keyboard comes back to it. */
typedef struct text_reader_row {
    fari_capture fetch;
    fari_text_reader info;
    uint64_t asked_ms;
    bool wanted;
    bool failed;
    bool was_open; /* Settings was on the screen at the last look */
} text_reader_row;

/* What `fari region` is asked to do. A scroll of a known region selects nothing. */
typedef struct region_request {
    job_launch_kind kind;
    char geometry[64]; /* empty to select */
    char replaces[64]; /* the short reading of the same region, empty without one */
    bool to_text;      /* the text goes to the compose box and nothing is read */
    char continues[FARI_CAPTURE_ID_BYTES]; /* the short capture of the same region, for its text */
    char held[FARI_CAPTURE_ID_BYTES];      /* a picture that is there already, empty to take one */
} region_request;

/* The most pictures that wait for the one being read. */
enum { FARI_OPENED_PICTURES = 8 };

typedef enum capture_step {
    CAPTURE_NONE = 0,
    CAPTURE_SELECTING,
    CAPTURE_READING,
    CAPTURE_STARTING, /* a scroll that does not run yet */
    CAPTURE_SCROLLING,
    CAPTURE_STEP_COUNT,
} capture_step;

/* A capture whose text goes to the compose box. It runs beside the reading being made or heard. */
typedef struct text_capture {
    supervised_job job;
    capture_step step;
    region_request asked;
    bool was_hidden;       /* what a cancelled capture goes back to */
    fari_ui_mode was_mode;
    char note[128];        /* what became of it, shown for a while */
    bool note_plain;       /* nothing went wrong */
    uint64_t note_until_ms;
} text_capture;

enum { CAPTURE_NOTE_MS = 6000, CAPTURE_BLANK_MS = 3000, CAPTURE_SLIDE_MS = 600 };

/* The lens of a control this small, as a part of the card's. */
static const float SCROLL_FLOAT_LENS = 0.55f;

enum { SCROLL_FLOAT_MS = 5000, SCROLL_FLOAT_LEAST_MS = 1000, SCROLL_FLOAT_TICK_MS = 100, SCROLL_FLOAT_GAP = 10 };

/* Scrolling on from the region of the reading being shown. The card offers it for as long as that reading is shown,
 * a button beside the region for a few seconds. */
typedef struct scroll_offer {
    bool offered;
    char geometry[64];
    bool to_text; /* the region was captured for its text */
    char capture[FARI_CAPTURE_ID_BYTES]; /* the capture going on would continue, empty before its text is known */
    bool float_due; /* the button waits for the picture, which must not show it */
    fari_area region;
    bool floating;
    bool hovered; /* stops the clock */
    bool pressed;
    int64_t left_ms;
    uint64_t ticked_ms;
    fari_area button; /* in the coordinates all outputs share */
    float ox;         /* button inside its surface */
    float oy;
    ush_layer_surface *surface;
    ush_layer_cpu_target *target;
    draw_ctx *ctx;
    uint32_t drawn_scale;
    bool dirty;
} scroll_offer;

typedef struct player_app {
    /* Audio / playback state (lazy: only active when PCM stream is loaded) */
    pcm_stream stream;
    bool has_audio;
    bool pump_running;
    pthread_t pump_thread;
    mpv_api mpv_lib;
    sink_picker picker_audio;
    bool using_preferred;
    bool output_failed;
    mpv_handle *mpv;
    int mpv_wake_pipe[2];
    const char *audio_device;

    /* Supervised `fari speak` / `fari region` child job */
    supervised_job job;
    job_launch_kind last_job_kind;
    char last_job_reading_id[64];
    bool capture_has_saved_geom;
    fari_geom capture_saved_geom;
    bool capture_hidden_for_shot;
    bool capture_was_shown; /* the card stood on the screen before it was hidden for the capture */
    char capture_output[64];
    bool region_from_hidden; /* the card came up for the region run */
    region_request region;     /* what the last region run was asked to do */
    region_request region_due; /* asked for inside an input callback, started by the main loop */
    double region_due_cost;
    bool region_is_due;
    char opened[FARI_OPENED_PICTURES][FARI_CAPTURE_ID_BYTES]; /* handed over by other programs, oldest first */
    size_t opened_count;
    bool opened_waits; /* for the reading that was being made when a picture came in */
    char replaced_id[64]; /* the reading a running scroll takes the place of, empty without one */
    scroll_offer scroll;
    text_capture capture;
    fari_capture_box box;
    char box_picture[FARI_CAPTURE_PATH_BYTES]; /* what the text in the box was read from, empty without one */
    uint64_t box_seen; /* the text BOX_PICTURE was found for */
    char *submitted; /* the text of the reading being made, until it is heard */
    uint64_t card_blank_until_ms; /* the card shows nothing while a picture is taken, 0 otherwise */
    uint64_t card_arrives_ms; /* when a card that made way stands still, even where surfaces slide */
    pid_t external_capture_pid;
    uint64_t last_external_poll_ms;
    bool prev_playback_eof;
    fari_run_notice notice;
    bool standalone_status;
    catalog_refresh refresh;
    settings_writer settings_writer;
    voice_preview_proc voice_preview;

    /* IPC server */
    int ipc_fd;
    int ipc_lock_fd;
    char ipc_path[256];

    /* Catalog & selection state */
    fari_route_catalog catalog;
    size_t selected_idx;
    bool prep_enabled;
    char initial_route[96];
    char initial_setup[96];
    char initial_prep[32];
    char catalog_json_path[512];
    int64_t catalog_file_mtime_ns;
    int64_t catalog_file_size;
    bool picker_open;
    ush_layer_surface *menu_surface; /* model dropdown drawn in a child surface of the overlay */
    ush_layer_cpu_target *menu_target;
    draw_ctx *menu_ctx;
    uint32_t menu_drawn_scale;
    float picker_t; /* dropdown morph progress: 0 closed, 1 open */
    float picker_t_from;
    float picker_t_to;
    uint64_t picker_anim_ms;
    bool picker_anim_active;
    char picker_filter[FARI_PICKER_FILTER_BYTES];
    size_t picker_cursor;
    float picker_scroll;
    fari_picker_model picker_model;
    fari_picker_layout picker_layout;
    bool daemon_warmed;
    bool need_daemon_warm;

    /* Lifecycle & playback controls */
    bool overlay_mode;
    bool resident_mode;
    bool start_hidden;
    bool mapped;
    bool explicit_speed;
    bool explicit_theme;
    bool explicit_skin;
    bool explicit_route;
    bool explicit_prep;
    bool linger_forever;
    double linger_seconds;
    double eof_since;
    uint64_t last_catalog_refresh_ms;
    bool quit;
    bool paused;
    bool eof_reached;
    bool mpv_seeking;
    bool seek_pending;
    double seek_target;
    double seek_sent_mono;
    bool seek_step_active;
    bool seek_step_settled_valid;
    size_t seek_step_chunk;
    size_t seek_step_sentence;
    double seek_step_target;
    double seek_step_settled_pos;
    double wheel_accum;
    int wheel_last_zone;
    fari_ui_mode wheel_last_mode;
    uint32_t wheel_last_ms;
    double time_pos;
    double time_pos_anchor;
    double time_pos_anchor_mono;
    double speed;
    bool reading_paced;  /* speed is this reading's own, and usual_speed returns after it */
    double usual_speed;
    double last_drawn_time_pos;
    size_t last_drawn_peaks;
    bool last_drawn_paused;
    bool last_drawn_eof;
    bool last_drawn_notice_active;
    spoken_text spoken;
    widget_state widget;
    bool hover_seek;

    /* Appearance & mode state machine */
    ush_portal *portal;
    player_appearance theme;
    const fari_skin *skin;
    fari_palette pal;
    float ui_scale;
    fari_ui_state_store state_store;
    fari_ui_mode mode;
    fari_ui_mode prev_mode;
    bool has_prev_mode;
    fari_geom geom;
    fari_morph morph;
    fari_morph_kind morph_kind;
    float morph_ease;
    float morph_recent_from_h;
    float morph_recent_to_h;
    float morph_recent_expanded_h;
    bool morph_recent_from_expanded;
    bool morph_recent_to_expanded;
    float morph_recent_start_prog;
    uint32_t output_w;
    uint32_t output_h;
    char output_name[64];
    char requested_output[64];
    char restored_output_name[64];
    uint32_t saved_compose_w;
    uint32_t saved_compose_h;
    uint32_t saved_customize_w;
    uint32_t saved_customize_h;
    uint32_t saved_playback_w;
    uint32_t saved_playback_h;
    uint32_t saved_nowplaying_w;
    uint32_t saved_nowplaying_h;
    uint32_t compose_floor_h;
    bool drawer_shifted;
    int32_t drawer_saved_top;
    bool compose_drawer_shifted;
    int32_t compose_drawer_saved_top;
    bool settings_drawer_shifted;
    int32_t settings_drawer_saved_top;
    bool pill_drawer_shifted;
    int32_t pill_drawer_saved_top;
    bool mode_drawer_shifted;
    int32_t mode_drawer_saved_top;
    bool state_restored;
    float text_scale;

    /* Interactive editor & pointer state */
    ush_text_area *editor;
    ush_text_area *steer_editor; /* one-reading instruction, NULL until first opened */
    bool steer_open;
    bool steer_refocus; /* the instruction had the keyboard when the surface lost it */
    float steer_text_h;
    char reading_accent[40]; /* accent of the next reading alone, empty to keep the saved one */
    char reading_gender[8];  /* the same for its gender */
    bool reading_surprise;   /* the next reading takes any voice */
    bool voice_tray;         /* the voice choice below the instruction is open */
    uint8_t tray_row;        /* row the arrow keys work on: 0 is the text, then who, then the accent */
    float accent_scroll;
    float steer_drawn_h;     /* height the instruction line was last given */
    float steer_from_h;      /* height it moves from while STEER_MOVING */
    bool steer_drawn_tray;   /* the voice choice was part of that height */
    bool steer_from_tray;
    bool steer_moving;
    one_reading once;
    accent_cache accents;
    text_reader_row text_reader;
    float settings_speech_scroll; /* where the speech tab returns to from the voice picker */
    char own_voice_before[FARI_VOICE_ID_BYTES]; /* the voice "Same voice" returns to */
    char own_voice_family[32];
    int32_t per_model_family; /* active family shown under "Per model" */
    bool show_per_model;
    bool show_avoided;
    ush_text_area *add_model_editor;
    ush_clipboard_ops clip_ops;
    /* Settings view state */
    fari_settings_tab settings_tab;
    fari_settings_sub settings_sub;
    char settings_entry_id[160];
    bool settings_show_hidden;
    bool settings_fallback_open;
    float settings_scroll;
    float settings_prov_scroll;
    int32_t settings_add_backend;
    int32_t settings_add_suggestion;
    int32_t settings_add_effort;
    int32_t settings_cast_family;
    char settings_cast_speaker[64];
    int32_t settings_voice_cursor; /* voice index in the family, or FARI_VOICE_AUTO or FARI_VOICE_NONE */
    char settings_voice_filter[FARI_PICKER_FILTER_BYTES]; /* as typed; the family holds the rows it leaves */
    int32_t settings_key_idx;
    char settings_key_provider[32];
    fari_key_store_kind settings_key_store_tab;
    float settings_key_store_scroll;
    key_browse_fetch key_browse[2];
    key_action_job key_action;
    char key_status_msg[192];
    bool key_status_is_error;
    provider_fetch providers;
    storage_fetch storage;
    recent_fetch recent_fetch;
    fari_recent_list recent;
    fari_forget forget;
    uint64_t last_delete_ms;
    bool keep_nothing;
    bool recent_expanded;
    int32_t recent_focus;
    cache_clear_job cache_clear;
    fari_clear_arm_state storage_clear_arm;
    fari_clear_target storage_kbd_target;
    bool storage_arm_from_pointer;
    char settings_err_key[256];
    char settings_err_msg[256];
    pointer_action active_action;
    fari_hit_result pending_click_hit;
    double press_x;
    double press_y;
    double pointer_x;
    double pointer_y;
    bool pointer_inside;
    double pointer_gx; /* last pointer position in output-logical pixels */
    double pointer_gy;
    double grab_local_x;
    double grab_local_y;
    bool drag_dirty;
    bool left_button_held;
    uint32_t resize_start_w;
    uint32_t resize_start_h;
    double resize_start_x;
    double resize_start_y;
    uint32_t pointer_enter_serial;
    ush_layer_cursor last_cursor;
    bool has_last_cursor;
    fari_hit_result hover_hit;
    fari_rect cast_names[FARI_MAX_FACT_VOICES]; /* where the speakers of the reading were drawn */
    size_t cast_name_count;
    float text_hint_alpha;
    uint64_t text_hint_last_ms;
    char text_hint_text[96];
    uint8_t text_hint_shown_mode; /* text_hint_mode */
    bool text_hint_shown_warning;
    fari_ui_anim ui_anims[FARI_MAX_UI_ANIMS];
    uint32_t active_mods;
    bool needs_redraw;
    bool glass_drawn; /* the last frame left the card's body to the compositor */
    bool frame_requested;
    uint64_t frame_req_ms;

    /* Wayland layer-shell + umber-shell CPU target */
    ush_layer *layer;
    ush_layer_surface *surface;
    ush_layer_cpu_target *cpu_target;
    cached_font_list font_cache;
    skin_face_set skin_faces;
    char font_dir[448];
    skin_trace skin_switch;
    double last_skin_switch_ms;
    float card_ox;
    float card_oy;
    int32_t surface_left;
    int32_t surface_top;
    uint32_t surface_w;
    uint32_t surface_h;
    uint32_t drawn_scale;
    uint32_t drawn_w;
    uint32_t drawn_h;
    double last_frame_ms;

    open_trace trace;
    offscreen_state offscreen;
} player_app;

static umber *app_measure_core(const player_app *app) {
    if (app == NULL) {
        return NULL;
    }
    if (app->offscreen.enabled) {
        return app->offscreen.measure;
    }
    return ush_layer_cpu_target_measure_core(app->cpu_target);
}

static umber_cpu *app_cpu_rasterizer(player_app *app) {
    if (app == NULL) {
        return NULL;
    }
    if (app->offscreen.enabled) {
        return app->offscreen.cpu;
    }
    return (app->cpu_target != NULL) ? ush_layer_cpu_target_cpu(app->cpu_target) : NULL;
}

static volatile sig_atomic_t g_stop_signal = 0;

static void on_stop_sig(int sig) {
    (void)sig;
    g_stop_signal = 1;
}

static uint64_t mono_ns(void) {
    struct timespec ts = {0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t mono_ms(void) {
    return mono_ns() / UINT64_C(1000000);
}

static void log_first_frame(const open_trace *tr, fari_ui_mode mode) {
    if (tr == NULL || tr->log_path == NULL || tr->log_path[0] == '\0') {
        return;
    }
    uint64_t now = mono_ns();
    int fd = open(tr->log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) {
        return;
    }
    char line[512];
    int n = snprintf(line, sizeof line,
                     "{\"event\":\"first_frame\",\"pid\":%d,\"mode\":\"%s\",\"wake\":%s,"
                     "\"first_frame_ns\":%llu,\"start_ns\":%llu,\"catalog_ns\":%llu,"
                     "\"vulkan_ns\":%llu,\"fonts_ns\":%llu,\"portal_ns\":%llu,\"surface_ns\":%llu}\n",
                     (int)getpid(), fari_mode_name(mode), tr->is_wake ? "true" : "false",
                     (unsigned long long)now, (unsigned long long)tr->start_ns, (unsigned long long)tr->catalog_ns,
                     (unsigned long long)tr->vulkan_ns, (unsigned long long)tr->fonts_ns,
                     (unsigned long long)tr->portal_ns, (unsigned long long)tr->surface_ns);
    if (n > 0) {
        size_t len = ((size_t)n < sizeof line) ? (size_t)n : (sizeof line - 1U);
        (void)write(fd, line, len);
    }
    close(fd);
}

static void log_skin_switch(const open_trace *tr, const skin_trace *st, double elapsed_ms) {
    if (tr == NULL || tr->log_path == NULL || tr->log_path[0] == '\0' || st == NULL) {
        return;
    }
    int fd = open(tr->log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (fd < 0) {
        return;
    }
    char line[256];
    int n = snprintf(line, sizeof line,
                     "{\"event\":\"skin_switch\",\"pid\":%d,\"from\":\"%s\",\"to\":\"%s\",\"elapsed_ms\":%.3f}\n",
                     (int)getpid(), st->from, st->to, elapsed_ms);
    if (n > 0) {
        size_t len = ((size_t)n < sizeof line) ? (size_t)n : (sizeof line - 1U);
        (void)write(fd, line, len);
    }
    close(fd);
}

static double mono_now(void) {
    return (double)mono_ms() / 1000.0;
}

static void *pump_thread_main(void *arg) {
    pump_args *pa = arg;
    pcm_stream_pump_fd(pa->stream, pa->fd);
    if (pa->close_fd && pa->fd >= 0) {
        close(pa->fd);
    }
    free(pa);
    return NULL;
}

static const char *fari_cli_bin(void) {
    const char *env = getenv("FARI_BIN");
    if (env != NULL && env[0] != '\0') {
        return env;
    }
    return "fari";
}

/* Spawns a detached command via double-fork so the parent never creates zombie processes. */
static bool spawn_detached(char *const argv[], int stdin_fd) {
    pid_t mid = fork();
    if (mid < 0) {
        return false;
    }
    if (mid == 0) {
        (void)setsid();
        pid_t child = fork();
        if (child < 0) {
            _exit(127);
        }
        if (child == 0) {
            int devnull = open("/dev/null", O_RDWR);
            if (stdin_fd >= 0) {
                (void)dup2(stdin_fd, STDIN_FILENO);
                if (stdin_fd > 2) {
                    close(stdin_fd);
                }
            } else if (devnull >= 0) {
                (void)dup2(devnull, STDIN_FILENO);
            }
            if (devnull >= 0) {
                (void)dup2(devnull, STDOUT_FILENO);
                (void)dup2(devnull, STDERR_FILENO);
                if (devnull > 2) {
                    close(devnull);
                }
            }
            execvp(argv[0], argv);
            _exit(127);
        }
        _exit(0);
    }
    int status = 0;
    while (waitpid(mid, &status, 0) < 0 && errno == EINTR) {
    }
    return true;
}

/* Opens the settings of rotulus, where text readers are installed and languages chosen. */
static void open_rotulus_settings(void) {
    const char *env = getenv("FARI_REGION_CAPTURE_BIN");
    const char *name = (env != NULL) ? strrchr(env, '/') : NULL;
    name = (name != NULL) ? name + 1 : env;
    char program[512];
    snprintf(program, sizeof program, "%s", (name != NULL && strcmp(name, "rotulus") == 0) ? env : "rotulus");
    char verb[] = "settings";
    char *const argv[] = {program, verb, NULL};
    (void)spawn_detached(argv, -1);
}

static const fari_route_item *current_route_item(const player_app *app) {
    if (app->catalog.count == 0U) {
        return NULL;
    }
    size_t idx = (app->selected_idx < app->catalog.count) ? app->selected_idx : 0U;
    return &app->catalog.items[idx];
}

/* The prep backend a reading uses: a setup's own backend, then the effective backend from the
 * catalog snapshot (which reflects config.toml and settings.toml). */
static const char *active_prep_backend(const player_app *app) {
    if (app->explicit_prep && app->initial_prep[0] != '\0' && strcmp(app->initial_prep, "none") != 0) {
        return app->initial_prep;
    }
    const fari_route_item *item = current_route_item(app);
    if (item != NULL && item->prep_backend[0] != '\0' && strcmp(item->prep_backend, "none") != 0) {
        return item->prep_backend;
    }
    if (app->catalog.prep_on_backend[0] != '\0' && strcmp(app->catalog.prep_on_backend, "none") != 0) {
        return app->catalog.prep_on_backend;
    }
    return NULL;
}

static const fari_prep_item *active_prep_item(const player_app *app) {
    int32_t i = fari_prep_find(&app->catalog, active_prep_backend(app));
    return (i >= 0) ? &app->catalog.prep_items[i] : NULL;
}

/* Model for the active prep backend: the effective model from the snapshot for that backend,
 * else its curated default model; NULL leaves the backend to its own default. */
static const char *active_prep_model(const player_app *app) {
    const char *be = active_prep_backend(app);
    if (be == NULL) {
        return NULL;
    }
    if (strcmp(be, app->catalog.prep_default_backend) == 0 && app->catalog.prep_default_model[0] != '\0') {
        return app->catalog.prep_default_model;
    }
    const fari_prep_item *it = active_prep_item(app);
    if (it != NULL && it->model[0] != '\0') {
        return it->model;
    }
    return NULL;
}

static const fari_prep_model *prep_item_model(const fari_prep_item *it, const char *id) {
    if (it == NULL || id == NULL) {
        return NULL;
    }
    for (size_t i = 0U; i < it->model_count; ++i) {
        if (strcmp(it->models[i].id, id) == 0) {
            return &it->models[i];
        }
    }
    return NULL;
}

/* Short name of the active prep model, for the small label under the prep switch. */
static const char *active_prep_short(const player_app *app) {
    if (!app->explicit_prep) {
        const char *eid = (app->catalog.settings.prep_entry.value[0] != '\0') ? app->catalog.settings.prep_entry.value
                                                                              : app->catalog.prep_entry;
        int32_t ei = fari_prep_entry_find(&app->catalog, eid);
        if (ei >= 0 && app->catalog.prep_entries[ei].short_name[0] != '\0') {
            return app->catalog.prep_entries[ei].short_name;
        }
    }
    const fari_prep_item *it = active_prep_item(app);
    const fari_prep_model *pm = prep_item_model(it, active_prep_model(app));
    if (pm != NULL && pm->short_name[0] != '\0') {
        return pm->short_name;
    }
    if (it != NULL && it->short_name[0] != '\0') {
        return it->short_name;
    }
    return active_prep_backend(app);
}

static bool daemon_warmup_enabled(void) {
    const char *env = getenv("FARI_DAEMON_ENABLED");
    if (env == NULL || env[0] == '\0') {
        return true;
    }
    if (strcmp(env, "0") == 0 || strcasecmp(env, "false") == 0 || strcasecmp(env, "no") == 0 ||
        strcasecmp(env, "off") == 0) {
        return false;
    }
    return true;
}

static void maybe_warm_kokoro_daemon(player_app *app) {
    if (app->offscreen.enabled || app->daemon_warmed || !daemon_warmup_enabled()) {
        return;
    }
    const fari_route_item *item = current_route_item(app);
    const char *route = (item != NULL && item->route[0] != '\0') ? item->route : app->catalog.default_route;
    if (route != NULL && strcmp(route, "local:kokoro") == 0) {
        app->daemon_warmed = true;
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char arg1[] = "start";
        char arg2[] = "--synth-only";
        char *argv[] = {bin_buf, arg1, arg2, NULL};
        (void)spawn_detached(argv, -1);
    }
}

static bool load_mpv_symbol(void *handle, const char *name, void *dst, size_t size) {
    void *sym = dlsym(handle, name);
    if (sym == NULL) {
        return false;
    }
    memcpy(dst, &sym, size);
    return true;
}

static bool ensure_mpv_loaded(mpv_api *api) {
    if (api->handle != NULL) {
        return true;
    }
    void *h = dlopen("libmpv.so.2", RTLD_LAZY | RTLD_LOCAL);
    if (h == NULL) {
        h = dlopen("libmpv.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (h == NULL) {
        fprintf(stderr, "fari-ui: cannot load libmpv: %s\n", dlerror());
        return false;
    }
    /* Repeatedly loading libgomp consumes static TLS slots on glibc. Pin only
       an already loaded runtime so the rest of libmpv can still be shed. */
    void *runtime = dlopen("libgomp.so.1", RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
    if (runtime != NULL) {
        dlclose(runtime);
    }
    mpv_api loaded = {.handle = h};
    bool ok = load_mpv_symbol(h, "mpv_create", &loaded.create, sizeof loaded.create) &&
              load_mpv_symbol(h, "mpv_initialize", &loaded.initialize, sizeof loaded.initialize) &&
              load_mpv_symbol(h, "mpv_terminate_destroy", &loaded.terminate_destroy, sizeof loaded.terminate_destroy) &&
              load_mpv_symbol(h, "mpv_set_option_string", &loaded.set_option_string, sizeof loaded.set_option_string) &&
              load_mpv_symbol(h, "mpv_set_property", &loaded.set_property, sizeof loaded.set_property) &&
              load_mpv_symbol(h, "mpv_get_property", &loaded.get_property, sizeof loaded.get_property) &&
              load_mpv_symbol(h, "mpv_free_node_contents", &loaded.free_node_contents, sizeof loaded.free_node_contents) &&
              load_mpv_symbol(h, "mpv_command", &loaded.command, sizeof loaded.command) &&
              load_mpv_symbol(h, "mpv_wait_event", &loaded.wait_event, sizeof loaded.wait_event) &&
              load_mpv_symbol(h, "mpv_stream_cb_add_ro", &loaded.stream_cb_add_ro, sizeof loaded.stream_cb_add_ro) &&
              load_mpv_symbol(h, "mpv_set_wakeup_callback", &loaded.set_wakeup_callback,
                              sizeof loaded.set_wakeup_callback) &&
              load_mpv_symbol(h, "mpv_observe_property", &loaded.observe_property, sizeof loaded.observe_property);
    if (!ok) {
        dlclose(h);
        return false;
    }
    *api = loaded;
    return true;
}

static void unload_mpv(mpv_api *api) {
    if (api->handle != NULL) {
        dlclose(api->handle);
        *api = (mpv_api){0};
    }
}

static bool make_dir_single(const char *path, mode_t mode) {
    struct stat st = {0};
    return mkdir(path, mode) == 0 || (errno == EEXIST && stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static bool mkdir_p_mode(const char *dir, mode_t mode) {
    if (dir == NULL || dir[0] == '\0') {
        return false;
    }
    char copy[512];
    int n = snprintf(copy, sizeof copy, "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof copy) {
        return false;
    }
    for (char *p = copy + 1; *p != '\0'; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (!make_dir_single(copy, mode)) {
                return false;
            }
            *p = '/';
        }
    }
    return make_dir_single(copy, mode);
}

static bool resolve_runtime_path(char *out, size_t cap, const char *filename) {
    char dir[200];
    const char *rt = getenv("XDG_RUNTIME_DIR");
    int n = 0;
    if (rt != NULL && rt[0] != '\0') {
        n = snprintf(dir, sizeof dir, "%s/fari", rt);
    } else {
        n = snprintf(dir, sizeof dir, "/tmp/fari-%u", (unsigned int)getuid());
    }
    if (n <= 0 || (size_t)n >= sizeof dir || !mkdir_p_mode(dir, 0700)) {
        return false;
    }
    size_t dlen = (size_t)n;
    size_t flen = strlen(filename);
    if (dlen + 1U + flen + 1U > cap) {
        return false;
    }
    memcpy(out, dir, dlen);
    out[dlen] = '/';
    memcpy(out + dlen + 1U, filename, flen + 1U);
    return true;
}

static bool resolve_cache_path(char *out, size_t cap, const char *suffix) {
    const char *xdg = getenv("XDG_CACHE_HOME");
    int n = 0;
    if (xdg != NULL && xdg[0] != '\0') {
        n = snprintf(out, cap, "%s/fari%s", xdg, suffix != NULL ? suffix : "");
    } else {
        const char *home = getenv("HOME");
        if (home == NULL || home[0] == '\0') {
            return false;
        }
        n = snprintf(out, cap, "%s/.cache/fari%s", home, suffix != NULL ? suffix : "");
    }
    return n > 0 && (size_t)n < cap;
}

static void apply_catalog_selection(player_app *app, const char *preserve_route, const char *preserve_setup) {
    if (app->explicit_route) {
        app->selected_idx = fari_catalog_find_selection(&app->catalog, app->initial_route, app->initial_setup);
    } else if (preserve_setup != NULL && preserve_setup[0] != '\0') {
        app->selected_idx = fari_catalog_find_selection(&app->catalog, "", preserve_setup);
    } else if (preserve_route != NULL && preserve_route[0] != '\0') {
        app->selected_idx = fari_catalog_find_selection(&app->catalog, preserve_route, "");
    } else if (app->state_store.has_choice_route) {
        app->selected_idx = fari_catalog_find_selection(&app->catalog,
                                                        app->state_store.choice_is_setup ? "" : app->state_store.choice_route,
                                                        app->state_store.choice_is_setup ? app->state_store.choice_setup : "");
    } else {
        app->selected_idx = fari_catalog_find_selection(&app->catalog, "", "");
    }

    if (app->explicit_prep && app->initial_prep[0] != '\0') {
        app->prep_enabled = (strcmp(app->initial_prep, "none") != 0);
        if (app->prep_enabled) {
            snprintf(app->catalog.prep_on_backend, sizeof app->catalog.prep_on_backend, "%s", app->initial_prep);
            snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "%s", app->initial_prep);
        } else {
            snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "none");
        }
    } else if (app->catalog.settings.prep_enabled.present) {
        app->prep_enabled = app->catalog.settings.prep_enabled.value && active_prep_backend(app) != NULL;
    } else {
        app->prep_enabled = (app->catalog.default_prep[0] != '\0' && strcmp(app->catalog.default_prep, "none") != 0 &&
                             active_prep_backend(app) != NULL);
    }
}

static void picker_rebuild(player_app *app, bool snap_to_selected);
static void picker_force_close(player_app *app);
static void picker_ensure_cursor_visible(player_app *app);
static void refresh_hover_at_pointer(player_app *app);
static bool voice_list_open(const player_app *app);
static void voice_list_sync(player_app *app, bool reveal);
static void voice_list_select_pinned(player_app *app);
static void settings_open_cast(player_app *app, const char *family_arg);
static fari_settings_voice_layout voice_list_layout(player_app *app);

/* What the open lists point at, by name, so it survives the catalog being replaced. */
typedef struct list_anchor {
    char route_id[96];
    bool route_is_setup;
    char family[32];
    char voice[FARI_VOICE_ID_BYTES];
    bool voice_visible;
} list_anchor;

static list_anchor list_anchor_take(player_app *app) {
    list_anchor a = {0};
    if (app->picker_open && app->picker_cursor < app->picker_model.count) {
        const fari_picker_entry *e = &app->picker_model.entries[app->picker_cursor];
        if (e->kind == FARI_PICKER_ITEM && (size_t)e->index < app->catalog.count) {
            snprintf(a.route_id, sizeof a.route_id, "%s", app->catalog.items[e->index].id);
            a.route_is_setup = app->catalog.items[e->index].is_setup;
        }
    }
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    if (fam != NULL) {
        snprintf(a.family, sizeof a.family, "%s", fam->id);
    }
    if (fam != NULL && voice_list_open(app)) {
        fari_settings_voice_layout VL = voice_list_layout(app);
        int32_t cur = app->settings_voice_cursor;
        if (cur >= 0 && (size_t)cur < fam->voice_count) {
            snprintf(a.voice, sizeof a.voice, "%s", fam->voices[cur].id);
        }
        float scroll = fari_settings_voice_clamp_scroll(&VL, app->settings_scroll);
        a.voice_visible = fari_settings_voice_reveal(&VL, cur, scroll) == scroll;
    }
    return a;
}

static void list_anchor_restore(player_app *app, const list_anchor *a) {
    if (a->route_id[0] != '\0') {
        for (size_t i = 0U; i < app->picker_model.count; ++i) {
            const fari_picker_entry *e = &app->picker_model.entries[i];
            if (e->kind == FARI_PICKER_ITEM && app->catalog.items[e->index].is_setup == a->route_is_setup &&
                strcmp(app->catalog.items[e->index].id, a->route_id) == 0) {
                app->picker_cursor = i;
                picker_ensure_cursor_visible(app);
                break;
            }
        }
    }
    int32_t fam_idx = fari_cast_find_active_family(&app->catalog, a->family);
    app->settings_cast_family = (fam_idx >= 0) ? fam_idx : 0;
    if (!voice_list_open(app)) {
        return;
    }
    if (a->family[0] == '\0') {
        voice_list_select_pinned(app); /* the voices arrived after the list was opened */
        return;
    }
    if (fam_idx < 0) {
        settings_open_cast(app, "");
        return;
    }
    if (a->voice[0] != '\0') {
        int32_t at = fari_cast_voice_find(fari_cast_active_family(&app->catalog, fam_idx), a->voice);
        app->settings_voice_cursor = (at >= 0) ? at : FARI_VOICE_AUTO;
    }
    voice_list_sync(app, a->voice_visible);
}

static void reconcile_picker_after_catalog(player_app *app) {
    if (!app->picker_open) {
        if (app->menu_surface != NULL) {
            picker_force_close(app);
        }
        return;
    }
    if (app->catalog.count <= 1U) {
        picker_force_close(app);
    } else {
        picker_rebuild(app, false);
    }
}

static bool catalog_file_stamp(const char *path, int64_t *out_mtime_ns, int64_t *out_size) {
    if (path == NULL || path[0] == '\0') {
        return false;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        return false;
    }
    if (out_mtime_ns != NULL) {
        *out_mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    }
    if (out_size != NULL) {
        *out_size = (int64_t)st.st_size;
    }
    return true;
}

/* Takes over what `next` owns. */
static void apply_reloaded_catalog(player_app *app, const fari_route_catalog *next) {
    list_anchor anchor = list_anchor_take(app);
    char prev_route[96] = "";
    char prev_setup[96] = "";
    const fari_route_item *cur = current_route_item(app);
    if (cur != NULL && cur->id[0] != '\0') {
        if (cur->is_setup) {
            snprintf(prev_setup, sizeof prev_setup, "%s", cur->id);
        } else {
            snprintf(prev_route, sizeof prev_route, "%s", cur->route);
        }
    }
    fari_catalog_deinit(&app->catalog);
    app->catalog = *next;
    apply_catalog_selection(app, prev_route, prev_setup);
    reconcile_picker_after_catalog(app);
    list_anchor_restore(app, &anchor);
    refresh_hover_at_pointer(app);
    app->needs_redraw = true;
}

static void load_app_catalog(player_app *app) {
    list_anchor anchor = list_anchor_take(app);
    fari_catalog_deinit(&app->catalog);
    fari_catalog_init_fallback(&app->catalog);
    app->catalog_file_mtime_ns = 0;
    app->catalog_file_size = -1;
    const char *env_path = getenv("FARI_UI_CATALOG_JSON");
    const char *path = (app->catalog_json_path[0] != '\0') ? app->catalog_json_path : env_path;
    bool loaded = false;
    const char *loaded_path = NULL;
    char cache_snap[512] = "";
    char runtime_snap[512] = "";
    if (path != NULL && path[0] != '\0') {
        loaded = fari_catalog_load_file(path, &app->catalog);
        if (loaded) {
            loaded_path = path;
        }
    }
    if (!loaded) {
        if (resolve_cache_path(cache_snap, sizeof cache_snap, "/ui-catalog.json")) {
            loaded = fari_catalog_load_file(cache_snap, &app->catalog);
            if (loaded) {
                loaded_path = cache_snap;
            }
        }
    }
    if (!loaded) {
        const char *rt = getenv("XDG_RUNTIME_DIR");
        if (rt != NULL && rt[0] != '\0') {
            snprintf(runtime_snap, sizeof runtime_snap, "%s/fari/ui-catalog.json", rt);
            loaded = fari_catalog_load_file(runtime_snap, &app->catalog);
            if (loaded) {
                loaded_path = runtime_snap;
            }
        }
    }
    if (loaded_path != NULL) {
        (void)catalog_file_stamp(loaded_path, &app->catalog_file_mtime_ns, &app->catalog_file_size);
    }
    apply_catalog_selection(app, NULL, NULL);
    reconcile_picker_after_catalog(app);
    list_anchor_restore(app, &anchor);
    refresh_hover_at_pointer(app);
}

static void stop_catalog_refresh(player_app *app) {
    if (app->refresh.fd >= 0) {
        close(app->refresh.fd);
        app->refresh.fd = -1;
    }
    if (app->refresh.pid > 0) {
        (void)kill(app->refresh.pid, SIGTERM);
        int st = 0;
        bool reaped = false;
        for (int i = 0; i < 15; ++i) {
            pid_t r = waitpid(app->refresh.pid, &st, WNOHANG);
            if (r == app->refresh.pid || (r < 0 && errno != EINTR)) {
                reaped = true;
                break;
            }
            struct timespec ts = {.tv_sec = 0, .tv_nsec = 10000000L};
            nanosleep(&ts, NULL);
        }
        if (!reaped) {
            (void)kill(app->refresh.pid, SIGKILL);
            while (waitpid(app->refresh.pid, &st, 0) < 0 && errno == EINTR) {
            }
        }
        app->refresh.pid = -1;
    }
    free(app->refresh.buf);
    app->refresh.buf = NULL;
    app->refresh.len = 0U;
    app->refresh.cap = 0U;
}

static bool start_catalog_refresh(player_app *app, bool force) {
    if (app->refresh.pid > 0) {
        return false;
    }
    const char *env_path = getenv("FARI_UI_CATALOG_JSON");
    const char *file_path =
        (app->catalog_json_path[0] != '\0')
            ? app->catalog_json_path
            : ((env_path != NULL && env_path[0] != '\0') ? env_path : NULL);
    if (file_path != NULL) {
        app->refresh.started_once = true;
        int64_t mtime_ns = 0;
        int64_t fsize = -1;
        bool has_stamp = catalog_file_stamp(file_path, &mtime_ns, &fsize);
        if (!force && has_stamp && mtime_ns == app->catalog_file_mtime_ns && fsize == app->catalog_file_size) {
            return false;
        }
        fari_route_catalog next = {0};
        if (fari_catalog_load_file(file_path, &next)) {
            if (has_stamp) {
                app->catalog_file_mtime_ns = mtime_ns;
                app->catalog_file_size = fsize;
            }
            apply_reloaded_catalog(app, &next);
            return true;
        }
        return false;
    }
    int pfd[2] = {-1, -1};
    if (pipe2(pfd, O_CLOEXEC) != 0) {
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return false;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            (void)dup2(devnull, STDERR_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        (void)dup2(pfd[1], STDOUT_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char arg1[] = "settings";
        char arg2[] = "snapshot";
        char *argv[] = {bin_buf, arg1, arg2, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(pfd[1]);
    (void)fcntl(pfd[0], F_SETFL, O_NONBLOCK);
    app->refresh.pid = pid;
    app->refresh.fd = pfd[0];
    app->refresh.len = 0U;
    app->refresh.started_once = true;
    return false;
}

static void poll_catalog_refresh(player_app *app) {
    if (app->refresh.fd >= 0) {
        for (;;) {
            if (app->refresh.len + 4096U >= app->refresh.cap) {
                if (app->refresh.cap >= 2U * 1024U * 1024U) {
                    close(app->refresh.fd);
                    app->refresh.fd = -1;
                    break;
                }
                size_t ncap = (app->refresh.cap == 0U) ? 16384U : (app->refresh.cap * 2U);
                char *grown = realloc(app->refresh.buf, ncap);
                if (grown == NULL) {
                    close(app->refresh.fd);
                    app->refresh.fd = -1;
                    break;
                }
                app->refresh.buf = grown;
                app->refresh.cap = ncap;
            }
            ssize_t r = read(app->refresh.fd, app->refresh.buf + app->refresh.len,
                             app->refresh.cap - app->refresh.len - 1U);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                close(app->refresh.fd);
                app->refresh.fd = -1;
                break;
            }
            if (r == 0) {
                close(app->refresh.fd);
                app->refresh.fd = -1;
                break;
            }
            app->refresh.len += (size_t)r;
            app->refresh.buf[app->refresh.len] = '\0';
        }
    }
    if (app->refresh.pid > 0 && app->refresh.fd < 0) {
        int st = 0;
        pid_t r = waitpid(app->refresh.pid, &st, WNOHANG);
        if (r == app->refresh.pid || (r < 0 && errno != EINTR)) {
            app->refresh.pid = -1;
            if (r > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0 && app->refresh.buf != NULL && app->refresh.len > 0U) {
                fari_route_catalog next = {0};
                if (fari_catalog_parse_json(app->refresh.buf, &next)) {
                    apply_reloaded_catalog(app, &next);
                }
            }
            free(app->refresh.buf);
            app->refresh.buf = NULL;
            app->refresh.len = 0U;
            app->refresh.cap = 0U;
        }
    }
}

static void set_fd_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) {
        (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    }
}

static void trim_error_line(char *dst, size_t cap, const char *src, size_t len) {
    if (dst == NULL || cap == 0U) {
        return;
    }
    dst[0] = '\0';
    if (src == NULL || len == 0U) {
        return;
    }
    while (len > 0U && (src[len - 1U] == '\n' || src[len - 1U] == '\r' || src[len - 1U] == ' ')) {
        --len;
    }
    const char *line = src;
    for (size_t i = len; i > 0U; --i) {
        if (src[i - 1U] == '\n') {
            line = src + i;
            break;
        }
    }
    size_t l = (size_t)((src + len) - line);
    if (l >= cap) {
        l = cap - 1U;
    }
    memcpy(dst, line, l);
    dst[l] = '\0';
}

/* A decision that could not be saved is not shown as made. */
static void heard_write_failed(player_app *app, const settings_write_item *item) {
    for (size_t i = 0U; item->op >= SETTINGS_OP_VOICE_KEEP && i < app->spoken.heard_count; ++i) {
        heard_voice *hv = &app->spoken.heard[i];
        if (strcmp(hv->voice, item->key) == 0) {
            if (hv->state == HEARD_AVOIDED) {
                fari_voice_avoid_put(&app->catalog.voice_prefs, hv->family, hv->voice, false);
            } else if (hv->state == HEARD_KEPT) {
                fari_voice_prefs *vp = &app->catalog.voice_prefs;
                fari_voice_pref_put(vp->voices, &vp->voice_count, hv->family, (hv->own[0] != '\0') ? hv->own : NULL);
                fari_voice_pref_put(vp->voices, &vp->voice_count, hv->route,
                                    (hv->route_own[0] != '\0') ? hv->route_own : NULL);
                fari_voice_avoid_put(vp, hv->family, hv->voice, hv->was_avoided);
            }
            hv->state = HEARD_FAILED;
        }
    }
}

/* Spawns the CLI command for the head of the pending settings queue (`settings set/unset` or `prep pin/unpin`). */
static void start_next_settings_write(player_app *app) {
    if (app->settings_writer.pid > 0 || app->settings_writer.count == 0U) {
        return;
    }
    settings_write_item item = app->settings_writer.queue[0];
    if (app->settings_writer.count > 1U) {
        memmove(&app->settings_writer.queue[0], &app->settings_writer.queue[1],
                (app->settings_writer.count - 1U) * sizeof app->settings_writer.queue[0]);
    }
    app->settings_writer.count--;
    app->settings_writer.active = item;
    app->settings_writer.stderr_len = 0U;
    app->settings_writer.stderr_buf[0] = '\0';
    if (app->settings_writer.stderr_fd >= 0) {
        close(app->settings_writer.stderr_fd);
        app->settings_writer.stderr_fd = -1;
    }

    int errpipe[2] = {-1, -1};
    bool has_pipe = (pipe2(errpipe, O_CLOEXEC) == 0);

    pid_t pid = fork();
    if (pid < 0) {
        if (has_pipe) {
            close(errpipe[0]);
            close(errpipe[1]);
        }
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            (void)dup2(devnull, STDOUT_FILENO);
            if (!has_pipe) {
                (void)dup2(devnull, STDERR_FILENO);
            }
            if (devnull > 2) {
                close(devnull);
            }
        }
        if (has_pipe) {
            close(errpipe[0]);
            (void)dup2(errpipe[1], STDERR_FILENO);
            if (errpipe[1] > 2) {
                close(errpipe[1]);
            }
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char arg_settings[] = "settings";
        char arg_prep[] = "prep";
        char arg_set[] = "set";
        char arg_unset[] = "unset";
        char arg_pin[] = "pin";
        char arg_unpin[] = "unpin";
        if (item.op == SETTINGS_OP_UNSET) {
            char *argv[] = {bin_buf, arg_settings, arg_unset, item.key, NULL};
            execvp(argv[0], argv);
        } else if (item.op == SETTINGS_OP_PIN) {
            char *argv[] = {bin_buf, arg_prep, arg_pin, item.key, item.value, NULL};
            execvp(argv[0], argv);
        } else if (item.op == SETTINGS_OP_UNPIN) {
            char *argv[] = {bin_buf, arg_prep, arg_unpin, item.key, NULL};
            execvp(argv[0], argv);
        } else if (item.op >= SETTINGS_OP_VOICE_KEEP) {
            static const char *const verbs[] = {"keep", "avoid", "allow"};
            char arg_voices[] = "voices";
            char arg_verb[8];
            char arg_route[] = "--route";
            char arg_json[] = "--json";
            snprintf(arg_verb, sizeof arg_verb, "%s", verbs[item.op - SETTINGS_OP_VOICE_KEEP]);
            char *argv[] = {bin_buf, arg_voices, arg_verb, item.key, arg_route, item.value, arg_json, NULL};
            execvp(argv[0], argv);
        } else {
            char *argv[] = {bin_buf, arg_settings, arg_set, item.key, item.value, NULL};
            execvp(argv[0], argv);
        }
        _exit(127);
    }
    if (has_pipe) {
        close(errpipe[1]);
        set_fd_nonblock(errpipe[0]);
        app->settings_writer.stderr_fd = errpipe[0];
    }
    app->settings_writer.pid = pid;
}

static void queue_settings_op(player_app *app, settings_write_op op, const char *key, const char *value) {
    if (key == NULL || key[0] == '\0') {
        return;
    }
    if (app->refresh.pid > 0) {
        stop_catalog_refresh(app);
    }
    app->settings_writer.need_refresh = true;
    /* A waiting decision about a voice gives way to the later one, which then stands last. */
    for (size_t i = 0U; op >= SETTINGS_OP_VOICE_KEEP && i < app->settings_writer.count; ++i) {
        settings_write_item *q = &app->settings_writer.queue[i];
        if (q->op >= SETTINGS_OP_VOICE_KEEP && strcmp(q->key, key) == 0) {
            --app->settings_writer.count;
            memmove(q, q + 1, (app->settings_writer.count - i) * sizeof *q);
            --i;
        }
    }
    for (size_t i = 0U; i < app->settings_writer.count; ++i) {
        if (app->settings_writer.queue[i].op == op && strcmp(app->settings_writer.queue[i].key, key) == 0) {
            snprintf(app->settings_writer.queue[i].value, sizeof app->settings_writer.queue[i].value, "%s",
                     value != NULL ? value : "");
            if (app->settings_writer.pid <= 0) {
                start_next_settings_write(app);
            }
            return;
        }
    }
    size_t cap = sizeof app->settings_writer.queue / sizeof app->settings_writer.queue[0];
    if (app->settings_writer.count < cap) {
        settings_write_item *slot = &app->settings_writer.queue[app->settings_writer.count++];
        slot->op = op;
        snprintf(slot->key, sizeof slot->key, "%s", key);
        snprintf(slot->value, sizeof slot->value, "%s", value != NULL ? value : "");
    }
    if (app->settings_writer.pid <= 0) {
        start_next_settings_write(app);
    }
}

static void queue_settings_set(player_app *app, const char *key, const char *value) {
    if (value == NULL) {
        return;
    }
    queue_settings_op(app, SETTINGS_OP_SET, key, value);
}

static void queue_settings_unset(player_app *app, const char *key) {
    queue_settings_op(app, SETTINGS_OP_UNSET, key, "");
}

static void queue_prep_pin(player_app *app, const char *entry_id, const char *tag) {
    if (tag == NULL || tag[0] == '\0') {
        queue_settings_op(app, SETTINGS_OP_UNPIN, entry_id, "");
    } else {
        queue_settings_op(app, SETTINGS_OP_PIN, entry_id, tag);
    }
}

static void drain_writer_stderr(player_app *app) {
    if (app->settings_writer.stderr_fd < 0) {
        return;
    }
    for (;;) {
        size_t rem = sizeof app->settings_writer.stderr_buf - 1U - app->settings_writer.stderr_len;
        if (rem == 0U) {
            char discard[128];
            ssize_t r = read(app->settings_writer.stderr_fd, discard, sizeof discard);
            if (r <= 0) {
                if (r == 0) {
                    close(app->settings_writer.stderr_fd);
                    app->settings_writer.stderr_fd = -1;
                }
                break;
            }
            continue;
        }
        ssize_t r = read(app->settings_writer.stderr_fd, app->settings_writer.stderr_buf + app->settings_writer.stderr_len,
                         rem);
        if (r > 0) {
            app->settings_writer.stderr_len += (size_t)r;
            app->settings_writer.stderr_buf[app->settings_writer.stderr_len] = '\0';
            continue;
        }
        if (r == 0) {
            close(app->settings_writer.stderr_fd);
            app->settings_writer.stderr_fd = -1;
        }
        break;
    }
}

static void poll_settings_writer(player_app *app) {
    drain_writer_stderr(app);
    if (app->settings_writer.pid > 0) {
        int st = 0;
        pid_t r = waitpid(app->settings_writer.pid, &st, WNOHANG);
        if (r == app->settings_writer.pid || (r < 0 && errno != EINTR)) {
            drain_writer_stderr(app);
            if (app->settings_writer.stderr_fd >= 0) {
                close(app->settings_writer.stderr_fd);
                app->settings_writer.stderr_fd = -1;
            }
            if (r == app->settings_writer.pid && (!WIFEXITED(st) || WEXITSTATUS(st) != 0)) {
                snprintf(app->settings_err_key, sizeof app->settings_err_key, "%s", app->settings_writer.active.key);
                trim_error_line(app->settings_err_msg, sizeof app->settings_err_msg, app->settings_writer.stderr_buf,
                                app->settings_writer.stderr_len);
                if (app->settings_err_msg[0] == '\0') {
                    snprintf(app->settings_err_msg, sizeof app->settings_err_msg, "Could not save setting");
                }
                heard_write_failed(app, &app->settings_writer.active);
                app->needs_redraw = true;
            } else if (strcmp(app->settings_err_key, app->settings_writer.active.key) == 0) {
                app->settings_err_key[0] = '\0';
                app->settings_err_msg[0] = '\0';
                app->needs_redraw = true;
            }
            app->settings_writer.pid = -1;
        }
    }
    if (app->settings_writer.pid <= 0) {
        if (app->settings_writer.count > 0U) {
            start_next_settings_write(app);
        } else if (app->settings_writer.need_refresh) {
            app->settings_writer.need_refresh = false;
            app->last_catalog_refresh_ms = mono_ms();
            (void)start_catalog_refresh(app, true);
        }
    }
}

static void drain_settings_writer(player_app *app) {
    uint64_t deadline = mono_ms() + 2000U;
    while (app->settings_writer.pid > 0 || app->settings_writer.count > 0U) {
        if (app->settings_writer.pid <= 0) {
            start_next_settings_write(app);
            if (app->settings_writer.pid <= 0) {
                break;
            }
        }
        drain_writer_stderr(app);
        int st = 0;
        pid_t r = waitpid(app->settings_writer.pid, &st, WNOHANG);
        if (r == app->settings_writer.pid || (r < 0 && errno != EINTR)) {
            app->settings_writer.pid = -1;
            continue;
        }
        if (mono_ms() >= deadline) {
            (void)kill(app->settings_writer.pid, SIGTERM);
            while (waitpid(app->settings_writer.pid, &st, 0) < 0 && errno == EINTR) {
            }
            app->settings_writer.pid = -1;
            break;
        }
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 10000000L};
        nanosleep(&ts, NULL);
    }
    if (app->settings_writer.stderr_fd >= 0) {
        close(app->settings_writer.stderr_fd);
        app->settings_writer.stderr_fd = -1;
    }
    app->settings_writer.count = 0U;
    app->settings_writer.need_refresh = false;
}

static void drain_preview_stderr(player_app *app) {
    if (app->voice_preview.stderr_fd < 0) {
        return;
    }
    for (;;) {
        size_t rem = sizeof app->voice_preview.stderr_buf - 1U - app->voice_preview.stderr_len;
        if (rem == 0U) {
            char discard[128];
            ssize_t r = read(app->voice_preview.stderr_fd, discard, sizeof discard);
            if (r <= 0) {
                if (r == 0) {
                    close(app->voice_preview.stderr_fd);
                    app->voice_preview.stderr_fd = -1;
                }
                break;
            }
            continue;
        }
        ssize_t r = read(app->voice_preview.stderr_fd,
                         app->voice_preview.stderr_buf + app->voice_preview.stderr_len, rem);
        if (r > 0) {
            app->voice_preview.stderr_len += (size_t)r;
            app->voice_preview.stderr_buf[app->voice_preview.stderr_len] = '\0';
            continue;
        }
        if (r == 0) {
            close(app->voice_preview.stderr_fd);
            app->voice_preview.stderr_fd = -1;
        }
        break;
    }
}

/* Silences a preview at once. The CLI and the player it started share a process group, so the sound
 * stops even while the CLI is still cleaning up; one that does not finish in time is killed. */
static void end_preview_group(player_app *app) {
    pid_t pid = app->voice_preview.pid;
    app->voice_preview.pid = -1;
    if (pid <= 0) {
        return;
    }
    (void)kill(-pid, SIGTERM);
    int st = 0;
    for (int i = 0; i < 100; ++i) {
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid || (r < 0 && errno != EINTR)) {
            return;
        }
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 10000000L};
        nanosleep(&ts, NULL);
    }
    (void)kill(-pid, SIGKILL);
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
}

static void stop_voice_preview(player_app *app) {
    if (app->voice_preview.pid > 0) {
        end_preview_group(app);
        app->needs_redraw = true;
    }
    if (app->voice_preview.stderr_fd >= 0) {
        close(app->voice_preview.stderr_fd);
        app->voice_preview.stderr_fd = -1;
    }
    app->voice_preview.stderr_len = 0U;
    app->voice_preview.stderr_buf[0] = '\0';
    app->voice_preview.voice_id[0] = '\0';
}

static void start_voice_preview(player_app *app, const char *family_id, const char *voice_id) {
    if (family_id == NULL || family_id[0] == '\0' || voice_id == NULL || voice_id[0] == '\0') {
        return;
    }
    stop_voice_preview(app);

    int errpipe[2] = {-1, -1};
    bool has_pipe = (pipe2(errpipe, O_CLOEXEC) == 0);
    pid_t pid = fork();
    if (pid < 0) {
        if (has_pipe) {
            close(errpipe[0]);
            close(errpipe[1]);
        }
        return;
    }
    if (pid == 0) {
        (void)setpgid(0, 0);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            (void)dup2(devnull, STDOUT_FILENO);
            if (!has_pipe) {
                (void)dup2(devnull, STDERR_FILENO);
            }
            if (devnull > 2) {
                close(devnull);
            }
        }
        if (has_pipe) {
            close(errpipe[0]);
            (void)dup2(errpipe[1], STDERR_FILENO);
            if (errpipe[1] > 2) {
                close(errpipe[1]);
            }
        }
        char bin_buf[256];
        char fam_buf[48];
        char vox_buf[FARI_VOICE_ID_BYTES];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        snprintf(fam_buf, sizeof fam_buf, "%s", family_id);
        snprintf(vox_buf, sizeof vox_buf, "%s", voice_id);
        char arg_voices[] = "voices";
        char arg_preview[] = "preview";
        char *argv[] = {bin_buf, arg_voices, arg_preview, fam_buf, vox_buf, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    if (has_pipe) {
        close(errpipe[1]);
        set_fd_nonblock(errpipe[0]);
        app->voice_preview.stderr_fd = errpipe[0];
    }
    (void)setpgid(pid, pid);
    app->voice_preview.pid = pid;
    snprintf(app->voice_preview.voice_id, sizeof app->voice_preview.voice_id, "%s", voice_id);
    app->needs_redraw = true;
}

static void poll_voice_preview(player_app *app) {
    drain_preview_stderr(app);
    if (app->voice_preview.pid <= 0) {
        return;
    }
    int st = 0;
    pid_t r = waitpid(app->voice_preview.pid, &st, WNOHANG);
    if (r == app->voice_preview.pid || (r < 0 && errno != EINTR)) {
        drain_preview_stderr(app);
        if (app->voice_preview.stderr_fd >= 0) {
            close(app->voice_preview.stderr_fd);
            app->voice_preview.stderr_fd = -1;
        }
        if (r == app->voice_preview.pid && (!WIFEXITED(st) || WEXITSTATUS(st) != 0)) {
            snprintf(app->settings_err_key, sizeof app->settings_err_key, "cast.preview");
            trim_error_line(app->settings_err_msg, sizeof app->settings_err_msg, app->voice_preview.stderr_buf,
                            app->voice_preview.stderr_len);
            if (app->settings_err_msg[0] == '\0') {
                snprintf(app->settings_err_msg, sizeof app->settings_err_msg, "Could not preview voice");
            }
        } else if (strcmp(app->settings_err_key, "cast.preview") == 0) {
            app->settings_err_key[0] = '\0';
            app->settings_err_msg[0] = '\0';
        }
        app->voice_preview.pid = -1;
        app->voice_preview.voice_id[0] = '\0';
        app->needs_redraw = true;
    }
}

static void stop_provider_fetch(player_app *app) {
    if (app->providers.pid > 0) {
        (void)kill(app->providers.pid, SIGTERM);
        int st = 0;
        while (waitpid(app->providers.pid, &st, 0) < 0 && errno == EINTR) {
        }
        app->providers.pid = -1;
    }
    if (app->providers.stdout_fd >= 0) {
        close(app->providers.stdout_fd);
        app->providers.stdout_fd = -1;
    }
    if (app->providers.stderr_fd >= 0) {
        close(app->providers.stderr_fd);
        app->providers.stderr_fd = -1;
    }
    free(app->providers.buf);
    app->providers.buf = NULL;
    app->providers.len = 0U;
    app->providers.cap = 0U;
    app->providers.err_len = 0U;
    app->providers.err_buf[0] = '\0';
}

static void start_provider_fetch(player_app *app, const char *model) {
    stop_provider_fetch(app);
    app->providers.count = 0U;
    app->providers.model[0] = '\0';
    if (model == NULL || model[0] == '\0') {
        app->providers.state = PROVIDERS_IDLE;
        return;
    }
    snprintf(app->providers.model, sizeof app->providers.model, "%s", model);
    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (pipe2(outp, O_CLOEXEC) != 0) {
        app->providers.state = PROVIDERS_ERROR;
        snprintf(app->providers.err_buf, sizeof app->providers.err_buf, "Could not start provider lookup");
        return;
    }
    if (pipe2(errp, O_CLOEXEC) != 0) {
        close(outp[0]);
        close(outp[1]);
        app->providers.state = PROVIDERS_ERROR;
        snprintf(app->providers.err_buf, sizeof app->providers.err_buf, "Could not start provider lookup");
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        app->providers.state = PROVIDERS_ERROR;
        snprintf(app->providers.err_buf, sizeof app->providers.err_buf, "Could not start provider lookup");
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char a1[] = "prep";
        char a2[] = "providers";
        char a3[96];
        snprintf(a3, sizeof a3, "%s", app->providers.model);
        char a4[] = "--json";
        char *argv[] = {bin_buf, a1, a2, a3, a4, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    app->providers.pid = pid;
    app->providers.stdout_fd = outp[0];
    app->providers.stderr_fd = errp[0];
    app->providers.state = PROVIDERS_LOADING;
    app->needs_redraw = true;
}

static void poll_provider_fetch(player_app *app) {
    if (app->providers.stdout_fd >= 0) {
        char tmp[2048];
        for (;;) {
            ssize_t r = read(app->providers.stdout_fd, tmp, sizeof tmp);
            if (r > 0) {
                if (app->providers.len + (size_t)r + 1U > app->providers.cap) {
                    size_t next_cap = (app->providers.cap == 0U) ? 8192U : (app->providers.cap * 2U);
                    while (next_cap < app->providers.len + (size_t)r + 1U) {
                        next_cap *= 2U;
                    }
                    if (next_cap <= 512U * 1024U) {
                        char *nb = realloc(app->providers.buf, next_cap);
                        if (nb != NULL) {
                            app->providers.buf = nb;
                            app->providers.cap = next_cap;
                        }
                    }
                }
                if (app->providers.buf != NULL && app->providers.len + (size_t)r + 1U <= app->providers.cap) {
                    memcpy(app->providers.buf + app->providers.len, tmp, (size_t)r);
                    app->providers.len += (size_t)r;
                    app->providers.buf[app->providers.len] = '\0';
                }
                continue;
            }
            if (r == 0) {
                close(app->providers.stdout_fd);
                app->providers.stdout_fd = -1;
            }
            break;
        }
    }
    if (app->providers.stderr_fd >= 0) {
        for (;;) {
            size_t rem = sizeof app->providers.err_buf - 1U - app->providers.err_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(app->providers.stderr_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(app->providers.stderr_fd);
                        app->providers.stderr_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(app->providers.stderr_fd, app->providers.err_buf + app->providers.err_len, rem);
            if (r > 0) {
                app->providers.err_len += (size_t)r;
                app->providers.err_buf[app->providers.err_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(app->providers.stderr_fd);
                app->providers.stderr_fd = -1;
            }
            break;
        }
    }
    if (app->providers.pid > 0) {
        int st = 0;
        pid_t want_pid = app->providers.pid;
        pid_t r = waitpid(want_pid, &st, WNOHANG);
        if (r == want_pid || (r < 0 && errno != EINTR)) {
            app->providers.pid = -1;
            if (app->providers.stdout_fd >= 0) {
                /* Drain any bytes left in the pipe after exit. */
                char tmp[2048];
                for (;;) {
                    ssize_t rd = read(app->providers.stdout_fd, tmp, sizeof tmp);
                    if (rd <= 0) {
                        break;
                    }
                    if (app->providers.len + (size_t)rd + 1U > app->providers.cap) {
                        size_t nc = (app->providers.cap == 0U) ? 8192U : (app->providers.cap * 2U);
                        while (nc < app->providers.len + (size_t)rd + 1U) {
                            nc *= 2U;
                        }
                        if (nc <= 512U * 1024U) {
                            char *nb = realloc(app->providers.buf, nc);
                            if (nb != NULL) {
                                app->providers.buf = nb;
                                app->providers.cap = nc;
                            }
                        }
                    }
                    if (app->providers.buf != NULL && app->providers.len + (size_t)rd + 1U <= app->providers.cap) {
                        memcpy(app->providers.buf + app->providers.len, tmp, (size_t)rd);
                        app->providers.len += (size_t)rd;
                        app->providers.buf[app->providers.len] = '\0';
                    }
                }
                close(app->providers.stdout_fd);
                app->providers.stdout_fd = -1;
            }
            if (app->providers.stderr_fd >= 0) {
                close(app->providers.stderr_fd);
                app->providers.stderr_fd = -1;
            }
            if (r == want_pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && app->providers.buf != NULL &&
                fari_providers_parse_json(app->providers.buf, app->providers.items,
                                          (size_t)FARI_MAX_OPENROUTER_PROVIDERS, &app->providers.count)) {
                app->providers.state = PROVIDERS_READY;
            } else {
                app->providers.state = PROVIDERS_ERROR;
                char clean[256] = "";
                trim_error_line(clean, sizeof clean, app->providers.err_buf, app->providers.err_len);
                snprintf(app->providers.err_buf, sizeof app->providers.err_buf, "%s",
                         clean[0] != '\0' ? clean : "Could not load providers");
            }
            free(app->providers.buf);
            app->providers.buf = NULL;
            app->providers.len = 0U;
            app->providers.cap = 0U;
            app->needs_redraw = true;
        }
    }
}

static void key_set_status(player_app *app, const char *msg, bool is_error) {
    snprintf(app->key_status_msg, sizeof app->key_status_msg, "%s", (msg != NULL) ? msg : "");
    app->key_status_is_error = is_error;
    app->needs_redraw = true;
}

static void stop_key_browse_slot(key_browse_fetch *kb) {
    if (kb->pid > 0) {
        (void)kill(kb->pid, SIGTERM);
        int st = 0;
        while (waitpid(kb->pid, &st, 0) < 0 && errno == EINTR) {
        }
        kb->pid = -1;
    }
    if (kb->stdout_fd >= 0) {
        close(kb->stdout_fd);
        kb->stdout_fd = -1;
    }
    if (kb->stderr_fd >= 0) {
        close(kb->stderr_fd);
        kb->stderr_fd = -1;
    }
    free(kb->buf);
    kb->buf = NULL;
    kb->len = 0U;
    kb->cap = 0U;
    kb->err_len = 0U;
    kb->err_buf[0] = '\0';
}

static void stop_key_browse_all(player_app *app) {
    for (int i = 0; i < 2; ++i) {
        stop_key_browse_slot(&app->key_browse[i]);
        app->key_browse[i].state = FARI_KEY_BROWSE_IDLE;
        app->key_browse[i].count = 0U;
    }
}

static void start_key_browse_slot(player_app *app, fari_key_store_kind kind) {
    key_browse_fetch *kb = &app->key_browse[kind == FARI_KEY_STORE_RBW ? 1 : 0];
    stop_key_browse_slot(kb);
    kb->count = 0U;
    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (pipe2(outp, O_CLOEXEC) != 0) {
        kb->state = FARI_KEY_BROWSE_ERROR;
        snprintf(kb->err_buf, sizeof kb->err_buf, "Could not start store lookup");
        return;
    }
    if (pipe2(errp, O_CLOEXEC) != 0) {
        close(outp[0]);
        close(outp[1]);
        kb->state = FARI_KEY_BROWSE_ERROR;
        snprintf(kb->err_buf, sizeof kb->err_buf, "Could not start store lookup");
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        kb->state = FARI_KEY_BROWSE_ERROR;
        snprintf(kb->err_buf, sizeof kb->err_buf, "Could not start store lookup");
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char a1[] = "keys";
        char a2[] = "browse";
        char a3[16];
        snprintf(a3, sizeof a3, "%s", (kind == FARI_KEY_STORE_RBW) ? "rbw" : "pass");
        char a4[] = "--json";
        char *argv[] = {bin_buf, a1, a2, a3, a4, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    kb->pid = pid;
    kb->stdout_fd = outp[0];
    kb->stderr_fd = errp[0];
    kb->state = FARI_KEY_BROWSE_LOADING;
    app->needs_redraw = true;
}

static void start_key_browse_all(player_app *app) {
    start_key_browse_slot(app, FARI_KEY_STORE_PASS);
    start_key_browse_slot(app, FARI_KEY_STORE_RBW);
}

static void append_grow_buf(char **buf, size_t *len, size_t *cap, const char *data, size_t n, size_t max_cap) {
    if (*len + n + 1U > *cap) {
        size_t nc = (*cap == 0U) ? 8192U : (*cap * 2U);
        while (nc < *len + n + 1U) {
            nc *= 2U;
        }
        if (nc <= max_cap) {
            char *nb = realloc(*buf, nc);
            if (nb != NULL) {
                *buf = nb;
                *cap = nc;
            }
        }
    }
    if (*buf != NULL && *len + n + 1U <= *cap) {
        memcpy(*buf + *len, data, n);
        *len += n;
        (*buf)[*len] = '\0';
    }
}

static void poll_key_browse(player_app *app) {
    for (int i = 0; i < 2; ++i) {
        key_browse_fetch *kb = &app->key_browse[i];
        if (kb->stdout_fd >= 0) {
            char tmp[2048];
            for (;;) {
                ssize_t r = read(kb->stdout_fd, tmp, sizeof tmp);
                if (r > 0) {
                    append_grow_buf(&kb->buf, &kb->len, &kb->cap, tmp, (size_t)r, 512U * 1024U);
                    continue;
                }
                if (r == 0) {
                    close(kb->stdout_fd);
                    kb->stdout_fd = -1;
                }
                break;
            }
        }
        if (kb->stderr_fd >= 0) {
            for (;;) {
                size_t rem = sizeof kb->err_buf - 1U - kb->err_len;
                if (rem == 0U) {
                    char discard[128];
                    ssize_t r = read(kb->stderr_fd, discard, sizeof discard);
                    if (r <= 0) {
                        if (r == 0) {
                            close(kb->stderr_fd);
                            kb->stderr_fd = -1;
                        }
                        break;
                    }
                    continue;
                }
                ssize_t r = read(kb->stderr_fd, kb->err_buf + kb->err_len, rem);
                if (r > 0) {
                    kb->err_len += (size_t)r;
                    kb->err_buf[kb->err_len] = '\0';
                    continue;
                }
                if (r == 0) {
                    close(kb->stderr_fd);
                    kb->stderr_fd = -1;
                }
                break;
            }
        }
        if (kb->pid > 0) {
            int st = 0;
            pid_t want = kb->pid;
            pid_t r = waitpid(want, &st, WNOHANG);
            if (r == want || (r < 0 && errno != EINTR)) {
                kb->pid = -1;
                if (kb->stdout_fd >= 0) {
                    char tmp[2048];
                    for (;;) {
                        ssize_t rd = read(kb->stdout_fd, tmp, sizeof tmp);
                        if (rd <= 0) {
                            break;
                        }
                        append_grow_buf(&kb->buf, &kb->len, &kb->cap, tmp, (size_t)rd, 512U * 1024U);
                    }
                    close(kb->stdout_fd);
                    kb->stdout_fd = -1;
                }
                if (kb->stderr_fd >= 0) {
                    close(kb->stderr_fd);
                    kb->stderr_fd = -1;
                }
                char status_str[32] = "";
                char perr[192] = "";
                if (r == want && WIFEXITED(st) && WEXITSTATUS(st) == 0 && kb->buf != NULL &&
                    fari_key_browse_parse_json(kb->buf, status_str, sizeof status_str, kb->entries,
                                               (size_t)FARI_MAX_KEY_BROWSE_ENTRIES, &kb->count, perr, sizeof perr)) {
                    if (strcmp(status_str, "absent") == 0) {
                        kb->state = FARI_KEY_BROWSE_ABSENT;
                        if (i == 1 && app->settings_key_store_tab == FARI_KEY_STORE_RBW) {
                            app->settings_key_store_tab = FARI_KEY_STORE_PASS;
                            app->settings_key_store_scroll = 0.0f;
                        }
                    } else if (strcmp(status_str, "locked") == 0) {
                        kb->state = FARI_KEY_BROWSE_LOCKED;
                    } else if (strcmp(status_str, "unlocked") == 0) {
                        kb->state = FARI_KEY_BROWSE_UNLOCKED;
                    } else if (strcmp(status_str, "error") == 0) {
                        kb->state = FARI_KEY_BROWSE_ERROR;
                        snprintf(kb->err_buf, sizeof kb->err_buf, "%s",
                                 perr[0] != '\0' ? perr : "Store unavailable");
                    } else {
                        kb->state = FARI_KEY_BROWSE_AVAILABLE;
                    }
                } else {
                    kb->state = FARI_KEY_BROWSE_ERROR;
                    char clean[256] = "";
                    trim_error_line(clean, sizeof clean, kb->err_buf, kb->err_len);
                    snprintf(kb->err_buf, sizeof kb->err_buf, "%s",
                             clean[0] != '\0' ? clean : (perr[0] != '\0' ? perr : "Could not list store entries"));
                }
                free(kb->buf);
                kb->buf = NULL;
                kb->len = 0U;
                kb->cap = 0U;
                app->needs_redraw = true;
            }
        }
    }
}

static void key_action_wipe_stdin(key_action_job *ka) {
    if (ka->stdin_buf != NULL) {
        ush_secure_zero(ka->stdin_buf, ka->stdin_len);
        free(ka->stdin_buf);
        ka->stdin_buf = NULL;
    }
    ka->stdin_len = 0U;
    ka->stdin_off = 0U;
    if (ka->stdin_fd >= 0) {
        close(ka->stdin_fd);
        ka->stdin_fd = -1;
    }
}

static void stop_key_action(player_app *app) {
    key_action_job *ka = &app->key_action;
    key_action_wipe_stdin(ka);
    if (ka->pid > 0) {
        (void)kill(ka->pid, SIGTERM);
        int st = 0;
        while (waitpid(ka->pid, &st, 0) < 0 && errno == EINTR) {
        }
        ka->pid = -1;
    }
    if (ka->stdout_fd >= 0) {
        close(ka->stdout_fd);
        ka->stdout_fd = -1;
    }
    if (ka->stderr_fd >= 0) {
        close(ka->stderr_fd);
        ka->stderr_fd = -1;
    }
    free(ka->buf);
    ka->buf = NULL;
    ka->len = 0U;
    ka->cap = 0U;
    ka->err_len = 0U;
    ka->err_buf[0] = '\0';
}

static void flush_key_action_stdin(key_action_job *ka) {
    while (ka->stdin_fd >= 0 && ka->stdin_buf != NULL && ka->stdin_off < ka->stdin_len) {
        ssize_t nw = write(ka->stdin_fd, ka->stdin_buf + ka->stdin_off, ka->stdin_len - ka->stdin_off);
        if (nw > 0) {
            ka->stdin_off += (size_t)nw;
            continue;
        }
        if (nw < 0 && errno == EINTR) {
            continue;
        }
        if (nw < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            return;
        }
        key_action_wipe_stdin(ka);
        return;
    }
    if (ka->stdin_fd >= 0 && ka->stdin_off >= ka->stdin_len) {
        key_action_wipe_stdin(ka);
    }
}

static void start_key_action_argv(player_app *app, char *const argv[], const char *provider, const char *ok_msg,
                                  char *stdin_secret, size_t stdin_len) {
    key_action_job *ka = &app->key_action;
    if (ka->pid > 0) {
        if (stdin_secret != NULL) {
            ush_secure_zero(stdin_secret, stdin_len);
            free(stdin_secret);
        }
        key_set_status(app, "Please wait for the previous key update", true);
        return;
    }
    stop_key_action(app);
    int inp[2] = {-1, -1};
    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (stdin_secret != NULL && pipe2(inp, O_CLOEXEC) != 0) {
        ush_secure_zero(stdin_secret, stdin_len);
        free(stdin_secret);
        key_set_status(app, "Could not open secret pipe", true);
        return;
    }
    if (pipe2(outp, O_CLOEXEC) != 0 || pipe2(errp, O_CLOEXEC) != 0) {
        if (inp[0] >= 0) {
            close(inp[0]);
            close(inp[1]);
        }
        if (outp[0] >= 0) {
            close(outp[0]);
            close(outp[1]);
        }
        if (errp[0] >= 0) {
            close(errp[0]);
            close(errp[1]);
        }
        if (stdin_secret != NULL) {
            ush_secure_zero(stdin_secret, stdin_len);
            free(stdin_secret);
        }
        key_set_status(app, "Could not start fari keys command", true);
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        if (inp[0] >= 0) {
            close(inp[0]);
            close(inp[1]);
        }
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        if (stdin_secret != NULL) {
            ush_secure_zero(stdin_secret, stdin_len);
            free(stdin_secret);
        }
        key_set_status(app, "Could not start fari keys command", true);
        return;
    }
    if (pid == 0) {
        if (inp[0] >= 0) {
            close(inp[1]);
            (void)dup2(inp[0], STDIN_FILENO);
            if (inp[0] > 2) {
                close(inp[0]);
            }
        } else {
            int devnull = open("/dev/null", O_RDONLY);
            if (devnull >= 0) {
                (void)dup2(devnull, STDIN_FILENO);
                if (devnull > 2) {
                    close(devnull);
                }
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        execvp(argv[0], argv);
        _exit(127);
    }
    if (inp[0] >= 0) {
        close(inp[0]);
        set_fd_nonblock(inp[1]);
        ka->stdin_fd = inp[1];
        ka->stdin_buf = stdin_secret;
        ka->stdin_len = stdin_len;
        ka->stdin_off = 0U;
    } else if (stdin_secret != NULL) {
        ush_secure_zero(stdin_secret, stdin_len);
        free(stdin_secret);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    ka->pid = pid;
    ka->stdout_fd = outp[0];
    ka->stderr_fd = errp[0];
    snprintf(ka->provider, sizeof ka->provider, "%s", (provider != NULL) ? provider : "");
    snprintf(ka->ok_msg, sizeof ka->ok_msg, "%s", (ok_msg != NULL) ? ok_msg : "Updated key");
    key_set_status(app, "Updating...", false);
    flush_key_action_stdin(ka);
}

static void key_action_paste_keyring(player_app *app) {
    if (app->settings_key_idx < 0 || (size_t)app->settings_key_idx >= app->catalog.key_count) {
        return;
    }
    if (app->clip_ops.get_text == NULL) {
        key_set_status(app, "Clipboard is unavailable", true);
        return;
    }
    char *clip = NULL;
    size_t clip_len = 0U;
    ush_status st = app->clip_ops.get_text(app->clip_ops.userdata, &clip, &clip_len);
    if (st != USH_OK || clip == NULL) {
        if (clip != NULL) {
            ush_secure_zero(clip, clip_len);
            if (app->clip_ops.free_text != NULL) {
                app->clip_ops.free_text(app->clip_ops.userdata, clip);
            }
        }
        key_set_status(app, "Clipboard is empty", true);
        return;
    }
    size_t start = 0U;
    size_t end = clip_len;
    while (start < end && (clip[start] == ' ' || clip[start] == '\t' || clip[start] == '\r' || clip[start] == '\n')) {
        ++start;
    }
    while (end > start &&
           (clip[end - 1U] == ' ' || clip[end - 1U] == '\t' || clip[end - 1U] == '\r' || clip[end - 1U] == '\n')) {
        --end;
    }
    size_t tlen = end - start;
    if (tlen == 0U || tlen > 16384U) {
        ush_secure_zero(clip, clip_len);
        if (app->clip_ops.free_text != NULL) {
            app->clip_ops.free_text(app->clip_ops.userdata, clip);
        }
        key_set_status(app, tlen == 0U ? "Clipboard is empty" : "Clipboard text is too long", true);
        return;
    }
    char *secret = malloc(tlen + 1U);
    if (secret == NULL) {
        ush_secure_zero(clip, clip_len);
        if (app->clip_ops.free_text != NULL) {
            app->clip_ops.free_text(app->clip_ops.userdata, clip);
        }
        key_set_status(app, "Out of memory", true);
        return;
    }
    memcpy(secret, clip + start, tlen);
    secret[tlen] = '\n';
    ush_secure_zero(clip, clip_len);
    if (app->clip_ops.free_text != NULL) {
        app->clip_ops.free_text(app->clip_ops.userdata, clip);
    }
    char bin_buf[256];
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    char a1[] = "keys";
    char a2[] = "set";
    char prov[32];
    snprintf(prov, sizeof prov, "%s", app->catalog.keys[app->settings_key_idx].provider);
    char a4[] = "--keyring";
    char a5[] = "--stdin";
    char a6[] = "--json";
    char *argv[] = {bin_buf, a1, a2, prov, a4, a5, a6, NULL};
    start_key_action_argv(app, argv, prov, "Saved to keyring", secret, tlen + 1U);
}

static void key_action_bind_store_entry(player_app *app, fari_key_store_kind kind, const char *entry_id) {
    if (app->settings_key_idx < 0 || (size_t)app->settings_key_idx >= app->catalog.key_count || entry_id == NULL ||
        entry_id[0] == '\0') {
        return;
    }
    char bin_buf[256];
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    char a1[] = "keys";
    char a2[] = "set";
    char prov[32];
    snprintf(prov, sizeof prov, "%s", app->catalog.keys[app->settings_key_idx].provider);
    char flag[16];
    snprintf(flag, sizeof flag, "%s", (kind == FARI_KEY_STORE_RBW) ? "--rbw" : "--pass");
    char id_buf[128];
    snprintf(id_buf, sizeof id_buf, "%s", entry_id);
    char a6[] = "--json";
    char *argv[] = {bin_buf, a1, a2, prov, flag, id_buf, a6, NULL};
    start_key_action_argv(app, argv, prov, (kind == FARI_KEY_STORE_RBW) ? "Bound Bitwarden entry" : "Bound pass entry",
                          NULL, 0U);
}

static void key_action_set_tier(player_app *app, int32_t tier_idx) {
    if (app->settings_key_idx < 0 || (size_t)app->settings_key_idx >= app->catalog.key_count || tier_idx < 0 ||
        tier_idx >= 2 || !fari_key_tier_applicable(&app->catalog.keys[app->settings_key_idx])) {
        return;
    }
    static const char *const tier_vals[2] = {"free", "paid"};
    char bin_buf[256];
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    char a1[] = "keys";
    char a2[] = "tier";
    char prov[32];
    snprintf(prov, sizeof prov, "%s", app->catalog.keys[app->settings_key_idx].provider);
    char tier_buf[24];
    snprintf(tier_buf, sizeof tier_buf, "%s", tier_vals[tier_idx]);
    char a5[] = "--json";
    char *argv[] = {bin_buf, a1, a2, prov, tier_buf, a5, NULL};
    start_key_action_argv(app, argv, prov, "Updated tier", NULL, 0U);
}

static void key_action_unbind(player_app *app) {
    if (app->settings_key_idx < 0 || (size_t)app->settings_key_idx >= app->catalog.key_count) {
        return;
    }
    const fari_key_record *key = &app->catalog.keys[app->settings_key_idx];
    if (!fari_key_can_unbind(key)) {
        return;
    }
    bool del_kr = (strcmp(key->source_kind, "keyring") == 0);
    char bin_buf[256];
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    char a1[] = "keys";
    char a2[] = "unset";
    char prov[32];
    snprintf(prov, sizeof prov, "%s", key->provider);
    char a4[] = "--delete-keyring";
    char a5[] = "--json";
    char *argv_del[] = {bin_buf, a1, a2, prov, a4, a5, NULL};
    char *argv_keep[] = {bin_buf, a1, a2, prov, a5, NULL};
    start_key_action_argv(app, del_kr ? argv_del : argv_keep, prov,
                          del_kr ? "Deleted from keyring and unbound" : "Unbound key", NULL, 0U);
}

static void poll_key_action(player_app *app) {
    key_action_job *ka = &app->key_action;
    if (ka->stdin_fd >= 0) {
        flush_key_action_stdin(ka);
    }
    if (ka->stdout_fd >= 0) {
        char tmp[1024];
        for (;;) {
            ssize_t r = read(ka->stdout_fd, tmp, sizeof tmp);
            if (r > 0) {
                append_grow_buf(&ka->buf, &ka->len, &ka->cap, tmp, (size_t)r, 128U * 1024U);
                continue;
            }
            if (r == 0) {
                close(ka->stdout_fd);
                ka->stdout_fd = -1;
            }
            break;
        }
    }
    if (ka->stderr_fd >= 0) {
        for (;;) {
            size_t rem = sizeof ka->err_buf - 1U - ka->err_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(ka->stderr_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(ka->stderr_fd);
                        ka->stderr_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(ka->stderr_fd, ka->err_buf + ka->err_len, rem);
            if (r > 0) {
                ka->err_len += (size_t)r;
                ka->err_buf[ka->err_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(ka->stderr_fd);
                ka->stderr_fd = -1;
            }
            break;
        }
    }
    if (ka->pid > 0) {
        int st = 0;
        pid_t want = ka->pid;
        pid_t r = waitpid(want, &st, WNOHANG);
        if (r == want || (r < 0 && errno != EINTR)) {
            ka->pid = -1;
            key_action_wipe_stdin(ka);
            if (ka->stdout_fd >= 0) {
                char tmp[1024];
                for (;;) {
                    ssize_t rd = read(ka->stdout_fd, tmp, sizeof tmp);
                    if (rd <= 0) {
                        break;
                    }
                    append_grow_buf(&ka->buf, &ka->len, &ka->cap, tmp, (size_t)rd, 128U * 1024U);
                }
                close(ka->stdout_fd);
                ka->stdout_fd = -1;
            }
            if (ka->stderr_fd >= 0) {
                close(ka->stderr_fd);
                ka->stderr_fd = -1;
            }
            if (r == want && WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                key_set_status(app, ka->ok_msg, false);
                app->last_catalog_refresh_ms = mono_ms();
                (void)start_catalog_refresh(app, true);
            } else {
                char emsg[192] = "";
                if (ka->buf != NULL && ka->len > 0U) {
                    char perr[192] = "";
                    (void)fari_key_browse_parse_json(ka->buf, NULL, 0U, NULL, 0U, NULL, perr, sizeof perr);
                    if (perr[0] != '\0') {
                        snprintf(emsg, sizeof emsg, "%s", perr);
                    }
                }
                if (emsg[0] == '\0') {
                    trim_error_line(emsg, sizeof emsg, ka->err_buf, ka->err_len);
                }
                key_set_status(app, emsg[0] != '\0' ? emsg : "Could not update key", true);
            }
            free(ka->buf);
            ka->buf = NULL;
            ka->len = 0U;
            ka->cap = 0U;
            ka->err_len = 0U;
            ka->err_buf[0] = '\0';
        }
    }
}

static const char *providers_state_name(providers_state st) {
    switch (st) {
    case PROVIDERS_IDLE:
        return "idle";
    case PROVIDERS_LOADING:
        return "loading";
    case PROVIDERS_READY:
        return "ready";
    case PROVIDERS_ERROR:
        return "error";
    }
    return "idle";
}

static const char *storage_state_name(storage_state st) {
    switch (st) {
    case STORAGE_IDLE:
        return "idle";
    case STORAGE_LOADING:
        return "loading";
    case STORAGE_READY:
        return "ready";
    case STORAGE_ERROR:
        return "error";
    }
    return "idle";
}

static int32_t storage_prune_stepper_days(const player_app *app) {
    if (app->catalog.settings.library_prune_audio_days.value > 0) {
        return fari_prune_days_clamp(app->catalog.settings.library_prune_audio_days.value);
    }
    if (app->state_store.prune_audio_days_last >= (int32_t)FARI_PRUNE_DAYS_MIN) {
        return fari_prune_days_clamp(app->state_store.prune_audio_days_last);
    }
    return (int32_t)FARI_PRUNE_DAYS_DEFAULT;
}

static void stop_storage_fetch(player_app *app) {
    if (app->storage.pid > 0) {
        (void)kill(app->storage.pid, SIGTERM);
        int st = 0;
        while (waitpid(app->storage.pid, &st, 0) < 0 && errno == EINTR) {
        }
        app->storage.pid = -1;
    }
    if (app->storage.stdout_fd >= 0) {
        close(app->storage.stdout_fd);
        app->storage.stdout_fd = -1;
    }
    if (app->storage.stderr_fd >= 0) {
        close(app->storage.stderr_fd);
        app->storage.stderr_fd = -1;
    }
    free(app->storage.buf);
    app->storage.buf = NULL;
    app->storage.len = 0U;
    app->storage.cap = 0U;
}

static void start_storage_fetch(player_app *app) {
    if (app->storage.pid > 0) {
        return; /* Never repeat while a fetch is already in flight. */
    }
    if (app->storage.stdout_fd >= 0) {
        close(app->storage.stdout_fd);
        app->storage.stdout_fd = -1;
    }
    if (app->storage.stderr_fd >= 0) {
        close(app->storage.stderr_fd);
        app->storage.stderr_fd = -1;
    }
    free(app->storage.buf);
    app->storage.buf = NULL;
    app->storage.len = 0U;
    app->storage.cap = 0U;
    app->storage.err_len = 0U;
    app->storage.err_buf[0] = '\0';

    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (pipe2(outp, O_CLOEXEC) != 0) {
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not start storage lookup");
        app->needs_redraw = true;
        return;
    }
    if (pipe2(errp, O_CLOEXEC) != 0) {
        close(outp[0]);
        close(outp[1]);
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not start storage lookup");
        app->needs_redraw = true;
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not start storage lookup");
        app->needs_redraw = true;
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char a1[] = "storage";
        char a2[] = "--json";
        char *argv[] = {bin_buf, a1, a2, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    app->storage.pid = pid;
    app->storage.stdout_fd = outp[0];
    app->storage.stderr_fd = errp[0];
    app->storage.state = STORAGE_LOADING;
    app->needs_redraw = true;
}

static void poll_storage_fetch(player_app *app) {
    if (app->storage.stdout_fd >= 0) {
        char tmp[2048];
        for (;;) {
            ssize_t r = read(app->storage.stdout_fd, tmp, sizeof tmp);
            if (r > 0) {
                if (app->storage.len + (size_t)r + 1U > app->storage.cap) {
                    size_t next_cap = (app->storage.cap == 0U) ? 4096U : (app->storage.cap * 2U);
                    while (next_cap < app->storage.len + (size_t)r + 1U) {
                        next_cap *= 2U;
                    }
                    if (next_cap <= 256U * 1024U) {
                        char *nb = realloc(app->storage.buf, next_cap);
                        if (nb != NULL) {
                            app->storage.buf = nb;
                            app->storage.cap = next_cap;
                        }
                    }
                }
                if (app->storage.buf != NULL && app->storage.len + (size_t)r + 1U <= app->storage.cap) {
                    memcpy(app->storage.buf + app->storage.len, tmp, (size_t)r);
                    app->storage.len += (size_t)r;
                    app->storage.buf[app->storage.len] = '\0';
                }
                continue;
            }
            if (r == 0) {
                close(app->storage.stdout_fd);
                app->storage.stdout_fd = -1;
            }
            break;
        }
    }
    if (app->storage.stderr_fd >= 0) {
        for (;;) {
            size_t rem = sizeof app->storage.err_buf - 1U - app->storage.err_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(app->storage.stderr_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(app->storage.stderr_fd);
                        app->storage.stderr_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(app->storage.stderr_fd, app->storage.err_buf + app->storage.err_len, rem);
            if (r > 0) {
                app->storage.err_len += (size_t)r;
                app->storage.err_buf[app->storage.err_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(app->storage.stderr_fd);
                app->storage.stderr_fd = -1;
            }
            break;
        }
    }
    if (app->storage.pid > 0) {
        int st = 0;
        pid_t want_pid = app->storage.pid;
        pid_t r = waitpid(want_pid, &st, WNOHANG);
        if (r == want_pid || (r < 0 && errno != EINTR)) {
            app->storage.pid = -1;
            if (app->storage.stdout_fd >= 0) {
                char tmp[2048];
                for (;;) {
                    ssize_t rd = read(app->storage.stdout_fd, tmp, sizeof tmp);
                    if (rd <= 0) {
                        break;
                    }
                    if (app->storage.len + (size_t)rd + 1U > app->storage.cap) {
                        size_t nc = (app->storage.cap == 0U) ? 4096U : (app->storage.cap * 2U);
                        while (nc < app->storage.len + (size_t)rd + 1U) {
                            nc *= 2U;
                        }
                        if (nc <= 256U * 1024U) {
                            char *nb = realloc(app->storage.buf, nc);
                            if (nb != NULL) {
                                app->storage.buf = nb;
                                app->storage.cap = nc;
                            }
                        }
                    }
                    if (app->storage.buf != NULL && app->storage.len + (size_t)rd + 1U <= app->storage.cap) {
                        memcpy(app->storage.buf + app->storage.len, tmp, (size_t)rd);
                        app->storage.len += (size_t)rd;
                        app->storage.buf[app->storage.len] = '\0';
                    }
                }
                close(app->storage.stdout_fd);
                app->storage.stdout_fd = -1;
            }
            if (app->storage.stderr_fd >= 0) {
                close(app->storage.stderr_fd);
                app->storage.stderr_fd = -1;
            }
            fari_storage_info parsed = {0};
            char parse_err[256] = "";
            if (r == want_pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && app->storage.buf != NULL &&
                fari_storage_parse_json(app->storage.buf, &parsed, parse_err, sizeof parse_err)) {
                app->storage.info = parsed;
                app->storage.has_data = true;
                app->storage.state = STORAGE_READY;
                app->storage.err_buf[0] = '\0';
                app->storage.err_len = 0U;
                if (parsed.prune_audio_days > 0) {
                    app->state_store.prune_audio_days_last = fari_prune_days_clamp(parsed.prune_audio_days);
                }
            } else {
                if (app->storage.buf != NULL && parse_err[0] == '\0') {
                    (void)fari_storage_parse_json(app->storage.buf, &parsed, parse_err, sizeof parse_err);
                }
                app->storage.state = STORAGE_ERROR;
                char clean[256] = "";
                if (parse_err[0] != '\0') {
                    snprintf(clean, sizeof clean, "%s", parse_err);
                } else {
                    trim_error_line(clean, sizeof clean, app->storage.err_buf, app->storage.err_len);
                }
                snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "%s",
                         clean[0] != '\0' ? clean : "Could not load storage usage");
            }
            free(app->storage.buf);
            app->storage.buf = NULL;
            app->storage.len = 0U;
            app->storage.cap = 0U;
            app->needs_redraw = true;
        }
    }
}

static void compose_fit_height(player_app *app, bool animate);

static const char *recent_state_name(recent_fetch_state st) {
    switch (st) {
    case RECENT_LOADING:
        return "loading";
    case RECENT_READY:
        return "ready";
    case RECENT_ERROR:
        return "error";
    case RECENT_IDLE:
    default:
        return "idle";
    }
}

static void stop_recent_fetch(player_app *app) {
    if (app->recent_fetch.pid > 0) {
        (void)kill(app->recent_fetch.pid, SIGTERM);
        int st = 0;
        while (waitpid(app->recent_fetch.pid, &st, 0) < 0 && errno == EINTR) {
        }
        app->recent_fetch.pid = -1;
    }
    if (app->recent_fetch.stdout_fd >= 0) {
        close(app->recent_fetch.stdout_fd);
        app->recent_fetch.stdout_fd = -1;
    }
    if (app->recent_fetch.stderr_fd >= 0) {
        close(app->recent_fetch.stderr_fd);
        app->recent_fetch.stderr_fd = -1;
    }
    free(app->recent_fetch.buf);
    app->recent_fetch.buf = NULL;
    app->recent_fetch.len = 0U;
    app->recent_fetch.cap = 0U;
}

/* A scroll may set the short reading of its region aside at any moment, so its row is not offered meanwhile. */
static void hide_replaced_reading(player_app *app) {
    fari_recent_list *list = &app->recent;
    for (size_t i = 0U; app->replaced_id[0] != '\0' && i < list->count; ++i) {
        if (strcmp(list->items[i].id, app->replaced_id) == 0) {
            list->count -= 1U;
            memmove(&list->items[i], &list->items[i + 1U], (list->count - i) * sizeof list->items[0]);
            app->recent_focus = -1;
            app->needs_redraw = true;
            return;
        }
    }
}

static void start_recent_fetch(player_app *app) {
    if (app->recent_fetch.pid > 0) {
        return; /* Never spawn while a readings lookup is already in flight. */
    }
    if (app->job.pid <= 0) {
        app->replaced_id[0] = '\0'; /* the library has settled, so this lookup tells what is there */
    }
    if (app->recent_fetch.stdout_fd >= 0) {
        close(app->recent_fetch.stdout_fd);
        app->recent_fetch.stdout_fd = -1;
    }
    if (app->recent_fetch.stderr_fd >= 0) {
        close(app->recent_fetch.stderr_fd);
        app->recent_fetch.stderr_fd = -1;
    }
    free(app->recent_fetch.buf);
    app->recent_fetch.buf = NULL;
    app->recent_fetch.len = 0U;
    app->recent_fetch.cap = 0U;
    app->recent_fetch.err_len = 0U;
    app->recent_fetch.err_buf[0] = '\0';

    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (pipe2(outp, O_CLOEXEC) != 0) {
        fprintf(stderr, "fari-ui: recent readings pipe failed: %s\n", strerror(errno));
        app->recent_fetch.state = RECENT_ERROR;
        return;
    }
    if (pipe2(errp, O_CLOEXEC) != 0) {
        close(outp[0]);
        close(outp[1]);
        fprintf(stderr, "fari-ui: recent readings stderr pipe failed: %s\n", strerror(errno));
        app->recent_fetch.state = RECENT_ERROR;
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        fprintf(stderr, "fari-ui: recent readings fork failed: %s\n", strerror(errno));
        app->recent_fetch.state = RECENT_ERROR;
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char a1[] = "readings";
        char a2[] = "--json";
        char a3[] = "--limit";
        char a4[] = "5";
        char *argv[] = {bin_buf, a1, a2, a3, a4, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    app->recent_fetch.pid = pid;
    app->recent_fetch.stdout_fd = outp[0];
    app->recent_fetch.stderr_fd = errp[0];
    app->recent_fetch.state = RECENT_LOADING;
}

/* A listing read while a deletion is still running may name the reading that is going away. */
static void drop_forgotten(const fari_forget *f, fari_recent_list *list) {
    size_t kept = 0U;
    for (size_t i = 0U; i < list->count; ++i) {
        if (!fari_forget_hides(f, list->items[i].id)) {
            list->items[kept++] = list->items[i];
        }
    }
    list->count = kept;
}

static void poll_recent_fetch(player_app *app) {
    if (app->recent_fetch.stdout_fd >= 0) {
        char tmp[2048];
        for (;;) {
            ssize_t r = read(app->recent_fetch.stdout_fd, tmp, sizeof tmp);
            if (r > 0) {
                if (app->recent_fetch.len + (size_t)r + 1U > app->recent_fetch.cap) {
                    size_t next_cap = (app->recent_fetch.cap == 0U) ? 4096U : (app->recent_fetch.cap * 2U);
                    while (next_cap < app->recent_fetch.len + (size_t)r + 1U) {
                        next_cap *= 2U;
                    }
                    if (next_cap <= 256U * 1024U) {
                        char *nb = realloc(app->recent_fetch.buf, next_cap);
                        if (nb != NULL) {
                            app->recent_fetch.buf = nb;
                            app->recent_fetch.cap = next_cap;
                        }
                    }
                }
                if (app->recent_fetch.buf != NULL && app->recent_fetch.len + (size_t)r + 1U <= app->recent_fetch.cap) {
                    memcpy(app->recent_fetch.buf + app->recent_fetch.len, tmp, (size_t)r);
                    app->recent_fetch.len += (size_t)r;
                    app->recent_fetch.buf[app->recent_fetch.len] = '\0';
                }
                continue;
            }
            if (r == 0) {
                close(app->recent_fetch.stdout_fd);
                app->recent_fetch.stdout_fd = -1;
            }
            break;
        }
    }
    if (app->recent_fetch.stderr_fd >= 0) {
        for (;;) {
            size_t rem = sizeof app->recent_fetch.err_buf - 1U - app->recent_fetch.err_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(app->recent_fetch.stderr_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(app->recent_fetch.stderr_fd);
                        app->recent_fetch.stderr_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(app->recent_fetch.stderr_fd, app->recent_fetch.err_buf + app->recent_fetch.err_len, rem);
            if (r > 0) {
                app->recent_fetch.err_len += (size_t)r;
                app->recent_fetch.err_buf[app->recent_fetch.err_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(app->recent_fetch.stderr_fd);
                app->recent_fetch.stderr_fd = -1;
            }
            break;
        }
    }
    if (app->recent_fetch.pid > 0) {
        int st = 0;
        pid_t want_pid = app->recent_fetch.pid;
        pid_t r = waitpid(want_pid, &st, WNOHANG);
        if (r == want_pid || (r < 0 && errno == ECHILD)) {
            app->recent_fetch.pid = -1;
            if (app->recent_fetch.stdout_fd >= 0) {
                char tmp[2048];
                ssize_t rd = 0;
                while ((rd = read(app->recent_fetch.stdout_fd, tmp, sizeof tmp)) > 0) {
                    if (app->recent_fetch.len + (size_t)rd + 1U > app->recent_fetch.cap) {
                        size_t next_cap = (app->recent_fetch.cap == 0U) ? 4096U : (app->recent_fetch.cap * 2U);
                        while (next_cap < app->recent_fetch.len + (size_t)rd + 1U) {
                            next_cap *= 2U;
                        }
                        if (next_cap <= 256U * 1024U) {
                            char *nb = realloc(app->recent_fetch.buf, next_cap);
                            if (nb != NULL) {
                                app->recent_fetch.buf = nb;
                                app->recent_fetch.cap = next_cap;
                            }
                        }
                    }
                    if (app->recent_fetch.buf != NULL &&
                        app->recent_fetch.len + (size_t)rd + 1U <= app->recent_fetch.cap) {
                        memcpy(app->recent_fetch.buf + app->recent_fetch.len, tmp, (size_t)rd);
                        app->recent_fetch.len += (size_t)rd;
                        app->recent_fetch.buf[app->recent_fetch.len] = '\0';
                    }
                }
                close(app->recent_fetch.stdout_fd);
                app->recent_fetch.stdout_fd = -1;
            }
            if (app->recent_fetch.stderr_fd >= 0) {
                close(app->recent_fetch.stderr_fd);
                app->recent_fetch.stderr_fd = -1;
            }
            fari_recent_list parsed = {0};
            char parse_err[256] = "";
            if (r == want_pid && WIFEXITED(st) && WEXITSTATUS(st) == 0 && app->recent_fetch.buf != NULL &&
                fari_recent_parse_json(app->recent_fetch.buf, &parsed, parse_err, sizeof parse_err)) {
                drop_forgotten(&app->forget, &parsed);
                app->recent = parsed;
                hide_replaced_reading(app);
                app->recent_fetch.state = RECENT_READY;
                if (app->recent_focus >= (int32_t)app->recent.count) {
                    app->recent_focus = -1;
                }
                if (app->mode == FARI_MODE_COMPOSE) {
                    compose_fit_height(app, !app->offscreen.enabled);
                }
                app->needs_redraw = true;
            } else {
                if (app->recent_fetch.buf != NULL && parse_err[0] == '\0') {
                    (void)fari_recent_parse_json(app->recent_fetch.buf, &parsed, parse_err, sizeof parse_err);
                }
                app->recent_fetch.state = RECENT_ERROR;
                char clean[256] = "";
                if (parse_err[0] != '\0') {
                    snprintf(clean, sizeof clean, "%s", parse_err);
                } else {
                    trim_error_line(clean, sizeof clean, app->recent_fetch.err_buf, app->recent_fetch.err_len);
                }
                fprintf(stderr, "fari-ui: recent readings fetch failed: %s\n",
                        clean[0] != '\0' ? clean : "command failed");
            }
            free(app->recent_fetch.buf);
            app->recent_fetch.buf = NULL;
            app->recent_fetch.len = 0U;
            app->recent_fetch.cap = 0U;
        }
    }
}

static void stop_cache_clear(player_app *app) {
    if (app->cache_clear.pid > 0) {
        (void)kill(app->cache_clear.pid, SIGTERM);
        int st = 0;
        while (waitpid(app->cache_clear.pid, &st, 0) < 0 && errno == EINTR) {
        }
        app->cache_clear.pid = -1;
    }
    if (app->cache_clear.stdout_fd >= 0) {
        close(app->cache_clear.stdout_fd);
        app->cache_clear.stdout_fd = -1;
    }
    if (app->cache_clear.stderr_fd >= 0) {
        close(app->cache_clear.stderr_fd);
        app->cache_clear.stderr_fd = -1;
    }
    app->cache_clear.target = FARI_CLEAR_NONE;
}

static void start_cache_clear(player_app *app, fari_clear_target target) {
    if (target != FARI_CLEAR_AUDIO && target != FARI_CLEAR_PREP) {
        return;
    }
    if (app->cache_clear.pid > 0) {
        return;
    }
    int outp[2] = {-1, -1};
    int errp[2] = {-1, -1};
    if (pipe2(outp, O_CLOEXEC) != 0) {
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not clear cache");
        app->needs_redraw = true;
        return;
    }
    if (pipe2(errp, O_CLOEXEC) != 0) {
        close(outp[0]);
        close(outp[1]);
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not clear cache");
        app->needs_redraw = true;
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(outp[0]);
        close(outp[1]);
        close(errp[0]);
        close(errp[1]);
        app->storage.state = STORAGE_ERROR;
        snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "Could not clear cache");
        app->needs_redraw = true;
        return;
    }
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            (void)dup2(devnull, STDIN_FILENO);
            if (devnull > 2) {
                close(devnull);
            }
        }
        close(outp[0]);
        close(errp[0]);
        (void)dup2(outp[1], STDOUT_FILENO);
        (void)dup2(errp[1], STDERR_FILENO);
        if (outp[1] > 2) {
            close(outp[1]);
        }
        if (errp[1] > 2) {
            close(errp[1]);
        }
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char a1[] = "cache";
        char a2[] = "clear";
        char a3_audio[] = "--audio";
        char a3_prep[] = "--prep";
        char a4[] = "--json";
        char *argv[] = {bin_buf, a1, a2, (target == FARI_CLEAR_AUDIO) ? a3_audio : a3_prep, a4, NULL};
        execvp(argv[0], argv);
        _exit(127);
    }
    close(outp[1]);
    close(errp[1]);
    set_fd_nonblock(outp[0]);
    set_fd_nonblock(errp[0]);
    app->cache_clear.pid = pid;
    app->cache_clear.stdout_fd = outp[0];
    app->cache_clear.stderr_fd = errp[0];
    app->cache_clear.target = target;
    app->cache_clear.out_len = 0U;
    app->cache_clear.out_buf[0] = '\0';
    app->cache_clear.err_len = 0U;
    app->cache_clear.err_buf[0] = '\0';
    app->needs_redraw = true;
}

static void poll_cache_clear(player_app *app) {
    if (app->cache_clear.stdout_fd >= 0) {
        for (;;) {
            size_t rem = sizeof app->cache_clear.out_buf - 1U - app->cache_clear.out_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(app->cache_clear.stdout_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(app->cache_clear.stdout_fd);
                        app->cache_clear.stdout_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(app->cache_clear.stdout_fd, app->cache_clear.out_buf + app->cache_clear.out_len, rem);
            if (r > 0) {
                app->cache_clear.out_len += (size_t)r;
                app->cache_clear.out_buf[app->cache_clear.out_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(app->cache_clear.stdout_fd);
                app->cache_clear.stdout_fd = -1;
            }
            break;
        }
    }
    if (app->cache_clear.stderr_fd >= 0) {
        for (;;) {
            size_t rem = sizeof app->cache_clear.err_buf - 1U - app->cache_clear.err_len;
            if (rem == 0U) {
                char discard[128];
                ssize_t r = read(app->cache_clear.stderr_fd, discard, sizeof discard);
                if (r <= 0) {
                    if (r == 0) {
                        close(app->cache_clear.stderr_fd);
                        app->cache_clear.stderr_fd = -1;
                    }
                    break;
                }
                continue;
            }
            ssize_t r = read(app->cache_clear.stderr_fd, app->cache_clear.err_buf + app->cache_clear.err_len, rem);
            if (r > 0) {
                app->cache_clear.err_len += (size_t)r;
                app->cache_clear.err_buf[app->cache_clear.err_len] = '\0';
                continue;
            }
            if (r == 0) {
                close(app->cache_clear.stderr_fd);
                app->cache_clear.stderr_fd = -1;
            }
            break;
        }
    }
    if (app->cache_clear.pid > 0) {
        int st = 0;
        pid_t want_pid = app->cache_clear.pid;
        pid_t r = waitpid(want_pid, &st, WNOHANG);
        if (r == want_pid || (r < 0 && errno != EINTR)) {
            app->cache_clear.pid = -1;
            app->cache_clear.target = FARI_CLEAR_NONE;
            if (app->cache_clear.stdout_fd >= 0) {
                close(app->cache_clear.stdout_fd);
                app->cache_clear.stdout_fd = -1;
            }
            if (app->cache_clear.stderr_fd >= 0) {
                close(app->cache_clear.stderr_fd);
                app->cache_clear.stderr_fd = -1;
            }
            if (r == want_pid && WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                start_storage_fetch(app);
            } else {
                app->storage.state = STORAGE_ERROR;
                char clean[256] = "";
                trim_error_line(clean, sizeof clean, app->cache_clear.err_buf, app->cache_clear.err_len);
                snprintf(app->storage.err_buf, sizeof app->storage.err_buf, "%s",
                         clean[0] != '\0' ? clean : "Could not clear cache");
            }
            app->needs_redraw = true;
        }
    }
}

static void storage_handle_clear_press(player_app *app, fari_clear_target target, bool from_pointer) {
    if (target != FARI_CLEAR_AUDIO && target != FARI_CLEAR_PREP) {
        return;
    }
    if (!app->storage.has_data || app->cache_clear.pid > 0) {
        return;
    }
    uint64_t bytes =
        (target == FARI_CLEAR_AUDIO) ? app->storage.info.audio_cache_bytes : app->storage.info.prep_cache_bytes;
    if (bytes == 0ULL) {
        return;
    }
    fari_clear_action act = fari_clear_arm_press(&app->storage_clear_arm, target, mono_ms());
    if (act == FARI_CLEAR_ACT_ARMED) {
        app->storage_arm_from_pointer = from_pointer;
        app->storage_kbd_target = target;
        app->needs_redraw = true;
    } else if (act == FARI_CLEAR_ACT_CONFIRM) {
        app->storage_arm_from_pointer = false;
        start_cache_clear(app, target);
        app->needs_redraw = true;
    }
}

enum {
    FARI_ANIM_SW_COMPOSE_PREP = 1,
    FARI_ANIM_SW_SETTINGS_PREP = 2,
    FARI_ANIM_SW_ENTRY_ENABLED = 3,
    FARI_ANIM_SW_ENTRY_FALLBACK = 4,
    FARI_ANIM_SW_ENTRY_HIDE = 5,
    FARI_ANIM_SW_SPEECH_LOCAL_FB = 6,
    FARI_ANIM_SW_SPEECH_SFX = 7,
    FARI_ANIM_SW_PRIVACY_ZDR = 8,
    FARI_ANIM_SW_PRIVACY_TRAINING = 9,
    FARI_ANIM_SW_STORAGE_LOGS = 10,
    FARI_ANIM_SW_STORAGE_PRUNE = 11,
    FARI_ANIM_SEG_APPEARANCE_THEME = 12,
    FARI_ANIM_SEG_KEY_TIER = 13,
    FARI_ANIM_SEG_KEY_STORE = 14,
    FARI_ANIM_SEG_ENTRY_EFFORT = 15,
    FARI_ANIM_SEG_ADD_EFFORT = 16,
    FARI_ANIM_SEG_SPEECH_EXPR = 17,
    FARI_ANIM_SEG_CAST_FAMILY = 18,
    FARI_ANIM_SEG_STORAGE_KEEP = 19,
    FARI_ANIM_SETTINGS_TABS = 20,
    FARI_ANIM_SEG_VOICE_CHOICE = 21,
    FARI_ANIM_SEG_READING_WHO = 22,
    FARI_ANIM_SEG_CAPTURE_THEN = 23,
    FARI_ANIM_SEG_CAPTURE_NEXT = 24,
};

static void ui_anims_reset_all(player_app *app) {
    memset(app->ui_anims, 0, sizeof app->ui_anims);
}

static void ui_anims_reset_except(player_app *app, uint32_t keep_id) {
    for (size_t i = 0U; i < (size_t)FARI_MAX_UI_ANIMS; ++i) {
        if (app->ui_anims[i].id != keep_id) {
            app->ui_anims[i] = (fari_ui_anim){0};
        }
    }
}

static void ui_anim_reset_id(player_app *app, uint32_t anim_id) {
    if (anim_id == 0U) {
        return;
    }
    for (size_t i = 0U; i < (size_t)FARI_MAX_UI_ANIMS; ++i) {
        if (app->ui_anims[i].id == anim_id) {
            app->ui_anims[i] = (fari_ui_anim){0};
            return;
        }
    }
}

static float ui_anim_sample(player_app *app, uint32_t anim_id, float target, uint32_t dur_ms) {
    if (anim_id == 0U) {
        return target;
    }
    bool snap = app->theme.reduced_motion || (app->offscreen.enabled && app->offscreen.settle_animations);
    fari_ui_anim *slot = NULL;
    fari_ui_anim *free_slot = NULL;
    fari_ui_anim *idle_slot = NULL;
    for (size_t i = 0U; i < (size_t)FARI_MAX_UI_ANIMS; ++i) {
        fari_ui_anim *a = &app->ui_anims[i];
        if (a->id == anim_id) {
            slot = a;
            break;
        }
        if (a->id == 0U && free_slot == NULL) {
            free_slot = a;
        } else if (!a->active && idle_slot == NULL) {
            idle_slot = a;
        }
    }
    if (slot == NULL) {
        slot = (free_slot != NULL) ? free_slot : ((idle_slot != NULL) ? idle_slot : &app->ui_anims[0]);
        *slot = (fari_ui_anim){.id = anim_id};
    }
    (void)fari_ui_anim_step(slot, target, mono_ms(), dur_ms, snap);
    return slot->current;
}

static bool ui_anim_any_active(const player_app *app, uint64_t now_ms) {
    for (size_t i = 0U; i < (size_t)FARI_MAX_UI_ANIMS; ++i) {
        const fari_ui_anim *a = &app->ui_anims[i];
        if (!a->initialized || !a->active) {
            continue;
        }
        if (now_ms > a->start_ms && (now_ms - a->start_ms) > (uint64_t)a->dur_ms + 500U) {
            continue;
        }
        return true;
    }
    return false;
}

static fari_rect interp_rect_strip(const fari_rect *rects, size_t count, float t) {
    if (count == 0U) {
        return (fari_rect){0};
    }
    if (count == 1U) {
        return rects[0];
    }
    float max_t = (float)(count - 1U);
    if (t < 0.0f) {
        t = 0.0f;
    } else if (t > max_t) {
        t = max_t;
    }
    size_t i0 = (size_t)floorf(t);
    size_t i1 = (i0 + 1U < count) ? (i0 + 1U) : i0;
    float frac = t - (float)i0;
    return (fari_rect){
        rects[i0].x + (rects[i1].x - rects[i0].x) * frac,
        rects[i0].y + (rects[i1].y - rects[i0].y) * frac,
        rects[i0].w + (rects[i1].w - rects[i0].w) * frac,
        rects[i0].h + (rects[i1].h - rects[i0].h) * frac,
    };
}

static bool voice_list_open(const player_app *app) {
    return app->settings_tab == FARI_SETTINGS_TAB_SPEECH && app->settings_sub == FARI_SETTINGS_SUB_VOICE;
}

static void sync_skin_state(player_app *app);

static fari_settings_voice_layout voice_list_layout(player_app *app) {
    sync_skin_state(app);
    fari_settings_header_layout H = fari_layout_settings_header(
        app->skin, app->ui_scale, (float)app->geom.width, (float)app->geom.height, app->settings_tab,
        app->has_prev_mode, true);
    return fari_layout_settings_voice(app->skin, app->ui_scale, H.body, &app->catalog, app->settings_cast_family,
                                      app->settings_cast_speaker);
}

static void voice_list_reset(player_app *app) {
    app->settings_voice_cursor = FARI_VOICE_AUTO;
    app->settings_voice_filter[0] = '\0';
}

/* Brings cursor, scroll and hover back in line after the rows changed. */
static void voice_list_sync(player_app *app, bool reveal) {
    if (!voice_list_open(app)) {
        return;
    }
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    if (fam != NULL) {
        fari_cast_family_set_filter(&app->catalog.cast.families[fam - app->catalog.cast.families],
                                    app->settings_voice_filter);
    }
    fari_settings_voice_layout VL = voice_list_layout(app);
    int32_t cur = fari_settings_voice_resolve(&VL, app->settings_voice_cursor);
    reveal = reveal || cur != app->settings_voice_cursor;
    app->settings_voice_cursor = cur;
    app->settings_scroll = reveal ? fari_settings_voice_reveal(&VL, cur, app->settings_scroll)
                                  : fari_settings_voice_clamp_scroll(&VL, app->settings_scroll);
    refresh_hover_at_pointer(app);
    app->needs_redraw = true;
}

static void voice_list_set_filter(player_app *app, const char *filter) {
    snprintf(app->settings_voice_filter, sizeof app->settings_voice_filter, "%s", filter);
    voice_list_sync(app, true);
}

/* Puts the cursor on the voice pinned for the open speaker, or on "auto". */
static void voice_list_select_pinned(player_app *app) {
    voice_list_reset(app);
    voice_list_sync(app, true);
    app->settings_scroll = 0.0f;
    fari_settings_voice_layout VL = voice_list_layout(app);
    if (VL.pinned_voice_idx >= 0) {
        app->settings_voice_cursor = VL.pinned_voice_idx;
    }
    voice_list_sync(app, true);
}

static void settings_switch_tab(player_app *app, fari_settings_tab tab) {
    if (tab >= FARI_SETTINGS_TAB_COUNT) {
        tab = FARI_SETTINGS_TAB_APPEARANCE;
    }
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_tab = tab;
    app->settings_sub = FARI_SETTINGS_SUB_NONE;
    app->settings_entry_id[0] = '\0';
    app->settings_cast_speaker[0] = '\0';
    voice_list_reset(app);
    app->settings_fallback_open = false;
    app->settings_scroll = 0.0f;
    app->settings_prov_scroll = 0.0f;
    (void)fari_clear_arm_disarm(&app->storage_clear_arm);
    app->storage_arm_from_pointer = false;
    stop_provider_fetch(app);
    stop_voice_preview(app);
    stop_key_browse_all(app);
    app->settings_key_idx = -1;
    app->settings_key_provider[0] = '\0';
    app->settings_key_store_tab = FARI_KEY_STORE_PASS;
    app->settings_key_store_scroll = 0.0f;
    app->key_status_msg[0] = '\0';
    app->key_status_is_error = false;
    app->providers.state = PROVIDERS_IDLE;
    app->providers.count = 0U;
    if (tab == FARI_SETTINGS_TAB_STORAGE) {
        start_storage_fetch(app);
    }
    if (app->add_model_editor != NULL) {
        ush_text_area_set_focused(app->add_model_editor, false, mono_ms());
    }
    app->needs_redraw = true;
}

static void settings_open_cast(player_app *app, const char *family_arg) {
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_tab = FARI_SETTINGS_TAB_SPEECH;
    app->settings_sub = FARI_SETTINGS_SUB_CAST;
    app->settings_fallback_open = false;
    app->settings_cast_speaker[0] = '\0';
    voice_list_reset(app);
    app->settings_scroll = 0.0f;
    stop_voice_preview(app);
    int32_t fam_idx = 0;
    if (family_arg != NULL && family_arg[0] != '\0') {
        int32_t found = fari_cast_find_active_family(&app->catalog, family_arg);
        if (found >= 0) {
            fam_idx = found;
        } else if (isdigit((unsigned char)family_arg[0])) {
            char *ep = NULL;
            long v = strtol(family_arg, &ep, 10);
            size_t n = fari_cast_active_family_count(&app->catalog);
            if (ep != family_arg && v >= 0 && (size_t)v < n) {
                fam_idx = (int32_t)v;
            }
        }
    }
    app->settings_cast_family = fam_idx;
    app->needs_redraw = true;
}

static void settings_set_cast_family(player_app *app, const char *arg) {
    size_t n = fari_cast_active_family_count(&app->catalog);
    if (n == 0U || arg == NULL || arg[0] == '\0') {
        return;
    }
    int32_t target = -1;
    if (isdigit((unsigned char)arg[0])) {
        char *ep = NULL;
        long v = strtol(arg, &ep, 10);
        if (ep != arg && *ep == '\0' && v >= 0 && (size_t)v < n) {
            target = (int32_t)v;
        }
    }
    if (target < 0) {
        target = fari_cast_find_active_family(&app->catalog, arg);
    }
    if (target < 0 || (size_t)target >= n) {
        return;
    }
    app->settings_cast_family = target;
    app->settings_scroll = 0.0f;
    stop_voice_preview(app);
    if (voice_list_open(app)) {
        voice_list_select_pinned(app);
    }
    app->needs_redraw = true;
}

static void settings_open_cast_speaker(player_app *app, const char *speaker_name) {
    if (speaker_name == NULL || speaker_name[0] == '\0') {
        return;
    }
    size_t n = fari_cast_active_family_count(&app->catalog);
    if (app->settings_cast_family < 0 || (n > 0U && (size_t)app->settings_cast_family >= n)) {
        app->settings_cast_family = 0;
    }
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_tab = FARI_SETTINGS_TAB_SPEECH;
    app->settings_sub = FARI_SETTINGS_SUB_VOICE;
    app->settings_fallback_open = false;
    snprintf(app->settings_cast_speaker, sizeof app->settings_cast_speaker, "%s", speaker_name);
    app->settings_scroll = 0.0f;
    stop_voice_preview(app);
    voice_list_select_pinned(app);
    app->needs_redraw = true;
}

static bool editing_default_voice(const player_app *app) {
    return strcmp(app->settings_cast_speaker, FARI_DEFAULT_VOICE_SPEAKER) == 0;
}

/* The default voice is edited from the speech tab, so its picker returns there. */
static bool settings_leave_default_voice(player_app *app) {
    if (!editing_default_voice(app)) {
        return false;
    }
    float scroll = app->settings_speech_scroll;
    int32_t family = app->settings_cast_family;
    settings_switch_tab(app, FARI_SETTINGS_TAB_SPEECH);
    app->settings_cast_family = family;
    app->settings_scroll = scroll;
    return true;
}

static void settings_cast_apply_local_pin(fari_cast_snapshot *cast, const char *speaker, const char *family,
                                          const char *voice_id) {
    if (cast == NULL || speaker == NULL || speaker[0] == '\0' || family == NULL || family[0] == '\0') {
        return;
    }
    bool unpin = (voice_id == NULL || voice_id[0] == '\0');
    /* Update pins table. */
    size_t pi = cast->pin_count;
    for (size_t i = 0U; i < cast->pin_count; ++i) {
        if (strcmp(cast->pins[i].speaker, speaker) == 0) {
            pi = i;
            break;
        }
    }
    if (unpin) {
        if (pi < cast->pin_count) {
            fari_cast_pin *pin = &cast->pins[pi];
            for (size_t j = 0U; j < pin->voice_count; ++j) {
                if (strcmp(pin->voices[j].family, family) == 0) {
                    if (j + 1U < pin->voice_count) {
                        memmove(&pin->voices[j], &pin->voices[j + 1U],
                                (pin->voice_count - j - 1U) * sizeof pin->voices[0]);
                    }
                    pin->voice_count--;
                    break;
                }
            }
            if (pin->voice_count == 0U) {
                if (pi + 1U < cast->pin_count) {
                    memmove(&cast->pins[pi], &cast->pins[pi + 1U],
                            (cast->pin_count - pi - 1U) * sizeof cast->pins[0]);
                }
                cast->pin_count--;
            }
        }
    } else {
        if (pi == cast->pin_count && cast->pin_count < (size_t)FARI_MAX_CAST_PINS) {
            cast->pins[pi] = (fari_cast_pin){0};
            snprintf(cast->pins[pi].speaker, sizeof cast->pins[pi].speaker, "%s", speaker);
            cast->pin_count++;
        }
        if (pi < cast->pin_count) {
            fari_cast_pin *pin = &cast->pins[pi];
            bool updated = false;
            for (size_t j = 0U; j < pin->voice_count; ++j) {
                if (strcmp(pin->voices[j].family, family) == 0) {
                    snprintf(pin->voices[j].voice, sizeof pin->voices[j].voice, "%s", voice_id);
                    updated = true;
                    break;
                }
            }
            if (!updated && pin->voice_count < (size_t)FARI_MAX_CAST_FAMILIES) {
                fari_cast_family_voice *slot = &pin->voices[pin->voice_count++];
                snprintf(slot->family, sizeof slot->family, "%s", family);
                snprintf(slot->voice, sizeof slot->voice, "%s", voice_id);
            }
        }
    }

    /* Keep last_reading speaker metadata synchronized until snapshot refresh completes. */
    if (cast->has_last_reading) {
        for (size_t i = 0U; i < cast->last_speaker_count; ++i) {
            fari_cast_speaker *sp = &cast->last_speakers[i];
            if (strcmp(sp->name, speaker) != 0) {
                continue;
            }
            if (unpin) {
                for (size_t j = 0U; j < sp->pinned_count; ++j) {
                    if (strcmp(sp->pinned_families[j], family) == 0) {
                        if (j + 1U < sp->pinned_count) {
                            memmove(sp->pinned_families[j], sp->pinned_families[j + 1U],
                                    (sp->pinned_count - j - 1U) * sizeof sp->pinned_families[0]);
                        }
                        sp->pinned_count--;
                        break;
                    }
                }
            } else {
                bool has_pf = false;
                for (size_t j = 0U; j < sp->pinned_count; ++j) {
                    if (strcmp(sp->pinned_families[j], family) == 0) {
                        has_pf = true;
                        break;
                    }
                }
                if (!has_pf && sp->pinned_count < (size_t)FARI_MAX_CAST_FAMILIES) {
                    snprintf(sp->pinned_families[sp->pinned_count++], 32U, "%s", family);
                }
                bool has_v = false;
                for (size_t j = 0U; j < sp->voice_count; ++j) {
                    if (strcmp(sp->voices[j].family, family) == 0) {
                        snprintf(sp->voices[j].voice, sizeof sp->voices[j].voice, "%s", voice_id);
                        has_v = true;
                        break;
                    }
                }
                if (!has_v && sp->voice_count < (size_t)FARI_MAX_CAST_FAMILIES) {
                    fari_cast_family_voice *slot = &sp->voices[sp->voice_count++];
                    snprintf(slot->family, sizeof slot->family, "%s", family);
                    snprintf(slot->voice, sizeof slot->voice, "%s", voice_id);
                }
            }
            break;
        }
    }
}

static const char *compose_route(const player_app *app);
static void settings_do_set(player_app *app, const char *key, const char *value);
static void settings_do_unset(player_app *app, const char *key);

static void settings_cast_pick_voice(player_app *app, const char *voice_arg) {
    if (app->settings_cast_speaker[0] == '\0') {
        return;
    }
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    if (fam == NULL || fam->id[0] == '\0') {
        return;
    }
    char key[256];
    if (!fari_cast_pin_key(app->settings_cast_speaker, fam->id, key, sizeof key)) {
        return;
    }
    bool is_auto = (voice_arg == NULL || voice_arg[0] == '\0' || strcmp(voice_arg, "auto") == 0);
    /* An entry for the exact route would go on hiding the family's voice, so it follows. */
    fari_voice_prefs *vp = &app->catalog.voice_prefs;
    const char *route = compose_route(app);
    char exact_key[128] = "";
    if (editing_default_voice(app) && fari_route_in_family(route, fam->id) &&
        fari_voice_pref_find(vp->voices, vp->voice_count, route) != NULL) {
        snprintf(exact_key, sizeof exact_key, "speech.voices.%s", route);
    }
    if (is_auto) {
        settings_do_unset(app, exact_key);
        if (editing_default_voice(app)) {
            fari_voice_pref_put(app->catalog.voice_prefs.voices, &app->catalog.voice_prefs.voice_count, fam->id, NULL);
        } else {
            settings_cast_apply_local_pin(&app->catalog.cast, app->settings_cast_speaker, fam->id, NULL);
        }
        queue_settings_unset(app, key);
    } else {
        /* Resolve label or id against the family roster when present. */
        const char *resolved_id = voice_arg;
        int32_t at = fari_cast_voice_find(fam, voice_arg);
        if (at >= 0) {
            resolved_id = fam->voices[at].id;
        }
        if (fari_cast_is_narrator_voice_for_speaker(&app->catalog, fam->id, app->settings_cast_speaker, resolved_id)) {
            return;
        }
        if (editing_default_voice(app)) {
            fari_voice_pref_put(app->catalog.voice_prefs.voices, &app->catalog.voice_prefs.voice_count, fam->id,
                                resolved_id);
        } else {
            settings_cast_apply_local_pin(&app->catalog.cast, app->settings_cast_speaker, fam->id, resolved_id);
        }
        queue_settings_set(app, key, resolved_id);
        if (exact_key[0] != '\0') {
            settings_do_set(app, exact_key, resolved_id);
        }
    }
    if (settings_leave_default_voice(app)) {
        return;
    }
    stop_voice_preview(app);
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_sub = FARI_SETTINGS_SUB_CAST;
    app->settings_cast_speaker[0] = '\0';
    voice_list_reset(app);
    app->settings_scroll = 0.0f;
    app->needs_redraw = true;
}

static void settings_cast_preview_voice(player_app *app, const char *voice_arg) {
    if (voice_arg == NULL || voice_arg[0] == '\0' || strcmp(voice_arg, "auto") == 0) {
        return;
    }
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    if (fam == NULL || fam->id[0] == '\0') {
        return;
    }
    const char *resolved_id = voice_arg;
    int32_t at = fari_cast_voice_find(fam, voice_arg);
    if (at >= 0) {
        resolved_id = fam->voices[at].id;
    }
    start_voice_preview(app, fam->id, resolved_id);
}

static void settings_go_back_drill(player_app *app) {
    if (app->settings_sub == FARI_SETTINGS_SUB_VOICE && settings_leave_default_voice(app)) {
        return;
    }
    if (app->settings_sub == FARI_SETTINGS_SUB_VOICE) {
        stop_voice_preview(app);
        ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
        app->settings_sub = FARI_SETTINGS_SUB_CAST;
        app->settings_cast_speaker[0] = '\0';
        voice_list_reset(app);
        app->settings_scroll = 0.0f;
        app->needs_redraw = true;
    } else if (app->settings_sub == FARI_SETTINGS_SUB_CAST) {
        settings_switch_tab(app, FARI_SETTINGS_TAB_SPEECH);
    } else if (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
        settings_switch_tab(app, FARI_SETTINGS_TAB_PRIVACY);
    } else {
        settings_switch_tab(app, FARI_SETTINGS_TAB_PREP);
    }
}

static void settings_open_key_detail(player_app *app, int32_t key_idx) {
    if (key_idx < 0 || (size_t)key_idx >= app->catalog.key_count) {
        return;
    }
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_tab = FARI_SETTINGS_TAB_PRIVACY;
    app->settings_sub = FARI_SETTINGS_SUB_KEY_DETAIL;
    app->settings_key_idx = key_idx;
    snprintf(app->settings_key_provider, sizeof app->settings_key_provider, "%s", app->catalog.keys[key_idx].provider);
    app->settings_key_store_tab = FARI_KEY_STORE_PASS;
    app->settings_key_store_scroll = 0.0f;
    app->key_status_msg[0] = '\0';
    app->key_status_is_error = false;
    stop_provider_fetch(app);
    stop_voice_preview(app);
    start_key_browse_all(app);
    app->needs_redraw = true;
}

static void settings_open_key_detail_by_provider(player_app *app, const char *provider) {
    if (provider == NULL || provider[0] == '\0') {
        return;
    }
    for (size_t i = 0U; i < app->catalog.key_count; ++i) {
        if (strcasecmp(app->catalog.keys[i].provider, provider) == 0 ||
            strcasecmp(app->catalog.keys[i].host, provider) == 0) {
            settings_open_key_detail(app, (int32_t)i);
            return;
        }
    }
}

static void voice_list_move(player_app *app, int delta) {
    if (!voice_list_open(app)) {
        return;
    }
    fari_settings_voice_layout VL = voice_list_layout(app);
    app->settings_voice_cursor = fari_settings_voice_step(&VL, app->settings_voice_cursor, delta);
    voice_list_sync(app, true);
}

static void voice_list_page(player_app *app, int dir) {
    fari_settings_voice_layout VL = voice_list_layout(app);
    voice_list_move(app, dir * (int)fmaxf(2.0f, VL.list.h / VL.row_h));
}

static void voice_list_wheel(player_app *app, float delta) {
    fari_settings_voice_layout VL = voice_list_layout(app);
    float from = fari_settings_voice_clamp_scroll(&VL, app->settings_scroll);
    app->settings_scroll = fari_settings_voice_clamp_scroll(&VL, from + delta);
    refresh_hover_at_pointer(app);
    app->needs_redraw = true;
}

static void settings_open_entry_detail(player_app *app, const char *entry_id) {
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    if (entry_id == NULL || entry_id[0] == '\0') {
        app->settings_sub = FARI_SETTINGS_SUB_NONE;
        app->settings_entry_id[0] = '\0';
        stop_provider_fetch(app);
        app->providers.state = PROVIDERS_IDLE;
        app->providers.count = 0U;
        app->needs_redraw = true;
        return;
    }
    int32_t ei = fari_prep_entry_find(&app->catalog, entry_id);
    if (ei < 0) {
        return;
    }
    app->settings_tab = FARI_SETTINGS_TAB_PREP;
    app->settings_sub = FARI_SETTINGS_SUB_ENTRY;
    snprintf(app->settings_entry_id, sizeof app->settings_entry_id, "%s", app->catalog.prep_entries[ei].id);
    app->settings_prov_scroll = 0.0f;
    if (strcmp(app->catalog.prep_entries[ei].backend, "openrouter") == 0) {
        start_provider_fetch(app, app->catalog.prep_entries[ei].model);
    } else {
        stop_provider_fetch(app);
        app->providers.state = PROVIDERS_IDLE;
        app->providers.count = 0U;
    }
    app->needs_redraw = true;
}

static void settings_open_add_model(player_app *app) {
    ui_anims_reset_except(app, FARI_ANIM_SETTINGS_TABS);
    app->settings_tab = FARI_SETTINGS_TAB_PREP;
    app->settings_sub = FARI_SETTINGS_SUB_ADD;
    app->settings_entry_id[0] = '\0';
    app->settings_scroll = 0.0f;
    stop_provider_fetch(app);
    app->providers.state = PROVIDERS_IDLE;
    app->providers.count = 0U;
    app->settings_add_backend = -1;
    for (size_t i = 0U; i < app->catalog.prep_count; ++i) {
        if (app->catalog.prep_items[i].available) {
            app->settings_add_backend = (int32_t)i;
            break;
        }
    }
    if (app->settings_add_backend < 0 && app->catalog.prep_count > 0U) {
        app->settings_add_backend = 0;
    }
    app->settings_add_suggestion = 0;
    app->settings_add_effort = 0;
    if (app->add_model_editor == NULL) {
        (void)ush_text_area_open(&app->add_model_editor);
    }
    if (app->add_model_editor != NULL) {
        (void)ush_text_area_set_text(app->add_model_editor, "", 0U);
        ush_text_area_set_focused(app->add_model_editor, true, mono_ms());
    }
    app->needs_redraw = true;
}

static int32_t home_family(const player_app *app);

static void settings_close_fallback(player_app *app) {
    app->settings_fallback_open = false;
    app->settings_scroll = app->settings_speech_scroll;
    app->needs_redraw = true;
}

static bool parse_bool_str(const char *val) {
    return val != NULL &&
           (strcmp(val, "true") == 0 || strcmp(val, "1") == 0 || strcmp(val, "yes") == 0 || strcmp(val, "allow") == 0);
}

/* Mirrors a voice preference into the snapshot, with a NULL VALUE removing it. False when it is read-only. */
static bool voice_pref_apply_local(player_app *app, const char *key, const char *value) {
    fari_voice_prefs *vp = &app->catalog.voice_prefs;
    fari_setting_str *str = (strcmp(key, "speech.accent") == 0)
                                ? &vp->accent
                                : ((strcmp(key, "speech.voice_variety") == 0)
                                       ? &vp->variety
                                       : ((strcmp(key, "speech.voice_gender") == 0) ? &vp->gender : NULL));
    if (str != NULL) {
        if (fari_setting_origin_readonly(str->origin)) {
            return false;
        }
        char next[sizeof str->value];
        snprintf(next, sizeof next, "%s", (value != NULL) ? value : str->config_value);
        memcpy(str->value, next, sizeof next);
        str->origin = (value != NULL) ? FARI_ORIGIN_SETTINGS : FARI_ORIGIN_DEFAULT;
    } else if (strncmp(key, "speech.accents.", 15U) == 0) {
        if (vp->accents_readonly) {
            return false;
        }
        fari_voice_pref_put(vp->accents, &vp->accent_count, key + 15, value);
    } else if (strncmp(key, "speech.voices.", 14U) == 0) {
        if (vp->voices_readonly) {
            return false;
        }
        fari_voice_pref_put(vp->voices, &vp->voice_count, key + 14, value);
    }
    return true;
}

static void settings_do_set(player_app *app, const char *key, const char *value) {
    if (key == NULL || key[0] == '\0' || value == NULL || !voice_pref_apply_local(app, key, value)) {
        return;
    }
    if (strcmp(key, "prep.enabled") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.prep_enabled.origin)) {
            return;
        }
        bool on = parse_bool_str(value);
        app->catalog.settings.prep_enabled.value = on;
        app->catalog.settings.prep_enabled.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.prep_enabled.present = true;
        app->prep_enabled = on;
        app->explicit_prep = false;
        const char *be = active_prep_backend(app);
        snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "%s", (on && be != NULL) ? be : "none");
    } else if (strcmp(key, "prep.entry") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.prep_entry.origin)) {
            return;
        }
        snprintf(app->catalog.settings.prep_entry.value, sizeof app->catalog.settings.prep_entry.value, "%s", value);
        app->catalog.settings.prep_entry.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.prep_entry.present = true;
        snprintf(app->catalog.prep_entry, sizeof app->catalog.prep_entry, "%s", value);
        int32_t ei = fari_prep_entry_find(&app->catalog, value);
        if (ei >= 0) {
            snprintf(app->catalog.prep_on_backend, sizeof app->catalog.prep_on_backend, "%s",
                     app->catalog.prep_entries[ei].backend);
            snprintf(app->catalog.prep_default_backend, sizeof app->catalog.prep_default_backend, "%s",
                     app->catalog.prep_entries[ei].backend);
            snprintf(app->catalog.prep_default_model, sizeof app->catalog.prep_default_model, "%s",
                     app->catalog.prep_entries[ei].model);
        }
    } else if (strcmp(key, "prep.fallback_entry") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.prep_fallback_entry.origin)) {
            return;
        }
        snprintf(app->catalog.settings.prep_fallback_entry.value,
                 sizeof app->catalog.settings.prep_fallback_entry.value, "%s", value);
        app->catalog.settings.prep_fallback_entry.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.prep_fallback_entry.present = true;
        snprintf(app->catalog.prep_fallback_entry, sizeof app->catalog.prep_fallback_entry, "%s", value);
    } else if (strcmp(key, "speech.fallback_route") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_fallback_route.origin)) {
            return;
        }
        snprintf(app->catalog.settings.speech_fallback_route.value,
                 sizeof app->catalog.settings.speech_fallback_route.value, "%s", value);
        app->catalog.settings.speech_fallback_route.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_fallback_route.present = true;
    } else if (strcmp(key, "speech.local_fallback") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_local_fallback.origin)) {
            return;
        }
        app->catalog.settings.speech_local_fallback.value = parse_bool_str(value);
        app->catalog.settings.speech_local_fallback.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_local_fallback.present = true;
    } else if (strcmp(key, "speech.expression") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_expression.origin)) {
            return;
        }
        snprintf(app->catalog.settings.speech_expression.value,
                 sizeof app->catalog.settings.speech_expression.value, "%s", value);
        app->catalog.settings.speech_expression.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_expression.present = true;
    } else if (strcmp(key, "speech.sound_effects") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_sound_effects.origin)) {
            return;
        }
        app->catalog.settings.speech_sound_effects.value = parse_bool_str(value);
        app->catalog.settings.speech_sound_effects.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_sound_effects.present = true;
    } else if (strcmp(key, "speech.horizon_seconds") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_horizon_seconds.origin)) {
            return;
        }
        double v = strtod(value, NULL);
        if (!isfinite(v) || v < 0.0) {
            v = 90.0;
        }
        app->catalog.settings.speech_horizon_seconds.value = v;
        app->catalog.settings.speech_horizon_seconds.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_horizon_seconds.present = true;
    } else if (strcmp(key, "speech.max_in_flight") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.speech_max_in_flight.origin)) {
            return;
        }
        int32_t v = (int32_t)strtol(value, NULL, 10);
        if (v < 1) {
            v = 1;
        } else if (v > 4) {
            v = 4;
        }
        app->catalog.settings.speech_max_in_flight.value = v;
        app->catalog.settings.speech_max_in_flight.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.speech_max_in_flight.present = true;
    } else if (strcmp(key, "routing.zdr") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.routing_zdr.origin)) {
            return;
        }
        app->catalog.settings.routing_zdr.value = parse_bool_str(value);
        app->catalog.settings.routing_zdr.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.routing_zdr.present = true;
    } else if (strcmp(key, "routing.training") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.routing_training.origin)) {
            return;
        }
        app->catalog.settings.routing_training.value = parse_bool_str(value);
        app->catalog.settings.routing_training.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.routing_training.present = true;
    } else if (strcmp(key, "routing.max_cost_usd") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.routing_max_cost_usd.origin)) {
            return;
        }
        app->catalog.settings.routing_max_cost_usd.value = strtod(value, NULL);
        app->catalog.settings.routing_max_cost_usd.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.routing_max_cost_usd.present = true;
    } else if (strcmp(key, "library.keep") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.library_keep.origin)) {
            return;
        }
        snprintf(app->catalog.settings.library_keep.value, sizeof app->catalog.settings.library_keep.value, "%s",
                 value);
        app->catalog.settings.library_keep.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.library_keep.present = true;
    } else if (strcmp(key, "region.then") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.region_then.origin)) {
            return;
        }
        snprintf(app->catalog.settings.region_then.value, sizeof app->catalog.settings.region_then.value, "%s", value);
        app->catalog.settings.region_then.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.region_then.present = true;
    } else if (strcmp(key, "region.next") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.region_next.origin)) {
            return;
        }
        snprintf(app->catalog.settings.region_next.value, sizeof app->catalog.settings.region_next.value, "%s", value);
        app->catalog.settings.region_next.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.region_next.present = true;
    } else if (strcmp(key, "logs.keep") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.logs_keep.origin)) {
            return;
        }
        app->catalog.settings.logs_keep.value = parse_bool_str(value);
        app->catalog.settings.logs_keep.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.logs_keep.present = true;
    } else if (strcmp(key, "library.prune_audio_days") == 0) {
        if (fari_setting_origin_readonly(app->catalog.settings.library_prune_audio_days.origin)) {
            return;
        }
        int32_t v = (int32_t)strtol(value, NULL, 10);
        if (v < 0) {
            v = 0;
        } else if (v > (int32_t)FARI_PRUNE_DAYS_MAX) {
            v = (int32_t)FARI_PRUNE_DAYS_MAX;
        }
        app->catalog.settings.library_prune_audio_days.value = v;
        app->catalog.settings.library_prune_audio_days.origin = FARI_ORIGIN_SETTINGS;
        app->catalog.settings.library_prune_audio_days.present = true;
        if (v > 0) {
            app->state_store.prune_audio_days_last = fari_prune_days_clamp(v);
            (void)fari_ui_state_save(&app->state_store);
        }
    } else if (strncmp(key, "prep_entries.", 13U) == 0) {
        const char *rest = key + 13;
        const char *dot = strrchr(rest, '.');
        if (dot != NULL && dot > rest) {
            char eid[160] = "";
            size_t n = (size_t)(dot - rest);
            if (n >= sizeof eid) {
                n = sizeof eid - 1U;
            }
            memcpy(eid, rest, n);
            eid[n] = '\0';
            const char *field = dot + 1;
            int32_t ei = fari_prep_entry_find(&app->catalog, eid);
            if (ei >= 0) {
                if (strcmp(field, "hidden") == 0) {
                    app->catalog.prep_entries[ei].hidden = parse_bool_str(value);
                } else if (strcmp(field, "enabled") == 0) {
                    app->catalog.prep_entries[ei].enabled = parse_bool_str(value);
                } else if (strcmp(field, "effort") == 0) {
                    snprintf(app->catalog.prep_entries[ei].effort, sizeof app->catalog.prep_entries[ei].effort, "%s",
                             value);
                }
            }
        }
    }
    queue_settings_set(app, key, value);
    app->needs_redraw = true;
}

static void settings_do_unset(player_app *app, const char *key) {
    if (key == NULL || key[0] == '\0' || !voice_pref_apply_local(app, key, NULL)) {
        return;
    }
    if (strcmp(key, "prep.enabled") == 0) {
        app->catalog.settings.prep_enabled.value = app->catalog.settings.prep_enabled.config_value;
        app->catalog.settings.prep_enabled.origin = FARI_ORIGIN_DEFAULT;
        app->prep_enabled = app->catalog.settings.prep_enabled.value;
    } else if (strcmp(key, "prep.entry") == 0) {
        snprintf(app->catalog.settings.prep_entry.value, sizeof app->catalog.settings.prep_entry.value, "%s",
                 app->catalog.settings.prep_entry.config_value);
        app->catalog.settings.prep_entry.origin = FARI_ORIGIN_DEFAULT;
        snprintf(app->catalog.prep_entry, sizeof app->catalog.prep_entry, "%s", app->catalog.settings.prep_entry.value);
    } else if (strcmp(key, "prep.fallback_entry") == 0) {
        snprintf(app->catalog.settings.prep_fallback_entry.value,
                 sizeof app->catalog.settings.prep_fallback_entry.value, "%s",
                 app->catalog.settings.prep_fallback_entry.config_value);
        app->catalog.settings.prep_fallback_entry.origin = FARI_ORIGIN_DEFAULT;
        snprintf(app->catalog.prep_fallback_entry, sizeof app->catalog.prep_fallback_entry, "%s",
                 app->catalog.settings.prep_fallback_entry.value);
    } else if (strcmp(key, "speech.fallback_route") == 0) {
        snprintf(app->catalog.settings.speech_fallback_route.value,
                 sizeof app->catalog.settings.speech_fallback_route.value, "%s",
                 app->catalog.settings.speech_fallback_route.config_value);
        app->catalog.settings.speech_fallback_route.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "speech.local_fallback") == 0) {
        app->catalog.settings.speech_local_fallback.value = app->catalog.settings.speech_local_fallback.config_value;
        app->catalog.settings.speech_local_fallback.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "speech.expression") == 0) {
        snprintf(app->catalog.settings.speech_expression.value,
                 sizeof app->catalog.settings.speech_expression.value, "%s",
                 app->catalog.settings.speech_expression.config_value);
        app->catalog.settings.speech_expression.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "speech.sound_effects") == 0) {
        app->catalog.settings.speech_sound_effects.value = app->catalog.settings.speech_sound_effects.config_value;
        app->catalog.settings.speech_sound_effects.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "speech.horizon_seconds") == 0) {
        app->catalog.settings.speech_horizon_seconds.value = app->catalog.settings.speech_horizon_seconds.config_value;
        app->catalog.settings.speech_horizon_seconds.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "speech.max_in_flight") == 0) {
        app->catalog.settings.speech_max_in_flight.value = app->catalog.settings.speech_max_in_flight.config_value;
        app->catalog.settings.speech_max_in_flight.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "routing.zdr") == 0) {
        app->catalog.settings.routing_zdr.value = app->catalog.settings.routing_zdr.config_value;
        app->catalog.settings.routing_zdr.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "routing.training") == 0) {
        app->catalog.settings.routing_training.value = app->catalog.settings.routing_training.config_value;
        app->catalog.settings.routing_training.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "routing.max_cost_usd") == 0) {
        app->catalog.settings.routing_max_cost_usd.value = app->catalog.settings.routing_max_cost_usd.config_value;
        app->catalog.settings.routing_max_cost_usd.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "library.keep") == 0) {
        snprintf(app->catalog.settings.library_keep.value, sizeof app->catalog.settings.library_keep.value, "%s",
                 app->catalog.settings.library_keep.config_value);
        app->catalog.settings.library_keep.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "region.then") == 0) {
        snprintf(app->catalog.settings.region_then.value, sizeof app->catalog.settings.region_then.value, "%s",
                 app->catalog.settings.region_then.config_value);
        app->catalog.settings.region_then.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "region.next") == 0) {
        snprintf(app->catalog.settings.region_next.value, sizeof app->catalog.settings.region_next.value, "%s",
                 app->catalog.settings.region_next.config_value);
        app->catalog.settings.region_next.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "logs.keep") == 0) {
        app->catalog.settings.logs_keep.value = app->catalog.settings.logs_keep.config_value;
        app->catalog.settings.logs_keep.origin = FARI_ORIGIN_DEFAULT;
    } else if (strcmp(key, "library.prune_audio_days") == 0) {
        app->catalog.settings.library_prune_audio_days.value =
            app->catalog.settings.library_prune_audio_days.config_value;
        app->catalog.settings.library_prune_audio_days.origin = FARI_ORIGIN_DEFAULT;
    }
    queue_settings_unset(app, key);
    app->needs_redraw = true;
}

/* A family's own voice wins over drawing one, so drawing puts it aside and "Same voice" brings it back. */
static void settings_choose_voices(player_app *app, fari_voice_choice choice) {
    static const char *const modes[3] = {"off", "random", "any"};
    fari_voice_prefs *vp = &app->catalog.voice_prefs;
    const fari_cast_family *home = fari_cast_active_family(&app->catalog, home_family(app));
    if (fari_setting_origin_readonly(vp->variety.origin)) {
        return;
    }
    if (home != NULL && !vp->voices_readonly) {
        char key[128];
        const char *route = compose_route(app);
        const char *own = fari_saved_voice(vp, route, home->id);
        snprintf(key, sizeof key, "speech.voices.%s", home->id);
        if (choice != FARI_VOICE_SAME && own != NULL) {
            snprintf(app->own_voice_before, sizeof app->own_voice_before, "%s", own);
            snprintf(app->own_voice_family, sizeof app->own_voice_family, "%s", home->id);
            /* Both the family's voice and the exact route's would go on winning over a drawn one. */
            if (fari_voice_pref_find(vp->voices, vp->voice_count, home->id) != NULL) {
                settings_do_unset(app, key);
            }
            if (fari_voice_pref_find(vp->voices, vp->voice_count, route) != NULL) {
                snprintf(key, sizeof key, "speech.voices.%s", route);
                settings_do_unset(app, key);
            }
        } else if (choice == FARI_VOICE_SAME && own == NULL && app->own_voice_before[0] != '\0' &&
                   strcmp(app->own_voice_family, home->id) == 0) {
            settings_do_set(app, key, app->own_voice_before);
        }
    }
    if (strcmp(vp->variety.value, modes[choice]) != 0) {
        settings_do_set(app, "speech.voice_variety", modes[choice]);
    }
    app->needs_redraw = true;
}

static void settings_do_pin(player_app *app, const char *entry_id, const char *tag) {
    if (entry_id == NULL || entry_id[0] == '\0') {
        return;
    }
    int32_t ei = fari_prep_entry_find(&app->catalog, entry_id);
    if (ei >= 0) {
        if (tag == NULL || tag[0] == '\0') {
            app->catalog.prep_entries[ei].pin.active = false;
            app->catalog.prep_entries[ei].pin.tag[0] = '\0';
            app->catalog.prep_entries[ei].pin.discount = 0.0;
            app->catalog.prep_entries[ei].pin.state[0] = '\0';
        } else {
            app->catalog.prep_entries[ei].pin.active = true;
            snprintf(app->catalog.prep_entries[ei].pin.tag, sizeof app->catalog.prep_entries[ei].pin.tag, "%s", tag);
            snprintf(app->catalog.prep_entries[ei].pin.state, sizeof app->catalog.prep_entries[ei].pin.state, "active");
            for (size_t i = 0U; i < app->providers.count; ++i) {
                if (strcmp(app->providers.items[i].tag, tag) == 0) {
                    app->catalog.prep_entries[ei].pin.discount = app->providers.items[i].discount;
                    app->catalog.prep_entries[ei].pin.prompt_usd_per_mtok = app->providers.items[i].prompt_usd_per_mtok;
                    app->catalog.prep_entries[ei].pin.completion_usd_per_mtok =
                        app->providers.items[i].completion_usd_per_mtok;
                    break;
                }
            }
        }
    }
    queue_prep_pin(app, entry_id, tag);
    app->needs_redraw = true;
}

static void settings_submit_add_model(player_app *app) {
    if (app->settings_add_backend < 0 || (size_t)app->settings_add_backend >= app->catalog.prep_count) {
        return;
    }
    const fari_prep_item *be = &app->catalog.prep_items[app->settings_add_backend];
    char model_buf[96] = "";
    if (app->add_model_editor != NULL) {
        ush_text_view tv = ush_text_area_text(app->add_model_editor);
        size_t len = tv.len;
        while (len > 0U && (tv.data[len - 1U] == ' ' || tv.data[len - 1U] == '\n' || tv.data[len - 1U] == '\r')) {
            --len;
        }
        size_t off = 0U;
        while (off < len && tv.data[off] == ' ') {
            ++off;
        }
        size_t n = (len > off) ? (len - off) : 0U;
        if (n >= sizeof model_buf) {
            n = sizeof model_buf - 1U;
        }
        if (n > 0U) {
            memcpy(model_buf, tv.data + off, n);
            model_buf[n] = '\0';
        }
    }
    if (model_buf[0] == '\0') {
        if (app->settings_add_suggestion >= 0 && (size_t)app->settings_add_suggestion < be->model_count) {
            snprintf(model_buf, sizeof model_buf, "%s", be->models[app->settings_add_suggestion].id);
        } else if (be->model[0] != '\0') {
            snprintf(model_buf, sizeof model_buf, "%s", be->model);
        }
    }
    static const char *const efforts[3] = {"lowest", "low", "medium"};
    const char *eff = efforts[(app->settings_add_effort >= 0 && app->settings_add_effort < 3)
                                  ? app->settings_add_effort
                                  : 0];
    bool collides_curated = false;
    for (size_t i = 0U; i < app->catalog.prep_entry_count; ++i) {
        const fari_prep_entry *e = &app->catalog.prep_entries[i];
        if (strcmp(e->origin, "curated") == 0 && strcmp(e->backend, be->backend) == 0 &&
            strcmp(e->model, model_buf) == 0) {
            collides_curated = true;
            break;
        }
    }
    char eid[160];
    if (collides_curated) {
        snprintf(eid, sizeof eid, "%s:%s#%s", be->backend, model_buf, eff);
    } else {
        snprintf(eid, sizeof eid, "%s:%s", be->backend, model_buf);
    }
    char key[192];
    snprintf(key, sizeof key, "prep_entries.%s.effort", eid);
    queue_settings_set(app, key, eff);
    settings_switch_tab(app, FARI_SETTINGS_TAB_PREP);
}

static void refresh_output_metrics(player_app *app) {
    uint32_t ow = 0U;
    uint32_t oh = 0U;
    if (app->surface != NULL && ush_layer_surface_output_size(app->surface, &ow, &oh) && ow > 0U && oh > 0U) {
        app->output_w = ow;
        app->output_h = oh;
    } else if (app->output_w == 0U || app->output_h == 0U) {
        app->output_w = FARI_DEFAULT_OUTPUT_W;
        app->output_h = FARI_DEFAULT_OUTPUT_H;
    }
    if (app->surface != NULL) {
        const char *oname = ush_layer_surface_output_name(app->surface);
        if (oname != NULL && oname[0] != '\0') {
            snprintf(app->output_name, sizeof app->output_name, "%s", oname);
        }
    }
    if (app->output_name[0] == '\0') {
        snprintf(app->output_name, sizeof app->output_name, "default");
    }
}

static void sync_overlay_choices_into_store(player_app *app) {
    const fari_route_item *sel = current_route_item(app);
    if (sel != NULL && sel->id[0] != '\0') {
        app->state_store.has_choice_route = true;
        app->state_store.choice_is_setup = sel->is_setup;
        if (sel->is_setup) {
            snprintf(app->state_store.choice_setup, sizeof app->state_store.choice_setup, "%s", sel->id);
            snprintf(app->state_store.choice_route, sizeof app->state_store.choice_route, "%s", sel->route);
        } else {
            app->state_store.choice_setup[0] = '\0';
            snprintf(app->state_store.choice_route, sizeof app->state_store.choice_route, "%s", sel->route);
        }
    }
}

static void persist_ui_state(player_app *app) {
    sync_overlay_choices_into_store(app);
    app->state_store.recent_expanded = app->recent_expanded;
    app->state_store.keep_nothing = app->keep_nothing;
    if (app->state_restored) {
        /* A place taken beside a region is not where the user put the card. */
        const fari_geom *home = app->capture_has_saved_geom ? &app->capture_saved_geom : &app->geom;
        if (app->mode == FARI_MODE_COMPOSE) {
            app->saved_compose_w = app->geom.width;
            app->saved_compose_h = app->geom.height;
        } else if (app->mode == FARI_MODE_SETTINGS) {
            app->saved_customize_w = app->geom.width;
            app->saved_customize_h = app->geom.height;
        } else if (app->mode == FARI_MODE_PLAYBACK) {
            app->saved_playback_w = app->geom.width;
            app->saved_playback_h = app->geom.height;
        }
        fari_output_state entry = {
            .margin_left = home->margin_left,
            .margin_top = home->margin_top,
            .compose_w = app->saved_compose_w,
            .compose_h = app->saved_compose_h,
            .customize_w = app->saved_customize_w,
            .customize_h = app->saved_customize_h,
            .playback_w = app->saved_playback_w,
            .playback_h = app->saved_playback_h,
            .has_position = true,
        };
        snprintf(entry.output_name, sizeof entry.output_name, "%s",
                 app->output_name[0] != '\0' ? app->output_name : "default");
        fari_ui_state_upsert(&app->state_store, &entry);
    }
    (void)fari_ui_state_save(&app->state_store);
}

static bool font_dir_has_assets(const char *dir) {
    if (dir == NULL || dir[0] == '\0') {
        return false;
    }
    char probe[512];
    int n = snprintf(probe, sizeof probe, "%s/Archivo-Regular400.ttf", dir);
    return n > 0 && (size_t)n < sizeof probe && access(probe, R_OK) == 0;
}

static void resolve_font_dir(player_app *app) {
    if (app->font_dir[0] != '\0' && font_dir_has_assets(app->font_dir)) {
        return;
    }
    const char *env_dir = getenv("FARI_FONTS_DIR");
    if (font_dir_has_assets(env_dir)) {
        snprintf(app->font_dir, sizeof app->font_dir, "%s", env_dir);
        return;
    }
    char exe_path[448];
    ssize_t elen = readlink("/proc/self/exe", exe_path, sizeof exe_path - 1U);
    if (elen > 0) {
        exe_path[elen] = '\0';
        char *slash = strrchr(exe_path, '/');
        if (slash != NULL) {
            *slash = '\0';
            char cand[448];
            int n = snprintf(cand, sizeof cand, "%s/../fonts", exe_path);
            if (n > 0 && (size_t)n < sizeof cand && font_dir_has_assets(cand)) {
                snprintf(app->font_dir, sizeof app->font_dir, "%s", cand);
                return;
            }
            n = snprintf(cand, sizeof cand, "%s/../share/fari/fonts", exe_path);
            if (n > 0 && (size_t)n < sizeof cand && font_dir_has_assets(cand)) {
                snprintf(app->font_dir, sizeof app->font_dir, "%s", cand);
                return;
            }
        }
    }
    const char *xdg_data = getenv("XDG_DATA_HOME");
    if (xdg_data != NULL && xdg_data[0] != '\0') {
        char cand[448];
        int n = snprintf(cand, sizeof cand, "%s/fari/fonts", xdg_data);
        if (n > 0 && (size_t)n < sizeof cand && font_dir_has_assets(cand)) {
            snprintf(app->font_dir, sizeof app->font_dir, "%s", cand);
            return;
        }
    }
    const char *home = getenv("HOME");
    if (home != NULL && home[0] != '\0') {
        char cand[448];
        int n = snprintf(cand, sizeof cand, "%s/.local/share/fari/fonts", home);
        if (n > 0 && (size_t)n < sizeof cand && font_dir_has_assets(cand)) {
            snprintf(app->font_dir, sizeof app->font_dir, "%s", cand);
            return;
        }
    }
    if (font_dir_has_assets("gui/fonts")) {
        snprintf(app->font_dir, sizeof app->font_dir, "gui/fonts");
    } else if (font_dir_has_assets("/usr/share/fari/fonts")) {
        snprintf(app->font_dir, sizeof app->font_dir, "/usr/share/fari/fonts");
    }
}

static void sync_skin_state(player_app *app) {
    app->skin = fari_skin_get(app->theme.skin);
    app->ui_scale = (app->theme.scale >= 0.80f && app->theme.scale <= 1.35f) ? app->theme.scale : 1.0f;
    uint32_t accent_override = app->theme.accent_follows_skin ? 0U : app->theme.accent_rgba;
    fari_skin_resolve_palette(app->skin, app->theme.dark_theme, app->theme.opacity, accent_override, &app->pal);
}

static uint32_t skin_font_family(const player_app *app, uint8_t role) {
    int want = FARI_FAMILY_BASE + (int)role;
    int ui_fam = FARI_FAMILY_BASE + (int)FARI_FONT_UI;
    bool has_ui = false;
    for (size_t i = 0U; i < app->skin_faces.count; ++i) {
        if (app->skin_faces.faces[i].family == want) {
            return (uint32_t)want;
        }
        if (app->skin_faces.faces[i].family == ui_fam) {
            has_ui = true;
        }
    }
    return has_ui ? (uint32_t)ui_fam : (uint32_t)USH_FONT_FAMILY_SANS;
}

static float effective_card_radius(const player_app *app, float h, bool is_pill) {
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float rad = app->theme.radius_follows_skin ? (is_pill ? m.pill_radius : m.card_radius) : app->theme.corner_radius;
    if (rad < 0.0f) {
        if (is_pill && (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED)) {
            return fminf(h * 0.5f, 22.0f * app->ui_scale);
        }
        /* A capsule takes its rounding from the height it is heading to, so a card shrinking into
         * the pill keeps its corners instead of ballooning into an ellipse. */
        float settle_h = (app->morph.active && app->morph.to.height > 0U) ? (float)app->morph.to.height : h;
        return fminf(h, settle_h) * 0.5f;
    }
    float cap = h * 0.5f;
    return (rad > cap) ? cap : rad;
}

static float surface_scale_f(const player_app *app);
static ush_text_area_ops build_editor_ops(player_app *app, ush_text_measure_umber_ctx *mctx);
static void scroll_float_close(player_app *app, bool clean);
static void apply_surface_geometry(player_app *app, bool commit_now);
static void picker_rebuild(player_app *app, bool snap_to_selected);
static bool ensure_offscreen_renderer_ready(player_app *app, char *err, size_t err_cap);
static void offscreen_update_text_scale(player_app *app, int *out_pw, int *out_ph, float *out_sx, float *out_sy,
                                        float *out_ts);

static bool compose_editor_has_text(const player_app *app) {
    return app->editor != NULL && ush_text_area_text(app->editor).len > 0U;
}

/* The accents ROUTE offers, or NULL until they are known. */
static const fari_accent_list *route_accents(const player_app *app, const char *route) {
    for (size_t i = 0U; route != NULL && i < app->accents.count; ++i) {
        if (strcmp(app->accents.lists[i].route, route) == 0) {
            return &app->accents.lists[i];
        }
    }
    return NULL;
}

static const char *compose_route(const player_app *app) {
    const fari_route_item *item = current_route_item(app);
    return (item != NULL && item->route[0] != '\0') ? item->route : app->catalog.default_route;
}

/* The route that stands for a voice family: the chosen one, then the fallback, then the first listed. */
static const char *family_route(const player_app *app, const char *family) {
    if (fari_route_in_family(compose_route(app), family)) {
        return compose_route(app);
    }
    if (fari_route_in_family(app->catalog.settings.speech_fallback_route.value, family)) {
        return app->catalog.settings.speech_fallback_route.value;
    }
    for (size_t i = 0U; i < app->catalog.count; ++i) {
        if (fari_route_in_family(app->catalog.items[i].route, family)) {
            return app->catalog.items[i].route;
        }
    }
    return NULL;
}

static float surface_scale_f(const player_app *app);
static float snap_font_px(float logical_px, float scale);

/* The active family whose voices the chosen model speaks with. */
static int32_t home_family(const player_app *app) {
    size_t n = fari_cast_active_family_count(&app->catalog);
    for (size_t i = 0U; i < n; ++i) {
        const fari_cast_family *fam = fari_cast_active_family(&app->catalog, (int32_t)i);
        if (fam != NULL && fari_route_in_family(compose_route(app), fam->id)) {
            return (int32_t)i;
        }
    }
    return 0;
}

static fari_speech_view speech_view(const player_app *app) {
    return (fari_speech_view){.home = home_family(app),
                              .route = compose_route(app),
                              .family = app->per_model_family,
                              .per_model = app->show_per_model,
                              .avoided = app->show_avoided};
}

static bool reading_voice_set(const player_app *app) {
    return app->reading_accent[0] != '\0' || app->reading_gender[0] != '\0' || app->reading_surprise;
}

static bool reading_voice_warning(const player_app *app, char *out, size_t cap) {
    out[0] = '\0';
    return !app->reading_surprise &&
           fari_accent_warning(route_accents(app, compose_route(app)), app->reading_accent, out, cap);
}

/* What to add to the accent on the voice chip when the chosen model may not follow it. */
static const char *reading_voice_doubt(const player_app *app) {
    const fari_accent_list *list = route_accents(app, compose_route(app));
    char note[96];
    if (!reading_voice_warning(app, note, sizeof note)) {
        return NULL;
    }
    const fari_accent *a = fari_accent_find(list, app->reading_accent);
    return (a != NULL && strcmp(a->support, "unavailable") == 0) ? "not here" : "may not hold";
}

static void reading_voice_label(const player_app *app, char *out, size_t cap) {
    bool low = app->skin->metrics.lowercase;
    fari_reading_voice_label(route_accents(app, compose_route(app)), app->reading_accent, app->reading_gender,
                             app->reading_surprise, "Usual voice", out, cap);
    out[0] = low ? (char)tolower((unsigned char)out[0]) : out[0];
}

/* Width of STR in logical pixels, estimated while nothing can measure it yet. */
static float text_width(const player_app *app, const char *str, fari_font font) {
    umber *core = app_measure_core(app);
    float ds = surface_scale_f(app);
    if (core != NULL && ds > 0.0f) {
        umber_extent ext = umber_measure(core, str, (uint32_t)strlen(str), snap_font_px(font.size * app->ui_scale, ds),
                                         (int)font.weight, skin_font_family(app, font.role), 0.0f, NULL, 0U);
        if (ext.width > 0.0f) {
            return ext.width / ds;
        }
    }
    return font.size * app->ui_scale * 0.58f * (float)strlen(str);
}

/* The instruction line at rest. */
static fari_steer_slot steer_slot_at_rest(const player_app *app) {
    if (!app->steer_open || app->steer_editor == NULL) {
        return (fari_steer_slot){0};
    }
    float s = app->ui_scale;
    char label[64];
    reading_voice_label(app, label, sizeof label);
    float w = text_width(app, label, app->skin->type.pill_small) + 36.0f * s;
    const char *doubt = reading_voice_doubt(app);
    if (doubt != NULL) {
        float said = 6.0f * s + text_width(app, doubt, app->skin->type.kbd);
        /* The doubt is written out as long as the instruction keeps its single row beside it. */
        ush_text_view tv = ush_text_area_text(app->steer_editor);
        char words[128] = "";
        size_t n = (tv.len < sizeof words) ? tv.len : sizeof words - 1U;
        memcpy(words, (n > 0U) ? tv.data : "", n);
        float row = text_width(app, words, app->skin->type.editor) + 100.0f * s;
        w += (row + w + said <= (float)app->geom.width - 2.0f * app->skin->metrics.pad_x * s) ? said : 12.0f * s;
    }
    return (fari_steer_slot){.text_h = fmaxf(1.0f, app->steer_text_h),
                             .voice_w = w,
                             .has_text = ush_text_area_text(app->steer_editor).len > 0U,
                             .tray = app->voice_tray};
}

static fari_steer_slot compose_steer_slot(const player_app *app) {
    fari_steer_slot slot = steer_slot_at_rest(app);
    if (!app->steer_moving || !app->morph.active || app->morph_kind != FARI_MORPH_NONE) {
        return slot;
    }
    float to = fari_steer_height(app->skin, app->ui_scale, slot);
    slot.moving_h = fmaxf(0.01f, app->steer_from_h + (to - app->steer_from_h) * app->morph_ease);
    /* A closing line and a closing choice stay in place until they are covered. */
    slot.text_h = fmaxf(1.0f, slot.text_h > 0.0f ? slot.text_h : app->steer_text_h);
    slot.tray = slot.tray || app->steer_from_tray;
    return slot;
}

static fari_compose_layout compose_layout(const player_app *app, float w, float h) {
    fari_compose_layout L = fari_layout_compose_steer(app->skin, app->ui_scale, w, h, app->has_audio, app->recent.count,
                                                      app->recent_expanded, compose_steer_slot(app));
    fari_compose_add_capture(app->skin, app->ui_scale, app->scroll.offered, app->box_picture[0] != '\0', &L);
    return L;
}

/* Fits the instruction's height to its text at card width W, up to a few lines. */
static void measure_steer(player_app *app, float w) {
    if (!app->steer_open || app->steer_editor == NULL) {
        return;
    }
    fari_compose_layout L = compose_layout(app, w, 400.0f);
    float ds = surface_scale_f(app);
    ush_text_measure_umber_ctx mctx = {0};
    ush_text_area_ops ops = build_editor_ops(app, &mctx);
    ush_text_area_ensure_layout(app->steer_editor, L.steer_inner.w * ds, (mctx.core != NULL) ? &ops : NULL);
    ush_text_area_line first = {0};
    float line = ush_text_area_line_at(app->steer_editor, 0U, &first) ? first.height / ds : 0.0f;
    float h = ush_text_area_content_height(app->steer_editor) / ds;
    app->steer_text_h = (line > 0.0f) ? fminf(h, line * (float)FARI_STEER_MAX_LINES) : 0.0f;
}

static bool steer_has_text(const player_app *app) {
    return app->steer_editor != NULL && ush_text_area_text(app->steer_editor).len > 0U;
}

/* The text box wins whenever something else has just focused it. */
static bool steer_has_focus(const player_app *app) {
    return app->steer_open && app->steer_editor != NULL && ush_text_area_is_focused(app->steer_editor) &&
           (app->editor == NULL || !ush_text_area_is_focused(app->editor));
}

typedef enum text_hint_mode {
    TEXT_HINT_NONE = 0,
    TEXT_HINT_HOVER,
    TEXT_HINT_COST,
    TEXT_HINT_DELETED,
    TEXT_HINT_UNKEPT,
    TEXT_HINT_CAPTURE,
} text_hint_mode;

/* "Deleted <title>" cut at a character boundary; the hint lane ellipsizes what still does not fit. */
static void format_deleted_hint(const char *title, bool lower, char *out, size_t cap) {
    int n = snprintf(out, cap, "%s %s", lower ? "deleted" : "Deleted", title[0] != '\0' ? title : "reading");
    if (n < 0 || (size_t)n < cap) {
        return;
    }
    size_t end = cap - 1U;
    while (end > 0U && ((unsigned char)out[end - 1U] & 0xC0U) == 0x80U) {
        --end;
    }
    if (end > 0U && ((unsigned char)out[end - 1U] & 0x80U) != 0U) {
        --end;
    }
    out[end] = '\0';
}

/* A run started elsewhere is not this process's to stop, so its reading cannot be deleted from here. */
static bool forget_available(const player_app *app) {
    return app->spoken.reading_id[0] != '\0' && (!app->standalone_status || app->offscreen.enabled);
}

static bool footer_has_badge(const player_app *app) {
    return app->spoken.unkept || forget_available(app);
}

static fari_nowplaying_layout nowplaying_layout(const player_app *app, float w, float h) {
    fari_nowplaying_layout L = fari_layout_nowplaying_offer(app->skin, app->ui_scale, w, h, footer_has_badge(app),
                                                            &app->spoken.facts, app->scroll.offered);
    if (app->spoken.picture[0] != '\0') {
        fari_nowplaying_add_picture(&L, app->ui_scale);
    }
    return L;
}

/* The speaker described above the text: the one last pointed at, or the first whose voice was drawn. */
static int32_t heard_speaker(const player_app *app) {
    const fari_reading_facts *facts = &app->spoken.facts;
    if (app->spoken.cast_focus > 0 && (size_t)app->spoken.cast_focus <= facts->cast_count) {
        return app->spoken.cast_focus - 1;
    }
    for (size_t i = 0U; i < facts->cast_count; ++i) {
        if (facts->cast[i].drawn) {
            return (int32_t)i;
        }
    }
    return -1;
}

/* The route that speaks the text on show. */
static const char *heard_route(const player_app *app) {
    return (app->spoken.route[0] != '\0') ? app->spoken.route : compose_route(app);
}

static const char *voice_family(const player_app *app, const char *voice) {
    const fari_cast_snapshot *cast = &app->catalog.cast;
    const char *route = heard_route(app);
    for (size_t i = 0U; i < cast->family_count; ++i) {
        if (fari_route_in_family(route, cast->families[i].id)) {
            return cast->families[i].id;
        }
    }
    for (size_t i = 0U; i < cast->family_count; ++i) {
        if (fari_cast_voice_find(&cast->families[i], voice) >= 0) {
            return cast->families[i].id;
        }
    }
    return "";
}

/* Whether VOICE is the saved one, which reads even when it is never drawn. */
static bool voice_is_saved(const player_app *app, const char *voice) {
    const char *saved = fari_saved_voice(&app->catalog.voice_prefs, heard_route(app), voice_family(app, voice));
    return saved != NULL && strcasecmp(saved, voice) == 0;
}

/* The decision about the described voice, or NULL while there is none. */
static heard_voice *heard_find(player_app *app, const char *voice) {
    for (size_t i = 0U; i < app->spoken.heard_count; ++i) {
        if (strcmp(app->spoken.heard[i].voice, voice) == 0) {
            return &app->spoken.heard[i];
        }
    }
    return NULL;
}

static heard_state heard_state_now(const player_app *app) {
    int32_t at = heard_speaker(app);
    for (size_t i = 0U; at >= 0 && i < app->spoken.heard_count; ++i) {
        if (strcmp(app->spoken.heard[i].voice, app->spoken.facts.cast[at].voice) == 0) {
            return app->spoken.heard[i].state;
        }
    }
    return HEARD_OPEN;
}

/* Keeps or refuses the described voice. It is shown at once and saved behind the playing audio. */
static void heard_decide(player_app *app, heard_state state) {
    int32_t at = heard_speaker(app);
    if (at < 0 || !app->spoken.facts.cast[at].drawn || app->spoken.facts.cast[at].voice[0] == '\0') {
        return;
    }
    char voice[64];
    snprintf(voice, sizeof voice, "%s", app->spoken.facts.cast[at].voice);
    heard_voice *hv = heard_find(app, voice);
    if (hv == NULL) {
        if (app->spoken.heard_count >= (size_t)FARI_MAX_FACT_VOICES) {
            return;
        }
        hv = &app->spoken.heard[app->spoken.heard_count++];
        *hv = (heard_voice){0};
        snprintf(hv->voice, sizeof hv->voice, "%s", voice);
        snprintf(hv->family, sizeof hv->family, "%s", voice_family(app, voice));
    }
    if (hv->state == HEARD_KEPT || hv->state == HEARD_AVOIDED) {
        return;
    }
    fari_voice_prefs *vp = &app->catalog.voice_prefs;
    const char *route = heard_route(app);
    hv->state = state;
    if (state == HEARD_KEPT) {
        const char *own = fari_voice_pref_find(vp->voices, vp->voice_count, hv->family);
        const char *exact = fari_voice_pref_find(vp->voices, vp->voice_count, route);
        snprintf(hv->own, sizeof hv->own, "%s", (own != NULL) ? own : "");
        snprintf(hv->route_own, sizeof hv->route_own, "%s", (exact != NULL) ? exact : "");
        snprintf(hv->route, sizeof hv->route, "%s", route);
        hv->was_avoided = fari_voice_avoided(vp, hv->family, voice);
        fari_voice_pref_put(vp->voices, &vp->voice_count, hv->family, voice);
        if (exact != NULL) {
            fari_voice_pref_put(vp->voices, &vp->voice_count, route, voice);
        }
        fari_voice_avoid_put(vp, hv->family, voice, false);
        queue_settings_op(app, SETTINGS_OP_VOICE_KEEP, voice, route);
    } else {
        fari_voice_avoid_put(vp, hv->family, voice, true);
        queue_settings_op(app, SETTINGS_OP_VOICE_AVOID, voice, route);
    }
    app->needs_redraw = true;
}

static void settings_do_set(player_app *app, const char *key, const char *value);
static void settings_do_unset(player_app *app, const char *key);

static void heard_undo(player_app *app) {
    int32_t at = heard_speaker(app);
    heard_voice *hv = (at >= 0) ? heard_find(app, app->spoken.facts.cast[at].voice) : NULL;
    if (hv == NULL) {
        return;
    }
    if (hv->state == HEARD_KEPT) {
        char key[128];
        snprintf(key, sizeof key, "speech.voices.%s", hv->family);
        if (hv->own[0] != '\0') {
            settings_do_set(app, key, hv->own);
        } else {
            settings_do_unset(app, key);
        }
        if (hv->route_own[0] != '\0') {
            snprintf(key, sizeof key, "speech.voices.%s", hv->route);
            settings_do_set(app, key, hv->route_own);
        }
        if (hv->was_avoided) {
            fari_voice_avoid_put(&app->catalog.voice_prefs, hv->family, hv->voice, true);
            queue_settings_op(app, SETTINGS_OP_VOICE_AVOID, hv->voice, hv->route);
        }
    } else if (hv->state == HEARD_AVOIDED) {
        fari_voice_avoid_put(&app->catalog.voice_prefs, hv->family, hv->voice, false);
        queue_settings_op(app, SETTINGS_OP_VOICE_ALLOW, hv->voice,
                          heard_route(app));
    }
    hv->state = HEARD_OPEN;
    app->needs_redraw = true;
}

/* Describes the next speaker in the direction DIR. */
static void heard_step(player_app *app, int dir) {
    int32_t n = (int32_t)app->spoken.facts.cast_count;
    if (n > 1) {
        app->spoken.cast_focus = (heard_speaker(app) + dir + n) % n + 1;
        app->needs_redraw = true;
    }
}

/* What the Region button says, which is also how far its capture has come. */
static const char *region_label(const player_app *app) {
    static const char *const names[CAPTURE_STEP_COUNT] = {"Region", "Selecting", "Reading", "Starting", "Finish"};
    static const char *const low[CAPTURE_STEP_COUNT] = {"region", "selecting", "reading", "starting", "finish"};
    return app->skin->metrics.lowercase ? low[app->capture.step] : names[app->capture.step];
}

static const char *region_hint(const player_app *app, bool lower) {
    if (app->capture.step == CAPTURE_SCROLLING) {
        return lower ? "read what was scrolled" : "Read what was scrolled";
    }
    if (app->capture.step != CAPTURE_NONE) {
        return lower ? "cancel" : "Cancel";
    }
    if (strcmp(app->catalog.settings.region_then.value, "read") == 0) {
        return lower ? "shift: to text" : "Shift: to text";
    }
    return lower ? "shift: speak it" : "Shift: speak it";
}

static uint8_t compose_text_hint_target(const player_app *app, char *out, size_t cap, bool *out_warning) {
    if (out != NULL && cap > 0U) {
        out[0] = '\0';
    }
    if (out_warning != NULL) {
        *out_warning = false;
    }
    if (app->mode != FARI_MODE_COMPOSE || app->picker_open) {
        return 0U;
    }
    bool has_text = compose_editor_has_text(app);
    bool lower = app->skin->metrics.lowercase;
    const char *hover = NULL;
    switch (app->hover_hit.kind) {
    case FARI_HIT_BTN_TEXT_STEER:
        hover = lower ? "say how to read this (C-i)" : "Say how to read this (Ctrl+I)";
        break;
    case FARI_HIT_STEER_VOICE:
        hover = lower ? "voice, this reading only" : "Voice, this reading only";
        break;
    case FARI_HIT_STEER_CLEAR:
        hover = lower ? "clear the instruction" : "Clear the instruction";
        break;
    case FARI_HIT_BTN_TEXT_GHOST:
        if (app->keep_nothing) {
            hover = lower ? "on: nothing you speak is kept" : "On: nothing you speak is kept";
        } else {
            hover = lower ? "speak without keeping anything" : "Speak without keeping anything";
        }
        break;
    case FARI_HIT_BTN_TEXT_PASTE:
        hover = has_text ? (lower ? "paste & replace (shift: speak)" : "Paste & replace (Shift: speak)")
                         : (lower ? "paste clipboard (shift: speak)" : "Paste clipboard (Shift: speak)");
        break;
    case FARI_HIT_BTN_REGION:
        hover = region_hint(app, lower);
        break;
    case FARI_HIT_BTN_PICTURE:
        hover = lower ? "picture" : "Picture";
        break;
    case FARI_HIT_BTN_SCROLL:
        hover = lower ? "whole page" : "Whole page";
        break;
    case FARI_HIT_BTN_TEXT_SELECT_ALL:
        if (has_text) {
            hover = lower ? "select all (C-a)" : "Select all (Ctrl+A)";
        }
        break;
    case FARI_HIT_BTN_TEXT_CLEAR:
        if (has_text) {
            hover = lower ? "clear text" : "Clear text";
        }
        break;
    default:
        break;
    }
    if (hover != NULL) {
        if (out != NULL && cap > 0U) {
            (void)snprintf(out, cap, "%s", hover);
        }
        return TEXT_HINT_HOVER;
    }
    if (app->capture.note_until_ms != 0U) {
        if (out != NULL && cap > 0U) {
            (void)snprintf(out, cap, "%.90s", app->capture.note);
        }
        if (out_warning != NULL) {
            *out_warning = !app->capture.note_plain;
        }
        return TEXT_HINT_CAPTURE;
    }
    if (out != NULL && cap > 0U && fari_forget_failed_active(&app->forget, mono_ms())) {
        (void)snprintf(out, cap, "%s", lower ? "could not delete that reading" : "Could not delete that reading");
        if (out_warning != NULL) {
            *out_warning = true;
        }
        return TEXT_HINT_DELETED;
    }
    if (out != NULL && cap > 0U && app->forget.offered) {
        format_deleted_hint(app->forget.item.title, lower, out, cap);
        return TEXT_HINT_DELETED;
    }
    uint8_t resting = TEXT_HINT_NONE;
    if (app->keep_nothing && out != NULL && cap > 0U) {
        (void)snprintf(out, cap, "%s", lower ? "nothing is kept" : "Nothing is kept");
        resting = TEXT_HINT_UNKEPT;
    }
    if (!has_text || app->editor == NULL) {
        return resting;
    }
    ush_text_view tv = ush_text_area_text(app->editor);
    size_t chars = fari_utf8_char_count(tv.data, tv.len);
    const char *backend = active_prep_backend(app);
    const char *prep_val = (app->prep_enabled && backend != NULL) ? backend : "none";
    bool over_limit = false;
    if (fari_compose_cost_estimate(&app->catalog, app->selected_idx, app->prep_enabled, prep_val,
                                   active_prep_model(app), chars, lower, out, cap, &over_limit)) {
        if (out_warning != NULL) {
            *out_warning = over_limit;
        }
        return TEXT_HINT_COST;
    }
    return resting;
}

static bool compose_text_hint_animating(const player_app *app) {
    if (app->mode != FARI_MODE_COMPOSE) {
        return false;
    }
    char target_text[96] = "";
    bool target_warn = false;
    uint8_t target_mode = compose_text_hint_target(app, target_text, sizeof target_text, &target_warn);
    if (app->text_hint_shown_mode != target_mode) {
        return true;
    }
    float target_alpha = (target_mode != 0U) ? 1.0f : 0.0f;
    return fabsf(app->text_hint_alpha - target_alpha) > 0.001f ||
           (target_alpha == 0.0f && app->text_hint_text[0] != '\0');
}

static void step_compose_text_hint(player_app *app, uint64_t now_ms, bool snap) {
    char target_text[96] = "";
    bool target_warn = false;
    uint8_t target_mode = compose_text_hint_target(app, target_text, sizeof target_text, &target_warn);
    if (snap) {
        app->text_hint_shown_mode = target_mode;
        app->text_hint_shown_warning = target_warn;
        (void)fari_text_hint_step(&app->text_hint_alpha, &app->text_hint_last_ms, app->text_hint_text,
                                  sizeof app->text_hint_text, target_mode != 0U ? target_text : NULL, now_ms, true);
        return;
    }
    if (app->text_hint_shown_mode != 0U && target_mode != 0U && app->text_hint_shown_mode != target_mode) {
        bool still = fari_text_hint_step(&app->text_hint_alpha, &app->text_hint_last_ms, app->text_hint_text,
                                         sizeof app->text_hint_text, NULL, now_ms, false);
        if (!still || app->text_hint_alpha <= 0.001f) {
            app->text_hint_shown_mode = target_mode;
            app->text_hint_shown_warning = target_warn;
            app->text_hint_alpha = 0.0f;
            app->text_hint_last_ms = now_ms;
            (void)snprintf(app->text_hint_text, sizeof app->text_hint_text, "%s", target_text);
        }
        return;
    }
    if (target_mode != 0U) {
        app->text_hint_shown_mode = target_mode;
        app->text_hint_shown_warning = target_warn;
    }
    bool still = fari_text_hint_step(&app->text_hint_alpha, &app->text_hint_last_ms, app->text_hint_text,
                                     sizeof app->text_hint_text, target_mode != 0U ? target_text : NULL, now_ms, false);
    if (target_mode == 0U && !still) {
        app->text_hint_shown_mode = 0U;
        app->text_hint_shown_warning = false;
    }
}

static void reset_compose_text_hint(player_app *app) {
    app->text_hint_alpha = 0.0f;
    app->text_hint_last_ms = 0U;
    app->text_hint_text[0] = '\0';
    app->text_hint_shown_mode = 0U;
    app->text_hint_shown_warning = false;
}

static uint32_t compose_desired_height(player_app *app, uint32_t card_w, uint32_t card_h) {
    const fari_skin *skin = (app->skin != NULL) ? app->skin : fari_skin_get(app->theme.skin);
    float s = (app->ui_scale >= 0.80f && app->ui_scale <= 1.35f) ? app->ui_scale : 1.0f;
    float content_h = 0.0f;
    float line_h = 0.0f;
    if (app->editor != NULL) {
        if (app->offscreen.enabled) {
            char oerr[128] = "";
            if (ensure_offscreen_renderer_ready(app, oerr, sizeof oerr)) {
                offscreen_update_text_scale(app, NULL, NULL, NULL, NULL, NULL);
            }
        }
        measure_steer(app, (float)card_w);
        fari_compose_layout L = compose_layout(app, (float)card_w, (float)card_h);
        float ds = surface_scale_f(app);
        ush_text_measure_umber_ctx mctx = {0};
        ush_text_area_ops ops = build_editor_ops(app, &mctx);
        const ush_text_area_ops *ops_ptr = (mctx.core != NULL) ? &ops : NULL;
        ush_text_area_ensure_layout(app->editor, L.text_inner.w * ds, ops_ptr);
        content_h = ush_text_area_content_height(app->editor) / ds;
        ush_text_area_line line0 = {0};
        if (ush_text_area_line_at(app->editor, 0U, &line0) && line0.height > 0.0f) {
            line_h = line0.height / ds;
        }
    }
    return fari_compose_auto_height_steer(skin, s, content_h, line_h, app->compose_floor_h, app->output_h,
                                          app->recent.count, app->recent_expanded, steer_slot_at_rest(app));
}

static void preferred_mode_size(const player_app *app, fari_ui_mode mode, uint32_t *out_w, uint32_t *out_h) {
    const fari_skin *skin = (app->skin != NULL) ? app->skin : fari_skin_get(app->theme.skin);
    float s = (app->ui_scale >= 0.80f && app->ui_scale <= 1.35f) ? app->ui_scale : 1.0f;
    if (mode == FARI_MODE_PLAYBACK) {
        fari_playback_size(skin, s, out_w, out_h);
        return;
    }
    if (mode == FARI_MODE_NOWPLAYING) {
        *out_w = (uint32_t)lroundf(470.0f * s);
        *out_h = (uint32_t)lroundf(300.0f * s);
        return;
    }
    if (mode == FARI_MODE_COMPOSE) {
        *out_w = (uint32_t)lroundf(460.0f * s);
        *out_h = fari_compose_auto_height_steer(skin, s, 0.0f, 0.0f, app->compose_floor_h, app->output_h,
                                                app->recent.count, app->recent_expanded, steer_slot_at_rest(app));
        return;
    }
    if (mode == FARI_MODE_SETTINGS) {
        float pref_w = (skin->metrics.select == FARI_SELECT_TALLY) ? 484.0f : 460.0f;
        *out_w = (uint32_t)lroundf(pref_w * s);
        *out_h = (uint32_t)lroundf(420.0f * s);
        return;
    }
    *out_w = 0U;
    *out_h = 0U;
}

static void clear_morph(player_app *app) {
    app->morph.active = false;
    app->morph_kind = FARI_MORPH_NONE;
    app->morph_ease = 1.0f;
}

static void clear_drawer_shifts(player_app *app) {
    app->drawer_shifted = false;
    app->compose_drawer_shifted = false;
    app->settings_drawer_shifted = false;
    app->pill_drawer_shifted = false;
    app->mode_drawer_shifted = false;
}

static float morph_ease_at(const fari_morph *m, uint64_t now_ms) {
    if (!m->active || m->duration_ms == 0U || now_ms >= m->start_ms + (uint64_t)m->duration_ms) {
        return 1.0f;
    }
    float t = (now_ms > m->start_ms) ? (float)(now_ms - m->start_ms) / (float)m->duration_ms : 0.0f;
    if (t < 0.0f) {
        t = 0.0f;
    } else if (t > 1.0f) {
        t = 1.0f;
    }
    float inv = 1.0f - t;
    return 1.0f - inv * inv * inv;
}

static fari_geom sample_app_morph(player_app *app, uint64_t now_ms) {
    float ease = morph_ease_at(&app->morph, now_ms);
    fari_geom g = fari_morph_sample(&app->morph, app->mode, now_ms, app->output_w, app->output_h);
    app->morph_ease = ease;
    if (!app->morph.active) {
        app->morph_kind = FARI_MORPH_NONE;
        app->morph_ease = 1.0f;
    }
    return g;
}

static void compose_fit_height_ex(player_app *app, bool animate, bool is_recent_toggle, bool prev_expanded) {
    if (app->mode != FARI_MODE_COMPOSE || app->editor == NULL ||
        app->active_action == ACTION_RESIZE_BOTTOM || app->active_action == ACTION_RESIZE_CORNER) {
        return;
    }
    refresh_output_metrics(app);
    sync_skin_state(app);
    uint64_t now = mono_ms();
    bool was_recent_morph = app->morph.active && app->morph_kind == FARI_MORPH_RECENT_TOGGLE;
    float prev_to_h = app->morph_recent_to_h;
    float prev_expanded_h = app->morph_recent_expanded_h;
    bool prev_to_expanded = app->morph_recent_to_expanded;
    float prev_prog = was_recent_morph
                          ? (app->morph_recent_start_prog +
                             (1.0f - app->morph_recent_start_prog) * morph_ease_at(&app->morph, now))
                          : 0.0f;

    fari_geom base = app->morph.active ? app->morph.to : app->geom;
    uint32_t target_h = compose_desired_height(app, base.width, base.height);
    if (target_h == base.height) {
        if (!app->steer_moving) {
            app->steer_drawn_h = fari_steer_height(app->skin, app->ui_scale, steer_slot_at_rest(app));
        }
        return;
    }
    float steer_from = app->steer_drawn_h;
    float steer_to = fari_steer_height(app->skin, app->ui_scale, steer_slot_at_rest(app));
    fari_geom target = fari_compose_resize_geometry(base, base.width, target_h, app->output_w, app->output_h,
                                                    &app->compose_drawer_shifted, &app->compose_drawer_saved_top);
    if (animate && !app->theme.reduced_motion && (app->surface != NULL || app->offscreen.enabled)) {
        fari_morph_start(&app->morph, app->geom, target, now, false);
        app->steer_moving = app->morph.active && !is_recent_toggle && fabsf(steer_to - steer_from) > 0.5f;
        app->steer_from_h = steer_from;
        app->steer_from_tray = app->steer_drawn_tray;
        if (is_recent_toggle && app->morph.active) {
            app->morph_kind = FARI_MORPH_RECENT_TOGGLE;
            app->morph_ease = 0.0f;
            if (was_recent_morph && prev_expanded == prev_to_expanded && prev_to_expanded != app->recent_expanded) {
                app->morph_recent_from_h = prev_to_h;
                app->morph_recent_from_expanded = prev_to_expanded;
                app->morph_recent_to_h = (float)target.height;
                app->morph_recent_to_expanded = app->recent_expanded;
                app->morph_recent_expanded_h =
                    fmaxf(prev_expanded_h, prev_expanded ? (float)base.height : (float)target.height);
                app->morph_recent_start_prog = fminf(1.0f, fmaxf(0.0f, 1.0f - prev_prog));
            } else {
                app->morph_recent_from_h = (float)base.height;
                app->morph_recent_from_expanded = prev_expanded;
                app->morph_recent_to_h = (float)target.height;
                app->morph_recent_to_expanded = app->recent_expanded;
                app->morph_recent_expanded_h = prev_expanded ? (float)base.height : (float)target.height;
                app->morph_recent_start_prog = 0.0f;
            }
        } else {
            app->morph_kind = FARI_MORPH_NONE;
            app->morph_ease = app->morph.active ? 0.0f : 1.0f;
        }
    } else {
        clear_morph(app);
        app->steer_drawn_h = steer_to;
        app->steer_drawn_tray = app->voice_tray;
        app->geom = target;
        apply_surface_geometry(app, true);
    }
    if (app->picker_open) {
        picker_rebuild(app, false);
    }
    app->needs_redraw = true;
}

static void compose_fit_height(player_app *app, bool animate) {
    compose_fit_height_ex(app, animate, false, app->recent_expanded);
}

static void picker_clamp_scroll(player_app *app) {
    float max_scroll = fmaxf(0.0f, app->picker_model.content_h - app->picker_layout.list.h);
    if (app->picker_scroll < 0.0f) {
        app->picker_scroll = 0.0f;
    } else if (app->picker_scroll > max_scroll) {
        app->picker_scroll = max_scroll;
    }
}

static void picker_ensure_cursor_visible(player_app *app) {
    if (app->picker_cursor >= app->picker_model.count) {
        return;
    }
    const fari_picker_entry *e = &app->picker_model.entries[app->picker_cursor];
    if (e->y < app->picker_scroll) {
        app->picker_scroll = e->y;
    } else if (e->y + e->h > app->picker_scroll + app->picker_layout.list.h) {
        app->picker_scroll = (e->y + e->h) - app->picker_layout.list.h;
    }
    picker_clamp_scroll(app);
}

/* Entry index of the row that stands for the current choice in the open dropdown. */
static size_t picker_selected_entry(const player_app *app) {
    const fari_picker_model *pm = &app->picker_model;
    for (size_t i = 0U; i < pm->count; ++i) {
        if (pm->entries[i].kind == FARI_PICKER_ITEM && (size_t)pm->entries[i].index == app->selected_idx) {
            return i;
        }
    }
    return pm->count;
}

/* Lays the dropdown out for the current catalog, filter and card. The cursor stays on its route. */
static void picker_layout_update(player_app *app, bool snap_to_selected) {
    sync_skin_state(app);
    int32_t cursor_item = -1;
    if (app->picker_cursor < app->picker_model.count &&
        app->picker_model.entries[app->picker_cursor].kind == FARI_PICKER_ITEM) {
        cursor_item = (int32_t)app->picker_model.entries[app->picker_cursor].index;
    }
    fari_picker_build(&app->catalog, app->picker_filter, app->skin, app->ui_scale, &app->picker_model);
    float max_picker_h = (float)app->output_h * 0.60f;
    fari_compose_layout cl = compose_layout(app, (float)app->geom.width, (float)app->geom.height);
    /* The dropdown hangs off the whole chip row, which the model chip widens to cover. */
    fari_rect row = {cl.route_picker.x, cl.route_picker.y,
                     cl.prep_toggle.x + cl.prep_toggle.w - cl.route_picker.x, cl.route_picker.h};
    float row_top = (float)app->geom.margin_top + row.y;
    float room_above = fminf(max_picker_h, fmaxf(0.0f, row_top - (float)FARI_VIEWPORT_MARGIN));
    float room_below =
        fminf(max_picker_h, fmaxf(0.0f, (float)app->output_h - (float)FARI_VIEWPORT_MARGIN - (row_top + row.h)));
    app->picker_layout = fari_layout_picker(app->skin, app->ui_scale, (float)app->geom.width,
                                            (float)app->geom.height, app->picker_model.content_h, room_above,
                                            room_below, row);

    size_t first_item = app->picker_model.count;
    size_t kept_item = app->picker_model.count;
    for (size_t i = app->picker_model.count; i > 0U; --i) {
        const fari_picker_entry *e = &app->picker_model.entries[i - 1U];
        if (e->kind == FARI_PICKER_ITEM) {
            first_item = i - 1U;
            kept_item = ((int32_t)e->index == cursor_item) ? i - 1U : kept_item;
        }
    }
    size_t sel_entry = picker_selected_entry(app);
    if (snap_to_selected && sel_entry < app->picker_model.count) {
        app->picker_cursor = sel_entry;
    } else if (kept_item < app->picker_model.count) {
        app->picker_cursor = kept_item;
    } else {
        app->picker_cursor = (sel_entry < app->picker_model.count) ? sel_entry : first_item;
    }
    picker_ensure_cursor_visible(app);
}

/* Lays an open dropdown out again and gives the overlay surface the room it now needs, on whichever
 * side it opens and whether or not it has a surface of its own. */
static void picker_rebuild(player_app *app, bool snap_to_selected) {
    picker_layout_update(app, snap_to_selected);
    apply_surface_geometry(app, true);
    refresh_hover_at_pointer(app);
    app->needs_redraw = true;
}

static void compute_surface_geom(const player_app *app, int32_t *out_left, int32_t *out_top, uint32_t *out_w,
                                 uint32_t *out_h, float *out_ox, float *out_oy) {
    uint32_t extra_top = 0U;
    uint32_t extra_bottom = 0U;
    if (app->mode == FARI_MODE_COMPOSE && app->menu_surface != NULL && app->picker_layout.panel.h > 0.0f &&
        !app->picker_layout.above) {
        /* Hyprland squeezes a child surface that reaches below its parent into the parent's box,
         * so a dropdown opening downward gets room inside the overlay surface. */
        float over = app->picker_layout.panel.y + app->picker_layout.panel.h + (float)FARI_SHADOW_GUTTER -
                     (float)app->geom.height;
        if (over > 0.0f) {
            extra_bottom = (uint32_t)ceilf(over);
        }
    } else if (app->mode == FARI_MODE_COMPOSE && app->picker_open && app->menu_surface == NULL &&
               app->picker_layout.panel.h > 0.0f) {
        if (app->picker_layout.above && app->picker_layout.panel.y < 0.0f) {
            extra_top = (uint32_t)ceilf(-app->picker_layout.panel.y);
        } else if (!app->picker_layout.above) {
            float over = app->picker_layout.panel.y + app->picker_layout.panel.h - (float)app->geom.height;
            if (over > 0.0f) {
                extra_bottom = (uint32_t)ceilf(over);
            }
        }
    }
    int32_t base_top = app->geom.margin_top - (int32_t)extra_top;
    if (base_top < 0) {
        extra_top = (uint32_t)app->geom.margin_top;
        base_top = 0;
    }
    int32_t g_left = (app->geom.margin_left >= FARI_SHADOW_GUTTER) ? FARI_SHADOW_GUTTER : app->geom.margin_left;
    if (g_left < 0) {
        g_left = 0;
    }
    int32_t g_top = (base_top >= FARI_SHADOW_GUTTER) ? FARI_SHADOW_GUTTER : base_top;
    if (g_top < 0) {
        g_top = 0;
    }
    int32_t right_room = (int32_t)app->output_w - (app->geom.margin_left + (int32_t)app->geom.width);
    int32_t g_right = (right_room >= FARI_SHADOW_GUTTER) ? FARI_SHADOW_GUTTER : ((right_room > 0) ? right_room : 0);
    int32_t bottom_room =
        (int32_t)app->output_h - (app->geom.margin_top + (int32_t)app->geom.height + (int32_t)extra_bottom);
    int32_t g_bottom = (bottom_room >= FARI_SHADOW_GUTTER) ? FARI_SHADOW_GUTTER : ((bottom_room > 0) ? bottom_room : 0);

    *out_left = app->geom.margin_left - g_left;
    *out_top = base_top - g_top;
    *out_w = app->geom.width + (uint32_t)g_left + (uint32_t)g_right;
    *out_h = app->geom.height + extra_top + extra_bottom + (uint32_t)g_top + (uint32_t)g_bottom;
    *out_ox = (float)g_left;
    *out_oy = (float)g_top + (float)extra_top;
}

static void apply_surface_geometry(player_app *app, bool commit_now);

enum { PICKER_MORPH_MS = 300 };

static float ease_out_cubic(float t) {
    float c = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
    float inv = 1.0f - c;
    return 1.0f - inv * inv * inv;
}

/* The chip widens over the first part of the morph; the list card grows out of it over the rest. */
static float picker_widen(float t) {
    return ease_out_cubic(t / 0.45f);
}

static float picker_grow(float t) {
    return ease_out_cubic((t - 0.30f) / 0.70f);
}

static void menu_open(player_app *app);
static void menu_close(player_app *app);

static void picker_animate_to(player_app *app, float target) {
    if (app->theme.reduced_motion) {
        app->picker_t = target;
        app->picker_anim_active = false;
        if (target <= 0.0f) {
            menu_close(app);
        }
        return;
    }
    app->picker_t_from = app->picker_t;
    app->picker_t_to = target;
    app->picker_anim_ms = mono_ms();
    app->picker_anim_active = true;
}

static void picker_step(player_app *app) {
    if (!app->picker_anim_active) {
        return;
    }
    float span = fabsf(app->picker_t_to - app->picker_t_from);
    float dur = (float)PICKER_MORPH_MS * fmaxf(span, 0.05f);
    float u = (float)(mono_ms() - app->picker_anim_ms) / dur;
    if (u >= 1.0f) {
        app->picker_t = app->picker_t_to;
        app->picker_anim_active = false;
        if (app->picker_t <= 0.0f) {
            menu_close(app);
        }
    } else {
        app->picker_t = app->picker_t_from + (app->picker_t_to - app->picker_t_from) * u;
    }
    app->needs_redraw = true;
}

static void picker_set_open(player_app *app, bool open) {
    if (app->mode != FARI_MODE_COMPOSE) {
        open = false;
    }
    if (open && app->catalog.count <= 1U) {
        open = false;
    }
    bool was_open = app->picker_open;
    app->picker_open = open;
    app->picker_filter[0] = '\0';
    app->picker_scroll = 0.0f;
    if (open) {
        reset_compose_text_hint(app);
        refresh_output_metrics(app);
        picker_layout_update(app, true);
        if (!was_open) {
            menu_open(app);
        }
    }
    if (app->menu_surface != NULL) {
        if (was_open != open) {
            picker_animate_to(app, open ? 1.0f : 0.0f);
        }
        if (open && !was_open && !app->picker_layout.above) {
            apply_surface_geometry(app, true);
        }
    } else {
        app->picker_t = open ? 1.0f : 0.0f;
        if (!open) {
            app->picker_layout = (fari_picker_layout){0};
        }
        if (was_open != open) {
            apply_surface_geometry(app, true);
        }
    }
    app->needs_redraw = true;
}

/* Closes the dropdown at once, without the morph, for mode, skin and surface changes. */
static void picker_force_close(player_app *app) {
    app->picker_open = false;
    app->picker_filter[0] = '\0';
    app->picker_scroll = 0.0f;
    reset_compose_text_hint(app);
    menu_close(app);
    app->picker_layout = (fari_picker_layout){0};
}

static void picker_move_cursor(player_app *app, int delta) {
    if (app->picker_model.item_count == 0U || app->picker_model.count == 0U) {
        return;
    }
    size_t n = app->picker_model.count;
    size_t pos = (app->picker_cursor < n) ? app->picker_cursor : 0U;
    int steps = (delta >= 0) ? delta : -delta;
    int dir = (delta >= 0) ? 1 : -1;
    for (int s = 0; s < steps; ++s) {
        for (size_t tries = 0U; tries < n; ++tries) {
            pos = (dir > 0) ? ((pos + 1U) % n) : ((pos + n - 1U) % n);
            if (app->picker_model.entries[pos].kind == FARI_PICKER_ITEM) {
                break;
            }
        }
    }
    if (app->picker_model.entries[pos].kind == FARI_PICKER_ITEM) {
        app->picker_cursor = pos;
        picker_ensure_cursor_visible(app);
        app->needs_redraw = true;
    }
}

static void picker_toggle(player_app *app) {
    picker_set_open(app, !app->picker_open);
}

static void picker_commit_item(player_app *app, size_t catalog_idx) {
    if (catalog_idx >= app->catalog.count) {
        return;
    }
    app->selected_idx = catalog_idx;
    picker_set_open(app, false);
    if (active_prep_backend(app) == NULL) {
        app->prep_enabled = false;
    }
    persist_ui_state(app);
    maybe_warm_kokoro_daemon(app);
    app->needs_redraw = true;
}

static int measure_error_line_count(player_app *app, const char *msg, float width, float scale);

static bool job_error_cost_bypassable(const player_app *app) {
    return fari_job_error_is_cost_bypassable(app->job.state, app->job.error_class, app->job.cost_refusal.has_details,
                                             app->job.cost_refusal.required_ceiling_usd);
}

static void format_job_error_body(const player_app *app, char *out, size_t cap) {
    const char *route_name =
        (app->job.route_label[0] != '\0') ? fari_catalog_route_display_name(&app->catalog, app->job.route_label) : "";
    fari_job_error_format_body(app->job.state, app->job.error_class, &app->job.cost_refusal, route_name,
                               app->job.error_msg, out, cap);
}

static void playback_desired_size(player_app *app, uint32_t *out_w, uint32_t *out_h) {
    if (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        float s = (app->ui_scale >= 0.80f && app->ui_scale <= 1.35f) ? app->ui_scale : 1.0f;
        fari_size_bounds pb = fari_mode_bounds(FARI_MODE_PLAYBACK, app->output_w, app->output_h);
        uint32_t target_w = (uint32_t)lroundf(460.0f * s);
        if (target_w > pb.max_w) {
            target_w = pb.max_w;
        }
        char body[320] = "";
        format_job_error_body(app, body, sizeof body);
        int lines = measure_error_line_count(app, body, (float)target_w, s);
        *out_w = target_w;
        *out_h = fari_job_error_height(app->skin, s, lines);
        return;
    }
    preferred_mode_size(app, FARI_MODE_PLAYBACK, out_w, out_h);
}

static void apply_skin_change(player_app *app, fari_skin_id new_skin, bool persist) {
    fari_skin_id prev = app->theme.skin;
    if (!player_appearance_set_skin(&app->theme, new_skin)) {
        sync_skin_state(app);
        return;
    }
    app->skin_switch = (skin_trace){
        .pending = true,
        .request_ns = mono_ns(),
    };
    snprintf(app->skin_switch.from, sizeof app->skin_switch.from, "%s", fari_skin_id_name(prev));
    snprintf(app->skin_switch.to, sizeof app->skin_switch.to, "%s", fari_skin_id_name(new_skin));

    sync_skin_state(app);
    if (persist) {
        app->explicit_skin = false;
        (void)player_appearance_save(&app->theme);
    }
    scroll_float_close(app, false);
    /* Close the CPU target so the next draw opens lazily with the new skin's vendored faces only. */
    picker_force_close(app);
    if (app->cpu_target != NULL) {
        ush_layer_cpu_target_close(app->cpu_target);
        app->cpu_target = NULL;
    }
    app->skin_faces.skin = -1;
    app->drawn_scale = 0U;

    if (app->mode == FARI_MODE_PLAYBACK) {
        uint32_t pw = 0U;
        uint32_t ph = 0U;
        playback_desired_size(app, &pw, &ph);
        refresh_output_metrics(app);
        app->geom =
            fari_top_anchored_geometry(app->geom, FARI_MODE_PLAYBACK, pw, ph, app->output_w, app->output_h, NULL, NULL);
        clear_morph(app);
        apply_surface_geometry(app, true);
    } else if (app->mode == FARI_MODE_COMPOSE) {
        if (app->compose_floor_h == 0U) {
            uint32_t cw = (app->saved_compose_w > 0U) ? app->saved_compose_w : (uint32_t)lroundf(460.0f * app->ui_scale);
            uint32_t ch = compose_desired_height(app, cw, app->geom.height);
            refresh_output_metrics(app);
            app->geom = fari_top_anchored_geometry(app->geom, FARI_MODE_COMPOSE, cw, ch, app->output_w, app->output_h,
                                                   NULL, NULL);
            clear_morph(app);
        }
        if (app->picker_open) {
            picker_rebuild(app, false);
        }
        apply_surface_geometry(app, true);
    } else if (app->mode == FARI_MODE_SETTINGS && app->saved_customize_h == 0U) {
        uint32_t cw = 0U;
        uint32_t ch = 0U;
        preferred_mode_size(app, FARI_MODE_SETTINGS, &cw, &ch);
        refresh_output_metrics(app);
        app->geom =
            fari_top_anchored_geometry(app->geom, FARI_MODE_SETTINGS, cw, ch, app->output_w, app->output_h, NULL, NULL);
        clear_morph(app);
        apply_surface_geometry(app, true);
    }
    app->needs_redraw = true;
    voice_list_sync(app, true);
}

static void restore_ui_state_for_output(player_app *app) {
    refresh_output_metrics(app);
    sync_skin_state(app);
    const fari_output_state *saved = fari_ui_state_find(&app->state_store, app->output_name);
    if (saved != NULL) {
        app->saved_compose_w = saved->compose_w;
        app->saved_compose_h = saved->compose_h;
        app->saved_customize_w = saved->customize_w;
        app->saved_customize_h = saved->customize_h;
        app->saved_playback_w = saved->playback_w;
        app->saved_playback_h = saved->playback_h;
    }
    fari_geom g = fari_default_geometry(app->mode, app->output_w, app->output_h);
    uint32_t pref_w = 0U;
    uint32_t pref_h = 0U;
    if (app->mode == FARI_MODE_PLAYBACK) {
        playback_desired_size(app, &pref_w, &pref_h);
    } else {
        preferred_mode_size(app, app->mode, &pref_w, &pref_h);
    }
    if (pref_w > 0U && pref_h > 0U) {
        g = fari_morph_target_geometry(g, app->mode, pref_w, pref_h, app->output_w, app->output_h);
    }
    if (saved != NULL) {
        if (saved->has_position) {
            g.margin_left = saved->margin_left;
            g.margin_top = saved->margin_top;
        }
        if (app->mode == FARI_MODE_COMPOSE && saved->compose_w > 0U && saved->compose_h > 0U) {
            g.width = saved->compose_w;
            g.height = saved->compose_h;
        } else if (app->mode == FARI_MODE_SETTINGS && saved->customize_w > 0U && saved->customize_h > 0U) {
            uint32_t min_sw = 0U;
            uint32_t min_sh = 0U;
            preferred_mode_size(app, FARI_MODE_SETTINGS, &min_sw, &min_sh);
            g.width = (saved->customize_w > min_sw) ? saved->customize_w : min_sw;
            g.height = (saved->customize_h > min_sh) ? saved->customize_h : min_sh;
        }
    }
    app->geom = fari_clamp_geometry(app->mode, g, app->output_w, app->output_h);
    snprintf(app->restored_output_name, sizeof app->restored_output_name, "%s", app->output_name);
    app->state_restored = true;
}

static void apply_surface_geometry(player_app *app, bool commit_now) {
    (void)commit_now;
    int32_t sleft = app->geom.margin_left;
    int32_t stop = app->geom.margin_top;
    uint32_t sw = app->geom.width;
    uint32_t sh = app->geom.height;
    compute_surface_geom(app, &sleft, &stop, &sw, &sh, &app->card_ox, &app->card_oy);
    app->surface_left = sleft;
    app->surface_top = stop;
    app->surface_w = sw;
    app->surface_h = sh;
    if (app->surface == NULL) {
        return;
    }
    (void)ush_layer_surface_request_geometry(app->surface, sleft, stop, sw, sh);
    (void)ush_layer_flush(app->layer);
}

/* A pointer gesture that takes over the geometry lands any running morph on its target first, so
 * the overlay never stays at an intermediate size. */
static void finish_morph(player_app *app) {
    if (!app->morph.active) {
        return;
    }
    refresh_output_metrics(app);
    app->geom = fari_morph_sample(&app->morph, app->mode, app->morph.start_ms + (uint64_t)app->morph.duration_ms,
                                  app->output_w, app->output_h);
    clear_morph(app);
    apply_surface_geometry(app, true);
    app->needs_redraw = true;
}

/* Origin of the surface as the compositor presents it, in output-logical pixels. Pointer events
 * are surface-local, so adding this gives positions that stay put while the surface resizes. */
static void presented_origin(const player_app *app, double *ox, double *oy) {
    ush_layer_geometry g = {0};
    if (app->surface != NULL && ush_layer_surface_applied_geometry(app->surface, &g)) {
        *ox = (double)g.margins.left;
        *oy = (double)g.margins.top;
        return;
    }
    *ox = (double)app->surface_left;
    *oy = (double)app->surface_top;
}

static void apply_surface_keyboard_mode(player_app *app) {
    if (app->surface == NULL) {
        return;
    }
    ush_layer_keyboard kb = fari_mode_wants_keyboard(app->mode) ? USH_LAYER_KEYBOARD_ON_DEMAND : USH_LAYER_KEYBOARD_NONE;
    (void)ush_layer_surface_set_keyboard_interactivity(app->surface, kb);
    (void)ush_layer_surface_commit(app->surface);
    (void)ush_layer_flush(app->layer);
}

static void recent_set_expanded(player_app *app, bool expanded) {
    if (app->recent_expanded == expanded) {
        return;
    }
    bool prev_expanded = app->recent_expanded;
    app->recent_expanded = expanded;
    if (!expanded) {
        app->recent_focus = -1;
        if (app->editor != NULL && app->mode == FARI_MODE_COMPOSE) {
            ush_text_area_set_focused(app->editor, true, mono_ms());
        }
    }
    persist_ui_state(app);
    if (app->mode == FARI_MODE_COMPOSE) {
        compose_fit_height_ex(app, !app->offscreen.enabled, true, prev_expanded);
    }
    app->needs_redraw = true;
}

static void morph_to_mode(player_app *app, fari_ui_mode next_mode) {
    if (app->mode == next_mode) {
        apply_surface_keyboard_mode(app);
        if (next_mode == FARI_MODE_COMPOSE) {
            app->recent_focus = -1;
            if (app->editor != NULL) {
                ush_text_area_set_focused(app->editor, true, mono_ms());
            }
            start_recent_fetch(app);
        }
        app->needs_redraw = true;
        return;
    }
    app->text_reader.wanted = next_mode == FARI_MODE_SETTINGS;
    fari_geom save_g = app->morph.active ? app->morph.to : app->geom;
    if (app->mode == FARI_MODE_COMPOSE) {
        app->saved_compose_w = save_g.width;
        app->saved_compose_h = save_g.height;
    } else if (app->mode == FARI_MODE_SETTINGS) {
        app->saved_customize_w = save_g.width;
        app->saved_customize_h = save_g.height;
    } else if (app->mode == FARI_MODE_PLAYBACK) {
        app->saved_playback_w = save_g.width;
        app->saved_playback_h = save_g.height;
    } else if (app->mode == FARI_MODE_NOWPLAYING) {
        app->saved_nowplaying_w = save_g.width;
        app->saved_nowplaying_h = save_g.height;
    }
    fari_ui_mode old_mode = app->mode;
    if (old_mode == FARI_MODE_SETTINGS) {
        stop_voice_preview(app);
    }
    app->prev_mode = old_mode;
    app->has_prev_mode = true;
    app->mode = next_mode;
    ui_anims_reset_all(app);
    picker_force_close(app);
    app->active_action = ACTION_NONE;
    app->left_button_held = false;

    refresh_output_metrics(app);
    sync_skin_state(app);
    uint32_t tw = 0U;
    uint32_t th = 0U;
    if (next_mode == FARI_MODE_COMPOSE) {
        uint32_t def_w = 0U;
        uint32_t def_h = 0U;
        preferred_mode_size(app, FARI_MODE_COMPOSE, &def_w, &def_h);
        tw = (app->saved_compose_w > 0U) ? app->saved_compose_w : def_w;
        th = compose_desired_height(app, tw, (app->saved_compose_h > 0U) ? app->saved_compose_h : def_h);
    } else if (next_mode == FARI_MODE_SETTINGS) {
        uint32_t fit_w = 0U;
        uint32_t fit_h = 0U;
        preferred_mode_size(app, FARI_MODE_SETTINGS, &fit_w, &fit_h);
        if (old_mode == FARI_MODE_COMPOSE || old_mode == FARI_MODE_NOWPLAYING) {
            fari_geom from = app->morph.active ? app->morph.to : app->geom;
            tw = (from.width > fit_w) ? from.width : fit_w;
            th = (from.height > fit_h) ? from.height : fit_h;
        } else {
            tw = (app->saved_customize_w > fit_w) ? app->saved_customize_w : fit_w;
            th = (app->saved_customize_h > fit_h) ? app->saved_customize_h : fit_h;
        }
    } else if (next_mode == FARI_MODE_NOWPLAYING) {
        tw = app->saved_nowplaying_w;
        th = app->saved_nowplaying_h;
    } else if (next_mode == FARI_MODE_PLAYBACK) {
        /* Preserve wrapped refusal/error card height when returning to playback from Settings. */
        playback_desired_size(app, &tw, &th);
    }
    if (tw == 0U || th == 0U) {
        preferred_mode_size(app, next_mode, &tw, &th);
    }
    fari_geom from_home = app->geom;
    if (next_mode == FARI_MODE_COMPOSE && app->capture_has_saved_geom) {
        from_home.margin_left = app->capture_saved_geom.margin_left;
        from_home.margin_top = app->capture_saved_geom.margin_top;
        app->capture_has_saved_geom = false;
    }
    fari_geom target = {0};
    if ((old_mode == FARI_MODE_PLAYBACK && next_mode == FARI_MODE_NOWPLAYING) ||
        (old_mode == FARI_MODE_NOWPLAYING && next_mode == FARI_MODE_PLAYBACK)) {
        app->compose_drawer_shifted = false;
        app->settings_drawer_shifted = false;
        app->pill_drawer_shifted = false;
        app->mode_drawer_shifted = false;
        target = fari_drawer_toggle_geometry(app->geom, next_mode, tw, th, app->output_w, app->output_h,
                                             &app->drawer_shifted, &app->drawer_saved_top);
    } else if ((old_mode == FARI_MODE_COMPOSE && next_mode == FARI_MODE_SETTINGS) ||
               (old_mode == FARI_MODE_SETTINGS && next_mode == FARI_MODE_COMPOSE) ||
               (old_mode == FARI_MODE_NOWPLAYING && next_mode == FARI_MODE_SETTINGS) ||
               (old_mode == FARI_MODE_SETTINGS && next_mode == FARI_MODE_NOWPLAYING)) {
        app->drawer_shifted = false;
        app->compose_drawer_shifted = false;
        app->pill_drawer_shifted = false;
        app->mode_drawer_shifted = false;
        target = fari_top_anchored_geometry(from_home, next_mode, tw, th, app->output_w, app->output_h,
                                            &app->settings_drawer_shifted, &app->settings_drawer_saved_top);
    } else {
        app->drawer_shifted = false;
        app->compose_drawer_shifted = false;
        app->settings_drawer_shifted = false;
        app->pill_drawer_shifted = false;
        target = fari_top_anchored_geometry(from_home, next_mode, tw, th, app->output_w, app->output_h,
                                            &app->mode_drawer_shifted, &app->mode_drawer_saved_top);
    }
    fari_morph_start(&app->morph, app->geom, target, mono_ms(), app->theme.reduced_motion);
    app->morph_kind = app->morph.active ? FARI_MORPH_MODE_SWITCH : FARI_MORPH_NONE;
    app->morph_ease = app->morph.active ? 0.0f : 1.0f;
    if (!app->morph.active) {
        app->geom = target;
        apply_surface_geometry(app, false);
    }
    apply_surface_keyboard_mode(app);

    if (app->editor != NULL) {
        ush_text_area_set_focused(app->editor, next_mode == FARI_MODE_COMPOSE, mono_ms());
    }
    if (next_mode != FARI_MODE_COMPOSE) {
        reset_compose_text_hint(app);
    }
    if (next_mode == FARI_MODE_COMPOSE) {
        app->recent_focus = -1;
        start_recent_fetch(app);
        if (app->overlay_mode && app->layer != NULL) {
            app->need_daemon_warm = true;
        } else {
            maybe_warm_kokoro_daemon(app);
        }
    }
    app->needs_redraw = true;
}

/* True once the stream has finished delivering audio and mpv has reached the end. */
static bool playback_at_end(player_app *app) {
    return app->has_audio && app->eof_reached && pcm_stream_is_complete(&app->stream);
}

static void refresh_mpv_state(player_app *app) {
    if (app->mpv == NULL || app->mpv_lib.get_property == NULL) {
        return;
    }
    int p = 0;
    if (app->mpv_lib.get_property(app->mpv, "pause", MPV_FORMAT_FLAG, &p) == 0) {
        app->paused = p != 0;
    }
    int eof = 0;
    bool got_eof = (app->mpv_lib.get_property(app->mpv, "eof-reached", MPV_FORMAT_FLAG, &eof) == 0);
    int seeking = 0;
    if (app->mpv_lib.get_property(app->mpv, "seeking", MPV_FORMAT_FLAG, &seeking) == 0) {
        app->mpv_seeking = seeking != 0;
    }
    double pos = 0.0;
    bool got_pos = (app->mpv_lib.get_property(app->mpv, "time-pos", MPV_FORMAT_DOUBLE, &pos) == 0);
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    double now = mono_now();
    if (app->seek_pending) {
        bool away_from_eof = (buffered > 0.0 && app->seek_target < buffered - 0.05);
        bool eof_settle =
            got_eof && (eof != 0) && !away_from_eof && (buffered <= 0.0 || app->seek_target >= buffered - 0.5);
        bool close_to_target =
            got_pos && fabs(pos - app->seek_target) <= 0.5 && !(away_from_eof && got_eof && eof != 0);
        bool timed_out = (now - app->seek_sent_mono) >= 0.35;
        if (!app->mpv_seeking && (eof_settle || close_to_target || timed_out)) {
            app->seek_pending = false;
            if (got_eof) {
                app->eof_reached = eof != 0;
            }
            if (eof_settle && buffered > 0.0 && (!got_pos || pos < buffered - 0.5)) {
                app->time_pos = buffered;
                app->time_pos_anchor = buffered;
                app->time_pos_anchor_mono = now;
            } else if (got_pos) {
                app->time_pos = pos;
                app->time_pos_anchor = pos;
                app->time_pos_anchor_mono = now;
            }
            if (app->seek_step_active) {
                /* Keep a brief sentence pin when mpv settles slightly early due to ao buffering or rounding. */
                if (app->time_pos < app->seek_step_target && app->seek_step_target - app->time_pos <= 0.35) {
                    app->seek_step_settled_valid = true;
                    app->seek_step_settled_pos = app->time_pos;
                } else {
                    app->seek_step_active = false;
                    app->seek_step_settled_valid = false;
                }
            }
        } else if (got_eof && !away_from_eof) {
            app->eof_reached = eof != 0;
        }
    } else {
        if (got_eof) {
            app->eof_reached = eof != 0;
        }
        if (app->eof_reached && buffered > 0.0 && (!got_pos || pos < buffered - 0.5)) {
            app->time_pos = buffered;
            app->time_pos_anchor = buffered;
            app->time_pos_anchor_mono = now;
        } else if (got_pos) {
            if (fabs(pos - app->time_pos) > 1e-4 || app->time_pos_anchor_mono <= 0.0) {
                app->time_pos_anchor = pos;
                app->time_pos_anchor_mono = now;
            }
            app->time_pos = pos;
        }
        if (app->seek_step_active && app->seek_step_settled_valid &&
            (app->time_pos >= app->seek_step_target || app->time_pos < app->seek_step_settled_pos - 0.05)) {
            app->seek_step_active = false;
            app->seek_step_settled_valid = false;
        }
    }
    if (!app->seek_pending && (app->paused || app->eof_reached || app->mpv_seeking)) {
        app->time_pos_anchor = app->time_pos;
        app->time_pos_anchor_mono = now;
    }
    double sp = 1.0;
    if (app->mpv_lib.get_property(app->mpv, "speed", MPV_FORMAT_DOUBLE, &sp) == 0) {
        app->speed = sp;
    }
}

/* Smooth playhead between libmpv's quantized time-pos updates (~80-120 ms on PipeWire).
 * Never extrapolates while a seek is in flight or playback is paused. */
static double effective_playhead(player_app *app) {
    if (!app->has_audio) {
        return 0.0;
    }
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    if (app->seek_pending) {
        double est = app->seek_target;
        if (est < 0.0) {
            est = 0.0;
        }
        if (buffered > 0.0 && est > buffered) {
            est = buffered;
        }
        return est;
    }
    if (app->mpv_seeking || app->paused || app->eof_reached || app->time_pos_anchor_mono <= 0.0) {
        return app->time_pos;
    }
    double dt = mono_now() - app->time_pos_anchor_mono;
    if (dt < 0.0) {
        dt = 0.0;
    } else if (dt > 0.14) {
        dt = 0.14;
    }
    double est = app->time_pos_anchor + dt * app->speed;
    if (buffered > 0.0 && est > buffered) {
        est = buffered;
    }
    return est;
}

static void apply_speed(player_app *app, double new_speed, bool persist) {
    new_speed = fari_speed_snap(new_speed);
    if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
        app->mpv_lib.set_property(app->mpv, "speed", MPV_FORMAT_DOUBLE, &new_speed);
    }
    app->speed = new_speed;
    if (persist && !app->explicit_speed && !app->reading_paced) {
        (void)player_save_speed(new_speed);
    }
    app->needs_redraw = true;
}

/* Takes the pace one reading was asked for, without touching the usual one. */
static void pace_reading(player_app *app, double speed) {
    if (!app->reading_paced) {
        app->usual_speed = app->speed;
        app->reading_paced = true;
    }
    apply_speed(app, speed, false);
}

static void leave_reading_pace(player_app *app) {
    if (app->reading_paced) {
        app->reading_paced = false;
        apply_speed(app, app->usual_speed, false);
    }
}

static void apply_seek_abs(player_app *app, double target_secs) {
    if (!app->has_audio) {
        return;
    }
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    if (target_secs < 0.0 || buffered <= 0.0) {
        target_secs = 0.0;
    } else if (target_secs > buffered) {
        target_secs = buffered;
    }
    app->seek_step_active = false;
    app->seek_step_settled_valid = false;
    if (app->offscreen.enabled && app->mpv == NULL) {
        app->time_pos = target_secs;
        app->seek_pending = false;
        app->eof_reached = (buffered > 0.0 && target_secs >= buffered - 0.05);
        app->eof_since = 0.0;
        app->needs_redraw = true;
        return;
    }
    if (app->mpv == NULL || app->mpv_lib.command == NULL) {
        return;
    }
    double now = mono_now();
    app->seek_pending = true;
    app->seek_target = target_secs;
    app->seek_sent_mono = now;
    app->time_pos_anchor = target_secs;
    app->time_pos_anchor_mono = now;
    if (buffered > 0.0 && target_secs < buffered - 0.05) {
        app->eof_reached = false;
        app->eof_since = 0.0;
    }
    char pos_str[64];
    snprintf(pos_str, sizeof pos_str, "%.3f", target_secs);
    const char *cmd[] = {"seek", pos_str, "absolute+exact", NULL};
    app->mpv_lib.command(app->mpv, cmd);
    app->needs_redraw = true;
}

static void apply_seek_rel(player_app *app, double delta_secs) {
    if (!app->has_audio) {
        return;
    }
    double base = app->seek_pending ? app->seek_target : effective_playhead(app);
    apply_seek_abs(app, base + delta_secs);
}

static size_t spoken_chunk_at(const spoken_text *sp, double t);
static void spoken_ensure_chunk_sentences(player_app *app, size_t cur);

static bool seek_step_anchor_valid(const player_app *app) {
    if (!app->seek_step_active || app->seek_step_chunk >= app->spoken.count) {
        return false;
    }
    const spoken_chunk *ch = &app->spoken.chunks[app->seek_step_chunk];
    if (ch->sentences == NULL || app->seek_step_sentence >= ch->sentence_count) {
        return false;
    }
    return fabs(ch->sentences[app->seek_step_sentence].start_s - app->seek_step_target) <= 0.05;
}

static void apply_seek_sentence_step(player_app *app, int steps) {
    if (!app->has_audio || steps == 0) {
        return;
    }
    spoken_text *sp = &app->spoken;
    if (sp->count == 0U) {
        apply_seek_rel(app, (double)steps * 2.0);
        return;
    }
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    double base = app->seek_pending ? app->seek_target : effective_playhead(app);
    bool has_anchor = seek_step_anchor_valid(app);
    size_t start_c = has_anchor ? app->seek_step_chunk : spoken_chunk_at(sp, base);
    if (start_c == SIZE_MAX) {
        apply_seek_rel(app, (double)steps * 2.0);
        return;
    }

    spoken_ensure_chunk_sentences(app, start_c);
    has_anchor = seek_step_anchor_valid(app);

    /* Count sentences remaining in START_C in the scroll direction so stepping off the first or
     * last sentence of a multi-sentence chunk aligns neighboring chunks that were never played
     * while the drawer was open. */
    size_t need = (steps > 0) ? (size_t)steps : (size_t)(-steps);
    size_t cur_s = 0U;
    if (has_anchor) {
        cur_s = app->seek_step_sentence;
    } else if (sp->chunks[start_c].sentences != NULL && sp->chunks[start_c].sentence_count > 0U) {
        cur_s = fari_sentence_index_at(sp->chunks[start_c].sentences, sp->chunks[start_c].sentence_count, base);
    }
    size_t avail = 0U;
    if (steps > 0) {
        if (sp->chunks[start_c].sentence_count > cur_s + 1U) {
            avail = sp->chunks[start_c].sentence_count - 1U - cur_s;
        }
        size_t ci = start_c + 1U;
        while (ci < sp->count && avail < need && (buffered <= 0.0 || sp->chunks[ci].start < buffered - 0.01)) {
            spoken_ensure_chunk_sentences(app, ci);
            avail += sp->chunks[ci].sentence_count;
            ci += 1U;
        }
    } else {
        avail = cur_s;
        size_t ci = start_c;
        while (ci > 0U && avail < need) {
            ci -= 1U;
            spoken_ensure_chunk_sentences(app, ci);
            avail += sp->chunks[ci].sentence_count;
        }
    }

    fari_sentence_chunk_view views[SPOKEN_MAX_CHUNKS];
    for (size_t i = 0U; i < sp->count; ++i) {
        views[i] = (fari_sentence_chunk_view){
            .sentences = sp->chunks[i].sentences,
            .count = sp->chunks[i].sentence_count,
            .start_s = sp->chunks[i].start,
        };
    }
    bool burst_active = app->seek_pending || has_anchor;
    fari_highlight_step_result res = fari_step_sentence_target(
        views, sp->count, has_anchor, app->seek_step_chunk, app->seek_step_sentence, base, steps, burst_active,
        FARI_WHEEL_BACK_SNAP_S, buffered);
    if (!res.found) {
        apply_seek_rel(app, (double)steps * 2.0);
        return;
    }
    apply_seek_abs(app, res.target_s);
    if (app->seek_pending) {
        app->seek_step_active = true;
        app->seek_step_settled_valid = false;
        app->seek_step_chunk = res.chunk_idx;
        app->seek_step_sentence = res.sentence_idx;
        app->seek_step_target = app->seek_target;
    }
}

static void apply_portal_appearance(player_app *app, const ush_portal_appearance *pa) {
    if (app == NULL || pa == NULL) {
        return;
    }
    bool prefers_light = (pa->color_scheme == USH_COLOR_SCHEME_LIGHT);
    bool theme_changed = player_appearance_set_system_light(&app->theme, prefers_light);
    if (pa->has_reduced_motion) {
        app->theme.reduced_motion = pa->reduced_motion;
    }
    if (theme_changed) {
        sync_skin_state(app);
        app->needs_redraw = true;
    }
}

static void reset_overlay_defaults(player_app *app) {
    fari_skin_id prev_skin = app->theme.skin;
    bool sys_light = app->theme.system_prefers_light;
    (void)player_appearance_reset(&app->theme, sys_light);
    (void)player_reset_saved_speed();
    (void)fari_ui_state_reset(&app->state_store);

    app->explicit_speed = false;
    app->explicit_theme = false;
    app->explicit_skin = false;
    app->explicit_route = false;
    app->explicit_prep = false;
    sync_skin_state(app);
    picker_force_close(app);
    if (prev_skin != app->theme.skin && app->cpu_target != NULL) {
        ush_layer_cpu_target_close(app->cpu_target);
        app->cpu_target = NULL;
        app->skin_faces.skin = -1;
        app->drawn_scale = 0U;
    }
    apply_speed(app, 1.0, false);

    app->selected_idx = fari_catalog_find_selection(&app->catalog, "", "");
    app->prep_enabled = (app->catalog.default_prep[0] != '\0' && strcmp(app->catalog.default_prep, "none") != 0 &&
                         active_prep_backend(app) != NULL);

    app->saved_compose_w = 0U;
    app->saved_compose_h = 0U;
    app->compose_floor_h = 0U;
    app->recent_expanded = false;
    app->keep_nothing = false;
    app->recent_focus = -1;
    app->saved_customize_w = 0U;
    app->saved_customize_h = 0U;
    app->saved_playback_w = 0U;
    app->saved_playback_h = 0U;
    clear_drawer_shifts(app);

    if (app->surface != NULL) {
        refresh_output_metrics(app);
        fari_geom def = fari_default_geometry(app->mode, app->output_w, app->output_h);
        uint32_t pw = 0U;
        uint32_t ph = 0U;
        if (app->mode == FARI_MODE_PLAYBACK) {
            playback_desired_size(app, &pw, &ph);
        } else {
            preferred_mode_size(app, app->mode, &pw, &ph);
        }
        if (pw > 0U && ph > 0U) {
            def = fari_morph_target_geometry(def, app->mode, pw, ph, app->output_w, app->output_h);
        }
        fari_morph_start(&app->morph, app->geom, def, mono_ms(), app->theme.reduced_motion);
        app->morph_kind = FARI_MORPH_NONE;
        app->morph_ease = app->morph.active ? 0.0f : 1.0f;
        if (!app->morph.active) {
            app->geom = def;
            apply_surface_geometry(app, true);
        }
    }
    app->needs_redraw = true;
}

static void apply_replay(player_app *app) {
    if (app->mpv == NULL || app->mpv_lib.set_property == NULL || !app->has_audio) {
        return;
    }
    stop_voice_preview(app);
    apply_seek_abs(app, 0.0);
    int flag = 0;
    app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &flag);
    app->paused = false;
    app->eof_reached = false;
    app->eof_since = 0.0;
    app->time_pos = 0.0;
    app->needs_redraw = true;
}

static void apply_toggle_pause(player_app *app) {
    if (app->mpv == NULL || app->mpv_lib.set_property == NULL || !app->has_audio) {
        return;
    }
    refresh_mpv_state(app);
    if (playback_at_end(app)) {
        apply_replay(app);
        return;
    }
    int flag = app->paused ? 0 : 1;
    if (flag == 0) {
        stop_voice_preview(app);
    }
    app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &flag);
    app->paused = flag != 0;
    app->needs_redraw = true;
}

static void close_overlay_ui(player_app *app);
static bool show_overlay_surface(player_app *app, bool reload_state);
static void hide_overlay_surface(player_app *app);
static void unmap_surface_for_capture(player_app *app);
static void show_nothing(player_app *app, ush_layer_surface *surface, ush_layer_cpu_target *target);
static void menu_close(player_app *app);
static void dismiss_overlay(player_app *app);
static bool compositor_draws_glass(const player_app *app);
static void scroll_float_pointer(player_app *app, const ush_layer_pointer_event *ev);
static bool init_playback_from_fd(player_app *app, int fd, bool close_fd);
static void teardown_playback_pipeline(player_app *app);
static bool write_all_fd(int fd, const char *buf, size_t len);
static void submit_region(player_app *app, region_request rq, double max_cost_override_usd);
static void scroll_offer_end(player_app *app);
static bool scroll_float_open(player_app *app, fari_area region);
static void take_one_reading(player_app *app);
static void focus_steer(player_app *app, bool on);
static bool job_is_region(const player_app *app);
static void stop_text_capture(player_app *app);
static void text_capture_undone(player_app *app);
static void return_unheard_reading(player_app *app);
static void steer_set_open(player_app *app, bool open);
static void steer_set_text(player_app *app, const char *text);
static void step_reading_accent(player_app *app, int dir);
static void accent_choices(const player_app *app, fari_accent_choices *out);
static void choose_reading_who(player_app *app, int32_t who);
static void voice_tray_set(player_app *app, bool open);

static void text_reader_text(const player_app *app, char *out, size_t cap);

static void morph_pill_size(player_app *app, uint32_t target_w, uint32_t target_h) {
    if (app->mode != FARI_MODE_PLAYBACK) {
        return;
    }
    refresh_output_metrics(app);
    fari_geom target =
        fari_top_anchored_geometry(app->geom, FARI_MODE_PLAYBACK, target_w, target_h, app->output_w, app->output_h,
                                   &app->pill_drawer_shifted, &app->pill_drawer_saved_top);
    fari_morph_start(&app->morph, app->geom, target, mono_ms(), app->theme.reduced_motion);
    app->morph_kind = app->morph.active ? FARI_MORPH_PILL_RESIZE : FARI_MORPH_NONE;
    app->morph_ease = app->morph.active ? 0.0f : 1.0f;
    if (!app->morph.active) {
        app->geom = target;
        apply_surface_geometry(app, true);
    }
    app->needs_redraw = true;
}

static void close_fd_slot(int *fd) {
    if (*fd >= 0) {
        close(*fd);
        *fd = -1;
    }
}

static void stop_job(supervised_job *job) {
    close_fd_slot(&job->status_fd);
    close_fd_slot(&job->pcm_fd);
    close_fd_slot(&job->stderr_fd);
    close_fd_slot(&job->capture_ack_fd);
    if (job->pid <= 0) {
        return;
    }
    (void)kill(job->pid, SIGTERM);
    int wstatus = 0;
    for (int i = 0; i < 15; ++i) {
        pid_t r = waitpid(job->pid, &wstatus, WNOHANG);
        if (r == job->pid || (r < 0 && errno != EINTR)) {
            job->pid = -1;
            return;
        }
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 10000000L};
        nanosleep(&ts, NULL);
    }
    (void)kill(job->pid, SIGKILL);
    while (waitpid(job->pid, &wstatus, 0) < 0 && errno == EINTR) {
    }
    job->pid = -1;
}

static void stop_supervised_job(player_app *app) {
    stop_voice_preview(app);
    stop_job(&app->job);
}

static void spoken_reset(spoken_text *sp) {
    for (size_t i = 0U; i < sp->count; ++i) {
        free(sp->chunks[i].sentences);
    }
    free(sp->buf);
    free(sp->lines);
    *sp = (spoken_text){0};
}

/* Appends one reported passage; passages arrive in playback order. */
static void spoken_append(spoken_text *sp, const char *text, double start, const char *title) {
    if (title != NULL && title[0] != '\0') {
        snprintf(sp->title, sizeof sp->title, "%s", title);
    }
    size_t n = strlen(text);
    while (n > 0U && isspace((unsigned char)text[n - 1U])) {
        --n;
    }
    while (n > 0U && isspace((unsigned char)*text)) {
        ++text;
        --n;
    }
    if (n == 0U || sp->count >= (size_t)SPOKEN_MAX_CHUNKS) {
        return;
    }
    size_t sep = (sp->len > 0U) ? 1U : 0U;
    size_t need = sp->len + sep + n + 1U;
    if (need > (size_t)SPOKEN_MAX_BYTES) {
        return;
    }
    if (need > sp->cap) {
        size_t cap = (sp->cap == 0U) ? 4096U : sp->cap;
        while (cap < need) {
            cap *= 2U;
        }
        char *grown = realloc(sp->buf, cap);
        if (grown == NULL) {
            return;
        }
        sp->buf = grown;
        sp->cap = cap;
    }
    if (sep > 0U) {
        sp->buf[sp->len++] = ' ';
    }
    /* Line breaks and tabs read as spaces in the flowing transcript. */
    for (size_t k = 0U; k < n; ++k) {
        char c = text[k];
        sp->buf[sp->len + k] = (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
    }
    sp->chunks[sp->count++] = (spoken_chunk){.off = sp->len, .len = n, .start = start};
    sp->len += n;
    sp->buf[sp->len] = '\0';
}

/* Index of the passage being heard at stream time T, or SIZE_MAX before any text arrives. */
static size_t spoken_chunk_at(const spoken_text *sp, double t) {
    if (sp->count == 0U) {
        return SIZE_MAX;
    }
    size_t idx = 0U;
    for (size_t i = 1U; i < sp->count; ++i) {
        if (sp->chunks[i].start <= t + 0.05) {
            idx = i;
        } else {
            break;
        }
    }
    return idx;
}

/* Copies up to MAX_WORDS words of SRC (collapsed whitespace) into OUT, with an ellipsis when cut. */
static void first_words(const char *src, size_t src_len, size_t max_words, char *out, size_t cap) {
    size_t j = 0U;
    size_t words = 0U;
    bool in_word = false;
    bool cut = false;
    out[0] = '\0';
    for (size_t i = 0U; i < src_len && src[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (isspace(c)) {
            in_word = false;
            continue;
        }
        if (!in_word) {
            if (words == max_words) {
                cut = true;
                break;
            }
            if (words > 0U) {
                if (j + 1U >= cap) {
                    break;
                }
                out[j++] = ' ';
            }
            ++words;
            in_word = true;
        }
        if (j + 1U >= cap) {
            break;
        }
        out[j++] = (char)c;
    }
    while (j > 0U && ((unsigned char)out[j - 1U] & 0xC0U) == 0x80U) {
        --j; /* never end on a partial UTF-8 sequence */
    }
    if (j > 0U && ((unsigned char)out[j - 1U] & 0x80U) != 0U) {
        --j;
    }
    out[j] = '\0';
    if (cut && j + 4U < cap) {
        memcpy(out + j, "\xE2\x80\xA6", 4U);
    }
}

/* The prep-generated title when prep ran, otherwise the opening words of what is being read. */
static void player_title(const player_app *app, char *out, size_t cap) {
    if (app->spoken.title[0] != '\0') {
        snprintf(out, cap, "%s", app->spoken.title);
        return;
    }
    if (app->spoken.len > 0U) {
        first_words(app->spoken.buf, app->spoken.len, 5U, out, cap);
        return;
    }
    if (app->editor != NULL) {
        ush_text_view tv = ush_text_area_text(app->editor);
        if (tv.data != NULL && tv.len > 0U) {
            first_words(tv.data, tv.len, 5U, out, cap);
            if (out[0] != '\0') {
                return;
            }
        }
    }
    snprintf(out, cap, "%s", "Reading aloud");
}

/* The pill is not resizable: it always takes the active skin's size. */
static void morph_pill_preferred(player_app *app) {
    uint32_t pw = 0U;
    uint32_t ph = 0U;
    preferred_mode_size(app, FARI_MODE_PLAYBACK, &pw, &ph);
    morph_pill_size(app, pw, ph);
}

/* Answers a capture that waits for the card. "ok" keeps or allows the picture, "retake" takes it once more, and
 * "covered" leaves the card where it is and may be followed by another question. */
static void ack_capture_region(supervised_job *job, const char *answer) {
    if (job->capture_ack_fd < 0) {
        return;
    }
    char line[16];
    int n = snprintf(line, sizeof line, "%s\n", answer);
    (void)write_all_fd(job->capture_ack_fd, line, (size_t)n);
    if (strcmp(answer, "covered") != 0) {
        close_fd_slot(&job->capture_ack_fd);
    }
}

static bool parse_slurp_geometry(const char *s, int32_t *rx, int32_t *ry, uint32_t *rw, uint32_t *rh) {
    if (s == NULL || s[0] == '\0' || rx == NULL || ry == NULL || rw == NULL || rh == NULL) {
        return false;
    }
    int x = 0;
    int y = 0;
    unsigned w = 0U;
    unsigned h = 0U;
    if (sscanf(s, " %d , %d %u x %u", &x, &y, &w, &h) != 4 || w == 0U || h == 0U) {
        return false;
    }
    *rx = (int32_t)x;
    *ry = (int32_t)y;
    *rw = (uint32_t)w;
    *rh = (uint32_t)h;
    return true;
}

static void current_output_global_rect(const player_app *app, int32_t *ox, int32_t *oy, uint32_t *ow, uint32_t *oh) {
    *ox = 0;
    *oy = 0;
    *ow = (app->output_w > 0U) ? app->output_w : FARI_DEFAULT_OUTPUT_W;
    *oh = (app->output_h > 0U) ? app->output_h : FARI_DEFAULT_OUTPUT_H;
    if (app->layer == NULL) {
        return;
    }
    size_t n_out = ush_layer_output_count(app->layer);
    for (size_t i = 0U; i < n_out; ++i) {
        ush_layer_output_info oi = {0};
        if (!ush_layer_output_info_at(app->layer, i, &oi) || oi.logical_w == 0U || oi.logical_h == 0U) {
            continue;
        }
        if (n_out == 1U || (app->output_name[0] != '\0' && strcmp(oi.name, app->output_name) == 0)) {
            *ox = oi.logical_x;
            *oy = oi.logical_y;
            *ow = oi.logical_w;
            *oh = oi.logical_h;
            return;
        }
    }
}

static void card_show_again(player_app *app) {
    if (app->card_blank_until_ms != 0U) {
        app->card_blank_until_ms = 0U;
        app->needs_redraw = true;
    }
}

/* A scroll takes pictures from here on, so a card that made way for it shows itself where it arrived. */
static void card_show_on_arrival(player_app *app) {
    if (app->card_blank_until_ms != 0U) {
        uint64_t now = mono_ms();
        app->card_blank_until_ms = (app->card_arrives_ms > now) ? app->card_arrives_ms : now;
    }
}

/* Puts a card that was hidden for a capture back where it stood. */
static void capture_come_back(player_app *app) {
    card_show_again(app);
    if (!app->capture_hidden_for_shot) {
        return;
    }
    app->capture_hidden_for_shot = false;
    app->needs_redraw = true;
    if (app->layer == NULL || app->surface != NULL) {
        return;
    }
    fari_geom was = app->geom;
    if (show_overlay_surface(app, false) && app->capture_was_shown &&
        strcmp(app->capture_output, app->output_name) == 0) {
        app->geom = fari_clamp_geometry(app->mode, was, app->output_w, app->output_h);
        apply_surface_geometry(app, true);
    }
}

/* Moves a card that made way for a region back to where the user had it. */
static void capture_go_home(player_app *app, bool smooth) {
    if (!app->capture_has_saved_geom) {
        return;
    }
    fari_geom saved = app->capture_saved_geom;
    app->capture_has_saved_geom = false;
    refresh_output_metrics(app);
    fari_geom target = app->geom;
    target.margin_left = saved.margin_left;
    target.margin_top = saved.margin_top;
    target = fari_clamp_geometry(app->mode, target, app->output_w, app->output_h);
    if (smooth && !app->offscreen.enabled && app->surface != NULL) {
        fari_morph_start(&app->morph, app->geom, target, mono_ms(), app->theme.reduced_motion);
        app->morph_kind = FARI_MORPH_NONE;
        app->morph_ease = app->morph.active ? 0.0f : 1.0f;
        if (!app->morph.active) {
            app->geom = target;
            apply_surface_geometry(app, true);
        }
    } else {
        clear_morph(app);
        app->geom = target;
        apply_surface_geometry(app, true);
    }
    app->needs_redraw = true;
}

/* The capture is over. The card stays beside a region that can still be scrolled, clear of what it reads. */
static void restore_capture_state(player_app *app, bool smooth) {
    capture_come_back(app);
    if (!app->scroll.offered) {
        capture_go_home(app, smooth);
    }
}

/* Takes the card off the screen, so that all of it can be selected. */
static void capture_leave_screen(player_app *app) {
    if (app->capture_hidden_for_shot) {
        return;
    }
    finish_morph(app);
    refresh_output_metrics(app);
    app->capture_was_shown = app->mapped || app->layer == NULL;
    snprintf(app->capture_output, sizeof app->capture_output, "%s", app->output_name);
    app->capture_hidden_for_shot = true;
    unmap_surface_for_capture(app);
}

/* The picture is taken: the card shows itself and the button beside the region may appear. */
static void capture_settled(player_app *app) {
    capture_come_back(app);
    if (app->scroll.float_due) {
        app->scroll.float_due = false;
        (void)scroll_float_open(app, app->scroll.region);
    }
}

/* Clears the region of the card, whose shadow reaches less far than the distance kept, and returns the answer to the
 * capture. A picture that shows the card, or a scroll that would, is first left to a capture without overlays, for
 * which the card stays. Only when that cannot be done does the card make way. */
static const char *capture_make_way(player_app *app, const fari_status_event *ev) {
    enum { DISTANCE = 16 };
    _Static_assert((int)DISTANCE >= (int)FARI_SHADOW_GUTTER, "the shadow must stay out of the picture");
    int32_t rx = 0;
    int32_t ry = 0;
    uint32_t rw = 0U;
    uint32_t rh = 0U;
    if (!parse_slurp_geometry(ev->geometry, &rx, &ry, &rw, &rh)) {
        return "ok";
    }
    finish_morph(app);
    refresh_output_metrics(app);
    int32_t out_x = 0;
    int32_t out_y = 0;
    uint32_t out_w = 0U;
    uint32_t out_h = 0U;
    current_output_global_rect(app, &out_x, &out_y, &out_w, &out_h);
    fari_capture_dodge_result res =
        fari_dodge_capture_region(app->geom, out_x, out_y, out_w, out_h, rx, ry, rw, rh, DISTANCE);
    bool in_the_way = res.moved || res.hide_needed;
    bool scroll_starts = strcmp(ev->capture_mode, "scroll") == 0;
    bool covered = in_the_way && (ev->scroll || scroll_starts) && !ev->clear;
    if (covered) {
        res.moved = false;
    } else if (res.moved || (in_the_way && ev->scroll)) {
        /* A compositor may slide a surface to its new place, so the card shows nothing before it moves. */
        app->card_blank_until_ms = mono_ms() + (uint64_t)CAPTURE_BLANK_MS;
        menu_close(app);
        show_nothing(app, app->surface, app->cpu_target);
    } else if (in_the_way) {
        capture_leave_screen(app);
    }
    if (res.moved) {
        if (!app->capture_has_saved_geom) {
            app->capture_saved_geom = app->geom;
            app->capture_has_saved_geom = true;
        }
        clear_morph(app);
        app->geom = res.geom;
        apply_surface_geometry(app, true);
        app->card_arrives_ms = mono_ms() + (uint64_t)CAPTURE_SLIDE_MS;
    }
    if (ev->scroll) {
        app->scroll.offered = true;
        snprintf(app->scroll.geometry, sizeof app->scroll.geometry, "%s", ev->geometry);
        app->scroll.capture[0] = '\0';
        app->scroll.region = (fari_area){rx, ry, (int32_t)rw, (int32_t)rh};
        app->scroll.float_due = true;
    }
    return covered ? "covered" : ((ev->scroll && in_the_way) ? "retake" : "ok");
}

static void capture_back_to_compose(player_app *app) {
    capture_come_back(app);
    morph_to_mode(app, FARI_MODE_COMPOSE);
}

/* The selection was cancelled: a card that only came up for it leaves again. */
static void region_cancelled(player_app *app) {
    capture_back_to_compose(app);
    if (job_is_region(app) && app->region_from_hidden) {
        finish_morph(app);
        dismiss_overlay(app);
    }
}

static pid_t parse_json_pid(const char *json) {
    const char *p = strstr(json, "\"pid\"");
    if (p == NULL) {
        return 0;
    }
    p = strchr(p + 5, ':');
    if (p == NULL) {
        return 0;
    }
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '"') {
        ++p;
    }
    char *endp = NULL;
    long val = strtol(p, &endp, 10);
    if (endp == p || val <= 0 || val > INT_MAX) {
        return 0;
    }
    return (pid_t)val;
}

static pid_t check_live_session_pid(const char *path, bool is_json, pid_t ignore_pid) {
    FILE *fp = fopen(path, "r");
    if (fp == NULL) {
        return 0;
    }
    char buf[1024];
    size_t n = fread(buf, 1U, sizeof buf - 1U, fp);
    fclose(fp);
    if (n == 0U) {
        return 0;
    }
    buf[n] = '\0';
    pid_t pid = 0;
    if (is_json) {
        pid = parse_json_pid(buf);
    } else {
        char *endp = NULL;
        long val = strtol(buf, &endp, 10);
        if (endp != buf && val > 0 && val <= INT_MAX) {
            pid = (pid_t)val;
        }
    }
    if (pid <= 0 || pid == ignore_pid) {
        return 0;
    }
    if (kill(pid, 0) != 0) {
        return 0;
    }
    return pid;
}

static pid_t detect_external_scroll_session(const player_app *app) {
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (rt == NULL || rt[0] == '\0') {
        return 0;
    }
    char path[512];
    snprintf(path, sizeof path, "%s/rotulus/session.json", rt);
    pid_t pid = check_live_session_pid(path, true, app->job.pid);
    if (pid > 0) {
        return pid;
    }
    snprintf(path, sizeof path, "%s/rotulus/session.pid", rt);
    pid = check_live_session_pid(path, false, app->job.pid);
    if (pid > 0) {
        return pid;
    }
    snprintf(path, sizeof path, "%s/fari/region/scroll.json", rt);
    pid = check_live_session_pid(path, true, app->job.pid);
    if (pid > 0) {
        return pid;
    }
    snprintf(path, sizeof path, "%s/fari/scroll.json", rt);
    return check_live_session_pid(path, true, app->job.pid);
}

static void finish_active_capture(player_app *app) {
    if (app->capture.step == CAPTURE_SCROLLING) {
        (void)kill(app->capture.job.pid, SIGUSR1);
        app->capture.step = CAPTURE_READING;
        app->needs_redraw = true;
        return;
    }
    if (app->job.pid > 0) {
        (void)kill(app->job.pid, SIGUSR1);
        app->job.state = FARI_JOB_LOADING;
        snprintf(app->job.stage, sizeof app->job.stage, "Finishing capture...");
        app->needs_redraw = true;
    } else if (app->external_capture_pid > 0) {
        (void)kill(app->external_capture_pid, SIGUSR1);
        app->external_capture_pid = 0;
        app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
        app->job.stage[0] = '\0';
        if (app->has_audio) {
            morph_pill_preferred(app);
        } else {
            morph_to_mode(app, FARI_MODE_COMPOSE);
        }
        app->needs_redraw = true;
    }
}

static void forget_submitted(player_app *app) {
    free(app->submitted);
    app->submitted = NULL;
}

static void set_job_error_ex(player_app *app, fari_job_state state, const char *err_cls, const char *msg,
                             const fari_cost_refusal_info *cost) {
    restore_capture_state(app, false);
    sync_skin_state(app);
    return_unheard_reading(app);
    app->job.state = state;
    snprintf(app->job.error_class, sizeof app->job.error_class, "%s",
             (err_cls != NULL && err_cls[0] != '\0') ? err_cls : "Error");
    snprintf(app->job.error_msg, sizeof app->job.error_msg, "%s",
             (msg != NULL && msg[0] != '\0') ? msg : "Job failed");
    app->job.cost_refusal = (cost != NULL) ? *cost : (fari_cost_refusal_info){0};
    if (app->mode == FARI_MODE_NOWPLAYING) {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
    }
    uint32_t target_w = 0U;
    uint32_t target_h = 0U;
    playback_desired_size(app, &target_w, &target_h);
    morph_pill_size(app, target_w, target_h);
    app->needs_redraw = true;
}

static void set_job_error(player_app *app, fari_job_state state, const char *err_cls, const char *msg) {
    set_job_error_ex(app, state, err_cls, msg, NULL);
}

static bool job_is_region(const player_app *app) {
    return app->last_job_kind == JOB_LAUNCH_REGION_READ || app->last_job_kind == JOB_LAUNCH_REGION_SINGLE ||
           app->last_job_kind == JOB_LAUNCH_REGION_SCROLL;
}

static void handle_job_status_event(player_app *app, const fari_status_event *ev) {
    if (ev->route[0] != '\0') {
        snprintf(app->job.route_label, sizeof app->job.route_label, "%s", ev->route);
        snprintf(app->spoken.route, sizeof app->spoken.route, "%s", ev->route);
    }
    if (ev->reading_id[0] != '\0' || ev->unkept) {
        snprintf(app->spoken.reading_id, sizeof app->spoken.reading_id, "%s", ev->reading_id);
        app->spoken.unkept = ev->unkept;
    }
    fari_reading_facts_merge(&app->spoken.facts, &ev->facts);
    if (ev->facts.has_altered || ev->facts.has_cast) {
        app->needs_redraw = true;
    }
    if (ev->kind == FARI_STATUS_NOTICE) {
        char text[FARI_NOTICE_BYTES] = "";
        char short_text[FARI_NOTICE_BYTES] = "";
        if (fari_notice_format(&app->catalog, ev, text, sizeof text)) {
            if (!fari_notice_format_short(&app->catalog, ev, short_text, sizeof short_text)) {
                snprintf(short_text, sizeof short_text, "%s", text);
            }
            fari_notice_set_forms(&app->notice, text, short_text, mono_ms());
            app->needs_redraw = true;
        }
        return;
    }
    if (app->standalone_status) {
        if (ev->kind == FARI_STATUS_TEXT) {
            spoken_append(&app->spoken, ev->text, ev->start_seconds, ev->title);
            app->needs_redraw = true;
        }
        return;
    }
    if (ev->kind != FARI_STATUS_ACCEPTED && ev->kind != FARI_STATUS_CAPTURE_REGION &&
        ev->kind != FARI_STATUS_CANCELLED &&
        (ev->kind != FARI_STATUS_CAPTURING || strcmp(ev->capture_mode, "scroll") != 0)) {
        capture_settled(app);
    }
    switch (ev->kind) {
    case FARI_STATUS_ACCEPTED:
        if (ev->speed > 0.0) {
            pace_reading(app, ev->speed);
        }
        snprintf(app->job.stage, sizeof app->job.stage, "Accepted...");
        break;
    case FARI_STATUS_SELECTING:
        app->job.state = FARI_JOB_LOADING;
        snprintf(app->job.stage, sizeof app->job.stage, "%s",
                 strcmp(ev->capture_mode, "scroll") == 0 ? "Select scroll region..." : "Select region...");
        break;
    case FARI_STATUS_CAPTURE_REGION:
        ack_capture_region(&app->job, capture_make_way(app, ev));
        app->scroll.to_text = false;
        take_one_reading(app);
        snprintf(app->job.stage, sizeof app->job.stage, "%s",
                 strcmp(ev->capture_mode, "scroll") == 0 ? "Starting scroll..." : "Capturing...");
        break;
    case FARI_STATUS_CAPTURING:
        if (strcmp(ev->capture_mode, "scroll") != 0) {
            snprintf(app->job.stage, sizeof app->job.stage, "Reading text...");
            break;
        }
        card_show_on_arrival(app);
        app->job.state = FARI_JOB_CAPTURING;
        snprintf(app->job.stage, sizeof app->job.stage, "Capturing scroll");
        snprintf(app->job.route_label, sizeof app->job.route_label, "Scroll capture");
        break;
    case FARI_STATUS_OCR:
        snprintf(app->replaced_id, sizeof app->replaced_id, "%s", job_is_region(app) ? app->region.replaces : "");
        hide_replaced_reading(app);
        restore_capture_state(app, true);
        app->job.state = FARI_JOB_LOADING;
        snprintf(app->job.stage, sizeof app->job.stage, "Reading text...");
        break;
    case FARI_STATUS_PREPPING:
        if (ev->prep_backend[0] != '\0') {
            snprintf(app->job.stage, sizeof app->job.stage, "Preparing (%s)...", ev->prep_backend);
        } else {
            snprintf(app->job.stage, sizeof app->job.stage, "Preparing...");
        }
        break;
    case FARI_STATUS_SYNTHESIZING:
        snprintf(app->job.stage, sizeof app->job.stage, "Synthesizing...");
        break;
    case FARI_STATUS_FIRST_AUDIO:
        app->job.got_first_audio = true;
        if (app->submitted != NULL) {
            fari_capture_box_heard(&app->box, app->submitted, strlen(app->submitted));
            forget_submitted(app);
        }
        take_one_reading(app);
        snprintf(app->job.stage, sizeof app->job.stage, "Starting playback...");
        break;
    case FARI_STATUS_PLAYING:
        snprintf(app->job.stage, sizeof app->job.stage, "Playing");
        if (app->job.audio_started) {
            app->job.state = FARI_JOB_PLAYING;
        }
        break;
    case FARI_STATUS_COMPLETE:
        app->job.got_terminal_event = true;
        if (app->job.audio_started) {
            app->job.state = FARI_JOB_PLAYING;
        }
        break;
    case FARI_STATUS_CANCELLED:
        app->job.got_terminal_event = true;
        scroll_offer_end(app);
        stop_supervised_job(app);
        return_unheard_reading(app);
        app->job.state = FARI_JOB_IDLE;
        app->job.stage[0] = '\0';
        app->job.error_class[0] = '\0';
        app->job.error_msg[0] = '\0';
        app->job.cost_refusal = (fari_cost_refusal_info){0};
        region_cancelled(app);
        return;
    case FARI_STATUS_REFUSED:
        app->job.got_terminal_event = true;
        set_job_error_ex(app, FARI_JOB_REFUSED, ev->error_class[0] != '\0' ? ev->error_class : "PolicyError",
                         ev->message[0] != '\0' ? ev->message : "Request refused by policy", &ev->cost);
        return;
    case FARI_STATUS_FAILED:
        app->job.got_terminal_event = true;
        set_job_error(app, FARI_JOB_FAILED, ev->error_class[0] != '\0' ? ev->error_class : "Error",
                      ev->message[0] != '\0' ? ev->message : "Synthesis failed");
        return;
    case FARI_STATUS_TEXT:
        spoken_append(&app->spoken, ev->text, ev->start_seconds, ev->title);
        break;
    case FARI_STATUS_RECOGNIZED: /* belongs to a capture for the compose box */
    case FARI_STATUS_NOTICE:
    case FARI_STATUS_UNKNOWN:
        break;
    }
    app->needs_redraw = true;
}

static void drain_job_status(player_app *app, supervised_job *job,
                             void (*handle)(player_app *, const fari_status_event *)) {
    if (job->status_fd < 0) {
        return;
    }
    for (;;) {
        size_t avail = sizeof job->status_buf - 1U - job->status_buf_len;
        if (avail == 0U) {
            job->status_buf_len = 0U;
            avail = sizeof job->status_buf - 1U;
        }
        ssize_t r = read(job->status_fd, job->status_buf + job->status_buf_len, avail);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_fd_slot(&job->status_fd);
            break;
        }
        if (r == 0) {
            close_fd_slot(&job->status_fd);
            break;
        }
        job->status_buf_len += (size_t)r;
        job->status_buf[job->status_buf_len] = '\0';

        char *line_start = job->status_buf;
        for (;;) {
            char *nl = strchr(line_start, '\n');
            if (nl == NULL) {
                break;
            }
            *nl = '\0';
            fari_status_event ev = {0};
            if (fari_status_parse_line(line_start, &ev)) {
                handle(app, &ev);
                if (job->status_fd < 0) {
                    job->status_buf_len = 0U;
                    job->status_buf[0] = '\0';
                    return;
                }
            }
            line_start = nl + 1;
        }
        size_t rem = strlen(line_start);
        if (rem > 0U && line_start != job->status_buf) {
            memmove(job->status_buf, line_start, rem);
        }
        job->status_buf_len = rem;
        job->status_buf[rem] = '\0';
    }
}

static void drain_job_stderr(supervised_job *job) {
    if (job->stderr_fd < 0) {
        return;
    }
    char chunk[256];
    for (;;) {
        ssize_t r = read(job->stderr_fd, chunk, sizeof chunk);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_fd_slot(&job->stderr_fd);
            break;
        }
        if (r == 0) {
            close_fd_slot(&job->stderr_fd);
            break;
        }
        size_t n = (size_t)r;
        size_t cap = sizeof job->stderr_buf - 1U;
        if (job->stderr_buf_len + n > cap) {
            size_t drop = (job->stderr_buf_len + n) - cap;
            if (drop >= job->stderr_buf_len) {
                job->stderr_buf_len = 0U;
            } else {
                memmove(job->stderr_buf, job->stderr_buf + drop, job->stderr_buf_len - drop);
                job->stderr_buf_len -= drop;
            }
        }
        size_t copy_n = (n <= cap - job->stderr_buf_len) ? n : (cap - job->stderr_buf_len);
        memcpy(job->stderr_buf + job->stderr_buf_len, chunk, copy_n);
        job->stderr_buf_len += copy_n;
        job->stderr_buf[job->stderr_buf_len] = '\0';
    }
}

static void extract_last_stderr_line(const char *buf, char *out, size_t cap) {
    out[0] = '\0';
    if (buf == NULL || buf[0] == '\0') {
        return;
    }
    const char *end = buf + strlen(buf);
    while (end > buf && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ' || end[-1] == '\t')) {
        --end;
    }
    if (end == buf) {
        return;
    }
    const char *start = end;
    while (start > buf && start[-1] != '\n' && start[-1] != '\r') {
        --start;
    }
    while (start < end && (*start == ' ' || *start == '\t')) {
        ++start;
    }
    size_t len = (size_t)(end - start);
    if (len >= cap) {
        len = cap - 1U;
    }
    memcpy(out, start, len);
    out[len] = '\0';
}

static void try_start_job_audio(player_app *app) {
    if (app->job.pcm_fd < 0 || app->job.audio_started) {
        return;
    }
    struct pollfd pfd = {.fd = app->job.pcm_fd, .events = POLLIN};
    int pr = poll(&pfd, 1, 0);
    if (pr <= 0) {
        return;
    }
    if ((pfd.revents & POLLIN) != 0) {
        int fd = app->job.pcm_fd;
        app->job.pcm_fd = -1;
        if (init_playback_from_fd(app, fd, true)) {
            app->job.audio_started = true;
            app->job.state = FARI_JOB_PLAYING;
            morph_pill_preferred(app);
            app->needs_redraw = true;
        } else {
            set_job_error(app, FARI_JOB_FAILED, "PlaybackError",
                          "Audio arrived but the player could not start. Check libmpv and the audio service.");
        }
    } else if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
        close_fd_slot(&app->job.pcm_fd);
    }
}

static void poll_supervised_job(player_app *app) {
    drain_job_status(app, &app->job, handle_job_status_event);
    drain_job_stderr(&app->job);
    try_start_job_audio(app);

    if (app->job.pid <= 0) {
        return;
    }
    int wstatus = 0;
    pid_t r = waitpid(app->job.pid, &wstatus, WNOHANG);
    if (r != app->job.pid) {
        return;
    }
    app->job.pid = -1;

    drain_job_status(app, &app->job, handle_job_status_event);
    drain_job_stderr(&app->job);
    try_start_job_audio(app);
    close_fd_slot(&app->job.status_fd);
    close_fd_slot(&app->job.stderr_fd);
    close_fd_slot(&app->job.pcm_fd);
    close_fd_slot(&app->job.capture_ack_fd);

    if (app->job.state == FARI_JOB_IDLE && app->job.got_terminal_event) {
        return;
    }
    if (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        restore_capture_state(app, false);
        start_recent_fetch(app);
        return;
    }
    if (app->job.audio_started && app->has_audio) {
        restore_capture_state(app, false);
        app->job.state = FARI_JOB_PLAYING;
        start_recent_fetch(app);
        app->needs_redraw = true;
        return;
    }
    if ((WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 130) ||
        (WIFSIGNALED(wstatus) && (WTERMSIG(wstatus) == SIGTERM || WTERMSIG(wstatus) == SIGINT))) {
        return_unheard_reading(app);
        scroll_offer_end(app);
        app->job.state = FARI_JOB_IDLE;
        app->job.stage[0] = '\0';
        app->job.error_class[0] = '\0';
        app->job.error_msg[0] = '\0';
        region_cancelled(app);
        return;
    }

    char fallback[256] = "";
    extract_last_stderr_line(app->job.stderr_buf, fallback, sizeof fallback);
    if (fallback[0] == '\0') {
        if (WIFEXITED(wstatus)) {
            int code = WEXITSTATUS(wstatus);
            if (code == 0) {
                snprintf(fallback, sizeof fallback, "Job completed without audio output");
            } else {
                snprintf(fallback, sizeof fallback, "fari exited with status %d", code);
            }
        } else if (WIFSIGNALED(wstatus)) {
            snprintf(fallback, sizeof fallback, "fari stopped by signal %d", WTERMSIG(wstatus));
        } else {
            snprintf(fallback, sizeof fallback, "fari exited unexpectedly");
        }
    }
    set_job_error(app, FARI_JOB_FAILED, "ProcessExit", fallback);
}

static int stage_compose_text_fd(ush_text_view tv) {
    char tmp_path[512];
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (rt != NULL && rt[0] != '\0') {
        snprintf(tmp_path, sizeof tmp_path, "%s/fari", rt);
        (void)mkdir_p_mode(tmp_path, 0700);
        snprintf(tmp_path, sizeof tmp_path, "%s/fari/compose-XXXXXX", rt);
    } else {
        snprintf(tmp_path, sizeof tmp_path, "/tmp/fari-compose-XXXXXX");
    }
    int tfd = mkstemp(tmp_path);
    if (tfd < 0) {
        return -1;
    }
    unlink(tmp_path);
    size_t written = 0U;
    while (written < tv.len) {
        ssize_t w = write(tfd, tv.data + written, tv.len - written);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(tfd);
            return -1;
        }
        written += (size_t)w;
    }
    (void)lseek(tfd, 0, SEEK_SET);
    return tfd;
}

static void reading_voice_reset(player_app *app) {
    app->reading_accent[0] = '\0';
    app->reading_gender[0] = '\0';
    app->reading_surprise = false;
}

static void prepare_one_reading(player_app *app) {
    app->once = (one_reading){0};
    snprintf(app->once.accent, sizeof app->once.accent, "%s", app->reading_accent);
    snprintf(app->once.gender, sizeof app->once.gender, "%s", app->reading_gender);
    app->once.surprise = app->reading_surprise;
    /* A gender is a trait of a drawn voice, so it needs a drawing even where the usual voice is fixed. */
    const fari_cast_family *home = fari_cast_active_family(&app->catalog, home_family(app));
    bool fixed = fari_voice_choice_for(&app->catalog.voice_prefs, compose_route(app), (home != NULL) ? home->id : NULL) == FARI_VOICE_SAME;
    if (app->reading_surprise) {
        snprintf(app->once.variety, sizeof app->once.variety, "any");
    } else if (app->reading_gender[0] != '\0' && fixed) {
        snprintf(app->once.variety, sizeof app->once.variety, "random");
    }
    if (steer_has_text(app)) {
        ush_text_view tv = ush_text_area_text(app->steer_editor);
        char clean[FARI_STEER_MAX_BYTES + 1];
        if (fari_steer_clean(tv.data, tv.len, clean, sizeof clean) > 0U) {
            snprintf(app->once.steer, sizeof app->once.steer, "%s", clean);
        }
    }
}

static void take_one_reading(player_app *app) {
    if (app->once.taken || (app->once.steer[0] == '\0' && app->once.accent[0] == '\0' && app->once.gender[0] == '\0' &&
                             !app->once.surprise)) {
        return;
    }
    app->once.taken = true;
    reading_voice_reset(app);
    app->voice_tray = false;
    app->tray_row = 0U;
    app->steer_open = false;
    app->steer_refocus = false;
    if (app->steer_editor != NULL) {
        (void)ush_text_area_set_text(app->steer_editor, "", 0U);
        ush_text_area_set_focused(app->steer_editor, false, mono_ms());
    }
    compose_fit_height(app, false);
}

/* Gives a taken instruction back to compose, unless a newer one stands there. */
static void restore_one_reading(player_app *app) {
    if (!app->once.taken || steer_has_text(app) || reading_voice_set(app)) {
        return;
    }
    app->once.taken = false;
    snprintf(app->reading_accent, sizeof app->reading_accent, "%s", app->once.accent);
    snprintf(app->reading_gender, sizeof app->reading_gender, "%s", app->once.gender);
    app->reading_surprise = app->once.surprise;
    if (app->once.steer[0] != '\0') {
        steer_set_text(app, app->once.steer);
    }
    app->steer_open = app->steer_editor != NULL || ush_text_area_open(&app->steer_editor) == USH_OK;
    compose_fit_height(app, false);
}

/* A run cancelled or refused before it was heard has not used its instruction up. */
static void return_unheard_reading(player_app *app) {
    if (!app->job.got_first_audio && !app->job.audio_started) {
        restore_one_reading(app);
    }
}

static void args_one_reading(fari_args *args, const one_reading *once) {
    fari_args_option(args, "--steer", once->steer);
    fari_args_option(args, "--accent", once->accent);
    fari_args_option(args, "--voice-gender", once->gender);
    fari_args_option(args, "--voice-variety", once->variety);
}

static void args_option_fd(fari_args *args, const char *name, int fd) {
    char buf[16];
    snprintf(buf, sizeof buf, "%d", fd);
    fari_args_option(args, name, buf);
}

static void args_option_cost(fari_args *args, double max_cost_usd) {
    if (max_cost_usd > 0.0 && isfinite(max_cost_usd)) {
        char buf[32];
        snprintf(buf, sizeof buf, "%.2f", max_cost_usd);
        fari_args_option(args, "--max-cost", buf);
    }
}

static pid_t spawn_supervised_speak_child(int tfd, int status_pipe[2], int pcm_pipe[2], int stderr_pipe[2],
                                          const fari_route_item *item, const char *prep_val,
                                          const char *prep_model, double max_cost_override_usd, bool keep_nothing,
                                          const one_reading *once, const fari_box_capture *const *captures,
                                          size_t capture_count) {
    fari_args args = {0};
    fari_args_add(&args, fari_cli_bin());
    fari_args_add(&args, "speak");
    fari_args_option(&args, "--source", "overlay");
    fari_args_option(&args, "--surface", "overlay");
    args_option_fd(&args, "--status-fd", status_pipe[1]);
    args_option_fd(&args, "--pcm-fd", pcm_pipe[1]);
    fari_args_option(&args, "--prep", prep_val);
    if (strcmp(prep_val, "none") != 0) {
        fari_args_option(&args, "--prep-model", prep_model);
    }
    if (item != NULL) {
        fari_args_option(&args, item->is_setup ? "--setup" : "--route", item->id);
    }
    args_option_cost(&args, max_cost_override_usd);
    fari_args_option(&args, "--keep", keep_nothing ? "nothing" : NULL);
    args_one_reading(&args, once);
    for (size_t i = 0U; i < capture_count; ++i) {
        fari_args_option(&args, "--capture", captures[i]->id);
    }

    char *const *argv = fari_args_argv(&args);
    if (argv == NULL) {
        fari_args_free(&args);
        errno = ENOMEM;
        return -1;
    }
    pid_t child = fork();
    if (child != 0) {
        fari_args_free(&args);
        return child;
    }
    (void)dup2(tfd, STDIN_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
        (void)dup2(devnull, STDOUT_FILENO);
        if (devnull > 2) {
            close(devnull);
        }
    }
    (void)dup2(stderr_pipe[1], STDERR_FILENO);
    (void)fcntl(status_pipe[1], F_SETFD, 0);
    (void)fcntl(pcm_pipe[1], F_SETFD, 0);
    close(tfd);
    close(status_pipe[0]);
    close(pcm_pipe[0]);
    close(stderr_pipe[0]);
    close(stderr_pipe[1]);
    execvp(argv[0], argv);
    const char *why = strerror(errno);
    (void)write(STDERR_FILENO, why, strlen(why));
    (void)write(STDERR_FILENO, "\n", 1U);
    _exit(127);
}

static void stop_text_capture(player_app *app) {
    stop_job(&app->capture.job);
    app->capture.step = CAPTURE_NONE;
}

static const char *newest_picture(const fari_box_capture *const *held, size_t count) {
    for (size_t i = count; i > 0U; --i) {
        if (held[i - 1U]->picture[0] != '\0') {
            return held[i - 1U]->picture;
        }
    }
    return "";
}

/* A reading that is not of this region starts: the card goes home and nothing offers the scroll any more. */
static void leave_region(player_app *app) {
    scroll_offer_end(app);
    capture_come_back(app);
    capture_go_home(app, false);
}

static void submit_compose_speak_ex(player_app *app, double max_cost_override_usd) {
    if (app->editor == NULL) {
        return;
    }
    ush_text_view tv = ush_text_area_text(app->editor);
    if (tv.data == NULL || tv.len == 0U) {
        return;
    }
    bool any_non_ws = false;
    for (size_t i = 0U; i < tv.len; ++i) {
        if (!isspace((unsigned char)tv.data[i])) {
            any_non_ws = true;
            break;
        }
    }
    if (!any_non_ws) {
        return;
    }

    stop_text_capture(app);
    leave_region(app);
    persist_ui_state(app);
    stop_supervised_job(app);
    teardown_playback_pipeline(app);
    spoken_reset(&app->spoken);
    leave_reading_pace(app);
    fari_notice_clear(&app->notice);
    const fari_box_capture *captures[FARI_BOX_CAPTURES];
    size_t capture_count = fari_capture_box_held(&app->box, tv.data, tv.len, captures);
    snprintf(app->spoken.picture, sizeof app->spoken.picture, "%s", newest_picture(captures, capture_count));
    forget_submitted(app);

    int tfd = stage_compose_text_fd(tv);
    if (tfd < 0) {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Could not stage compose text");
        return;
    }

    int status_pipe[2] = {-1, -1};
    int pcm_pipe[2] = {-1, -1};
    int stderr_pipe[2] = {-1, -1};
    if (pipe2(status_pipe, O_CLOEXEC) != 0 || pipe2(pcm_pipe, O_CLOEXEC) != 0 || pipe2(stderr_pipe, O_CLOEXEC) != 0) {
        close(tfd);
        close_fd_slot(&status_pipe[0]);
        close_fd_slot(&status_pipe[1]);
        close_fd_slot(&pcm_pipe[0]);
        close_fd_slot(&pcm_pipe[1]);
        close_fd_slot(&stderr_pipe[0]);
        close_fd_slot(&stderr_pipe[1]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Could not open status and audio pipes");
        return;
    }

    const fari_route_item *item = current_route_item(app);
    const char *backend = active_prep_backend(app);
    const char *prep_val = (app->prep_enabled && backend != NULL) ? backend : "none";
    prepare_one_reading(app);
    pid_t child = spawn_supervised_speak_child(tfd, status_pipe, pcm_pipe, stderr_pipe, item, prep_val,
                                               active_prep_model(app), max_cost_override_usd, app->keep_nothing,
                                               &app->once, captures, capture_count);
    close(tfd);
    close(status_pipe[1]);
    close(pcm_pipe[1]);
    close(stderr_pipe[1]);
    if (child < 0) {
        close(status_pipe[0]);
        close(pcm_pipe[0]);
        close(stderr_pipe[0]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Failed to start fari speak process");
        return;
    }

    (void)fcntl(status_pipe[0], F_SETFL, O_NONBLOCK);
    (void)fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);
    app->standalone_status = false;
    app->job = (supervised_job){
        .pid = child,
        .status_fd = status_pipe[0],
        .pcm_fd = pcm_pipe[0],
        .stderr_fd = stderr_pipe[0],
        .capture_ack_fd = -1,
        .state = FARI_JOB_LOADING,
        .started_ms = mono_ms(),
    };
    snprintf(app->job.stage, sizeof app->job.stage, "Starting...");
    snprintf(app->job.route_label, sizeof app->job.route_label, "%s",
             (item != NULL && item->label[0] != '\0') ? item->label : app->catalog.default_route);
    app->last_job_kind = JOB_LAUNCH_SPEAK;
    app->submitted = strndup(tv.data, tv.len);
    take_one_reading(app);
    app->last_job_reading_id[0] = '\0';

    if (app->mode == FARI_MODE_PLAYBACK) {
        morph_pill_preferred(app);
    } else {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
    }
    app->needs_redraw = true;
}

static void submit_compose_speak(player_app *app) {
    submit_compose_speak_ex(app, 0.0);
}

static pid_t spawn_supervised_recent_child(const char *reading_id, bool is_replay, int status_pipe[2], int pcm_pipe[2],
                                           int stderr_pipe[2], const fari_route_item *item,
                                           double max_cost_override_usd) {
    fari_args args = {0};
    fari_args_add(&args, fari_cli_bin());
    if (is_replay) {
        fari_args_add(&args, "replay");
        fari_args_add(&args, reading_id);
    } else {
        fari_args_add(&args, "script");
        fari_args_add(&args, "render");
        fari_args_add(&args, reading_id);
        fari_args_option(&args, "--surface", "overlay");
    }
    args_option_fd(&args, "--status-fd", status_pipe[1]);
    args_option_fd(&args, "--pcm-fd", pcm_pipe[1]);
    if (!is_replay) {
        if (item != NULL) {
            fari_args_option(&args, item->is_setup ? "--setup" : "--route", item->id);
        }
        args_option_cost(&args, max_cost_override_usd);
    }

    char *const *argv = fari_args_argv(&args);
    if (argv == NULL) {
        fari_args_free(&args);
        errno = ENOMEM;
        return -1;
    }
    pid_t child = fork();
    if (child != 0) {
        fari_args_free(&args);
        return child;
    }
    int devnull_in = open("/dev/null", O_RDONLY);
    if (devnull_in >= 0) {
        (void)dup2(devnull_in, STDIN_FILENO);
        if (devnull_in > 2) {
            close(devnull_in);
        }
    }
    int devnull_out = open("/dev/null", O_WRONLY);
    if (devnull_out >= 0) {
        (void)dup2(devnull_out, STDOUT_FILENO);
        if (devnull_out > 2) {
            close(devnull_out);
        }
    }
    (void)dup2(stderr_pipe[1], STDERR_FILENO);
    (void)fcntl(status_pipe[1], F_SETFD, 0);
    (void)fcntl(pcm_pipe[1], F_SETFD, 0);
    close(status_pipe[0]);
    close(pcm_pipe[0]);
    close(stderr_pipe[0]);
    close(stderr_pipe[1]);
    execvp(argv[0], argv);
    const char *why = strerror(errno);
    (void)write(STDERR_FILENO, why, strlen(why));
    (void)write(STDERR_FILENO, "\n", 1U);
    _exit(127);
}

static void submit_recent_by_id_ex(player_app *app, const char *reading_id, bool has_audio, const char *voice_hint,
                                   double max_cost_override_usd) {
    if (reading_id == NULL || reading_id[0] == '\0') {
        return;
    }
    stop_text_capture(app);
    leave_region(app);
    persist_ui_state(app);
    stop_supervised_job(app);
    teardown_playback_pipeline(app);
    spoken_reset(&app->spoken);
    leave_reading_pace(app);
    fari_notice_clear(&app->notice);
    forget_submitted(app);

    int status_pipe[2] = {-1, -1};
    int pcm_pipe[2] = {-1, -1};
    int stderr_pipe[2] = {-1, -1};
    if (pipe2(status_pipe, O_CLOEXEC) != 0 || pipe2(pcm_pipe, O_CLOEXEC) != 0 || pipe2(stderr_pipe, O_CLOEXEC) != 0) {
        close_fd_slot(&status_pipe[0]);
        close_fd_slot(&status_pipe[1]);
        close_fd_slot(&pcm_pipe[0]);
        close_fd_slot(&pcm_pipe[1]);
        close_fd_slot(&stderr_pipe[0]);
        close_fd_slot(&stderr_pipe[1]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Could not open status and audio pipes");
        return;
    }

    const fari_route_item *item = current_route_item(app);
    pid_t child = spawn_supervised_recent_child(reading_id, has_audio, status_pipe, pcm_pipe, stderr_pipe, item,
                                                max_cost_override_usd);
    close(status_pipe[1]);
    close(pcm_pipe[1]);
    close(stderr_pipe[1]);
    if (child < 0) {
        close(status_pipe[0]);
        close(pcm_pipe[0]);
        close(stderr_pipe[0]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError",
                      has_audio ? "Failed to start fari replay process" : "Failed to start fari script render process");
        return;
    }

    (void)fcntl(status_pipe[0], F_SETFL, O_NONBLOCK);
    (void)fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);
    app->standalone_status = false;
    app->job = (supervised_job){
        .pid = child,
        .status_fd = status_pipe[0],
        .pcm_fd = pcm_pipe[0],
        .stderr_fd = stderr_pipe[0],
        .capture_ack_fd = -1,
        .state = FARI_JOB_LOADING,
        .started_ms = mono_ms(),
    };
    app->last_job_kind = has_audio ? JOB_LAUNCH_REPLAY : JOB_LAUNCH_SCRIPT_RENDER;
    app->once = (one_reading){0};
    snprintf(app->last_job_reading_id, sizeof app->last_job_reading_id, "%s", reading_id);
    snprintf(app->job.stage, sizeof app->job.stage, "%s", has_audio ? "Replaying..." : "Starting...");
    if (has_audio) {
        snprintf(app->job.route_label, sizeof app->job.route_label, "%s",
                 (voice_hint != NULL && voice_hint[0] != '\0') ? voice_hint : "Replay");
    } else {
        snprintf(app->job.route_label, sizeof app->job.route_label, "%s",
                 (item != NULL && item->label[0] != '\0') ? item->label : app->catalog.default_route);
    }

    if (app->mode == FARI_MODE_PLAYBACK) {
        morph_pill_preferred(app);
    } else {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
    }
    app->needs_redraw = true;
}

static void submit_recent_by_id(player_app *app, const char *reading_id, bool has_audio, const char *voice_hint) {
    submit_recent_by_id_ex(app, reading_id, has_audio, voice_hint, 0.0);
}

static void submit_recent_reading(player_app *app, size_t idx) {
    if (idx >= app->recent.count) {
        return;
    }
    const fari_recent_reading *it = &app->recent.items[idx];
    if (it->id[0] == '\0') {
        return;
    }
    char id_copy[64];
    char voice_copy[64];
    bool has_audio = it->has_audio;
    snprintf(id_copy, sizeof id_copy, "%s", it->id);
    snprintf(voice_copy, sizeof voice_copy, "%s", it->voice);
    submit_recent_by_id(app, id_copy, has_audio, voice_copy);
}

/* Starting a capture may wait for the compositor, which an input callback must not do, so the main loop starts it. */
static void request_region(player_app *app, region_request rq, double max_cost_override_usd) {
    app->region_due = rq;
    app->region_due_cost = max_cost_override_usd;
    app->region_is_due = true;
}

/* Reads the region of the reading being shown again, the whole page this time. */
static void request_scroll_on(player_app *app) {
    if (!app->scroll.offered) {
        return;
    }
    region_request rq = {.kind = JOB_LAUNCH_REGION_SCROLL, .to_text = app->scroll.to_text};
    snprintf(rq.geometry, sizeof rq.geometry, "%s", app->scroll.geometry);
    if (rq.to_text) {
        snprintf(rq.continues, sizeof rq.continues, "%s", app->scroll.capture);
        request_region(app, rq, 0.0);
        return;
    }
    if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
        int quiet = 1; /* at once, while the short reading is still being stopped */
        app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &quiet);
    }
    snprintf(rq.replaces, sizeof rq.replaces, "%s", app->spoken.reading_id);
    request_region(app, rq, 0.0);
}

/* A new capture does what the setting says, or the other thing for once. */
static void request_capture(player_app *app, bool other) {
    bool read = strcmp(app->catalog.settings.region_then.value, "read") == 0;
    request_region(app, (region_request){.kind = JOB_LAUNCH_REGION_READ, .to_text = read == other}, 0.0);
}

static void retry_last_job_ex(player_app *app, double max_cost_override_usd) {
    if (job_is_region(app)) {
        restore_one_reading(app);
        request_region(app, app->region, max_cost_override_usd);
        return;
    }
    if ((app->last_job_kind == JOB_LAUNCH_REPLAY || app->last_job_kind == JOB_LAUNCH_SCRIPT_RENDER) &&
        app->last_job_reading_id[0] != '\0') {
        char id_copy[64];
        snprintf(id_copy, sizeof id_copy, "%s", app->last_job_reading_id);
        submit_recent_by_id_ex(app, id_copy, app->last_job_kind == JOB_LAUNCH_REPLAY, "", max_cost_override_usd);
        return;
    }
    restore_one_reading(app);
    submit_compose_speak_ex(app, max_cost_override_usd);
}

static void retry_last_job(player_app *app) {
    retry_last_job_ex(app, 0.0);
}

static void bypass_cost_and_retry(player_app *app) {
    if (!job_error_cost_bypassable(app)) {
        return;
    }
    double override_usd = fari_cost_bypass_ceiling(app->job.cost_refusal.required_ceiling_usd);
    if (override_usd > 0.0) {
        retry_last_job_ex(app, override_usd);
    }
}

static pid_t spawn_supervised_region_child(const region_request *rq, int status_pipe[2], int pcm_pipe[2], int stderr_pipe[2],
                                           int ack_pipe[2], const fari_route_item *item, const char *prep_val,
                                           const char *prep_model, double max_cost_override_usd, bool keep_nothing,
                                           const one_reading *once) {
    fari_args args = {0};
    fari_args_add(&args, fari_cli_bin());
    fari_args_add(&args, "region");
    fari_args_add(&args, (rq->kind == JOB_LAUNCH_REGION_SCROLL)   ? "scroll"
                         : (rq->kind == JOB_LAUNCH_REGION_SINGLE) ? "single"
                                                                  : "read");
    fari_args_option(&args, "--geometry", rq->geometry);
    fari_args_option(&args, "--replaces", rq->replaces);
    fari_args_option(&args, "--capture", rq->held);
    if (rq->to_text) {
        fari_args_add(&args, "--to-text");
    }
    fari_args_option(&args, "--surface", "overlay");
    args_option_fd(&args, "--status-fd", status_pipe[1]);
    args_option_fd(&args, "--capture-ack-fd", ack_pipe[0]);
    if (!rq->to_text) {
        args_option_fd(&args, "--pcm-fd", pcm_pipe[1]);
        fari_args_option(&args, "--prep", prep_val);
        if (strcmp(prep_val, "none") != 0) {
            fari_args_option(&args, "--prep-model", prep_model);
        }
        if (item != NULL) {
            fari_args_option(&args, item->is_setup ? "--setup" : "--route", item->id);
        }
        args_option_cost(&args, max_cost_override_usd);
        fari_args_option(&args, "--keep", keep_nothing ? "nothing" : NULL);
        args_one_reading(&args, once);
    }

    char *const *argv = fari_args_argv(&args);
    if (argv == NULL) {
        fari_args_free(&args);
        errno = ENOMEM;
        return -1;
    }
    pid_t child = fork();
    if (child != 0) {
        fari_args_free(&args);
        return child;
    }
    int devnull_in = open("/dev/null", O_RDONLY);
    if (devnull_in >= 0) {
        (void)dup2(devnull_in, STDIN_FILENO);
        if (devnull_in > 2) {
            close(devnull_in);
        }
    }
    int devnull_out = open("/dev/null", O_WRONLY);
    if (devnull_out >= 0) {
        (void)dup2(devnull_out, STDOUT_FILENO);
        if (devnull_out > 2) {
            close(devnull_out);
        }
    }
    (void)dup2(stderr_pipe[1], STDERR_FILENO);
    (void)fcntl(status_pipe[1], F_SETFD, 0);
    (void)fcntl(pcm_pipe[1], F_SETFD, 0);
    (void)fcntl(ack_pipe[0], F_SETFD, 0);
    close(status_pipe[0]);
    close(pcm_pipe[0]);
    close(stderr_pipe[0]);
    close(stderr_pipe[1]);
    close(ack_pipe[1]);
    execvp(argv[0], argv);
    const char *why = strerror(errno);
    (void)write(STDERR_FILENO, why, strlen(why));
    (void)write(STDERR_FILENO, "\n", 1U);
    _exit(127);
}

static void submit_region(player_app *app, region_request rq, double max_cost_override_usd) {
    bool scroll_mode = rq.kind == JOB_LAUNCH_REGION_SCROLL;
    bool known = rq.geometry[0] != '\0';
    bool was_shown = app->mapped || app->layer == NULL || app->capture_hidden_for_shot;
    if (!was_shown) {
        load_app_catalog(app);
    }
    app->region_from_hidden = !was_shown;
    stop_text_capture(app);
    forget_submitted(app);
    if (known) {
        /* The card already stands clear of this region. */
        scroll_offer_end(app);
    } else {
        leave_region(app);
    }
    persist_ui_state(app);
    stop_supervised_job(app);
    teardown_playback_pipeline(app);
    spoken_reset(&app->spoken);
    leave_reading_pace(app);
    fari_notice_clear(&app->notice);
    app->external_capture_pid = 0;
    app->region = rq;
    app->last_job_kind = rq.kind;

    int status_pipe[2] = {-1, -1};
    int pcm_pipe[2] = {-1, -1};
    int stderr_pipe[2] = {-1, -1};
    int ack_pipe[2] = {-1, -1};
    if (pipe2(status_pipe, O_CLOEXEC) != 0 || pipe2(pcm_pipe, O_CLOEXEC) != 0 ||
        pipe2(stderr_pipe, O_CLOEXEC) != 0 || pipe2(ack_pipe, O_CLOEXEC) != 0) {
        close_fd_slot(&status_pipe[0]);
        close_fd_slot(&status_pipe[1]);
        close_fd_slot(&pcm_pipe[0]);
        close_fd_slot(&pcm_pipe[1]);
        close_fd_slot(&stderr_pipe[0]);
        close_fd_slot(&stderr_pipe[1]);
        close_fd_slot(&ack_pipe[0]);
        close_fd_slot(&ack_pipe[1]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Could not open capture pipes");
        return;
    }

    const fari_route_item *item = current_route_item(app);
    const char *backend = active_prep_backend(app);
    const char *prep_val = (app->prep_enabled && backend != NULL) ? backend : "none";
    /* Going on with a region keeps the wishes that compose already gave up for it. */
    if (!known || !app->once.taken) {
        prepare_one_reading(app);
    }
    pid_t child = spawn_supervised_region_child(&rq, status_pipe, pcm_pipe, stderr_pipe, ack_pipe, item,
                                                prep_val, active_prep_model(app), max_cost_override_usd,
                                                app->keep_nothing, &app->once);
    close(status_pipe[1]);
    close(pcm_pipe[1]);
    close(stderr_pipe[1]);
    close(ack_pipe[0]);
    if (child < 0) {
        close(status_pipe[0]);
        close(pcm_pipe[0]);
        close(stderr_pipe[0]);
        close(ack_pipe[1]);
        morph_to_mode(app, FARI_MODE_PLAYBACK);
        set_job_error(app, FARI_JOB_FAILED, "OSError", "Failed to start fari region process");
        return;
    }

    (void)fcntl(status_pipe[0], F_SETFL, O_NONBLOCK);
    (void)fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);
    app->standalone_status = false;
    app->job = (supervised_job){
        .pid = child,
        .status_fd = status_pipe[0],
        .pcm_fd = pcm_pipe[0],
        .stderr_fd = stderr_pipe[0],
        .capture_ack_fd = ack_pipe[1],
        .state = FARI_JOB_LOADING,
        .started_ms = mono_ms(),
    };
    snprintf(app->job.stage, sizeof app->job.stage, "%s",
             rq.held[0] != '\0' ? "Reading text..."
             : known           ? "Starting scroll..."
                               : (scroll_mode ? "Select scroll region..." : "Select region..."));
    snprintf(app->job.route_label, sizeof app->job.route_label, "%s",
             scroll_mode ? "Scroll capture" : "Region capture");
    app->last_job_reading_id[0] = '\0';

    if (app->mode == FARI_MODE_PLAYBACK) {
        morph_pill_preferred(app);
        apply_surface_keyboard_mode(app);
    } else {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
    }
    if (!was_shown) {
        (void)show_overlay_surface(app, false);
    }
    app->needs_redraw = true;
}

/* --- Captures for the compose box --- */

static void capture_note(player_app *app, const char *text) {
    snprintf(app->capture.note, sizeof app->capture.note, "%.120s", text);
    app->capture.note_plain = false;
    app->capture.note_until_ms = mono_ms() + (uint64_t)CAPTURE_NOTE_MS;
    app->needs_redraw = true;
}

/* Ends a capture that brought no text and leaves everything as it was before it. */
static void text_capture_undone(player_app *app) {
    stop_text_capture(app);
    capture_come_back(app);
    app->scroll.float_due = false;
    if (!app->scroll.offered) {
        capture_go_home(app, true);
    }
    app->needs_redraw = true;
    if (app->mode != FARI_MODE_COMPOSE) {
        return;
    }
    fari_ui_mode was = app->capture.was_mode;
    bool player = was == FARI_MODE_PLAYBACK || was == FARI_MODE_NOWPLAYING;
    if (app->capture.was_hidden && app->opened_count == 0U) {
        dismiss_overlay(app);
    } else if (was == FARI_MODE_SETTINGS || (player && (app->has_audio || app->job.pid > 0))) {
        morph_to_mode(app, was);
    }
}

static void text_capture_failed(player_app *app, const char *error_class, const char *message) {
    bool lower = app->skin->metrics.lowercase;
    app->capture.was_hidden = false; /* the reason has to be seen */
    text_capture_undone(app);
    if (strcmp(error_class, "EmptyOCR") == 0) {
        capture_note(app, lower ? "no text found there" : "No text found there");
    } else {
        capture_note(app, (message[0] != '\0') ? message : (lower ? "could not read that" : "Could not read that"));
    }
}

/* The bytes of a file with a NUL after them, or NULL. */
static char *read_text_file(const char *path, size_t *out_len) {
    enum { MOST_BYTES = 4 * 1024 * 1024 };
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return NULL;
    }
    struct stat st = {0};
    char *buf = NULL;
    size_t len = 0U;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size <= (off_t)MOST_BYTES) {
        buf = malloc((size_t)st.st_size + 1U);
    }
    while (buf != NULL && len < (size_t)st.st_size) {
        ssize_t n = read(fd, buf + len, (size_t)st.st_size - len);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        len += (size_t)n;
    }
    close(fd);
    if (buf != NULL) {
        buf[len] = '\0';
    }
    *out_len = len;
    return buf;
}

/* Gives the box TEXT in one undo step, with the caret at CARET. */
static void compose_replace_text(player_app *app, const char *text, size_t len, size_t caret) {
    fari_geom g = app->morph.active ? app->morph.to : app->geom;
    fari_compose_layout L = compose_layout(app, (float)g.width, (float)g.height);
    float ds = surface_scale_f(app);
    float vw = L.text_inner.w * ds;
    float vh = L.text_inner.h * ds;
    ush_text_measure_umber_ctx mctx = {0};
    ush_text_area_ops ops = build_editor_ops(app, &mctx);
    const ush_text_area_ops *ops_ptr = (mctx.core != NULL) ? &ops : NULL;
    uint64_t now_ms = mono_ms();
    bool changed = false;
    app->recent_focus = -1;
    ush_text_view had = ush_text_area_text(app->editor);
    size_t kept = 0U;
    if (had.len > 0U && had.len < len && memcmp(had.data, text, had.len) == 0) {
        /* Adding at the end leaves nothing selected for an undo to bring back. */
        kept = had.len;
        (void)ush_text_area_handle_key(app->editor, (ush_key_event){.key = USH_KEY_END, .mods = USH_MOD_CTRL},
                                       &app->clip_ops, now_ms, vw, vh, ops_ptr, &changed);
    } else {
        ush_text_area_select_all(app->editor);
    }
    (void)ush_text_area_insert_utf8(app->editor, text + kept, len - kept, now_ms, vw, vh, ops_ptr, &changed);
    size_t at = ush_text_area_caret(app->editor);
    while (at > caret) {
        bool typed = false;
        (void)ush_text_area_handle_key(app->editor, (ush_key_event){.key = USH_KEY_LEFT}, &app->clip_ops, now_ms, vw,
                                       vh, ops_ptr, &typed);
        size_t next = ush_text_area_caret(app->editor);
        if (next >= at) {
            break;
        }
        at = next;
    }
    if (app->mode == FARI_MODE_COMPOSE) {
        focus_steer(app, false);
        compose_fit_height(app, !app->offscreen.enabled);
        /* In the card as it is going to be, which may be taller. */
        g = app->morph.active ? app->morph.to : app->geom;
        L = compose_layout(app, (float)g.width, (float)g.height);
        vw = L.text_inner.w * ds;
        vh = L.text_inner.h * ds;
        ush_text_area_ensure_caret_visible(app->editor, vw, vh, ops_ptr);
    }
    app->needs_redraw = true;
}

static void text_capture_recognized(player_app *app, const fari_status_event *ev) {
    size_t len = 0U;
    char *text = read_text_file(ev->text_path, &len);
    ush_text_view box = {0};
    if (app->editor != NULL) {
        box = ush_text_area_text(app->editor);
    }
    if (app->submitted != NULL && app->job.pid > 0 && app->job.state == FARI_JOB_LOADING) {
        fari_capture_box_heard(&app->box, app->submitted, strlen(app->submitted));
    }
    bool replace = strcmp(app->catalog.settings.region_next.value, "replace") == 0;
    fari_box_text now = {0};
    bool taken = text != NULL && app->editor != NULL &&
                 fari_capture_box_take(&app->box, (box.data != NULL) ? box.data : "", box.len, ev->capture,
                                       ev->picture_path, text, len, app->capture.asked.continues, replace, &now);
    free(text);
    if (!taken) {
        text_capture_failed(app, "EmptyOCR", "");
        return;
    }
    snprintf(app->scroll.capture, sizeof app->scroll.capture, "%s", ev->capture);
    compose_replace_text(app, now.text, now.len, now.caret);
    free(now.text);
    if (ev->warning[0] != '\0') {
        char note[sizeof app->capture.note];
        fari_first_sentence(ev->warning, note, sizeof note);
        capture_note(app, note);
    } else if (now.below) {
        capture_note(app, app->skin->metrics.lowercase ? "added below" : "Added below");
        app->capture.note_plain = true;
    }
    app->capture.step = CAPTURE_NONE;
    app->capture.job.got_terminal_event = true;
}

static void handle_text_capture_event(player_app *app, const fari_status_event *ev) {
    text_capture *tc = &app->capture;
    bool scroll = strcmp(ev->capture_mode, "scroll") == 0;
    switch (ev->kind) {
    case FARI_STATUS_SELECTING:
        tc->step = CAPTURE_SELECTING;
        break;
    case FARI_STATUS_CAPTURE_REGION:
        scroll_offer_end(app);
        ack_capture_region(&tc->job, capture_make_way(app, ev));
        app->scroll.to_text = true;
        tc->step = scroll ? CAPTURE_STARTING : CAPTURE_READING;
        break;
    case FARI_STATUS_CAPTURING:
        if (scroll) {
            card_show_on_arrival(app);
            tc->step = CAPTURE_SCROLLING;
        } else {
            capture_settled(app);
        }
        break;
    case FARI_STATUS_OCR:
        capture_settled(app);
        tc->step = CAPTURE_READING;
        break;
    case FARI_STATUS_RECOGNIZED:
        capture_settled(app);
        text_capture_recognized(app, ev);
        if (!app->scroll.offered) {
            capture_go_home(app, true);
        }
        break;
    case FARI_STATUS_CANCELLED:
        text_capture_undone(app);
        break;
    case FARI_STATUS_REFUSED:
    case FARI_STATUS_FAILED:
        text_capture_failed(app, ev->error_class, ev->message);
        break;
    case FARI_STATUS_NOTICE:
        if (ev->message[0] != '\0') {
            capture_note(app, ev->message);
        }
        break;
    case FARI_STATUS_ACCEPTED:
    case FARI_STATUS_PREPPING:
    case FARI_STATUS_SYNTHESIZING:
    case FARI_STATUS_FIRST_AUDIO:
    case FARI_STATUS_PLAYING:
    case FARI_STATUS_COMPLETE:
    case FARI_STATUS_TEXT:
    case FARI_STATUS_UNKNOWN:
        break;
    }
    app->needs_redraw = true;
}

static void poll_text_capture(player_app *app) {
    supervised_job *job = &app->capture.job;
    drain_job_status(app, job, handle_text_capture_event);
    drain_job_stderr(job);
    int wstatus = 0;
    if (job->pid <= 0 || waitpid(job->pid, &wstatus, WNOHANG) != job->pid) {
        return;
    }
    job->pid = -1;
    drain_job_status(app, job, handle_text_capture_event);
    drain_job_stderr(job);
    stop_job(job);
    if (app->capture.step == CAPTURE_NONE) {
        return;
    }
    if ((WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 130) ||
        (WIFSIGNALED(wstatus) && (WTERMSIG(wstatus) == SIGTERM || WTERMSIG(wstatus) == SIGINT))) {
        text_capture_undone(app);
        return;
    }
    char why[128] = "";
    extract_last_stderr_line(job->stderr_buf, why, sizeof why);
    text_capture_failed(app, "Error", why);
}

/* Captures REQUEST for the box. Nothing that is being made or heard is touched. */
static void submit_text_capture(player_app *app, region_request rq) {
    text_capture *tc = &app->capture;
    if (tc->step == CAPTURE_NONE) {
        tc->was_hidden = app->layer != NULL && !app->mapped;
        tc->was_mode = app->mode;
    }
    stop_text_capture(app);
    capture_come_back(app);
    tc->note_until_ms = 0U;
    if (rq.geometry[0] != '\0') {
        scroll_offer_end(app); /* the card already stands clear of this region */
    } else if (rq.held[0] != '\0') {
        scroll_offer_end(app); /* it has no region to scroll */
    } else {
        scroll_float_close(app, true);
    }
    if (app->external_capture_pid > 0) {
        app->external_capture_pid = 0;
        app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
        app->job.stage[0] = '\0';
    }

    int status_pipe[2] = {-1, -1};
    int no_pcm[2] = {-1, -1};
    int stderr_pipe[2] = {-1, -1};
    int ack_pipe[2] = {-1, -1};
    pid_t child = -1;
    if (pipe2(status_pipe, O_CLOEXEC) == 0 && pipe2(stderr_pipe, O_CLOEXEC) == 0 && pipe2(ack_pipe, O_CLOEXEC) == 0) {
        child = spawn_supervised_region_child(&rq, status_pipe, no_pcm, stderr_pipe, ack_pipe, NULL, "none", NULL, 0.0,
                                              false, &app->once);
    }
    close_fd_slot(&status_pipe[1]);
    close_fd_slot(&stderr_pipe[1]);
    close_fd_slot(&ack_pipe[0]);
    tc->asked = rq;
    if (child < 0) {
        close_fd_slot(&status_pipe[0]);
        close_fd_slot(&stderr_pipe[0]);
        close_fd_slot(&ack_pipe[1]);
        text_capture_failed(app, "OSError", "");
    } else {
        (void)fcntl(status_pipe[0], F_SETFL, O_NONBLOCK);
        (void)fcntl(stderr_pipe[0], F_SETFL, O_NONBLOCK);
        tc->job = (supervised_job){
            .pid = child,
            .status_fd = status_pipe[0],
            .pcm_fd = -1,
            .stderr_fd = stderr_pipe[0],
            .capture_ack_fd = ack_pipe[1],
        };
        tc->step = (rq.held[0] != '\0')       ? CAPTURE_READING
                   : (rq.geometry[0] != '\0') ? CAPTURE_STARTING
                                              : CAPTURE_SELECTING;
    }
    if (app->layer != NULL && !app->mapped) {
        app->mode = FARI_MODE_COMPOSE;
        app->has_prev_mode = false;
        (void)show_overlay_surface(app, true);
    } else {
        picker_force_close(app);
        if (app->mode != FARI_MODE_COMPOSE) {
            morph_to_mode(app, FARI_MODE_COMPOSE);
        }
    }
    app->needs_redraw = true;
}

/* A press on the Region button while its capture runs. */
static void press_running_capture(player_app *app) {
    if (app->capture.step == CAPTURE_SCROLLING) {
        finish_active_capture(app);
    } else {
        text_capture_undone(app);
    }
}

static void start_due_region(player_app *app) {
    if (!app->region_is_due) {
        return;
    }
    app->region_is_due = false;
    if (app->region_due.to_text) {
        submit_text_capture(app, app->region_due);
    } else {
        submit_region(app, app->region_due, app->region_due_cost);
    }
}

static bool region_job_pending(const player_app *app) {
    return job_is_region(app) && app->job.pid > 0 &&
           (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_CAPTURING);
}

/* True while a picture that was handed over would take the place of another capture. */
static bool capture_is_busy(const player_app *app) {
    return app->region_is_due || app->capture.step != CAPTURE_NONE || app->external_capture_pid > 0 ||
           region_job_pending(app);
}

/* Reads the pictures that other programs handed over, one after the other and as the setting says. */
static void start_opened_picture(player_app *app) {
    if (app->opened_count == 0U || capture_is_busy(app)) {
        return;
    }
    if (app->layer != NULL && !app->mapped) {
        load_app_catalog(app); /* the setting may have changed while the card was away */
    }
    bool read = strcmp(app->catalog.settings.region_then.value, "read") == 0;
    if (read && app->opened_waits && app->has_audio && !playback_at_end(app)) {
        return; /* two pictures that came together are both heard */
    }
    region_request rq = {.kind = JOB_LAUNCH_REGION_READ, .to_text = !read};
    snprintf(rq.held, sizeof rq.held, "%s", app->opened[0]);
    app->opened_count -= 1U;
    memmove(&app->opened[0], &app->opened[1], app->opened_count * sizeof app->opened[0]);
    app->opened_waits = app->opened_count > 0U;
    if (read) {
        submit_region(app, rq, 0.0);
    } else {
        submit_text_capture(app, rq);
    }
}

/* Takes the held picture ID, and returns what is wrong when it cannot. */
static const char *open_picture(player_app *app, const char *id) {
    size_t len = strlen(id);
    if (len == 0U || len >= sizeof app->opened[0] ||
        strspn(id, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != len) {
        return "that is no capture";
    }
    if (app->opened_count == (size_t)FARI_OPENED_PICTURES) {
        return "too many pictures are waiting";
    }
    app->opened_waits = app->opened_waits || capture_is_busy(app);
    snprintf(app->opened[app->opened_count++], sizeof app->opened[0], "%s", id);
    start_opened_picture(app);
    return NULL;
}

/* Finds the picture that goes with the text in the box, whenever either changed. */
static void find_box_picture(player_app *app) {
    if (app->editor == NULL || (app->box.count == 0U && app->box_picture[0] == '\0')) {
        return;
    }
    ush_text_view tv = ush_text_area_text(app->editor);
    uint64_t seen = 14695981039346656037ULL;
    for (size_t i = 0U; i < tv.len; ++i) {
        seen = (seen ^ (unsigned char)tv.data[i]) * 1099511628211ULL;
    }
    const char *last = (app->box.count > 0U) ? app->box.items[app->box.count - 1U].id : "";
    for (const char *c = last; *c != '\0'; ++c) {
        seen = (seen ^ (unsigned char)*c) * 1099511628211ULL;
    }
    if (seen == app->box_seen) {
        return;
    }
    app->box_seen = seen;
    const fari_box_capture *held[FARI_BOX_CAPTURES];
    size_t count = (tv.data != NULL) ? fari_capture_box_held(&app->box, tv.data, tv.len, held) : 0U;
    const char *found = newest_picture(held, count);
    if (strcmp(found, app->box_picture) != 0) {
        snprintf(app->box_picture, sizeof app->box_picture, "%s", found);
        app->needs_redraw = true;
    }
}

/* Looks up the picture kept with the reading ID, which the archive may only write while it is being read. */
static void find_reading_picture(const char *id, char *out, size_t cap) {
    char dir[384];
    const char *root = getenv("FARI_ROOT");
    const char *data = getenv("XDG_DATA_HOME");
    const char *home = getenv("HOME");
    int n = -1;
    if (root != NULL && root[0] != '\0') {
        n = snprintf(dir, sizeof dir, "%s/readings/%s/attachments", root, id);
    } else if (data != NULL && data[0] == '/') {
        n = snprintf(dir, sizeof dir, "%s/fari/library/readings/%s/attachments", data, id);
    } else if (home != NULL) {
        n = snprintf(dir, sizeof dir, "%s/.local/share/fari/library/readings/%s/attachments", home, id);
    }
    out[0] = '\0';
    char record[416];
    size_t len = 0U;
    if (n < 0 || (size_t)n >= sizeof dir || strchr(id, '/') != NULL) {
        return;
    }
    snprintf(record, sizeof record, "%s/capture.json", dir);
    char *json = read_text_file(record, &len);
    if (json != NULL && (!fari_capture_record_picture(json, dir, out, cap) || access(out, R_OK) != 0)) {
        out[0] = '\0';
    }
    free(json);
}

/* Keeps the picture of the reading being shown known. The library copy outlives the one a capture leaves in memory. */
static void poll_reading_picture(player_app *app) {
    enum { LOOK_AGAIN_MS = 1000 };
    spoken_text *sp = &app->spoken;
    uint64_t now = mono_ms();
    if (app->mode != FARI_MODE_NOWPLAYING || sp->reading_id[0] == '\0' || sp->picture_kept ||
        (sp->picture_look_ms != 0U && now < sp->picture_look_ms + (uint64_t)LOOK_AGAIN_MS)) {
        return;
    }
    sp->picture_look_ms = now;
    char found[FARI_CAPTURE_PATH_BYTES] = "";
    find_reading_picture(sp->reading_id, found, sizeof found);
    if (found[0] != '\0') {
        snprintf(sp->picture, sizeof sp->picture, "%s", found);
        sp->picture_kept = true;
        app->needs_redraw = true;
    }
}

static void show_picture(player_app *app) {
    const char *path = (app->mode == FARI_MODE_COMPOSE) ? app->box_picture : app->spoken.picture;
    if (path[0] == '\0') {
        return;
    }
    if (access(path, R_OK) != 0) {
        bool lower = app->skin->metrics.lowercase;
        const char *gone = lower ? "that picture is gone" : "That picture is gone";
        if (app->mode == FARI_MODE_COMPOSE) {
            capture_note(app, gone);
        } else {
            fari_notice_set_forms(&app->notice, gone, gone, mono_ms());
            app->needs_redraw = true;
        }
        return;
    }
    char program[] = "xdg-open";
    char target[FARI_CAPTURE_PATH_BYTES];
    snprintf(target, sizeof target, "%s", path);
    char *const argv[] = {program, target, NULL};
    (void)spawn_detached(argv, -1);
}

static void submit_region_kind(player_app *app, job_launch_kind kind) {
    submit_region(app, (region_request){.kind = kind}, 0.0);
}

/* --- IPC server (8 playback verbs + open/customize mode morph) --- */

static int json_hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static void json_put_utf8(char *out, size_t cap, size_t *io_len, unsigned cp) {
    if (cp < 0x80U) {
        if (*io_len + 1U < cap) {
            out[(*io_len)++] = (char)(cp < 0x20U ? ' ' : (char)cp);
        }
    } else if (cp < 0x800U) {
        if (*io_len + 2U < cap) {
            out[(*io_len)++] = (char)(0xC0U | (cp >> 6U));
            out[(*io_len)++] = (char)(0x80U | (cp & 0x3FU));
        }
    } else if (cp < 0x10000U) {
        if (*io_len + 3U < cap) {
            out[(*io_len)++] = (char)(0xE0U | (cp >> 12U));
            out[(*io_len)++] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
            out[(*io_len)++] = (char)(0x80U | (cp & 0x3FU));
        }
    } else {
        if (*io_len + 4U < cap) {
            out[(*io_len)++] = (char)(0xF0U | (cp >> 18U));
            out[(*io_len)++] = (char)(0x80U | ((cp >> 12U) & 0x3FU));
            out[(*io_len)++] = (char)(0x80U | ((cp >> 6U) & 0x3FU));
            out[(*io_len)++] = (char)(0x80U | (cp & 0x3FU));
        }
    }
}

static bool extract_json_string(const char *json, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return false;
    }
    p = strchr(p + strlen(pat), ':');
    if (p == NULL) {
        return false;
    }
    p += 1;
    while (*p == ' ' || *p == '\t') {
        p += 1;
    }
    if (*p == '"') {
        p += 1;
        size_t i = 0;
        while (*p != '\0' && *p != '"' && i + 1U < cap) {
            if (*p == '\\' && p[1] != '\0') {
                ++p;
                if (*p == 'u') {
                    ++p;
                    unsigned cp = 0U;
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        int hv = json_hex_nibble(*p);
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
                        unsigned lo = 0U;
                        bool lo_ok = true;
                        for (int k = 0; k < 4; ++k) {
                            int hv = json_hex_nibble(p[2 + k]);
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
                        cp = 0xFFFDU;
                    }
                    json_put_utf8(out, cap, &i, cp);
                    continue;
                }
                if (*p == 'n') {
                    out[i++] = '\n';
                } else if (*p == 't') {
                    out[i++] = '\t';
                } else if (*p == 'r') {
                    out[i++] = '\r';
                } else {
                    out[i++] = *p;
                }
                ++p;
                continue;
            }
            out[i++] = *p++;
        }
        out[i] = '\0';
        return true;
    }
    size_t i = 0;
    while (*p != '\0' && *p != ',' && *p != '}' && *p != ' ' && *p != '\r' && *p != '\n' && i + 1U < cap) {
        out[i++] = *p++;
    }
    out[i] = '\0';
    return i > 0U;
}

static void escape_json_str(const char *src, char *dst, size_t cap) {
    if (cap == 0U) {
        return;
    }
    size_t j = 0U;
    for (size_t i = 0U; src != NULL && src[i] != '\0' && j + 2U < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c == '\n' || c == '\r' || c == '\t') {
            dst[j++] = ' ';
        } else if (c >= 0x20U) {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

static void handle_job_back_to_compose(player_app *app) {
    if (!app->has_audio) {
        scroll_offer_end(app);
    }
    stop_supervised_job(app);
    return_unheard_reading(app);
    app->external_capture_pid = 0;
    if (!app->has_audio) {
        fari_notice_clear(&app->notice);
    }
    app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
    app->job.error_class[0] = '\0';
    app->job.error_msg[0] = '\0';
    app->job.cost_refusal = (fari_cost_refusal_info){0};
    capture_back_to_compose(app);
}

static void recent_list_changed(player_app *app) {
    if (app->recent_focus >= (int32_t)app->recent.count) {
        app->recent_focus = -1;
    }
    if (app->mode == FARI_MODE_COMPOSE) {
        compose_fit_height(app, !app->offscreen.enabled);
    }
    app->needs_redraw = true;
}

static void recent_remove_row(player_app *app, size_t row) {
    fari_recent_list *list = &app->recent;
    list->count -= 1U;
    memmove(&list->items[row], &list->items[row + 1U], (list->count - row) * sizeof list->items[0]);
    recent_list_changed(app);
}

static void delete_recent_reading(player_app *app, size_t row) {
    /* Rows close up under the pointer, so the second press of a double click must not take the next one. */
    enum { REPEAT_GUARD_MS = 400 };
    uint64_t now = mono_ms();
    if (row >= app->recent.count || (app->last_delete_ms != 0U && now - app->last_delete_ms < REPEAT_GUARD_MS)) {
        return;
    }
    const fari_recent_reading item = app->recent.items[row];
    if (strcmp(item.id, app->spoken.reading_id) == 0) {
        stop_supervised_job(app); /* a reading still being made cannot be deleted */
        app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
        app->spoken.reading_id[0] = '\0';
    }
    if (fari_forget_delete(&app->forget, &item, (int32_t)row, now)) {
        app->last_delete_ms = now;
        recent_remove_row(app, row);
    }
}

static void undo_delete(player_app *app) {
    fari_recent_reading item;
    int32_t row = -1;
    if (!fari_forget_undo(&app->forget, &item, &row)) {
        return;
    }
    fari_recent_list *list = &app->recent;
    if (row >= 0) {
        size_t at = ((size_t)row < list->count) ? (size_t)row : list->count;
        size_t last = (size_t)FARI_MAX_RECENT_READINGS - 1U;
        if (list->count <= last) {
            list->count += 1U;
        }
        if (at <= last) {
            memmove(&list->items[at + 1U], &list->items[at], (list->count - 1U - at) * sizeof list->items[0]);
            list->items[at] = item;
        }
    }
    recent_list_changed(app);
}

/* Stops the reading being heard, deletes it, and returns to Compose with the offer to undo. */
static void forget_current_reading(player_app *app) {
    if (!forget_available(app)) {
        return;
    }
    fari_recent_reading item = {0};
    snprintf(item.id, sizeof item.id, "%s", app->spoken.reading_id);
    player_title(app, item.title, sizeof item.title);
    int32_t row = -1;
    for (size_t i = 0U; i < app->recent.count; ++i) {
        if (strcmp(app->recent.items[i].id, item.id) == 0) {
            item = app->recent.items[i];
            row = (int32_t)i;
        }
    }
    stop_supervised_job(app);
    teardown_playback_pipeline(app);
    spoken_reset(&app->spoken);
    leave_reading_pace(app);
    if (fari_forget_delete(&app->forget, &item, row, mono_ms()) && row >= 0) {
        recent_remove_row(app, (size_t)row);
    }
    handle_job_back_to_compose(app);
}

static void set_keep_nothing(player_app *app, bool on) {
    if (app->keep_nothing == on) {
        return;
    }
    app->keep_nothing = on;
    persist_ui_state(app);
    app->needs_redraw = true;
}

static void poll_forget(player_app *app) {
    unsigned news = fari_forget_poll(&app->forget, fari_cli_bin(), mono_ms());
    if ((news & (unsigned)FARI_FORGET_SETTLED) != 0U) {
        start_recent_fetch(app);
    }
    if (news != (unsigned)FARI_FORGET_QUIET) {
        app->needs_redraw = true;
    }
}

static void begin_wake_trace(player_app *app) {
    if (app->trace.log_path == NULL) {
        return;
    }
    app->trace.pending = true;
    app->trace.is_wake = true;
    app->trace.start_ns = mono_ns();
    app->trace.catalog_ns = 0U;
    app->trace.vulkan_ns = 0U;
    app->trace.fonts_ns = 0U;
    app->trace.portal_ns = 0U;
    app->trace.surface_ns = 0U;
}

static void handle_open_or_customize_ipc(player_app *app, const char *req, fari_ui_mode target_mode) {
    if (app->card_blank_until_ms != 0U) {
        /* The card must stay out of the picture, and it comes back by itself. */
        return;
    }
    char opt_route[96] = "";
    char opt_setup[96] = "";
    char opt_prep[32] = "";
    char opt_theme[32] = "";
    char opt_output[64] = "";
    char opt_cat[512] = "";
    bool has_route = extract_json_string(req, "route", opt_route, sizeof opt_route) && opt_route[0] != '\0';
    bool has_setup = extract_json_string(req, "setup", opt_setup, sizeof opt_setup) && opt_setup[0] != '\0';
    bool has_prep = extract_json_string(req, "prep", opt_prep, sizeof opt_prep) && opt_prep[0] != '\0';
    bool has_theme = extract_json_string(req, "theme", opt_theme, sizeof opt_theme) && opt_theme[0] != '\0';
    bool has_output = extract_json_string(req, "output", opt_output, sizeof opt_output) && opt_output[0] != '\0';
    bool has_cat = extract_json_string(req, "catalog_json", opt_cat, sizeof opt_cat) && opt_cat[0] != '\0';

    begin_wake_trace(app);
    if (has_cat) {
        snprintf(app->catalog_json_path, sizeof app->catalog_json_path, "%s", opt_cat);
    }
    if (has_output) {
        snprintf(app->requested_output, sizeof app->requested_output, "%s", opt_output);
    }
    if (has_prep) {
        snprintf(app->initial_prep, sizeof app->initial_prep, "%s", opt_prep);
        app->explicit_prep = true;
    }

    if (target_mode == FARI_MODE_COMPOSE && app->job.pid <= 0 && !app->has_audio) {
        pid_t ext = detect_external_scroll_session(app);
        if (ext > 0) {
            app->external_capture_pid = ext;
            app->job.state = FARI_JOB_CAPTURING;
            app->job.started_ms = mono_ms();
            app->last_external_poll_ms = mono_ms();
            snprintf(app->job.stage, sizeof app->job.stage, "Capturing scroll");
            snprintf(app->job.route_label, sizeof app->job.route_label, "Scroll capture");
            target_mode = FARI_MODE_PLAYBACK;
        }
    }

    bool was_mapped = app->mapped;
    if (!was_mapped && app->layer != NULL) {
        app->mode = target_mode;
        app->has_prev_mode = false;
        if (!show_overlay_surface(app, true)) {
            app->quit = true;
            return;
        }
    } else if (has_cat) {
        load_app_catalog(app);
    }

    if (has_route || has_setup) {
        app->selected_idx = fari_catalog_find_selection(&app->catalog, has_route ? opt_route : "",
                                                        has_setup ? opt_setup : "");
    }
    if (has_prep) {
        app->prep_enabled = (strcmp(opt_prep, "none") != 0);
        if (app->prep_enabled) {
            snprintf(app->catalog.prep_on_backend, sizeof app->catalog.prep_on_backend, "%s", opt_prep);
            snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "%s", opt_prep);
        } else {
            snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "none");
        }
    }
    if (has_theme) {
        fari_theme_mode tm = FARI_THEME_SYSTEM;
        if (player_theme_mode_from_name(opt_theme, &tm)) {
            (void)player_appearance_set_theme_mode(&app->theme, tm);
        }
    }
    if (target_mode == FARI_MODE_COMPOSE &&
        (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED)) {
        app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
    }

    if (was_mapped || app->layer == NULL) {
        morph_to_mode(app, target_mode);
    } else if (target_mode == FARI_MODE_COMPOSE) {
        app->recent_focus = -1;
        app->need_daemon_warm = true;
        start_recent_fetch(app);
    }
    app->needs_redraw = true;
}

static void spoken_lit_range(player_app *app, size_t *out_a, size_t *out_b);
static bool offscreen_render_and_save(player_app *app, const char *path, bool settle, int *out_w, int *out_h,
                                      char *err, size_t err_cap);

static void offscreen_send_key(player_app *app, const char *spec);
static void offscreen_point(player_app *app, const char *spec, bool press);
static void offscreen_scroll_float(player_app *app, const char *what);

static void handle_ipc_client(player_app *app, int fd) {
    char req[4096] = "";
    ssize_t n = read(fd, req, sizeof req - 1U);
    if (n <= 0) {
        return;
    }
    req[n] = '\0';
    char verb[32] = "";
    char arg[512] = "";
    if (!extract_json_string(req, "verb", verb, sizeof verb)) {
        const char *err = "{\"ok\": false, \"error\": \"missing verb\"}\n";
        (void)write(fd, err, strlen(err));
        return;
    }
    bool has_arg = extract_json_string(req, "arg", arg, sizeof arg);

    drain_job_status(app, &app->job, handle_job_status_event);
    refresh_mpv_state(app);
    if (strcmp(verb, "open_picture") == 0) {
        const char *wrong = open_picture(app, has_arg ? arg : "");
        char said[160];
        int len = (wrong == NULL) ? snprintf(said, sizeof said, "{\"ok\": true, \"capture\": \"%s\"}\n", arg)
                                  : snprintf(said, sizeof said, "{\"ok\": false, \"error\": \"%s\"}\n", wrong);
        (void)write(fd, said, (size_t)len);
        return;
    }
    if (strcmp(verb, "pause") == 0) {
        if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
            int f = 1;
            app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &f);
        }
        app->paused = true;
        app->needs_redraw = true;
    } else if (strcmp(verb, "resume") == 0) {
        if (playback_at_end(app)) {
            apply_replay(app);
        } else {
            stop_voice_preview(app);
            if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
                int f = 0;
                app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &f);
            }
            app->paused = false;
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "toggle") == 0) {
        apply_toggle_pause(app);
    } else if (strcmp(verb, "expand") == 0) {
        if (app->mode == FARI_MODE_PLAYBACK && app->job.state != FARI_JOB_REFUSED &&
            app->job.state != FARI_JOB_FAILED) {
            morph_to_mode(app, FARI_MODE_NOWPLAYING);
        }
    } else if (strcmp(verb, "collapse") == 0) {
        if (app->mode == FARI_MODE_NOWPLAYING) {
            morph_to_mode(app, FARI_MODE_PLAYBACK);
        }
    } else if (strcmp(verb, "speed") == 0 && has_arg) {
        apply_speed(app, strtod(arg, NULL), true);
    } else if (strcmp(verb, "seek") == 0 && has_arg) {
        double val = strtod(arg, NULL);
        if (arg[0] == '+' || arg[0] == '-') {
            apply_seek_rel(app, val);
        } else {
            apply_seek_abs(app, val);
        }
    } else if (strcmp(verb, "seek_step") == 0 && has_arg) {
        long steps = strtol(arg, NULL, 10);
        if (steps != 0L) {
            apply_seek_sentence_step(app, (int)steps);
        }
    } else if (strcmp(verb, "replay") == 0) {
        apply_replay(app);
    } else if (strcmp(verb, "stop_playback") == 0) {
        stop_supervised_job(app);
        teardown_playback_pipeline(app);
        fari_notice_clear(&app->notice);
        app->standalone_status = false;
    app->job.state = FARI_JOB_IDLE;
        if (app->resident_mode && app->mapped &&
            (app->mode == FARI_MODE_PLAYBACK || app->mode == FARI_MODE_NOWPLAYING)) {
            hide_overlay_surface(app);
        } else {
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "hide") == 0) {
        dismiss_overlay(app);
    } else if (strcmp(verb, "stop") == 0) {
        stop_supervised_job(app);
        app->quit = true;
    } else if (strcmp(verb, "speak") == 0) {
        char speak_text[2048] = "";
        if (extract_json_string(req, "text", speak_text, sizeof speak_text) && speak_text[0] != '\0' &&
            app->editor != NULL) {
            (void)ush_text_area_set_text(app->editor, speak_text, strlen(speak_text));
        }
        submit_compose_speak(app);
    } else if (strcmp(verb, "retry") == 0) {
        retry_last_job(app);
    } else if (strcmp(verb, "bypass_cost") == 0) {
        bypass_cost_and_retry(app);
    } else if (strcmp(verb, "settings_back") == 0) {
        if (app->mode == FARI_MODE_SETTINGS) {
            if (app->settings_sub != FARI_SETTINGS_SUB_NONE) {
                settings_go_back_drill(app);
            } else if (app->has_prev_mode) {
                morph_to_mode(app, app->prev_mode);
            } else {
                morph_to_mode(app, app->has_audio ? FARI_MODE_PLAYBACK : FARI_MODE_COMPOSE);
            }
        }
    } else if (strcmp(verb, "back") == 0) {
        handle_job_back_to_compose(app);
    } else if (strcmp(verb, "finish_capture") == 0) {
        finish_active_capture(app);
    } else if (strcmp(verb, "capture") == 0) {
        if (app->capture.step == CAPTURE_SCROLLING ||
            (app->job.pid > 0 && app->job.state == FARI_JOB_CAPTURING)) {
            finish_active_capture(app);
        } else {
            if (app->layer != NULL && !app->mapped) {
                load_app_catalog(app); /* the setting may have changed while the card was away */
            }
            request_capture(app, has_arg && strcmp(arg, "other") == 0);
            start_due_region(app);
        }
    } else if (strcmp(verb, "capture_single") == 0) {
        submit_region_kind(app, JOB_LAUNCH_REGION_SINGLE);
    } else if (strcmp(verb, "capture_scroll") == 0) {
        submit_region_kind(app, JOB_LAUNCH_REGION_SCROLL);
    } else if (strcmp(verb, "open") == 0) {
        handle_open_or_customize_ipc(app, req, FARI_MODE_COMPOSE);
    } else if (strcmp(verb, "customize") == 0) {
        settings_switch_tab(app, FARI_SETTINGS_TAB_APPEARANCE);
        handle_open_or_customize_ipc(app, req, FARI_MODE_SETTINGS);
    } else if (strcmp(verb, "settings") == 0) {
        fari_settings_tab tab = app->settings_tab;
        if (has_arg && arg[0] != '\0') {
            (void)fari_settings_tab_from_name(arg, &tab);
        } else if (app->mode != FARI_MODE_SETTINGS) {
            tab = FARI_SETTINGS_TAB_APPEARANCE;
        }
        settings_switch_tab(app, tab);
        handle_open_or_customize_ipc(app, req, FARI_MODE_SETTINGS);
    } else if (strcmp(verb, "settings_tab") == 0 && has_arg) {
        fari_settings_tab tab = FARI_SETTINGS_TAB_APPEARANCE;
        if (fari_settings_tab_from_name(arg, &tab)) {
            if (app->mode != FARI_MODE_SETTINGS) {
                morph_to_mode(app, FARI_MODE_SETTINGS);
            }
            settings_switch_tab(app, tab);
        }
    } else if (strcmp(verb, "settings_set") == 0 && has_arg) {
        char val[256] = "";
        if (extract_json_string(req, "value", val, sizeof val)) {
            settings_do_set(app, arg, val);
        }
    } else if (strcmp(verb, "settings_unset") == 0 && has_arg) {
        settings_do_unset(app, arg);
    } else if (strcmp(verb, "settings_open_entry") == 0) {
        if (has_arg && arg[0] != '\0') {
            if (app->mode != FARI_MODE_SETTINGS) {
                morph_to_mode(app, FARI_MODE_SETTINGS);
            }
            settings_open_entry_detail(app, arg);
        } else {
            settings_open_entry_detail(app, "");
        }
    } else if (strcmp(verb, "settings_open_add_model") == 0) {
        if (app->mode != FARI_MODE_SETTINGS) {
            morph_to_mode(app, FARI_MODE_SETTINGS);
        }
        settings_open_add_model(app);
        if (has_arg && arg[0] != '\0') {
            int32_t bi = fari_prep_find(&app->catalog, arg);
            if (bi >= 0) {
                app->settings_add_backend = bi;
                app->settings_add_suggestion = 0;
            }
        }
        app->needs_redraw = true;
    } else if (strcmp(verb, "settings_open_key") == 0 && has_arg) {
        if (app->mode != FARI_MODE_SETTINGS) {
            morph_to_mode(app, FARI_MODE_SETTINGS);
        }
        settings_open_key_detail_by_provider(app, arg);
    } else if (strcmp(verb, "settings_key_store_tab") == 0 && has_arg) {
        if (strcmp(arg, "rbw") == 0 || strcmp(arg, "bitwarden") == 0) {
            app->settings_key_store_tab = FARI_KEY_STORE_RBW;
        } else {
            app->settings_key_store_tab = FARI_KEY_STORE_PASS;
        }
        app->settings_key_store_scroll = 0.0f;
        app->needs_redraw = true;
    } else if (strcmp(verb, "settings_pin") == 0 && has_arg) {
        char tag[128] = "";
        if (!extract_json_string(req, "tag", tag, sizeof tag)) {
            (void)extract_json_string(req, "value", tag, sizeof tag);
        }
        settings_do_pin(app, arg, tag);
    } else if (strcmp(verb, "settings_unpin") == 0 && has_arg) {
        settings_do_pin(app, arg, "");
    } else if (strcmp(verb, "settings_cast") == 0) {
        if (app->mode != FARI_MODE_SETTINGS) {
            morph_to_mode(app, FARI_MODE_SETTINGS);
        }
        settings_open_cast(app, has_arg ? arg : "");
    } else if (strcmp(verb, "settings_cast_family") == 0 && has_arg) {
        if (app->mode != FARI_MODE_SETTINGS) {
            morph_to_mode(app, FARI_MODE_SETTINGS);
        }
        if (app->settings_tab != FARI_SETTINGS_TAB_SPEECH ||
            (app->settings_sub != FARI_SETTINGS_SUB_CAST && app->settings_sub != FARI_SETTINGS_SUB_VOICE)) {
            settings_open_cast(app, "");
        }
        settings_set_cast_family(app, arg);
    } else if (strcmp(verb, "settings_cast_speaker") == 0 && has_arg) {
        if (app->mode != FARI_MODE_SETTINGS) {
            morph_to_mode(app, FARI_MODE_SETTINGS);
        }
        settings_open_cast_speaker(app, arg);
    } else if (strcmp(verb, "settings_cast_pick") == 0 && has_arg) {
        settings_cast_pick_voice(app, arg);
    } else if (strcmp(verb, "settings_cast_preview") == 0 && has_arg) {
        settings_cast_preview_voice(app, arg);
    } else if (strcmp(verb, "settings_cast_filter") == 0) {
        voice_list_set_filter(app, has_arg ? arg : "");
    } else if (strcmp(verb, "settings_cast_move") == 0 && has_arg) {
        voice_list_move(app, (int)strtol(arg, NULL, 10));
    } else if (strcmp(verb, "settings_storage_arm") == 0 && has_arg) {
        if (strcmp(arg, "audio") == 0) {
            app->storage_clear_arm.armed = FARI_CLEAR_AUDIO;
            app->storage_clear_arm.armed_at_ms = mono_ms();
            app->storage_arm_from_pointer = false;
        } else if (strcmp(arg, "prep") == 0) {
            app->storage_clear_arm.armed = FARI_CLEAR_PREP;
            app->storage_clear_arm.armed_at_ms = mono_ms();
            app->storage_arm_from_pointer = false;
        } else {
            (void)fari_clear_arm_disarm(&app->storage_clear_arm);
            app->storage_arm_from_pointer = false;
        }
        app->needs_redraw = true;
    } else if (strcmp(verb, "settings_scroll") == 0 && has_arg) {
        if (strcmp(arg, "top") == 0) {
            app->settings_scroll = 0.0f;
        } else if (strcmp(arg, "bottom") == 0 || strcmp(arg, "end") == 0) {
            app->settings_scroll = 100000.0f;
        } else {
            char *ep = NULL;
            float sv = strtof(arg, &ep);
            if (ep != arg) {
                app->settings_scroll = fmaxf(0.0f, sv);
            }
        }
        voice_list_sync(app, false);
        app->needs_redraw = true;
    } else if (strcmp(verb, "theme") == 0 && has_arg) {
        fari_theme_mode tm = FARI_THEME_SYSTEM;
        if (player_theme_mode_from_name(arg, &tm) && player_appearance_set_theme_mode(&app->theme, tm)) {
            if (!app->explicit_theme) {
                (void)player_appearance_save(&app->theme);
            }
            sync_skin_state(app);
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "skin") == 0 && has_arg) {
        fari_skin_id sid = FARI_SKIN_STUDIO;
        if (fari_skin_from_name(arg, &sid)) {
            apply_skin_change(app, sid, !app->explicit_skin);
        }
    } else if (strcmp(verb, "picker") == 0) {
        if (app->mode == FARI_MODE_COMPOSE) {
            if (!has_arg || strcmp(arg, "toggle") == 0) {
                picker_toggle(app);
            } else if (strcmp(arg, "open") == 0) {
                if (!app->picker_open) {
                    picker_set_open(app, true);
                }
            } else if (strcmp(arg, "close") == 0) {
                picker_set_open(app, false);
            }
            char filt[FARI_PICKER_FILTER_BYTES] = "";
            if (app->picker_open && extract_json_string(req, "filter", filt, sizeof filt)) {
                snprintf(app->picker_filter, sizeof app->picker_filter, "%s", filt);
                picker_rebuild(app, false);
            }
        }
    } else if (strcmp(verb, "set_text") == 0) {
        char txt[2048] = "";
        if (extract_json_string(req, "text", txt, sizeof txt) && app->editor != NULL) {
            (void)ush_text_area_set_text(app->editor, txt, strlen(txt));
            compose_fit_height(app, !app->offscreen.enabled);
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "steer") == 0) {
        char txt[FARI_STEER_MAX_BYTES + 1] = "";
        if (app->mode == FARI_MODE_COMPOSE && has_arg) {
            steer_set_open(app, strcmp(arg, "open") == 0 || (strcmp(arg, "toggle") == 0 && !app->steer_open));
        }
        if (extract_json_string(req, "text", txt, sizeof txt)) {
            steer_set_text(app, txt);
        }
    } else if (strcmp(verb, "reading_accent") == 0 && has_arg) {
        if (strcmp(arg, "next") == 0 || strcmp(arg, "prev") == 0) {
            step_reading_accent(app, (arg[0] == 'n') ? 1 : -1);
        } else {
            snprintf(app->reading_accent, sizeof app->reading_accent, "%.39s", arg);
        }
        app->reading_surprise = false;
        app->needs_redraw = true;
    } else if (strcmp(verb, "reading_voice") == 0 && has_arg) {
        static const char *const who[FARI_STEER_VOICES] = {"usual", "female", "male", "surprise"};
        for (int32_t i = 0; i < (int32_t)FARI_STEER_VOICES; ++i) {
            if (strcmp(arg, who[i]) == 0) {
                choose_reading_who(app, i);
            }
        }
    } else if (strcmp(verb, "voice_choice") == 0 && has_arg) {
        voice_tray_set(app, strcmp(arg, "open") == 0 || (strcmp(arg, "toggle") == 0 && !app->voice_tray));
    } else if (strcmp(verb, "hover") == 0 && has_arg && app->offscreen.enabled) {
        offscreen_point(app, arg, false);
    } else if (strcmp(verb, "key") == 0 && has_arg && app->offscreen.enabled) {
        offscreen_send_key(app, arg);
    } else if (strcmp(verb, "click") == 0 && has_arg && app->offscreen.enabled) {
        offscreen_point(app, arg, true);
    } else if (strcmp(verb, "scroll_float") == 0 && has_arg && app->offscreen.enabled) {
        offscreen_scroll_float(app, arg);
    } else if (strcmp(verb, "scroll_text") == 0 && has_arg) {
        if (app->editor != NULL) {
            fari_geom g = app->morph.active ? app->morph.to : app->geom;
            fari_compose_layout L = compose_layout(app, (float)g.width, (float)g.height);
            float ds = surface_scale_f(app);
            ush_text_measure_umber_ctx mctx = {0};
            ush_text_area_ops ops = build_editor_ops(app, &mctx);
            const ush_text_area_ops *ops_ptr = (mctx.core != NULL) ? &ops : NULL;
            float vw = L.text_inner.w * ds;
            float vh = L.text_inner.h * ds;
            ush_text_area_ensure_layout(app->editor, vw, ops_ptr);
            if (strcmp(arg, "bottom") == 0) {
                float ch = ush_text_area_content_height(app->editor);
                ush_text_area_set_scroll_y(app->editor, fmaxf(0.0f, ch - vh), vh);
            } else if (strcmp(arg, "top") == 0) {
                ush_text_area_set_scroll_y(app->editor, 0.0f, vh);
            } else {
                char *ep = NULL;
                float sy = strtof(arg, &ep);
                if (ep != arg && isfinite(sy)) {
                    ush_text_area_set_scroll_y(app->editor, sy * ds, vh);
                }
            }
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "text_action_hover") == 0 && has_arg) {
        if (strcmp(arg, "ghost") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_TEXT_GHOST, .item_index = -1};
        } else if (strcmp(arg, "paste") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_TEXT_PASTE, .item_index = -1};
        } else if (strcmp(arg, "select_all") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_TEXT_SELECT_ALL, .item_index = -1};
        } else if (strcmp(arg, "region") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_REGION, .item_index = -1};
        } else if (strcmp(arg, "picture") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_PICTURE, .item_index = -1};
        } else if (strcmp(arg, "scroll") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_SCROLL, .item_index = -1};
        } else if (strcmp(arg, "clear") == 0) {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_BTN_TEXT_CLEAR, .item_index = -1};
        } else {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
        }
        app->needs_redraw = true;
    } else if (strcmp(verb, "recent") == 0) {
        if (has_arg && strcmp(arg, "expand") == 0) {
            recent_set_expanded(app, true);
        } else if (has_arg && strcmp(arg, "collapse") == 0) {
            recent_set_expanded(app, false);
        } else if (has_arg && strcmp(arg, "toggle") == 0) {
            recent_set_expanded(app, !app->recent_expanded);
        } else if (has_arg && strcmp(arg, "refresh") == 0) {
            start_recent_fetch(app);
        }
    } else if (strcmp(verb, "keep_nothing") == 0 && has_arg) {
        set_keep_nothing(app, strcmp(arg, "on") == 0);
    } else if (strcmp(verb, "undo_delete") == 0) {
        undo_delete(app);
    } else if (strcmp(verb, "forget") == 0) {
        forget_current_reading(app);
    } else if (strcmp(verb, "recent_delete") == 0 && has_arg) {
        char *ep = NULL;
        long idx = strtol(arg, &ep, 10);
        if (ep != arg && idx >= 0) {
            delete_recent_reading(app, (size_t)idx);
        }
    } else if ((strcmp(verb, "recent_hover") == 0 || strcmp(verb, "recent_delete_hover") == 0) && has_arg) {
        char *ep = NULL;
        long idx = strtol(arg, &ep, 10);
        fari_hit_kind over = (strcmp(verb, "recent_hover") == 0) ? FARI_HIT_RECENT_ROW : FARI_HIT_RECENT_DELETE;
        if (ep != arg && idx >= 0 && (size_t)idx < app->recent.count) {
            app->hover_hit = (fari_hit_result){.kind = over, .item_index = (int32_t)idx};
        } else {
            app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
        }
        app->needs_redraw = true;
    } else if (strcmp(verb, "recent_activate") == 0 && has_arg) {
        char *ep = NULL;
        long idx = strtol(arg, &ep, 10);
        if (ep != arg && idx >= 0 && (size_t)idx < app->recent.count) {
            submit_recent_reading(app, (size_t)idx);
        }
    } else if (strcmp(verb, "reset") == 0) {
        reset_overlay_defaults(app);
    } else if (strcmp(verb, "dump") == 0) {
        char dump_path[512] = "";
        if (has_arg && arg[0] != '\0') {
            snprintf(dump_path, sizeof dump_path, "%s", arg);
        } else {
            (void)extract_json_string(req, "path", dump_path, sizeof dump_path);
        }
        bool settle = true;
        char settle_str[16] = "";
        if (extract_json_string(req, "settle", settle_str, sizeof settle_str) &&
            (strcmp(settle_str, "false") == 0 || strcmp(settle_str, "0") == 0)) {
            settle = false;
        }
        char derr[256] = "";
        int dw = 0;
        int dh = 0;
        char dresp[1400];
        int dm = 0;
        if (!app->offscreen.enabled) {
            dm = snprintf(dresp, sizeof dresp, "{\"ok\":false,\"error\":\"dump requires --offscreen\"}\n");
        } else if (dump_path[0] == '\0') {
            dm = snprintf(dresp, sizeof dresp, "{\"ok\":false,\"error\":\"missing dump path\"}\n");
        } else if (!offscreen_render_and_save(app, dump_path, settle, &dw, &dh, derr, sizeof derr)) {
            char esc_derr[512] = "";
            escape_json_str(derr[0] != '\0' ? derr : "offscreen dump failed", esc_derr, sizeof esc_derr);
            dm = snprintf(dresp, sizeof dresp, "{\"ok\":false,\"error\":\"%s\"}\n", esc_derr);
        } else {
            char esc_path[1024] = "";
            escape_json_str(dump_path, esc_path, sizeof esc_path);
            dm = snprintf(dresp, sizeof dresp, "{\"ok\":true,\"path\":\"%s\",\"w\":%d,\"h\":%d}\n", esc_path, dw, dh);
        }
        if (dm > 0) {
            size_t dlen = ((size_t)dm < sizeof dresp) ? (size_t)dm : (sizeof dresp - 1U);
            (void)write(fd, dresp, dlen);
        }
        return;
    }
    refresh_mpv_state(app);
    double buffered = app->has_audio ? pcm_stream_buffered_seconds(&app->stream) : 0.0;
    size_t compose_len = (app->editor != NULL) ? ush_text_area_text(app->editor).len : 0U;
    const fari_route_item *sel = current_route_item(app);
    const char *active_route = (sel != NULL && sel->id[0] != '\0') ? sel->id : app->catalog.default_route;
    const char *prep_be = active_prep_backend(app);
    uint32_t scale_num =
        (app->surface != NULL) ? ush_layer_surface_scale_num(app->surface) : (uint32_t)USH_LAYER_SCALE_UNIT;
    ush_layer_cpu_stats cstats = {0};
    ush_layer_cpu_target_stats(app->cpu_target, &cstats);
    int tpw = (int)cstats.pixel_width;
    int tph = (int)cstats.pixel_height;
    uint64_t frames_drawn = cstats.frames_drawn;
    if (app->offscreen.enabled) {
        scale_num = (uint32_t)lroundf(app->offscreen.scale * (float)USH_LAYER_SCALE_UNIT);
        tpw = (int)lroundf((float)app->offscreen.width * app->offscreen.scale);
        tph = (int)lroundf((float)app->offscreen.height * app->offscreen.scale);
        frames_drawn = app->offscreen.frames_drawn;
    } else if ((tpw == 0 || tph == 0) && app->surface != NULL) {
        uint32_t spw = 0U;
        uint32_t sph = 0U;
        ush_layer_surface_pixel_size(app->surface, &spw, &sph);
        tpw = (int)spw;
        tph = (int)sph;
    }
    char esc_stage[128] = "";
    char esc_err_cls[128] = "";
    char esc_err_msg[512] = "";
    char esc_notice[512] = "";
    char esc_notice_short[512] = "";
    char esc_route[160] = "";
    char esc_prep[64] = "";
    char raw_title[160] = "";
    char esc_title[320] = "";
    char esc_spoken_title[256] = "";
    char esc_output[128] = "";
    player_title(app, raw_title, sizeof raw_title);
    escape_json_str(app->job.stage, esc_stage, sizeof esc_stage);
    escape_json_str(app->job.error_class, esc_err_cls, sizeof esc_err_cls);
    escape_json_str(app->job.error_msg, esc_err_msg, sizeof esc_err_msg);
    escape_json_str(fari_notice_active_text(&app->notice, mono_ms()), esc_notice, sizeof esc_notice);
    escape_json_str(fari_notice_active_short_text(&app->notice, mono_ms()), esc_notice_short, sizeof esc_notice_short);
    escape_json_str(active_route, esc_route, sizeof esc_route);
    escape_json_str((prep_be != NULL) ? prep_be : "", esc_prep, sizeof esc_prep);
    char esc_prep_model[200] = "";
    const char *prep_model = active_prep_model(app);
    escape_json_str((prep_model != NULL) ? prep_model : "", esc_prep_model, sizeof esc_prep_model);
    char esc_settings_sub[200] = "";
    const char *raw_sub = "";
    if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
        raw_sub = app->settings_entry_id;
    } else if (app->settings_sub == FARI_SETTINGS_SUB_ADD) {
        raw_sub = "add";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_CAST) {
        raw_sub = "cast";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_VOICE) {
        raw_sub = "voice";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
        raw_sub = app->settings_key_provider;
    }
    escape_json_str(raw_sub, esc_settings_sub, sizeof esc_settings_sub);
    const fari_cast_family *cast_fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    char esc_cast_fam[64] = "";
    char esc_cast_spk[160] = "";
    escape_json_str((cast_fam != NULL) ? cast_fam->id : "", esc_cast_fam, sizeof esc_cast_fam);
    escape_json_str(app->settings_cast_speaker, esc_cast_spk, sizeof esc_cast_spk);
    char esc_voice[2 * FARI_VOICE_ID_BYTES] = "";
    char esc_preview[2 * FARI_VOICE_ID_BYTES] = "";
    int32_t voice_cur = voice_list_open(app) ? app->settings_voice_cursor : FARI_VOICE_NONE;
    if (cast_fam != NULL && voice_cur >= 0 && (size_t)voice_cur < cast_fam->voice_count) {
        escape_json_str(cast_fam->voices[voice_cur].id, esc_voice, sizeof esc_voice);
    } else if (voice_cur == FARI_VOICE_AUTO) {
        snprintf(esc_voice, sizeof esc_voice, "auto");
    }
    escape_json_str(app->voice_preview.voice_id, esc_preview, sizeof esc_preview);
    char esc_settings_err[320] = "";
    escape_json_str(app->settings_err_msg, esc_settings_err, sizeof esc_settings_err);
    escape_json_str(raw_title, esc_title, sizeof esc_title);
    escape_json_str(app->spoken.title, esc_spoken_title, sizeof esc_spoken_title);
    escape_json_str(app->output_name, esc_output, sizeof esc_output);
    size_t lit_a = 0U;
    size_t lit_b = 0U;
    spoken_lit_range(app, &lit_a, &lit_b);
    double playhead = effective_playhead(app);
    static const char *const heard_names[] = {"open", "kept", "avoided", "failed"};
    char esc_accent[96] = "";
    escape_json_str(app->reading_accent, esc_accent, sizeof esc_accent);
    char reader[192];
    char esc_reader[384];
    text_reader_text(app, reader, sizeof reader);
    escape_json_str(reader, esc_reader, sizeof esc_reader);
    char esc_language[64];
    escape_json_str(app->spoken.facts.language, esc_language, sizeof esc_language);
    char resp[5632];
    static const char *const step_names[CAPTURE_STEP_COUNT] = {"none", "selecting", "reading", "starting", "scrolling"};
    char esc_note[256];
    escape_json_str(app->capture.note_until_ms != 0U ? app->capture.note : "", esc_note, sizeof esc_note);
    const fari_box_capture *held[FARI_BOX_CAPTURES];
    ush_text_view box = {0};
    if (app->editor != NULL) {
        box = ush_text_area_text(app->editor);
    }
    find_box_picture(app);
    size_t box_captures = (box.data != NULL) ? fari_capture_box_held(&app->box, box.data, box.len, held) : 0U;
    bool picture = (app->mode == FARI_MODE_COMPOSE) ? app->box_picture[0] != '\0' : app->spoken.picture[0] != '\0';
    int m = snprintf(resp, sizeof resp,
                     "{\"ok\": true, \"mode\": \"%s\", \"skin\": \"%s\", \"picker_open\": %s, "
                     "\"settings_tab\": \"%s\", \"settings_sub\": \"%s\", "
                     "\"settings_cast_family\": \"%s\", \"settings_cast_speaker\": \"%s\", "
                     "\"settings_voice\": \"%s\", \"voice_preview\": \"%s\", \"settings_scroll\": %.1f, "
                     "\"settings_providers_state\": \"%s\", \"settings_providers_count\": %zu, "
                     "\"settings_storage_state\": \"%s\", "
                     "\"recent_state\": \"%s\", \"recent_count\": %zu, \"recent_expanded\": %s, "
                     "\"keep_nothing\": %s, \"reading_id\": \"%s\", \"unkept\": %s, \"undo_offered\": %s, "
                     "\"steer_open\": %s, \"steer_focused\": %s, \"steer_len\": %zu, \"reading_accent\": \"%s\", "
                     "\"reading_gender\": \"%s\", \"reading_surprise\": %s, \"voice_choice_open\": %s, "
                     "\"voice_heard\": \"%s\", \"voice_saved\": %s, \"cast_focus\": %d, "
                     "\"accents_known\": %zu, \"altered\": %s, \"cast_count\": %zu, "
                     "\"language\": \"%s\", \"text_reader\": \"%s\", \"text_reader_button\": %s, "
                     "\"settings_error\": \"%s\", "
                     "\"last_skin_switch_ms\": %.3f, \"mapped\": %s, \"resident\": %s, \"has_audio\": %s, "
                     "\"job_state\": \"%s\", \"job_running\": %s, \"job_stage\": \"%s\", "
                     "\"external_capture_pid\": %d, \"capture_hidden\": %s, \"scroll_offered\": %s, "
                     "\"scroll_float\": %s, \"scroll_float_left_ms\": %d, \"scroll_float_x\": %d, "
                     "\"scroll_float_y\": %d, \"capture_step\": \"%s\", \"capture_note\": \"%s\", "
                     "\"card_blank\": %s, \"box_captures\": %zu, \"picture\": %s, \"compose_caret\": %zu, "
                     "\"job_error_class\": \"%s\", \"job_error\": \"%s\", \"cost_bypassable\": %s, "
                     "\"notice\": \"%s\", \"notice_short\": \"%s\", "
                     "\"route\": \"%s\", \"prep_enabled\": %s, \"prep_backend\": \"%s\", \"prep_model\": \"%s\", "
                     "\"theme_mode\": \"%s\", \"dark_theme\": %s, \"scale_num\": %u, "
                     "\"pixel_w\": %d, \"pixel_h\": %d, \"margin_left\": %d, \"margin_top\": %d, "
                     "\"width\": %u, \"height\": %u, \"output_name\": \"%s\", "
                     "\"surface_left\": %d, \"surface_top\": %d, \"surface_w\": %u, \"surface_h\": %u, "
                     "\"last_frame_ms\": %.3f, \"frames_drawn\": %llu, "
                     "\"title\": \"%s\", \"spoken_title\": \"%s\", \"spoken_chars\": %zu, "
                     "\"lit_start\": %zu, \"lit_end\": %zu, \"playhead\": %.3f, "
                     "\"compose_len\": %zu, \"time_pos\": %.3f, \"duration\": %.3f, "
                     "\"buffered_seconds\": %.3f, \"paused\": %s, \"speed\": %.3f, \"eof_reached\": %s, "
                     "\"seekable_ranges\": [{\"start\": 0.0, \"end\": %.3f}], \"compose_scroll\": %.1f}\n",
                     fari_mode_name(app->mode), fari_skin_id_name(app->theme.skin), app->picker_open ? "true" : "false",
                     fari_settings_tab_name(app->settings_tab), esc_settings_sub,
                     esc_cast_fam, esc_cast_spk, esc_voice, esc_preview, (double)app->settings_scroll,
                     providers_state_name(app->providers.state), app->providers.count,
                     storage_state_name(app->storage.state),
                     recent_state_name(app->recent_fetch.state), app->recent.count,
                     app->recent_expanded ? "true" : "false",
                     app->keep_nothing ? "true" : "false", app->spoken.reading_id,
                     app->spoken.unkept ? "true" : "false", app->forget.offered ? "true" : "false",
                     app->steer_open ? "true" : "false", steer_has_focus(app) ? "true" : "false",
                     (app->steer_editor != NULL) ? ush_text_area_text(app->steer_editor).len : (size_t)0U, esc_accent,
                     app->reading_gender, app->reading_surprise ? "true" : "false", app->voice_tray ? "true" : "false",
                     heard_names[heard_state_now(app)],
                     (heard_speaker(app) >= 0 && voice_is_saved(app, app->spoken.facts.cast[heard_speaker(app)].voice))
                         ? "true" : "false",
                     (int)heard_speaker(app),
                     (route_accents(app, compose_route(app)) != NULL) ? route_accents(app, compose_route(app))->count
                                                                      : (size_t)0U,
                     app->spoken.facts.altered ? "true" : "false", app->spoken.facts.cast_count,
                     esc_language, esc_reader, app->text_reader.info.settings ? "true" : "false",
                     esc_settings_err,
                     app->last_skin_switch_ms, app->mapped ? "true" : "false", app->resident_mode ? "true" : "false",
                     app->has_audio ? "true" : "false", fari_job_state_name(app->job.state),
                     app->job.pid > 0 ? "true" : "false", esc_stage, (int)app->external_capture_pid,
                     app->capture_hidden_for_shot ? "true" : "false", app->scroll.offered ? "true" : "false",
                     app->scroll.floating ? "true" : "false", (int)app->scroll.left_ms, (int)app->scroll.button.x,
                     (int)app->scroll.button.y, step_names[app->capture.step], esc_note,
                     app->card_blank_until_ms != 0U ? "true" : "false", box_captures, picture ? "true" : "false",
                     (app->editor != NULL) ? ush_text_area_caret(app->editor) : (size_t)0U, esc_err_cls,
                     esc_err_msg, job_error_cost_bypassable(app) ? "true" : "false", esc_notice,
                     esc_notice_short, esc_route,
                     app->prep_enabled ? "true" : "false", esc_prep, esc_prep_model,
                     player_theme_mode_name(app->theme.theme_mode),
                     app->theme.dark_theme ? "true" : "false", scale_num, tpw, tph, app->geom.margin_left,
                     app->geom.margin_top, app->geom.width, app->geom.height, esc_output, app->surface_left,
                     app->surface_top, app->surface_w, app->surface_h, app->last_frame_ms,
                     (unsigned long long)frames_drawn, esc_title, esc_spoken_title, app->spoken.len, lit_a,
                     lit_b, playhead, compose_len, app->time_pos, buffered, buffered, app->paused ? "true" : "false",
                     app->speed, app->eof_reached ? "true" : "false", buffered,
                     (app->editor != NULL) ? (double)ush_text_area_scroll_y(app->editor) : 0.0);
    if (m > 0) {
        size_t rlen = ((size_t)m < sizeof resp) ? (size_t)m : (sizeof resp - 1U);
        (void)write(fd, resp, rlen);
    }
}

static bool write_all_fd(int fd, const char *buf, size_t len) {
    size_t sent = 0U;
    while (sent < len) {
        ssize_t w = write(fd, buf + sent, len - sent);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (w == 0) {
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

static bool try_wake_existing_ui(const char *sock_path, const char *req_json) {
    if (sock_path == NULL || sock_path[0] == '\0' || req_json == NULL) {
        return false;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return false;
    }
    struct timeval tv = {.tv_sec = 2, .tv_usec = 0};
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof addr.sun_path) {
        close(fd);
        return false;
    }
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        close(fd);
        return false;
    }
    if (!write_all_fd(fd, req_json, strlen(req_json))) {
        close(fd);
        return false;
    }
    char resp[2048] = "";
    size_t total = 0U;
    while (total + 1U < sizeof resp) {
        ssize_t r = read(fd, resp + total, sizeof resp - 1U - total);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (r == 0) {
            break;
        }
        total += (size_t)r;
        resp[total] = '\0';
        if (strchr(resp, '\n') != NULL) {
            break;
        }
    }
    close(fd);
    return total > 0U && strstr(resp, "\"ok\": true") != NULL;
}

static int open_ipc_server(const char *path, int *out_errno) {
    if (out_errno != NULL) {
        *out_errno = 0;
    }
    if (path == NULL || path[0] == '\0') {
        if (out_errno != NULL) {
            *out_errno = EINVAL;
        }
        return -1;
    }
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof addr.sun_path) {
        if (out_errno != NULL) {
            *out_errno = ENAMETOOLONG;
        }
        return -1;
    }
    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        if (out_errno != NULL) {
            *out_errno = errno;
        }
        return -1;
    }
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(fd, 8) != 0) {
        if (out_errno != NULL) {
            *out_errno = errno;
        }
        close(fd);
        return -1;
    }
    return fd;
}

static int bind_resident_ipc_server(const char *sock_path, const char *req_json, bool *woke_existing, int *out_lock_fd,
                                    char *err_buf, size_t err_cap) {
    *woke_existing = false;
    *out_lock_fd = -1;
    if (err_buf != NULL && err_cap > 0U) {
        err_buf[0] = '\0';
    }
    char lock_path[300];
    int ln = snprintf(lock_path, sizeof lock_path, "%s.lock", sock_path);
    if (ln <= 0 || (size_t)ln >= sizeof lock_path) {
        if (err_buf != NULL && err_cap > 0U) {
            snprintf(err_buf, err_cap, "resident lock path too long");
        }
        return -1;
    }
    int lfd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lfd < 0) {
        if (err_buf != NULL && err_cap > 0U) {
            snprintf(err_buf, err_cap, "cannot open resident lock: %s", strerror(errno));
        }
        return -1;
    }
    bool locked = false;
    for (int attempt = 0; attempt < 20; ++attempt) {
        if (flock(lfd, LOCK_EX | LOCK_NB) == 0) {
            locked = true;
            break;
        }
        int fl_err = errno;
        if (fl_err == EINTR) {
            continue;
        }
        if (fl_err != EWOULDBLOCK && fl_err != EAGAIN) {
            if (err_buf != NULL && err_cap > 0U) {
                snprintf(err_buf, err_cap, "cannot lock resident lockfile: %s", strerror(fl_err));
            }
            close(lfd);
            return -1;
        }
        if (try_wake_existing_ui(sock_path, req_json)) {
            *woke_existing = true;
            close(lfd);
            return -1;
        }
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 15000000L};
        nanosleep(&ts, NULL);
    }
    if (!locked) {
        if (try_wake_existing_ui(sock_path, req_json)) {
            *woke_existing = true;
            close(lfd);
            return -1;
        }
        if (err_buf != NULL && err_cap > 0U) {
            snprintf(err_buf, err_cap, "resident lock is held but control socket did not answer");
        }
        close(lfd);
        return -1;
    }
    if (try_wake_existing_ui(sock_path, req_json)) {
        *woke_existing = true;
        (void)flock(lfd, LOCK_UN);
        close(lfd);
        return -1;
    }
    int bind_err = 0;
    int srv = open_ipc_server(sock_path, &bind_err);
    if (srv < 0) {
        if (err_buf != NULL && err_cap > 0U) {
            snprintf(err_buf, err_cap, "cannot bind control socket: %s", strerror(bind_err));
        }
        (void)flock(lfd, LOCK_UN);
        close(lfd);
        return -1;
    }
    *out_lock_fd = lfd;
    return srv;
}

static void build_wake_request(const player_app *app, bool has_cli_theme, fari_theme_mode cli_theme, char *out,
                               size_t cap) {
    const char *verb = (app->mode == FARI_MODE_SETTINGS) ? "settings" : "open";
    size_t pos = 0U;
    int n = snprintf(out, cap, "{\"verb\":\"%s\"", verb);
    if (n <= 0 || (size_t)n >= cap) {
        out[0] = '\0';
        return;
    }
    pos = (size_t)n;
    char esc[512];
    if (app->explicit_route && app->initial_route[0] != '\0') {
        escape_json_str(app->initial_route, esc, sizeof esc);
        n = snprintf(out + pos, cap - pos, ",\"route\":\"%s\"", esc);
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    if (app->explicit_route && app->initial_setup[0] != '\0') {
        escape_json_str(app->initial_setup, esc, sizeof esc);
        n = snprintf(out + pos, cap - pos, ",\"setup\":\"%s\"", esc);
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    if (app->explicit_prep && app->initial_prep[0] != '\0') {
        escape_json_str(app->initial_prep, esc, sizeof esc);
        n = snprintf(out + pos, cap - pos, ",\"prep\":\"%s\"", esc);
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    if (has_cli_theme) {
        n = snprintf(out + pos, cap - pos, ",\"theme\":\"%s\"", player_theme_mode_name(cli_theme));
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    if (app->requested_output[0] != '\0') {
        escape_json_str(app->requested_output, esc, sizeof esc);
        n = snprintf(out + pos, cap - pos, ",\"output\":\"%s\"", esc);
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    if (app->catalog_json_path[0] != '\0') {
        escape_json_str(app->catalog_json_path, esc, sizeof esc);
        n = snprintf(out + pos, cap - pos, ",\"catalog_json\":\"%s\"", esc);
        if (n > 0 && pos + (size_t)n < cap) {
            pos += (size_t)n;
        }
    }
    (void)snprintf(out + pos, cap - pos, "}\n");
}

/* --- Editor measure ops helper --- */

static float surface_scale_f(const player_app *app) {
    if (app->text_scale > 0.1f && isfinite(app->text_scale)) {
        return app->text_scale;
    }
    if (app->surface == NULL) {
        return 1.0f;
    }
    float s = ush_layer_surface_scale(app->surface);
    return (s > 0.1f) ? s : 1.0f;
}

static float snap_font_px(float logical_px, float scale) {
    if (!(logical_px > 0.0f) || !isfinite(logical_px)) {
        return 1.0f;
    }
    float s = (scale > 0.0f && isfinite(scale)) ? scale : 1.0f;
    float rounded = roundf(logical_px * s);
    return (rounded < 1.0f) ? 1.0f : rounded;
}

static float editor_font_px(const player_app *app) {
    const fari_skin *skin = (app->skin != NULL) ? app->skin : fari_skin_get(app->theme.skin);
    float density = (app->theme.scale >= 0.80f && app->theme.scale <= 1.35f) ? app->theme.scale : 1.0f;
    return snap_font_px(skin->type.editor.size * density, surface_scale_f(app));
}

static ush_text_area_ops build_editor_ops(player_app *app, ush_text_measure_umber_ctx *mctx) {
    const fari_skin *skin = (app->skin != NULL) ? app->skin : fari_skin_get(app->theme.skin);
    *mctx = (ush_text_measure_umber_ctx){
        .core = app_measure_core(app),
        .size = editor_font_px(app),
        .weight = (int)skin->type.editor.weight,
        .family = skin_font_family(app, skin->type.editor.role),
    };
    return ush_text_area_ops_from_umber(mctx);
}

static ush_layer_cursor to_layer_cursor(fari_cursor_hint h) {
    switch (h) {
    case FARI_CURSOR_POINTER:
        return USH_LAYER_CURSOR_POINTER;
    case FARI_CURSOR_TEXT:
        return USH_LAYER_CURSOR_TEXT;
    case FARI_CURSOR_GRAB:
        return USH_LAYER_CURSOR_GRAB;
    case FARI_CURSOR_GRABBING:
        return USH_LAYER_CURSOR_GRABBING;
    case FARI_CURSOR_EW_RESIZE:
        return USH_LAYER_CURSOR_EW_RESIZE;
    case FARI_CURSOR_NS_RESIZE:
        return USH_LAYER_CURSOR_NS_RESIZE;
    case FARI_CURSOR_NWSE_RESIZE:
        return USH_LAYER_CURSOR_NWSE_RESIZE;
    case FARI_CURSOR_DEFAULT:
    default:
        return USH_LAYER_CURSOR_DEFAULT;
    }
}

static void update_cursor_shape(player_app *app, ush_layer_cursor shape) {
    if (app->layer == NULL || app->pointer_enter_serial == 0U || (app->has_last_cursor && shape == app->last_cursor)) {
        return;
    }
    app->last_cursor = shape;
    app->has_last_cursor = true;
    (void)ush_layer_set_cursor_shape(app->layer, app->pointer_enter_serial, shape);
}

static void apply_customizer_slider(player_app *app, pointer_action act, float px) {
    sync_skin_state(app);
    fari_customize_layout L =
        fari_layout_customize(app->skin, app->ui_scale, (float)app->geom.width, (float)app->geom.height, app->has_prev_mode);
    if (act == ACTION_SLIDER_OPACITY) {
        app->theme.opacity = fari_slider_value_from_x(L.slider_opacity, px, 0.65f, 1.00f);
        app->theme.bg_rgba = player_appearance_bg_with_opacity(&app->theme);
    } else if (act == ACTION_SLIDER_SCALE) {
        app->theme.scale = fari_slider_value_from_x(L.slider_scale, px, 0.85f, 1.20f);
    } else if (act == ACTION_SLIDER_RADIUS) {
        app->theme.radius_follows_skin = false;
        app->theme.corner_radius = fari_slider_value_from_x(L.slider_radius, px, 6.0f, 34.0f);
    }
    sync_skin_state(app);
    (void)player_appearance_save(&app->theme);
    app->needs_redraw = true;
}

static fari_rect player_seek_rect(const player_app *app) {
    float w = (float)app->geom.width;
    float h = (float)app->geom.height;
    if (app->mode == FARI_MODE_NOWPLAYING) {
        return nowplaying_layout(app, w, h).progress;
    }
    return fari_layout_playback(app->skin, app->ui_scale, w, h).progress;
}

static fari_rect player_speed_rect(const player_app *app) {
    float w = (float)app->geom.width;
    float h = (float)app->geom.height;
    if (app->mode == FARI_MODE_NOWPLAYING) {
        return nowplaying_layout(app, w, h).btn_speed;
    }
    return fari_layout_playback(app->skin, app->ui_scale, w, h).btn_speed;
}

static void apply_waveform_scrub(player_app *app, float px) {
    fari_rect bar = player_seek_rect(app);
    if (bar.w <= 0.0f || !app->has_audio) {
        return;
    }
    double frac = (double)(px - bar.x) / (double)bar.w;
    if (frac < 0.0) {
        frac = 0.0;
    }
    if (frac > 1.0) {
        frac = 1.0;
    }
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    apply_seek_abs(app, frac * buffered);
}

static bool playback_showing_job_status(const player_app *app) {
    return app->mode == FARI_MODE_PLAYBACK &&
           (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_CAPTURING ||
            app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED);
}

static bool key_detail_show_rbw(const player_app *app) {
    return (app->key_browse[1].state == FARI_KEY_BROWSE_LOCKED ||
            app->key_browse[1].state == FARI_KEY_BROWSE_UNLOCKED ||
            app->key_browse[1].state == FARI_KEY_BROWSE_AVAILABLE);
}

static size_t key_detail_active_store_count(const player_app *app) {
    const key_browse_fetch *kb = &app->key_browse[app->settings_key_store_tab == FARI_KEY_STORE_RBW ? 1 : 0];
    if (kb->state == FARI_KEY_BROWSE_AVAILABLE || kb->state == FARI_KEY_BROWSE_UNLOCKED) {
        return kb->count;
    }
    return 0U;
}

static int32_t resolve_settings_key_idx(const player_app *app) {
    if (app->settings_key_provider[0] != '\0') {
        for (size_t i = 0U; i < app->catalog.key_count; ++i) {
            if (strcasecmp(app->catalog.keys[i].provider, app->settings_key_provider) == 0) {
                return (int32_t)i;
            }
        }
    }
    if (app->settings_key_idx >= 0 && (size_t)app->settings_key_idx < app->catalog.key_count) {
        return app->settings_key_idx;
    }
    return -1;
}

static fari_hit_result hit_test_app(const player_app *app, float w, float h, float px, float py) {
    int32_t entry_idx =
        (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) ? fari_prep_entry_find(&app->catalog, app->settings_entry_id) : -1;
    int32_t key_idx =
        (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) ? resolve_settings_key_idx(app) : -1;
    for (size_t i = 0U; app->mode == FARI_MODE_NOWPLAYING && i < app->cast_name_count; ++i) {
        if (fari_rect_contains(app->cast_names[i], px, py)) {
            return (fari_hit_result){.kind = FARI_HIT_CAST_NAME, .item_index = (int32_t)i};
        }
    }
    fari_accent_choices choices;
    accent_choices(app, &choices);
    fari_hit_ctx ctx = {
        .mode = app->mode,
        .skin = app->skin,
        .scale = app->ui_scale,
        .width = w,
        .height = h,
        .has_audio = app->has_audio,
        .has_back = app->has_prev_mode,
        .job_state = app->job.state,
        .job_error_class = app->job.error_class,
        .job_cost_bypassable = job_error_cost_bypassable(app),
        .picker_open = app->picker_open,
        .picker = app->picker_open ? &app->picker_layout : NULL,
        .model = app->picker_open ? &app->picker_model : NULL,
        .picker_scroll = app->picker_scroll,
        .chip_widened = app->picker_open,
        .recent_count = app->recent.count,
        .recent_expanded = app->recent_expanded,
        .steer = compose_steer_slot(app),
        .accent_choices = app->voice_tray ? &choices : NULL,
        .accent_scroll = app->accent_scroll,
        .facts = &app->spoken.facts,
        .voice_acted = heard_state_now(app) == HEARD_KEPT || heard_state_now(app) == HEARD_AVOIDED,
        .undo_visible = app->forget.offered,
        .footer_badge = footer_has_badge(app),
        .forget_visible = forget_available(app),
        .scroll_offered = app->scroll.offered,
        .picture_shown = (app->mode == FARI_MODE_COMPOSE) ? app->box_picture[0] != '\0' : app->spoken.picture[0] != '\0',
        .settings_tab = app->settings_tab,
        .settings_sub = app->settings_sub,
        .settings_show_hidden = app->settings_show_hidden,
        .settings_fallback_open = app->settings_fallback_open,
        .settings_scroll = app->settings_scroll,
        .output_rows = app->picker_audio.list.count + 1U,
        .reader_button = app->text_reader.info.settings,
        .settings_prov_scroll = app->settings_prov_scroll,
        .settings_entry_idx = entry_idx,
        .settings_add_backend = app->settings_add_backend,
        .settings_prov_count = app->providers.count,
        .speech_view = speech_view(app),
        .settings_cast_family = app->settings_cast_family,
        .settings_cast_speaker = app->settings_cast_speaker,
        .settings_key_idx = key_idx,
        .settings_key_show_rbw = key_detail_show_rbw(app),
        .settings_key_store_tab = app->settings_key_store_tab,
        .settings_key_store_count = key_detail_active_store_count(app),
        .settings_key_store_scroll = app->settings_key_store_scroll,
        .settings_clear_armed = fari_clear_arm_is_armed(&app->storage_clear_arm, app->storage_clear_arm.armed,
                                                        mono_ms())
                                    ? app->storage_clear_arm.armed
                                    : FARI_CLEAR_NONE,
        .catalog = &app->catalog,
    };
    return fari_hit_test(&ctx, px, py);
}

/* --- Pointer & keyboard callbacks --- */

static bool try_retarget_on_drag_release(player_app *app);

static void end_drag_safety(player_app *app) {
    if (app->active_action != ACTION_DRAG_SURFACE && app->active_action != ACTION_PENDING_CLICK_OR_DRAG) {
        return;
    }
    bool was_dragging = (app->active_action == ACTION_DRAG_SURFACE);
    app->active_action = ACTION_NONE;
    app->pending_click_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->drag_dirty = false;
    app->left_button_held = false;
    if (was_dragging) {
        persist_ui_state(app);
    }
    update_cursor_shape(app, USH_LAYER_CURSOR_DEFAULT);
}

static fari_cursor_hint cursor_hint_for_hit(player_app *app, fari_hit_kind kind) {
    if (kind == FARI_HIT_PREP_TOGGLE && active_prep_backend(app) == NULL) {
        return FARI_CURSOR_DEFAULT;
    }
    if ((kind == FARI_HIT_BTN_TEXT_SELECT_ALL || kind == FARI_HIT_BTN_TEXT_CLEAR) && !compose_editor_has_text(app)) {
        return FARI_CURSOR_DEFAULT;
    }
    return fari_cursor_for_hit(kind, false);
}

static void focus_steer(player_app *app, bool on) {
    app->recent_focus = -1;
    if (app->steer_editor != NULL) {
        ush_text_area_set_focused(app->steer_editor, on, mono_ms());
    }
    if (app->editor != NULL) {
        ush_text_area_set_focused(app->editor, !on, mono_ms());
    }
    app->needs_redraw = true;
}

/* Closing hides the line and keeps what it holds. */
static void steer_set_open(player_app *app, bool open) {
    if (open && app->steer_editor == NULL && ush_text_area_open(&app->steer_editor) != USH_OK) {
        app->steer_editor = NULL;
        return;
    }
    if (app->steer_open != open) {
        app->steer_open = open;
        app->voice_tray = app->voice_tray && open;
        app->tray_row = 0U;
        compose_fit_height(app, true);
    }
    focus_steer(app, open);
}

static void steer_set_text(player_app *app, const char *text) {
    if (app->steer_editor == NULL && ush_text_area_open(&app->steer_editor) != USH_OK) {
        app->steer_editor = NULL;
        return;
    }
    (void)ush_text_area_set_text(app->steer_editor, text, strlen(text));
    compose_fit_height(app, !app->offscreen.enabled);
    app->needs_redraw = true;
}

static void accent_choices(const player_app *app, fari_accent_choices *out) {
    fari_accent_choices_build(route_accents(app, compose_route(app)), app->reading_accent, out);
    for (size_t i = 0U; app->skin->metrics.lowercase && i < out->count; ++i) {
        out->items[i].label[0] = (char)tolower((unsigned char)out->items[i].label[0]);
    }
}

/* Scrolls the offered accents by DELTA, or just far enough to show the chosen one when REVEAL is set. */
static void accent_strip_scroll(player_app *app, float delta, bool reveal) {
    fari_geom g = app->morph.active ? app->morph.to : app->geom;
    fari_accent_choices choices;
    accent_choices(app, &choices);
    fari_rect pills[FARI_MAX_ACCENTS + 3];
    bool moving = app->steer_moving;
    app->steer_moving = false;
    fari_rect strip = compose_layout(app, (float)g.width, (float)g.height).steer_accents;
    app->steer_moving = moving;
    float whole = fari_layout_accent_strip(app->skin, app->ui_scale, strip, &choices, 0.0f, pills);
    float to = app->accent_scroll + delta;
    size_t at = reveal ? fari_accent_choices_find(&choices, app->reading_accent) : SIZE_MAX;
    if (at < choices.count) {
        float edge = 24.0f * app->ui_scale;
        to = fmaxf(fminf(to, pills[at].x - strip.x - edge), pills[at].x + pills[at].w - strip.x - strip.w + edge);
    }
    app->accent_scroll = fmaxf(0.0f, fminf(to, whole - strip.w));
    app->needs_redraw = true;
}

/* The voice chip changes its width with what it says, and the instruction may wrap differently beside it. */
static void reading_voice_changed(player_app *app) {
    if (app->voice_tray) {
        accent_strip_scroll(app, 0.0f, true);
    }
    compose_fit_height(app, true);
    app->needs_redraw = true;
}

static void voice_tray_set(player_app *app, bool open) {
    if (open && !app->steer_open) {
        steer_set_open(app, true);
    }
    if (app->voice_tray == open || !app->steer_open) {
        return;
    }
    app->voice_tray = open;
    app->tray_row = 0U;
    compose_fit_height(app, true);
    if (open) {
        accent_strip_scroll(app, 0.0f, true);
    }
    app->needs_redraw = true;
}

static void choose_reading_accent(player_app *app, const char *id) {
    char next[sizeof app->reading_accent];
    snprintf(next, sizeof next, "%s", id);
    memcpy(app->reading_accent, next, sizeof next);
    app->reading_surprise = false;
    reading_voice_changed(app);
}

static int32_t reading_who(const player_app *app) {
    return app->reading_surprise ? 3
                                 : ((app->reading_gender[0] == 'f') ? 1 : ((app->reading_gender[0] == 'm') ? 2 : 0));
}

/* WHO is the usual voice, a woman, a man, or anyone at all. Anyone at all has any accent. */
static void choose_reading_who(player_app *app, int32_t who) {
    static const char *const genders[FARI_STEER_VOICES] = {"", "female", "male", ""};
    snprintf(app->reading_gender, sizeof app->reading_gender, "%s", genders[who]);
    app->reading_surprise = who == 3;
    if (app->reading_surprise) {
        app->reading_accent[0] = '\0';
    }
    reading_voice_changed(app);
}

static void step_reading_accent(player_app *app, int dir) {
    fari_accent_choices choices;
    accent_choices(app, &choices);
    size_t at = fari_accent_choices_find(&choices, app->reading_accent);
    at = (at == SIZE_MAX) ? 0U : at;
    choose_reading_accent(app, choices.items[(at + choices.count + (size_t)((dir > 0) ? 1 : -1)) % choices.count].id);
}

/* After an edit: the instruction stays one line of bounded length, however it was pasted. */
static void steer_edited(player_app *app) {
    ush_text_view tv = ush_text_area_text(app->steer_editor);
    bool breaks = tv.data != NULL && (memchr(tv.data, '\n', tv.len) != NULL || memchr(tv.data, '\r', tv.len) != NULL);
    if (breaks || tv.len > (size_t)FARI_STEER_MAX_BYTES) {
        char clean[FARI_STEER_MAX_BYTES + 1];
        (void)fari_steer_clean(tv.data, tv.len, clean, sizeof clean);
        (void)ush_text_area_set_text(app->steer_editor, clean, strlen(clean));
    }
    compose_fit_height(app, true);
}

/* Keys while the instruction has the keyboard. False leaves the key to compose. */
static bool steer_handle_key(player_app *app, const ush_layer_key_event *ev) {
    if (ev->key == USH_KEY_ENTER && app->tray_row > 0U) {
        voice_tray_set(app, false);
        return true;
    }
    if (ev->key == USH_KEY_ENTER || ev->key == USH_KEY_TAB) {
        app->tray_row = 0U;
        focus_steer(app, false);
        return true;
    }
    if ((ev->mods & USH_MOD_ALT) != 0U && (ev->key == USH_KEY_UP || ev->key == USH_KEY_DOWN)) {
        step_reading_accent(app, (ev->key == USH_KEY_DOWN) ? 1 : -1);
        return true;
    }
    if (app->tray_row > 0U) {
        bool sideways = ev->key == USH_KEY_LEFT || ev->key == USH_KEY_RIGHT;
        int dir = (ev->key == USH_KEY_RIGHT) ? 1 : -1;
        if (sideways && app->tray_row == 1U) {
            choose_reading_who(app, (reading_who(app) + dir + (int32_t)FARI_STEER_VOICES) % (int32_t)FARI_STEER_VOICES);
        } else if (sideways) {
            step_reading_accent(app, dir);
        } else if (ev->key == USH_KEY_DOWN) {
            app->tray_row = 2U;
        } else if (ev->key == USH_KEY_UP) {
            --app->tray_row;
        }
        app->needs_redraw = true;
        if (sideways || ev->key == USH_KEY_DOWN || ev->key == USH_KEY_UP) {
            return true;
        }
        app->tray_row = 0U; /* any other key goes back to the words */
    }
    fari_compose_layout L = compose_layout(app, (float)app->geom.width, (float)app->geom.height);
    float s = surface_scale_f(app);
    ush_text_measure_umber_ctx mctx = {0};
    ush_text_area_ops ops = build_editor_ops(app, &mctx);
    bool changed = false;
    bool handled = false;
    /* Down from the last row of words enters the voice choice. */
    ush_rect caret = {0};
    if (ev->key == USH_KEY_DOWN && (ev->mods & USH_MOD_SHIFT) == 0U &&
        ush_text_area_caret_rect(app->steer_editor, L.steer_inner.w * s, &ops, &caret) &&
        caret.y + caret.height * 1.5f > ush_text_area_content_height(app->steer_editor)) {
        voice_tray_set(app, true);
        app->tray_row = 1U;
        app->needs_redraw = true;
        return true;
    }
    if (ev->key != USH_KEY_NONE) {
        handled = ush_text_area_handle_key(app->steer_editor, (ush_key_event){.key = ev->key, .mods = ev->mods},
                                           &app->clip_ops, mono_ms(), L.steer_inner.w * s, L.steer_inner.h * s, &ops,
                                           &changed);
    }
    if (!handled && ev->utf8_len > 0U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U) {
        (void)ush_text_area_insert_utf8(app->steer_editor, ev->utf8, ev->utf8_len, mono_ms(), L.steer_inner.w * s,
                                        L.steer_inner.h * s, &ops, &changed);
    }
    if (changed) {
        steer_edited(app);
    }
    app->needs_redraw = true;
    return true;
}

static bool is_steer_shortcut(const ush_layer_key_event *ev) {
    /* Ctrl+I reaches text as the letter or as a tab, depending on the keymap. */
    return (ev->mods & USH_MOD_CTRL) != 0U && ev->key == USH_KEY_NONE && ev->utf8_len == 1U &&
           (ev->utf8[0] == 'i' || ev->utf8[0] == 'I' || ev->utf8[0] == '\t');
}

static void compose_paste_replace(player_app *app, float w, float h, bool shift_speak) {
    if (app->editor == NULL || app->clip_ops.get_text == NULL) {
        return;
    }
    char *clip_utf8 = NULL;
    size_t clip_len = 0U;
    ush_status st = app->clip_ops.get_text(app->clip_ops.userdata, &clip_utf8, &clip_len);
    if (st != USH_OK || clip_utf8 == NULL || clip_len == 0U) {
        if (clip_utf8 != NULL) {
            if (app->clip_ops.free_text != NULL) {
                app->clip_ops.free_text(app->clip_ops.userdata, clip_utf8);
            } else {
                free(clip_utf8);
            }
        }
        return;
    }
    bool has_valid_byte = false;
    for (size_t i = 0U; i < clip_len; ++i) {
        unsigned char b = (unsigned char)clip_utf8[i];
        if (b != 0U && ((b >= 0x20U && b != 0x7FU) || b == '\n' || b == '\r' || b == '\t')) {
            has_valid_byte = true;
            break;
        }
    }
    if (has_valid_byte) {
        fari_compose_layout L = compose_layout(app, w, h);
        float ds = surface_scale_f(app);
        uint64_t now_ms = mono_ms();
        ush_text_measure_umber_ctx mctx = {0};
        ush_text_area_ops ops = build_editor_ops(app, &mctx);
        const ush_text_area_ops *ops_ptr = (mctx.core != NULL) ? &ops : NULL;
        bool changed = false;
        app->recent_focus = -1;
        ush_text_area_set_focused(app->editor, true, now_ms);
        ush_text_area_select_all(app->editor);
        (void)ush_text_area_insert_utf8(app->editor, clip_utf8, clip_len, now_ms, L.text_inner.w * ds,
                                        L.text_inner.h * ds, ops_ptr, &changed);
        if (changed) {
            compose_fit_height(app, true);
        }
        update_cursor_shape(app, to_layer_cursor(cursor_hint_for_hit(app, app->hover_hit.kind)));
        app->needs_redraw = true;
    }
    if (app->clip_ops.free_text != NULL) {
        app->clip_ops.free_text(app->clip_ops.userdata, clip_utf8);
    } else {
        free(clip_utf8);
    }
    if (has_valid_byte && shift_speak) {
        ush_text_view tv = ush_text_area_text(app->editor);
        bool any_non_ws = false;
        for (size_t i = 0U; i < tv.len; ++i) {
            if (!isspace((unsigned char)tv.data[i])) {
                any_non_ws = true;
                break;
            }
        }
        if (any_non_ws) {
            submit_compose_speak(app);
        }
    }
}

static void compose_select_all(player_app *app) {
    if (!compose_editor_has_text(app)) {
        return;
    }
    app->recent_focus = -1;
    ush_text_area_set_focused(app->editor, true, mono_ms());
    ush_text_area_select_all(app->editor);
    app->needs_redraw = true;
}

static void compose_clear_text(player_app *app) {
    if (!compose_editor_has_text(app)) {
        return;
    }
    app->recent_focus = -1;
    ush_text_area_set_focused(app->editor, true, mono_ms());
    bool changed = false;
    (void)ush_text_area_clear(app->editor, &changed);
    if (changed) {
        compose_fit_height(app, true);
    }
    update_cursor_shape(app, to_layer_cursor(cursor_hint_for_hit(app, app->hover_hit.kind)));
    app->needs_redraw = true;
}

/* Re-resolves hover and cursor for a pointer that stayed still while the card changed shape
 * under it, since the compositor sends no motion for that. */
static void refresh_hover_at_pointer(player_app *app) {
    if (!app->pointer_inside || app->active_action != ACTION_NONE || app->surface == NULL) {
        return;
    }
    ush_layer_geometry g = {0};
    (void)ush_layer_surface_pending_geometry(app->surface, &g);
    float px = (float)(app->pointer_gx - (double)g.margins.left) - app->card_ox;
    float py = (float)(app->pointer_gy - (double)g.margins.top) - app->card_oy;
    sync_skin_state(app);
    fari_hit_result hit = hit_test_app(app, (float)app->geom.width, (float)app->geom.height, px, py);
    if (hit.kind != app->hover_hit.kind || hit.item_index != app->hover_hit.item_index) {
        app->hover_hit = hit;
        app->needs_redraw = true;
    }
    update_cursor_shape(app, to_layer_cursor(cursor_hint_for_hit(app, hit.kind)));
}

static void on_overlay_pointer(void *user_data, const ush_layer_pointer_event *ev) {
    player_app *app = user_data;
    if (app->scroll.floating && app->scroll.surface != NULL && ev->surface == app->scroll.surface) {
        scroll_float_pointer(app, ev);
        return;
    }
    if (ev->kind != USH_LAYER_POINTER_LEAVE) {
        double ox = 0.0;
        double oy = 0.0;
        presented_origin(app, &ox, &oy);
        app->pointer_gx = ev->x + ox;
        app->pointer_gy = ev->y + oy;
    }
    if (ev->kind == USH_LAYER_POINTER_ENTER) {
        app->pointer_inside = true;
        app->pointer_enter_serial = ev->serial;
        app->pointer_x = ev->x;
        app->pointer_y = ev->y;
        app->has_last_cursor = false;
        /* During an active implicit pointer grab on a single surface, enter does not fire;
         * seeing enter while a drag is marked active means the grab already ended. */
        if (app->active_action == ACTION_DRAG_SURFACE || app->active_action == ACTION_PENDING_CLICK_OR_DRAG) {
            end_drag_safety(app);
        }
    } else if (ev->kind == USH_LAYER_POINTER_LEAVE) {
        app->pointer_inside = false;
        app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
        if (fari_clear_arm_disarm(&app->storage_clear_arm)) {
            app->storage_arm_from_pointer = false;
        }
        app->needs_redraw = true;
        return;
    } else if (ev->kind == USH_LAYER_POINTER_MOTION) {
        app->pointer_x = ev->x;
        app->pointer_y = ev->y;
    }

    sync_skin_state(app);
    float w = (float)app->geom.width;
    float h = (float)app->geom.height;
    float px = (float)ev->x - app->card_ox;
    float py = (float)ev->y - app->card_oy;

    if (ev->kind == USH_LAYER_POINTER_AXIS) {
        if (app->mode == FARI_MODE_SETTINGS) {
            bool in_drill = (app->settings_sub != FARI_SETTINGS_SUB_NONE);
            fari_settings_header_layout H = fari_layout_settings_header(app->skin, app->ui_scale, w, h,
                                                                        app->settings_tab, app->has_prev_mode, in_drill);
            float delta = (float)ev->axis_value * 3.0f;
            if (app->settings_tab == FARI_SETTINGS_TAB_PREP && app->settings_sub == FARI_SETTINGS_SUB_NONE) {
                fari_settings_prep_layout P = fari_layout_settings_prep(app->skin, app->ui_scale, H.body, &app->catalog,
                                                                        app->settings_show_hidden);
                if (fari_rect_contains(P.list, px, py)) {
                    float max_s = fmaxf(0.0f, P.content_h - P.list.h);
                    app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                    app->needs_redraw = true;
                }
            } else if (app->settings_tab == FARI_SETTINGS_TAB_PREP && app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
                int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
                fari_settings_entry_layout E = fari_layout_settings_entry(app->skin, app->ui_scale, H.body,
                                                                          &app->catalog, ei, app->providers.count);
                if (E.has_providers && fari_rect_contains(E.prov_list, px, py)) {
                    float max_s = fmaxf(0.0f, E.prov_content_h - E.prov_list.h);
                    app->settings_prov_scroll = fmaxf(0.0f, fminf(max_s, app->settings_prov_scroll + delta));
                    app->needs_redraw = true;
                }
            } else if (app->settings_tab == FARI_SETTINGS_TAB_PREP && app->settings_sub == FARI_SETTINGS_SUB_ADD) {
                fari_settings_add_layout A = fari_layout_settings_add(app->skin, app->ui_scale, H.body, &app->catalog,
                                                                      app->settings_add_backend);
                if (fari_rect_contains(A.model_list, px, py)) {
                    float ch = (float)A.suggestion_count * A.model_row_h;
                    float max_s = fmaxf(0.0f, ch - A.model_list.h);
                    app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                    app->needs_redraw = true;
                }
            } else if (app->settings_tab == FARI_SETTINGS_TAB_SPEECH) {
                if (app->settings_sub == FARI_SETTINGS_SUB_CAST) {
                    fari_settings_cast_layout C = fari_layout_settings_cast(
                        app->skin, app->ui_scale, H.body, &app->catalog, app->settings_cast_family);
                    if (fari_rect_contains(C.list, px, py) && C.content_h > C.list.h + 1.0f) {
                        float max_s = fmaxf(0.0f, C.content_h - C.list.h);
                        app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                        app->needs_redraw = true;
                    }
                } else if (app->settings_sub == FARI_SETTINGS_SUB_VOICE) {
                    if (fari_rect_contains(voice_list_layout(app).list, px, py)) {
                        voice_list_wheel(app, delta);
                    }
                } else {
                    fari_settings_speech_layout S =
                        fari_layout_settings_speech_view(app->skin, app->ui_scale, H.body, &app->catalog,
                                                         speech_view(app));
                    if (app->settings_fallback_open) {
                        if (fari_rect_contains(S.picker_panel, px, py)) {
                            float max_s = fmaxf(0.0f, S.picker_content_h - S.picker_list.h);
                            app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                            app->needs_redraw = true;
                        }
                    } else if (fari_rect_contains(H.body, px, py) && S.content_h > H.body.h + 1.0f) {
                        float max_s = fmaxf(0.0f, S.content_h - H.body.h);
                        app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                        app->needs_redraw = true;
                    }
                }
            } else if (app->settings_tab == FARI_SETTINGS_TAB_PRIVACY) {
                if (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
                    int32_t ki = resolve_settings_key_idx(app);
                    const fari_key_record *key = (ki >= 0) ? &app->catalog.keys[ki] : NULL;
                    fari_settings_key_layout K = fari_layout_settings_key(
                        app->skin, app->ui_scale, H.body, key, key_detail_show_rbw(app),
                        key_detail_active_store_count(app));
                    if (fari_rect_contains(K.store_list, px, py) && K.store_content_h > K.store_list.h + 1.0f) {
                        float max_s = fmaxf(0.0f, K.store_content_h - K.store_list.h);
                        app->settings_key_store_scroll = fmaxf(0.0f, fminf(max_s, app->settings_key_store_scroll + delta));
                        app->needs_redraw = true;
                    }
                } else {
                    fari_settings_privacy_layout V =
                        fari_layout_settings_privacy(app->skin, app->ui_scale, H.body, &app->catalog);
                    if (fari_rect_contains(V.keys_list, px, py) && V.keys_content_h > V.keys_list.h + 1.0f) {
                        float max_s = fmaxf(0.0f, V.keys_content_h - V.keys_list.h);
                        app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                        app->needs_redraw = true;
                    }
                }
            } else if (app->settings_tab == FARI_SETTINGS_TAB_OUTPUT) {
                fari_rect outputs =
                    fari_layout_capture_choice(app->skin, app->ui_scale, H.body, &app->catalog).outputs;
                app->settings_scroll = fari_layout_sinks(outputs, app->ui_scale, app->picker_audio.list.count + 1U,
                                                         app->settings_scroll + delta).scroll;
                app->needs_redraw = true;
            } else if (app->settings_tab == FARI_SETTINGS_TAB_STORAGE) {
                fari_clear_target armed_t =
                    fari_clear_arm_is_armed(&app->storage_clear_arm, app->storage_clear_arm.armed, mono_ms())
                        ? app->storage_clear_arm.armed
                        : FARI_CLEAR_NONE;
                fari_settings_storage_layout ST =
                    fari_layout_settings_storage(app->skin, app->ui_scale, H.body, &app->catalog, armed_t);
                if (fari_rect_contains(H.body, px, py) && ST.content_h > H.body.h + 1.0f) {
                    float max_s = fmaxf(0.0f, ST.content_h - H.body.h);
                    app->settings_scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll + delta));
                    app->needs_redraw = true;
                }
            }
            return;
        }
        if (app->mode == FARI_MODE_COMPOSE) {
            if (app->picker_open && fari_rect_contains(app->picker_layout.panel, px, py)) {
                app->picker_scroll += (float)ev->axis_value * 3.0f;
                picker_clamp_scroll(app);
                refresh_hover_at_pointer(app);
                app->needs_redraw = true;
                return;
            }
            fari_compose_layout L = compose_layout(app, w, h);
            if (fari_rect_contains(L.steer_accents, px, py)) {
                accent_strip_scroll(app, (float)ev->axis_value * 3.0f, false);
                refresh_hover_at_pointer(app);
                return;
            }
            if (fari_rect_contains(L.btn_steer_voice, px, py)) {
                int steps = fari_player_wheel_steps(app->mode, false, false, ev->axis_value, ev->axis_discrete);
                if (steps != 0) {
                    step_reading_accent(app, (steps > 0) ? -1 : 1);
                }
                return;
            }
            if (fari_rect_contains(L.steer_box, px, py)) {
                float s = surface_scale_f(app);
                if (ush_text_area_scroll_wheel(app->steer_editor, (float)ev->axis_value * 2.5f * s,
                                               L.steer_inner.h * s)) {
                    app->needs_redraw = true;
                }
                return;
            }
            if (app->editor != NULL && fari_rect_contains(L.text_area, px, py)) {
                float s = surface_scale_f(app);
                float delta = (float)ev->axis_value * 2.5f * s;
                if (ush_text_area_scroll_wheel(app->editor, delta, L.text_inner.h * s)) {
                    app->needs_redraw = true;
                }
                return;
            }
        } else if ((app->mode == FARI_MODE_PLAYBACK && !playback_showing_job_status(app)) ||
                   app->mode == FARI_MODE_NOWPLAYING) {
            if (ev->axis != 0U) {
                return;
            }
            bool over_speed = fari_rect_contains(player_speed_rect(app), px, py);
            bool over_body = false;
            if (app->mode == FARI_MODE_NOWPLAYING) {
                fari_nowplaying_layout np = nowplaying_layout(app, w, h);
                over_body = fari_rect_contains(np.body, px, py);
            }
            int wheel_zone = over_speed ? 1 : (over_body ? 2 : 0);
            if (wheel_zone != app->wheel_last_zone || app->mode != app->wheel_last_mode ||
                (ev->time_ms > 0U && app->wheel_last_ms > 0U && ev->time_ms > app->wheel_last_ms &&
                 ev->time_ms - app->wheel_last_ms > 500U)) {
                app->wheel_accum = 0.0;
            }
            app->wheel_last_zone = wheel_zone;
            app->wheel_last_mode = app->mode;
            app->wheel_last_ms = ev->time_ms;
            int steps = fari_player_wheel_accum_steps(&app->wheel_accum, app->mode, over_speed, over_body,
                                                      ev->axis_value, ev->axis_discrete);
            if (steps != 0) {
                if (over_speed) {
                    apply_speed(app, fari_speed_step(app->speed, steps), true);
                } else if (app->has_audio) {
                    apply_seek_sentence_step(app, steps);
                }
            }
        }
        return;
    }

    if (ev->kind == USH_LAYER_POINTER_MOTION || ev->kind == USH_LAYER_POINTER_ENTER) {
        if (app->active_action == ACTION_PENDING_CLICK_OR_DRAG) {
            double ox = 0.0;
            double oy = 0.0;
            presented_origin(app, &ox, &oy);
            if (fari_drag_exceeds_threshold(app->press_x, app->press_y, ev->x + ox, ev->y + oy)) {
                finish_morph(app);
                app->active_action = ACTION_DRAG_SURFACE;
                app->capture_has_saved_geom = false; /* the user chooses its place from here on */
                app->grab_local_x = app->press_x - ox;
                app->grab_local_y = app->press_y - oy;
                app->drag_dirty = true;
                update_cursor_shape(app, USH_LAYER_CURSOR_GRABBING);
            }
            return;
        }
        if (app->active_action == ACTION_DRAG_SURFACE) {
            app->drag_dirty = true;
            update_cursor_shape(app, USH_LAYER_CURSOR_GRABBING);
            return;
        }
        if (app->active_action == ACTION_RESIZE_RIGHT || app->active_action == ACTION_RESIZE_BOTTOM ||
            app->active_action == ACTION_RESIZE_CORNER) {
            refresh_output_metrics(app);
            int32_t nw = (int32_t)app->resize_start_w;
            int32_t nh = (int32_t)app->resize_start_h;
            if (app->active_action == ACTION_RESIZE_RIGHT || app->active_action == ACTION_RESIZE_CORNER) {
                nw += (int32_t)llround(ev->x - app->resize_start_x);
            }
            if (app->active_action == ACTION_RESIZE_BOTTOM || app->active_action == ACTION_RESIZE_CORNER) {
                nh += (int32_t)llround(ev->y - app->resize_start_y);
            }
            fari_geom req = {
                .margin_left = app->geom.margin_left,
                .margin_top = app->geom.margin_top,
                .width = (nw > 1) ? (uint32_t)nw : 1U,
                .height = (nh > 1) ? (uint32_t)nh : 1U,
            };
            app->geom = fari_clamp_geometry(app->mode, req, app->output_w, app->output_h);
            clear_morph(app);
            clear_drawer_shifts(app);
            if (app->picker_open) {
                picker_rebuild(app, false);
            }
            apply_surface_geometry(app, true);
            app->needs_redraw = true;
            return;
        }
        if (app->active_action == ACTION_TEXT_SELECT && app->editor != NULL) {
            fari_compose_layout L = compose_layout(app, w, h);
            float s = surface_scale_f(app);
            ush_text_measure_umber_ctx mctx = {0};
            ush_text_area_ops ops = build_editor_ops(app, &mctx);
            if (ush_text_area_mouse_move(app->editor, (px - L.text_inner.x) * s, (py - L.text_inner.y) * s,
                                         L.text_inner.w * s, L.text_inner.h * s, &ops)) {
                app->needs_redraw = true;
            }
            update_cursor_shape(app, USH_LAYER_CURSOR_TEXT);
            return;
        }
        if (app->active_action == ACTION_STEER_SELECT && app->steer_editor != NULL) {
            fari_compose_layout L = compose_layout(app, w, h);
            float s = surface_scale_f(app);
            ush_text_measure_umber_ctx mctx = {0};
            ush_text_area_ops ops = build_editor_ops(app, &mctx);
            if (ush_text_area_mouse_move(app->steer_editor, (px - L.steer_inner.x) * s, (py - L.steer_inner.y) * s,
                                         L.steer_inner.w * s, L.steer_inner.h * s, &ops)) {
                app->needs_redraw = true;
            }
            return;
        }
        if (app->active_action == ACTION_SCRUB_WAVEFORM) {
            apply_waveform_scrub(app, px);
            return;
        }
        if (app->active_action == ACTION_SLIDER_OPACITY || app->active_action == ACTION_SLIDER_SCALE ||
            app->active_action == ACTION_SLIDER_RADIUS) {
            apply_customizer_slider(app, app->active_action, px);
            return;
        }
        if (app->mode == FARI_MODE_SETTINGS && app->settings_tab == FARI_SETTINGS_TAB_STORAGE &&
            app->storage_arm_from_pointer && app->storage_clear_arm.armed != FARI_CLEAR_NONE) {
            fari_settings_header_layout SH =
                fari_layout_settings_header(app->skin, app->ui_scale, w, h, app->settings_tab, app->has_prev_mode,
                                            app->settings_sub != FARI_SETTINGS_SUB_NONE);
            fari_settings_storage_layout ST = fari_layout_settings_storage(app->skin, app->ui_scale, SH.body,
                                                                           &app->catalog, app->storage_clear_arm.armed);
            float max_s = fmaxf(0.0f, ST.content_h - SH.body.h);
            float sc = (ST.content_h > SH.body.h + 1.0f) ? fmaxf(0.0f, fminf(max_s, app->settings_scroll)) : 0.0f;
            float qy = py + sc;
            fari_rect armed_row = (app->storage_clear_arm.armed == FARI_CLEAR_AUDIO) ? ST.row_audio : ST.row_prep;
            if (!fari_rect_contains(armed_row, px, qy)) {
                (void)fari_clear_arm_disarm(&app->storage_clear_arm);
                app->storage_arm_from_pointer = false;
                app->needs_redraw = true;
            }
        }
        fari_hit_result hit = hit_test_app(app, w, h, px, py);
        if (hit.kind != app->hover_hit.kind || hit.item_index != app->hover_hit.item_index) {
            app->hover_hit = hit;
            if (hit.kind == FARI_HIT_CAST_NAME) {
                app->spoken.cast_focus = hit.item_index + 1;
            }
            app->needs_redraw = true;
        }
        update_cursor_shape(app, to_layer_cursor(cursor_hint_for_hit(app, hit.kind)));
        return;
    }

    if (ev->kind == USH_LAYER_POINTER_BUTTON && ev->pressed && ev->button != BTN_LEFT &&
        (app->active_action == ACTION_DRAG_SURFACE || app->active_action == ACTION_PENDING_CLICK_OR_DRAG)) {
        end_drag_safety(app);
        return;
    }

    if (ev->kind == USH_LAYER_POINTER_BUTTON && ev->button == BTN_LEFT) {
        if (!ev->pressed) {
            app->left_button_held = false;
            app->pointer_x = ev->x;
            app->pointer_y = ev->y;
            pointer_action prev_act = app->active_action;
            fari_hit_result pending_hit = app->pending_click_hit;
            app->active_action = ACTION_NONE;
            app->pending_click_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
            app->drag_dirty = false;

            if (prev_act == ACTION_PENDING_CLICK_OR_DRAG) {
                if (pending_hit.kind == FARI_HIT_TITLE) {
                    if (app->mode == FARI_MODE_PLAYBACK) {
                        morph_to_mode(app, FARI_MODE_NOWPLAYING);
                    } else if (app->mode == FARI_MODE_NOWPLAYING) {
                        morph_to_mode(app, FARI_MODE_PLAYBACK);
                    }
                }
            } else {
                if (prev_act == ACTION_TEXT_SELECT && app->editor != NULL) {
                    (void)ush_text_area_mouse_up(app->editor);
                }
                if (prev_act == ACTION_STEER_SELECT && app->steer_editor != NULL) {
                    (void)ush_text_area_mouse_up(app->steer_editor);
                }
                if (app->mode == FARI_MODE_COMPOSE) {
                    if (prev_act == ACTION_RESIZE_BOTTOM || prev_act == ACTION_RESIZE_CORNER) {
                        /* The floor is the card without the instruction line, which comes and goes. */
                        fari_compose_layout L = compose_layout(app, w, h);
                        float extra = (L.steer_box.h > 0.0f) ? L.route_picker.y - L.steer_box.y : 0.0f;
                        app->compose_floor_h = (uint32_t)lroundf(fmaxf(1.0f, (float)app->geom.height - extra));
                    } else if (prev_act == ACTION_RESIZE_RIGHT) {
                        compose_fit_height(app, true);
                    }
                }
                if (prev_act == ACTION_DRAG_SURFACE) {
                    (void)try_retarget_on_drag_release(app);
                    persist_ui_state(app);
                } else if (prev_act == ACTION_RESIZE_RIGHT || prev_act == ACTION_RESIZE_BOTTOM ||
                           prev_act == ACTION_RESIZE_CORNER) {
                    persist_ui_state(app);
                }
            }
            if (app->mode == FARI_MODE_SETTINGS && app->settings_tab == FARI_SETTINGS_TAB_STORAGE &&
            app->storage_arm_from_pointer && app->storage_clear_arm.armed != FARI_CLEAR_NONE) {
            fari_settings_header_layout SH =
                fari_layout_settings_header(app->skin, app->ui_scale, w, h, app->settings_tab, app->has_prev_mode,
                                            app->settings_sub != FARI_SETTINGS_SUB_NONE);
            fari_settings_storage_layout ST = fari_layout_settings_storage(app->skin, app->ui_scale, SH.body,
                                                                           &app->catalog, app->storage_clear_arm.armed);
            float max_s = fmaxf(0.0f, ST.content_h - SH.body.h);
            float sc = (ST.content_h > SH.body.h + 1.0f) ? fmaxf(0.0f, fminf(max_s, app->settings_scroll)) : 0.0f;
            float qy = py + sc;
            fari_rect armed_row = (app->storage_clear_arm.armed == FARI_CLEAR_AUDIO) ? ST.row_audio : ST.row_prep;
            if (!fari_rect_contains(armed_row, px, qy)) {
                (void)fari_clear_arm_disarm(&app->storage_clear_arm);
                app->storage_arm_from_pointer = false;
                app->needs_redraw = true;
            }
        }
        fari_hit_result hit = hit_test_app(app, w, h, px, py);
            update_cursor_shape(app, to_layer_cursor(cursor_hint_for_hit(app, hit.kind)));
            if (prev_act != ACTION_DRAG_SURFACE) {
                app->needs_redraw = true;
            }
            return;
        }

        if (app->active_action == ACTION_DRAG_SURFACE || app->active_action == ACTION_PENDING_CLICK_OR_DRAG) {
            end_drag_safety(app);
            return;
        }
        app->left_button_held = true;

        if (app->mode == FARI_MODE_SETTINGS && app->settings_tab == FARI_SETTINGS_TAB_STORAGE &&
            app->storage_arm_from_pointer && app->storage_clear_arm.armed != FARI_CLEAR_NONE) {
            fari_settings_header_layout SH =
                fari_layout_settings_header(app->skin, app->ui_scale, w, h, app->settings_tab, app->has_prev_mode,
                                            app->settings_sub != FARI_SETTINGS_SUB_NONE);
            fari_settings_storage_layout ST = fari_layout_settings_storage(app->skin, app->ui_scale, SH.body,
                                                                           &app->catalog, app->storage_clear_arm.armed);
            float max_s = fmaxf(0.0f, ST.content_h - SH.body.h);
            float sc = (ST.content_h > SH.body.h + 1.0f) ? fmaxf(0.0f, fminf(max_s, app->settings_scroll)) : 0.0f;
            float qy = py + sc;
            fari_rect armed_row = (app->storage_clear_arm.armed == FARI_CLEAR_AUDIO) ? ST.row_audio : ST.row_prep;
            if (!fari_rect_contains(armed_row, px, qy)) {
                (void)fari_clear_arm_disarm(&app->storage_clear_arm);
                app->storage_arm_from_pointer = false;
                app->needs_redraw = true;
            }
        }
        fari_hit_result hit = hit_test_app(app, w, h, px, py);
        if (app->settings_fallback_open && hit.kind != FARI_HIT_SETTINGS_FALLBACK_ROUTE &&
            hit.kind != FARI_HIT_SETTINGS_FALLBACK_ITEM && hit.kind != FARI_HIT_SETTINGS_FALLBACK_PANEL) {
            settings_close_fallback(app);
        }
        if (app->picker_open && hit.kind != FARI_HIT_ROUTE_ITEM && hit.kind != FARI_HIT_ROUTE_PICKER &&
            hit.kind != FARI_HIT_PICKER_SEARCH && hit.kind != FARI_HIT_PICKER_PANEL) {
            picker_set_open(app, false);
            if (hit.kind == FARI_HIT_NONE) {
                return;
            }
        }

        switch (hit.kind) {
        case FARI_HIT_DRAG:
            finish_morph(app);
            app->active_action = ACTION_DRAG_SURFACE;
            app->grab_local_x = ev->x;
            app->grab_local_y = ev->y;
            app->drag_dirty = false;
            update_cursor_shape(app, USH_LAYER_CURSOR_GRABBING);
            break;
        case FARI_HIT_RESIZE_RIGHT:
        case FARI_HIT_RESIZE_BOTTOM:
        case FARI_HIT_RESIZE_CORNER:
            app->active_action = (hit.kind == FARI_HIT_RESIZE_RIGHT)
                                     ? ACTION_RESIZE_RIGHT
                                     : ((hit.kind == FARI_HIT_RESIZE_BOTTOM) ? ACTION_RESIZE_BOTTOM : ACTION_RESIZE_CORNER);
            finish_morph(app);
            app->resize_start_w = app->geom.width;
            app->resize_start_h = app->geom.height;
            app->resize_start_x = ev->x;
            app->resize_start_y = ev->y;
            break;
        case FARI_HIT_TEXT_AREA:
            app->recent_focus = -1;
            if (app->editor != NULL) {
                fari_compose_layout L = compose_layout(app, w, h);
                float s = surface_scale_f(app);
                ush_text_measure_umber_ctx mctx = {0};
                ush_text_area_ops ops = build_editor_ops(app, &mctx);
                ush_text_area_set_focused(app->editor, true, mono_ms());
                (void)ush_text_area_mouse_down(app->editor, (px - L.text_inner.x) * s, (py - L.text_inner.y) * s,
                                               L.text_inner.w * s, L.text_inner.h * s,
                                               (app->active_mods & USH_MOD_SHIFT) != 0U, mono_ms(), &ops);
                app->active_action = ACTION_TEXT_SELECT;
                update_cursor_shape(app, USH_LAYER_CURSOR_TEXT);
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_STEER_TEXT:
            if (app->steer_editor != NULL) {
                fari_compose_layout L = compose_layout(app, w, h);
                float s = surface_scale_f(app);
                ush_text_measure_umber_ctx mctx = {0};
                ush_text_area_ops ops = build_editor_ops(app, &mctx);
                focus_steer(app, true);
                (void)ush_text_area_mouse_down(app->steer_editor, (px - L.steer_inner.x) * s,
                                               (py - L.steer_inner.y) * s, L.steer_inner.w * s, L.steer_inner.h * s,
                                               (app->active_mods & USH_MOD_SHIFT) != 0U, mono_ms(), &ops);
                app->active_action = ACTION_STEER_SELECT;
            }
            break;
        case FARI_HIT_BTN_TEXT_STEER:
            steer_set_open(app, !app->steer_open);
            break;
        case FARI_HIT_STEER_VOICE:
            voice_tray_set(app, !app->voice_tray);
            break;
        case FARI_HIT_STEER_WHO:
            choose_reading_who(app, hit.item_index);
            break;
        case FARI_HIT_STEER_ACCENT: {
            fari_accent_choices choices;
            accent_choices(app, &choices);
            if (hit.item_index >= 0 && (size_t)hit.item_index < choices.count) {
                choose_reading_accent(app, choices.items[hit.item_index].id);
            }
            break;
        }
        case FARI_HIT_STEER_TRAY:
            break;
        case FARI_HIT_STEER_CLEAR:
            steer_set_text(app, "");
            focus_steer(app, true);
            break;
        case FARI_HIT_VOICE_KEEP:
            heard_decide(app, HEARD_KEPT);
            break;
        case FARI_HIT_VOICE_AVOID:
            heard_decide(app, HEARD_AVOIDED);
            break;
        case FARI_HIT_VOICE_UNDO:
            heard_undo(app);
            break;
        case FARI_HIT_CAST_NAME:
            app->spoken.cast_focus = hit.item_index + 1;
            app->needs_redraw = true;
            break;
        case FARI_HIT_BTN_TEXT_PASTE:
            compose_paste_replace(app, w, h, (app->active_mods & USH_MOD_SHIFT) != 0U);
            break;
        case FARI_HIT_BTN_TEXT_SELECT_ALL:
            compose_select_all(app);
            break;
        case FARI_HIT_BTN_TEXT_CLEAR:
            compose_clear_text(app);
            break;
        case FARI_HIT_BTN_TEXT_GHOST:
            set_keep_nothing(app, !app->keep_nothing);
            break;
        case FARI_HIT_BTN_UNDO:
            undo_delete(app);
            break;
        case FARI_HIT_RECENT_DELETE:
            if (hit.item_index >= 0) {
                delete_recent_reading(app, (size_t)hit.item_index);
            }
            break;
        case FARI_HIT_BTN_FORGET:
            forget_current_reading(app);
            break;
        case FARI_HIT_BTN_SPEAK:
            submit_compose_speak(app);
            break;
        case FARI_HIT_BTN_REGION:
            if (app->capture.step != CAPTURE_NONE) {
                press_running_capture(app);
            } else {
                request_capture(app, (app->active_mods & USH_MOD_SHIFT) != 0U);
            }
            break;
        case FARI_HIT_BTN_SCROLL:
            request_scroll_on(app);
            break;
        case FARI_HIT_BTN_PICTURE:
            show_picture(app);
            break;
        case FARI_HIT_BTN_CUSTOMIZE:
            settings_switch_tab(app, FARI_SETTINGS_TAB_APPEARANCE);
            morph_to_mode(app, FARI_MODE_SETTINGS);
            break;
        case FARI_HIT_PREP_SETTINGS:
            settings_switch_tab(app, FARI_SETTINGS_TAB_PREP);
            morph_to_mode(app, FARI_MODE_SETTINGS);
            break;
        case FARI_HIT_RECENT_TOGGLE:
            recent_set_expanded(app, !app->recent_expanded);
            break;
        case FARI_HIT_RECENT_ROW:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->recent.count) {
                submit_recent_reading(app, (size_t)hit.item_index);
            }
            break;
        case FARI_HIT_BTN_BACK_PLAYBACK:
            if (app->has_audio) {
                morph_to_mode(app, FARI_MODE_PLAYBACK);
            }
            break;
        case FARI_HIT_ROUTE_PICKER:
            picker_toggle(app);
            break;
        case FARI_HIT_ROUTE_ITEM:
            if (hit.item_index >= 0) {
                picker_commit_item(app, (size_t)hit.item_index);
            }
            break;
        case FARI_HIT_PICKER_SEARCH:
        case FARI_HIT_PICKER_PANEL:
            break;
        case FARI_HIT_PREP_TOGGLE:
            if (active_prep_backend(app) != NULL) {
                app->prep_enabled = !app->prep_enabled;
                app->explicit_prep = false;
                if (app->prep_enabled) {
                    snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "%s",
                             active_prep_backend(app));
                } else {
                    snprintf(app->catalog.default_prep, sizeof app->catalog.default_prep, "none");
                }
                queue_settings_set(app, "prep.enabled", app->prep_enabled ? "true" : "false");
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_WAVEFORM:
            app->active_action = ACTION_SCRUB_WAVEFORM;
            apply_waveform_scrub(app, px);
            break;
        case FARI_HIT_BTN_PLAY_PAUSE:
            apply_toggle_pause(app);
            break;
        case FARI_HIT_BTN_SPEED_DEC:
            apply_speed(app, fari_speed_step(app->speed, -1), true);
            break;
        case FARI_HIT_BTN_SPEED_RESET:
            apply_speed(app, 1.0, true);
            break;
        case FARI_HIT_BTN_SPEED_INC:
            apply_speed(app, fari_speed_step(app->speed, 1), true);
            break;
        case FARI_HIT_BTN_SPEED_CYCLE:
            apply_speed(app, fari_speed_cycle(app->speed), true);
            break;
        case FARI_HIT_SEEK_BACK:
            apply_seek_rel(app, -5.0);
            break;
        case FARI_HIT_SEEK_FWD:
            apply_seek_rel(app, 5.0);
            break;
        case FARI_HIT_BTN_REPLAY:
            apply_replay(app);
            break;
        case FARI_HIT_BTN_COMPOSE:
        case FARI_HIT_BTN_NEW:
            morph_to_mode(app, FARI_MODE_COMPOSE);
            break;
        case FARI_HIT_TITLE: {
            double ox = 0.0;
            double oy = 0.0;
            presented_origin(app, &ox, &oy);
            app->active_action = ACTION_PENDING_CLICK_OR_DRAG;
            app->pending_click_hit = hit;
            app->press_x = ev->x + ox;
            app->press_y = ev->y + oy;
            app->grab_local_x = ev->x;
            app->grab_local_y = ev->y;
            app->drag_dirty = false;
            break;
        }
        case FARI_HIT_BTN_RETRY:
            retry_last_job(app);
            break;
        case FARI_HIT_BTN_BYPASS_COST:
            bypass_cost_and_retry(app);
            break;
        case FARI_HIT_BTN_ERROR_PRIVACY:
            settings_switch_tab(app, FARI_SETTINGS_TAB_PRIVACY);
            morph_to_mode(app, FARI_MODE_SETTINGS);
            break;
        case FARI_HIT_BTN_BACK_COMPOSE:
            handle_job_back_to_compose(app);
            break;
        case FARI_HIT_BTN_FINISH_CAPTURE:
            finish_active_capture(app);
            break;
        case FARI_HIT_SKIN:
            if (hit.item_index >= 0 && hit.item_index < (int32_t)FARI_SKIN_COUNT) {
                apply_skin_change(app, (fari_skin_id)hit.item_index, true);
            }
            break;
        case FARI_HIT_THEME_MODE:
            if (hit.item_index >= 0 &&
                player_appearance_set_theme_mode(&app->theme, (fari_theme_mode)hit.item_index)) {
                app->explicit_theme = false;
                sync_skin_state(app);
                (void)player_appearance_save(&app->theme);
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_ACCENT:
            if (hit.item_index == 0) {
                player_appearance_follow_skin_accent(&app->theme);
                sync_skin_state(app);
                (void)player_appearance_save(&app->theme);
                app->needs_redraw = true;
            } else if (hit.item_index > 0 &&
                       player_appearance_apply_accent(&app->theme, (uint32_t)(hit.item_index - 1))) {
                sync_skin_state(app);
                (void)player_appearance_save(&app->theme);
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SLIDER_OPACITY:
            app->active_action = ACTION_SLIDER_OPACITY;
            apply_customizer_slider(app, ACTION_SLIDER_OPACITY, px);
            break;
        case FARI_HIT_SLIDER_SCALE:
            app->active_action = ACTION_SLIDER_SCALE;
            apply_customizer_slider(app, ACTION_SLIDER_SCALE, px);
            break;
        case FARI_HIT_SLIDER_RADIUS:
            app->active_action = ACTION_SLIDER_RADIUS;
            apply_customizer_slider(app, ACTION_SLIDER_RADIUS, px);
            break;
        case FARI_HIT_BTN_RESET_DEFAULTS:
            reset_overlay_defaults(app);
            break;
        case FARI_HIT_BTN_BACK:
            if (app->mode == FARI_MODE_SETTINGS && app->settings_sub != FARI_SETTINGS_SUB_NONE) {
                settings_go_back_drill(app);
            } else if (app->has_prev_mode) {
                morph_to_mode(app, app->prev_mode);
            } else {
                morph_to_mode(app, app->has_audio ? FARI_MODE_PLAYBACK : FARI_MODE_COMPOSE);
            }
            break;
        case FARI_HIT_SETTINGS_OUTPUT:
            if (hit.item_index >= 0 && (size_t)hit.item_index <= app->picker_audio.list.count) {
                const char *id = hit.item_index == 0 ? "" : app->picker_audio.list.items[hit.item_index - 1].id;
                fari_ui_state_store next = app->state_store;
                snprintf(next.preferred_sink, sizeof next.preferred_sink, "%s", id);
                app->picker_audio.save_failed = !fari_ui_state_save(&next);
                if (!app->picker_audio.save_failed) {
                    app->state_store = next;
                }
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_TAB:
            if (hit.item_index >= 0 && hit.item_index < (int32_t)FARI_SETTINGS_TAB_COUNT) {
                settings_switch_tab(app, (fari_settings_tab)hit.item_index);
            }
            break;
        case FARI_HIT_SETTINGS_RESET:
            if (hit.item_index >= 0 && hit.item_index < (int32_t)FARI_SETKEY_COUNT) {
                const char *k = fari_setting_key_name((fari_setting_key_id)hit.item_index);
                if (k[0] != '\0') {
                    settings_do_unset(app, k);
                }
            }
            break;
        case FARI_HIT_SETTINGS_PREP_ENABLED:
            if (!fari_setting_origin_readonly(app->catalog.settings.prep_enabled.origin)) {
                bool next = !app->catalog.settings.prep_enabled.value;
                settings_do_set(app, "prep.enabled", next ? "true" : "false");
            }
            break;
        case FARI_HIT_SETTINGS_ENTRY_SELECT:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.prep_entry_count) {
                const fari_prep_entry *e = &app->catalog.prep_entries[hit.item_index];
                if (!e->enabled) {
                    settings_open_entry_detail(app, e->id);
                } else if (!fari_setting_origin_readonly(app->catalog.settings.prep_entry.origin) && !e->hidden &&
                           e->available) {
                    settings_do_set(app, "prep.entry", e->id);
                }
            }
            break;
        case FARI_HIT_SETTINGS_ENTRY_DETAIL:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.prep_entry_count) {
                settings_open_entry_detail(app, app->catalog.prep_entries[hit.item_index].id);
            }
            break;
        case FARI_HIT_SETTINGS_ENTRY_UNHIDE:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.prep_entry_count) {
                char key[192];
                snprintf(key, sizeof key, "prep_entries.%s.hidden", app->catalog.prep_entries[hit.item_index].id);
                settings_do_set(app, key, "false");
            }
            break;
        case FARI_HIT_SETTINGS_ADD_MODEL:
            settings_open_add_model(app);
            break;
        case FARI_HIT_SETTINGS_SHOW_HIDDEN:
            app->settings_show_hidden = !app->settings_show_hidden;
            app->settings_scroll = 0.0f;
            app->needs_redraw = true;
            break;
        case FARI_HIT_SETTINGS_PROVIDER:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY && app->settings_entry_id[0] != '\0') {
                if (hit.item_index < 0) {
                    settings_do_pin(app, app->settings_entry_id, "");
                } else if ((size_t)hit.item_index < app->providers.count) {
                    settings_do_pin(app, app->settings_entry_id, app->providers.items[hit.item_index].tag);
                }
            }
            break;
        case FARI_HIT_SETTINGS_EFFORT:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY && hit.item_index >= 0 && hit.item_index < 3) {
                int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
                if (ei >= 0 && strcmp(app->catalog.prep_entries[ei].origin, "custom") == 0) {
                    static const char *const efforts[3] = {"lowest", "low", "medium"};
                    char key[192];
                    snprintf(key, sizeof key, "prep_entries.%s.effort", app->catalog.prep_entries[ei].id);
                    settings_do_set(app, key, efforts[hit.item_index]);
                }
            }
            break;
        case FARI_HIT_SETTINGS_ENTRY_ENABLED:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
                int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
                if (ei >= 0) {
                    char key[192];
                    snprintf(key, sizeof key, "prep_entries.%s.enabled", app->catalog.prep_entries[ei].id);
                    settings_do_set(app, key, app->catalog.prep_entries[ei].enabled ? "false" : "true");
                }
            }
            break;
        case FARI_HIT_SETTINGS_USE_FALLBACK:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY &&
                !fari_setting_origin_readonly(app->catalog.settings.prep_fallback_entry.origin)) {
                const char *cur_fb = (app->catalog.settings.prep_fallback_entry.present)
                                         ? app->catalog.settings.prep_fallback_entry.value
                                         : app->catalog.prep_fallback_entry;
                bool is_fb = (strcmp(cur_fb, app->settings_entry_id) == 0);
                settings_do_set(app, "prep.fallback_entry", is_fb ? "" : app->settings_entry_id);
            }
            break;
        case FARI_HIT_SETTINGS_HIDE_ENTRY:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
                int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
                if (ei >= 0 && strcmp(app->catalog.prep_entries[ei].origin, "curated") == 0) {
                    char key[192];
                    snprintf(key, sizeof key, "prep_entries.%s.hidden", app->catalog.prep_entries[ei].id);
                    settings_do_set(app, key, app->catalog.prep_entries[ei].hidden ? "false" : "true");
                }
            }
            break;
        case FARI_HIT_SETTINGS_REMOVE_ENTRY:
            if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
                int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
                if (ei >= 0 && strcmp(app->catalog.prep_entries[ei].origin, "custom") == 0) {
                    char key[192];
                    snprintf(key, sizeof key, "prep_entries.%s", app->catalog.prep_entries[ei].id);
                    queue_settings_unset(app, key);
                    settings_switch_tab(app, FARI_SETTINGS_TAB_PREP);
                }
            }
            break;
        case FARI_HIT_SETTINGS_ADD_BACKEND:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.prep_count) {
                app->settings_add_backend = hit.item_index;
                app->settings_add_suggestion = 0;
                app->settings_scroll = 0.0f;
                if (app->add_model_editor != NULL) {
                    (void)ush_text_area_set_text(app->add_model_editor, "", 0U);
                    ush_text_area_set_focused(app->add_model_editor, true, mono_ms());
                }
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_ADD_SUGGESTION:
            if (hit.item_index >= 0 && app->settings_add_backend >= 0 &&
                (size_t)app->settings_add_backend < app->catalog.prep_count) {
                const fari_prep_item *be = &app->catalog.prep_items[app->settings_add_backend];
                if ((size_t)hit.item_index < be->model_count) {
                    app->settings_add_suggestion = hit.item_index;
                    if (app->add_model_editor != NULL) {
                        const char *mid = be->models[hit.item_index].id;
                        (void)ush_text_area_set_text(app->add_model_editor, mid, strlen(mid));
                    }
                    app->needs_redraw = true;
                }
            }
            break;
        case FARI_HIT_SETTINGS_ADD_MODEL_INPUT:
            if (app->add_model_editor != NULL) {
                ush_text_area_set_focused(app->add_model_editor, true, mono_ms());
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_ADD_EFFORT:
            if (hit.item_index >= 0 && hit.item_index < 3) {
                app->settings_add_effort = hit.item_index;
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_ADD_SUBMIT:
            settings_submit_add_model(app);
            break;
        case FARI_HIT_SETTINGS_FALLBACK_ROUTE:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_fallback_route.origin)) {
                if (app->settings_fallback_open) {
                    settings_close_fallback(app);
                } else {
                    app->settings_speech_scroll = app->settings_scroll;
                    app->settings_fallback_open = true;
                    app->settings_scroll = 0.0f;
                }
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_FALLBACK_ITEM:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_fallback_route.origin)) {
                if (hit.item_index < 0) {
                    settings_do_set(app, "speech.fallback_route", "");
                } else if ((size_t)hit.item_index < app->catalog.count) {
                    settings_do_set(app, "speech.fallback_route", app->catalog.items[hit.item_index].route);
                }
                settings_close_fallback(app);
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_SETTINGS_FALLBACK_PANEL:
            break;
        case FARI_HIT_SETTINGS_LOCAL_FALLBACK:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_local_fallback.origin)) {
                bool next = !app->catalog.settings.speech_local_fallback.value;
                settings_do_set(app, "speech.local_fallback", next ? "true" : "false");
            }
            break;
        case FARI_HIT_SETTINGS_EXPRESSION:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_expression.origin) &&
                hit.item_index >= 0 && hit.item_index < 3) {
                static const char *const expr_vals[3] = {"clean", "speakers", "directed"};
                settings_do_set(app, "speech.expression", expr_vals[hit.item_index]);
            }
            break;
        case FARI_HIT_SETTINGS_ACCENT: {
            char next[40];
            fari_accent_step(route_accents(app, compose_route(app)), app->catalog.voice_prefs.accent.value,
                             (hit.item_index == 0) ? -1 : 1, false, next, sizeof next);
            settings_do_set(app, "speech.accent", (next[0] != '\0') ? next : FARI_ACCENT_NATURAL);
            break;
        }
        case FARI_HIT_SETTINGS_FAMILY_ACCENT: {
            const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->per_model_family);
            if (fam != NULL) {
                const fari_voice_prefs *vp = &app->catalog.voice_prefs;
                char next[40];
                char key[64];
                fari_accent_step(route_accents(app, family_route(app, fam->id)),
                                 fari_voice_pref_find(vp->accents, vp->accent_count, fam->id),
                                 (hit.item_index == 0) ? -1 : 1, true, next, sizeof next);
                snprintf(key, sizeof key, "speech.accents.%s", fam->id);
                if (next[0] != '\0') {
                    settings_do_set(app, key, next);
                } else {
                    settings_do_unset(app, key);
                }
            }
            break;
        }
        case FARI_HIT_SETTINGS_VOICES_FAMILY:
            app->per_model_family = hit.item_index;
            app->needs_redraw = true;
            break;
        case FARI_HIT_SETTINGS_DEFAULT_VOICE:
            if (!app->catalog.voice_prefs.voices_readonly) {
                app->settings_speech_scroll = app->settings_scroll;
                app->settings_cast_family = (hit.item_index == 0) ? home_family(app) : app->per_model_family;
                settings_open_cast_speaker(app, FARI_DEFAULT_VOICE_SPEAKER);
            }
            break;
        case FARI_HIT_SETTINGS_VOICE_CHOICE:
            settings_choose_voices(app, (fari_voice_choice)hit.item_index);
            break;
        case FARI_HIT_SETTINGS_GENDER: {
            static const char *const genders[3] = {"", "female", "male"};
            const char *now = app->catalog.voice_prefs.gender.value;
            int at = (now[0] == 'f') ? 1 : ((now[0] == 'm') ? 2 : 0);
            settings_do_set(app, "speech.voice_gender", genders[(at + ((hit.item_index == 0) ? 2 : 1)) % 3]);
            break;
        }
        case FARI_HIT_SETTINGS_AVOIDED:
            app->show_avoided = !app->show_avoided;
            app->needs_redraw = true;
            break;
        case FARI_HIT_SETTINGS_PER_MODEL:
            app->show_per_model = !app->show_per_model;
            app->needs_redraw = true;
            break;
        case FARI_HIT_SETTINGS_ALLOW: {
            fari_voice_prefs *vp = &app->catalog.voice_prefs;
            if (hit.item_index >= 0 && (size_t)hit.item_index < vp->avoided_count) {
                fari_cast_family_voice v = vp->avoided[hit.item_index];
                const char *route = family_route(app, v.family);
                fari_voice_avoid_put(vp, v.family, v.voice, false);
                queue_settings_op(app, SETTINGS_OP_VOICE_ALLOW, v.voice, (route != NULL) ? route : compose_route(app));
                app->needs_redraw = true;
            }
            break;
        }
        case FARI_HIT_SETTINGS_CAST_OPEN:
            settings_open_cast(app, "");
            break;
        case FARI_HIT_SETTINGS_CAST_FAMILY:
            if (hit.item_index >= 0) {
                char fbuf[16];
                snprintf(fbuf, sizeof fbuf, "%d", (int)hit.item_index);
                settings_set_cast_family(app, fbuf);
            }
            break;
        case FARI_HIT_SETTINGS_CAST_SPEAKER:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.cast.last_speaker_count) {
                settings_open_cast_speaker(app, app->catalog.cast.last_speakers[hit.item_index].name);
            }
            break;
        case FARI_HIT_SETTINGS_CAST_PINNED_SPEAKER:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.cast.pin_count) {
                settings_open_cast_speaker(app, app->catalog.cast.pins[hit.item_index].speaker);
            }
            break;
        case FARI_HIT_SETTINGS_VOICE_PICK: {
            const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
            if (hit.item_index < 0) {
                settings_cast_pick_voice(app, "auto");
            } else if (fam != NULL && (size_t)hit.item_index < fam->voice_count) {
                settings_cast_pick_voice(app, fam->voices[hit.item_index].id);
            }
            break;
        }
        case FARI_HIT_SETTINGS_VOICE_PREVIEW: {
            const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
            if (fam != NULL && hit.item_index >= 0 && (size_t)hit.item_index < fam->voice_count) {
                settings_cast_preview_voice(app, fam->voices[hit.item_index].id);
            }
            break;
        }
        case FARI_HIT_SETTINGS_SOUND_EFFECTS:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_sound_effects.origin)) {
                bool next = !app->catalog.settings.speech_sound_effects.value;
                settings_do_set(app, "speech.sound_effects", next ? "true" : "false");
            }
            break;
        case FARI_HIT_SETTINGS_HORIZON_DEC:
        case FARI_HIT_SETTINGS_HORIZON_INC:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_horizon_seconds.origin)) {
                int dir = (hit.kind == FARI_HIT_SETTINGS_HORIZON_INC) ? 1 : -1;
                double next = fari_horizon_step(app->catalog.settings.speech_horizon_seconds.value, dir);
                char buf[32];
                snprintf(buf, sizeof buf, "%.0f", next);
                settings_do_set(app, "speech.horizon_seconds", buf);
            }
            break;
        case FARI_HIT_SETTINGS_IN_FLIGHT_DEC:
        case FARI_HIT_SETTINGS_IN_FLIGHT_INC:
            if (!fari_setting_origin_readonly(app->catalog.settings.speech_max_in_flight.origin)) {
                int dir = (hit.kind == FARI_HIT_SETTINGS_IN_FLIGHT_INC) ? 1 : -1;
                int32_t next = fari_in_flight_step(app->catalog.settings.speech_max_in_flight.value, dir);
                char buf[16];
                snprintf(buf, sizeof buf, "%d", (int)next);
                settings_do_set(app, "speech.max_in_flight", buf);
            }
            break;
        case FARI_HIT_SETTINGS_ZDR:
            if (!fari_setting_origin_readonly(app->catalog.settings.routing_zdr.origin)) {
                bool next = !app->catalog.settings.routing_zdr.value;
                settings_do_set(app, "routing.zdr", next ? "true" : "false");
            }
            break;
        case FARI_HIT_SETTINGS_TRAINING:
            if (!fari_setting_origin_readonly(app->catalog.settings.routing_training.origin)) {
                bool next = !app->catalog.settings.routing_training.value;
                settings_do_set(app, "routing.training", next ? "allow" : "forbid");
            }
            break;
        case FARI_HIT_SETTINGS_COST_DEC:
        case FARI_HIT_SETTINGS_COST_INC:
            if (!fari_setting_origin_readonly(app->catalog.settings.routing_max_cost_usd.origin)) {
                int dir = (hit.kind == FARI_HIT_SETTINGS_COST_INC) ? 1 : -1;
                double next = fari_cost_step(app->catalog.settings.routing_max_cost_usd.value, dir);
                char buf[32];
                snprintf(buf, sizeof buf, "%.2f", next);
                settings_do_set(app, "routing.max_cost_usd", buf);
            }
            break;
        case FARI_HIT_SETTINGS_KEY_ROW:
            if (hit.item_index >= 0 && (size_t)hit.item_index < app->catalog.key_count) {
                settings_open_key_detail(app, hit.item_index);
            }
            break;
        case FARI_HIT_SETTINGS_KEY_PASTE:
            app->settings_key_idx = resolve_settings_key_idx(app);
            key_action_paste_keyring(app);
            break;
        case FARI_HIT_SETTINGS_KEY_TIER:
            app->settings_key_idx = resolve_settings_key_idx(app);
            key_action_set_tier(app, hit.item_index);
            break;
        case FARI_HIT_SETTINGS_KEY_STORE_TAB:
            app->settings_key_store_tab = (hit.item_index == 1) ? FARI_KEY_STORE_RBW : FARI_KEY_STORE_PASS;
            app->settings_key_store_scroll = 0.0f;
            app->needs_redraw = true;
            break;
        case FARI_HIT_SETTINGS_KEY_STORE_ENTRY: {
            app->settings_key_idx = resolve_settings_key_idx(app);
            const key_browse_fetch *kb =
                &app->key_browse[app->settings_key_store_tab == FARI_KEY_STORE_RBW ? 1 : 0];
            if (hit.item_index >= 0 && (size_t)hit.item_index < kb->count) {
                key_action_bind_store_entry(app, app->settings_key_store_tab, kb->entries[hit.item_index].id);
            }
            break;
        }
        case FARI_HIT_SETTINGS_KEY_UNBIND:
            app->settings_key_idx = resolve_settings_key_idx(app);
            key_action_unbind(app);
            break;
        case FARI_HIT_SETTINGS_CAPTURE_THEN:
            if (!fari_setting_origin_readonly(app->catalog.settings.region_then.origin)) {
                settings_do_set(app, "region.then", hit.item_index == 1 ? "read" : "text");
            }
            break;
        case FARI_HIT_SETTINGS_CAPTURE_NEXT:
            if (!fari_setting_origin_readonly(app->catalog.settings.region_next.origin)) {
                settings_do_set(app, "region.next", hit.item_index == 1 ? "replace" : "add");
            }
            break;
        case FARI_HIT_SETTINGS_TEXT_READER:
            open_rotulus_settings();
            break;
        case FARI_HIT_SETTINGS_KEEP:
            if (!fari_setting_origin_readonly(app->catalog.settings.library_keep.origin) && hit.item_index >= 0 &&
                hit.item_index < 3) {
                settings_do_set(app, "library.keep", fari_keep_level_value(hit.item_index));
            }
            break;
        case FARI_HIT_SETTINGS_LOGS_KEEP:
            if (!fari_setting_origin_readonly(app->catalog.settings.logs_keep.origin)) {
                bool next = !app->catalog.settings.logs_keep.value;
                settings_do_set(app, "logs.keep", next ? "true" : "false");
            }
            break;
        case FARI_HIT_SETTINGS_CLEAR_AUDIO:
            storage_handle_clear_press(app, FARI_CLEAR_AUDIO, true);
            break;
        case FARI_HIT_SETTINGS_CLEAR_PREP:
            storage_handle_clear_press(app, FARI_CLEAR_PREP, true);
            break;
        case FARI_HIT_SETTINGS_PRUNE_TOGGLE:
            if (!fari_setting_origin_readonly(app->catalog.settings.library_prune_audio_days.origin)) {
                int32_t cur = app->catalog.settings.library_prune_audio_days.value;
                if (cur > 0) {
                    app->state_store.prune_audio_days_last = fari_prune_days_clamp(cur);
                    (void)fari_ui_state_save(&app->state_store);
                    settings_do_set(app, "library.prune_audio_days", "0");
                } else {
                    int32_t days = storage_prune_stepper_days(app);
                    char buf[16];
                    snprintf(buf, sizeof buf, "%d", (int)days);
                    settings_do_set(app, "library.prune_audio_days", buf);
                }
            }
            break;
        case FARI_HIT_SETTINGS_PRUNE_DEC:
        case FARI_HIT_SETTINGS_PRUNE_INC:
            if (!fari_setting_origin_readonly(app->catalog.settings.library_prune_audio_days.origin) &&
                app->catalog.settings.library_prune_audio_days.value > 0) {
                int dir = (hit.kind == FARI_HIT_SETTINGS_PRUNE_INC) ? 1 : -1;
                int32_t next = fari_prune_days_step(app->catalog.settings.library_prune_audio_days.value, dir);
                char buf[16];
                snprintf(buf, sizeof buf, "%d", (int)next);
                settings_do_set(app, "library.prune_audio_days", buf);
            }
            break;
        case FARI_HIT_BTN_CLOSE:
            if (app->capture.step != CAPTURE_NONE) {
                text_capture_undone(app);
            } else if (app->job.pid > 0 &&
                (app->job.state == FARI_JOB_CAPTURING ||
                 (job_is_region(app) && app->job.state == FARI_JOB_LOADING))) {
                scroll_offer_end(app);
                stop_supervised_job(app);
                return_unheard_reading(app);
                app->job.state = FARI_JOB_IDLE;
                app->job.stage[0] = '\0';
                app->job.error_class[0] = '\0';
                app->job.error_msg[0] = '\0';
                capture_back_to_compose(app);
            } else if (app->external_capture_pid > 0 && app->job.state == FARI_JOB_CAPTURING) {
                (void)kill(app->external_capture_pid, SIGTERM);
                app->external_capture_pid = 0;
                app->job.state = FARI_JOB_IDLE;
                app->job.stage[0] = '\0';
                morph_to_mode(app, FARI_MODE_COMPOSE);
            } else {
                dismiss_overlay(app);
            }
            break;
        case FARI_HIT_NONE:
        default:
            break;
        }
    }
}

static void voice_list_key(player_app *app, const ush_layer_key_event *ev) {
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
    int32_t cur = app->settings_voice_cursor;
    const char *voice = (fam != NULL && cur >= 0 && (size_t)cur < fam->voice_count) ? fam->voices[cur].id : NULL;
    int jump = (fam != NULL) ? (int)fam->voice_count + 1 : 1;
    char filter[FARI_PICKER_FILTER_BYTES];
    snprintf(filter, sizeof filter, "%s", app->settings_voice_filter);
    size_t len = strlen(filter);
    switch (ev->key) {
    case USH_KEY_UP:
        voice_list_move(app, -1);
        return;
    case USH_KEY_DOWN:
        voice_list_move(app, 1);
        return;
    case USH_KEY_PAGE_UP:
        voice_list_page(app, -1);
        return;
    case USH_KEY_PAGE_DOWN:
        voice_list_page(app, 1);
        return;
    case USH_KEY_HOME:
        voice_list_move(app, -jump - 1);
        return;
    case USH_KEY_END:
        voice_list_move(app, jump + 1);
        return;
    case USH_KEY_ENTER:
        if (voice != NULL) {
            settings_cast_pick_voice(app, voice);
        } else if (cur == FARI_VOICE_AUTO) {
            settings_cast_pick_voice(app, "auto");
        }
        return;
    case USH_KEY_SPACE:
        settings_cast_preview_voice(app, voice);
        return;
    case USH_KEY_DELETE:
        settings_cast_pick_voice(app, "auto");
        return;
    case USH_KEY_BACKSPACE:
        if (len > 0U) {
            filter[((ev->mods & USH_MOD_CTRL) != 0U) ? 0U : umber_grapheme_prev(filter, len, len)] = '\0';
            voice_list_set_filter(app, filter);
        }
        return;
    default:
        break;
    }
    if (ev->utf8_len > 0U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U &&
        (unsigned char)ev->utf8[0] >= 0x20U && ev->utf8[0] != 0x7f && len + ev->utf8_len < sizeof filter) {
        memcpy(filter + len, ev->utf8, ev->utf8_len);
        filter[len + ev->utf8_len] = '\0';
        voice_list_set_filter(app, filter);
    }
}

/* The reader may have been changed in another window, unless the question was only just asked. */
static void text_reader_refocused(player_app *app) {
    enum { JUST_ASKED_MS = 500 };
    text_reader_row *r = &app->text_reader;
    r->wanted = r->wanted || (r->was_open && mono_ms() >= r->asked_ms + (uint64_t)JUST_ASKED_MS);
}

static void on_overlay_key(void *user_data, const ush_layer_key_event *ev) {
    player_app *app = user_data;
    if (ev->kind == USH_LAYER_KEY_ENTER) {
        text_reader_refocused(app);
        if (app->editor != NULL && app->mode == FARI_MODE_COMPOSE) {
            focus_steer(app, app->steer_refocus && app->steer_open);
        }
        return;
    }
    if (ev->kind == USH_LAYER_KEY_LEAVE) {
        app->active_mods = 0U;
        app->steer_refocus = steer_has_focus(app);
        if (app->steer_editor != NULL) {
            ush_text_area_set_focused(app->steer_editor, false, mono_ms());
        }
        if (app->editor != NULL) {
            ush_text_area_set_focused(app->editor, false, mono_ms());
            app->needs_redraw = true;
        }
        return;
    }
    app->active_mods = ev->mods;
    if (!ev->pressed) {
        return;
    }

    if (ev->key == USH_KEY_ESCAPE) {
        if (app->mode == FARI_MODE_COMPOSE) {
            if (app->picker_open) {
                picker_set_open(app, false);
            } else if (app->capture.step != CAPTURE_NONE) {
                text_capture_undone(app);
            } else if (app->voice_tray) {
                voice_tray_set(app, false);
            } else if (steer_has_focus(app)) {
                steer_set_open(app, false);
            } else if (app->recent.count > 0U && app->recent_expanded) {
                recent_set_expanded(app, false);
            } else if (app->has_audio) {
                morph_to_mode(app, FARI_MODE_PLAYBACK);
            } else {
                dismiss_overlay(app);
            }
        } else if (app->mode == FARI_MODE_SETTINGS) {
            if (app->settings_tab == FARI_SETTINGS_TAB_STORAGE && fari_clear_arm_disarm(&app->storage_clear_arm)) {
                app->storage_arm_from_pointer = false;
                app->needs_redraw = true;
            } else if (app->settings_fallback_open) {
                settings_close_fallback(app);
            } else if (voice_list_open(app) && app->settings_voice_filter[0] != '\0') {
                voice_list_set_filter(app, "");
            } else if (app->settings_sub != FARI_SETTINGS_SUB_NONE) {
                settings_go_back_drill(app);
            } else if (app->has_prev_mode) {
                morph_to_mode(app, app->prev_mode);
            } else {
                dismiss_overlay(app);
            }
        } else if (app->mode == FARI_MODE_NOWPLAYING) {
            morph_to_mode(app, FARI_MODE_PLAYBACK);
        }
        return;
    }

    if (app->mode == FARI_MODE_SETTINGS) {
        if ((ev->mods & USH_MOD_CTRL) != 0U && ev->utf8_len == 1U && ev->utf8[0] >= '1' && ev->utf8[0] <= '5') {
            settings_switch_tab(app, (fari_settings_tab)(ev->utf8[0] - '1'));
            return;
        }
        if (app->settings_tab == FARI_SETTINGS_TAB_STORAGE) {
            if (ev->key == USH_KEY_UP || ev->key == USH_KEY_DOWN || ev->key == USH_KEY_TAB) {
                fari_clear_target next_t =
                    (app->storage_kbd_target == FARI_CLEAR_AUDIO) ? FARI_CLEAR_PREP : FARI_CLEAR_AUDIO;
                app->storage_kbd_target = next_t;
                if (fari_clear_arm_disarm(&app->storage_clear_arm)) {
                    app->storage_arm_from_pointer = false;
                }
                app->needs_redraw = true;
                return;
            }
            if (ev->key == USH_KEY_ENTER || ev->key == USH_KEY_SPACE) {
                fari_clear_target t = FARI_CLEAR_NONE;
                if (fari_clear_arm_is_armed(&app->storage_clear_arm, app->storage_clear_arm.armed, mono_ms())) {
                    t = app->storage_clear_arm.armed;
                } else if (app->hover_hit.kind == FARI_HIT_SETTINGS_CLEAR_AUDIO) {
                    t = FARI_CLEAR_AUDIO;
                } else if (app->hover_hit.kind == FARI_HIT_SETTINGS_CLEAR_PREP) {
                    t = FARI_CLEAR_PREP;
                } else if (app->storage_kbd_target != FARI_CLEAR_NONE) {
                    t = app->storage_kbd_target;
                } else if (app->storage.has_data && app->storage.info.audio_cache_bytes > 0ULL) {
                    t = FARI_CLEAR_AUDIO;
                } else if (app->storage.has_data && app->storage.info.prep_cache_bytes > 0ULL) {
                    t = FARI_CLEAR_PREP;
                }
                if (t != FARI_CLEAR_NONE) {
                    storage_handle_clear_press(app, t, false);
                }
                return;
            }
        }
        if (voice_list_open(app)) {
            voice_list_key(app, ev);
            return;
        }
        if (app->settings_tab == FARI_SETTINGS_TAB_PREP && app->settings_sub == FARI_SETTINGS_SUB_ADD &&
            app->add_model_editor != NULL && ush_text_area_is_focused(app->add_model_editor)) {
            if (ev->key == USH_KEY_ENTER) {
                settings_submit_add_model(app);
                return;
            }
            sync_skin_state(app);
            fari_settings_header_layout H = fari_layout_settings_header(
                app->skin, app->ui_scale, (float)app->geom.width, (float)app->geom.height, app->settings_tab,
                app->has_prev_mode, true);
            fari_settings_add_layout A =
                fari_layout_settings_add(app->skin, app->ui_scale, H.body, &app->catalog, app->settings_add_backend);
            float ds = surface_scale_f(app);
            ush_text_measure_umber_ctx mctx = {0};
            ush_text_area_ops ops = build_editor_ops(app, &mctx);
            bool changed = false;
            ush_key_event kev = {.key = ev->key, .mods = ev->mods};
            bool handled = false;
            if (ev->key != USH_KEY_NONE) {
                handled = ush_text_area_handle_key(app->add_model_editor, kev, &app->clip_ops, mono_ms(),
                                                   A.model_input_inner.w * ds, A.model_input_inner.h * ds, &ops,
                                                   &changed);
            }
            if (!handled && ev->utf8_len > 0U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U &&
                ev->utf8[0] != '\n' && ev->utf8[0] != '\r') {
                (void)ush_text_area_insert_utf8(app->add_model_editor, ev->utf8, ev->utf8_len, mono_ms(),
                                                A.model_input_inner.w * ds, A.model_input_inner.h * ds, &ops, &changed);
                handled = true;
            }
            if (handled || changed) {
                app->needs_redraw = true;
            }
            return;
        }
        return;
    }

    if (app->mode == FARI_MODE_NOWPLAYING) {
        if (ev->key == USH_KEY_SPACE) {
            apply_toggle_pause(app);
        } else if (ev->key == USH_KEY_LEFT && app->has_audio) {
            apply_seek_rel(app, -5.0);
        } else if (ev->key == USH_KEY_RIGHT && app->has_audio) {
            apply_seek_rel(app, 5.0);
        } else if (ev->utf8_len == 1U && ev->utf8[0] == '[') {
            apply_speed(app, fari_speed_step(app->speed, -1), true);
        } else if (ev->utf8_len == 1U && ev->utf8[0] == ']') {
            apply_speed(app, fari_speed_step(app->speed, 1), true);
        } else if (ev->key == USH_KEY_TAB) {
            heard_step(app, ((ev->mods & USH_MOD_SHIFT) != 0U) ? -1 : 1);
        } else if (ev->utf8_len == 1U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U) {
            if (ev->utf8[0] == 'k') {
                heard_decide(app, HEARD_KEPT);
            } else if (ev->utf8[0] == 'x') {
                heard_decide(app, HEARD_AVOIDED);
            } else if (ev->utf8[0] == 'u') {
                heard_undo(app);
            } else if (ev->utf8[0] == 's') {
                request_scroll_on(app);
            }
        }
        return;
    }

    if (app->mode == FARI_MODE_COMPOSE && app->picker_open) {
        if (ev->key == USH_KEY_DOWN) {
            picker_move_cursor(app, 1);
            return;
        }
        if (ev->key == USH_KEY_UP) {
            picker_move_cursor(app, -1);
            return;
        }
        if (ev->key == USH_KEY_PAGE_DOWN) {
            picker_move_cursor(app, 5);
            return;
        }
        if (ev->key == USH_KEY_PAGE_UP) {
            picker_move_cursor(app, -5);
            return;
        }
        if (ev->key == USH_KEY_HOME && app->picker_model.item_count > 0U) {
            for (size_t i = 0U; i < app->picker_model.count; ++i) {
                if (app->picker_model.entries[i].kind == FARI_PICKER_ITEM) {
                    app->picker_cursor = i;
                    picker_ensure_cursor_visible(app);
                    app->needs_redraw = true;
                    break;
                }
            }
            return;
        }
        if (ev->key == USH_KEY_END && app->picker_model.item_count > 0U) {
            for (size_t i = app->picker_model.count; i > 0U; --i) {
                if (app->picker_model.entries[i - 1U].kind == FARI_PICKER_ITEM) {
                    app->picker_cursor = i - 1U;
                    picker_ensure_cursor_visible(app);
                    app->needs_redraw = true;
                    break;
                }
            }
            return;
        }
        bool on_item = app->picker_cursor < app->picker_model.count &&
                       app->picker_model.entries[app->picker_cursor].kind == FARI_PICKER_ITEM;
        size_t cursor_index = on_item ? (size_t)app->picker_model.entries[app->picker_cursor].index : 0U;
        if (ev->key == USH_KEY_ENTER) {
            if (on_item) {
                picker_commit_item(app, cursor_index);
            } else {
                picker_set_open(app, false);
            }
            return;
        }
        if (ev->key == USH_KEY_BACKSPACE) {
            size_t len = strlen(app->picker_filter);
            if (len > 0U) {
                size_t prev = ((ev->mods & USH_MOD_CTRL) != 0U) ? 0U : umber_grapheme_prev(app->picker_filter, len, len);
                app->picker_filter[prev] = '\0';
                picker_rebuild(app, false);
            }
            return;
        }
        if (ev->utf8_len > 0U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U &&
            (unsigned char)ev->utf8[0] >= 0x20U) {
            size_t len = strlen(app->picker_filter);
            if (len + ev->utf8_len < sizeof app->picker_filter) {
                memcpy(app->picker_filter + len, ev->utf8, ev->utf8_len);
                app->picker_filter[len + ev->utf8_len] = '\0';
                picker_rebuild(app, false);
            }
            return;
        }
        return;
    }

    if (app->mode == FARI_MODE_COMPOSE && app->editor != NULL) {
        if (ev->key == USH_KEY_ENTER && (ev->mods & USH_MOD_CTRL) != 0U) {
            submit_compose_speak(app);
            return;
        }
        if ((ev->mods & USH_MOD_CTRL) != 0U && ev->utf8_len == 1U && (ev->utf8[0] == 'k' || ev->utf8[0] == 'K')) {
            picker_toggle(app);
            return;
        }
        sync_skin_state(app);
        if (is_steer_shortcut(ev)) {
            steer_set_open(app, !steer_has_focus(app));
            return;
        }
        if (steer_has_focus(app) && steer_handle_key(app, ev)) {
            return;
        }
        if (app->steer_open && ev->key == USH_KEY_TAB && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT)) == 0U) {
            focus_steer(app, true);
            return;
        }
        fari_compose_layout L = compose_layout(app, (float)app->geom.width, (float)app->geom.height);
        if (L.recent_visible && L.recent_expanded && L.recent_shown > 0U &&
            (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U) {
            if (app->recent_focus >= 0) {
                if (ev->key == USH_KEY_DOWN) {
                    app->recent_focus = fari_recent_focus_move(app->recent_focus, L.recent_shown, 1);
                    app->needs_redraw = true;
                    return;
                }
                if (ev->key == USH_KEY_UP) {
                    app->recent_focus = fari_recent_focus_move(app->recent_focus, L.recent_shown, -1);
                    if (app->recent_focus < 0) {
                        ush_text_area_set_focused(app->editor, true, mono_ms());
                    }
                    app->needs_redraw = true;
                    return;
                }
                if (ev->key == USH_KEY_ENTER) {
                    size_t idx = (size_t)app->recent_focus;
                    if (idx < app->recent.count) {
                        submit_recent_reading(app, idx);
                    }
                    return;
                }
                if (ev->key == USH_KEY_DELETE) {
                    delete_recent_reading(app, (size_t)app->recent_focus);
                    if (app->recent_focus < 0) {
                        ush_text_area_set_focused(app->editor, true, mono_ms());
                    }
                    return;
                }
                /* Any other key returns focus to the editor and is handled below. */
                app->recent_focus = -1;
                ush_text_area_set_focused(app->editor, true, mono_ms());
            } else if (ev->key == USH_KEY_DOWN && (ev->mods & USH_MOD_SHIFT) == 0U) {
                float s_chk = surface_scale_f(app);
                ush_text_measure_umber_ctx mctx_chk = {0};
                ush_text_area_ops ops_chk = build_editor_ops(app, &mctx_chk);
                ush_text_view tv_chk = ush_text_area_text(app->editor);
                ush_rect cr_before = {0};
                bool had_cr = ush_text_area_caret_rect(app->editor, L.text_inner.w * s_chk, &ops_chk, &cr_before);
                if (tv_chk.len == 0U) {
                    app->recent_focus = fari_recent_focus_move(-1, L.recent_shown, 1);
                    ush_text_area_set_focused(app->editor, false, mono_ms());
                    app->needs_redraw = true;
                    return;
                }
                bool changed_down = false;
                ush_key_event kev_down = {.key = ev->key, .mods = ev->mods};
                (void)ush_text_area_handle_key(app->editor, kev_down, &app->clip_ops, mono_ms(),
                                               L.text_inner.w * s_chk, L.text_inner.h * s_chk, &ops_chk, &changed_down);
                ush_rect cr_after = {0};
                bool has_after = ush_text_area_caret_rect(app->editor, L.text_inner.w * s_chk, &ops_chk, &cr_after);
                if (had_cr && has_after && fabsf(cr_after.y - cr_before.y) < 0.5f &&
                    fabsf(cr_after.x - cr_before.x) < 0.5f) {
                    app->recent_focus = fari_recent_focus_move(-1, L.recent_shown, 1);
                    ush_text_area_set_focused(app->editor, false, mono_ms());
                }
                app->needs_redraw = true;
                return;
            }
        }
        float s = surface_scale_f(app);
        ush_text_measure_umber_ctx mctx = {0};
        ush_text_area_ops ops = build_editor_ops(app, &mctx);
        bool changed = false;
        ush_key_event kev = {.key = ev->key, .mods = ev->mods};
        bool handled = false;
        if (ev->key != USH_KEY_NONE) {
            handled = ush_text_area_handle_key(app->editor, kev, &app->clip_ops, mono_ms(), L.text_inner.w * s,
                                               L.text_inner.h * s, &ops, &changed);
        }
        if (!handled && ev->utf8_len > 0U && (ev->mods & (USH_MOD_CTRL | USH_MOD_ALT | USH_MOD_SUPER)) == 0U) {
            (void)ush_text_area_insert_utf8(app->editor, ev->utf8, ev->utf8_len, mono_ms(), L.text_inner.w * s,
                                            L.text_inner.h * s, &ops, &changed);
            handled = true;
        }
        if (changed) {
            compose_fit_height(app, true);
        }
        if (handled || changed) {
            app->needs_redraw = true;
        }
    }
}

/* Offscreen input: the same callbacks a compositor would call. SPEC is a key name or one character, after
 * any of "ctrl+", "alt+" and "shift+". */
static void offscreen_send_key(player_app *app, const char *spec) {
    static const struct {
        const char *name;
        ush_key key;
    } names[] = {{"escape", USH_KEY_ESCAPE}, {"enter", USH_KEY_ENTER}, {"tab", USH_KEY_TAB},
                 {"up", USH_KEY_UP},         {"down", USH_KEY_DOWN},   {"backspace", USH_KEY_BACKSPACE},
                 {"left", USH_KEY_LEFT},     {"right", USH_KEY_RIGHT}, {"space", USH_KEY_SPACE},
                 {"z", USH_KEY_Z}};
    ush_layer_key_event ev = {.kind = USH_LAYER_KEY_KEY, .key = USH_KEY_NONE, .pressed = true};
    for (const char *plus = strchr(spec, '+'); plus != NULL && plus[1] != '\0'; plus = strchr(spec, '+')) {
        ev.mods |= (spec[0] == 'c') ? USH_MOD_CTRL : ((spec[0] == 'a') ? USH_MOD_ALT : USH_MOD_SHIFT);
        spec = plus + 1;
    }
    for (size_t i = 0U; i < sizeof names / sizeof names[0]; ++i) {
        if (strcmp(spec, names[i].name) == 0) {
            ev.key = names[i].key;
        }
    }
    if (spec[1] == '\0') {
        ev.utf8[0] = spec[0];
        ev.utf8_len = 1U;
    }
    on_overlay_key(app, &ev);
}

/* Moves the pointer to "X,Y" on the card, in logical pixels, and clicks there when PRESS is set. */
static void offscreen_point(player_app *app, const char *spec, bool press) {
    char *end = NULL;
    float x = strtof(spec, &end);
    float y = (*end == ',') ? strtof(end + 1, NULL) : 0.0f;
    ush_layer_pointer_event ev = {.kind = USH_LAYER_POINTER_MOTION,
                                  .x = (double)(x + app->card_ox),
                                  .y = (double)(y + app->card_oy)};
    on_overlay_pointer(app, &ev);
    if (!press) {
        return;
    }
    ev.kind = USH_LAYER_POINTER_BUTTON;
    ev.button = BTN_LEFT;
    ev.pressed = true;
    on_overlay_pointer(app, &ev);
    ev.pressed = false;
    on_overlay_pointer(app, &ev);
}

/* --- Drawing helpers (umber CPU/GPU command list) --- */

static const char *arena_copy(draw_ctx *d, const char *src, size_t len) {
    if (src == NULL || len == 0U) {
        return NULL;
    }
    if (d->text_used + len + 1U > sizeof d->text_arena) {
        return NULL;
    }
    char *dst = d->text_arena + d->text_used;
    memcpy(dst, src, len);
    dst[len] = '\0';
    d->text_used += len + 1U;
    return dst;
}

static uint32_t pack_ui_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    return (uint32_t)r | ((uint32_t)g << 8U) | ((uint32_t)b << 16U) | ((uint32_t)a << 24U);
}

static uint32_t blend_alpha(uint32_t rgba, uint8_t alpha) {
    return (rgba & 0x00FFFFFFU) | ((uint32_t)alpha << 24U);
}

static uint32_t dim_rgba(uint32_t rgba, uint8_t factor) {
    uint32_t a = (rgba >> 24U) & 0xFFU;
    uint32_t na = (a * (uint32_t)factor) / 255U;
    return (rgba & 0x00FFFFFFU) | (na << 24U);
}

static uint32_t mix_argb(uint32_t a, uint32_t b, float t) {
    float c = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
    uint32_t out = 0U;
    for (uint32_t shift = 0U; shift < 32U; shift += 8U) {
        float x = (float)((a >> shift) & 0xFFU);
        float y = (float)((b >> shift) & 0xFFU);
        out |= ((uint32_t)lroundf(x + (y - x) * c) & 0xFFU) << shift;
    }
    return out;
}

/* The dropdown's child surface gets no compositor blur behind it, so its fill is opaque to keep
 * the expanded chip (over the card) and the dropdown panel (over the backdrop) identical. */
static uint32_t menu_solid_fill(uint32_t fill) {
    return (fill & 0x00FFFFFFU) | 0xFF000000U;
}

static uint32_t brighten_hover(uint32_t fill, bool dark) {
    if ((fill >> 24U) == 0U) {
        return dark ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x16U) : pack_ui_rgba(0x00U, 0x00U, 0x00U, 0x0CU);
    }
    uint32_t a = (fill >> 24U) & 0xFFU;
    uint32_t r = fill & 0xFFU;
    uint32_t g = (fill >> 8U) & 0xFFU;
    uint32_t b = (fill >> 16U) & 0xFFU;
    if (a < 220U) {
        a = (a + 28U <= 255U) ? (a + 28U) : 255U;
        return r | (g << 8U) | (b << 16U) | (a << 24U);
    }
    int delta = dark ? 14 : -10;
    int nr = (int)r + delta;
    int ng = (int)g + delta;
    int nb = (int)b + delta;
    r = (uint32_t)((nr < 0) ? 0 : ((nr > 255) ? 255 : nr));
    g = (uint32_t)((ng < 0) ? 0 : ((ng > 255) ? 255 : ng));
    b = (uint32_t)((nb < 0) ? 0 : ((nb > 255) ? 255 : nb));
    return r | (g << 8U) | (b << 16U) | (a << 24U);
}

static float resolve_rad(fari_rect r, float radius) {
    float half = fminf(r.w, r.h) * 0.5f;
    if (radius < 0.0f) {
        return half;
    }
    return (radius > half) ? half : radius;
}

static fari_rect rect_intersect(fari_rect a, fari_rect b) {
    float x0 = fmaxf(a.x, b.x);
    float y0 = fmaxf(a.y, b.y);
    float x1 = fminf(a.x + a.w, b.x + b.w);
    float y1 = fminf(a.y + a.h, b.y + b.h);
    if (x1 <= x0 || y1 <= y0) {
        return (fari_rect){x0, y0, 0.0f, 0.0f};
    }
    return (fari_rect){x0, y0, x1 - x0, y1 - y0};
}

static uint16_t push_clip(draw_ctx *d, fari_rect r) {
    if (d->clip_count >= (uint32_t)MAX_DRAW_CLIPS) {
        return 0U;
    }
    if (d->has_frame_clip) {
        r = rect_intersect(r, d->frame_clip);
    }
    int32_t *slot = &d->clips[d->clip_count * 4U];
    if (r.w <= 0.0f || r.h <= 0.0f) {
        slot[0] = 0;
        slot[1] = 0;
        slot[2] = 0;
        slot[3] = 0;
    } else {
        umber_snap_clip(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y, slot);
    }
    d->clip_count += 1U;
    return (uint16_t)d->clip_count;
}

static void push_fill_radii(draw_ctx *d, fari_rect r, const float radii[4], uint32_t colour, uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f || (colour >> 24U) == 0U) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float ts = d->text_scale;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_FILL,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {radii[0] * ts, radii[1] * ts, radii[2] * ts, radii[3] * ts},
        .colour = colour,
    };
}

static void push_fill(draw_ctx *d, fari_rect r, float radius, uint32_t colour, uint16_t clip) {
    float rr = resolve_rad(r, radius);
    float radii[4] = {rr, rr, rr, rr};
    push_fill_radii(d, r, radii, colour, clip);
}

static void push_gradient(draw_ctx *d, fari_rect r, float radius, uint32_t c1, uint32_t c2, float angle_deg,
                          uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f) {
        return;
    }
    if (c1 == c2) {
        push_fill(d, r, radius, c1, clip);
        return;
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float rad = resolve_rad(r, radius) * d->text_scale;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_GRADIENT,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = c1,
        .colour2 = c2,
        .p = {angle_deg, 0.0f, 0.0f, 0.0f},
    };
}

static void push_border(draw_ctx *d, fari_rect r, float radius, float width_px, uint32_t colour, uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f || (colour >> 24U) == 0U ||
        width_px <= 0.0f) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float ts = d->text_scale;
    float rad = resolve_rad(r, radius) * ts;
    float bw = fmaxf(1.0f, width_px * ts);
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_BORDER,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = colour,
        .p = {bw, 0.0f, (float)UMBER_BORDER_FLAT, 0.0f},
    };
}

static void push_specular_border(draw_ctx *d, fari_rect r, float radius, float width_px, uint32_t hi, uint32_t lo,
                                 float angle_deg, float tail, uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f || (hi >> 24U) == 0U || width_px <= 0.0f) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float ts = d->text_scale;
    float rad = resolve_rad(r, radius) * ts;
    float bw = fmaxf(1.0f, width_px * ts);
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_BORDER,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = hi,
        .colour2 = lo,
        .p = {bw, angle_deg, (float)UMBER_BORDER_SPECULAR, tail},
    };
}

/* Clears what the frame drew so far inside R. */
static void push_punch(draw_ctx *d, fari_rect r, float radius) {
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float rad = resolve_rad(r, radius) * d->text_scale;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_PUNCH,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = 0xFFFFFFFFU,
    };
}

static void push_shadow(draw_ctx *d, fari_rect r, float radius, float blur_px, float off_y, uint32_t colour,
                        uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f || (colour >> 24U) == 0U ||
        blur_px <= 0.0f) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + off_y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float ts = d->text_scale;
    float rad = resolve_rad(r, radius) * ts;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_SHADOW,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = colour,
        .p = {blur_px * ts, 0.0f, 0.0f, 0.0f},
    };
}

/* Anti-aliased diagonal stroke rendered with overlapping round dots (works identically on umber_cpu and GPU). */
/* Device-space box with fractional edges and no snapping; the rasterizer covers fractional edges
 * exactly, so strips one device pixel wide build antialiased strokes and shapes. */
static void push_device_box(draw_ctx *d, float x0, float y0, float x1, float y1, float radius, uint32_t colour,
                            uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || x1 <= x0 || y1 <= y0) {
        return;
    }
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_FILL,
        .clip = clip,
        .x = x0,
        .y = y0,
        .w = x1 - x0,
        .h = y1 - y0,
        .radii = {radius, radius, radius, radius},
        .colour = colour,
    };
}

/* Straight stroke with round caps, in logical coordinates. */
static void draw_line_seg(draw_ctx *d, float x0, float y0, float x1, float y1, float thick, uint32_t colour,
                          uint16_t clip) {
    if ((colour >> 24U) == 0U || thick <= 0.0f) {
        return;
    }
    float ax = (x0 + d->ox) * d->scale_x;
    float ay = (y0 + d->oy) * d->scale_y;
    float bx = (x1 + d->ox) * d->scale_x;
    float by = (y1 + d->oy) * d->scale_y;
    float t = thick * 0.5f * (d->scale_x + d->scale_y);
    float r = t * 0.5f;
    float dx = bx - ax;
    float dy = by - ay;
    float len = hypotf(dx, dy);
    if (len > 0.01f) {
        bool horizontal = fabsf(dx) >= fabsf(dy);
        float lo = horizontal ? fminf(ax, bx) : fminf(ay, by);
        float hi = horizontal ? fmaxf(ax, bx) : fmaxf(ay, by);
        float span = horizontal ? dx : dy;
        float half = r * len / fabsf(span);
        for (float c = floorf(lo); c < hi && d->count < (uint32_t)MAX_DRAW_CMDS; c += 1.0f) {
            float c0 = fmaxf(c, lo);
            float c1 = fminf(c + 1.0f, hi);
            float mid = 0.5f * (c0 + c1);
            if (horizontal) {
                float yc = ay + (mid - ax) * dy / dx;
                push_device_box(d, c0, yc - half, c1, yc + half, 0.0f, colour, clip);
            } else {
                float xc = ax + (mid - ay) * dx / dy;
                push_device_box(d, xc - half, c0, xc + half, c1, 0.0f, colour, clip);
            }
        }
    }
    push_device_box(d, ax - r, ay - r, ax + r, ay + r, r, colour, clip);
    push_device_box(d, bx - r, by - r, bx + r, by + r, r, colour, clip);
}

static float measure_text_logical_w(const player_app *app, const draw_ctx *d, const char *str, fari_font font) {
    if (str == NULL || str[0] == '\0') {
        return 0.0f;
    }
    float px_size = snap_font_px(font.size * app->ui_scale, d->text_scale);
    uint32_t fam = skin_font_family(app, font.role);
    if (d->g != NULL) {
        umber_extent ext = umber_measure(d->g, str, (uint32_t)strlen(str), px_size, (int)font.weight, fam, 0.0f, NULL,
                                         0U);
        if (ext.width > 0.0f && d->scale_x > 0.0f) {
            return ext.width / d->scale_x;
        }
    }
    return font.size * app->ui_scale * 0.58f * (float)strlen(str);
}

/* align_h: 0 = left, 1 = center, 2 = right. Returns drawn logical width. */
static float push_text_font_ex(const player_app *app, draw_ctx *d, fari_rect box, const char *str, fari_font font,
                               uint32_t colour, uint16_t clip, int align_h, bool center_y, bool pen_on_edge) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || str == NULL || str[0] == '\0' || (colour >> 24U) == 0U) {
        return 0.0f;
    }
    umber_rect sb = umber_snap_rect(box.x + d->ox, box.y + d->oy, box.w, box.h, d->scale_x, d->scale_y);
    if (sb.w <= 0.0f || sb.h <= 0.0f) {
        return 0.0f;
    }
    float px_size = snap_font_px(font.size * app->ui_scale, d->text_scale);
    uint32_t fam = skin_font_family(app, font.role);

    char ellip[256];
    const char *draw_str = str;
    size_t draw_len = strlen(str);
    umber_extent ext = {.width = 0.0f, .line = px_size * 1.25f, .lines = 1U};

    if (d->g != NULL && sb.w > 4.0f) {
        if (umber_ellipsize(d->g, str, (uint32_t)draw_len, px_size, (int)font.weight, fam, sb.w, UMBER_ELLIPSIZE_END,
                            ellip, sizeof ellip, &ext)) {
            draw_str = ellip;
            draw_len = strlen(ellip);
        } else {
            ext = umber_measure(d->g, str, (uint32_t)draw_len, px_size, (int)font.weight, fam, 0.0f, NULL, 0U);
        }
    }
    if (draw_len == 0U) {
        return 0.0f;
    }
    const char *owned = arena_copy(d, draw_str, draw_len);
    if (owned == NULL) {
        return 0.0f;
    }
    float tx = sb.x;
    if (align_h == 1 && ext.width > 0.0f && sb.w > ext.width) {
        tx = floorf(sb.x + (sb.w - ext.width) * 0.5f + 0.5f);
    } else if (align_h == 2 && ext.width > 0.0f && sb.w > ext.width) {
        tx = floorf(sb.x + (sb.w - ext.width));
    }
    float lh = (ext.line > 0.0f) ? ext.line : (px_size * 1.25f);
    float ty = sb.y;
    float th = center_y ? fmaxf(sb.h, lh) : lh;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_TEXT,
        .clip = clip,
        .x = tx,
        .y = ty,
        .w = fmaxf(sb.w, ext.width + 2.0f),
        .h = th,
        .colour = colour,
        .p = {px_size, (float)font.weight, pen_on_edge ? 1.0f : 0.0f, 0.0f},
        .ref = fam,
        .length = (uint32_t)draw_len,
        .text = owned,
    };
    return (d->scale_x > 0.0f) ? (ext.width / d->scale_x) : 0.0f;
}

static float push_text_font(const player_app *app, draw_ctx *d, fari_rect box, const char *str, fari_font font,
                            uint32_t colour, uint16_t clip, int align_h, bool center_y) {
    return push_text_font_ex(app, d, box, str, font, colour, clip, align_h, center_y, false);
}

/* --- Crisp geometric icons (resolution-independent, zero font-glyph dependency) --- */

static void draw_icon_close(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float half = sz * 0.38f;
    float t = fmaxf(1.5f, sz * 0.16f);
    draw_line_seg(d, cx - half, cy - half, cx + half, cy + half, t, col, clip);
    draw_line_seg(d, cx + half, cy - half, cx - half, cy + half, t, col, clip);
}

static void draw_icon_clipboard(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float bw = sz * 0.76f;
    float bh = sz * 0.80f;
    float t = fmaxf(1.0f, sz * 0.115f);
    float cw = sz * 0.42f;
    float ch = sz * 0.22f;
    push_border(d, (fari_rect){cx - bw * 0.5f, cy - bh * 0.5f + sz * 0.08f, bw, bh}, sz * 0.14f, t, col, clip);
    push_fill(d, (fari_rect){cx - cw * 0.5f, cy - bh * 0.5f - ch * 0.28f, cw, ch}, sz * 0.08f, col, clip);
}

static void draw_icon_trash(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float top = r.y + r.h * 0.5f - sz * 0.5f;
    float t = fmaxf(1.0f, sz * 0.11f);
    float lid_y = top + sz * 0.17f;
    push_border(d, (fari_rect){cx - sz * 0.18f, top, sz * 0.36f, sz * 0.17f + t}, sz * 0.07f, t, col, clip);
    push_fill(d, (fari_rect){cx - sz * 0.46f, lid_y, sz * 0.92f, t}, -1.0f, col, clip);
    push_border(d, (fari_rect){cx - sz * 0.35f, lid_y, sz * 0.70f, sz * 0.83f}, sz * 0.13f, t, col, clip);
    push_fill(d, (fari_rect){cx - sz * 0.13f - t * 0.5f, top + sz * 0.40f, t, sz * 0.40f}, -1.0f, col, clip);
    push_fill(d, (fari_rect){cx + sz * 0.13f - t * 0.5f, top + sz * 0.40f, t, sz * 0.40f}, -1.0f, col, clip);
}

/* Ghost silhouette filled column by column in device pixels, leaving the eyes open to what lies behind. */
static void draw_icon_ghost(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float w = sz * 0.84f * d->scale_x;
    float h = sz * d->scale_y;
    float x0 = (r.x + r.w * 0.5f + d->ox) * d->scale_x - w * 0.5f;
    float y0 = (r.y + r.h * 0.5f + d->oy) * d->scale_y - h * 0.5f;
    for (float c = floorf(x0); c < x0 + w; c += 1.0f) {
        float c0 = fmaxf(c, x0);
        float c1 = fminf(c + 1.0f, x0 + w);
        float u = (0.5f * (c0 + c1) - x0) / w;
        float side = 2.0f * u - 1.0f;
        float dome = y0 + 0.5f * w * (1.0f - sqrtf(fmaxf(0.0f, 1.0f - side * side)));
        float hem = y0 + h - 0.13f * h * (0.5f - 0.5f * cosf(6.2831853f * 3.0f * u));
        hem = (u < 0.06f || u > 0.94f) ? y0 + h - 0.04f * h : hem;
        float eye = (fabsf(side) - 0.36f) / 0.19f;
        if (fabsf(eye) < 1.0f) {
            float reach = 0.15f * h * sqrtf(1.0f - eye * eye);
            push_device_box(d, c0, dome, c1, y0 + 0.44f * h - reach, 0.0f, col, clip);
            push_device_box(d, c0, y0 + 0.44f * h + reach, c1, hem, 0.0f, col, clip);
        } else {
            push_device_box(d, c0, dome, c1, hem, 0.0f, col, clip);
        }
    }
}

/* Speech bubble holding two lines of text. */
static void draw_icon_steer(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float t = fmaxf(1.0f, sz * 0.12f);
    fari_rect b = {r.x + (r.w - sz) * 0.5f, r.y + (r.h - sz) * 0.5f, sz, sz * 0.76f};
    push_border(d, b, sz * 0.2f, t, col, clip);
    push_fill(d, (fari_rect){b.x + sz * 0.24f, b.y + b.h - t * 0.5f, t, sz * 0.24f}, t * 0.5f, col, clip);
    push_fill(d, (fari_rect){b.x + sz * 0.24f, b.y + b.h * 0.33f - t * 0.5f, sz * 0.52f, t}, t * 0.5f, col, clip);
    push_fill(d, (fari_rect){b.x + sz * 0.24f, b.y + b.h * 0.66f - t * 0.5f, sz * 0.32f, t}, t * 0.5f, col, clip);
}

/* The one purple that means "nothing is kept", the same in every skin. */
static const uint32_t GHOST_PURPLE = 0xFFF65C8BU; /* #8B5CF6 */

/* Purple badge worn by a reading that leaves nothing behind. */
static void draw_ghost_badge(const player_app *app, draw_ctx *d, fari_rect r) {
    bool console = (fari_player_style)app->skin->metrics.player == FARI_PLAYER_CONSOLE;
    push_fill(d, r, console ? 2.0f * app->ui_scale : -1.0f, GHOST_PURPLE, 0U);
    draw_icon_ghost(d, r, r.h * 0.60f, pack_ui_rgba(255U, 255U, 255U, 255U), 0U);
}

/* A framed view: a hill under a sun. */
static void draw_icon_picture(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float t = fmaxf(1.0f, sz * 0.12f);
    fari_rect b = {r.x + (r.w - sz) * 0.5f, r.y + (r.h - sz * 0.84f) * 0.5f, sz, sz * 0.84f};
    push_border(d, b, sz * 0.18f, t, col, clip);
    float sun = sz * 0.17f;
    push_fill(d, (fari_rect){b.x + b.w * 0.64f, b.y + b.h * 0.22f, sun, sun}, -1.0f, col, clip);
    float foot = b.y + b.h - t * 1.6f;
    draw_line_seg(d, b.x + t * 1.6f, foot, b.x + b.w * 0.38f, b.y + b.h * 0.46f, t, col, clip);
    draw_line_seg(d, b.x + b.w * 0.38f, b.y + b.h * 0.46f, b.x + b.w - t * 1.8f, foot, t, col, clip);
}

/* A page that goes on below. */
static void draw_icon_scroll_page(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float t = fmaxf(1.0f, sz * 0.12f);
    float w = sz * 0.72f;
    float x = r.x + (r.w - w) * 0.5f;
    float y = r.y + (r.h - sz) * 0.5f;
    float cx = x + w * 0.5f;
    push_fill(d, (fari_rect){x, y, w, t}, t * 0.5f, col, clip);
    push_fill(d, (fari_rect){x, y + sz * 0.24f, w, t}, t * 0.5f, col, clip);
    push_fill(d, (fari_rect){cx - t * 0.5f, y + sz * 0.46f, t, sz * 0.50f}, t * 0.5f, col, clip);
    draw_line_seg(d, cx - sz * 0.2f, y + sz * 0.74f, cx, y + sz * 0.95f, t, col, clip);
    draw_line_seg(d, cx, y + sz * 0.95f, cx + sz * 0.2f, y + sz * 0.74f, t, col, clip);
}

static void draw_icon_select_all(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float half = sz * 0.46f;
    float seg = sz * 0.27f;
    float t = fmaxf(1.0f, sz * 0.12f);
    float lx = cx - half;
    float rx = cx + half - seg;
    float ty = cy - half;
    float by = cy + half - seg;
    /* Four dashed selection corner brackets. */
    push_fill(d, (fari_rect){lx, ty, seg, t}, 0.0f, col, clip);
    push_fill(d, (fari_rect){lx, ty, t, seg}, 0.0f, col, clip);
    push_fill(d, (fari_rect){rx, ty, seg, t}, 0.0f, col, clip);
    push_fill(d, (fari_rect){cx + half - t, ty, t, seg}, 0.0f, col, clip);
    push_fill(d, (fari_rect){lx, cy + half - t, seg, t}, 0.0f, col, clip);
    push_fill(d, (fari_rect){lx, by, t, seg}, 0.0f, col, clip);
    push_fill(d, (fari_rect){rx, cy + half - t, seg, t}, 0.0f, col, clip);
    push_fill(d, (fari_rect){cx + half - t, by, t, seg}, 0.0f, col, clip);
    /* Two tiny text lines inside the selection frame. */
    float lw = sz * 0.46f;
    float lh = fmaxf(1.0f, sz * 0.11f);
    push_fill(d, (fari_rect){cx - lw * 0.5f, cy - sz * 0.14f, lw, lh}, 0.0f, col, clip);
    push_fill(d, (fari_rect){cx - lw * 0.5f, cy + sz * 0.06f, lw, lh}, 0.0f, col, clip);
}

static void draw_icon_sliders(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float w = 14.0f * s;
    float th = 1.6f * s;
    float y1 = cy - 3.6f * s;
    float y2 = cy + 3.6f * s;
    push_fill(d, (fari_rect){cx - w * 0.5f, y1 - th * 0.5f, w, th}, -1.0f, col, clip);
    push_fill(d, (fari_rect){cx - w * 0.5f, y2 - th * 0.5f, w, th}, -1.0f, col, clip);
    float kd = 4.6f * s;
    push_fill(d, (fari_rect){cx + 1.5f * s, y1 - kd * 0.5f, kd, kd}, -1.0f, col, clip);
    push_fill(d, (fari_rect){cx - 5.5f * s, y2 - kd * 0.5f, kd, kd}, -1.0f, col, clip);
}

static void draw_icon_search(draw_ctx *d, float x, float cy, float s, uint32_t col, uint16_t clip) {
    float dia = 10.0f * s;
    float r = dia * 0.5f;
    push_border(d, (fari_rect){x, cy - r - 0.6f * s, dia, dia}, -1.0f, 1.5f * s, col, clip);
    draw_line_seg(d, x + dia - 1.6f * s, cy + r - 2.2f * s, x + dia + 2.2f * s, cy + r + 1.6f * s, 1.6f * s, col,
                  clip);
}

static void draw_icon_chevron(draw_ctx *d, float cx, float cy, float s, bool up, uint32_t col, uint16_t clip) {
    float dx = 3.6f * s;
    float dy = 2.0f * s;
    float th = 1.6f * s;
    if (up) {
        draw_line_seg(d, cx - dx, cy + dy, cx, cy - dy, th, col, clip);
        draw_line_seg(d, cx, cy - dy, cx + dx, cy + dy, th, col, clip);
    } else {
        draw_line_seg(d, cx - dx, cy - dy, cx, cy + dy, th, col, clip);
        draw_line_seg(d, cx, cy + dy, cx + dx, cy - dy, th, col, clip);
    }
}

static void draw_icon_check(draw_ctx *d, float cx, float cy, float s, uint32_t col, uint16_t clip) {
    float th = 1.8f * s;
    draw_line_seg(d, cx - 4.4f * s, cy + 0.3f * s, cx - 1.2f * s, cy + 3.4f * s, th, col, clip);
    draw_line_seg(d, cx - 1.2f * s, cy + 3.4f * s, cx + 4.8f * s, cy - 3.4f * s, th, col, clip);
}

static void draw_icon_pause(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float bw = 3.2f * s;
    float bh = 11.5f * s;
    float gap = 3.2f * s;
    push_fill(d, (fari_rect){cx - gap * 0.5f - bw, cy - bh * 0.5f, bw, bh}, 1.2f * s, col, clip);
    push_fill(d, (fari_rect){cx + gap * 0.5f, cy - bh * 0.5f, bw, bh}, 1.2f * s, col, clip);
}

/* Right-pointing play triangle filled column by column in device pixels, so its slanted edges are
 * antialiased and its tip ends in a point. */
static void draw_icon_play(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float w = 9.0f * s;
    float h = 11.0f * s;
    float lx = r.x + r.w * 0.5f + 0.8f * s - w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float x0 = (lx + d->ox) * d->scale_x;
    float x1 = (lx + w + d->ox) * d->scale_x;
    float ymid = (cy + d->oy) * d->scale_y;
    float half_h = 0.5f * h * d->scale_y;
    for (float c = floorf(x0); c < x1 && d->count < (uint32_t)MAX_DRAW_CMDS; c += 1.0f) {
        float c0 = fmaxf(c, x0);
        float c1 = fminf(c + 1.0f, x1);
        float u = (0.5f * (c0 + c1) - x0) / (x1 - x0);
        float hh = half_h * (1.0f - u);
        push_device_box(d, c0, ymid - hh, c1, ymid + hh, 0.0f, col, clip);
    }
}

static void draw_icon_replay(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f + d->ox;
    float cy = r.y + r.h * 0.5f + d->oy;
    d->count = fari_emit_replay_glyph(d->cmds, d->count, (uint32_t)MAX_DRAW_CMDS, cx, cy, d->scale_x, d->scale_y, s,
                                      col, clip);
}

static void draw_icon_chevron_left(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f - 0.8f * s;
    float cy = r.y + r.h * 0.5f;
    float dx = 2.6f * s;
    float dy = 5.0f * s;
    float th = 1.8f * s;
    draw_line_seg(d, cx + dx, cy - dy, cx - dx, cy, th, col, clip);
    draw_line_seg(d, cx - dx, cy, cx + dx, cy + dy, th, col, clip);
}

static void draw_icon_chevron_right(draw_ctx *d, fari_rect r, float s, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f + 0.8f * s;
    float cy = r.y + r.h * 0.5f;
    float dx = 2.6f * s;
    float dy = 5.0f * s;
    float th = 1.8f * s;
    draw_line_seg(d, cx - dx, cy - dy, cx + dx, cy, th, col, clip);
    draw_line_seg(d, cx + dx, cy, cx - dx, cy + dy, th, col, clip);
}

static void draw_icon_region(draw_ctx *d, float cx, float cy, float s, uint32_t col, uint16_t clip) {
    float half = 6.0f * s;
    float arm = 4.0f * s;
    float th = 1.6f * s;
    push_fill(d, (fari_rect){cx - half, cy - half, arm, th}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx - half, cy - half, th, arm}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx + half - arm, cy - half, arm, th}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx + half - th, cy - half, th, arm}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx - half, cy + half - th, arm, th}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx - half, cy + half - arm, th, arm}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx + half - arm, cy + half - th, arm, th}, 0.6f * s, col, clip);
    push_fill(d, (fari_rect){cx + half - th, cy + half - arm, th, arm}, 0.6f * s, col, clip);
}

static uint32_t scale_alpha(uint32_t colour, float k) {
    return blend_alpha(colour, (uint8_t)lroundf((float)(colour >> 24U) * k));
}

/* Light caught along a glass edge: brightest where the outline faces the upper left and lower right. */
static void push_lit_edge(draw_ctx *d, fari_rect r, float rad, float width, uint32_t colour, uint16_t clip) {
    push_specular_border(d, r, rad, width, colour, scale_alpha(colour, 0.24f), 50.0f, 0.62f, clip);
}

static void draw_liquid_glass_body(const player_app *app, draw_ctx *d, fari_rect r, float rad, uint32_t fill_top,
                                   uint32_t fill_bottom, uint16_t clip) {
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    push_shadow(d, r, rad, m.shadow_blur, m.shadow_y, app->pal.shadow, clip);
    push_gradient(d, r, rad, fill_top, fill_bottom, 90.0f, clip);
}

/* The card's shadow around an empty outline: the compositor fills it with glass. */
static void draw_card_over_glass(const player_app *app, draw_ctx *d, fari_rect r, float rad) {
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    push_shadow(d, r, rad, m.shadow_blur, m.shadow_y, app->pal.shadow, 0U);
    push_punch(d, r, rad);
}

/* The rim gathers light in a band that fades inward behind one crisp highlight. */
static void draw_liquid_glass_edge(const player_app *app, draw_ctx *d, fari_rect r, float rad, uint32_t tint,
                                   uint16_t clip) {
    enum { BAND_STEPS = 6 };
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float outer = resolve_rad(r, rad);
    float step = app->ui_scale;
    for (int i = 0; i < BAND_STEPS; ++i) {
        float inset = (float)(i + 1) * step;
        float fade = 1.0f - (float)i / (float)BAND_STEPS;
        fari_rect ring = {r.x + inset, r.y + inset, r.w - 2.0f * inset, r.h - 2.0f * inset};
        push_lit_edge(d, ring, fmaxf(0.0f, outer - inset), step, scale_alpha(p->card_hi, fade * fade), clip);
    }
    if (tint != p->card_border) {
        push_border(d, r, rad, m.rim_w, tint, clip);
        return;
    }
    push_specular_border(d, r, rad, m.rim_w, p->rim, scale_alpha(p->rim, 0.20f), m.rim_angle, m.rim_tail, clip);
}

/* Outline of a control in the skin's own border colour. On Liquid Glass it is a lit edge. */
static void push_control_edge(const player_app *app, draw_ctx *d, fari_rect r, float rad, float width, uint32_t colour,
                              uint16_t clip) {
    if (app->theme.skin == FARI_SKIN_LIQUID) {
        push_lit_edge(d, r, rad, 1.0f, colour, clip);
        return;
    }
    push_border(d, r, rad, width, colour, clip);
}

static void draw_surface_card(const player_app *app, draw_ctx *d, fari_rect r, float rad, uint32_t fill_top,
                              uint32_t fill_bot, uint32_t border_override, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    uint32_t border = (border_override != 0U) ? border_override : p->card_border;

    if (app->theme.skin == FARI_SKIN_LIQUID) {
        /* A translucent body over the compositor's blur, clearer toward the bottom. */
        draw_liquid_glass_body(app, d, r, rad, fill_top, fill_bot, clip);
        draw_liquid_glass_edge(app, d, r, rad, border, clip);
        return;
    }
    if ((p->shadow >> 24U) > 0U && m.shadow_blur > 0.0f) {
        push_shadow(d, r, rad, m.shadow_blur, m.shadow_y, p->shadow, clip);
    }
    push_gradient(d, r, rad, fill_top, fill_bot, 90.0f, clip);
    if ((p->card_hi >> 24U) > 0U) {
        float inset = fminf(rad, r.w * 0.25f);
        push_fill(d, (fari_rect){r.x + inset, r.y + 1.0f, fmaxf(2.0f, r.w - 2.0f * inset), 1.0f}, 0.0f, p->card_hi,
                  clip);
    }
    if ((p->card_lo >> 24U) > 0U) {
        float inset = fminf(rad, r.w * 0.25f);
        push_fill(d, (fari_rect){r.x + inset, r.y + r.h - 2.0f, fmaxf(2.0f, r.w - 2.0f * inset), 1.0f}, 0.0f,
                  p->card_lo, clip);
    }
    push_border(d, r, rad, m.border_w > 0.0f ? m.border_w : 1.0f, border, clip);
}

static void draw_skin_button(const player_app *app, draw_ctx *d, fari_rect r, float rad, const char *label,
                             const char *kbd_hint, fari_font font, bool primary, bool hovered, bool active_tint,
                             uint16_t clip) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    uint32_t fg = primary ? p->pri_text : p->btn_text;
    if (primary) {
        if ((p->pri_glow >> 24U) > 0U) {
            push_shadow(d, r, rad, 8.0f * s, 3.0f * s, p->pri_glow, clip);
        }
        uint32_t top = hovered ? brighten_hover(p->pri_top, true) : p->pri_top;
        uint32_t bot = hovered ? brighten_hover(p->pri_bottom, true) : p->pri_bottom;
        push_gradient(d, r, rad, top, bot, 90.0f, clip);
        if ((p->btn_hi >> 24U) > 0U) {
            float inset = fminf(resolve_rad(r, rad), r.w * 0.25f);
            push_fill(d, (fari_rect){r.x + inset, r.y + 1.0f, fmaxf(2.0f, r.w - 2.0f * inset), 1.0f}, 0.0f, p->btn_hi,
                      clip);
        }
        push_control_edge(app, d, r, rad, 1.0f, p->pri_border, clip);
    } else {
        uint32_t fill = active_tint ? blend_alpha(p->accent, 42U) : p->btn_fill;
        if (hovered) {
            fill = brighten_hover(fill, app->theme.dark_theme);
        }
        uint32_t brd = active_tint ? p->accent : p->btn_border;
        push_fill(d, r, rad, fill, clip);
        push_control_edge(app, d, r, rad, app->skin->metrics.border_w > 0.0f ? app->skin->metrics.border_w : 1.0f, brd,
                          clip);
    }

    if (label == NULL || label[0] == '\0') {
        return;
    }
    if (kbd_hint != NULL && kbd_hint[0] != '\0') {
        float lw = measure_text_logical_w(app, d, label, font);
        float kw = measure_text_logical_w(app, d, kbd_hint, app->skin->type.kbd);
        float gap = 8.0f * s;
        float tot = lw + gap + kw;
        if (tot + 12.0f * s <= r.w) {
            float x0 = r.x + (r.w - tot) * 0.5f;
            push_text_font(app, d, (fari_rect){x0, r.y, lw + 2.0f, r.h}, label, font, fg, clip, 0, true);
            uint32_t kcol = blend_alpha(fg, (uint8_t)((float)((fg >> 24U) & 0xFFU) * 0.65f));
            push_text_font(app, d, (fari_rect){x0 + lw + gap, r.y, kw + 2.0f, r.h}, kbd_hint, app->skin->type.kbd, kcol,
                           clip, 0, true);
            return;
        }
    }
    fari_rect inner = {r.x + 5.0f * s, r.y, fmaxf(4.0f, r.w - 10.0f * s), r.h};
    push_text_font(app, d, inner, label, font, fg, clip, 1, true);
}

/* Corner radius of the track and segments of a joined strip: capsules on Liquid Glass. */
static float strip_radius(const player_app *app, float logical) {
    return app->theme.skin == FARI_SKIN_LIQUID ? -1.0f : logical * app->ui_scale;
}

/* The quiet ground of a strip inside a control. Flat skins tint it from the text, since their switch track is meant
 * for a knob and is too strong behind words. */
static uint32_t strip_ground(const player_app *app) {
    return app->theme.skin == FARI_SKIN_LIQUID ? app->pal.sw_track : scale_alpha(app->pal.text, 0.08f);
}

/* The raised segment that marks the current choice in a strip. */
static void draw_strip_thumb(const player_app *app, draw_ctx *d, fari_rect r, bool disabled, uint16_t clip) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    float rad = strip_radius(app, 7.0f);
    bool liquid = app->theme.skin == FARI_SKIN_LIQUID;
    uint32_t fill = liquid ? p->chip_open_fill : p->btn_fill;
    push_shadow(d, r, rad, 3.0f * s, 1.0f * s, pack_ui_rgba(0U, 0U, 0U, 0x20U), clip);
    push_fill(d, r, rad, disabled ? blend_alpha(fill, 150U) : fill, clip);
    if (liquid) {
        push_lit_edge(d, r, rad, 1.0f, disabled ? scale_alpha(p->btn_border, 0.5f) : p->btn_border, clip);
    }
}

static void draw_header_btn(const player_app *app, draw_ctx *d, fari_rect r, const char *label, bool is_close,
                            bool is_sliders, bool hovered, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float rad = m.hbtn_radius;
    uint32_t fill = hovered ? brighten_hover(p->hbtn_fill, app->theme.dark_theme) : p->hbtn_fill;
    push_fill(d, r, rad, fill, clip);
    push_control_edge(app, d, r, rad, m.border_w > 0.0f ? m.border_w : 1.0f, p->hbtn_border, clip);

    if (is_close) {
        draw_icon_close(d, r, (m.header == FARI_HEADER_SHEET ? 11.0f : 9.0f) * app->ui_scale, p->hbtn_text, clip);
    } else if (is_sliders) {
        draw_icon_sliders(d, r, app->ui_scale, p->hbtn_text, clip);
    } else if (label != NULL) {
        fari_rect inner = {r.x + 3.0f * app->ui_scale, r.y, fmaxf(4.0f, r.w - 6.0f * app->ui_scale), r.h};
        push_text_font(app, d, inner, label, app->skin->type.hbtn, p->hbtn_text, clip, 1, true);
    }
}

static void draw_switch(player_app *app, draw_ctx *d, float x, float cy, bool on, bool disabled, uint32_t anim_id,
                        uint16_t clip) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    fari_switch_style st = (fari_switch_style)app->skin->metrics.toggle;
    if (st == FARI_SWITCH_BOX) {
        uint32_t track = on ? p->sw_on : p->sw_track;
        if (disabled) {
            track = blend_alpha(track, 90U);
        }
        float sz = 10.0f * s;
        fari_rect box = {x, cy - sz * 0.5f, sz, sz};
        if (on) {
            push_fill(d, box, 1.5f * s, p->sw_on, clip);
            draw_icon_check(d, x + sz * 0.5f, cy, s * 0.55f, p->on_accent, clip);
        } else {
            push_border(d, box, 1.5f * s, 1.2f * s, track, clip);
        }
        return;
    }
    float t = ui_anim_sample(app, anim_id, on ? 1.0f : 0.0f, FARI_UI_ANIM_SWITCH_MS);
    if (t < 0.0f) {
        t = 0.0f;
    } else if (t > 1.0f) {
        t = 1.0f;
    }
    uint32_t track = mix_argb(p->sw_track, p->sw_on, t);
    if (disabled) {
        track = blend_alpha(track, 90U);
    }
    if (st == FARI_SWITCH_IOS) {
        float tw = 46.0f * s;
        float th = 28.0f * s;
        float kd = 24.0f * s;
        float kw = 29.0f * s;
        push_fill(d, (fari_rect){x, cy - th * 0.5f, tw, th}, -1.0f, track, clip);
        float kx_off = x + 2.0f * s;
        float kx_on = x + tw - kw - 2.0f * s;
        float kx = kx_off + (kx_on - kx_off) * t;
        push_shadow(d, (fari_rect){kx, cy - kd * 0.5f, kw, kd}, -1.0f, 3.0f * s, 1.5f * s,
                    pack_ui_rgba(0U, 0U, 0U, 0x28U), clip);
        push_fill(d, (fari_rect){kx, cy - kd * 0.5f, kw, kd}, -1.0f, p->sw_knob, clip);
    } else {
        float tw = 24.0f * s;
        float th = 14.0f * s;
        float kd = 10.0f * s;
        push_fill(d, (fari_rect){x, cy - th * 0.5f, tw, th}, -1.0f, track, clip);
        float kx_off = x + 2.0f * s;
        float kx_on = x + tw - kd - 2.0f * s;
        float kx = kx_off + (kx_on - kx_off) * t;
        push_fill(d, (fari_rect){kx, cy - kd * 0.5f, kd, kd}, -1.0f, p->sw_knob, clip);
    }
}

static void format_latency(int32_t ms, char *out, size_t cap) {
    if (ms < 0) {
        out[0] = '\0';
        return;
    }
    if (ms < 1000) {
        snprintf(out, cap, "%.1f s", (double)ms / 1000.0);
    } else {
        snprintf(out, cap, "%.1f s", (double)ms / 1000.0);
    }
}

static uint32_t menu_border_colour(const player_app *app) {
    if (app->theme.skin == FARI_SKIN_LIQUID && app->theme.dark_theme) {
        return pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x24U);
    }
    return app->pal.card_border;
}

static float menu_border_width(fari_skin_metrics m) {
    return (m.border_w > 0.0f) ? m.border_w : 1.0f;
}

/* Clip rect covering a half of the joined chip+dropdown silhouette plus a gutter on its three
 * free sides, stopping flush on the shared join edge. */
static fari_rect menu_join_clip_rect(fari_rect r, bool is_top_half, float pad) {
    if (is_top_half) {
        return (fari_rect){r.x - pad, r.y - pad, r.w + 2.0f * pad, r.h + pad};
    }
    return (fari_rect){r.x - pad, r.y, r.w + 2.0f * pad, r.h + pad};
}

static fari_rect menu_join_extended_rect(fari_rect r, bool is_top_half, float ext) {
    if (is_top_half) {
        return (fari_rect){r.x, r.y, r.w, r.h + ext};
    }
    return (fari_rect){r.x, r.y - ext, r.w, r.h + ext};
}

static void draw_menu_join_card_half(const player_app *app, draw_ctx *d, fari_rect r, float radius, uint32_t fill,
                                     uint32_t border, float bw, bool is_top_half, bool draw_shadow, bool draw_fill,
                                     bool draw_highlights, bool draw_border) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float cr = resolve_rad(r, radius);
    float ext = fmaxf(cr, 2.0f) + 2.0f;
    float pad = (float)FARI_SHADOW_GUTTER;
    fari_rect body = menu_join_extended_rect(r, is_top_half, ext);
    uint16_t jclip = push_clip(d, menu_join_clip_rect(r, is_top_half, pad));

    if (draw_shadow && (p->shadow >> 24U) > 0U && m.shadow_blur > 0.0f) {
        push_shadow(d, body, cr, m.shadow_blur, m.shadow_y, p->shadow, jclip);
    }
    if (draw_fill) {
        push_fill(d, body, cr, fill, jclip);
    }
    if (draw_highlights && app->theme.skin != FARI_SKIN_LIQUID) {
        float inset = fminf(cr, r.w * 0.25f);
        if (is_top_half && (p->card_hi >> 24U) > 0U) {
            push_fill(d, (fari_rect){r.x + inset, r.y + 1.0f, fmaxf(2.0f, r.w - 2.0f * inset), 1.0f}, 0.0f, p->card_hi,
                      jclip);
        }
        if (!is_top_half && (p->card_lo >> 24U) > 0U) {
            push_fill(d, (fari_rect){r.x + inset, r.y + r.h - 2.0f, fmaxf(2.0f, r.w - 2.0f * inset), 1.0f}, 0.0f,
                      p->card_lo, jclip);
        }
    }
    if (draw_border) {
        push_control_edge(app, d, body, cr, bw, border, jclip);
    }
}

static void draw_unified_picker_panel(const player_app *app, draw_ctx *d, fari_rect grown, bool above) {
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    uint32_t fill = menu_solid_fill(app->pal.menu_fill);
    uint32_t border = menu_border_colour(app);
    float bw = menu_border_width(m);
    draw_menu_join_card_half(app, d, grown, m.menu_radius, fill, border, bw, above, true, true, true, true);
}

static void draw_picker_panel(const player_app *app, draw_ctx *d, bool with_card) {
    if (app->picker_layout.panel.h <= 0.0f) {
        return;
    }
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_rect panel = app->picker_layout.panel;
    fari_rect search = app->picker_layout.search;
    fari_rect list = app->picker_layout.list;

    if (with_card) {
        draw_unified_picker_panel(app, d, panel, app->picker_layout.above);
    }

    /* Search field: it holds keyboard focus while the dropdown is open, so it shows a focus ring
     * and a caret. */
    bool search_focused = app->picker_open;
    uint32_t ring = blend_alpha(p->caret, 150U);
    if (m.search_radius > 0.0f || m.search_radius < 0.0f) {
        push_fill(d, search, m.search_radius, p->search_fill, 0U);
        if (search_focused) {
            push_border(d, search, m.search_radius, 1.5f, ring, 0U);
        } else {
            push_border(d, search, m.search_radius, 1.0f, p->search_border, 0U);
        }
    } else {
        push_fill(d, (fari_rect){search.x, search.y + search.h - (search_focused ? 1.5f : 1.0f), search.w,
                                 search_focused ? 1.5f : 1.0f},
                  0.0f, search_focused ? ring : p->divider, 0U);
    }

    float sx = search.x + 10.0f * s;
    float scy = search.y + search.h * 0.5f;
    if (app->theme.skin == FARI_SKIN_CONSOLE) {
        push_text_font(app, d, (fari_rect){sx, search.y, 12.0f * s, search.h}, "/", app->skin->type.group, p->group, 0U,
                       0, true);
        sx += 13.0f * s;
    } else {
        draw_icon_search(d, sx, scy, s, p->search_text, 0U);
        sx += 18.0f * s;
    }

    float hint_w = 0.0f;
    if (app->theme.skin == FARI_SKIN_CONSOLE) {
        hint_w = 34.0f * s;
        fari_rect esc_box = {search.x + search.w - hint_w - 4.0f * s, search.y + 4.0f * s, hint_w,
                             fmaxf(12.0f, search.h - 8.0f * s)};
        push_border(d, esc_box, 3.0f * s, 1.0f, p->divider, 0U);
        push_text_font(app, d, esc_box, "esc", app->skin->type.kbd, p->text2, 0U, 1, true);
    } else if (app->theme.skin != FARI_SKIN_LIQUID && app->picker_filter[0] == '\0') {
        hint_w = 88.0f * s;
        fari_rect hb = {search.x + search.w - hint_w - 8.0f * s, search.y, hint_w, search.h};
        push_text_font(app, d, hb, "Type to filter", app->skin->type.kbd, p->text3, 0U, 2, true);
    }

    const char *placeholder = (app->theme.skin == FARI_SKIN_LIQUID)
                                  ? "Search models"
                                  : ((app->theme.skin == FARI_SKIN_CONSOLE) ? "filter models" : "Filter models");
    const char *search_str = (app->picker_filter[0] != '\0') ? app->picker_filter : placeholder;
    uint32_t search_col = (app->picker_filter[0] != '\0') ? p->text : p->search_text;
    fari_rect sbox = {sx, search.y, fmaxf(20.0f, search.x + search.w - sx - hint_w - 10.0f * s), search.h};
    float typed_w = push_text_font(app, d, sbox, search_str, app->skin->type.search, search_col, 0U, 0, true);
    if (search_focused) {
        float cx = (app->picker_filter[0] != '\0') ? sbox.x + typed_w + 1.5f * s : sbox.x - 1.0f * s;
        push_fill(d, (fari_rect){cx, scy - 8.0f * s, 2.0f * s, 16.0f * s}, 1.0f * s, p->caret, 0U);
    }

    /* Scrollable grouped list */
    uint16_t list_clip = push_clip(d, list);
    if (app->picker_model.item_count == 0U) {
        push_text_font(app, d, (fari_rect){list.x + 12.0f * s, list.y + 8.0f * s, list.w - 24.0f * s, 28.0f * s},
                       "No matching models", app->skin->type.row_sub, p->text2, list_clip, 0, true);
        return;
    }

    bool needs_scroll = app->picker_model.content_h > list.h + 1.0f;
    float row_right_inset = needs_scroll ? 8.0f * s : 0.0f;

    for (size_t i = 0U; i < app->picker_model.count; ++i) {
        const fari_picker_entry *e = &app->picker_model.entries[i];
        float ry = list.y + e->y - app->picker_scroll;
        if (ry + e->h < list.y || ry > list.y + list.h) {
            continue;
        }
        if (e->kind == FARI_PICKER_GROUP) {
            const fari_route_item *rep = &app->catalog.items[e->index];
            float gy = ry;
            if (!e->first && m.group_rules) {
                push_fill(d, (fari_rect){list.x + 14.0f * s, ry + 3.0f * s, fmaxf(10.0f, list.w - 28.0f * s), 1.0f},
                          0.0f, p->divider, list_clip);
                gy += m.group_gap;
            }
            float gh = e->h - (gy - ry);
            char gbuf[64];
            if (app->theme.skin == FARI_SKIN_CONSOLE) {
                snprintf(gbuf, sizeof gbuf, "# %s", rep->group);
            } else {
                snprintf(gbuf, sizeof gbuf, "%s", rep->group);
            }
            float pad = m.row_pad_x;
            float note_w = (rep->group_note[0] != '\0')
                               ? (measure_text_logical_w(app, d, rep->group_note, app->skin->type.group_note) + 8.0f * s)
                               : 0.0f;
            fari_rect gbox = {list.x + pad, gy + 4.0f * s, fmaxf(20.0f, list.w - 2.0f * pad - note_w - row_right_inset),
                              fmaxf(12.0f, gh - 6.0f * s)};
            push_text_font(app, d, gbox, gbuf, app->skin->type.group, p->group, list_clip, 0, true);
            if (rep->group_note[0] != '\0') {
                fari_rect nbox = {list.x + list.w - pad - note_w - row_right_inset, gbox.y, note_w, gbox.h};
                push_text_font(app, d, nbox, rep->group_note, app->skin->type.group_note, p->group_note, list_clip, 2,
                               true);
            }
            continue;
        }

        const fari_route_item *it = &app->catalog.items[e->index];
        bool is_sel = ((size_t)e->index == app->selected_idx);
        bool is_cursor = (i == app->picker_cursor);
        bool is_hov = (app->hover_hit.kind == FARI_HIT_ROUTE_ITEM && app->hover_hit.item_index == (int32_t)e->index);
        fari_rect row = {list.x, ry + 1.0f, fmaxf(20.0f, list.w - row_right_inset), fmaxf(12.0f, e->h - 2.0f)};

        /* Per-skin row selection / highlight — ZERO left-edge accent bars anywhere. */
        fari_select_style sst = (fari_select_style)m.select;
        if (sst == FARI_SELECT_CHECK) {
            if (is_hov || is_cursor) {
                push_fill(d, row, m.row_radius, p->hover, list_clip);
            }
            if (is_sel) {
                draw_icon_check(d, row.x + 19.0f * s, row.y + row.h * 0.5f, s * 0.95f, p->sel_mark, list_clip);
            }
        } else if (is_sel) {
            if ((p->sel_glow >> 24U) > 0U) {
                push_shadow(d, row, m.row_radius, 8.0f * s, 2.0f * s, p->sel_glow, list_clip);
            }
            push_gradient(d, row, m.row_radius, p->sel_top, p->sel_bottom, 90.0f, list_clip);
            if ((p->sel_border >> 24U) > 0U) {
                push_border(d, row, m.row_radius, 1.0f, p->sel_border, list_clip);
            }
        } else if (is_hov || is_cursor) {
            push_fill(d, row, m.row_radius, p->hover, list_clip);
            if (sst == FARI_SELECT_POINTER && is_cursor) {
                push_border(d, row, m.row_radius, 1.0f, blend_alpha(p->sel_border, 110U), list_clip);
            }
        }

        /* Cost tier styling (or subtle not-ZDR indicator when strict ZDR blocks the route) */
        bool zdr_blk = it->zdr_blocked;
        uint32_t tag_fill = p->tag_fill;
        uint32_t tag_border = p->tag_border;
        uint32_t tag_text = p->tag_text;
        if (zdr_blk) {
            tag_fill = blend_alpha(p->warning, 26U);
            tag_border = blend_alpha(p->warning, 90U);
            tag_text = blend_alpha(p->warning, 225U);
        } else if (strcmp(it->tier, "free") == 0) {
            tag_fill = p->free_fill;
            tag_border = p->free_border;
            tag_text = p->free_text;
        } else if (strcmp(it->tier, "free tier") == 0) {
            tag_fill = p->tier_fill;
            tag_border = p->tier_border;
            tag_text = p->tier_text;
        } else if (strcmp(it->tier, "paid") == 0) {
            tag_fill = p->paid_fill;
            tag_border = p->paid_border;
            tag_text = p->paid_text;
        }

        char tag_str[32];
        if (zdr_blk) {
            snprintf(tag_str, sizeof tag_str, "%s", (m.tag == FARI_TAG_BRACKET) ? "[not ZDR]" : "not ZDR");
        } else if (m.tag == FARI_TAG_BRACKET) {
            snprintf(tag_str, sizeof tag_str, "[%s]", it->tier[0] != '\0' ? it->tier : "paid");
        } else if (m.tag == FARI_TAG_TEXT) {
            snprintf(tag_str, sizeof tag_str, "%s", it->tier[0] != '\0' ? it->tier : "paid");
            if (tag_str[0] != '\0') {
                tag_str[0] = (char)toupper((unsigned char)tag_str[0]);
            }
        } else {
            snprintf(tag_str, sizeof tag_str, "%s", it->tier[0] != '\0' ? it->tier : "paid");
        }

        char lat_str[24] = "";
        format_latency(it->first_audio_ms, lat_str, sizeof lat_str);

        uint32_t time_col = zdr_blk ? p->text3 : p->row_time;
        float right_limit = row.x + row.w - m.row_pad_x;
        if (m.tag == FARI_TAG_TEXT && !zdr_blk) {
            /* Liquid Glass iOS menu: stacked trailing latency + tier */
            float col_w = 68.0f * s;
            float cx = right_limit - col_w;
            if (lat_str[0] != '\0') {
                push_text_font(app, d, (fari_rect){cx, row.y + 7.0f * s, col_w, 19.0f * s}, lat_str,
                               app->skin->type.row_time, time_col, list_clip, 2, true);
            }
            push_text_font(app, d, (fari_rect){cx, row.y + row.h * 0.5f + 2.0f * s, col_w, 17.0f * s}, tag_str,
                           app->skin->type.tag, tag_text, list_clip, 2, true);
            right_limit = cx - 8.0f * s;
        } else {
            float tw = measure_text_logical_w(app, d, tag_str, app->skin->type.tag) + 2.0f * m.tag_pad_x + 4.0f * s;
            float th = (m.tag_h > 0.0f) ? m.tag_h : 18.0f * s;
            fari_rect tbox = {right_limit - tw, row.y + (row.h - th) * 0.5f, tw, th};
            if (m.tag == FARI_TAG_OUTLINE || m.tag == FARI_TAG_PILL || zdr_blk) {
                float trad = (m.tag_radius > 0.0f || m.tag_radius < 0.0f) ? m.tag_radius : -1.0f;
                push_fill(d, tbox, trad, tag_fill, list_clip);
                push_border(d, tbox, trad, 1.0f, tag_border, list_clip);
            }
            push_text_font(app, d, tbox, tag_str, app->skin->type.tag, tag_text, list_clip, 1, true);
            right_limit = tbox.x - 10.0f * s;
            if (lat_str[0] != '\0') {
                float lw = measure_text_logical_w(app, d, lat_str, app->skin->type.row_time) + 4.0f * s;
                fari_rect lbox = {right_limit - lw, row.y, lw, row.h};
                push_text_font(app, d, lbox, lat_str, app->skin->type.row_time, time_col, list_clip, 2, true);
                right_limit = lbox.x - 10.0f * s;
            }
        }

        float name_x = row.x + m.row_pad_x + m.row_lead;
        float sub_x = name_x;
        if (sst == FARI_SELECT_POINTER) {
            float ptr_w = 15.0f * s;
            if (is_sel || is_cursor) {
                push_text_font(app, d, (fari_rect){name_x, row.y + 4.0f * s, ptr_w, 18.0f * s}, is_sel ? ">" : "·",
                               app->skin->type.row_name, p->sel_mark, list_clip, 0, true);
            }
            name_x += ptr_w;
            sub_x = name_x;
        } else if (sst == FARI_SELECT_TINT && is_sel) {
            draw_icon_check(d, name_x + 5.0f * s, row.y + 14.0f * s, s * 0.78f, p->sel_mark, list_clip);
            name_x += 15.0f * s;
        }

        float avail_w = fmaxf(20.0f, right_limit - name_x);
        float name_y = row.y + 5.0f * s;
        float name_h = 19.0f * s;
        uint32_t name_col = zdr_blk ? p->text3 : p->row_name;
        uint32_t sub_col = zdr_blk ? p->text3 : p->row_sub;
        float drawn_nw = push_text_font(app, d, (fari_rect){name_x, name_y, avail_w, name_h}, it->name,
                                        app->skin->type.row_name, name_col, list_clip, 0, true);
        if (sst == FARI_SELECT_TALLY && is_sel) {
            float dx = name_x + drawn_nw + 8.0f * s;
            if (dx + 8.0f * s < right_limit) {
                fari_rect dot = {dx, name_y + (name_h - 7.0f * s) * 0.5f, 7.0f * s, 7.0f * s};
                push_shadow(d, dot, -1.0f, 5.0f * s, 0.0f, p->sel_mark, list_clip);
                push_fill(d, dot, -1.0f, p->sel_mark, list_clip);
            }
        }
        if (it->subtitle[0] != '\0') {
            float sub_y = row.y + row.h * 0.5f + 1.0f * s;
            float sub_h = fmaxf(12.0f, row.y + row.h - sub_y - 3.0f * s);
            push_text_font(app, d, (fari_rect){sub_x, sub_y, fmaxf(20.0f, right_limit - sub_x), sub_h}, it->subtitle,
                           app->skin->type.row_sub, sub_col, list_clip, 0, true);
        }
    }

    if (needs_scroll) {
        float track_h = list.h - 4.0f * s;
        float thumb_h = fmaxf(24.0f * s, track_h * (list.h / app->picker_model.content_h));
        float max_s = fmaxf(1.0f, app->picker_model.content_h - list.h);
        float thumb_y = list.y + 2.0f * s + (app->picker_scroll / max_s) * (track_h - thumb_h);
        push_fill(d, (fari_rect){list.x + list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), list_clip);
    }
}

/* Fill and border of a chip while its dropdown joins to it: colour moves to the solid menu fill
 * and matching outer border, corners facing the list square off, and the shared edge has no
 * border stroke or inner highlight. */
static void push_morph_chip(const player_app *app, draw_ctx *d, fari_rect chip, float chip_radius, float widen,
                            float grow) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    uint32_t fill = mix_argb(p->chip_open_fill, menu_solid_fill(p->menu_fill), widen);
    uint32_t border = mix_argb(p->chip_open_border, menu_border_colour(app), widen);
    float bw = menu_border_width(m);
    float cr = resolve_rad(chip, chip_radius);
    if (grow > 0.001f) {
        bool is_top_half = !app->picker_layout.above;
        float jr = cr * (1.0f - grow);
        float radii[4] = {cr, cr, cr, cr};
        if (is_top_half) {
            radii[2] = jr;
            radii[3] = jr;
        } else {
            radii[0] = jr;
            radii[1] = jr;
        }
        draw_menu_join_card_half(app, d, chip, cr, fill, border, bw, is_top_half, true, false, false, false);
        push_fill_radii(d, chip, radii, fill, 0U);
        draw_menu_join_card_half(app, d, chip, cr, fill, border, bw, is_top_half, false, false, true, true);
        return;
    }
    push_fill(d, chip, cr, fill, 0U);
    push_control_edge(app, d, chip, cr, bw, border, 0U);
}

static void draw_route_chip(player_app *app, draw_ctx *d, const fari_compose_layout *L, fari_rect chip, bool morph,
                            float widen, float grow) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool open = app->picker_open;
    const fari_route_item *sel = current_route_item(app);
    bool route_hov = (app->hover_hit.kind == FARI_HIT_ROUTE_PICKER);
    if (morph) {
        push_morph_chip(app, d, chip, m.chip_radius, widen, grow);
    } else {
        uint32_t rfill = open ? p->chip_open_fill
                              : (route_hov ? brighten_hover(p->chip_fill, app->theme.dark_theme) : p->chip_fill);
        if (open && (p->chip_open_ring >> 24U) > 0U && app->theme.skin != FARI_SKIN_STUDIO) {
            fari_rect ring = {chip.x - 2.0f, chip.y - 2.0f, chip.w + 4.0f, chip.h + 4.0f};
            push_border(d, ring, m.chip_radius > 0.0f ? m.chip_radius + 2.0f : m.chip_radius, 2.0f, p->chip_open_ring,
                        0U);
        }
        push_fill(d, chip, m.chip_radius, rfill, 0U);
        push_control_edge(app, d, chip, m.chip_radius, open && app->theme.skin == FARI_SKIN_STUDIO ? 1.5f : m.border_w,
                    open ? p->chip_open_border : p->chip_border, 0U);
    }
    (void)L;

    const char *rname = (sel != NULL && sel->name[0] != '\0') ? sel->name : "Kokoro";
    const char *rsub = "on device";
    if (sel != NULL) {
        if (strcmp(sel->group, "On this computer") == 0) {
            rsub = (app->theme.skin == FARI_SKIN_LIQUID) ? "On device" : "on device";
        } else {
            rsub = sel->group;
        }
    }
    float rx = chip.x + m.chip_pad_x;
    float rlim = chip.x + chip.w - m.chip_pad_x - 16.0f * s;
    float nw = push_text_font(app, d, (fari_rect){rx, chip.y, fmaxf(20.0f, rlim - rx), chip.h}, rname,
                              app->skin->type.chip_name, p->chip_name, 0U, 0, true);
    if (rx + nw + 18.0f * s < rlim) {
        push_text_font(app, d, (fari_rect){rx + nw + 8.0f * s, chip.y, fmaxf(10.0f, rlim - (rx + nw + 8.0f * s)), chip.h},
                       rsub, app->skin->type.chip_sub, p->chip_sub, 0U, 0, true);
    }
    draw_icon_chevron(d, chip.x + chip.w - m.chip_pad_x - 4.0f * s, chip.y + chip.h * 0.5f, s, open, p->chevron, 0U);
}

/* Prep chip: the on/off switch and the "Prep" legend with the active model's short name in
 * small type underneath; clicking the label opens Settings at the Prep tab. */
static void draw_prep_chip(player_app *app, draw_ctx *d, const fari_compose_layout *L) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_rect chip = L->prep_toggle;
    const char *prep_be = active_prep_backend(app);
    bool prep_disabled = (prep_be == NULL);
    bool prep_on = (!prep_disabled && app->prep_enabled);
    bool chip_hov =
        (!prep_disabled && (app->hover_hit.kind == FARI_HIT_PREP_TOGGLE || app->hover_hit.kind == FARI_HIT_PREP_SETTINGS));
    bool label_hov = (app->hover_hit.kind == FARI_HIT_PREP_SETTINGS);

    uint32_t pfill = chip_hov ? brighten_hover(p->chip_fill, app->theme.dark_theme) : p->chip_fill;
    push_fill(d, chip, m.chip_radius, pfill, 0U);
    push_control_edge(app, d, chip, m.chip_radius, m.border_w > 0.0f ? m.border_w : 1.0f, p->chip_border, 0U);

    float pcy = chip.y + chip.h * 0.5f;
    uint32_t plbl_col = prep_disabled ? p->text3 : (label_hov ? p->accent : p->chip_name);
    const char *prep_title = m.lowercase ? "prep" : "Prep";
    const char *tiny = prep_disabled ? (m.lowercase ? "unavailable" : "Unavailable") : active_prep_short(app);
    fari_font tiny_font = app->skin->type.chip_sub;
    tiny_font.size = 7.0f;
    uint32_t tiny_col = (prep_on || label_hov) ? p->accent : p->chip_sub;
    float content_r = chip.x + chip.w - m.chip_pad_x;
    float label_x = 0.0f;
    if ((fari_switch_style)m.toggle == FARI_SWITCH_IOS) {
        float sw_x = chip.x + chip.w - 6.0f * s - 46.0f * s;
        draw_switch(app, d, sw_x, pcy, prep_on, prep_disabled, FARI_ANIM_SW_COMPOSE_PREP, 0U);
        label_x = chip.x + 14.0f * s;
        content_r = sw_x - 6.0f * s;
    } else {
        float sw_w = ((fari_switch_style)m.toggle == FARI_SWITCH_BOX) ? 10.0f * s : 24.0f * s;
        float x = chip.x + m.chip_pad_x;
        draw_switch(app, d, x, pcy, prep_on, prep_disabled, FARI_ANIM_SW_COMPOSE_PREP, 0U);
        label_x = x + sw_w + 7.0f * s;
    }
    float lw = fmaxf(16.0f * s, content_r - label_x);
    float title_h = chip.h * 0.56f;
    float tiny_h = chip.h * 0.36f;
    float stack_y = chip.y + (chip.h - title_h - tiny_h) * 0.5f + 1.0f * s;
    push_text_font(app, d, (fari_rect){label_x, stack_y, lw, title_h}, prep_title, app->skin->type.chip_name, plbl_col,
                   0U, 0, true);
    if (tiny != NULL) {
        push_text_font(app, d, (fari_rect){label_x, stack_y + title_h - 2.0f * s, lw, tiny_h}, tiny, tiny_font,
                       tiny_col, 0U, 0, true);
    }
}

static void draw_compose_recent(const player_app *app, draw_ctx *d, const fari_compose_layout *L,
                                const fari_rect *recent_clip) {
    if (!L->recent_visible || app->recent.count == 0U) {
        return;
    }
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool liquid = (m.header == FARI_HEADER_SHEET);
    bool glass = (app->skin->metrics.player == FARI_PLAYER_GLASS);
    bool sheet = liquid || glass;
    bool studio = (m.select == FARI_SELECT_TALLY);
    bool reader = (app->skin->metrics.player == FARI_PLAYER_READER);
    bool console = (m.header == FARI_HEADER_PROMPT);
    bool dark = app->theme.dark_theme;

    if (!L->recent_expanded || L->recent_shown == 0U) {
        const fari_recent_reading *newest = &app->recent.items[0];
        bool hovered = (app->hover_hit.kind == FARI_HIT_RECENT_TOGGLE);
        fari_rect row = L->recent_toggle;
        if (!sheet) {
            push_fill(d, (fari_rect){L->recent_box.x, L->recent_box.y - 3.0f * s, L->recent_box.w, 1.0f}, 0.0f,
                      p->divider, 0U);
        }
        if (hovered) {
            float hrad = sheet ? 10.0f * s : m.row_radius;
            push_fill(d, row, hrad, p->hover, 0U);
        }
        float px = sheet ? 10.0f * s : 2.0f * s;
        const char *lbl = m.lowercase ? "recent" : "Recent";
        fari_font lbl_font =
            sheet ? (fari_font){app->skin->type.group.role, 600U, fminf(app->skin->type.group.size, 12.5f)}
                  : app->skin->type.group;
        uint32_t lbl_col = (studio || console || reader) ? p->group : p->text;
        float lw = measure_text_logical_w(app, d, lbl, lbl_font);
        push_text_font(app, d, (fari_rect){row.x + px, row.y, lw + 4.0f * s, row.h}, lbl, lbl_font, lbl_col, 0U, 0,
                       true);

        float right_edge = row.x + row.w - px;
        float chev_cx = right_edge - 5.0f * s;
        draw_icon_chevron(d, chev_cx, row.y + row.h * 0.5f, s * 0.85f, false, hovered ? p->accent : p->text2, 0U);
        right_edge = chev_cx - 10.0f * s;

        char dur[32] = "";
        if (newest->has_audio && newest->has_duration) {
            fari_recent_format_duration(newest->has_duration, newest->audio_seconds, dur, sizeof dur);
        }
        if (dur[0] != '\0') {
            fari_font df = {app->skin->type.row_time.role, app->skin->type.row_time.weight,
                            fminf(app->skin->type.row_time.size, 12.5f)};
            float dw = measure_text_logical_w(app, d, dur, df);
            push_text_font(app, d, (fari_rect){right_edge - dw - 2.0f * s, row.y, dw + 2.0f * s, row.h}, dur, df,
                           p->row_time, 0U, 2, true);
            right_edge -= dw + 10.0f * s;
        }

        float tx = row.x + px + lw + 10.0f * s;
        float tw = fmaxf(20.0f, right_edge - tx);
        fari_font tf = {app->skin->type.row_name.role, 400U, fminf(app->skin->type.row_name.size, 12.5f)};
        const char *title_str = (newest->title[0] != '\0') ? newest->title : "Untitled";
        uint32_t title_col = sheet ? p->row_time : p->text;
        push_text_font(app, d, (fari_rect){tx, row.y, tw, row.h}, title_str, tf, title_col, 0U, 0, true);
        return;
    }

    /* Expanded section */
    uint16_t rclip = (recent_clip != NULL) ? push_clip(d, *recent_clip) : 0U;
    float brad = liquid ? 14.0f * s : m.field_radius;
    if (sheet) {
        uint32_t box_bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, L->recent_box, brad, box_bg, 0U);
    } else {
        push_fill(d, (fari_rect){L->recent_box.x, L->recent_box.y, L->recent_box.w, 1.0f}, 0.0f, p->divider, rclip);
    }

    /* Section header */
    fari_rect hdr = L->recent_toggle;
    bool hdr_hov = (app->hover_hit.kind == FARI_HIT_RECENT_TOGGLE);
    float hpx = sheet ? 9.0f * s : 0.0f;
    const char *hdr_lbl = m.lowercase ? "recent" : "Recent";
    fari_font hdr_font =
        sheet ? (fari_font){app->skin->type.group.role, 600U, fminf(app->skin->type.group.size, 12.5f)}
              : app->skin->type.group;
    uint32_t hdr_col = hdr_hov ? p->accent : (sheet ? p->text : p->group);
    float hlw = push_text_font(app, d, (fari_rect){hdr.x + hpx, hdr.y, 100.0f * s, hdr.h}, hdr_lbl, hdr_font, hdr_col,
                               rclip, 0, true);

    fari_font note_font = {app->skin->type.group_note.role, app->skin->type.group_note.weight,
                           fminf(app->skin->type.group_note.size, 12.0f)};
    const char *note_str = "the last five readings";
    if (sheet) {
        float nx = hdr.x + hpx + hlw + 8.0f * s;
        float nw = fmaxf(20.0f, (hdr.x + hdr.w - hpx) - nx);
        push_text_font(app, d, (fari_rect){nx, hdr.y, nw, hdr.h}, note_str, note_font, p->group_note, rclip, 2, true);
    } else {
        float right_limit = hdr.x + hdr.w;
        if (studio || reader) {
            const char *cli_hint = "fari readings";
            float chw = measure_text_logical_w(app, d, cli_hint, note_font);
            push_text_font(app, d, (fari_rect){right_limit - chw - 2.0f * s, hdr.y, chw + 2.0f * s, hdr.h}, cli_hint,
                           note_font, p->group_note, rclip, 2, true);
            right_limit -= chw + 10.0f * s;
        }
        float nx = hdr.x + hpx + hlw + 8.0f * s;
        float nw = fmaxf(20.0f, right_limit - nx);
        push_text_font(app, d, (fari_rect){nx, hdr.y, nw, hdr.h}, note_str, note_font, p->group_note, rclip, 0, true);
    }

    /* Reading rows */
    int64_t now_epoch = (int64_t)time(NULL);
    float rpx = sheet ? 9.0f * s : (console ? 4.0f * s : 6.0f * s);
    float psz = liquid ? 26.0f * s : (glass ? 24.0f * s : (console ? 20.0f * s : 22.0f * s));
    float row_rad = liquid ? 10.0f * s : (glass ? 10.0f * s : (studio ? 4.0f * s : (reader ? 8.0f * s : 2.0f * s)));
    float glyph_rad = (sheet || reader) ? (psz * 0.5f) : (studio ? 5.0f * s : 2.0f * s);

    fari_font title_font = {app->skin->type.row_name.role, app->skin->type.row_name.weight,
                            fminf(app->skin->type.row_name.size, 13.5f)};
    fari_font meta_font = {app->skin->type.row_sub.role, app->skin->type.row_sub.weight,
                           fminf(app->skin->type.row_sub.size, 11.5f)};
    fari_font dur_font = {app->skin->type.row_time.role, app->skin->type.row_time.weight,
                          fminf(app->skin->type.row_time.size, 12.5f)};
    fari_font tag_font = {app->skin->type.tag.role, 600U, fminf(app->skin->type.tag.size, 11.0f)};

    for (size_t i = 0U; i < L->recent_shown && i < app->recent.count; ++i) {
        const fari_recent_reading *it = &app->recent.items[i];
        fari_rect rr = L->recent_rows[i];
        bool over_trash =
            app->hover_hit.kind == FARI_HIT_RECENT_DELETE && app->hover_hit.item_index == (int32_t)i;
        bool active = over_trash || (app->recent_focus == (int32_t)i) ||
                      (app->hover_hit.kind == FARI_HIT_RECENT_ROW && app->hover_hit.item_index == (int32_t)i);

        if (active) {
            uint32_t hfill = p->sel_top;
            uint32_t hbrd = 0U;
            if (studio) {
                hfill = blend_alpha(p->accent, dark ? 34U : 36U);
            } else if (liquid) {
                hfill = mix_argb(p->hover, blend_alpha(p->accent, dark ? 64U : 48U), 0.35f);
            } else if (glass) {
                hfill = blend_alpha(p->accent, dark ? 44U : 28U);
                hbrd = blend_alpha(p->accent, dark ? 80U : 56U);
            } else if (console) {
                hfill = p->sel_top;
                hbrd = p->sel_border;
            }
            push_fill(d, rr, row_rad, hfill, rclip);
            if ((hbrd >> 24U) > 0U) {
                push_border(d, rr, row_rad, 1.0f, hbrd, rclip);
            }
        }
        if (!sheet && i + 1U < L->recent_shown) {
            push_fill(d, (fari_rect){rr.x, rr.y + rr.h - 1.0f, rr.w, 1.0f}, 0.0f, p->divider, rclip);
        }

        /* Play glyph */
        fari_rect pl = {rr.x + rpx, rr.y + (rr.h - psz) * 0.5f, psz, psz};
        uint32_t pl_fill = active ? p->accent : (sheet ? p->chip_fill : p->btn_fill);
        uint32_t pl_brd = active ? p->accent : (sheet ? 0U : p->btn_border);
        uint32_t pl_tri = active ? p->on_accent : p->text;
        if (!it->has_audio && !active) {
            pl_fill = dim_rgba(pl_fill, 140U);
            pl_brd = dim_rgba(pl_brd, 150U);
            pl_tri = dim_rgba(p->text2, 145U);
        }
        if ((pl_fill >> 24U) > 0U) {
            push_fill(d, pl, glyph_rad, pl_fill, rclip);
        }
        if ((pl_brd >> 24U) > 0U) {
            push_control_edge(app, d, pl, glyph_rad, 1.0f, pl_brd, rclip);
        }
        draw_icon_play(d, pl, s * 0.62f, pl_tri, rclip);

        /* Right side: duration or "Speak again" tag, and the trash in their place on the active row */
        float right_w = 0.0f;
        if (active) {
            fari_rect tr = fari_recent_delete_rect(rr, s);
            if (over_trash) {
                float side = fminf(26.0f * s, rr.h - 4.0f * s);
                fari_rect spot = {tr.x + (tr.w - side) * 0.5f, tr.y + (tr.h - side) * 0.5f, side, side};
                push_fill(d, spot, glyph_rad, blend_alpha(p->error, dark ? 56U : 36U), rclip);
            }
            draw_icon_trash(d, tr, 13.0f * s, over_trash ? p->error : p->text2, rclip);
            right_w = tr.w;
        } else if (!it->has_audio) {
            const char *tag_lbl = m.lowercase ? "speak again" : "Speak again";
            float tlw = measure_text_logical_w(app, d, tag_lbl, tag_font);
            float tpad = 6.0f * s;
            float th = 20.0f * s;
            float tw = tlw + 2.0f * tpad;
            fari_rect tr = {rr.x + rr.w - rpx - tw, rr.y + (rr.h - th) * 0.5f, tw, th};
            float trad = liquid ? 6.0f * s : ((reader || glass) ? th * 0.5f : (studio ? 4.0f * s : 2.0f * s));
            uint32_t tfill = active ? blend_alpha(p->accent, dark ? 44U : 30U) : p->tag_fill;
            uint32_t tbrd = active ? p->accent : (((p->tag_border >> 24U) > 0U) ? p->tag_border : p->divider);
            uint32_t tfg = active ? p->text : p->text2;
            if ((tfill >> 24U) > 0U) {
                push_fill(d, tr, trad, tfill, rclip);
            }
            if ((tbrd >> 24U) > 0U) {
                push_border(d, tr, trad, 1.0f, tbrd, rclip);
            }
            push_text_font(app, d, tr, tag_lbl, tag_font, tfg, rclip, 1, true);
            right_w = tw + 10.0f * s;
        } else if (it->has_duration) {
            char dur[32] = "";
            fari_recent_format_duration(it->has_duration, it->audio_seconds, dur, sizeof dur);
            if (dur[0] != '\0') {
                float dw = measure_text_logical_w(app, d, dur, dur_font);
                fari_rect dr = {rr.x + rr.w - rpx - dw - 2.0f * s, rr.y, dw + 2.0f * s, rr.h};
                push_text_font(app, d, dr, dur, dur_font, p->row_time, rclip, 2, true);
                right_w = dw + 10.0f * s;
            }
        }

        /* Title and meta lines */
        float tx = pl.x + pl.w + 10.0f * s;
        float tw_avail = fmaxf(20.0f, (rr.x + rr.w - rpx - right_w) - tx);
        const char *title_str = (it->title[0] != '\0') ? it->title : "Untitled";
        char meta[160] = "";
        fari_recent_format_meta(it, now_epoch, meta, sizeof meta);

        uint32_t tcol = it->has_audio ? p->row_name : p->text2;
        uint32_t mcol = it->has_audio ? p->row_sub : p->text3;
        float top_h = rr.h * 0.50f;
        fari_rect title_r = {tx, rr.y + 3.0f * s, tw_avail, top_h - 1.0f * s};
        fari_rect meta_r = {tx, rr.y + top_h + 1.0f * s, tw_avail, rr.h - top_h - 4.0f * s};
        push_text_font(app, d, title_r, title_str, title_font, tcol, rclip, 0, true);
        if (meta[0] != '\0') {
            push_text_font(app, d, meta_r, meta, meta_font, mcol, rclip, 0, true);
        }
    }
    if (glass && (p->field_border >> 24U) > 0U) {
        push_border(d, L->recent_box, brad, 1.0f, p->field_border, 0U);
    }
}

/* Draws an editable text area inside INNER: its text or PLACEHOLDER, the selection and the caret. */
static void draw_text_area(player_app *app, draw_ctx *d, ush_text_area *area, fari_rect inner,
                           const char *placeholder) {
    const fari_palette *p = &app->pal;
    uint16_t clip_id = push_clip(d, inner);
    umber_rect ti = umber_snap_rect(inner.x + d->ox, inner.y + d->oy, inner.w, inner.h,
                                    d->scale_x, d->scale_y);
    float ts = d->text_scale;
    ush_text_measure_umber_ctx mctx = {0};
    ush_text_area_ops ops = build_editor_ops(app, &mctx);
    float inner_w_px = ti.w;
    float inner_h_px = ti.h;
    ush_text_area_ensure_layout(area, inner_w_px, &ops);

    ush_text_view tv = ush_text_area_text(area);
    if (tv.len == 0U) {
        push_text_font(app, d, inner,
                       placeholder,
                       app->skin->type.editor, p->placeholder, clip_id, 0, false);
    } else {
        if (ush_text_area_has_selection(area)) {
            ush_rect sel_rects[32];
            size_t sc = ush_text_area_selection_rects(area, inner_w_px, inner_h_px, &ops, sel_rects, 32U);
            for (size_t i = 0U; i < sc && d->count < (uint32_t)MAX_DRAW_CMDS; ++i) {
                d->cmds[d->count++] = (umber_command){
                    .kind = UMBER_FILL,
                    .clip = clip_id,
                    .x = ti.x + roundf(sel_rects[i].x),
                    .y = ti.y + roundf(sel_rects[i].y),
                    .w = fmaxf(1.0f, roundf(sel_rects[i].width)),
                    .h = fmaxf(1.0f, roundf(sel_rects[i].height)),
                    .radii = {2.0f * ts, 2.0f * ts, 2.0f * ts, 2.0f * ts},
                    .colour = p->selection,
                };
            }
        }

        float scroll_y = ush_text_area_scroll_y(area);
        size_t lcount = ush_text_area_line_count(area);
        for (size_t i = 0U; i < lcount && d->count < (uint32_t)MAX_DRAW_CMDS; ++i) {
            ush_text_area_line line = {0};
            if (!ush_text_area_line_at(area, i, &line)) {
                continue;
            }
            float ly = line.y - scroll_y;
            if (ly + line.height < 0.0f || ly > inner_h_px) {
                continue;
            }
            size_t llen = (line.byte_end > line.byte_start) ? (line.byte_end - line.byte_start) : 0U;
            if (llen == 0U || line.byte_end > tv.len) {
                continue;
            }
            const char *owned = arena_copy(d, tv.data + line.byte_start, llen);
            if (owned == NULL) {
                break;
            }
            d->cmds[d->count++] = (umber_command){
                .kind = UMBER_TEXT,
                .clip = clip_id,
                .x = ti.x,
                .y = ti.y + roundf(ly),
                .w = inner_w_px,
                .h = ceilf(line.height) + 2.0f,
                .colour = p->field_text,
                .p = {mctx.size, (float)mctx.weight, 1.0f, 0.0f},
                .ref = mctx.family,
                .length = (uint32_t)llen,
                .text = owned,
            };
        }
    }

    if (ush_text_area_is_focused(area) && !app->picker_open) {
        ush_rect cr = {0};
        if (ush_text_area_caret_rect(area, inner_w_px, &ops, &cr) && d->count < (uint32_t)MAX_DRAW_CMDS) {
            d->cmds[d->count++] = (umber_command){
                .kind = UMBER_FILL,
                .clip = clip_id,
                .x = ti.x + roundf(cr.x),
                .y = ti.y + roundf(cr.y),
                .w = fmaxf(1.0f, roundf(1.5f * ts)),
                .h = roundf(fmaxf(cr.height, mctx.size * 1.15f)),
                .colour = p->caret,
            };
        }
    }
}

/* "35 voices match", or a warning when there is none. False when the voice data cannot tell. */
static bool format_match_note(const player_app *app, const char *accent, const char *gender, char *out, size_t cap,
                              bool *none) {
    const fari_cast_family *fam = fari_cast_active_family(&app->catalog, home_family(app));
    size_t n = 0U;
    *none = false;
    if (!fari_voice_match_count(fam, route_accents(app, compose_route(app)), &app->catalog.voice_prefs, accent, gender,
                                &n)) {
        return false;
    }
    *none = n == 0U;
    if (n == 0U) {
        snprintf(out, cap, "No voice matches, so the usual one reads");
    } else if (n >= 1000U) {
        snprintf(out, cap, "%zu,%03zu voices match", n / 1000U, n % 1000U);
    } else {
        snprintf(out, cap, "%zu voice%s", n, (n == 1U) ? " matches" : "s match");
    }
    out[0] = app->skin->metrics.lowercase ? (char)tolower((unsigned char)out[0]) : out[0];
    return true;
}

/* Dims what was drawn since command FIRST by K, and to nothing over the FADE beyond LEFT and RIGHT. */
static void fade_text_outside(draw_ctx *d, uint32_t first, float left, float right, float fade, float k) {
    for (uint32_t i = first; i < d->count; ++i) {
        umber_command *c = &d->cmds[i];
        float x0 = c->x / d->scale_x - d->ox;
        float x1 = x0 + c->w / d->scale_x;
        float out = fmaxf(left - x0, x1 - right);
        float a = k * fmaxf(0.0f, 1.0f - fmaxf(0.0f, out) / (2.0f * fade));
        c->colour = scale_alpha(c->colour, a);
        c->colour2 = scale_alpha(c->colour2, a);
    }
}

/* A choice among several standing side by side: lit while chosen, bare otherwise. */
static void draw_choice_pill(const player_app *app, draw_ctx *d, fari_rect r, const char *label, bool chosen, bool hot,
                             uint16_t clip) {
    const fari_palette *p = &app->pal;
    float rad = strip_radius(app, 7.0f);
    if (chosen && app->theme.skin == FARI_SKIN_LIQUID) {
        draw_strip_thumb(app, d, r, false, clip);
    } else if (chosen) {
        push_fill(d, r, rad, scale_alpha(p->text, 0.12f), clip);
    } else if (hot) {
        push_fill(d, r, rad, p->hover, clip);
    }
    push_text_font(app, d, r, label, app->skin->type.pill_small, (chosen || hot) ? p->text : p->text2, clip, 1, true);
}

/* The voice of the next reading: who, with which accent, and what that comes to. */
static void draw_voice_tray(player_app *app, draw_ctx *d, const fari_compose_layout *L) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    static const char *const who_cap[FARI_STEER_VOICES] = {"Usual", "Female", "Male", "Surprise me"};
    static const char *const who_low[FARI_STEER_VOICES] = {"usual", "female", "male", "surprise me"};
    const char *const *who = m.lowercase ? who_low : who_cap;
    if (L->steer_who[0].h > 0.0f) {
        const fari_rect *a = &L->steer_who[0];
        const fari_rect *z = &L->steer_who[FARI_STEER_VOICES - 1];
        fari_rect track = {a->x, a->y, z->x + z->w - a->x, a->h};
        push_fill(d, track, strip_radius(app, 7.0f), strip_ground(app), 0U);
        float at = ui_anim_sample(app, FARI_ANIM_SEG_READING_WHO, (float)reading_who(app), FARI_UI_ANIM_SEG_MS);
        fari_rect thumb = interp_rect_strip(L->steer_who, FARI_STEER_VOICES, at);
        draw_strip_thumb(app, d, thumb, false, 0U);
        if (app->theme.skin != FARI_SKIN_LIQUID) {
            push_border(d, thumb, strip_radius(app, 7.0f), 1.0f, p->btn_border, 0U);
        }
        if (app->tray_row == 1U) {
            push_border(d, thumb, strip_radius(app, 7.0f), 1.5f, p->accent, 0U);
        }
        for (int32_t i = 0; i < (int32_t)FARI_STEER_VOICES; ++i) {
            bool on = i == reading_who(app);
            bool hot = app->hover_hit.kind == FARI_HIT_STEER_WHO && app->hover_hit.item_index == i;
            push_text_font(app, d, L->steer_who[i], who[i], app->skin->type.pill_small,
                           (on || hot) ? p->text : p->text2, 0U, 1, true);
        }
    }
    if (L->steer_accents.h > 0.0f) {
        fari_accent_choices choices;
        accent_choices(app, &choices);
        fari_rect pills[FARI_MAX_ACCENTS + 3];
        float whole = fari_layout_accent_strip(app->skin, s, L->steer_accents, &choices, app->accent_scroll, pills);
        size_t chosen = app->reading_surprise ? SIZE_MAX : fari_accent_choices_find(&choices, app->reading_accent);
        uint32_t first = d->count;
        uint16_t clip = push_clip(d, L->steer_accents);
        for (size_t i = 0U; i < choices.count; ++i) {
            if (pills[i].x + pills[i].w < L->steer_accents.x || pills[i].x > L->steer_accents.x + L->steer_accents.w) {
                continue;
            }
            bool hot = app->hover_hit.kind == FARI_HIT_STEER_ACCENT && app->hover_hit.item_index == (int32_t)i;
            draw_choice_pill(app, d, pills[i], choices.items[i].label, i == chosen, hot, clip);
            if (i == chosen && app->tray_row == 2U) {
                push_border(d, pills[i], strip_radius(app, 7.0f), 1.5f, p->accent, clip);
            }
        }
        /* The strip fades where it goes on, so a cut name reads as more to come. */
        float fade = 26.0f * s;
        float left = L->steer_accents.x + ((app->accent_scroll > 1.0f) ? fade : 0.0f);
        bool more = whole - app->accent_scroll > L->steer_accents.w + 1.0f;
        float right = L->steer_accents.x + L->steer_accents.w - (more ? fade : 0.0f);
        fade_text_outside(d, first, left, right, fade, app->reading_surprise ? 0.45f : 1.0f);
    }
    if (L->steer_note.h > 0.0f) {
        char note[96];
        bool warn = reading_voice_warning(app, note, sizeof note);
        const fari_voice_prefs *vp = &app->catalog.voice_prefs;
        const fari_cast_family *home = fari_cast_active_family(&app->catalog, home_family(app));
        const char *own = (home != NULL) ? fari_voice_pref_find(vp->accents, vp->accent_count, home->id) : NULL;
        const char *accent = (app->reading_accent[0] != '\0') ? app->reading_accent
                                                              : ((own != NULL) ? own : vp->accent.value);
        const char *gender = (app->reading_gender[0] != '\0') ? app->reading_gender : vp->gender.value;
        if (app->reading_surprise && !warn) {
            snprintf(note, sizeof note, "%s", m.lowercase ? "anyone at all, for this reading" : "Anyone at all, for this reading");
        } else if (!warn && !reading_voice_set(app)) {
            snprintf(note, sizeof note, "%s", m.lowercase ? "for this reading only" : "For this reading only");
        } else if (!warn && !format_match_note(app, accent, gender, note, sizeof note, &warn)) {
            snprintf(note, sizeof note, "%s", m.lowercase ? "for this reading only" : "For this reading only");
        }
        note[0] = m.lowercase ? (char)tolower((unsigned char)note[0]) : note[0];
        push_text_font(app, d, L->steer_note, note, app->skin->type.kbd, warn ? p->warning : p->text2, 0U, 0, true);
    }
}

/* The one-reading instruction with the voice of this reading at its end. It is a chip among the chips below it. */
static void draw_steer_line(player_app *app, draw_ctx *d, const fari_compose_layout *L) {
    if (L->steer_box.h <= 0.0f || app->steer_editor == NULL) {
        return;
    }
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool focused = steer_has_focus(app) && !app->picker_open;
    float line_h = L->steer_icon.h;
    float rad = resolve_rad((fari_rect){0.0f, 0.0f, L->steer_box.w, line_h}, m.chip_radius);
    push_fill(d, L->steer_box, rad, p->chip_fill, 0U);
    push_control_edge(app, d, L->steer_box, rad, m.border_w > 0.0f ? m.border_w : 1.0f, p->chip_border, 0U);

    /* While the box moves it uncovers its content, which comes up as the room does. */
    bool moving = app->steer_moving && app->morph.active;
    bool had_clip = d->has_frame_clip;
    fari_rect outer = d->frame_clip;
    uint32_t start = d->count;
    uint16_t box_clip = 0U;
    if (moving) {
        d->frame_clip = had_clip ? rect_intersect(L->steer_box, outer) : L->steer_box;
        d->has_frame_clip = true;
        box_clip = push_clip(d, L->steer_box);
    }

    draw_icon_steer(d, L->steer_icon, 14.0f * s, focused ? p->text : p->text2, 0U);
    draw_text_area(app, d, app->steer_editor, L->steer_inner,
                   m.lowercase ? "how should it sound?" : "How should it sound?");
    if (L->btn_steer_clear.w > 0.0f) {
        draw_icon_close(d, L->btn_steer_clear, 9.0f * s,
                        (app->hover_hit.kind == FARI_HIT_STEER_CLEAR) ? p->text : p->text3, 0U);
    }

    fari_rect v = L->btn_steer_voice;
    bool hot = app->hover_hit.kind == FARI_HIT_STEER_VOICE;
    bool lit = reading_voice_set(app) || app->voice_tray;
    float vrad = fmaxf(0.0f, rad - (v.y - L->steer_box.y));
    uint32_t vfill = lit ? p->btn_fill : strip_ground(app);
    push_fill(d, v, vrad, hot ? brighten_hover(vfill, app->theme.dark_theme) : vfill, 0U);
    if (lit) {
        push_control_edge(app, d, v, vrad, 1.0f, p->btn_border, 0U);
    }
    float x = v.x + 12.0f * s;
    float right = v.x + v.w - 22.0f * s;
    char label[64];
    reading_voice_label(app, label, sizeof label);
    fari_font font = app->skin->type.pill_small;
    float lw = measure_text_logical_w(app, d, label, font);
    const char *doubt = reading_voice_doubt(app);
    if (doubt != NULL && x + lw + 6.0f * s + measure_text_logical_w(app, d, doubt, app->skin->type.kbd) > right + 1.0f) {
        push_fill(d, (fari_rect){x, v.y + v.h * 0.5f - 3.0f * s, 6.0f * s, 6.0f * s}, -1.0f, p->warning, 0U);
        x += 12.0f * s;
        doubt = NULL;
    }
    push_text_font(app, d, (fari_rect){x, v.y, fmaxf(8.0f, right - x + 2.0f), v.h}, label, font,
                   reading_voice_set(app) ? p->text : p->text2, 0U, 0, true);
    if (doubt != NULL) {
        push_text_font(app, d, (fari_rect){x + lw + 6.0f * s, v.y, fmaxf(8.0f, right - x - lw), v.h}, doubt,
                       app->skin->type.kbd, p->warning, 0U, 0, true);
    }
    draw_icon_chevron(d, v.x + v.w - 13.0f * s, v.y + v.h * 0.5f, s * 0.8f, app->voice_tray, p->text2, 0U);
    draw_voice_tray(app, d, L);

    if (moving) {
        float shown = fminf(1.0f, L->steer_box.h / line_h);
        for (uint32_t i = start; i < d->count; ++i) {
            d->cmds[i].clip = (d->cmds[i].clip == 0U) ? box_clip : d->cmds[i].clip;
            d->cmds[i].colour = scale_alpha(d->cmds[i].colour, shown * shown);
            d->cmds[i].colour2 = scale_alpha(d->cmds[i].colour2, shown * shown);
        }
        d->has_frame_clip = had_clip;
        d->frame_clip = outer;
    }
}

static void draw_compose_ui(player_app *app, draw_ctx *d, float w, float h) {
    measure_steer(app, w);
    find_box_picture(app);
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_rect recent_clip = {0};
    bool recent_clip_active = false;
    fari_compose_layout L;
    if (app->morph.active && app->morph_kind == FARI_MORPH_RECENT_TOGGLE) {
        float prog = app->morph_recent_start_prog + (1.0f - app->morph_recent_start_prog) * app->morph_ease;
        L = fari_layout_compose_steer_morph(app->skin, s, w, h, app->has_audio, app->recent.count,
                                             app->morph_recent_from_h, app->morph_recent_from_expanded,
                                             app->morph_recent_to_h, app->morph_recent_to_expanded,
                                             app->morph_recent_expanded_h, prog, &recent_clip, &recent_clip_active,
                                            compose_steer_slot(app));
        fari_compose_add_capture(app->skin, s, app->scroll.offered, app->box_picture[0] != '\0', &L);
    } else {
        L = compose_layout(app, w, h);
    }

    /* Header */
    if (m.header == FARI_HEADER_SHEET) {
        draw_header_btn(app, d, L.btn_close, NULL, true, false, app->hover_hit.kind == FARI_HIT_BTN_CLOSE, 0U);
        push_text_font(app, d, L.title, app->skin->title, app->skin->type.wordmark, p->wordmark, 0U, 1, true);
        if (app->has_audio) {
            draw_header_btn(app, d, L.btn_back_playback, NULL, false, false,
                            app->hover_hit.kind == FARI_HIT_BTN_BACK_PLAYBACK, 0U);
            draw_icon_play(d, L.btn_back_playback, s * 0.85f, p->hbtn_text, 0U);
        }
        draw_header_btn(app, d, L.btn_customize, NULL, false, true, app->hover_hit.kind == FARI_HIT_BTN_CUSTOMIZE, 0U);
    } else if (m.header == FARI_HEADER_PROMPT) {
        float fw = push_text_font(app, d, L.title, "fari", app->skin->type.wordmark, p->wordmark, 0U, 0, true);
        push_text_font(app, d, (fari_rect){L.title.x + fw + 2.0f * s, L.title.y, fmaxf(10.0f, L.title.w - fw), L.title.h},
                       " ~ compose", app->skin->type.hbtn, p->wordmark2, 0U, 0, true);
        if (app->has_audio) {
            draw_header_btn(app, d, L.btn_back_playback, "player", false, false,
                            app->hover_hit.kind == FARI_HIT_BTN_BACK_PLAYBACK, 0U);
        }
        draw_header_btn(app, d, L.btn_customize, "settings", false, false, app->hover_hit.kind == FARI_HIT_BTN_CUSTOMIZE,
                        0U);
        draw_header_btn(app, d, L.btn_close, NULL, true, false, app->hover_hit.kind == FARI_HIT_BTN_CLOSE, 0U);
        push_fill(d, (fari_rect){L.header.x, L.header.y + L.header.h + 7.0f * s, L.header.w, 1.0f}, 0.0f, p->divider,
                  0U);
    } else {
        push_text_font(app, d, L.title, app->skin->title, app->skin->type.wordmark, p->wordmark, 0U, 0, true);
        if (app->has_audio) {
            draw_header_btn(app, d, L.btn_back_playback, "Player", false, false,
                            app->hover_hit.kind == FARI_HIT_BTN_BACK_PLAYBACK, 0U);
        }
        draw_header_btn(app, d, L.btn_customize, "Settings", false, false,
                        app->hover_hit.kind == FARI_HIT_BTN_CUSTOMIZE, 0U);
        draw_header_btn(app, d, L.btn_close, NULL, true, false, app->hover_hit.kind == FARI_HIT_BTN_CLOSE, 0U);
    }

    /* Text area */
    if (m.field == FARI_FIELD_RULE) {
        push_fill(d, (fari_rect){L.text_area.x, L.text_area.y + L.text_area.h - 1.0f, L.text_area.w, 1.0f}, 0.0f,
                  p->field_border, 0U);
    } else {
        push_fill(d, L.text_area, m.field_radius, p->field_fill, 0U);
        uint32_t fbrd = (app->editor != NULL && ush_text_area_is_focused(app->editor) && !app->picker_open &&
                         (p->field_border >> 24U) > 0U)
                            ? blend_alpha(p->caret, 128U)
                            : p->field_border;
        push_control_edge(app, d, L.text_area, m.field_radius, 1.0f, fbrd, 0U);
    }
    if (app->keep_nothing && m.field == FARI_FIELD_RULE) {
        push_fill(d, (fari_rect){L.text_area.x, L.text_area.y + L.text_area.h - 2.0f * s, L.text_area.w, 2.0f * s},
                  0.0f, GHOST_PURPLE, 0U);
    } else if (app->keep_nothing) {
        push_border(d, L.text_area, m.field_radius, 1.5f * s, GHOST_PURPLE, 0U);
    }

    if (app->editor != NULL) {
        draw_text_area(app, d, app->editor, L.text_inner,
                       m.lowercase ? "type or paste text to speak..." : "Type or paste text to speak...");
    }
    draw_steer_line(app, d, &L);
    fari_steer_slot slot = compose_steer_slot(app);
    app->steer_drawn_h =
        (slot.moving_h > 0.0f) ? slot.moving_h : fari_steer_height(app->skin, app->ui_scale, steer_slot_at_rest(app));
    app->steer_drawn_tray = slot.tray;

    /* Floating bottom-right quick-action pill and fade-animated inline hover hint. */
    {
        bool dark = app->theme.dark_theme;
        bool liquid = (m.header == FARI_HEADER_SHEET);
        bool console = (m.header == FARI_HEADER_PROMPT);
        bool glass = ((fari_player_style)m.player == FARI_PLAYER_GLASS);
        bool reader = (m.field == FARI_FIELD_RULE);
        bool has_text = compose_editor_has_text(app);

        bool snap_hint = app->theme.reduced_motion || (app->offscreen.enabled && app->offscreen.settle_animations);
        step_compose_text_hint(app, mono_ms(), snap_hint);
        if (app->text_hint_alpha > 0.004f && app->text_hint_text[0] != '\0' && L.text_action_hint.w > 12.0f * s) {
            if (app->forget.offered) {
                L.text_action_hint.w = fmaxf(0.0f, L.btn_undo.x - 6.0f * s - L.text_action_hint.x);
            }
            uint16_t hclip = push_clip(d, L.text_action_hint);
            uint8_t ha = (uint8_t)lroundf(fminf(1.0f, fmaxf(0.0f, app->text_hint_alpha)) * 255.0f);
            fari_rect hbox = {L.text_action_hint.x, L.text_action_pill.y, L.text_action_hint.w, L.text_action_pill.h};
            uint32_t hcol = app->text_hint_shown_warning ? p->warning : p->text2;
            if (app->text_hint_shown_mode == TEXT_HINT_UNKEPT) {
                hcol = dark ? 0xFFFFA3B9U : 0xFFD9286DU; /* #B9A3FF, #6D28D9 */
            }
            char hint[sizeof app->text_hint_text];
            snprintf(hint, sizeof hint, "%s", app->text_hint_text);
            char *aside = strstr(hint, " (");
            if (aside != NULL && measure_text_logical_w(app, d, hint, app->skin->type.kbd) > hbox.w) {
                *aside = '\0'; /* whole words read better than a cut remark */
            }
            push_text_font(app, d, hbox, hint, app->skin->type.kbd, dim_rgba(hcol, ha), hclip, 0,
                           true);
        }

        float pill_r = liquid ? -1.0f : (console ? 2.0f * s : fminf(8.0f * s, L.text_action_pill.h * 0.40f));
        float btn_r = liquid ? -1.0f : (console ? 1.5f * s : fminf(6.0f * s, L.btn_text_paste.h * 0.35f));
        uint32_t pill_fill = 0U;
        uint32_t pill_brd = 0U;
        if (liquid) {
            pill_fill = p->chip_fill;
            pill_brd = p->chip_border;
        } else if (glass) {
            pill_fill = dark ? pack_ui_rgba(255U, 255U, 255U, 24U) : pack_ui_rgba(255U, 255U, 255U, 175U);
            pill_brd = dark ? pack_ui_rgba(255U, 255U, 255U, 42U) : pack_ui_rgba(255U, 255U, 255U, 220U);
        } else if (console) {
            pill_fill = blend_alpha(p->card_top, 238U);
            pill_brd = blend_alpha(p->chip_border, 230U);
        } else if (reader) {
            pill_fill = blend_alpha(p->chip_fill, 230U);
            pill_brd = blend_alpha(p->chip_border, 215U);
        } else {
            pill_fill = blend_alpha(p->chip_fill, 235U);
            pill_brd = blend_alpha(p->chip_border, 210U);
        }
        push_fill(d, L.text_action_pill, pill_r, pill_fill, 0U);
        push_control_edge(app, d, L.text_action_pill, pill_r, 1.0f, pill_brd, 0U);

        fari_text_action_metrics tm = fari_compose_text_action_metrics(&app->skin->metrics, s);

        if (app->forget.offered) {
            bool hov_undo = app->hover_hit.kind == FARI_HIT_BTN_UNDO;
            push_fill(d, L.btn_undo, btn_r, blend_alpha(p->accent, hov_undo ? 70U : 36U), 0U);
            push_text_font(app, d, L.btn_undo, m.lowercase ? "undo" : "Undo", app->skin->type.pill_small, p->text, 0U,
                           1, true);
        }

        uint32_t sep_col = (glass || liquid)
                               ? (dark ? pack_ui_rgba(255U, 255U, 255U, 34U) : pack_ui_rgba(0U, 0U, 0U, 26U))
                               : blend_alpha(p->divider, 190U);
        float sep_y = L.text_action_pill.y + (L.text_action_pill.h - tm.sep_h) * 0.5f;

        /* What the last capture offers */
        const struct {
            fari_rect at;
            fari_hit_kind kind;
        } offers[2] = {{L.btn_text_scroll, FARI_HIT_BTN_SCROLL}, {L.btn_text_picture, FARI_HIT_BTN_PICTURE}};
        for (size_t i = 0U; i < 2U; ++i) {
            fari_rect at = offers[i].at;
            if (at.w <= 0.0f) {
                continue;
            }
            bool hov = !app->picker_open && app->hover_hit.kind == offers[i].kind;
            if (hov) {
                push_fill(d, at, btn_r, blend_alpha(p->accent, dark ? 44U : 28U), 0U);
            }
            uint32_t ink = hov ? p->accent : p->text2;
            if (offers[i].kind == FARI_HIT_BTN_SCROLL) {
                draw_icon_scroll_page(d, at, tm.select_icon_sz, ink, 0U);
            } else {
                draw_icon_picture(d, at, tm.select_icon_sz, ink, 0U);
            }
        }
        if (L.btn_text_picture.w > 0.0f || L.btn_text_scroll.w > 0.0f) {
            push_fill(d, (fari_rect){L.btn_text_steer.x - (tm.sep_space + tm.sep_w) * 0.5f, sep_y, tm.sep_w, tm.sep_h},
                      0.0f, sep_col, 0U);
        }

        /* Lit while the line is open, and while a closed one still holds something for the next reading */
        bool steer_set = steer_has_text(app) || reading_voice_set(app);
        bool hov_steer = !app->picker_open && app->hover_hit.kind == FARI_HIT_BTN_TEXT_STEER;
        if (hov_steer || steer_set) {
            push_fill(d, L.btn_text_steer, btn_r, blend_alpha(p->accent, dark ? 44U : 28U), 0U);
        }
        draw_icon_steer(d, L.btn_text_steer, tm.select_icon_sz,
                        (steer_set || app->steer_open) ? p->accent : (hov_steer ? p->text : p->text2), 0U);

        /* Ghost toggle: filled purple while on, so it reads at a glance */
        bool hov_ghost = (!app->picker_open && app->hover_hit.kind == FARI_HIT_BTN_TEXT_GHOST);
        uint32_t fg_ghost = p->text2;
        if (app->keep_nothing) {
            push_fill(d, L.btn_text_ghost, btn_r, GHOST_PURPLE, 0U);
            fg_ghost = pack_ui_rgba(255U, 255U, 255U, 255U);
        } else if (hov_ghost) {
            push_fill(d, L.btn_text_ghost, btn_r, blend_alpha(GHOST_PURPLE, dark ? 72U : 44U), 0U);
            fg_ghost = p->text;
        }
        draw_icon_ghost(d, L.btn_text_ghost, tm.select_icon_sz * 1.12f, fg_ghost, 0U);
        push_fill(d, (fari_rect){L.btn_text_ghost.x + L.btn_text_ghost.w + (tm.sep_space - tm.sep_w) * 0.5f, sep_y,
                                 tm.sep_w, tm.sep_h}, 0.0f, sep_col, 0U);

        /* 1. Paste button (icon + label) */
        bool hov_paste = (!app->picker_open && app->hover_hit.kind == FARI_HIT_BTN_TEXT_PASTE);
        if (hov_paste) {
            push_fill(d, L.btn_text_paste, btn_r, blend_alpha(p->accent, dark ? 44U : 28U), 0U);
        }
        uint32_t fg_paste = hov_paste ? p->accent : mix_argb(p->text, p->text2, 0.12f);
        fari_rect ic_r = {L.btn_text_paste.x + tm.paste_pad_l, L.btn_text_paste.y, tm.paste_icon_sz,
                          L.btn_text_paste.h};
        draw_icon_clipboard(d, ic_r, tm.paste_icon_sz, fg_paste, 0U);
        float lbl_x = ic_r.x + tm.paste_icon_sz + tm.icon_gap;
        float lbl_w = fmaxf(8.0f, (L.btn_text_paste.x + L.btn_text_paste.w - tm.paste_pad_r) - lbl_x);
        push_text_font(app, d, (fari_rect){lbl_x, L.btn_text_paste.y, lbl_w, L.btn_text_paste.h},
                       m.lowercase ? "paste" : "Paste", app->skin->type.pill_small, fg_paste, 0U, 0, true);

        /* Vertical separator */
        float sep_x = L.btn_text_paste.x + L.btn_text_paste.w + (tm.sep_space - tm.sep_w) * 0.5f;
        push_fill(d, (fari_rect){sep_x, sep_y, tm.sep_w, tm.sep_h}, 0.0f, sep_col, 0U);

        /* 2. Select all icon button */
        bool hov_sel = (has_text && !app->picker_open && app->hover_hit.kind == FARI_HIT_BTN_TEXT_SELECT_ALL);
        if (hov_sel) {
            push_fill(d, L.btn_text_select_all, btn_r,
                      dark ? pack_ui_rgba(255U, 255U, 255U, 28U) : pack_ui_rgba(0U, 0U, 0U, 18U), 0U);
        }
        uint32_t fg_sel = !has_text ? dim_rgba(p->text2, 77U) : (hov_sel ? p->text : p->text2);
        draw_icon_select_all(d, L.btn_text_select_all, tm.select_icon_sz, fg_sel, 0U);

        /* 3. Clear icon button */
        bool hov_clr = (has_text && !app->picker_open && app->hover_hit.kind == FARI_HIT_BTN_TEXT_CLEAR);
        if (hov_clr) {
            push_fill(d, L.btn_text_clear, btn_r, blend_alpha(p->error, dark ? 48U : 30U), 0U);
        }
        uint32_t fg_clr = !has_text ? dim_rgba(p->text2, 77U) : (hov_clr ? p->error : p->text2);
        draw_icon_close(d, L.btn_text_clear, tm.close_icon_sz, fg_clr, 0U);
    }

    /* Chip row. When the route dropdown is open, the model chip widens right over the prep chip
     * and squares the corners it shares with the list card so chip and card read as one shape. */
    bool morphing = (app->picker_t > 0.0f);
    float widen = morphing ? picker_widen(app->picker_t) : 0.0f;
    float grow = morphing ? picker_grow(app->picker_t) : 0.0f;
    /* The covered chip is left out once the widening chip hides it, so its text never shows
     * through the near-opaque fill. */
    bool covered = widen >= 0.999f;
    if (!covered) {
        draw_prep_chip(app, d, &L);
    }
    fari_rect chip = L.route_picker;
    chip.w += (L.prep_toggle.x + L.prep_toggle.w - chip.x - chip.w) * widen;
    draw_route_chip(app, d, &L, chip, morphing, widen, grow);

    /* Action buttons */
    const char *region = region_label(app);
    bool finish = app->capture.step == CAPTURE_SCROLLING;
    uint32_t region_ink = finish ? p->pri_text : p->btn_text;
    const char *kbd_speak = m.kbd_hints ? (m.lowercase ? "C-ret" : "Ctrl Enter") : NULL;
    if (m.icons) {
        draw_skin_button(app, d, L.btn_speak, m.btn_radius, NULL, NULL, app->skin->type.button_pri, true,
                         app->hover_hit.kind == FARI_HIT_BTN_SPEAK, false, 0U);
        float lw = measure_text_logical_w(app, d, app->skin->speak_label, app->skin->type.button_pri);
        float tot = 15.0f * s + 7.0f * s + lw;
        float bx = L.btn_speak.x + (L.btn_speak.w - tot) * 0.5f;
        draw_icon_play(d, (fari_rect){bx, L.btn_speak.y, 15.0f * s, L.btn_speak.h}, s, p->pri_text, 0U);
        push_text_font(app, d, (fari_rect){bx + 21.0f * s, L.btn_speak.y, lw + 4.0f, L.btn_speak.h},
                       app->skin->speak_label, app->skin->type.button_pri, p->pri_text, 0U, 0, true);

        draw_skin_button(app, d, L.btn_region, m.btn_radius, NULL, NULL, app->skin->type.button, finish,
                         app->hover_hit.kind == FARI_HIT_BTN_REGION, false, 0U);
        float rlw = measure_text_logical_w(app, d, region, app->skin->type.button);
        float rtot = 16.0f * s + 6.0f * s + rlw;
        float rbx = L.btn_region.x + (L.btn_region.w - rtot) * 0.5f;
        draw_icon_region(d, rbx + 7.0f * s, L.btn_region.y + L.btn_region.h * 0.5f, s, region_ink, 0U);
        push_text_font(app, d, (fari_rect){rbx + 20.0f * s, L.btn_region.y, rlw + 4.0f, L.btn_region.h}, region,
                       app->skin->type.button, region_ink, 0U, 0, true);
    } else {
        draw_skin_button(app, d, L.btn_speak, m.btn_radius, app->skin->speak_label, kbd_speak,
                         app->skin->type.button_pri, true, app->hover_hit.kind == FARI_HIT_BTN_SPEAK, false, 0U);
        draw_skin_button(app, d, L.btn_region, m.btn_radius, region, NULL, app->skin->type.button, finish, app->hover_hit.kind == FARI_HIT_BTN_REGION, false, 0U);
    }

    draw_compose_recent(app, d, &L, recent_clip_active ? &recent_clip : NULL);

    if (app->picker_open && app->menu_surface == NULL) {
        draw_picker_panel(app, d, true);
    }
}

static void format_timecode(double secs, char *out, size_t cap) {
    if (secs < 0.0 || !isfinite(secs)) {
        secs = 0.0;
    }
    int total = (int)floor(secs + 0.5);
    snprintf(out, cap, "%d:%02d", total / 60, total % 60);
}

static void draw_player_widget(player_app *app, draw_ctx *d, fari_rect r, double playhead);
static void draw_close_glyph(const player_app *app, draw_ctx *d, fari_rect r);

static void draw_playback_loading(player_app *app, draw_ctx *d, float w, float h) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool capturing = (app->job.state == FARI_JOB_CAPTURING);
    fari_job_layout L = fari_layout_job_offer(app->skin, s, w, h, app->job.state, app->scroll.offered);
    double elapsed_s = (double)(mono_ms() - app->job.started_ms) / 1000.0;

    draw_player_widget(app, d, L.status_bar, 0.0);

    char line1[96];
    char line2[128];
    if (capturing) {
        snprintf(line1, sizeof line1, "Capturing scroll");
        snprintf(line2, sizeof line2, "Scroll, then Finish (%.1fs)", elapsed_s);
    } else {
        snprintf(line1, sizeof line1, "%s", app->job.stage[0] != '\0' ? app->job.stage : "Starting...");
        snprintf(line2, sizeof line2, "%.64s \xC2\xB7 %.1fs",
                 app->job.route_label[0] != '\0' ? app->job.route_label : "fari", elapsed_s);
    }
    push_text_font(app, d, L.message_area, line1, app->skin->type.pill_label, p->text, 0U, 0, true);
    const char *notice = fari_notice_active_text(&app->notice, mono_ms());
    if (notice[0] != '\0') {
        push_text_font(app, d, L.elapsed_label, notice, app->skin->type.pill_time, p->warning, 0U, 0, true);
    } else {
        push_text_font(app, d, L.elapsed_label, line2, app->skin->type.pill_time, p->text2, 0U, 0, true);
    }
    if (capturing) {
        draw_skin_button(app, d, L.btn_back, (m.pill_radius < 0.0f) ? -1.0f : m.btn_radius,
                         m.lowercase ? "finish" : "Finish", NULL, app->skin->type.pill_small, true,
                         app->hover_hit.kind == FARI_HIT_BTN_FINISH_CAPTURE, false, 0U);
    } else {
        draw_skin_button(app, d, L.btn_back, (m.pill_radius < 0.0f) ? -1.0f : m.btn_radius,
                         m.lowercase ? "back" : "Back", NULL, app->skin->type.pill_small, false,
                         app->hover_hit.kind == FARI_HIT_BTN_BACK_COMPOSE, false, 0U);
    }
    if (L.btn_scroll.w > 0.0f) {
        draw_skin_button(app, d, L.btn_scroll, (m.pill_radius < 0.0f) ? -1.0f : m.btn_radius,
                         m.lowercase ? "scroll" : "Scroll", NULL, app->skin->type.pill_small, false,
                         app->hover_hit.kind == FARI_HIT_BTN_SCROLL, false, 0U);
    }
    draw_close_glyph(app, d, L.btn_close);
}

static void copy_bounded(char *dst, size_t cap, const char *src, size_t len) {
    if (cap == 0U) {
        return;
    }
    size_t n = (len < cap - 1U) ? len : (cap - 1U);
    if (n > 0U) {
        memcpy(dst, src, n);
    }
    dst[n] = '\0';
}

static size_t utf8_prefix_fit(const player_app *app, const draw_ctx *d, const char *str, size_t len, fari_font font,
                              float max_w, const char *suffix) {
    char buf[300];
    size_t suf_len = (suffix != NULL) ? strlen(suffix) : 0U;
    size_t lo = 0U;
    size_t hi = (len < sizeof buf - suf_len - 1U) ? len : (sizeof buf - suf_len - 1U);
    size_t best = 0U;
    while (lo <= hi) {
        size_t mid = lo + (hi - lo) / 2U;
        size_t cut = mid;
        while (cut > 0U && ((unsigned char)str[cut] & 0xC0U) == 0x80U) {
            --cut;
        }
        memcpy(buf, str, cut);
        if (suf_len > 0U) {
            memcpy(buf + cut, suffix, suf_len);
        }
        buf[cut + suf_len] = '\0';
        if (measure_text_logical_w(app, d, buf, font) <= max_w) {
            best = cut;
            lo = mid + 1U;
        } else {
            if (mid == 0U) {
                break;
            }
            hi = mid - 1U;
        }
    }
    if (best == 0U && len > 0U) {
        size_t one = 1U;
        while (one < len && ((unsigned char)str[one] & 0xC0U) == 0x80U) {
            ++one;
        }
        return one;
    }
    return best;
}

static int wrap_error_lines(const player_app *app, const draw_ctx *d, const char *msg, fari_font font, float max_w,
                            char out[3][256]) {
    for (int i = 0; i < 3; ++i) {
        out[i][0] = '\0';
    }
    if (msg == NULL || msg[0] == '\0') {
        return 0;
    }
    const char *cur = msg;
    int count = 0;
    for (int line_idx = 0; line_idx < 3 && *cur != '\0'; ++line_idx) {
        while (*cur == ' ') {
            ++cur;
        }
        if (*cur == '\0') {
            break;
        }
        size_t len = strlen(cur);
        if (measure_text_logical_w(app, d, cur, font) <= max_w) {
            copy_bounded(out[line_idx], sizeof out[line_idx], cur, len);
            count = line_idx + 1;
            break;
        }
        if (line_idx == 2) {
            size_t fit = utf8_prefix_fit(app, d, cur, len, font, max_w, "...");
            if (fit > sizeof out[line_idx] - 4U) {
                fit = sizeof out[line_idx] - 4U;
                while (fit > 0U && ((unsigned char)cur[fit] & 0xC0U) == 0x80U) {
                    --fit;
                }
            }
            memcpy(out[line_idx], cur, fit);
            memcpy(out[line_idx] + fit, "...", 4U);
            count = 3;
            break;
        }
        size_t best_split = 0U;
        char buf[300];
        for (size_t i = 0U; i < len && i + 1U < sizeof buf; ++i) {
            if (cur[i] == ' ') {
                memcpy(buf, cur, i);
                buf[i] = '\0';
                if (measure_text_logical_w(app, d, buf, font) <= max_w) {
                    best_split = i;
                } else {
                    break;
                }
            }
        }
        if (best_split == 0U) {
            best_split = utf8_prefix_fit(app, d, cur, len, font, max_w, NULL);
            copy_bounded(out[line_idx], sizeof out[line_idx], cur, best_split);
            cur += best_split;
        } else {
            copy_bounded(out[line_idx], sizeof out[line_idx], cur, best_split);
            cur += best_split + 1U;
        }
        count = line_idx + 1;
    }
    return count;
}

static int measure_error_line_count(player_app *app, const char *msg, float width, float scale) {
    if (msg == NULL || msg[0] == '\0') {
        return 1;
    }
    const fari_skin *skin = (app->skin != NULL) ? app->skin : fari_skin_get(app->theme.skin);
    fari_job_layout L = fari_layout_job_status_full(skin, scale, width, 120.0f * scale, app->job.state,
                                                    app->job.error_class, job_error_cost_bypassable(app));
    draw_ctx md = {0};
    if (app->offscreen.enabled) {
        char oerr[128] = "";
        if (ensure_offscreen_renderer_ready(app, oerr, sizeof oerr)) {
            offscreen_update_text_scale(app, NULL, NULL, &md.scale_x, &md.scale_y, &md.text_scale);
        }
    }
    md.g = app_measure_core(app);
    if (md.scale_x <= 0.0f) {
        float ds = surface_scale_f(app);
        md.scale_x = ds;
        md.scale_y = ds;
        md.text_scale = ds;
    }
    char lines[3][256];
    int count = wrap_error_lines(app, &md, msg, skin->type.row_sub, L.message_area.w, lines);
    return (count < 1) ? 1 : count;
}

static void draw_playback_error(player_app *app, draw_ctx *d, float w, float h) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool bypassable = job_error_cost_bypassable(app);
    fari_job_layout L =
        fari_layout_job_status_full(app->skin, s, w, h, app->job.state, app->job.error_class, bypassable);
    bool is_refused = (app->job.state == FARI_JOB_REFUSED);
    uint32_t badge_col = is_refused ? p->warning : p->error;

    char header[128];
    fari_job_error_format_header(app->job.state, app->job.error_class, m.lowercase, header, sizeof header);
    float hdr_h = fmaxf(17.0f * s, app->skin->type.pill_label.size * 1.25f * s);
    push_text_font(app, d, (fari_rect){L.message_area.x, L.message_area.y, L.message_area.w, hdr_h}, header,
                   app->skin->type.pill_label, badge_col, 0U, 0, true);

    char body[320];
    format_job_error_body(app, body, sizeof body);
    char lines[3][256];
    int line_count = wrap_error_lines(app, d, body, app->skin->type.row_sub, L.message_area.w, lines);
    float body_y = L.message_area.y + hdr_h + 3.0f * s;
    float body_h = fmaxf(14.0f * s, L.message_area.y + L.message_area.h - body_y);
    float target_lh = fmaxf(16.0f * s, app->skin->type.row_sub.size * 1.32f * s);
    float line_h = (line_count > 0) ? fminf(target_lh, body_h / (float)line_count) : target_lh;
    for (int i = 0; i < line_count; ++i) {
        fari_rect lr = {L.message_area.x, body_y + (float)i * line_h, L.message_area.w, line_h};
        push_text_font(app, d, lr, lines[i], app->skin->type.row_sub, p->text, 0U, 0, true);
    }

    const char *primary_label = L.show_bypass_cost ? (m.lowercase ? "speak anyway" : "Speak anyway")
                                                   : (m.lowercase ? "retry" : "Retry");
    bool primary_hover = L.show_bypass_cost ? (app->hover_hit.kind == FARI_HIT_BTN_BYPASS_COST)
                                            : (app->hover_hit.kind == FARI_HIT_BTN_RETRY);
    draw_skin_button(app, d, L.btn_retry, m.btn_radius, primary_label, NULL, app->skin->type.pill_small, true,
                     primary_hover, false, 0U);
    draw_skin_button(app, d, L.btn_back, m.btn_radius, m.lowercase ? "back" : "Back", NULL,
                     app->skin->type.pill_small, false, app->hover_hit.kind == FARI_HIT_BTN_BACK_COMPOSE, false, 0U);
    if (L.show_privacy) {
        const char *sec_label = L.show_limit_label ? (m.lowercase ? "limit" : "Limit")
                                                   : (m.lowercase ? "privacy" : "Privacy");
        draw_skin_button(app, d, L.btn_privacy, m.btn_radius, sec_label, NULL, app->skin->type.pill_small, false,
                         app->hover_hit.kind == FARI_HIT_BTN_ERROR_PRIVACY, false, 0U);
    }
    draw_header_btn(app, d, L.btn_close, NULL, true, false, app->hover_hit.kind == FARI_HIT_BTN_CLOSE, 0U);
}

/* --- Player: sound-reactive widget, seek bar, controls, pill and expanded view --- */

static void widget_release(widget_state *ws) {
    fari_widget_scratch_free(&ws->scratch);
    fari_light_deinit(&ws->light);
    free(ws->pixels);
    *ws = (widget_state){0};
}

static fari_widget_kind widget_kind_for(const player_app *app) {
    switch ((fari_player_style)app->skin->metrics.player) {
    case FARI_PLAYER_LIQUID:
    case FARI_PLAYER_GLASS:
        return FARI_WIDGET_VIBRANCY;
    case FARI_PLAYER_STUDIO:
        return FARI_WIDGET_VU;
    case FARI_PLAYER_READER:
        return FARI_WIDGET_INK;
    case FARI_PLAYER_CONSOLE:
    default:
        return FARI_WIDGET_BLOCKS;
    }
}

/* Feeds the drive one tick of the audio at PLAYHEAD and returns the time that idle motion runs on. */
static double step_player_signal(player_app *app, double playhead) {
    widget_state *ws = &app->widget;
    uint64_t now = mono_ns();
    bool first_tick = (ws->last_ns == 0U);
    float dt = (first_tick || now <= ws->last_ns) ? (1.0f / 60.0f) : (float)((double)(now - ws->last_ns) / 1e9);
    if (dt > 0.1f) {
        dt = 0.1f;
    }
    ws->last_ns = now;

    float level = 0.0f;
    float bands[FARI_SIGNAL_BANDS] = {0.0f, 0.0f, 0.0f};
    bool active = app->has_audio && !app->paused && !app->eof_reached;
    if (active && !pcm_stream_level_at(&app->stream, playhead, &level, bands)) {
        level = 0.0f;
        memset(bands, 0, sizeof bands);
    }
    double t = app->offscreen.enabled ? (playhead + 0.5) : ((double)now / 1e9);
    if (app->offscreen.enabled && app->offscreen.settle_animations && first_tick && active) {
        for (int step = 0; step < 18; ++step) {
            fari_signal_step(&ws->sig, level, bands, true, t + (double)step * (1.0 / 60.0), 1.0f / 60.0f);
        }
    } else {
        fari_signal_step(&ws->sig, level, bands, active, t, dt);
    }
    return t;
}

static uint8_t *widget_pixels(widget_state *ws, size_t need) {
    if (need > ws->pixels_cap) {
        uint8_t *grown = realloc(ws->pixels, need);
        if (grown == NULL) {
            return NULL;
        }
        ws->pixels = grown;
        ws->pixels_cap = need;
    }
    return ws->pixels;
}

/* Uploads the widget pixels and draws them at device position (X, Y). Uploads alternate between two
 * slots, so the changed command damages its rect on every animated frame. */
static void push_widget_image(player_app *app, draw_ctx *d, float x, float y, int w, int h) {
    uint32_t *slot = &app->widget.slot;
    const uint32_t first = (uint32_t)WIDGET_SLOT_A;
    umber_cpu *cpu = app_cpu_rasterizer(app);
    uint32_t next = (*slot == first) ? first + 1U : first;
    if (cpu == NULL || d->count >= (uint32_t)MAX_DRAW_CMDS ||
        !umber_cpu_set_image_ex(cpu, next, w, h, app->widget.pixels, UMBER_IMAGE_TRANSPARENT)) {
        return;
    }
    *slot = next;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_IMAGE,
        .x = x,
        .y = y,
        .w = (float)w,
        .h = (float)h,
        .colour = 0xFFFFFFFFU,
        .ref = next,
    };
}

/* Clips to a box of whole device pixels. 0 when the clip table is full. */
static uint16_t push_device_clip(draw_ctx *d, int x, int y, int w, int h) {
    if (d->clip_count >= (uint32_t)MAX_DRAW_CLIPS) {
        return 0U;
    }
    int32_t *clip = &d->clips[d->clip_count * 4U];
    clip[0] = x;
    clip[1] = y;
    clip[2] = w;
    clip[3] = h;
    d->clip_count += 1U;
    return (uint16_t)d->clip_count;
}

/* The part BOX of Umber's glass over the whole card, bending what the frame has drawn so far along the
 * card's rim. */
static void push_glass_rim(player_app *app, draw_ctx *d, umber_rect card, fari_pixel_box box) {
    umber_cpu *cpu = app_cpu_rasterizer(app);
    if (cpu == NULL || box.width <= 0 || box.height <= 0 || d->count >= (uint32_t)MAX_DRAW_CMDS ||
        d->material_count >= (uint32_t)MAX_DRAW_MATERIALS || d->placement_count >= (uint32_t)MAX_DRAW_PLACEMENTS) {
        return;
    }
    if (!umber_cpu_has_backdrop(cpu) && !umber_cpu_set_backdrop(cpu, &(umber_cpu_backdrop){0})) {
        return;
    }
    uint16_t clip = push_device_clip(d, (int)card.x + box.x, (int)card.y + box.y, box.width, box.height);
    if (clip == 0U) {
        return;
    }
    fari_liquid_rim(app->ui_scale * d->scale_x, d->count, d->material_count, &d->materials[d->material_count],
                    &d->placements[d->placement_count]);
    float rad = resolve_rad(d->card, d->card_radius) * d->text_scale;
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_MATERIAL,
        .clip = clip,
        .x = card.x,
        .y = card.y,
        .w = card.w,
        .h = card.h,
        .radii = {rad, rad, rad, rad},
        .ref = d->placement_count,
    };
    d->material_count += 1U;
    d->placement_count += 1U;
}

/* Where the Liquid light sits in a view H tall; false when the view shows none. */
static bool player_light_rect(const player_app *app, float w, float h, fari_rect *out) {
    if (app->mode == FARI_MODE_NOWPLAYING) {
        *out = nowplaying_layout(app, w, h).widget;
        return true;
    }
    if (app->mode != FARI_MODE_PLAYBACK || app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        return false;
    }
    if (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_CAPTURING) {
        *out = fari_layout_job_status_for(app->skin, app->ui_scale, w, h, app->job.state).status_bar;
    } else {
        *out = fari_layout_playback(app->skin, app->ui_scale, w, h).widget;
    }
    return true;
}

/* The Liquid light: the seam inside R, lit in the body of the card, with the card's rim bending it. */
static void draw_player_light(player_app *app, draw_ctx *d, fari_rect r, double playhead) {
    widget_state *ws = &app->widget;
    (void)step_player_signal(app, playhead);
    umber_rect card = umber_snap_rect(d->card.x + d->ox, d->card.y + d->oy, d->card.w, d->card.h, d->scale_x,
                                      d->scale_y);
    fari_glass_body body = {
        .width = card.w,
        .height = card.h,
        .radius = resolve_rad(d->card, d->card_radius) * d->text_scale,
        .seam_x = (r.x + r.w * 0.5f + d->ox) * d->scale_x - card.x,
        .seam_y = (r.y + r.h * 0.5f + d->oy) * d->scale_y - card.y,
        .seam_half = 34.0f * app->ui_scale * d->scale_x,
        .density = app->ui_scale * d->scale_x,
        .dark = app->theme.dark_theme,
    };
    if (card.w > 4096.0f || card.h > 4096.0f || !fari_light_solve(&ws->light, &body, &ws->sig)) {
        return;
    }
    fari_pixel_box box = fari_light_paint_box(&ws->light);
    uint8_t *pixels = widget_pixels(ws, (size_t)box.width * (size_t)box.height * 4U);
    if (box.width <= 0 || box.height <= 0 || pixels == NULL) {
        return;
    }
    fari_light_paint(&ws->light, pixels);
    /* The rim the light cannot reach comes first: nothing beneath it changes, so it stays cached. Where the
     * compositor draws the card, nothing lies beneath that rim at all. */
    if (!app->glass_drawn) {
        int right = box.x + box.width;
        int bottom = box.y + box.height;
        push_glass_rim(app, d, card, (fari_pixel_box){right, 0, (int)card.w - right, (int)card.h});
        push_glass_rim(app, d, card, (fari_pixel_box){0, bottom, right, (int)card.h - bottom});
    }
    push_widget_image(app, d, card.x + (float)box.x, card.y + (float)box.y, box.width, box.height);
    push_glass_rim(app, d, card, box);
}

/* Renders the skin's widget at the rect's device-pixel size and draws it as an image. */
static void draw_player_widget(player_app *app, draw_ctx *d, fari_rect r, double playhead) {
    if ((fari_player_style)app->skin->metrics.player == FARI_PLAYER_LIQUID) {
        return; /* its light belongs to the card and is drawn with it */
    }
    umber_rect sr = umber_snap_rect(r.x + d->ox, r.y + d->oy, r.w, r.h, d->scale_x, d->scale_y);
    int pw = (int)lroundf(sr.w);
    int ph = (int)lroundf(sr.h);
    if (pw < 4 || ph < 4 || pw > 1024 || ph > 1024) {
        return;
    }
    widget_state *ws = &app->widget;
    double t = step_player_signal(app, playhead);
    uint8_t *pixels = widget_pixels(ws, (size_t)pw * (size_t)ph * 4U);
    if (pixels == NULL) {
        return;
    }
    const fari_palette *p = &app->pal;
    fari_widget_style st = {
        .accent = p->accent,
        .text = p->text,
        .muted = p->text3,
        .alert = p->tally,
        .dark = app->theme.dark_theme,
    };
    if (!fari_widget_render(widget_kind_for(app), &st, &ws->sig, t, pw, ph, &ws->scratch, pixels)) {
        return;
    }
    push_widget_image(app, d, sr.x, sr.y, pw, ph);
}

static double player_progress(player_app *app, double playhead, double *out_buffered) {
    double buffered = app->has_audio ? pcm_stream_buffered_seconds(&app->stream) : 0.0;
    double progress = (buffered > 0.0) ? (playhead / buffered) : 0.0;
    if (out_buffered != NULL) {
        *out_buffered = buffered;
    }
    return (progress < 0.0) ? 0.0 : ((progress > 1.0) ? 1.0 : progress);
}

/* Thin seek bar centred in the hit rect HIT; every skin draws its own flavour and thickens on hover. */
static void draw_seek_bar(const player_app *app, draw_ctx *d, fari_rect hit, double progress) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    bool hot = app->hover_hit.kind == FARI_HIT_WAVEFORM || app->active_action == ACTION_SCRUB_WAVEFORM;
    float cy = hit.y + hit.h * 0.5f;
    float fw = hit.w * (float)progress;
    switch ((fari_player_style)app->skin->metrics.player) {
    case FARI_PLAYER_LIQUID: {
        float th = (hot ? 7.0f : 4.0f) * s;
        fari_rect bar = {hit.x, cy - th * 0.5f, hit.w, th};
        push_fill(d, bar, -1.0f, p->track, 0U);
        if (fw > 0.5f) {
            push_fill(d, (fari_rect){bar.x, bar.y, fmaxf(th, fw), th}, -1.0f, blend_alpha(p->text, 0xE6U), 0U);
        }
        break;
    }
    case FARI_PLAYER_GLASS: {
        float th = (hot ? 5.0f : 3.0f) * s;
        fari_rect bar = {hit.x, cy - th * 0.5f, hit.w, th};
        push_fill(d, bar, -1.0f, p->track, 0U);
        if (fw > 0.5f) {
            push_gradient(d, (fari_rect){bar.x, bar.y, fmaxf(th, fw), th}, -1.0f, p->wave_on, p->accent, 0.0f, 0U);
        }
        break;
    }
    case FARI_PLAYER_STUDIO: {
        float th = (hot ? 3.0f : 2.0f) * s;
        fari_rect bar = {hit.x, cy - th * 0.5f, hit.w, th};
        push_fill(d, bar, 0.0f, p->meter_off, 0U);
        for (int i = 1; i < 10; ++i) {
            float tx = floorf(hit.x + hit.w * (float)i / 10.0f);
            float tick = ((i % 5) == 0 ? 6.0f : 4.0f) * s;
            push_fill(d, (fari_rect){tx, cy - tick * 0.5f, 1.0f, tick}, 0.0f, p->divider, 0U);
        }
        if (fw > 0.5f) {
            push_fill(d, (fari_rect){bar.x, bar.y, fw, th}, 0.0f, p->meter_on_top, 0U);
        }
        break;
    }
    case FARI_PLAYER_READER: {
        float th = hot ? 2.0f : 1.0f;
        push_fill(d, (fari_rect){hit.x, floorf(cy), hit.w, th}, 0.0f, p->text3, 0U);
        if (fw > 0.5f) {
            push_fill(d, (fari_rect){hit.x, floorf(cy), fw, th}, 0.0f, p->text, 0U);
        }
        float dot = (hot ? 7.0f : 5.0f) * s;
        push_fill(d, (fari_rect){hit.x + fw - dot * 0.5f, floorf(cy) + th * 0.5f - dot * 0.5f, dot, dot}, -1.0f,
                  p->accent, 0U);
        break;
    }
    case FARI_PLAYER_CONSOLE:
    default: {
        /* A heavy rule up to a half-height cap, then a light rule: a box-drawing progress line. */
        float heavy = (hot ? 4.0f : 3.0f) * s;
        float light = 1.0f;
        float cap = 6.0f * s;
        push_fill(d, (fari_rect){hit.x, floorf(cy), hit.w, light}, 0.0f, p->text3, 0U);
        if (fw > 0.5f) {
            push_fill(d, (fari_rect){hit.x, cy - heavy * 0.5f, fw, heavy}, 0.0f, p->tally, 0U);
            push_fill(d, (fari_rect){hit.x + fw, cy - heavy * 0.5f, fminf(cap, hit.w - fw), heavy * 0.5f}, 0.0f,
                      p->tally, 0U);
        }
        break;
    }
    }
}

/* Plain play/pause/replay glyph in a neutral circle (a square for the terminal skin). */
static void draw_play_button(player_app *app, draw_ctx *d, fari_rect r) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    bool hov = app->hover_hit.kind == FARI_HIT_BTN_PLAY_PAUSE;
    bool console = (fari_player_style)app->skin->metrics.player == FARI_PLAYER_CONSOLE;
    float rad = console ? 0.0f : -1.0f;
    uint32_t fill = hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill;
    push_fill(d, r, rad, fill, 0U);
    if ((p->btn_border >> 24U) > 0U) {
        push_control_edge(app, d, r, rad, 1.0f, p->btn_border, 0U);
    }
    bool stream_done = app->has_audio && pcm_stream_is_complete(&app->stream);
    fari_play_glyph glyph = fari_play_button_glyph(app->has_audio, app->paused, app->eof_reached, stream_done);
    if (glyph == FARI_PLAY_GLYPH_REPLAY) {
        draw_icon_replay(d, r, s * 0.9f, p->text, 0U);
    } else if (glyph == FARI_PLAY_GLYPH_PLAY) {
        draw_icon_play(d, r, s * 0.9f, p->text, 0U);
    } else {
        draw_icon_pause(d, r, s * 0.9f, p->text, 0U);
    }
}

static void draw_forget_button(const player_app *app, draw_ctx *d, fari_rect r) {
    const fari_palette *p = &app->pal;
    bool hov = app->hover_hit.kind == FARI_HIT_BTN_FORGET;
    bool console = (fari_player_style)app->skin->metrics.player == FARI_PLAYER_CONSOLE;
    float rad = console ? 0.0f : -1.0f;
    push_fill(d, r, rad, hov ? blend_alpha(p->error, app->theme.dark_theme ? 56U : 36U) : p->btn_fill, 0U);
    if ((p->btn_border >> 24U) > 0U) {
        push_control_edge(app, d, r, rad, 1.0f, p->btn_border, 0U);
    }
    draw_icon_trash(d, r, 13.0f * app->ui_scale, hov ? p->error : p->text2, 0U);
}

static void draw_picture_button(const player_app *app, draw_ctx *d, fari_rect r) {
    const fari_palette *p = &app->pal;
    bool hov = app->hover_hit.kind == FARI_HIT_BTN_PICTURE;
    float rad = ((fari_player_style)app->skin->metrics.player == FARI_PLAYER_CONSOLE) ? 0.0f : -1.0f;
    push_fill(d, r, rad, hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill, 0U);
    if ((p->btn_border >> 24U) > 0U) {
        push_control_edge(app, d, r, rad, 1.0f, p->btn_border, 0U);
    }
    draw_icon_picture(d, r, 13.0f * app->ui_scale, hov ? p->text : p->text2, 0U);
}

/* Bare close glyph that gains a neutral circle under the pointer. */
static void draw_close_glyph(const player_app *app, draw_ctx *d, fari_rect r) {
    const fari_palette *p = &app->pal;
    bool hov = app->hover_hit.kind == FARI_HIT_BTN_CLOSE;
    bool console = (fari_player_style)app->skin->metrics.player == FARI_PLAYER_CONSOLE;
    if (hov) {
        push_fill(d, r, console ? 0.0f : -1.0f, brighten_hover(p->btn_fill, app->theme.dark_theme), 0U);
    }
    draw_icon_close(d, r, 10.0f * app->ui_scale, hov ? p->text : p->text2, 0U);
}

/* Split speed control: step down, current value (click resets to 1.0x), step up. */
static void draw_speed_split(const player_app *app, draw_ctx *d, fari_rect all, fari_rect dec, fari_rect mid,
                             fari_rect inc) {
    const fari_palette *p = &app->pal;
    fari_player_style style = (fari_player_style)app->skin->metrics.player;
    bool round = style == FARI_PLAYER_LIQUID || style == FARI_PLAYER_GLASS;
    float rad = round ? -1.0f : ((style == FARI_PLAYER_CONSOLE) ? 0.0f : 6.0f * app->ui_scale);
    push_fill(d, all, rad, p->btn_fill, 0U);
    if (style != FARI_PLAYER_GLASS && (p->btn_border >> 24U) > 0U) {
        push_control_edge(app, d, all, rad, 1.0f, p->btn_border, 0U);
    }
    uint32_t hov = brighten_hover(p->btn_fill, app->theme.dark_theme);
    if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_DEC) {
        push_fill(d, dec, rad, hov, 0U);
    } else if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_RESET) {
        push_fill(d, mid, 2.0f, hov, 0U);
    } else if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_INC) {
        push_fill(d, inc, rad, hov, 0U);
    }
    char sp[24];
    fari_format_speed(app->speed, sp, sizeof sp);
    fari_font f = app->skin->type.pill_small;
    push_text_font(app, d, dec, "\xE2\x88\x92", f, p->text2, 0U, 1, true);
    push_text_font(app, d, mid, sp, f, (fabs(app->speed - 1.0) < 0.001) ? p->text : p->accent, 0U, 1, true);
    push_text_font(app, d, inc, "+", f, p->text2, 0U, 1, true);
}

/* Right-aligns "elapsed / duration" to R's right edge, widening leftward rather than truncating.
 * Returns the left edge of the drawn text. */
static float draw_time_text(const player_app *app, draw_ctx *d, fari_rect r, double playhead, double buffered) {
    char pos_s[24];
    char dur_s[24];
    char tc[64];
    format_timecode(playhead, pos_s, sizeof pos_s);
    format_timecode(buffered, dur_s, sizeof dur_s);
    snprintf(tc, sizeof tc, "%s / %s", pos_s, dur_s);
    float tw = measure_text_logical_w(app, d, tc, app->skin->type.pill_time) + 2.0f;
    float right = r.x + r.w;
    float left = fminf(r.x, right - tw);
    push_text_font(app, d, (fari_rect){left, r.y, right - left, r.h}, tc, app->skin->type.pill_time, app->pal.text2,
                   0U, 2, true);
    return right - fminf(tw, right - left);
}

/* The seek bar ends a gap before the time text even when the text outgrows its slot. */
static void draw_seek_row(const player_app *app, draw_ctx *d, fari_rect bar, fari_rect time_r, double progress,
                          double playhead, double buffered) {
    float text_x = draw_time_text(app, d, time_r, playhead, buffered);
    float end = fminf(bar.x + bar.w, text_x - 8.0f * app->ui_scale);
    bar.w = fmaxf(10.0f * app->ui_scale, end - bar.x);
    draw_seek_bar(app, d, bar, progress);
}

static void draw_playback_ui(player_app *app, draw_ctx *d, float w, float h, double playhead) {
    if (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_CAPTURING) {
        draw_playback_loading(app, d, w, h);
        return;
    }
    if (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        draw_playback_error(app, d, w, h);
        return;
    }
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    fari_playback_layout L = fari_layout_playback(app->skin, s, w, h);
    double buffered = 0.0;
    double progress = player_progress(app, playhead, &buffered);

    draw_player_widget(app, d, L.widget, playhead);

    /* The title opens the expanded player; a chevron appears beside it under the pointer. */
    char title[160];
    player_title(app, title, sizeof title);
    bool title_hot = app->hover_hit.kind == FARI_HIT_TITLE;
    fari_rect title_r = L.label;
    if (app->spoken.unkept) {
        float badge = 15.0f * s;
        draw_ghost_badge(app, d, (fari_rect){title_r.x, title_r.y + (title_r.h - badge) * 0.5f, badge, badge});
        title_r.x += badge + 6.0f * s;
        title_r.w -= badge + 6.0f * s;
    }
    float tw = push_text_font(app, d, (fari_rect){title_r.x, title_r.y, title_r.w - 14.0f * s, title_r.h}, title,
                              app->skin->type.pill_label, p->text, 0U, 0, true);
    if (title_hot) {
        draw_icon_chevron(d, title_r.x + fminf(tw, title_r.w - 14.0f * s) + 8.0f * s, title_r.y + title_r.h * 0.5f,
                          s * 0.85f, true, p->text2, 0U);
    }

    const char *notice = fari_notice_active_short_text(&app->notice, mono_ms());
    if (notice[0] != '\0') {
        fari_rect notice_r = {L.label.x, L.progress.y - 1.0f * s, L.label.w, fmaxf(L.progress.h + 2.0f * s, 16.0f * s)};
        push_text_font(app, d, notice_r, notice, app->skin->type.pill_time, p->warning, 0U, 0, true);
    } else {
        draw_seek_row(app, d, L.progress, L.time_label, progress, playhead, buffered);
    }
    draw_speed_split(app, d, L.btn_speed, L.btn_speed_dec, L.btn_speed_mid, L.btn_speed_inc);
    draw_play_button(app, d, L.btn_play_pause);
    draw_close_glyph(app, d, L.btn_close);
}

/* Greedy word wrap of the spoken text into line start offsets, cached per text, width and scale. */
static void spoken_wrap(player_app *app, const draw_ctx *d, float width, fari_font font) {
    spoken_text *sp = &app->spoken;
    if (sp->lines != NULL && sp->wrap_len == sp->len && sp->wrap_w == width && sp->wrap_ts == d->text_scale &&
        sp->wrap_scale == app->ui_scale && sp->wrap_skin == app->skin) {
        return;
    }
    sp->line_count = 0U;
    sp->wrap_len = sp->len;
    sp->wrap_w = width;
    sp->wrap_ts = d->text_scale;
    sp->wrap_scale = app->ui_scale;
    sp->wrap_skin = app->skin;
    /* Each candidate line is measured whole, so kerning and spaces count exactly as drawn. */
    float limit = width - 2.0f;
    size_t line_start = 0U;
    size_t i = 0U;
    char cand[512];
    while (i < sp->len) {
        while (i < sp->len && sp->buf[i] == ' ') {
            ++i;
        }
        if (i >= sp->len) {
            break;
        }
        size_t ws = i;
        while (i < sp->len && sp->buf[i] != ' ') {
            ++i;
        }
        bool new_line = (sp->line_count == 0U);
        if (!new_line) {
            size_t cl = i - line_start;
            if (cl >= sizeof cand) {
                new_line = true;
            } else {
                copy_bounded(cand, sizeof cand, sp->buf + line_start, cl);
                new_line = measure_text_logical_w(app, d, cand, font) > limit;
            }
        }
        if (new_line) {
            if (sp->line_count == sp->line_cap) {
                size_t cap = (sp->line_cap == 0U) ? 64U : sp->line_cap * 2U;
                size_t *grown = realloc(sp->lines, cap * sizeof *grown);
                if (grown == NULL) {
                    return;
                }
                sp->lines = grown;
                sp->line_cap = cap;
            }
            sp->lines[sp->line_count++] = ws;
            line_start = ws;
        }
    }
}

/* Draws [A, B) of the spoken text at X on snapped line top Y; returns the logical advance. */
static float draw_spoken_segment(const player_app *app, draw_ctx *d, float x, float y, float right,
                                 const fari_spoken_scroll_metrics *sm, size_t a, size_t b, bool pen_on_edge,
                                 fari_font font, uint32_t col, uint32_t mark, uint16_t clip) {
    if (b <= a || x >= right) {
        return 0.0f;
    }
    char seg[512];
    copy_bounded(seg, sizeof seg, app->spoken.buf + a, b - a);
    float sw = measure_text_logical_w(app, d, seg, font);
    if ((mark >> 24U) > 0U) {
        push_fill(d, (fari_rect){x - 2.0f, y + sm->mark_off_y, sw + 4.0f, sm->mark_h}, 3.0f, mark, clip);
    }
    push_text_font_ex(app, d, (fari_rect){x, y, fmaxf(4.0f, right - x), sm->line_h}, seg, font, col, clip, 0, true,
                      pen_on_edge);
    return sw;
}

static double spoken_empirical_chars_per_sec(const spoken_text *sp, size_t up_to) {
    size_t total_chars = 0U;
    double total_secs = 0.0;
    for (size_t i = 0U; i < up_to && i + 1U < sp->count; ++i) {
        double dur = sp->chunks[i + 1U].start - sp->chunks[i].start;
        if (dur > 0.25 && sp->chunks[i].len > 0U) {
            total_chars += sp->chunks[i].len;
            total_secs += dur;
        }
    }
    if (total_secs >= 1.0 && total_chars > 0U) {
        double rate = (double)total_chars / total_secs;
        if (rate >= 6.0 && rate <= 30.0) {
            return rate;
        }
    }
    return 15.0;
}

/* Aligns sentence spans for chunk CUR using stored timings when present, otherwise envelope alignment. */
static void spoken_ensure_chunk_sentences(player_app *app, size_t cur) {
    spoken_text *sp = &app->spoken;
    if (cur >= sp->count) {
        return;
    }
    spoken_chunk *ch = &sp->chunks[cur];
    if (ch->timings_stored && ch->sentences != NULL && ch->sentence_count > 0U) {
        return;
    }
    bool has_next = (cur + 1U < sp->count);
    double buffered = app->has_audio ? pcm_stream_buffered_seconds(&app->stream) : 0.0;
    double end = has_next ? sp->chunks[cur + 1U].start : buffered;
    if (end < ch->start) {
        end = ch->start;
    }
    bool stream_done = app->has_audio && pcm_stream_is_complete(&app->stream);
    bool complete = has_next ? (buffered + 1e-4 >= end) : stream_done;

    if (ch->aligned_final && fabs(end - ch->aligned_end) > 0.01) {
        ch->aligned_final = false;
    }

    if (ch->aligned_final) {
        return;
    }
    double bin_s = 0.02;
    (void)pcm_stream_copy_peaks_range(&app->stream, 0U, NULL, 0U, &bin_s);
    size_t start_bin = (ch->start > 0.0 && bin_s > 0.0) ? (size_t)floor(ch->start / bin_s) : 0U;
    size_t total_peaks = app->has_audio ? pcm_stream_peak_count(&app->stream) : 0U;
    size_t end_bin = (end > ch->start && bin_s > 0.0) ? (size_t)ceil(end / bin_s) : start_bin;
    bool peaks_cover_end = (end_bin <= total_peaks);
    size_t clamped_end_bin = peaks_cover_end ? end_bin : total_peaks;
    size_t avail_bins = (clamped_end_bin > start_bin) ? (clamped_end_bin - start_bin) : 0U;
    double span = end - ch->start;
    bool partial_tail = !complete && !has_next;
    double est_span = (double)ch->len / spoken_empirical_chars_per_sec(sp, cur);
    bool use_estimated_span = partial_tail && (est_span > span + 0.5);
    double align_span = use_estimated_span ? est_span : span;

    if (ch->sentences == NULL || complete || fabs(align_span - (ch->aligned_end - ch->start)) > 0.2 ||
        (!use_estimated_span && avail_bins >= ch->aligned_bins + 5U)) {
        float *peaks = (!use_estimated_span && avail_bins > 0U) ? malloc(avail_bins * sizeof *peaks) : NULL;
        size_t got = (peaks != NULL) ? pcm_stream_copy_peaks_range(&app->stream, start_bin, peaks, avail_bins, &bin_s)
                                     : 0U;
        fari_sentence_timing tmp[FARI_MAX_SENTENCES_PER_CHUNK];
        size_t n = fari_align_passage_sentences(sp->buf + ch->off, ch->len, ch->start, align_span, peaks, got, bin_s,
                                                tmp, (size_t)FARI_MAX_SENTENCES_PER_CHUNK, NULL);
        free(peaks);
        if (n > 0U) {
            fari_sentence_timing *copy = realloc(ch->sentences, n * sizeof *copy);
            if (copy != NULL) {
                memcpy(copy, tmp, n * sizeof *copy);
                ch->sentences = copy;
                ch->sentence_count = n;
                ch->aligned_bins = got;
                ch->aligned_end = ch->start + align_span;
                ch->aligned_final = complete && peaks_cover_end && (span <= 0.0 || got > 0U);
            }
        }
    }
}

/* The sentence being heard: a pure function of the audible position and audio envelope.
 * Completed passages cache gap-aligned boundaries; streaming passages use an estimated span
 * until their full audio arrives so incoming frames never shift earlier highlights backward. */
static void spoken_lit_range_at(player_app *app, double playhead, size_t *out_a, size_t *out_b) {
    spoken_text *sp = &app->spoken;
    if (seek_step_anchor_valid(app)) {
        spoken_ensure_chunk_sentences(app, app->seek_step_chunk);
        if (seek_step_anchor_valid(app)) {
            const spoken_chunk *pch = &sp->chunks[app->seek_step_chunk];
            const fari_sentence_timing *ps = &pch->sentences[app->seek_step_sentence];
            *out_a = pch->off + ps->off;
            *out_b = *out_a + ps->len;
            return;
        }
    }
    size_t cur = spoken_chunk_at(sp, playhead);
    if (cur == SIZE_MAX) {
        *out_a = 0U;
        *out_b = 0U;
        return;
    }
    spoken_ensure_chunk_sentences(app, cur);
    spoken_chunk *ch = &sp->chunks[cur];
    if (ch->sentences != NULL && ch->sentence_count > 0U) {
        size_t sidx = fari_sentence_index_at(ch->sentences, ch->sentence_count, playhead);
        *out_a = ch->off + ch->sentences[sidx].off;
        *out_b = *out_a + ch->sentences[sidx].len;
        return;
    }
    *out_a = ch->off;
    *out_b = ch->off + ch->len;
}

static void spoken_lit_range(player_app *app, size_t *out_a, size_t *out_b) {
    spoken_lit_range_at(app, effective_playhead(app), out_a, out_b);
}

static void draw_spoken_body(player_app *app, draw_ctx *d, fari_rect body, double playhead) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    spoken_text *sp = &app->spoken;
    fari_font font = app->skin->type.pill_reading;
    font.size *= 1.12f;
    float raw_lh = font.size * s * 1.55f;
    float sy = (d->scale_y > 0.0f) ? d->scale_y : 1.0f;
    fari_spoken_scroll_metrics sm = fari_spoken_scroll_metrics_for(body.y, d->oy, raw_lh, sp->scroll, sy);
    float lh = sm.line_h;
    uint16_t clip = push_clip(d, body);
    if (sp->len == 0U) {
        const char *wait = (app->job.state == FARI_JOB_LOADING) ? app->job.stage : "Waiting for the text\xE2\x80\xA6";
        push_text_font(app, d, (fari_rect){body.x, body.y, body.w, lh}, wait, font, p->text3, clip, 0, true);
        return;
    }
    spoken_wrap(app, d, body.w, font);
    if (sp->line_count == 0U) {
        return;
    }
    size_t cs = 0U;
    size_t ce = 0U;
    spoken_lit_range_at(app, playhead, &cs, &ce);

    /* Keep the passage being heard about a third of the way down, easing as it moves. */
    size_t cur_line = 0U;
    for (size_t li = 0U; li < sp->line_count; ++li) {
        if (sp->lines[li] <= cs) {
            cur_line = li;
        }
    }
    float content_h = (float)sp->line_count * lh;
    float target = (float)cur_line * lh - body.h * 0.3f;
    float max_scroll = fmaxf(0.0f, content_h - body.h);
    target = fminf(fmaxf(target, 0.0f), max_scroll);
    float delta = target - sp->scroll;
    float snap_eps = fmaxf(0.25f, 0.5f / sy);
    if (app->offscreen.enabled && app->offscreen.settle_animations) {
        sp->scroll = target;
        sp->scroll_animating = false;
    } else {
        sp->scroll = (fabsf(delta) < snap_eps) ? target : sp->scroll + delta * 0.2f;
        sp->scroll_animating = (sp->scroll != target);
        if (sp->scroll_animating) {
            app->needs_redraw = true;
        }
    }
    /* Snap drawn line Y and highlight mark to device pixels so rows move rigidly without +/-1 px shimmer. */
    sm = fari_spoken_scroll_metrics_for(body.y, d->oy, raw_lh, sp->scroll, sy);

    bool reader = (fari_player_style)app->skin->metrics.player == FARI_PLAYER_READER;
    uint32_t lit = reader ? p->mark_text : p->text;
    uint32_t mark = reader ? p->mark : 0U;
    float right = body.x + body.w;
    for (size_t li = 0U; li < sp->line_count; ++li) {
        float y = fari_spoken_line_y(&sm, li, d->oy, sy);
        if (y + lh < body.y || y > body.y + body.h) {
            continue;
        }
        size_t ls = sp->lines[li];
        size_t le = (li + 1U < sp->line_count) ? sp->lines[li + 1U] : sp->len;
        while (le > ls && sp->buf[le - 1U] == ' ') {
            --le;
        }
        size_t a = ls;
        size_t b = (cs > ls) ? ((cs < le) ? cs : le) : ls;
        size_t c = (ce > b) ? ((ce < le) ? ce : le) : b;
        float x = body.x;
        x += draw_spoken_segment(app, d, x, y, right, &sm, a, b, false, font, p->text3, 0U, clip);
        x += draw_spoken_segment(app, d, x, y, right, &sm, b, c, b > ls, font, lit, mark, clip);
        (void)draw_spoken_segment(app, d, x, y, right, &sm, c, le, c > ls, font, p->text3, 0U, clip);
    }
}

static void draw_reading_facts(player_app *app, draw_ctx *d, const fari_nowplaying_layout *L);

static void draw_nowplaying_ui(player_app *app, draw_ctx *d, float w, float h, double playhead) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, s);
    fari_nowplaying_layout L = nowplaying_layout(app, w, h);
    double buffered = 0.0;
    double progress = player_progress(app, playhead, &buffered);

    draw_player_widget(app, d, L.widget, playhead);

    char title[160];
    player_title(app, title, sizeof title);
    fari_font tf = app->skin->type.pill_label;
    tf.size *= 1.15f;
    bool title_hot = app->hover_hit.kind == FARI_HIT_TITLE;
    float tw = push_text_font(app, d, (fari_rect){L.title.x, L.title.y, L.title.w - 14.0f * s, L.title.h}, title, tf,
                              p->text, 0U, 0, true);
    if (title_hot) {
        draw_icon_chevron(d, L.title.x + fminf(tw, L.title.w - 14.0f * s) + 8.0f * s, L.title.y + L.title.h * 0.5f,
                          s * 0.85f, false, p->text2, 0U);
    }
    char sub[256];
    const fari_route_item *sel = current_route_item(app);
    const char *model = (app->job.route_label[0] != '\0') ? app->job.route_label
                                                          : ((sel != NULL && sel->name[0] != '\0') ? sel->name : "Kokoro");
    if (app->job.state == FARI_JOB_LOADING && app->job.stage[0] != '\0') {
        snprintf(sub, sizeof sub, "%s \xC2\xB7 %s", model, app->job.stage);
    } else {
        snprintf(sub, sizeof sub, "%s", model);
    }
    const char *active_notice = fari_notice_active_text(&app->notice, mono_ms());
    const char *run_notice = fari_notice_latest_text(&app->notice);
    const char *sub_text = (active_notice[0] != '\0') ? active_notice : ((run_notice[0] != '\0') ? run_notice : sub);
    uint32_t sub_col = (active_notice[0] != '\0') ? p->warning : p->text2;
    if (app->hover_hit.kind == FARI_HIT_BTN_FORGET) {
        sub_text = "Forget this reading";
        sub_col = p->text;
    } else if (app->hover_hit.kind == FARI_HIT_BTN_PICTURE) {
        sub_text = m.lowercase ? "show the picture" : "Show the picture";
        sub_col = p->text;
    } else if (app->spoken.unkept && active_notice[0] == '\0') {
        sub_text = "Nothing is kept";
    }
    push_text_font(app, d, L.subtitle, sub_text, app->skin->type.pill_time, sub_col, 0U, 0, true);

    draw_header_btn(app, d, L.btn_new, m.lowercase ? "new" : "New", false, false,
                    app->hover_hit.kind == FARI_HIT_BTN_NEW, 0U);
    if (L.btn_scroll.w > 0.0f) {
        draw_header_btn(app, d, L.btn_scroll, m.lowercase ? "scroll" : "Scroll", false, false,
                        app->hover_hit.kind == FARI_HIT_BTN_SCROLL, 0U);
    }
    draw_play_button(app, d, L.btn_play_pause);
    draw_close_glyph(app, d, L.btn_close);

    draw_reading_facts(app, d, &L);
    draw_spoken_body(app, d, L.body, playhead);

    draw_seek_row(app, d, L.progress, L.time_label, progress, playhead, buffered);
    draw_speed_split(app, d, L.btn_speed, L.btn_speed_dec, L.btn_speed_mid, L.btn_speed_inc);
    if (L.btn_picture.w > 0.0f) {
        draw_picture_button(app, d, L.btn_picture);
    }
    if (app->spoken.unkept) {
        draw_ghost_badge(app, d, L.btn_forget);
    } else if (forget_available(app)) {
        draw_forget_button(app, d, L.btn_forget);
    }
}

static void draw_slider_row(const player_app *app, draw_ctx *d, fari_rect track, float label_x, const char *label,
                            const char *readout, float frac) {
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    push_text_font(app, d, (fari_rect){label_x, track.y, 68.0f * s, track.h}, label, app->skin->type.label, p->text2,
                   0U, 0, true);

    float cy = track.y + track.h * 0.5f;
    float bar_h = 5.0f * s;
    push_fill(d, (fari_rect){track.x, cy - bar_h * 0.5f, track.w, bar_h}, -1.0f, p->track, 0U);
    float fill_w = track.w * frac;
    if (fill_w > 1.0f) {
        push_fill(d, (fari_rect){track.x, cy - bar_h * 0.5f, fill_w, bar_h}, -1.0f, p->accent, 0U);
    }
    if (app->theme.skin == FARI_SKIN_LIQUID) {
        fari_rect thumb = {track.x + (track.w - 26.0f * s) * frac, cy - 8.0f * s, 26.0f * s, 16.0f * s};
        push_shadow(d, thumb, -1.0f, 4.0f * s, 1.5f * s, pack_ui_rgba(0U, 0U, 0U, 0x48U), 0U);
        push_fill(d, thumb, -1.0f, p->sw_knob, 0U);
    } else {
        float kd = 13.0f * s;
        fari_rect knob = {track.x + fill_w - kd * 0.5f, cy - kd * 0.5f, kd, kd};
        push_fill(d, knob, -1.0f, p->sw_knob, 0U);
        push_border(d, knob, -1.0f, 1.5f, p->accent, 0U);
    }

    push_text_font(app, d, (fari_rect){track.x + track.w + 8.0f * s, track.y, 44.0f * s, track.h}, readout,
                   app->skin->type.label, p->text, 0U, 2, true);
}

typedef enum settings_tag_tone {
    TAG_TONE_DEFAULT = 0,
    TAG_TONE_FREE,
    TAG_TONE_PAID,
    TAG_TONE_WARN,
} settings_tag_tone;

/* Draws one skin-styled tag positioned by its left edge (when LEFT_ALIGNED is true) or right
 * edge, vertically centred on CY, and returns the updated horizontal cursor. */
static float draw_settings_tag_at(const player_app *app, draw_ctx *d, float x_anchor, bool left_aligned, float cy,
                                  const char *text, settings_tag_tone tone, uint16_t clip) {
    if (text == NULL || text[0] == '\0') {
        return x_anchor;
    }
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    uint32_t fill = p->tag_fill;
    uint32_t border = p->tag_border;
    uint32_t fg = p->tag_text;
    if (tone == TAG_TONE_FREE) {
        fill = p->free_fill;
        border = p->free_border;
        fg = p->free_text;
    } else if (tone == TAG_TONE_PAID) {
        fill = p->paid_fill;
        border = p->paid_border;
        fg = p->paid_text;
    } else if (tone == TAG_TONE_WARN) {
        fill = blend_alpha(p->warning, app->theme.dark_theme ? 36U : 28U);
        border = p->warning;
        fg = p->warning;
    }
    char buf[48];
    if (m.tag == FARI_TAG_BRACKET) {
        snprintf(buf, sizeof buf, "[%s]", text);
    } else {
        snprintf(buf, sizeof buf, "%s", text);
    }
    float pad = (m.tag == FARI_TAG_BRACKET) ? 0.0f : (m.tag_pad_x + 2.0f * s);
    float th = m.tag_h;
    if (m.tag == FARI_TAG_TEXT) {
        /* Text-tag skins draw Settings tags as soft capsules, which need their own inset. */
        pad = fmaxf(pad, 8.0f * s);
        th = fmaxf(th, 20.0f * s);
    }
    float tw = measure_text_logical_w(app, d, buf, app->skin->type.tag) + 2.0f * pad;
    fari_rect box = {left_aligned ? x_anchor : (x_anchor - tw), cy - th * 0.5f, tw, th};
    if (m.tag == FARI_TAG_OUTLINE || m.tag == FARI_TAG_PILL) {
        push_fill(d, box, m.tag_radius, fill, clip);
        push_border(d, box, m.tag_radius, 1.0f, border, clip);
    } else if (m.tag == FARI_TAG_TEXT) {
        /* Liquid Glass tags inside Settings use soft pill capsules with legible contrast. */
        uint32_t lf = p->btn_fill;
        if (tone == TAG_TONE_PAID) {
            lf = blend_alpha(p->warning, app->theme.dark_theme ? 52U : 40U);
            fg = p->warning;
        } else if (tone == TAG_TONE_FREE) {
            lf = blend_alpha(p->free_text, app->theme.dark_theme ? 48U : 34U);
            fg = p->free_text;
        } else if (tone == TAG_TONE_WARN) {
            lf = blend_alpha(p->warning, app->theme.dark_theme ? 48U : 34U);
            fg = p->warning;
        } else if (tone == TAG_TONE_DEFAULT) {
            fg = p->text2;
        }
        push_fill(d, box, th * 0.5f, lf, clip);
        if (tone == TAG_TONE_WARN) {
            push_border(d, box, th * 0.5f, 1.0f, p->warning, clip);
        }
    }
    push_text_font(app, d, box, buf, app->skin->type.tag, fg, clip, 1, true);
    return left_aligned ? (box.x + box.w + 6.0f * s) : (box.x - 6.0f * s);
}

static float draw_settings_tag_right(const player_app *app, draw_ctx *d, float right_x, float cy, const char *text,
                                     settings_tag_tone tone, uint16_t clip) {
    return draw_settings_tag_at(app, d, right_x, false, cy, text, tone, clip);
}

/* The voice's name as the run or the voice list gives it, or the reported id. */
static const char *fact_voice_label(const player_app *app, const fari_fact_voice *v) {
    if (v->label[0] != '\0') {
        return v->label;
    }
    for (size_t i = 0U; i < app->catalog.cast.family_count; ++i) {
        const char *label = fari_cast_voice_label(&app->catalog.cast.families[i], v->voice);
        if (strcmp(label, v->voice) != 0) {
            return label;
        }
    }
    return v->voice;
}

/* A page marker: keep this one. */
static void draw_icon_keep(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float hw = sz * 0.33f;
    float hh = sz * 0.46f;
    float t = fmaxf(1.2f, sz * 0.115f);
    draw_line_seg(d, cx - hw, cy - hh, cx + hw, cy - hh, t, col, clip);
    draw_line_seg(d, cx - hw, cy - hh, cx - hw, cy + hh, t, col, clip);
    draw_line_seg(d, cx + hw, cy - hh, cx + hw, cy + hh, t, col, clip);
    draw_line_seg(d, cx - hw, cy + hh, cx, cy + hh * 0.42f, t, col, clip);
    draw_line_seg(d, cx, cy + hh * 0.42f, cx + hw, cy + hh, t, col, clip);
}

/* A barred circle: not again. */
static void draw_icon_never(draw_ctx *d, fari_rect r, float sz, uint32_t col, uint16_t clip) {
    float cx = r.x + r.w * 0.5f;
    float cy = r.y + r.h * 0.5f;
    float half = sz * 0.47f;
    float t = fmaxf(1.2f, sz * 0.115f);
    push_border(d, (fari_rect){cx - half, cy - half, 2.0f * half, 2.0f * half}, -1.0f, t, col, clip);
    float in = (half - t) * 0.7071f;
    draw_line_seg(d, cx - in, cy - in, cx + in, cy + in, t, col, clip);
}

/* Who is reading, when chance picked the voice, with a way to keep it and a way never to hear it again. */
static void draw_voice_heard(const player_app *app, draw_ctx *d, const fari_nowplaying_layout *L) {
    const fari_palette *p = &app->pal;
    const fari_reading_facts *facts = &app->spoken.facts;
    int32_t at = heard_speaker(app);
    if (L->who.h <= 0.0f) {
        return;
    }
    bool low = app->skin->metrics.lowercase;
    float x = L->who.x;
    const char *language = fari_reading_language(facts->language);
    if (language != NULL) {
        char name[32];
        snprintf(name, sizeof name, "%s", language);
        name[0] = low ? (char)tolower((unsigned char)name[0]) : name[0];
        x = draw_settings_tag_at(app, d, x, true, L->who.y + L->who.h * 0.5f, name, TAG_TONE_DEFAULT, 0U) +
            2.0f * app->ui_scale;
    }
    /* Several speakers that nobody drew are named in the list above. */
    if (at < 0 && facts->cast_count != 1U) {
        return;
    }
    const fari_fact_voice *v = &facts->cast[(at >= 0) ? at : 0];
    float s = app->ui_scale;
    heard_state state = heard_state_now(app);
    fari_hit_kind hover = app->hover_hit.kind;
    bool done = state == HEARD_KEPT || state == HEARD_AVOIDED;
    float right = done ? L->btn_undo.x : (v->drawn ? L->btn_keep.x : L->who.x + L->who.w);
    char line[256];
    uint32_t col = p->text2;
    if (state == HEARD_KEPT) {
        snprintf(line, sizeof line, "Kept as your voice");
        col = p->text;
    } else if (state == HEARD_AVOIDED) {
        /* Refusing a voice only keeps it from being drawn, and a saved one is not drawn. */
        bool stays = voice_is_saved(app, v->voice);
        snprintf(line, sizeof line, "%s",
                 stays ? "Still your saved voice, so it keeps reading" : "You will not hear this voice again");
        col = stays ? p->warning : p->text;
    } else if (v->drawn && hover == FARI_HIT_VOICE_KEEP) {
        snprintf(line, sizeof line, "Keep this voice");
        col = p->text;
    } else if (v->drawn && hover == FARI_HIT_VOICE_AVOID) {
        snprintf(line, sizeof line, "Never use this voice again");
        col = p->text;
    } else if (state == HEARD_FAILED) {
        snprintf(line, sizeof line, "That could not be saved");
        col = p->warning;
    } else {
        /* A line too long for the card gives up its first words before the place it ends in. */
        bool bare = app->spoken.facts.cast_count > 1U;
        fari_read_by_line(v, fact_voice_label(app, v), bare, line, sizeof line);
        if (!bare && measure_text_logical_w(app, d, line, app->skin->type.group_note) > right - 4.0f * s - x) {
            fari_read_by_line(v, fact_voice_label(app, v), true, line, sizeof line);
        }
    }
    line[0] = low ? (char)tolower((unsigned char)line[0]) : line[0];
    push_text_font(app, d, (fari_rect){x, L->who.y, fmaxf(20.0f, right - 4.0f * s - x), L->who.h}, line,
                   app->skin->type.group_note, col, 0U, 0, true);
    if (done) {
        bool hot = hover == FARI_HIT_VOICE_UNDO;
        fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, s);
        push_fill(d, L->btn_undo, m.btn_radius < 0.0f ? -1.0f : fminf(m.btn_radius, 6.0f * s),
                  hot ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill, 0U);
        push_text_font(app, d, L->btn_undo, low ? "undo" : "Undo", app->skin->type.pill_small, p->btn_text, 0U, 1, true);
    } else if (v->drawn) {
        const fari_rect btn[2] = {L->btn_keep, L->btn_avoid};
        const bool hot[2] = {hover == FARI_HIT_VOICE_KEEP, hover == FARI_HIT_VOICE_AVOID};
        for (int i = 0; i < 2; ++i) {
            if (hot[i]) {
                push_fill(d, btn[i], -1.0f, p->hover, 0U);
            }
        }
        draw_icon_keep(d, btn[0], 14.0f * s, hot[0] ? p->text : p->text2, 0U);
        draw_icon_never(d, btn[1], 14.0f * s, hot[1] ? p->error : p->text2, 0U);
    }
}

/* What stays true for the whole reading: that its text was changed, and who speaks. */
static void draw_reading_facts(player_app *app, draw_ctx *d, const fari_nowplaying_layout *L) {
    const fari_palette *p = &app->pal;
    const fari_reading_facts *facts = &app->spoken.facts;
    float s = app->ui_scale;
    bool lower = app->skin->metrics.lowercase;
    fari_font font = app->skin->type.group_note;
    if (L->altered.h > 0.0f) {
        float row_h = 22.0f * s;
        float x = draw_settings_tag_at(app, d, L->altered.x, true, L->altered.y + row_h * 0.5f,
                                       lower ? "changed" : "Changed", TAG_TONE_WARN, 0U) +
                  2.0f * s;
        const char *what = (facts->change_summary[0] != '\0') ? facts->change_summary
                                                              : "The text was changed before it was read";
        fari_rect row = {x, L->altered.y, fmaxf(10.0f, L->altered.x + L->altered.w - x), row_h};
        char first[sizeof facts->change_summary];
        snprintf(first, sizeof first, "%s", what);
        const char *rest = "";
        if (L->altered.h > row_h + 1.0f) {
            char *cut = NULL;
            while (measure_text_logical_w(app, d, first, font) > row.w && (cut = strrchr(first, ' ')) != NULL) {
                *cut = '\0';
                rest = what + (cut - first) + 1;
            }
        }
        push_text_font(app, d, row, first, font, p->text2, 0U, 0, true);
        if (rest[0] != '\0') {
            row = (fari_rect){L->altered.x, L->altered.y + row_h, L->altered.w, L->altered.h - row_h};
            push_text_font(app, d, row, rest, font, p->text2, 0U, 0, true);
        }
    }
    app->cast_name_count = 0U;
    draw_voice_heard(app, d, L);
    if (L->cast_lines <= 0) {
        return;
    }
    bool described = L->who.h > 0.0f;
    int32_t speaker = heard_speaker(app);
    float line_h = L->cast.h / (float)L->cast_lines;
    float right = L->cast.x + L->cast.w;
    float x = L->cast.x;
    int line = 0;
    for (size_t i = 0U; i < facts->cast_count; ++i) {
        const fari_fact_voice *v = &facts->cast[i];
        bool last = i + 1U == facts->cast_count;
        char name[80];
        char voice[128];
        snprintf(name, sizeof name, "%s ", v->speaker);
        if (v->accent[0] != '\0') {
            char accent[sizeof v->accent];
            snprintf(accent, sizeof accent, "%s", v->accent);
            if (!lower && accent[0] >= 'a' && accent[0] <= 'z') {
                accent[0] = (char)(accent[0] - 'a' + 'A');
            }
            snprintf(voice, sizeof voice, "%s (%s)%s", fact_voice_label(app, v), accent, last ? "" : ", ");
        } else {
            snprintf(voice, sizeof voice, "%s%s", fact_voice_label(app, v), last ? "" : ", ");
        }
        char more[24] = "";
        if (!last && line + 1 == L->cast_lines) {
            snprintf(more, sizeof more, "+%zu", facts->cast_count - i);
        }
        float nw = measure_text_logical_w(app, d, name, font);
        float vw = measure_text_logical_w(app, d, voice, font);
        float reserve = last ? 0.0f : 26.0f * s;
        if (x > L->cast.x && line + 1 < L->cast_lines && x + nw + vw > right) {
            ++line;
            x = L->cast.x;
        } else if (x > L->cast.x && more[0] != '\0' && x + nw + vw + reserve > right) {
            push_text_font(app, d, (fari_rect){x, L->cast.y + (float)line * line_h, right - x, line_h}, more, font,
                           p->text3, 0U, 0, true);
            return;
        }
        fari_rect r = {x, L->cast.y + (float)line * line_h, right - x, line_h};
        app->cast_names[i] = (fari_rect){x, r.y, fminf(nw + vw, right - x), line_h};
        app->cast_name_count = i + 1U;
        bool now = described && speaker == (int32_t)i;
        push_text_font(app, d, r, name, font, p->text2, 0U, 0, true);
        if (now) {
            float uw = nw + vw - (last ? 0.0f : measure_text_logical_w(app, d, ", ", font));
            push_fill(d, (fari_rect){x, r.y + line_h - 1.5f * s, fminf(uw, right - x), 1.0f}, 0.0f,
                      blend_alpha(p->text2, 130U), 0U);
        }
        r.x += nw;
        r.w = fmaxf(1.0f, right - r.x);
        push_text_font(app, d, r, voice, font, p->text, 0U, 0, true);
        x += nw + vw;
    }
}

static void draw_settings_reset_mark(const player_app *app, draw_ctx *d, fari_rect r, bool hovered, uint16_t clip) {
    if (r.w <= 0.0f || r.h <= 0.0f) {
        return;
    }
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    if (hovered) {
        push_fill(d, r, -1.0f, p->hover, clip);
    }
    uint32_t brd = ((p->tag_border >> 24U) > 0U) ? p->tag_border : p->divider;
    push_border(d, r, -1.0f, 1.0f, hovered ? p->accent : brd, clip);
    draw_icon_replay(d, r, s * 0.58f, p->accent, clip);
}

/* Draws the origin badge ("config.toml", "env", "flag") or the clickable reset mark when
 * changed from config_value, right-aligned at RIGHT_X. Returns the new right boundary. */
static float draw_settings_origin(const player_app *app, draw_ctx *d, float right_x, float cy,
                                  fari_setting_origin origin, bool can_reset, fari_rect reset_rect,
                                  fari_setting_key_id key_id, uint16_t clip) {
    if (origin == FARI_ORIGIN_ENV) {
        return draw_settings_tag_right(app, d, right_x, cy, "env", TAG_TONE_DEFAULT, clip);
    }
    if (origin == FARI_ORIGIN_CLI) {
        return draw_settings_tag_right(app, d, right_x, cy, "flag", TAG_TONE_DEFAULT, clip);
    }
    if (origin == FARI_ORIGIN_CONFIG) {
        return draw_settings_tag_right(app, d, right_x, cy, "config.toml", TAG_TONE_DEFAULT, clip);
    }
    if (can_reset && reset_rect.w > 0.0f) {
        bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_RESET && app->hover_hit.item_index == (int32_t)key_id);
        draw_settings_reset_mark(app, d, reset_rect, hov, clip);
        return reset_rect.x - 6.0f * app->ui_scale;
    }
    return right_x;
}

static void draw_settings_header(player_app *app, draw_ctx *d, const fari_settings_header_layout *H,
                                 const char *drill_title, const char *drill_sub, const char *prompt_prefix) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    static const char *const tab_labels_cap[FARI_SETTINGS_TAB_COUNT] = {
        "Style", "Prep", "Speech", "Privacy", "Storage", "Output",
    };
    static const char *const tab_labels_low[FARI_SETTINGS_TAB_COUNT] = {
        "style", "prep", "speech", "privacy", "storage", "output",
    };
    const char *const *labels = m.lowercase ? tab_labels_low : tab_labels_cap;

    fari_font tab_font = app->skin->type.hbtn;
    fari_font title_font = app->skin->type.title;
    if (!H->in_drill && H->tab_bar.w < 350.0f * s) {
        tab_font.size = fminf(tab_font.size, 11.0f);
        title_font.size = fminf(title_font.size, 12.0f);
    }
    bool sheet_hdr = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    if (sheet_hdr) {
        if (H->in_drill) {
            draw_header_btn(app, d, H->btn_back, NULL, false, false, app->hover_hit.kind == FARI_HIT_BTN_BACK, 0U);
            draw_icon_chevron_left(d, H->btn_back, s, p->hbtn_text, 0U);
            push_text_font(app, d, H->title, drill_title != NULL ? drill_title : "", title_font,
                           p->wordmark, 0U, 1, true);
            if (drill_sub != NULL && drill_sub[0] != '\0') {
                push_text_font(app, d, H->subtitle, drill_sub, app->skin->type.row_sub, p->text3, 0U, 1, true);
            }
        } else {
            draw_header_btn(app, d, H->btn_back, NULL, false, false, app->hover_hit.kind == FARI_HIT_BTN_BACK, 0U);
            draw_icon_chevron_left(d, H->btn_back, s, p->hbtn_text, 0U);
            push_fill(d, H->tab_bar, strip_radius(app, 9.0f), p->sw_track, 0U);
            float anim_t =
                ui_anim_sample(app, FARI_ANIM_SETTINGS_TABS, (float)app->settings_tab, FARI_UI_ANIM_SEG_MS);
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                bool on = ((fari_settings_tab)i == app->settings_tab);
                bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_TAB && app->hover_hit.item_index == i);
                if (!on && hov) {
                    push_fill(d, H->tabs[i], strip_radius(app, 7.0f), p->hover, 0U);
                }
            }
            fari_rect pill = interp_rect_strip(H->tabs, (size_t)FARI_SETTINGS_TAB_COUNT, anim_t);
            draw_strip_thumb(app, d, pill, false, 0U);
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                float prox = fmaxf(0.0f, 1.0f - fabsf((float)i - anim_t));
                uint32_t fg = mix_argb(p->text2, p->text, prox);
                push_text_font(app, d, H->tabs[i], labels[i], tab_font, fg, 0U, 1, true);
            }
        }
        return;
    }

    if (m.header == FARI_HEADER_PROMPT) {
        bool prefix = H->in_drill || H->tab_bar.x > H->title.x;
        float fw = prefix ? push_text_font(app, d, H->title, "fari", app->skin->type.wordmark, p->wordmark, 0U, 0, true)
                          : 0.0f;
        if (H->in_drill) {
            const char *pfx = (prompt_prefix != NULL && prompt_prefix[0] != '\0') ? prompt_prefix : " ~ prep / ";
            float px = H->title.x + fw + 2.0f * s;
            float rem_w = fmaxf(10.0f, (H->title.x + H->title.w) - px);
            float pw = push_text_font(app, d, (fari_rect){px, H->title.y, rem_w, H->title.h}, pfx, tab_font,
                                      p->wordmark2, 0U, 0, true);
            if (drill_title != NULL && drill_title[0] != '\0' && px + pw < H->title.x + H->title.w - 4.0f * s) {
                push_text_font(app, d,
                               (fari_rect){px + pw, H->title.y, fmaxf(10.0f, (H->title.x + H->title.w) - (px + pw)),
                                           H->title.h},
                               drill_title, tab_font, p->text, 0U, 0, true);
            }
        } else {
            if (prefix) {
                push_text_font(app, d, (fari_rect){H->title.x + fw + 2.0f * s, H->title.y, 18.0f * s, H->title.h},
                               " ~", tab_font, p->wordmark2, 0U, 0, true);
            }
            for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
                bool on = ((fari_settings_tab)i == app->settings_tab);
                bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_TAB && app->hover_hit.item_index == i);
                if (on) {
                    fari_rect pill = {H->tabs[i].x, H->tabs[i].y + 2.0f * s, H->tabs[i].w,
                                      fmaxf(12.0f, H->tabs[i].h - 4.0f * s)};
                    push_fill(d, pill, 2.0f * s, p->accent, 0U);
                    push_text_font(app, d, pill, labels[i], tab_font, p->on_accent, 0U, 1, true);
                } else {
                    push_text_font(app, d, H->tabs[i], labels[i], tab_font, hov ? p->text2 : p->text3, 0U,
                                   1, true);
                }
            }
        }
        draw_header_btn(app, d, H->btn_back, "back", false, false, app->hover_hit.kind == FARI_HIT_BTN_BACK, 0U);
        push_fill(d, (fari_rect){H->header.x, H->header.y + H->header.h + 7.0f * s, H->header.w, 1.0f}, 0.0f, p->divider,
                  0U);
        return;
    }

    /* Wordmark header (Studio, Reader) */
    if (H->in_drill) {
        push_text_font(app, d, H->title, drill_title != NULL ? drill_title : "", title_font, p->wordmark, 0U,
                       0, true);
    } else {
        bool studio = (m.select == FARI_SELECT_TALLY);
        for (int i = 0; i < (int)FARI_SETTINGS_TAB_COUNT; ++i) {
            bool on = ((fari_settings_tab)i == app->settings_tab);
            bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_TAB && app->hover_hit.item_index == i);
            if (on) {
                float drawn_w = push_text_font(app, d, H->tabs[i], labels[i], title_font, p->wordmark, 0U, 0,
                                               true);
                if (studio) {
                    float dsz = 6.0f * s;
                    float dx = H->tabs[i].x + drawn_w + 6.0f * s;
                    if (dx + dsz <= H->tabs[i].x + H->tabs[i].w + 2.0f * s) {
                        fari_rect dot = {dx, H->tabs[i].y + (H->tabs[i].h - dsz) * 0.5f, dsz, dsz};
                        push_shadow(d, dot, -1.0f, 5.0f * s, 0.0f, p->sel_mark, 0U);
                        push_fill(d, dot, -1.0f, p->sel_mark, 0U);
                    }
                }
            } else {
                push_text_font(app, d, H->tabs[i], labels[i], tab_font, hov ? p->text2 : p->text3, 0U, 0,
                               true);
            }
        }
    }
    draw_header_btn(app, d, H->btn_back, "Back", false, false, app->hover_hit.kind == FARI_HIT_BTN_BACK, 0U);
}

static void draw_settings_segmented_n(player_app *app, draw_ctx *d, const fari_rect *segs,
                                      const char *const *labels, size_t count, int selected_idx,
                                      bool locked_after_first, bool all_disabled, fari_hit_kind hover_kind,
                                      uint32_t anim_id, uint16_t clip);

static void draw_settings_appearance(player_app *app, draw_ctx *d, float w, float h) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_customize_layout L = fari_layout_customize(app->skin, s, w, h, app->has_prev_mode);

    /* 5 miniature skin preview tiles */
    for (uint32_t i = 0U; i < (uint32_t)FARI_SKIN_COUNT; ++i) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)i);
        fari_palette sp = {0};
        fari_skin_resolve_palette(sk, app->theme.dark_theme, 1.0f, 0U, &sp);
        fari_rect tr = L.skins[i];
        bool selected = ((fari_skin_id)i == app->theme.skin);
        bool hovered = (app->hover_hit.kind == FARI_HIT_SKIN && app->hover_hit.item_index == (int32_t)i);
        float trad = fminf(m.row_radius > 0.0f ? m.row_radius : 6.0f * s, 12.0f * s);

        uint32_t tile_bg = selected ? p->sel_top : (hovered ? p->hover : p->btn_fill);
        push_fill(d, tr, trad, tile_bg, 0U);
        push_border(d, tr, trad, selected ? 1.5f : 1.0f, selected ? p->accent : p->btn_border, 0U);

        /* Mini card swatch inside tile showing that skin's own card fill, border, and primary action */
        fari_rect sw = {tr.x + 6.0f * s, tr.y + 6.0f * s, fmaxf(12.0f, tr.w - 12.0f * s), 22.0f * s};
        float srad = fminf(sk->metrics.card_radius * 0.3f * s, 7.0f * s);
        uint32_t sw_fill = blend_alpha(sp.card_top, (uint8_t)(((sp.card_top >> 24U) < 180U) ? 210U : (sp.card_top >> 24U)));
        push_fill(d, sw, srad, sw_fill, 0U);
        push_border(d, sw, srad, 1.0f, sp.card_border, 0U);
        push_fill(d, (fari_rect){sw.x + 5.0f * s, sw.y + 6.0f * s, fmaxf(6.0f, sw.w * 0.45f), 3.0f * s}, 1.5f * s,
                  blend_alpha(sp.text, 180U), 0U);
        push_fill(d, (fari_rect){sw.x + 5.0f * s, sw.y + 13.0f * s, fmaxf(6.0f, sw.w * 0.36f), 4.0f * s}, 2.0f * s,
                  sp.pri_top, 0U);
        push_fill(d, (fari_rect){sw.x + sw.w - 9.0f * s, sw.y + 5.0f * s, 4.0f * s, 4.0f * s}, -1.0f, sp.accent, 0U);

        fari_rect lbl = {tr.x + 2.0f * s, tr.y + 30.0f * s, fmaxf(8.0f, tr.w - 4.0f * s), fmaxf(12.0f, tr.h - 32.0f * s)};
        push_text_font(app, d, lbl, sk->short_name, app->skin->type.tag, selected ? p->text : p->text2, 0U, 1, true);
    }

    /* Theme mode: System / Dark / Light */
    {
        bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
        const char *mode_labels[FARI_THEME_MODE_COUNT];
        fari_rect mode_segs[FARI_THEME_MODE_COUNT];
        for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
            mode_labels[i] = player_theme_mode_label((fari_theme_mode)i);
            mode_segs[i] = L.theme_modes[i];
        }
        if (sheet) {
            float x0 = L.theme_modes[0].x + 2.0f * s;
            float x1 = L.theme_modes[FARI_THEME_MODE_COUNT - 1U].x + L.theme_modes[FARI_THEME_MODE_COUNT - 1U].w -
                       2.0f * s;
            float tgap = 2.0f * s;
            float sw = (x1 - x0 - tgap * (float)(FARI_THEME_MODE_COUNT - 1U)) / (float)FARI_THEME_MODE_COUNT;
            for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
                mode_segs[i] = (fari_rect){x0 + (float)i * (sw + tgap), L.theme_modes[i].y + 2.0f * s, sw,
                                           fmaxf(16.0f, L.theme_modes[i].h - 4.0f * s)};
            }
        }
        draw_settings_segmented_n(app, d, mode_segs, mode_labels, (size_t)FARI_THEME_MODE_COUNT,
                                  (int)app->theme.theme_mode, false, false, FARI_HIT_THEME_MODE,
                                  FARI_ANIM_SEG_APPEARANCE_THEME, 0U);
    }

    /* Accent swatches: index 0 follows active skin's primary, 1..6 are custom accents */
    push_text_font(app, d, (fari_rect){L.label_x, L.accents[0].y, 68.0f * s, L.accents[0].h}, "Accent",
                   app->skin->type.label, p->text2, 0U, 0, true);
    {
        fari_palette native_pal = {0};
        fari_skin_resolve_palette(app->skin, app->theme.dark_theme, 1.0f, 0U, &native_pal);
        fari_rect auto_sw = L.accents[0];
        push_fill(d, auto_sw, -1.0f, native_pal.pri_top, 0U);
        if (app->theme.accent_follows_skin) {
            push_border(d, auto_sw, -1.0f, 2.0f, p->text, 0U);
            draw_icon_check(d, auto_sw.x + auto_sw.w * 0.5f, auto_sw.y + auto_sw.h * 0.5f, s * 0.7f,
                            native_pal.pri_text, 0U);
        } else {
            push_border(d, auto_sw, -1.0f, 1.0f, p->btn_border, 0U);
        }
    }
    for (uint32_t i = 0U; i < (uint32_t)FARI_ACCENT_COUNT; ++i) {
        uint32_t sw_col = player_appearance_accent_swatch(i);
        fari_rect sr = L.accents[i + 1U];
        push_fill(d, sr, -1.0f, sw_col, 0U);
        if (!app->theme.accent_follows_skin && i == app->theme.accent_index) {
            push_border(d, sr, -1.0f, 2.0f, p->text, 0U);
        }
    }

    /* Sliders: Opacity, Scale, Corner Radius */
    float eff_rad = app->theme.radius_follows_skin ? app->skin->metrics.card_radius : app->theme.corner_radius;
    char op_buf[16];
    char sc_buf[16];
    char rd_buf[16];
    snprintf(op_buf, sizeof op_buf, "%d%%", (int)lroundf(app->theme.opacity * 100.0f));
    snprintf(sc_buf, sizeof sc_buf, "%.2f\xC3\x97", app->theme.scale);
    snprintf(rd_buf, sizeof rd_buf, "%dpx", (int)lroundf(eff_rad));

    float op_frac = (app->theme.opacity - 0.65f) / 0.35f;
    float sc_frac = (app->theme.scale - 0.85f) / 0.35f;
    float rd_frac = (eff_rad - 6.0f) / 28.0f;
    if (op_frac < 0.0f) {
        op_frac = 0.0f;
    } else if (op_frac > 1.0f) {
        op_frac = 1.0f;
    }
    if (sc_frac < 0.0f) {
        sc_frac = 0.0f;
    } else if (sc_frac > 1.0f) {
        sc_frac = 1.0f;
    }
    if (rd_frac < 0.0f) {
        rd_frac = 0.0f;
    } else if (rd_frac > 1.0f) {
        rd_frac = 1.0f;
    }

    draw_slider_row(app, d, L.slider_opacity, L.label_x, "Opacity", op_buf, op_frac);
    draw_slider_row(app, d, L.slider_scale, L.label_x, "Scale", sc_buf, sc_frac);
    draw_slider_row(app, d, L.slider_radius, L.label_x, "Radius", rd_buf, rd_frac);

    draw_skin_button(app, d, L.btn_reset_defaults, m.btn_radius,
                     m.lowercase ? "reset to defaults" : "Reset to defaults", NULL, app->skin->type.button, false,
                     app->hover_hit.kind == FARI_HIT_BTN_RESET_DEFAULTS, false, 0U);
}

/* Wraps TEXT across up to 4 lines within R, breaking on spaces so notes read cleanly without ellipsis. */
static void draw_wrapped_hint(const player_app *app, draw_ctx *d, fari_rect r, const char *text, fari_font font,
                              uint32_t col, uint16_t clip) {
    if (text == NULL || text[0] == '\0' || r.w <= 8.0f || r.h <= 4.0f) {
        return;
    }
    float lh = font.size * app->ui_scale * 1.32f;
    /* A box at least 1.4 lines tall takes another line, matching how notes were sized. */
    int max_lines = (int)floorf(r.h / fmaxf(8.0f, lh) + 0.6f);
    if (max_lines < 1) {
        max_lines = 1;
    }
    if (max_lines > 4) {
        max_lines = 4;
    }
    const char *cur = text;
    float ly = r.y;
    for (int line_idx = 0; line_idx < max_lines && *cur != '\0'; ++line_idx) {
        while (*cur == ' ') {
            ++cur;
        }
        if (*cur == '\0') {
            break;
        }
        if (line_idx == max_lines - 1 || measure_text_logical_w(app, d, cur, font) <= r.w) {
            bool single = (line_idx == 0 && max_lines == 1);
            push_text_font(app, d, (fari_rect){r.x, ly, r.w, fmaxf(lh, r.y + r.h - ly)}, cur, font, col, clip, 0,
                           single);
            break;
        }
        size_t len = strlen(cur);
        size_t best_split = 0U;
        char buf[256];
        for (size_t i = 0U; i < len && i + 1U < sizeof buf; ++i) {
            if (cur[i] == ' ') {
                memcpy(buf, cur, i);
                buf[i] = '\0';
                if (measure_text_logical_w(app, d, buf, font) <= r.w) {
                    best_split = i;
                } else {
                    break;
                }
            }
        }
        if (best_split == 0U) {
            push_text_font(app, d, (fari_rect){r.x, ly, r.w, fmaxf(lh, r.y + r.h - ly)}, cur, font, col, clip, 0,
                           false);
            break;
        }
        memcpy(buf, cur, best_split);
        buf[best_split] = '\0';
        push_text_font(app, d, (fari_rect){r.x, ly, r.w, lh}, buf, font, col, clip, 0, false);
        cur += best_split + 1U;
        ly += lh;
    }
}

static void draw_settings_select_row(const player_app *app, draw_ctx *d, fari_rect row, bool is_sel, bool is_hov,
                                     uint16_t clip, float *out_text_x) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_select_style sst = (fari_select_style)m.select;

    if (sst == FARI_SELECT_CHECK) {
        if (is_sel) {
            push_fill(d, row, m.row_radius, p->sel_top, clip);
        } else if (is_hov) {
            push_fill(d, row, m.row_radius, p->hover, clip);
        }
        if (is_sel) {
            draw_icon_check(d, row.x + 15.0f * s, row.y + row.h * 0.5f, s * 0.85f, p->accent, clip);
        }
        *out_text_x = row.x + 28.0f * s;
        return;
    }
    if (is_sel) {
        if ((p->sel_glow >> 24U) > 0U) {
            push_shadow(d, row, m.row_radius, 8.0f * s, 2.0f * s, p->sel_glow, clip);
        }
        push_gradient(d, row, m.row_radius, p->sel_top, p->sel_bottom, 90.0f, clip);
        if ((p->sel_border >> 24U) > 0U) {
            push_border(d, row, m.row_radius, 1.0f, p->sel_border, clip);
        }
    } else if (is_hov) {
        push_fill(d, row, m.row_radius, p->hover, clip);
    }

    float tx = row.x + m.row_pad_x + m.row_lead;
    if (sst == FARI_SELECT_POINTER) {
        float ptr_w = 14.0f * s;
        if (is_sel) {
            push_text_font(app, d, (fari_rect){tx, row.y, ptr_w, row.h}, ">", app->skin->type.row_name, p->sel_mark,
                           clip, 0, true);
        }
        tx += ptr_w;
    } else if (sst == FARI_SELECT_TINT && is_sel) {
        draw_icon_check(d, tx + 5.0f * s, row.y + row.h * 0.5f, s * 0.78f, p->sel_mark, clip);
        tx += 15.0f * s;
    }
    *out_text_x = tx;
}

static void draw_settings_switch_row_tagged(player_app *app, draw_ctx *d, fari_rect r, const char *label,
                                            const char *hint, bool hint_below, bool on, bool disabled, bool hovered,
                                            bool in_panel, fari_setting_origin origin, bool can_reset,
                                            fari_rect reset_rect, fari_setting_key_id key_id, const char *tag_text,
                                            settings_tag_tone tag_tone, uint32_t anim_id, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);

    if (sheet && !in_panel) {
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        if (hovered && !disabled) {
            bg = brighten_hover(bg, app->theme.dark_theme);
        }
        push_fill(d, r, m.row_radius, bg, clip);
    } else if (hovered && !disabled) {
        push_fill(d, r, m.row_radius, p->hover, clip);
    }

    float cy = r.y + r.h * 0.5f;
    float pad_x = sheet ? 12.0f * s : 4.0f * s;
    float right = r.x + r.w - pad_x;
    float label_x = r.x + pad_x;
    float tag_cy = cy;

    if ((fari_switch_style)m.toggle == FARI_SWITCH_IOS) {
        float sw_x = right - 46.0f * s;
        draw_switch(app, d, sw_x, cy, on, disabled, anim_id, clip);
        right = sw_x - 8.0f * s;
        right = draw_settings_origin(app, d, right, cy, origin, can_reset, reset_rect, key_id, clip);
    } else {
        float sw_w = ((fari_switch_style)m.toggle == FARI_SWITCH_BOX) ? 10.0f * s : 24.0f * s;
        float sw_cy = hint_below ? (r.y + 13.0f * s) : cy;
        tag_cy = sw_cy;
        draw_switch(app, d, label_x, sw_cy, on, disabled, anim_id, clip);
        label_x += sw_w + 10.0f * s;
        right = draw_settings_origin(app, d, right, sw_cy, origin, can_reset, reset_rect, key_id, clip);
    }
    if (tag_text != NULL && tag_text[0] != '\0') {
        right = draw_settings_tag_right(app, d, right, tag_cy, tag_text, tag_tone, clip);
    }

    uint32_t fg = disabled ? p->text3 : p->text;
    if (hint != NULL && hint[0] != '\0' && hint_below) {
        float title_h = 18.0f * s;
        float ty = r.y + 4.0f * s;
        push_text_font(app, d, (fari_rect){label_x, ty, fmaxf(20.0f, right - label_x), title_h}, label,
                       app->skin->type.chip_name, fg, clip, 0, true);
        fari_rect hbox = {label_x, ty + title_h + 1.0f * s, fmaxf(20.0f, right - label_x),
                          fmaxf(12.0f, r.y + r.h - (ty + title_h + 1.0f * s))};
        draw_wrapped_hint(app, d, hbox, hint, app->skin->type.group_note, p->text3, clip);
    } else {
        float hint_w = 0.0f;
        if (hint != NULL && hint[0] != '\0' && !sheet) {
            hint_w = measure_text_logical_w(app, d, hint, app->skin->type.group_note) + 8.0f * s;
            if (right - hint_w > label_x + 110.0f * s) {
                push_text_font(app, d, (fari_rect){right - hint_w, r.y, hint_w, r.h}, hint,
                               app->skin->type.group_note, p->text3, clip, 2, true);
                right -= hint_w + 4.0f * s;
            }
        }
        push_text_font(app, d, (fari_rect){label_x, r.y, fmaxf(20.0f, right - label_x), r.h}, label,
                       app->skin->type.chip_name, fg, clip, 0, true);
    }
}

static void draw_settings_switch_row(player_app *app, draw_ctx *d, fari_rect r, const char *label,
                                     const char *hint, bool hint_below, bool on, bool disabled, bool hovered,
                                     bool in_panel, fari_setting_origin origin, bool can_reset, fari_rect reset_rect,
                                     fari_setting_key_id key_id, uint32_t anim_id, uint16_t clip) {
    draw_settings_switch_row_tagged(app, d, r, label, hint, hint_below, on, disabled, hovered, in_panel, origin,
                                    can_reset, reset_rect, key_id, NULL, TAG_TONE_DEFAULT, anim_id, clip);
}

static void draw_settings_segmented_n(player_app *app, draw_ctx *d, const fari_rect *segs,
                                      const char *const *labels, size_t count, int selected_idx,
                                      bool locked_after_first, bool all_disabled, fari_hit_kind hover_kind,
                                      uint32_t anim_id, uint16_t clip) {
    if (count == 0U || segs == NULL || labels == NULL) {
        return;
    }
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    bool has_sel = (selected_idx >= 0 && (size_t)selected_idx < count);
    float anim_t = 0.0f;
    if (has_sel) {
        anim_t = (anim_id != 0U) ? ui_anim_sample(app, anim_id, (float)selected_idx, FARI_UI_ANIM_SEG_MS)
                                 : (float)selected_idx;
    } else if (anim_id != 0U) {
        ui_anim_reset_id(app, anim_id);
    }

    if (sheet) {
        fari_rect track = {segs[0].x - 2.0f * s, segs[0].y - 2.0f * s,
                           (segs[count - 1U].x + segs[count - 1U].w - segs[0].x) + 4.0f * s, segs[0].h + 4.0f * s};
        push_fill(d, track, strip_radius(app, 9.0f), p->sw_track, clip);
        for (size_t i = 0U; i < count; ++i) {
            bool on = ((int)i == selected_idx);
            bool dis = all_disabled || (locked_after_first && i > 0U);
            bool hov = (!dis && app->hover_hit.kind == hover_kind && app->hover_hit.item_index == (int32_t)i);
            if (!on && hov) {
                push_fill(d, segs[i], strip_radius(app, 7.0f), p->hover, clip);
            }
        }
        if (has_sel) {
            fari_rect pill = interp_rect_strip(segs, count, anim_t);
            draw_strip_thumb(app, d, pill, all_disabled, clip);
        }
        for (size_t i = 0U; i < count; ++i) {
            bool dis = all_disabled || (locked_after_first && i > 0U);
            uint32_t fg;
            if (dis) {
                fg = blend_alpha(p->text3, 140U);
            } else if (has_sel) {
                float prox = fmaxf(0.0f, 1.0f - fabsf((float)i - anim_t));
                fg = mix_argb(p->text2, p->text, prox);
            } else {
                fg = p->text2;
            }
            push_text_font(app, d, segs[i], labels[i], app->skin->type.button, fg, clip, 1, true);
        }
        return;
    }

    float rad = fminf(m.btn_radius, 7.0f * s);
    for (size_t i = 0U; i < count; ++i) {
        bool dis = all_disabled || (locked_after_first && i > 0U);
        bool hov = (!dis && app->hover_hit.kind == hover_kind && app->hover_hit.item_index == (int32_t)i);
        uint32_t fill = hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill;
        uint32_t brd = p->btn_border;
        if (dis) {
            fill = blend_alpha(fill, 110U);
            brd = blend_alpha(brd, 110U);
        }
        push_fill(d, segs[i], rad, fill, clip);
        push_border(d, segs[i], rad, 1.0f, brd, clip);
    }
    if (has_sel) {
        fari_rect pill = interp_rect_strip(segs, count, anim_t);
        bool sel_dis = all_disabled || (locked_after_first && selected_idx > 0);
        uint32_t fill = sel_dis ? blend_alpha(p->accent, 110U) : p->accent;
        push_fill(d, pill, rad, fill, clip);
        push_border(d, pill, rad, 1.0f, fill, clip);
    }
    for (size_t i = 0U; i < count; ++i) {
        bool dis = all_disabled || (locked_after_first && i > 0U);
        uint32_t fg;
        if (dis) {
            fg = blend_alpha(p->text3, 130U);
        } else if (has_sel) {
            float prox = fmaxf(0.0f, 1.0f - fabsf((float)i - anim_t));
            fg = mix_argb(p->btn_text, p->on_accent, prox);
        } else {
            fg = p->btn_text;
        }
        push_text_font(app, d, segs[i], labels[i], app->skin->type.button, fg, clip, 1, true);
    }
}

static void draw_settings_segmented(player_app *app, draw_ctx *d, const fari_rect segs[3],
                                    const char *const labels[3], int selected_idx, bool locked_after_first,
                                    fari_hit_kind hover_kind, uint32_t anim_id, uint16_t clip) {
    draw_settings_segmented_n(app, d, segs, labels, 3U, selected_idx, locked_after_first, false, hover_kind, anim_id,
                              clip);
}

static void draw_settings_prep(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    fari_settings_prep_layout P =
        fari_layout_settings_prep(app->skin, s, body, &app->catalog, app->settings_show_hidden);

    /* Top switch row: Prep before speaking */
    bool prep_ro = fari_setting_origin_readonly(app->catalog.settings.prep_enabled.origin);
    bool prep_on = app->catalog.settings.prep_enabled.present ? app->catalog.settings.prep_enabled.value
                                                              : app->prep_enabled;
    draw_settings_switch_row(
        app, d, P.sw_row, m.lowercase ? "prep before speaking" : "Prep before speaking",
        m.lowercase ? "always at the lowest effort" : "Always at the lowest effort", false, prep_on, prep_ro,
        app->hover_hit.kind == FARI_HIT_SETTINGS_PREP_ENABLED, false, app->catalog.settings.prep_enabled.origin,
        fari_setting_bool_can_reset(&app->catalog.settings.prep_enabled), P.sw_reset, FARI_SETKEY_PREP_ENABLED,
        FARI_ANIM_SW_SETTINGS_PREP, 0U);

    /* Group header: Model + note + prep.entry origin/reset */
    float gright = draw_settings_origin(
        app, d, P.group_hdr.x + P.group_hdr.w, P.group_hdr.y + P.group_hdr.h * 0.5f,
        app->catalog.settings.prep_entry.origin, fari_setting_str_can_reset(&app->catalog.settings.prep_entry),
        P.entry_reset, FARI_SETKEY_PREP_ENTRY, 0U);
    const char *m_title = m.lowercase ? "model" : "Model";
    float mw = push_text_font(app, d, P.group_hdr, m_title, app->skin->type.group, p->group, 0U, 0, true);
    if (P.group_hdr.x + mw + 16.0f * s < gright) {
        const char *m_note = m.lowercase ? "fallback runs if the model fails, then plain cleanup"
                                         : "Fallback runs if the model fails, then plain cleanup";
        push_text_font(app, d,
                       (fari_rect){P.group_hdr.x + mw + 8.0f * s, P.group_hdr.y,
                                   fmaxf(20.0f, gright - (P.group_hdr.x + mw + 8.0f * s)), P.group_hdr.h},
                       m_note, app->skin->type.group_note, p->group_note, 0U, 0, true);
    }

    if (P.error_banner.h > 0.0f && app->catalog.prep_error[0] != '\0') {
        push_fill(d, P.error_banner, m.row_radius, blend_alpha(p->error, 26U), 0U);
        fari_rect eb = {P.error_banner.x + 8.0f * s, P.error_banner.y + 4.0f * s,
                        fmaxf(20.0f, P.error_banner.w - 16.0f * s), fmaxf(12.0f, P.error_banner.h - 8.0f * s)};
        draw_wrapped_hint(app, d, eb, app->catalog.prep_error, app->skin->type.group_note, p->error, 0U);
    }

    /* Scrollable entry list */
    if (sheet) {
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, P.list, m.row_radius, bg, 0U);
    }
    uint16_t list_clip = push_clip(d, P.list);
    const char *active_eid = (app->catalog.settings.prep_entry.value[0] != '\0')
                                 ? app->catalog.settings.prep_entry.value
                                 : app->catalog.prep_entry;
    const char *fallback_eid = (app->catalog.settings.prep_fallback_entry.present)
                                   ? app->catalog.settings.prep_fallback_entry.value
                                   : app->catalog.prep_fallback_entry;
    bool needs_scroll = P.content_h > P.list.h + 1.0f;
    float right_inset = needs_scroll ? 8.0f * s : 0.0f;
    float max_scroll = fmaxf(0.0f, P.content_h - P.list.h);
    float scroll = fmaxf(0.0f, fminf(max_scroll, app->settings_scroll));
    bool entry_ro = fari_setting_origin_readonly(app->catalog.settings.prep_entry.origin);

    for (size_t vi = 0U; vi < P.visible_count; ++vi) {
        int32_t ei = P.visible_indices[vi];
        const fari_prep_entry *e = &app->catalog.prep_entries[ei];
        float ry = P.list.y + (float)vi * P.row_h - scroll;
        if (ry + P.row_h < P.list.y || ry > P.list.y + P.list.h) {
            continue;
        }
        if (sheet && vi > 0U) {
            push_fill(d, (fari_rect){P.list.x + 12.0f * s, ry, fmaxf(10.0f, P.list.w - 24.0f * s), 1.0f}, 0.0f,
                      p->divider, list_clip);
        }
        fari_rect row = {P.list.x, ry + 1.0f, fmaxf(20.0f, P.list.w - right_inset), fmaxf(14.0f, P.row_h - 2.0f)};
        bool is_sel = (active_eid[0] != '\0' && strcmp(e->id, active_eid) == 0);
        bool is_hov = (!entry_ro && (app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_SELECT ||
                                     app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_DETAIL ||
                                     app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_UNHIDE) &&
                       app->hover_hit.item_index == ei);
        float tx = row.x + m.row_pad_x;
        draw_settings_select_row(app, d, row, is_sel, is_hov, list_clip, &tx);

        float rcy = row.y + row.h * 0.5f;
        float right = row.x + row.w - 4.0f * s;
        /* Trailing chevron to open model detail */
        fari_rect chev_box = {right - P.chevron_w, row.y, P.chevron_w, row.h};
        bool chev_hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_DETAIL && app->hover_hit.item_index == ei);
        draw_icon_chevron_right(d, chev_box, s * 0.85f, chev_hov ? p->accent : p->text3, list_clip);
        right = chev_box.x - 4.0f * s;

        /* Unhide action when showing hidden curated rows */
        if (e->hidden) {
            fari_rect ub = {right - P.unhide_w, row.y, P.unhide_w, row.h};
            bool uhov = (app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_UNHIDE && app->hover_hit.item_index == ei);
            push_text_font(app, d, ub, m.lowercase ? "unhide" : "Unhide", app->skin->type.tag,
                           uhov ? p->text : p->accent, list_clip, 1, true);
            right = ub.x - 4.0f * s;
        }

        /* Trailing status/promo/fallback/custom tags */
        if (e->pin.active && strcmp(e->pin.state, "promo_ended") == 0) {
            right = draw_settings_tag_right(app, d, right, rcy, "promo ended", TAG_TONE_WARN, list_clip);
        } else if (e->pin.active && e->pin.discount > 0.0) {
            char pbuf[24];
            int pct = (int)lround(e->pin.discount <= 1.0 ? e->pin.discount * 100.0 : e->pin.discount);
            snprintf(pbuf, sizeof pbuf, "promo %d%%", pct);
            right = draw_settings_tag_right(app, d, right, rcy, pbuf, TAG_TONE_PAID, list_clip);
        }
        if (fallback_eid[0] != '\0' && strcmp(e->id, fallback_eid) == 0) {
            right = draw_settings_tag_right(app, d, right, rcy, "fallback", TAG_TONE_DEFAULT, list_clip);
        }
        if (!e->enabled) {
            right = draw_settings_tag_right(app, d, right, rcy, "off", TAG_TONE_DEFAULT, list_clip);
        } else if (strcmp(e->origin, "custom") == 0) {
            right = draw_settings_tag_right(app, d, right, rcy, "custom", TAG_TONE_DEFAULT, list_clip);
        } else if (!e->pin.active && e->badge[0] != '\0' && (fallback_eid[0] == '\0' || strcmp(e->id, fallback_eid) != 0)) {
            settings_tag_tone bt =
                (strcasecmp(e->badge, "free") == 0) ? TAG_TONE_FREE : TAG_TONE_DEFAULT;
            right = draw_settings_tag_right(app, d, right, rcy, e->badge, bt, list_clip);
        }

        bool dim = e->hidden || !e->available || !e->enabled;
        uint32_t ncol = dim ? p->text3 : p->row_name;
        uint32_t scol = dim ? blend_alpha(p->text3, 180U) : p->row_sub;
        float avail_w = fmaxf(20.0f, right - tx);
        float name_y = row.y + 4.0f * s;
        float name_h = 18.0f * s;
        float drawn_nw = push_text_font(app, d, (fari_rect){tx, name_y, avail_w, name_h}, e->label,
                                        app->skin->type.row_name, ncol, list_clip, 0, true);
        if ((fari_select_style)m.select == FARI_SELECT_TALLY && is_sel) {
            float dx = tx + drawn_nw + 7.0f * s;
            if (dx + 7.0f * s < right) {
                fari_rect dot = {dx, name_y + (name_h - 6.0f * s) * 0.5f, 6.0f * s, 6.0f * s};
                push_shadow(d, dot, -1.0f, 5.0f * s, 0.0f, p->sel_mark, list_clip);
                push_fill(d, dot, -1.0f, p->sel_mark, list_clip);
            }
        }
        char sub[192] = "";
        const char *prov = (e->provider[0] != '\0') ? e->provider : e->backend;
        if (e->pin.active && strcmp(e->pin.state, "promo_ended") == 0) {
            snprintf(sub, sizeof sub, "%s, pin promotion ended", prov);
        } else if (e->pin.active) {
            snprintf(sub, sizeof sub, "%s, pinned to %s", prov, e->pin.tag);
        } else if (strcmp(e->origin, "custom") == 0) {
            snprintf(sub, sizeof sub, "%s, added by you", prov);
        } else if (!e->available && e->reason[0] != '\0') {
            snprintf(sub, sizeof sub, "%s, %s", prov, e->reason);
        } else if (e->note[0] != '\0') {
            snprintf(sub, sizeof sub, "%s, %s", prov, e->note);
        } else {
            snprintf(sub, sizeof sub, "%s", prov);
        }
        float sub_y = row.y + row.h * 0.5f;
        push_text_font(app, d, (fari_rect){tx, sub_y, avail_w, fmaxf(12.0f, row.y + row.h - sub_y - 3.0f * s)}, sub,
                       app->skin->type.row_sub, scol, list_clip, 0, true);
    }

    if (needs_scroll) {
        float track_h = P.list.h - 4.0f * s;
        float thumb_h = fmaxf(20.0f * s, track_h * (P.list.h / P.content_h));
        float max_s = fmaxf(1.0f, max_scroll);
        float thumb_y = P.list.y + 2.0f * s + (scroll / max_s) * (track_h - thumb_h);
        push_fill(d, (fari_rect){P.list.x + P.list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), list_clip);
    }

    /* Footer: Add a model button, Show N hidden link, keyboard hint, or inline error */
    draw_skin_button(app, d, P.btn_add, m.btn_radius, m.lowercase ? "add a model" : "Add a model", NULL,
                     app->skin->type.button, false, app->hover_hit.kind == FARI_HIT_SETTINGS_ADD_MODEL, false, 0U);
    if (P.btn_hidden.w > 0.0f) {
        char hbuf[32];
        if (app->settings_show_hidden) {
            snprintf(hbuf, sizeof hbuf, "%s", m.lowercase ? "hide hidden" : "Hide hidden");
        } else {
            snprintf(hbuf, sizeof hbuf, m.lowercase ? "show %zu hidden" : "Show %zu hidden", P.hidden_count);
        }
        bool hhov = (app->hover_hit.kind == FARI_HIT_SETTINGS_SHOW_HIDDEN);
        push_text_font(app, d, P.btn_hidden, hbuf, app->skin->type.button, hhov ? p->text : p->accent, 0U, 0, true);
    }
    if (app->settings_err_msg[0] != '\0' &&
        (strncmp(app->settings_err_key, "prep", 4U) == 0)) {
        fari_rect eb = {P.btn_add.x + P.btn_add.w + 8.0f * s, P.btn_add.y,
                        fmaxf(20.0f, body.x + body.w - (P.btn_add.x + P.btn_add.w + 8.0f * s)), P.btn_add.h};
        push_text_font(app, d, eb, app->settings_err_msg, app->skin->type.group_note, p->error, 0U, 2, true);
    } else if (P.kbd_hint.w > 60.0f * s) {
        const char *kh = m.lowercase ? "ctrl 1-4 tab  esc back" : "Ctrl 1 to 4 switch tabs";
        push_text_font(app, d, P.kbd_hint, kh, app->skin->type.kbd, p->text3, 0U, 2, true);
    }
}

static void draw_settings_entry_detail(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
    if (ei < 0) {
        push_text_font(app, d, body, "Entry not found", app->skin->type.row_sub, p->text3, 0U, 1, true);
        return;
    }
    const fari_prep_entry *e = &app->catalog.prep_entries[ei];
    fari_settings_entry_layout E =
        fari_layout_settings_entry(app->skin, s, body, &app->catalog, ei, app->providers.count);

    if (E.has_providers) {
        push_text_font(app, d, E.prov_group,
                       m.lowercase ? "provider on openrouter" : "Provider on OpenRouter",
                       app->skin->type.group, p->group, 0U, 0, true);
        if (sheet) {
            uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
            push_fill(d, E.prov_list, m.row_radius, bg, 0U);
        }
        uint16_t pclip = push_clip(d, E.prov_list);
        if (app->providers.state == PROVIDERS_LOADING) {
            push_text_font(app, d,
                           (fari_rect){E.prov_list.x + 10.0f * s, E.prov_list.y + 8.0f * s,
                                       fmaxf(20.0f, E.prov_list.w - 20.0f * s), 24.0f * s},
                           "Loading OpenRouter providers...", app->skin->type.row_sub, p->text3, pclip, 0, true);
        } else {
            bool needs_scroll = E.prov_content_h > E.prov_list.h + 1.0f;
            float right_inset = needs_scroll ? 8.0f * s : 0.0f;
            size_t total_rows = app->providers.count + 1U;
            for (size_t ri = 0U; ri < total_rows; ++ri) {
                float ry = E.prov_list.y + (float)ri * E.prov_row_h - app->settings_prov_scroll;
                if (ry + E.prov_row_h < E.prov_list.y || ry > E.prov_list.y + E.prov_list.h) {
                    continue;
                }
                if (sheet && ri > 0U) {
                    push_fill(d,
                              (fari_rect){E.prov_list.x + 12.0f * s, ry, fmaxf(10.0f, E.prov_list.w - 24.0f * s), 1.0f},
                              0.0f, p->divider, pclip);
                }
                bool is_fastest = (ri == app->providers.count);
                int32_t hit_idx = is_fastest ? -1 : (int32_t)ri;
                bool is_sel = is_fastest
                                  ? !e->pin.active
                                  : (e->pin.active && strcmp(e->pin.tag, app->providers.items[ri].tag) == 0);
                bool is_hov =
                    (app->hover_hit.kind == FARI_HIT_SETTINGS_PROVIDER && app->hover_hit.item_index == hit_idx);
                fari_rect row = {E.prov_list.x, ry + 1.0f, fmaxf(20.0f, E.prov_list.w - right_inset),
                                 fmaxf(14.0f, E.prov_row_h - 2.0f)};
                float tx = row.x + m.row_pad_x;
                draw_settings_select_row(app, d, row, is_sel, is_hov, pclip, &tx);

                float rcy = row.y + row.h * 0.5f;
                float right = row.x + row.w - m.row_pad_x;
                const char *title = is_fastest ? (m.lowercase ? "fastest available" : "Fastest available")
                                               : app->providers.items[ri].tag;
                char sub[128] = "";
                if (is_fastest) {
                    snprintf(sub, sizeof sub, "%s",
                             m.lowercase ? "openrouter picks, zero retention only"
                                         : "OpenRouter picks, zero retention only");
                } else {
                    const fari_or_provider *ep = &app->providers.items[ri];
                    if (ep->discount > 0.0) {
                        char pbuf[24];
                        int pct = (int)lround(ep->discount <= 1.0 ? ep->discount * 100.0 : ep->discount);
                        snprintf(pbuf, sizeof pbuf, "promo %d%%", pct);
                        right = draw_settings_tag_right(app, d, right, rcy, pbuf, TAG_TONE_PAID, pclip);
                    } else if (ep->zdr) {
                        right = draw_settings_tag_right(app, d, right, rcy, "zdr", TAG_TONE_DEFAULT, pclip);
                    }
                    if (ep->has_est_seconds && ep->has_tps) {
                        snprintf(sub, sizeof sub, "about %.1f s a prep, %.0f tokens/s", ep->estimated_seconds,
                                 ep->throughput_tps);
                    } else if (ep->has_est_seconds) {
                        snprintf(sub, sizeof sub, "about %.1f s a prep", ep->estimated_seconds);
                    } else if (ep->has_tps) {
                        snprintf(sub, sizeof sub, "%.0f tokens/s", ep->throughput_tps);
                    } else {
                        snprintf(sub, sizeof sub, "%s", ep->provider_name);
                    }
                }
                float avail_w = fmaxf(20.0f, right - tx);
                push_text_font(app, d, (fari_rect){tx, row.y + 3.0f * s, avail_w, 17.0f * s}, title,
                               app->skin->type.row_name, p->row_name, pclip, 0, true);
                push_text_font(app, d, (fari_rect){tx, row.y + row.h * 0.5f, avail_w, 15.0f * s}, sub,
                               app->skin->type.row_sub, p->row_sub, pclip, 0, true);
            }
            if (needs_scroll) {
                float track_h = E.prov_list.h - 4.0f * s;
                float thumb_h = fmaxf(18.0f * s, track_h * (E.prov_list.h / E.prov_content_h));
                float max_s = fmaxf(1.0f, E.prov_content_h - E.prov_list.h);
                float thumb_y = E.prov_list.y + 2.0f * s + (app->settings_prov_scroll / max_s) * (track_h - thumb_h);
                push_fill(d, (fari_rect){E.prov_list.x + E.prov_list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                          blend_alpha(p->text2, 110U), pclip);
            }
        }
        if (app->providers.state == PROVIDERS_ERROR && app->providers.err_buf[0] != '\0') {
            draw_wrapped_hint(app, d, E.prov_note, app->providers.err_buf, app->skin->type.group_note, p->error, 0U);
        } else {
            draw_wrapped_hint(
                app, d, E.prov_note,
                "If the promotion ends, fari warns you and goes back to the fastest available.",
                app->skin->type.group_note, p->text3, 0U);
        }
    }

    /* Effort segmented control */
    push_text_font(app, d, E.effort_group, m.lowercase ? "effort" : "Effort", app->skin->type.group, p->group, 0U, 0,
                   true);
    static const char *const eff_cap[3] = {"Lowest", "Low", "Medium"};
    static const char *const eff_low[3] = {"lowest", "low", "medium"};
    int eff_idx = 0;
    if (strcmp(e->effort, "low") == 0) {
        eff_idx = 1;
    } else if (strcmp(e->effort, "medium") == 0 || strcmp(e->effort, "high") == 0) {
        eff_idx = 2;
    }
    draw_settings_segmented(app, d, E.effort_segs, m.lowercase ? eff_low : eff_cap, eff_idx, !E.is_custom,
                            FARI_HIT_SETTINGS_EFFORT, FARI_ANIM_SEG_ENTRY_EFFORT, 0U);

    /* Enabled, Fallback, and Hide switches (curated) or Remove button (custom) */
    const char *cur_fb = (app->catalog.settings.prep_fallback_entry.present)
                             ? app->catalog.settings.prep_fallback_entry.value
                             : app->catalog.prep_fallback_entry;
    bool is_fb = (strcmp(cur_fb, e->id) == 0);
    bool fb_ro = fari_setting_origin_readonly(app->catalog.settings.prep_fallback_entry.origin);

    if (sheet) {
        float grp_bot = E.is_custom ? (E.sw_fallback.y + E.sw_fallback.h) : (E.sw_hide.y + E.sw_hide.h);
        fari_rect grp = {E.sw_enabled.x, E.sw_enabled.y, E.sw_enabled.w, grp_bot - E.sw_enabled.y};
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, grp, m.row_radius, bg, 0U);
        push_fill(d, (fari_rect){grp.x + 12.0f * s, E.sw_fallback.y - 1.0f, fmaxf(10.0f, grp.w - 24.0f * s), 1.0f},
                  0.0f, p->divider, 0U);
        if (!E.is_custom) {
            push_fill(d, (fari_rect){grp.x + 12.0f * s, E.sw_hide.y - 1.0f, fmaxf(10.0f, grp.w - 24.0f * s), 1.0f},
                      0.0f, p->divider, 0U);
        }
    }
    draw_settings_switch_row(
        app, d, E.sw_enabled, m.lowercase ? "enabled" : "Enabled", NULL, false, e->enabled, false,
        app->hover_hit.kind == FARI_HIT_SETTINGS_ENTRY_ENABLED, sheet, FARI_ORIGIN_DEFAULT, false, (fari_rect){0},
        FARI_SETKEY_NONE, FARI_ANIM_SW_ENTRY_ENABLED, 0U);
    draw_settings_switch_row(
        app, d, E.sw_fallback, m.lowercase ? "use as fallback" : "Use as fallback", NULL, false, is_fb, fb_ro,
        app->hover_hit.kind == FARI_HIT_SETTINGS_USE_FALLBACK, sheet,
        app->catalog.settings.prep_fallback_entry.origin,
        fari_setting_str_can_reset(&app->catalog.settings.prep_fallback_entry), E.sw_fallback_reset,
        FARI_SETKEY_PREP_FALLBACK, FARI_ANIM_SW_ENTRY_FALLBACK, 0U);

    if (E.is_custom) {
        bool rhov = (app->hover_hit.kind == FARI_HIT_SETTINGS_REMOVE_ENTRY);
        draw_skin_button(app, d, E.btn_remove, m.btn_radius, m.lowercase ? "remove" : "Remove", NULL,
                         app->skin->type.button, false, rhov, false, 0U);
    } else {
        draw_settings_switch_row(app, d, E.sw_hide, m.lowercase ? "hide from the list" : "Hide from the list", NULL,
                                 false, e->hidden, false, app->hover_hit.kind == FARI_HIT_SETTINGS_HIDE_ENTRY, sheet,
                                 FARI_ORIGIN_DEFAULT, false, (fari_rect){0}, FARI_SETKEY_NONE,
                                 FARI_ANIM_SW_ENTRY_HIDE, 0U);
    }

    if (app->settings_err_msg[0] != '\0') {
        fari_rect err_box = {body.x, body.y + body.h - 16.0f * s, body.w, 16.0f * s};
        push_text_font(app, d, err_box, app->settings_err_msg, app->skin->type.group_note, p->error, 0U, 0, true);
    }
}

static void draw_settings_add_model(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    fari_settings_add_layout A =
        fari_layout_settings_add(app->skin, s, body, &app->catalog, app->settings_add_backend);

    push_text_font(app, d, A.backend_group, m.lowercase ? "backend" : "Backend", app->skin->type.group, p->group, 0U, 0,
                   true);
    float bgap = 6.0f * s;
    size_t bcols = (A.backend_cols > 0U) ? A.backend_cols : 2U;
    float col_w = (A.backend_list.w - bgap * (float)(bcols - 1U)) / (float)bcols;
    for (size_t i = 0U; i < A.avail_count; ++i) {
        int32_t bi = A.avail_backends[i];
        const fari_prep_item *be = &app->catalog.prep_items[bi];
        size_t row = i / bcols;
        size_t col = i % bcols;
        fari_rect br = {A.backend_list.x + (float)col * (col_w + bgap),
                        A.backend_list.y + (float)row * (A.backend_row_h + 4.0f * s), col_w, A.backend_row_h};
        bool sel = (bi == app->settings_add_backend);
        bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_ADD_BACKEND && app->hover_hit.item_index == bi);
        draw_skin_button(app, d, br, m.chip_radius, be->provider[0] != '\0' ? be->provider : be->backend, NULL,
                         app->skin->type.chip_name, sel, hov, false, 0U);
    }

    push_text_font(app, d, A.model_group, m.lowercase ? "model" : "Model", app->skin->type.group, p->group, 0U, 0, true);
    bool is_openrouter = (app->settings_add_backend >= 0 &&
                          (size_t)app->settings_add_backend < app->catalog.prep_count &&
                          strcmp(app->catalog.prep_items[app->settings_add_backend].backend, "openrouter") == 0);
    push_fill(d, A.model_input, m.field_radius > 0.0f ? m.field_radius : 6.0f * s, p->field_fill, 0U);
    bool focused = (app->add_model_editor != NULL && ush_text_area_is_focused(app->add_model_editor));
    push_border(d, A.model_input, m.field_radius > 0.0f ? m.field_radius : 6.0f * s, 1.0f,
                focused ? p->accent : p->field_border, 0U);
    uint16_t iclip = push_clip(d, A.model_input_inner);
    ush_text_view tv = (app->add_model_editor != NULL) ? ush_text_area_text(app->add_model_editor)
                                                       : (ush_text_view){0};
    if (tv.len == 0U) {
        const char *ph = is_openrouter ? "e.g. z-ai/glm-5.3:free"
                                       : (m.lowercase ? "type a model id..." : "Type a model id...");
        push_text_font(app, d, A.model_input_inner, ph, app->skin->type.search, p->placeholder, iclip, 0, true);
    } else {
        char tmp[128];
        size_t n = (tv.len < sizeof tmp - 1U) ? tv.len : (sizeof tmp - 1U);
        memcpy(tmp, tv.data, n);
        tmp[n] = '\0';
        float tw = push_text_font(app, d, A.model_input_inner, tmp, app->skin->type.search, p->field_text, iclip, 0,
                                  true);
        if (focused) {
            push_fill(d,
                      (fari_rect){A.model_input_inner.x + tw + 1.5f * s, A.model_input_inner.y + 3.0f * s, 1.5f * s,
                                  fmaxf(10.0f, A.model_input_inner.h - 6.0f * s)},
                      0.0f, p->caret, iclip);
        }
    }

    if (A.model_list.h >= 20.0f * s && app->settings_add_backend >= 0 &&
        (size_t)app->settings_add_backend < app->catalog.prep_count) {
        const fari_prep_item *be = &app->catalog.prep_items[app->settings_add_backend];
        float max_mscroll = fmaxf(0.0f, (float)be->model_count * A.model_row_h - A.model_list.h);
        float mscroll = fmaxf(0.0f, fminf(max_mscroll, app->settings_scroll));
        uint16_t mclip = push_clip(d, A.model_list);
        for (size_t i = 0U; i < be->model_count; ++i) {
            float ry = A.model_list.y + (float)i * A.model_row_h - mscroll;
            if (ry + A.model_row_h < A.model_list.y || ry > A.model_list.y + A.model_list.h) {
                continue;
            }
            fari_rect row = {A.model_list.x, ry + 1.0f, A.model_list.w, fmaxf(14.0f, A.model_row_h - 2.0f)};
            bool sel = ((int32_t)i == app->settings_add_suggestion);
            bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_ADD_SUGGESTION &&
                        app->hover_hit.item_index == (int32_t)i);
            float tx = row.x + m.row_pad_x;
            draw_settings_select_row(app, d, row, sel, hov, mclip, &tx);
            const char *mname = (be->models[i].name[0] != '\0') ? be->models[i].name : be->models[i].id;
            push_text_font(app, d, (fari_rect){tx, row.y, fmaxf(20.0f, row.x + row.w - tx - 8.0f * s), row.h}, mname,
                           app->skin->type.row_name, p->row_name, mclip, 0, true);
        }
    }

    push_text_font(app, d, A.effort_group, m.lowercase ? "effort" : "Effort", app->skin->type.group, p->group, 0U, 0,
                   true);
    static const char *const eff_cap[3] = {"Lowest", "Low", "Medium"};
    static const char *const eff_low[3] = {"lowest", "low", "medium"};
    draw_settings_segmented(app, d, A.effort_segs, m.lowercase ? eff_low : eff_cap, app->settings_add_effort, false,
                            FARI_HIT_SETTINGS_ADD_EFFORT, FARI_ANIM_SEG_ADD_EFFORT, 0U);

    draw_skin_button(app, d, A.btn_save, m.btn_radius, m.lowercase ? "add model" : "Add model", NULL,
                     app->skin->type.button_pri, true, app->hover_hit.kind == FARI_HIT_SETTINGS_ADD_SUBMIT, false, 0U);
}

static fari_rect shift_rect_y(fari_rect r, float dy) {
    r.y += dy;
    return r;
}

static void draw_settings_stepper_row(const player_app *app, draw_ctx *d, fari_rect row, fari_rect dec_rect,
                                      fari_rect val_rect, fari_rect inc_rect, fari_rect reset_rect, const char *label,
                                      const char *value_text, bool readonly, bool at_min, bool at_max, bool sheet,
                                      fari_hit_kind dec_hit, fari_hit_kind inc_hit, fari_setting_origin origin,
                                      bool can_reset, fari_setting_key_id key_id, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    float pad_x = sheet ? 12.0f * s : 4.0f * s;
    float cy = row.y + row.h * 0.5f;
    push_text_font(app, d,
                   (fari_rect){row.x + pad_x, row.y, fmaxf(40.0f, dec_rect.x - (row.x + pad_x) - 8.0f * s), row.h},
                   label, app->skin->type.chip_name, readonly ? p->text3 : p->text, clip, 0, true);

    float srad = fminf(m.btn_radius, 5.0f * s);
    bool dec_hov = (!readonly && !at_min && app->hover_hit.kind == dec_hit);
    bool inc_hov = (!readonly && !at_max && app->hover_hit.kind == inc_hit);

    uint32_t dec_fill = dec_hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill;
    uint32_t inc_fill = inc_hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill;
    push_fill(d, dec_rect, srad, dec_fill, clip);
    push_control_edge(app, d, dec_rect, srad, 1.0f, p->btn_border, clip);
    push_text_font(app, d, dec_rect, "-", app->skin->type.chip_name, (readonly || at_min) ? p->text3 : p->btn_text,
                   clip, 1, true);

    push_fill(d, val_rect, srad, p->field_fill, clip);
    push_border(d, val_rect, srad, 1.0f, p->field_border, clip);
    push_text_font(app, d, val_rect, value_text, app->skin->type.chip_name, readonly ? p->text3 : p->text, clip, 1,
                   true);

    push_fill(d, inc_rect, srad, inc_fill, clip);
    push_control_edge(app, d, inc_rect, srad, 1.0f, p->btn_border, clip);
    push_text_font(app, d, inc_rect, "+", app->skin->type.chip_name, (readonly || at_max) ? p->text3 : p->btn_text,
                   clip, 1, true);

    (void)draw_settings_origin(app, d, row.x + row.w - (sheet ? 12.0f * s : 4.0f * s), cy, origin, can_reset,
                               reset_rect, key_id, clip);
}

static void draw_cast_speaker_row(const player_app *app, draw_ctx *d, fari_rect row, const char *speaker_name,
                                  const char *voice_label, const char *tag_text, settings_tag_tone tag_tone,
                                  bool hovered, bool sheet, uint16_t clip);

/* A row whose value steps through a short list: label, note, and a value between two arrows. */
static void draw_settings_choice_row(const player_app *app, draw_ctx *d, fari_rect row, fari_rect dec, fari_rect val,
                                     fari_rect inc, const char *label, const char *note, bool warn, const char *value,
                                     bool readonly, fari_hit_kind kind, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    float pad = sheet ? 12.0f * s : 4.0f * s;
    if (sheet) {
        push_fill(d, row, m.row_radius, ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill, clip);
    }
    float tw = fmaxf(20.0f, dec.x - row.x - pad - 8.0f * s);
    fari_rect name = {row.x + pad, row.y + 4.0f * s, tw, 18.0f * s};
    if (note[0] == '\0') {
        name = (fari_rect){row.x + pad, row.y, tw, row.h};
    }
    push_text_font(app, d, name, label, app->skin->type.row_name, p->row_name, clip, 0, true);
    push_text_font(app, d,
                   (fari_rect){row.x + pad, row.y + row.h * 0.5f + 1.0f * s, tw,
                               fmaxf(12.0f, row.h * 0.5f - 4.0f * s)},
                   note, app->skin->type.row_sub, warn ? p->warning : p->row_sub, clip, 0, true);
    float rad = fminf(m.btn_radius, 5.0f * s);
    const fari_rect arrows[2] = {dec, inc};
    static const char *const glyphs[2] = {"\xE2\x80\xB9", "\xE2\x80\xBA"};
    for (int32_t i = 0; i < 2; ++i) {
        bool hot = !readonly && app->hover_hit.kind == kind && app->hover_hit.item_index == i;
        push_fill(d, arrows[i], rad, hot ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill, clip);
        push_control_edge(app, d, arrows[i], rad, 1.0f, p->btn_border, clip);
        push_text_font(app, d, arrows[i], glyphs[i], app->skin->type.chip_name, readonly ? p->text3 : p->btn_text, clip,
                       1, true);
    }
    push_text_font(app, d, val, value, app->skin->type.chip_name, readonly ? p->text3 : p->text, clip, 1, true);
}

/* A row that opens something: a chevron to the right, or up and down for what unfolds in place. */
static void draw_settings_open_row(const player_app *app, draw_ctx *d, fari_rect row, const char *label,
                                   const char *note, bool unfolds, bool open, bool hovered, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    float pad = sheet ? 12.0f * s : 4.0f * s;
    uint32_t fill = !sheet ? 0U : (((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill);
    push_fill(d, row, m.row_radius, hovered ? brighten_hover(fill, app->theme.dark_theme) : fill, clip);
    float cx = row.x + row.w - pad - 4.0f * s;
    if (unfolds) {
        draw_icon_chevron(d, cx, row.y + row.h * 0.5f, s * 0.95f, open, hovered ? p->text : p->text3, clip);
    } else {
        draw_icon_chevron_right(d, (fari_rect){cx - 6.0f * s, row.y, 12.0f * s, row.h}, s * 0.85f,
                                hovered ? p->text : p->text3, clip);
    }
    float tw = fmaxf(20.0f, cx - 14.0f * s - row.x - pad);
    push_text_font(app, d, (fari_rect){row.x + pad, row.y + 4.0f * s, tw, 18.0f * s}, label, app->skin->type.row_name,
                   p->row_name, clip, 0, true);
    push_text_font(app, d,
                   (fari_rect){row.x + pad, row.y + row.h * 0.5f + 1.0f * s, tw, fmaxf(12.0f, row.h * 0.5f - 4.0f * s)},
                   note, app->skin->type.row_sub, p->row_sub, clip, 0, true);
}

/* The voice saved for ROUTE or FAM by name, with its accent and gender in OUT. NULL when the model picks its own. */
static const char *own_voice(const player_app *app, const char *route, const fari_cast_family *fam, char *out,
                             size_t cap) {
    out[0] = '\0';
    const char *own = fari_saved_voice(&app->catalog.voice_prefs, route, fam->id);
    if (own == NULL) {
        return NULL;
    }
    int32_t at = fari_cast_voice_find(fam, own);
    if (at >= 0) {
        fari_cast_voice_detail(&fam->voices[at], out, cap);
        out[0] = app->skin->metrics.lowercase ? out[0] : (char)toupper((unsigned char)out[0]);
    }
    return fari_cast_voice_label(fam, own);
}

/* How voices are chosen, each part shown only when the snapshot reports it. */
static void draw_settings_voices(player_app *app, draw_ctx *d, const fari_settings_voices_layout *V, float dy,
                                 uint16_t clip) {
    if (V->group.h <= 0.0f) {
        return;
    }
    const fari_palette *p = &app->pal;
    float s = app->ui_scale;
    bool low = app->skin->metrics.lowercase;
    const fari_voice_prefs *vp = &app->catalog.voice_prefs;
    const fari_cast_family *home = (V->home >= 0) ? &app->catalog.cast.families[V->home] : NULL;
    fari_hit_kind hover = app->hover_hit.kind;
    char value[48];
    char note[256];
    push_text_font(app, d, shift_rect_y(V->group, dy), low ? "voice" : "Voice", app->skin->type.group, p->group, clip, 0,
                   true);
    if (V->choice_segs[0].h > 0.0f) {
        static const char *const cap[3] = {"Same voice", "Matching", "Surprise me"};
        static const char *const lower[3] = {"same voice", "matching", "surprise me"};
        fari_rect segs[3];
        for (int i = 0; i < 3; ++i) {
            segs[i] = shift_rect_y(V->choice_segs[i], dy);
        }
        draw_settings_segmented_n(app, d, segs, low ? lower : cap, 3U, (int)V->choice, false,
                                  fari_setting_origin_readonly(vp->variety.origin), FARI_HIT_SETTINGS_VOICE_CHOICE,
                                  FARI_ANIM_SEG_VOICE_CHOICE, clip);
        draw_wrapped_hint(app, d, shift_rect_y(V->choice_hint, dy), fari_voice_choice_hint(V->choice),
                          app->skin->type.group_note, p->text3, clip);
    }
    if (V->home_voice_row.h > 0.0f && home != NULL) {
        const char *name = own_voice(app, compose_route(app), home, note, sizeof note);
        if (name == NULL) {
            name = low ? "the model's own voice" : "The model's own voice";
            snprintf(note, sizeof note, "%s", low ? "choose another" : "Choose another");
        }
        draw_settings_open_row(app, d, shift_rect_y(V->home_voice_row, dy), name, note, false, false,
                               hover == FARI_HIT_SETTINGS_DEFAULT_VOICE && app->hover_hit.item_index == 0, clip);
    }
    if (V->accent_row.h > 0.0f) {
        const fari_accent_list *list = route_accents(app, compose_route(app));
        fari_accent_label(list, vp->accent.value, "Natural", value, sizeof value);
        bool warn = fari_accent_warning(list, vp->accent.value, note, sizeof note);
        draw_settings_choice_row(app, d, shift_rect_y(V->accent_row, dy), shift_rect_y(V->accent_dec, dy),
                                 shift_rect_y(V->accent_val, dy), shift_rect_y(V->accent_inc, dy),
                                 low ? "accent" : "Accent", warn ? note : "", warn, value,
                                 fari_setting_origin_readonly(vp->accent.origin), FARI_HIT_SETTINGS_ACCENT, clip);
    }
    if (V->gender_row.h > 0.0f) {
        const char *g = vp->gender.value;
        const char *shown = (g[0] == 'f') ? "Female" : ((g[0] == 'm') ? "Male" : "Either");
        draw_settings_choice_row(app, d, shift_rect_y(V->gender_row, dy), shift_rect_y(V->gender_dec, dy),
                                 shift_rect_y(V->gender_val, dy), shift_rect_y(V->gender_inc, dy),
                                 low ? "gender" : "Gender", "", false, shown,
                                 fari_setting_origin_readonly(vp->gender.origin), FARI_HIT_SETTINGS_GENDER, clip);
    }
    if (V->match_note.h > 0.0f && home != NULL) {
        const char *own = fari_voice_pref_find(vp->accents, vp->accent_count, home->id);
        bool none = false;
        if (format_match_note(app, (own != NULL) ? own : vp->accent.value, vp->gender.value, note, sizeof note, &none)) {
            push_text_font(app, d, shift_rect_y(V->match_note, dy), note, app->skin->type.group_note,
                           none ? p->warning : p->text2, clip, 0, true);
        }
    }
    if (V->avoided_row.h > 0.0f) {
        snprintf(note, sizeof note, "%zu voice%s", vp->avoided_count, (vp->avoided_count == 1U) ? "" : "s");
        draw_settings_open_row(app, d, shift_rect_y(V->avoided_row, dy), low ? "never again" : "Never again", note, true,
                               V->avoided_shown > 0U, hover == FARI_HIT_SETTINGS_AVOIDED, clip);
    }
    for (size_t i = 0U; i < V->avoided_shown; ++i) {
        const fari_cast_family_voice *av = &vp->avoided[i];
        fari_rect row = shift_rect_y(V->avoided_rows[i], dy);
        fari_rect btn = shift_rect_y(V->allow_btns[i], dy);
        const fari_cast_family *fam = NULL;
        for (size_t k = 0U; k < app->catalog.cast.family_count; ++k) {
            fam = (strcmp(app->catalog.cast.families[k].id, av->family) == 0) ? &app->catalog.cast.families[k] : fam;
        }
        float x = row.x + ((btn.x + btn.w < row.x + row.w - 8.0f * s) ? 12.0f * s : 4.0f * s);
        float w = push_text_font(app, d, (fari_rect){x, row.y, btn.x - x - 10.0f * s, row.h},
                                 (fam != NULL) ? fari_cast_voice_label(fam, av->voice) : av->voice,
                                 app->skin->type.label, p->text, clip, 0, true);
        float sub_x = x + w + 8.0f * s;
        if (btn.x - 10.0f * s - sub_x > 24.0f * s) {
            push_text_font(app, d, (fari_rect){sub_x, row.y, btn.x - 10.0f * s - sub_x, row.h},
                           (fam != NULL && fam->label[0] != '\0') ? fam->label : av->family, app->skin->type.row_sub,
                           p->row_sub, clip, 0, true);
        }
        draw_skin_button(app, d, btn, app->theme.skin == FARI_SKIN_LIQUID ? -1.0f : 6.0f * s, NULL, NULL,
                         app->skin->type.pill_small, false,
                         hover == FARI_HIT_SETTINGS_ALLOW && app->hover_hit.item_index == (int32_t)i, false, clip);
        push_text_font(app, d, btn, low ? "allow" : "Allow", app->skin->type.pill_small, p->btn_text, clip, 1, true);
    }
    if (V->per_model_row.h > 0.0f) {
        size_t own = 0U;
        const fari_cast_family *only = NULL;
        size_t n = fari_cast_active_family_count(&app->catalog);
        for (size_t i = 0U; i < n; ++i) {
            const fari_cast_family *fam = fari_cast_active_family(&app->catalog, (int32_t)i);
            if (fari_voice_pref_find(vp->accents, vp->accent_count, fam->id) != NULL ||
                (fam != home && fari_voice_pref_find(vp->voices, vp->voice_count, fam->id) != NULL)) {
                ++own;
                only = fam;
            }
        }
        if (own == 0U) {
            snprintf(note, sizeof note, "The same for all of them");
        } else if (own == 1U) {
            snprintf(note, sizeof note, "%s has its own", (only->label[0] != '\0') ? only->label : only->id);
        } else {
            snprintf(note, sizeof note, "%zu have their own", own);
        }
        draw_settings_open_row(app, d, shift_rect_y(V->per_model_row, dy), low ? "per model" : "Per model", note, true,
                               V->family >= 0, hover == FARI_HIT_SETTINGS_PER_MODEL, clip);
    }
    const fari_cast_family *fam = (V->family >= 0) ? &app->catalog.cast.families[V->family] : NULL;
    if (fam == NULL) {
        return;
    }
    const char *fam_name = (fam->label[0] != '\0') ? fam->label : fam->id;
    if (V->fam_count > 1U) {
        const char *labels[FARI_MAX_CAST_FAMILIES];
        fari_rect segs[FARI_MAX_CAST_FAMILIES];
        int selected = 0;
        for (size_t i = 0U; i < V->fam_count; ++i) {
            const fari_cast_family *each = fari_cast_active_family(&app->catalog, (int32_t)i);
            labels[i] = (each->label[0] != '\0') ? each->label : each->id;
            segs[i] = shift_rect_y(V->fam_segs[i], dy);
            selected = (each == fam) ? (int)i : selected;
        }
        draw_settings_segmented_n(app, d, segs, labels, V->fam_count, selected, false, false,
                                  FARI_HIT_SETTINGS_VOICES_FAMILY, FARI_ANIM_SEG_CAST_FAMILY, clip);
    }
    char label[64];
    if (V->voice_row.h > 0.0f) {
        snprintf(label, sizeof label, "%s voice", fam_name);
        char detail[160];
        const char *name = own_voice(app, NULL, fam, detail, sizeof detail);
        if (name == NULL) {
            snprintf(note, sizeof note, "%s", low ? "as chosen above" : "As chosen above");
        } else {
            snprintf(note, sizeof note, "%s%s%s", name, (detail[0] != '\0') ? ", " : "", detail);
        }
        draw_settings_open_row(app, d, shift_rect_y(V->voice_row, dy), label, note, false, false,
                               hover == FARI_HIT_SETTINGS_DEFAULT_VOICE && app->hover_hit.item_index == 1, clip);
    }
    if (V->fam_accent_row.h > 0.0f) {
        const fari_accent_list *list = route_accents(app, family_route(app, fam->id));
        const char *own = fari_voice_pref_find(vp->accents, vp->accent_count, fam->id);
        fari_accent_label(list, own, "As above", value, sizeof value);
        bool warn = fari_accent_warning(list, (own != NULL) ? own : vp->accent.value, note, sizeof note);
        snprintf(label, sizeof label, "%s accent", fam_name);
        draw_settings_choice_row(app, d, shift_rect_y(V->fam_accent_row, dy), shift_rect_y(V->fam_accent_dec, dy),
                                 shift_rect_y(V->fam_accent_val, dy), shift_rect_y(V->fam_accent_inc, dy), label,
                                 warn ? note : "", warn, value, vp->accents_readonly, FARI_HIT_SETTINGS_FAMILY_ACCENT,
                                 clip);
    }
}

static void draw_settings_speech(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    fari_settings_speech_layout S =
        fari_layout_settings_speech_view(app->skin, s, body, &app->catalog, speech_view(app));

    bool needs_body_scroll = (!app->settings_fallback_open && S.content_h > body.h + 1.0f);
    float scroll = 0.0f;
    if (needs_body_scroll) {
        float max_s = fmaxf(0.0f, S.content_h - body.h);
        scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll));
    }
    if (app->settings_fallback_open) {
        scroll = S.fallback_scroll;
    }
    uint16_t bclip = (needs_body_scroll || app->settings_fallback_open) ? push_clip(d, body) : 0U;
    float dy = -scroll;

    fari_rect r_group_hdr = shift_rect_y(S.group_hdr, dy);
    fari_rect r_route_chip = shift_rect_y(S.route_chip, dy);
    fari_rect r_route_reset = shift_rect_y(S.route_reset, dy);
    fari_rect r_kokoro_row = shift_rect_y(S.kokoro_row, dy);
    fari_rect r_kokoro_reset = shift_rect_y(S.kokoro_reset, dy);
    fari_rect r_expr_group = shift_rect_y(S.expr_group, dy);
    fari_rect r_expr_reset = shift_rect_y(S.expr_reset, dy);
    fari_rect r_expr_segs[3];
    for (int i = 0; i < 3; ++i) {
        r_expr_segs[i] = shift_rect_y(S.expr_segs[i], dy);
    }
    fari_rect r_expr_hint = shift_rect_y(S.expr_hint, dy);
    fari_rect r_cast_row = shift_rect_y(S.cast_row, dy);
    fari_rect r_sfx_row = shift_rect_y(S.sfx_row, dy);
    fari_rect r_sfx_reset = shift_rect_y(S.sfx_reset, dy);
    fari_rect r_render_group = shift_rect_y(S.render_group, dy);
    fari_rect r_horizon_row = shift_rect_y(S.horizon_row, dy);
    fari_rect r_horizon_dec = shift_rect_y(S.horizon_dec, dy);
    fari_rect r_horizon_val = shift_rect_y(S.horizon_val, dy);
    fari_rect r_horizon_inc = shift_rect_y(S.horizon_inc, dy);
    fari_rect r_horizon_reset = shift_rect_y(S.horizon_reset, dy);
    fari_rect r_in_flight_row = shift_rect_y(S.in_flight_row, dy);
    fari_rect r_in_flight_dec = shift_rect_y(S.in_flight_dec, dy);
    fari_rect r_in_flight_val = shift_rect_y(S.in_flight_val, dy);
    fari_rect r_in_flight_inc = shift_rect_y(S.in_flight_inc, dy);
    fari_rect r_in_flight_reset = shift_rect_y(S.in_flight_reset, dy);

    draw_settings_voices(app, d, &S.voices, dy, bclip);

    /* 1. When the voice fails + inline "then try" note */
    const char *fail_title = m.lowercase ? "when the voice fails" : "When the voice fails";
    float ftw = push_text_font(app, d, r_group_hdr, fail_title, app->skin->type.group, p->group, bclip, 0, true);
    if (r_group_hdr.x + ftw + 14.0f * s < r_group_hdr.x + r_group_hdr.w) {
        push_text_font(app, d,
                       (fari_rect){r_group_hdr.x + ftw + 8.0f * s, r_group_hdr.y,
                                   fmaxf(20.0f, r_group_hdr.w - ftw - 8.0f * s), r_group_hdr.h},
                       "then try", app->skin->type.group_note, p->group_note, bclip, 0, true);
    }

    /* Fallback route chip */
    bool route_ro = fari_setting_origin_readonly(app->catalog.settings.speech_fallback_route.origin);
    bool route_hov = (!route_ro && app->hover_hit.kind == FARI_HIT_SETTINGS_FALLBACK_ROUTE);
    bool open = app->settings_fallback_open;
    uint32_t cfill = open ? p->chip_open_fill
                          : (route_hov ? brighten_hover(p->chip_fill, app->theme.dark_theme) : p->chip_fill);
    push_fill(d, r_route_chip, m.chip_radius, cfill, bclip);
    push_border(d, r_route_chip, m.chip_radius, m.border_w > 0.0f ? m.border_w : 1.0f,
                open ? p->chip_open_border : p->chip_border, bclip);

    float ccy = r_route_chip.y + r_route_chip.h * 0.5f;
    float cright = r_route_chip.x + r_route_chip.w - m.chip_pad_x;
    draw_icon_chevron(d, cright - 4.0f * s, ccy, s * 0.9f, open, route_ro ? p->text3 : p->chevron, bclip);
    cright -= 18.0f * s;
    cright = draw_settings_origin(
        app, d, cright, ccy, app->catalog.settings.speech_fallback_route.origin,
        fari_setting_str_can_reset(&app->catalog.settings.speech_fallback_route), r_route_reset,
        FARI_SETKEY_SPEECH_FALLBACK_ROUTE, bclip);

    const char *fb_id = app->catalog.settings.speech_fallback_route.value;
    const char *fb_name = m.lowercase ? "none" : "None";
    char fb_sub[128] = "";
    if (fb_id[0] != '\0') {
        fb_name = fari_catalog_route_display_name(&app->catalog, fb_id);
        for (size_t i = 0U; i < app->catalog.count; ++i) {
            if (!app->catalog.items[i].is_setup && strcmp(app->catalog.items[i].route, fb_id) == 0) {
                const fari_route_item *it = &app->catalog.items[i];
                if (it->group[0] != '\0' && it->subtitle[0] != '\0') {
                    snprintf(fb_sub, sizeof fb_sub, "%s, %s", it->group, it->subtitle);
                } else if (it->subtitle[0] != '\0') {
                    snprintf(fb_sub, sizeof fb_sub, "%s", it->subtitle);
                } else {
                    snprintf(fb_sub, sizeof fb_sub, "%s", it->group);
                }
                break;
            }
        }
        if (fb_sub[0] == '\0') {
            snprintf(fb_sub, sizeof fb_sub, "%s", fb_id);
        }
    } else {
        snprintf(fb_sub, sizeof fb_sub, "%s",
                 m.lowercase ? "skip straight to kokoro" : "Skip straight to Kokoro");
    }
    float cx = r_route_chip.x + m.chip_pad_x;
    float cw = fmaxf(20.0f, cright - cx);
    push_text_font(app, d, (fari_rect){cx, r_route_chip.y + 4.0f * s, cw, 18.0f * s}, fb_name,
                   app->skin->type.chip_name, route_ro ? p->text3 : p->chip_name, bclip, 0, true);
    push_text_font(app, d, (fari_rect){cx, r_route_chip.y + r_route_chip.h * 0.5f + 1.0f * s, cw, 16.0f * s}, fb_sub,
                   app->skin->type.chip_sub, p->chip_sub, bclip, 0, true);

    /* Finish on Kokoro switch row */
    bool kokoro_ro = fari_setting_origin_readonly(app->catalog.settings.speech_local_fallback.origin);
    draw_settings_switch_row(
        app, d, r_kokoro_row, m.lowercase ? "finish on kokoro" : "Finish on Kokoro",
        "Local and quick to start. Also takes over when the cost limit is reached.", true,
        app->catalog.settings.speech_local_fallback.value, kokoro_ro,
        app->hover_hit.kind == FARI_HIT_SETTINGS_LOCAL_FALLBACK, false,
        app->catalog.settings.speech_local_fallback.origin,
        fari_setting_bool_can_reset(&app->catalog.settings.speech_local_fallback), r_kokoro_reset,
        FARI_SETKEY_SPEECH_LOCAL_FALLBACK, FARI_ANIM_SW_SPEECH_LOCAL_FB, bclip);

    /* 2. Expression group: segmented Clean / Voices / Directed + wrapped hint + origin/reset. */
    float eright = draw_settings_origin(
        app, d, r_expr_group.x + r_expr_group.w, r_expr_group.y + r_expr_group.h * 0.5f,
        app->catalog.settings.speech_expression.origin,
        fari_setting_str_can_reset(&app->catalog.settings.speech_expression), r_expr_reset,
        FARI_SETKEY_SPEECH_EXPRESSION, bclip);
    const char *expr_title = m.lowercase ? "expression" : "Expression";
    float etw = push_text_font(app, d, r_expr_group, expr_title, app->skin->type.group, p->group, bclip, 0, true);
    if (r_expr_group.x + etw + 14.0f * s < eright) {
        push_text_font(app, d,
                       (fari_rect){r_expr_group.x + etw + 8.0f * s, r_expr_group.y,
                                   fmaxf(20.0f, eright - (r_expr_group.x + etw + 8.0f * s)), r_expr_group.h},
                       "what the voices act out", app->skin->type.group_note, p->group_note, bclip, 0, true);
    }

    static const char *const expr_cap[3] = {"Clean", "Voices", "Directed"};
    static const char *const expr_low[3] = {"clean", "voices", "directed"};
    const char *expr_val = (app->catalog.settings.speech_expression.value[0] != '\0')
                               ? app->catalog.settings.speech_expression.value
                               : "directed";
    int expr_idx = (int)fari_cast_expression_index(expr_val);
    bool expr_ro = fari_setting_origin_readonly(app->catalog.settings.speech_expression.origin);
    draw_settings_segmented_n(app, d, r_expr_segs, m.lowercase ? expr_low : expr_cap, 3U, expr_idx, false, expr_ro,
                              FARI_HIT_SETTINGS_EXPRESSION, FARI_ANIM_SEG_SPEECH_EXPR, bclip);
    if (r_expr_hint.h > 0.0f) {
        const char *ehint = fari_cast_expression_hint(&app->catalog, expr_val);
        draw_wrapped_hint(app, d, r_expr_hint, ehint, app->skin->type.group_note, p->text3, bclip);
    }

    /* 3. Cast drill-in row. */
    bool cast_hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_CAST_OPEN);
    if (sheet) {
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        if (cast_hov) {
            bg = brighten_hover(bg, app->theme.dark_theme);
        }
        push_fill(d, r_cast_row, m.row_radius, bg, bclip);
    } else if (cast_hov) {
        push_fill(d, r_cast_row, m.row_radius, p->hover, bclip);
    }
    float cast_pad = sheet ? 12.0f * s : 4.0f * s;
    float cast_chev_w = 22.0f * s;
    fari_rect cast_chev = {r_cast_row.x + r_cast_row.w - cast_pad - cast_chev_w + 6.0f * s, r_cast_row.y, cast_chev_w,
                           r_cast_row.h};
    draw_icon_chevron_right(d, cast_chev, s * 0.85f, cast_hov ? p->accent : p->text3, bclip);
    float cast_tw = fmaxf(20.0f, cast_chev.x - (r_cast_row.x + cast_pad) - 4.0f * s);
    const char *cast_summary = fari_cast_summary_line(&app->catalog);
    if (cast_summary == NULL || cast_summary[0] == '\0') {
        cast_summary = m.lowercase ? "voices for speakers" : "Voices for speakers";
    }
    push_text_font(app, d, (fari_rect){r_cast_row.x + cast_pad, r_cast_row.y + 4.0f * s, cast_tw, 18.0f * s},
                   m.lowercase ? "cast" : "Cast", app->skin->type.row_name, p->row_name, bclip, 0, true);
    push_text_font(app, d,
                   (fari_rect){r_cast_row.x + cast_pad, r_cast_row.y + r_cast_row.h * 0.5f + 1.0f * s, cast_tw,
                               fmaxf(12.0f, r_cast_row.h * 0.5f - 4.0f * s)},
                   cast_summary, app->skin->type.row_sub, p->row_sub, bclip, 0, true);

    /* 4. Sound effects switch row (shown only when a snapshot key carries the sfx capability). */
    if (S.has_sfx_key) {
        const fari_key_record *sfx_key = fari_catalog_find_key_with_capability(&app->catalog, "sfx");
        const char *sfx_tag = NULL;
        settings_tag_tone sfx_tone = TAG_TONE_DEFAULT;
        if (sfx_key != NULL && sfx_key->tier[0] != '\0') {
            if (strcasecmp(sfx_key->tier, "free") == 0) {
                sfx_tag = "free key";
                sfx_tone = TAG_TONE_FREE;
            } else if (strcasecmp(sfx_key->tier, "paid") == 0) {
                sfx_tag = "paid key";
                sfx_tone = TAG_TONE_PAID;
            } else if (strcasecmp(sfx_key->tier, "zdr_enterprise") == 0) {
                sfx_tag = "enterprise";
                sfx_tone = TAG_TONE_PAID;
            } else {
                sfx_tag = sfx_key->tier;
            }
        }
        bool sfx_ro = fari_setting_origin_readonly(app->catalog.settings.speech_sound_effects.origin);
        draw_settings_switch_row_tagged(
            app, d, r_sfx_row, m.lowercase ? "sound effects" : "Sound effects",
            "ElevenLabs, only where the story calls for one", true,
            app->catalog.settings.speech_sound_effects.value, sfx_ro,
            app->hover_hit.kind == FARI_HIT_SETTINGS_SOUND_EFFECTS, false,
            app->catalog.settings.speech_sound_effects.origin,
            fari_setting_bool_can_reset(&app->catalog.settings.speech_sound_effects), r_sfx_reset,
            FARI_SETKEY_SPEECH_SOUND_EFFECTS, sfx_tag, sfx_tone, FARI_ANIM_SW_SPEECH_SFX, bclip);
    }

    /* 5. Rendering group (cloud parallel render window controls). */
    const char *render_title = m.lowercase ? "rendering" : "Rendering";
    const char *render_note = m.lowercase ? "cloud voices only" : "Cloud voices only";
    float rt_w = push_text_font(
        app, d, (fari_rect){r_render_group.x, r_render_group.y, fminf(120.0f * s, r_render_group.w * 0.5f),
                            r_render_group.h},
        render_title, app->skin->type.group, p->group, bclip, 0, true);
    push_text_font(app, d,
                   (fari_rect){r_render_group.x + rt_w + 8.0f * s, r_render_group.y,
                               fmaxf(20.0f, r_render_group.w - rt_w - 8.0f * s), r_render_group.h},
                   render_note, app->skin->type.group_note, p->group_note, bclip, 0, true);

    if (sheet) {
        fari_rect grp = {r_horizon_row.x, r_horizon_row.y, r_horizon_row.w,
                         (r_in_flight_row.y + r_in_flight_row.h) - r_horizon_row.y};
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, grp, m.row_radius, bg, bclip);
        push_fill(d, (fari_rect){grp.x + 12.0f * s, r_in_flight_row.y - 2.0f * s, fmaxf(10.0f, grp.w - 24.0f * s), 1.0f},
                  0.0f, p->divider, bclip);
    }

    double hval = app->catalog.settings.speech_horizon_seconds.value;
    char hbuf[24];
    fari_format_horizon(hval, hbuf, sizeof hbuf);
    draw_settings_stepper_row(
        app, d, r_horizon_row, r_horizon_dec, r_horizon_val, r_horizon_inc, r_horizon_reset,
        m.lowercase ? "render ahead" : "Render ahead", hbuf,
        fari_setting_origin_readonly(app->catalog.settings.speech_horizon_seconds.origin), hval <= 30.5, hval >= 299.5,
        sheet, FARI_HIT_SETTINGS_HORIZON_DEC, FARI_HIT_SETTINGS_HORIZON_INC,
        app->catalog.settings.speech_horizon_seconds.origin,
        fari_setting_double_can_reset(&app->catalog.settings.speech_horizon_seconds),
        FARI_SETKEY_SPEECH_HORIZON_SECONDS, bclip);

    int32_t ifval = app->catalog.settings.speech_max_in_flight.value;
    char ifbuf[16];
    snprintf(ifbuf, sizeof ifbuf, "%d", (int)ifval);
    draw_settings_stepper_row(
        app, d, r_in_flight_row, r_in_flight_dec, r_in_flight_val, r_in_flight_inc, r_in_flight_reset,
        m.lowercase ? "requests at once" : "Requests at once", ifbuf,
        fari_setting_origin_readonly(app->catalog.settings.speech_max_in_flight.origin), ifval <= 1, ifval >= 4, sheet,
        FARI_HIT_SETTINGS_IN_FLIGHT_DEC, FARI_HIT_SETTINGS_IN_FLIGHT_INC,
        app->catalog.settings.speech_max_in_flight.origin,
        fari_setting_int_can_reset(&app->catalog.settings.speech_max_in_flight), FARI_SETKEY_SPEECH_MAX_IN_FLIGHT,
        bclip);

    if (app->settings_err_msg[0] != '\0' && strncmp(app->settings_err_key, "speech.", 7U) == 0) {
        fari_rect eb = {body.x, r_in_flight_row.y + r_in_flight_row.h + 4.0f * s, body.w, 16.0f * s};
        push_text_font(app, d, eb, app->settings_err_msg, app->skin->type.group_note, p->error, bclip, 0, true);
    }

    if (needs_body_scroll) {
        float track_h = body.h - 4.0f * s;
        float thumb_h = fmaxf(18.0f * s, track_h * (body.h / S.content_h));
        float max_s = fmaxf(1.0f, S.content_h - body.h);
        float thumb_y = body.y + 2.0f * s + (scroll / max_s) * (track_h - thumb_h);
        push_fill(d, (fari_rect){body.x + body.w - 3.0f * s, thumb_y, 2.5f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), bclip);
    }

    /* Cloud-filtered fallback route dropdown panel (drawn on top when open) */
    if (app->settings_fallback_open) {
        if ((p->shadow >> 24U) > 0U) {
            push_shadow(d, S.picker_panel, m.menu_radius, 12.0f * s, 4.0f * s, p->shadow, 0U);
        }
        push_fill(d, S.picker_panel, m.menu_radius, menu_solid_fill(p->menu_fill), 0U);
        push_border(d, S.picker_panel, m.menu_radius, 1.0f, p->card_border, 0U);

        uint16_t pclip = push_clip(d, S.picker_list);
        bool needs_scroll = S.picker_content_h > S.picker_list.h + 1.0f;
        float right_inset = needs_scroll ? 8.0f * s : 0.0f;
        size_t total = S.cloud_count + 1U;
        for (size_t ri = 0U; ri < total; ++ri) {
            float ry = S.picker_list.y + (float)ri * S.picker_row_h - app->settings_scroll;
            if (ry + S.picker_row_h < S.picker_list.y || ry > S.picker_list.y + S.picker_list.h) {
                continue;
            }
            bool is_none = (ri == 0U);
            int32_t hit_idx = is_none ? -1 : S.cloud_routes[ri - 1U];
            const fari_route_item *it = is_none ? NULL : &app->catalog.items[hit_idx];
            bool is_sel = is_none ? (fb_id[0] == '\0') : (strcmp(fb_id, it->route) == 0);
            bool is_hov =
                (app->hover_hit.kind == FARI_HIT_SETTINGS_FALLBACK_ITEM && app->hover_hit.item_index == hit_idx);
            fari_rect row = {S.picker_list.x, ry + 1.0f, fmaxf(20.0f, S.picker_list.w - right_inset),
                             fmaxf(14.0f, S.picker_row_h - 2.0f)};
            float tx = row.x + m.row_pad_x;
            draw_settings_select_row(app, d, row, is_sel, is_hov, pclip, &tx);

            float right = row.x + row.w - m.row_pad_x;
            if (!is_none && it->tier[0] != '\0') {
                settings_tag_tone tone = (strcmp(it->tier, "free") == 0) ? TAG_TONE_FREE : TAG_TONE_PAID;
                right = draw_settings_tag_right(app, d, right, row.y + row.h * 0.5f, it->tier, tone, pclip);
            }
            float aw = fmaxf(20.0f, right - tx);
            const char *rname = is_none ? (m.lowercase ? "none" : "None") : it->name;
            const char *rsub = is_none ? (m.lowercase ? "no cloud fallback" : "No cloud fallback")
                                       : (it->subtitle[0] != '\0' ? it->subtitle : it->group);
            push_text_font(app, d, (fari_rect){tx, row.y + 4.0f * s, aw, 18.0f * s}, rname, app->skin->type.row_name,
                           p->row_name, pclip, 0, true);
            push_text_font(app, d, (fari_rect){tx, row.y + row.h * 0.5f + 1.0f * s, aw, 15.0f * s}, rsub,
                           app->skin->type.row_sub, p->row_sub, pclip, 0, true);
        }
        if (needs_scroll) {
            float track_h = S.picker_list.h - 4.0f * s;
            float thumb_h = fmaxf(18.0f * s, track_h * (S.picker_list.h / S.picker_content_h));
            float max_s = fmaxf(1.0f, S.picker_content_h - S.picker_list.h);
            float thumb_y = S.picker_list.y + 2.0f * s + (app->settings_scroll / max_s) * (track_h - thumb_h);
            push_fill(d, (fari_rect){S.picker_list.x + S.picker_list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                      blend_alpha(p->text2, 110U), pclip);
        }
    }
}

static void draw_cast_speaker_row(const player_app *app, draw_ctx *d, fari_rect row, const char *speaker_name,
                                  const char *voice_label, const char *tag_text, settings_tag_tone tag_tone,
                                  bool hovered, bool sheet, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    if (hovered) {
        push_fill(d, row, sheet ? 0.0f : m.row_radius, p->hover, clip);
    }
    float pad_x = sheet ? 12.0f * s : 6.0f * s;
    float chev_w = 20.0f * s;
    float rcy = row.y + row.h * 0.5f;
    fari_rect chev = {row.x + row.w - pad_x - chev_w + 6.0f * s, row.y, chev_w, row.h};
    draw_icon_chevron_right(d, chev, s * 0.85f, hovered ? p->accent : p->text3, clip);
    float right = chev.x - 4.0f * s;
    if (tag_text != NULL && tag_text[0] != '\0') {
        right = draw_settings_tag_right(app, d, right, rcy, tag_text, tag_tone, clip);
    }
    float tx = row.x + pad_x;
    float tw = fmaxf(20.0f, right - tx);
    push_text_font(app, d, (fari_rect){tx, row.y + 4.0f * s, tw, 18.0f * s}, speaker_name, app->skin->type.row_name,
                   p->row_name, clip, 0, true);
    const char *sub = (voice_label != NULL && voice_label[0] != '\0') ? voice_label : "auto";
    push_text_font(app, d,
                   (fari_rect){tx, row.y + row.h * 0.5f + 1.0f * s, tw, fmaxf(12.0f, row.h * 0.5f - 4.0f * s)}, sub,
                   app->skin->type.row_sub, p->row_sub, clip, 0, true);
}

static void draw_settings_cast(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    fari_settings_cast_layout C =
        fari_layout_settings_cast(app->skin, s, body, &app->catalog, app->settings_cast_family);

    /* Family segmented capsule (shown only when more than one family is active). */
    if (C.active_family_count > 1U) {
        const char *fam_labels[FARI_MAX_CAST_FAMILIES];
        for (size_t i = 0U; i < C.active_family_count; ++i) {
            const fari_cast_family *f = &app->catalog.cast.families[C.active_families[i]];
            fam_labels[i] = f->label[0] != '\0' ? f->label : f->id;
        }
        draw_settings_segmented_n(app, d, C.fam_segs, fam_labels, C.active_family_count, (int)C.selected_family_idx,
                                  false, false, FARI_HIT_SETTINGS_CAST_FAMILY, FARI_ANIM_SEG_CAST_FAMILY, 0U);
    }

    const fari_cast_family *fam = (C.selected_catalog_family >= 0)
                                      ? &app->catalog.cast.families[C.selected_catalog_family]
                                      : NULL;
    const char *fam_id = (fam != NULL) ? fam->id : "";

    uint16_t lclip = push_clip(d, C.list);
    bool needs_scroll = C.content_h > C.list.h + 1.0f;
    float max_s = fmaxf(0.0f, C.content_h - C.list.h);
    float scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll));
    float right_inset = needs_scroll ? 8.0f * s : 0.0f;
    float base_x = C.list.x;
    float base_y = C.list.y - scroll;

    if (C.has_last_reading) {
        fari_rect lg = {base_x + C.last_group.x, base_y + C.last_group.y, fmaxf(20.0f, C.last_group.w - right_inset),
                        C.last_group.h};
        push_text_font(app, d, lg, m.lowercase ? "from your last reading" : "From your last reading",
                       app->skin->type.group, p->group, lclip, 0, true);
        if (sheet && C.last_count > 0U) {
            fari_rect lp = {base_x + C.last_panel.x, base_y + C.last_panel.y,
                            fmaxf(20.0f, C.last_panel.w - right_inset), C.last_panel.h};
            uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
            push_fill(d, lp, m.row_radius, bg, lclip);
        }
        for (size_t i = 0U; i < C.last_count; ++i) {
            const fari_cast_speaker *sp = &app->catalog.cast.last_speakers[i];
            fari_rect row = {base_x + C.last_rows[i].x, base_y + C.last_rows[i].y,
                             fmaxf(20.0f, C.last_rows[i].w - right_inset), C.last_rows[i].h};
            if (row.y + row.h < C.list.y || row.y > C.list.y + C.list.h) {
                continue;
            }
            if (sheet && i > 0U) {
                push_fill(d, (fari_rect){row.x + 12.0f * s, row.y, fmaxf(10.0f, row.w - 24.0f * s), 1.0f}, 0.0f,
                          p->divider, lclip);
            }
            const char *vid = fari_cast_speaker_voice_id(&app->catalog, sp, fam_id);
            const char *vlabel = fari_cast_voice_label(fam, vid);
            const char *tag = "this reading";
            settings_tag_tone tone = TAG_TONE_DEFAULT;
            if (sp->is_narrator) {
                tag = "default voice";
                tone = TAG_TONE_DEFAULT;
            } else if (fari_cast_speaker_is_pinned(&app->catalog, sp->name, fam_id)) {
                tag = "pinned";
                tone = TAG_TONE_PAID;
            }
            bool hov =
                (app->hover_hit.kind == FARI_HIT_SETTINGS_CAST_SPEAKER && app->hover_hit.item_index == (int32_t)i);
            draw_cast_speaker_row(app, d, row, sp->name, vlabel, tag, tone, hov, sheet, lclip);
        }
        fari_rect hr = {base_x + C.hint_rect.x, base_y + C.hint_rect.y,
                        fmaxf(20.0f, C.hint_rect.w - right_inset), C.hint_rect.h};
        draw_wrapped_hint(
            app, d, hr,
            "Pin a speaker to give them the same voice in every reading. "
            "The others get a voice per reading, never one another's.",
            app->skin->type.group_note, p->text3, lclip);
    } else {
        fari_rect hr = {base_x + C.hint_rect.x, base_y + C.hint_rect.y,
                        fmaxf(20.0f, C.hint_rect.w - right_inset), C.hint_rect.h};
        draw_wrapped_hint(app, d, hr, "Speakers appear here after a reading with Voices or Directed.",
                          app->skin->type.group_note, p->text3, lclip);
    }

    if (C.pinned_count > 0U) {
        fari_rect pg = {base_x + C.pinned_group.x, base_y + C.pinned_group.y,
                        fmaxf(20.0f, C.pinned_group.w - right_inset), C.pinned_group.h};
        push_text_font(app, d, pg, m.lowercase ? "pinned elsewhere" : "Pinned elsewhere", app->skin->type.group,
                       p->group, lclip, 0, true);
        if (sheet) {
            fari_rect pp = {base_x + C.pinned_panel.x, base_y + C.pinned_panel.y,
                            fmaxf(20.0f, C.pinned_panel.w - right_inset), C.pinned_panel.h};
            uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
            push_fill(d, pp, m.row_radius, bg, lclip);
        }
        for (size_t i = 0U; i < C.pinned_count; ++i) {
            int32_t pi = C.pinned_indices[i];
            const fari_cast_pin *pin = &app->catalog.cast.pins[pi];
            fari_rect row = {base_x + C.pinned_rows[i].x, base_y + C.pinned_rows[i].y,
                             fmaxf(20.0f, C.pinned_rows[i].w - right_inset), C.pinned_rows[i].h};
            if (row.y + row.h < C.list.y || row.y > C.list.y + C.list.h) {
                continue;
            }
            if (sheet && i > 0U) {
                push_fill(d, (fari_rect){row.x + 12.0f * s, row.y, fmaxf(10.0f, row.w - 24.0f * s), 1.0f}, 0.0f,
                          p->divider, lclip);
            }
            const char *vid = fari_cast_pin_find(&app->catalog, pin->speaker, fam_id);
            const char *vlabel = fari_cast_voice_label(fam, vid);
            bool hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_CAST_PINNED_SPEAKER && app->hover_hit.item_index == pi);
            draw_cast_speaker_row(app, d, row, pin->speaker, vlabel, "pinned", TAG_TONE_PAID, hov, sheet, lclip);
        }
    }

    if (needs_scroll) {
        float track_h = C.list.h - 4.0f * s;
        float thumb_h = fmaxf(18.0f * s, track_h * (C.list.h / C.content_h));
        float thumb_y = C.list.y + 2.0f * s + (scroll / fmaxf(1.0f, max_s)) * (track_h - thumb_h);
        push_fill(d, (fari_rect){C.list.x + C.list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), lclip);
    }

    if (app->settings_err_msg[0] != '\0' && strncmp(app->settings_err_key, "cast.", 5U) == 0) {
        fari_rect eb = {body.x, body.y + body.h - 16.0f * s, body.w, 16.0f * s};
        push_text_font(app, d, eb, app->settings_err_msg, app->skin->type.group_note, p->error, 0U, 0, true);
    }
}

static void draw_settings_voice(const player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    bool prompt = (m.header == FARI_HEADER_PROMPT);
    fari_settings_voice_layout VL = fari_layout_settings_voice(
        app->skin, s, body, &app->catalog, app->settings_cast_family, app->settings_cast_speaker);
    const fari_cast_family *fam = (VL.catalog_family >= 0) ? &app->catalog.cast.families[VL.catalog_family] : NULL;

    /* Group header: "Voice", then what is typed, or how to filter; the count stands at the right. */
    const char *vtitle = m.lowercase ? "voice" : "Voice";
    float vtw = push_text_font(app, d, VL.group_hdr, vtitle, app->skin->type.group, p->group, 0U, 0, true);
    if (fam != NULL) {
        char count[48];
        if (fam->filter[0] != '\0') {
            snprintf(count, sizeof count, "%zu of %zu", VL.row_count, VL.voice_count);
        } else {
            snprintf(count, sizeof count, "%zu", VL.voice_count);
        }
        fari_font nf = app->skin->type.group_note;
        float cw = measure_text_logical_w(app, d, count, nf) + 2.0f * s;
        float right = VL.group_hdr.x + VL.group_hdr.w;
        push_text_font(app, d, (fari_rect){right - cw, VL.group_hdr.y, cw, VL.group_hdr.h}, count, nf, p->group_note,
                       0U, 0, true);
        fari_rect fr = {VL.group_hdr.x + vtw + 8.0f * s, VL.group_hdr.y, 0.0f, VL.group_hdr.h};
        fr.w = fmaxf(20.0f, right - cw - 8.0f * s - fr.x);
        if (app->settings_voice_filter[0] == '\0') {
            push_text_font(app, d, fr, m.lowercase ? "type a name, gender or accent" : "Type a name, gender or accent",
                           nf, p->group_note, 0U, 0, true);
        } else {
            float tw = push_text_font(app, d, fr, app->settings_voice_filter, nf, p->text, 0U, 0, true);
            push_fill(d, (fari_rect){fminf(fr.x + tw + 1.5f * s, fr.x + fr.w), fr.y + 3.0f * s, fmaxf(1.0f, 1.2f * s),
                                     fr.h - 6.0f * s},
                      0.0f, p->accent, 0U);
        }
    }

    /* Scrollable voice list */
    if (sheet) {
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, VL.list, m.row_radius, bg, 0U);
    }
    uint16_t lclip = push_clip(d, VL.list);
    bool needs_scroll = VL.content_h > VL.list.h + 1.0f;
    float max_s = fmaxf(0.0f, VL.content_h - VL.list.h);
    float scroll = fari_settings_voice_clamp_scroll(&VL, app->settings_scroll);
    float right_inset = needs_scroll ? 8.0f * s : 0.0f;
    if (VL.row_count == 0U) {
        push_text_font(app, d, (fari_rect){VL.list.x, VL.list.y, VL.list.w, fminf(VL.row_h, VL.list.h)},
                       m.lowercase ? "no voice matches" : "No voice matches", app->skin->type.row_sub, p->row_sub, lclip,
                       1, true);
    }

    for (size_t ri = (size_t)(scroll / VL.row_h); ri < VL.row_count; ++ri) {
        float ry = VL.list.y + (float)ri * VL.row_h - scroll;
        if (ry > VL.list.y + VL.list.h) {
            break;
        }
        if (sheet && ri > 0U) {
            push_fill(d, (fari_rect){VL.list.x + 12.0f * s, ry, fmaxf(10.0f, VL.list.w - 24.0f * s), 1.0f}, 0.0f,
                      p->divider, lclip);
        }
        int32_t vi = fari_settings_voice_at_row(&VL, ri);
        bool is_auto = (vi < 0);
        bool is_narr = (!is_auto && vi == VL.narrator_voice_idx);
        bool is_pinned = (!is_auto && vi == VL.pinned_voice_idx);
        bool is_sel = is_auto ? (VL.pinned_voice_idx < 0) : is_pinned;
        bool is_cursor = (vi == app->settings_voice_cursor);
        bool is_hov_row = (!is_narr &&
                           ((app->hover_hit.kind == FARI_HIT_SETTINGS_VOICE_PICK && app->hover_hit.item_index == vi) ||
                            (app->hover_hit.kind == FARI_HIT_SETTINGS_VOICE_PREVIEW &&
                             app->hover_hit.item_index == vi)));
        bool is_hov_prev = (!is_narr && !is_auto && app->hover_hit.kind == FARI_HIT_SETTINGS_VOICE_PREVIEW &&
                            app->hover_hit.item_index == vi);

        fari_rect row = {VL.list.x, ry + 1.0f, fmaxf(20.0f, VL.list.w - right_inset), fmaxf(14.0f, VL.row_h - 2.0f)};
        float tx = row.x + m.row_pad_x;
        draw_settings_select_row(app, d, row, is_sel, is_hov_row || (!is_sel && is_cursor && !is_narr), lclip, &tx);

        float rcy = row.y + row.h * 0.5f;
        float right = row.x + row.w - m.row_pad_x;

        if (is_narr) {
            right = draw_settings_tag_right(app, d, right, rcy, "narrator", TAG_TONE_DEFAULT, lclip);
        } else if (is_pinned) {
            right = draw_settings_tag_right(app, d, right, rcy, "pinned", TAG_TONE_PAID, lclip);
        }

        /* Show preview affordance on hovered or selected/focused voice row (not auto, not narrator). */
        if (!is_auto && !is_narr && (is_hov_row || is_sel || is_cursor)) {
            fari_rect prev_r = fari_settings_voice_preview_rect(&VL, app->skin, s, (size_t)vi, scroll);
            if (prev_r.w > 0.0f) {
                if (is_hov_prev) {
                    push_fill(d, prev_r, fminf(m.btn_radius, 5.0f * s), p->hover, lclip);
                }
                const char *plbl = m.lowercase ? "preview" : "Preview";
                uint32_t pcol = is_hov_prev ? p->text : p->accent;
                float ptw = measure_text_logical_w(app, d, plbl, app->skin->type.tag);
                float txt_right = prev_r.x + prev_r.w - 4.0f * s;
                float txt_x = fmaxf(prev_r.x + 12.0f * s, txt_right - ptw);
                fari_rect icon_r = {txt_x - 11.0f * s, prev_r.y, 10.0f * s, prev_r.h};
                draw_icon_play(d, icon_r, s * 0.62f, pcol, lclip);
                push_text_font(app, d, (fari_rect){txt_x, prev_r.y, fmaxf(12.0f, txt_right - txt_x), prev_r.h}, plbl,
                               app->skin->type.tag, pcol, lclip, 0, true);
                if (prev_r.x - 6.0f * s < right) {
                    right = prev_r.x - 6.0f * s;
                }
            }
        }

        const char *name = is_auto ? "auto" : (fam->voices[vi].label[0] != '\0' ? fam->voices[vi].label : fam->voices[vi].id);
        char desc[160] = "chosen per reading";
        if (!is_auto) {
            fari_cast_voice_detail(&fam->voices[vi], desc, sizeof desc);
        }
        uint32_t ncol = is_narr ? blend_alpha(p->text3, 130U) : p->row_name;
        uint32_t scol = is_narr ? blend_alpha(p->text3, 115U) : p->row_sub;
        float aw = fmaxf(20.0f, right - tx);

        if (prompt) {
            /* Single-line Console row: "Aoede  breezy" */
            float nw = push_text_font(app, d, (fari_rect){tx, row.y, aw, row.h}, name, app->skin->type.row_name, ncol,
                                      lclip, 0, true);
            if (desc[0] != '\0' && tx + nw + 10.0f * s < right) {
                push_text_font(app, d,
                               (fari_rect){tx + nw + 8.0f * s, row.y, fmaxf(12.0f, right - (tx + nw + 8.0f * s)), row.h},
                               desc, app->skin->type.row_sub, scol, lclip, 0, true);
            }
        } else {
            float name_y = row.y + 3.0f * s;
            float name_h = 18.0f * s;
            float nw = push_text_font(app, d, (fari_rect){tx, name_y, aw, name_h}, name, app->skin->type.row_name, ncol,
                                      lclip, 0, true);
            if ((fari_select_style)m.select == FARI_SELECT_TALLY && is_sel) {
                float dx = tx + nw + 7.0f * s;
                if (dx + 7.0f * s < right) {
                    fari_rect dot = {dx, name_y + (name_h - 6.0f * s) * 0.5f, 6.0f * s, 6.0f * s};
                    push_shadow(d, dot, -1.0f, 5.0f * s, 0.0f, p->sel_mark, lclip);
                    push_fill(d, dot, -1.0f, p->sel_mark, lclip);
                }
            }
            if (desc[0] != '\0') {
                float sub_y = row.y + row.h * 0.5f;
                push_text_font(app, d, (fari_rect){tx, sub_y, aw, fmaxf(12.0f, row.y + row.h - sub_y - 2.0f * s)},
                               desc, app->skin->type.row_sub, scol, lclip, 0, true);
            }
        }
    }

    if (needs_scroll) {
        float track_h = VL.list.h - 4.0f * s;
        float thumb_h = fmaxf(18.0f * s, track_h * (VL.list.h / VL.content_h));
        float thumb_y = VL.list.y + 2.0f * s + (scroll / fmaxf(1.0f, max_s)) * (track_h - thumb_h);
        push_fill(d, (fari_rect){VL.list.x + VL.list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), lclip);
    }

    /* Preview hint once (or inline error if preview/write failed). */
    if (app->settings_err_msg[0] != '\0' && strncmp(app->settings_err_key, "cast.", 5U) == 0) {
        draw_wrapped_hint(app, d, VL.hint_rect, app->settings_err_msg, app->skin->type.group_note, p->error, 0U);
    } else {
        const char *phint = m.lowercase ? "a preview plays one short line, one request on cloud voices"
                                        : "A preview plays one short line, one request on cloud voices";
        draw_wrapped_hint(app, d, VL.hint_rect, phint, app->skin->type.group_note, p->text3, 0U);
    }

    /* Keyboard shortcut footer on skins with kbd_hints (Console). */
    if (VL.kbd_hint.w > 40.0f) {
        push_fill(d, (fari_rect){VL.kbd_hint.x, VL.kbd_divider_y, VL.kbd_hint.w, 1.0f}, 0.0f, p->divider, 0U);
        static const char *const keys[4] = {"enter", "space", "del", "esc"};
        static const char *const acts[4] = {" pin", " preview", " unpin", " back"};
        float kx = VL.kbd_hint.x;
        float max_x = VL.kbd_hint.x + VL.kbd_hint.w;
        for (int i = 0; i < 4 && kx < max_x - 20.0f * s; ++i) {
            float kw = push_text_font(app, d, (fari_rect){kx, VL.kbd_hint.y, max_x - kx, VL.kbd_hint.h}, keys[i],
                                      app->skin->type.kbd, p->text, 0U, 0, true);
            kx += kw;
            if (kx < max_x - 10.0f * s) {
                float aw = push_text_font(app, d, (fari_rect){kx, VL.kbd_hint.y, max_x - kx, VL.kbd_hint.h}, acts[i],
                                          app->skin->type.kbd, p->text3, 0U, 0, true);
                kx += aw + 12.0f * s;
            }
        }
    }
}

static void draw_settings_privacy(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    fari_settings_privacy_layout V = fari_layout_settings_privacy(app->skin, s, body, &app->catalog);

    if (sheet) {
        fari_rect grp = {V.zdr_row.x, V.zdr_row.y, V.zdr_row.w, (V.cost_row.y + V.cost_row.h) - V.zdr_row.y};
        uint32_t bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
        push_fill(d, grp, m.row_radius, bg, 0U);
        push_fill(d, (fari_rect){grp.x + 12.0f * s, V.training_row.y - 3.0f * s, fmaxf(10.0f, grp.w - 24.0f * s), 1.0f},
                  0.0f, p->divider, 0U);
        push_fill(d, (fari_rect){grp.x + 12.0f * s, V.cost_row.y - 5.0f * s, fmaxf(10.0f, grp.w - 24.0f * s), 1.0f},
                  0.0f, p->divider, 0U);
    }

    bool zdr_ro = fari_setting_origin_readonly(app->catalog.settings.routing_zdr.origin);
    draw_settings_switch_row(
        app, d, V.zdr_row, m.lowercase ? "zero-retention endpoints only" : "Zero-retention endpoints only",
        m.lowercase ? "blocks direct google, openai, and elevenlabs"
                    : "Blocks direct Google, OpenAI, and ElevenLabs",
        true, app->catalog.settings.routing_zdr.value, zdr_ro, app->hover_hit.kind == FARI_HIT_SETTINGS_ZDR, sheet,
        app->catalog.settings.routing_zdr.origin, fari_setting_bool_can_reset(&app->catalog.settings.routing_zdr),
        V.zdr_reset, FARI_SETKEY_ROUTING_ZDR, FARI_ANIM_SW_PRIVACY_ZDR, 0U);

    bool tr_ro = fari_setting_origin_readonly(app->catalog.settings.routing_training.origin);
    draw_settings_switch_row(
        app, d, V.training_row,
        m.lowercase ? "allow providers to train on text" : "Allow providers to train on text", NULL, false,
        app->catalog.settings.routing_training.value, tr_ro, app->hover_hit.kind == FARI_HIT_SETTINGS_TRAINING, sheet,
        app->catalog.settings.routing_training.origin,
        fari_setting_bool_can_reset(&app->catalog.settings.routing_training), V.training_reset,
        FARI_SETKEY_ROUTING_TRAINING, FARI_ANIM_SW_PRIVACY_TRAINING, 0U);

    /* Max cost per reading stepper */
    char cbuf[24];
    snprintf(cbuf, sizeof cbuf, "$%.2f", app->catalog.settings.routing_max_cost_usd.value);
    draw_settings_stepper_row(
        app, d, V.cost_row, V.cost_dec, V.cost_val, V.cost_inc, V.cost_reset,
        m.lowercase ? "max cost per reading" : "Max cost per reading", cbuf,
        fari_setting_origin_readonly(app->catalog.settings.routing_max_cost_usd.origin),
        app->catalog.settings.routing_max_cost_usd.value <= 0.001, false, sheet, FARI_HIT_SETTINGS_COST_DEC,
        FARI_HIT_SETTINGS_COST_INC, app->catalog.settings.routing_max_cost_usd.origin,
        fari_setting_double_can_reset(&app->catalog.settings.routing_max_cost_usd), FARI_SETKEY_ROUTING_MAX_COST, 0U);

    if (app->settings_err_msg[0] != '\0' && strncmp(app->settings_err_key, "routing.", 8U) == 0) {
        fari_rect eb = {body.x, V.cost_row.y + V.cost_row.h + 2.0f * s, body.w, 16.0f * s};
        push_text_font(app, d, eb, app->settings_err_msg, app->skin->type.group_note, p->error, 0U, 0, true);
    }

    /* Keys section: clickable provider rows with safe provenance, tier badge, and chevron. */
    const char *keys_title = m.lowercase ? "keys" : "Keys";
    const char *keys_note =
        m.lowercase ? "select to manage, secrets never shown" : "Select to manage, secrets never shown";
    float kt_w = push_text_font(app, d, (fari_rect){V.keys_group.x, V.keys_group.y, 70.0f * s, V.keys_group.h},
                                keys_title, app->skin->type.group, p->group, 0U, 0, true);
    push_text_font(app, d,
                   (fari_rect){V.keys_group.x + kt_w + 8.0f * s, V.keys_group.y,
                               fmaxf(20.0f, V.keys_group.w - kt_w - 8.0f * s), V.keys_group.h},
                   keys_note, app->skin->type.group_note, p->group_note, 0U, 0, true);

    float kpad_x = sheet ? 10.0f * s : 4.0f * s;
    float host_x = V.keys_list.x + kpad_x;
    if (V.keys_count == 0U) {
        push_text_font(app, d, (fari_rect){host_x, V.keys_list.y, fmaxf(40.0f, V.keys_list.w - 2.0f * kpad_x), 20.0f * s},
                       m.lowercase ? "no api keys configured" : "No API keys configured",
                       app->skin->type.group_note, p->text3, 0U, 0, true);
    } else {
        if (sheet) {
            uint32_t kbg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;
            push_fill(d, V.keys_list, m.row_radius, kbg, 0U);
        }

        uint16_t kclip = push_clip(d, V.keys_list);
        bool needs_scroll = V.keys_content_h > V.keys_list.h + 1.0f;
        float base_rh = sheet ? 40.0f * s : 38.0f * s;
        float right_inset = needs_scroll ? 8.0f * s : 0.0f;
        float max_scroll = fmaxf(0.0f, V.keys_content_h - V.keys_list.h);
        float scroll = fmaxf(0.0f, fminf(max_scroll, app->settings_scroll));

        for (size_t i = 0U; i < V.keys_count; ++i) {
            const fari_key_record *k = &app->catalog.keys[i];
            float ry = V.keys_list.y + V.keys_row_y[i] - scroll;
            float rh = V.keys_row_h[i];
            if (ry + rh < V.keys_list.y || ry > V.keys_list.y + V.keys_list.h) {
                continue;
            }
            fari_rect row = {V.keys_list.x, ry, fmaxf(20.0f, V.keys_list.w - right_inset), rh};
            bool is_hov = (app->hover_hit.kind == FARI_HIT_SETTINGS_KEY_ROW &&
                           app->hover_hit.item_index == (int32_t)i);
            if (is_hov) {
                push_fill(d, row, sheet ? 0.0f : m.row_radius, p->hover, kclip);
            }
            if (sheet && i > 0U) {
                push_fill(d, (fari_rect){V.keys_list.x + 10.0f * s, ry, fmaxf(10.0f, V.keys_list.w - 20.0f * s), 1.0f},
                          0.0f, p->divider, kclip);
            }

            float line1_h = 18.0f * s;
            float rcy = ry + 3.0f * s + line1_h * 0.5f;
            float right = row.x + row.w - 4.0f * s;
            fari_rect chev_box = {right - V.chevron_w, ry + 1.0f * s, V.chevron_w, base_rh - 2.0f * s};
            draw_icon_chevron_right(d, chev_box, s * 0.85f, is_hov ? p->accent : p->text3, kclip);
            right = chev_box.x - 4.0f * s;

            if (k->configured && fari_key_tier_applicable(k) && k->tier[0] != '\0' &&
                strcmp(k->tier, "unknown") != 0) {
                const char *tier_lbl =
                    (strcasecmp(k->tier, "zdr_enterprise") == 0) ? "zdr" : k->tier;
                settings_tag_tone tier_tone = TAG_TONE_DEFAULT;
                if (strcasecmp(tier_lbl, "free") == 0) {
                    tier_tone = TAG_TONE_FREE;
                } else if (strcasecmp(tier_lbl, "paid") == 0 || strcasecmp(tier_lbl, "zdr") == 0) {
                    tier_tone = TAG_TONE_PAID;
                }
                right = draw_settings_tag_right(app, d, right, rcy, tier_lbl, tier_tone, kclip);
            }
            if (k->configured && fari_key_may_train(k)) {
                right = draw_settings_tag_right(app, d, right, rcy, "may train", TAG_TONE_WARN, kclip);
            }

            const char *pname = fari_key_provider_display_name(k);
            float avail_w = fmaxf(20.0f, right - host_x);
            push_text_font(app, d, (fari_rect){host_x, ry + 3.0f * s, avail_w, line1_h}, pname,
                           app->skin->type.row_name, k->configured ? p->row_name : p->text3, kclip, 0, true);

            char prov_sub[192] = "";
            fari_key_format_provenance(k, m.lowercase, prov_sub, sizeof prov_sub);
            push_text_font(app, d,
                           (fari_rect){host_x, ry + 22.0f * s, fmaxf(20.0f, chev_box.x - 4.0f * s - host_x),
                                       15.0f * s},
                           prov_sub, app->skin->type.row_sub, k->configured ? p->row_sub : p->text3, kclip, 0, true);

            char knote[224] = "";
            if (k->warning[0] != '\0') {
                snprintf(knote, sizeof knote, "%s", k->warning);
            } else {
                fari_key_format_note(k, m.lowercase, knote, sizeof knote);
            }
            if (knote[0] != '\0') {
                push_text_font(app, d,
                               (fari_rect){host_x, ry + base_rh - 2.0f * s,
                                           fmaxf(20.0f, row.x + row.w - kpad_x - host_x), 14.0f * s},
                               knote, app->skin->type.group_note,
                               (k->warning[0] != '\0') ? p->warning : p->text3, kclip, 0, true);
            }
        }
        if (needs_scroll) {
            float track_h = V.keys_list.h - 4.0f * s;
            float thumb_h = fmaxf(18.0f * s, track_h * (V.keys_list.h / V.keys_content_h));
            float thumb_y = V.keys_list.y + 2.0f * s + (scroll / fmaxf(1.0f, max_scroll)) * (track_h - thumb_h);
            push_fill(d, (fari_rect){V.keys_list.x + V.keys_list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                      blend_alpha(p->text2, 110U), kclip);
        }
    }

    if (V.kbd_hint.w > 40.0f) {
        const char *kh = m.lowercase ? "ctrl 1-5 tab  esc back" : "Ctrl 1 to 5 switch tabs";
        push_text_font(app, d, V.kbd_hint, kh, app->skin->type.kbd, p->text3, 0U, 0, true);
    }
}

static void draw_settings_key_detail(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    int32_t ki = resolve_settings_key_idx(app);
    if (ki < 0) {
        push_text_font(app, d, body, "Provider not found", app->skin->type.row_sub, p->text3, 0U, 1, true);
        return;
    }
    const fari_key_record *k = &app->catalog.keys[ki];
    bool show_rbw = key_detail_show_rbw(app);
    size_t store_count = key_detail_active_store_count(app);
    fari_settings_key_layout K = fari_layout_settings_key(app->skin, s, body, k, show_rbw, store_count);
    uint32_t card_bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;

    /* Status summary card */
    push_fill(d, K.status_card, m.row_radius, card_bg, 0U);
    if (!sheet) {
        push_border(d, K.status_card, m.row_radius, 1.0f, p->divider, 0U);
    }
    float pad_x = sheet ? 12.0f * s : 8.0f * s;
    float sright = K.status_card.x + K.status_card.w - pad_x;
    float scy = K.status_card.y + 17.0f * s;
    if (K.configured && fari_key_tier_applicable(k) && k->tier[0] != '\0' && strcmp(k->tier, "unknown") != 0) {
        const char *tl = (strcasecmp(k->tier, "zdr_enterprise") == 0) ? "zdr" : k->tier;
        settings_tag_tone tt = (strcasecmp(tl, "free") == 0) ? TAG_TONE_FREE
                               : ((strcasecmp(tl, "paid") == 0 || strcasecmp(tl, "zdr") == 0) ? TAG_TONE_PAID
                                                                                              : TAG_TONE_DEFAULT);
        sright = draw_settings_tag_right(app, d, sright, scy, tl, tt, 0U);
    }
    char prov_buf[192] = "";
    fari_key_format_provenance(k, m.lowercase, prov_buf, sizeof prov_buf);
    push_text_font(app, d,
                   (fari_rect){K.status_card.x + pad_x, K.status_card.y + 4.0f * s,
                               fmaxf(20.0f, sright - (K.status_card.x + pad_x)), 26.0f * s},
                   prov_buf, app->skin->type.row_name, K.configured ? p->text : p->text3, 0U, 0, true);
    if (K.has_warning) {
        char wbuf[224] = "";
        if (k->warning[0] != '\0') {
            snprintf(wbuf, sizeof wbuf, "%s", k->warning);
        } else {
            fari_key_format_note(k, m.lowercase, wbuf, sizeof wbuf);
        }
        push_text_font(app, d,
                       (fari_rect){K.status_card.x + pad_x, K.status_card.y + 29.0f * s,
                                   fmaxf(20.0f, K.status_card.w - 2.0f * pad_x), 18.0f * s},
                       wbuf, app->skin->type.group_note, p->warning, 0U, 0, true);
    }

    /* Row 1: Paste key into Keyring button */
    bool busy = (app->key_action.pid > 0);
    draw_skin_button(app, d, K.btn_paste, m.btn_radius,
                     m.lowercase ? "paste key into keyring" : "Paste key into Keyring", NULL,
                     app->skin->type.button_pri, !busy,
                     !busy && app->hover_hit.kind == FARI_HIT_SETTINGS_KEY_PASTE, busy, 0U);

    /* Row 2: Compact inline Tier segmented control (hidden for providers without Free/Paid key tiers) */
    if (K.show_tier) {
        push_text_font(app, d, K.tier_group, m.lowercase ? "tier" : "Tier", app->skin->type.group, p->group, 0U, 0,
                       true);
        static const char *const tier_cap[2] = {"Free", "Paid"};
        static const char *const tier_low[2] = {"free", "paid"};
        int tier_idx = -1;
        if (strcasecmp(k->tier, "free") == 0) {
            tier_idx = 0;
        } else if (strcasecmp(k->tier, "paid") == 0) {
            tier_idx = 1;
        }
        draw_settings_segmented_n(app, d, K.tier_segs, m.lowercase ? tier_low : tier_cap, 2U, tier_idx, false,
                                  !K.configured || busy, FARI_HIT_SETTINGS_KEY_TIER, FARI_ANIM_SEG_KEY_TIER, 0U);
    }

    /* Row 3: Secret store picker (pass and optional Bitwarden/rbw) */
    push_text_font(app, d, K.store_group, m.lowercase ? "secret store" : "Secret store", app->skin->type.group,
                   p->group, 0U, 0, true);
    if (K.show_rbw_tab) {
        static const char *const st_cap[2] = {"pass", "Bitwarden"};
        static const char *const st_low[2] = {"pass", "bitwarden"};
        draw_settings_segmented_n(app, d, K.store_tabs, m.lowercase ? st_low : st_cap, 2U,
                                  app->settings_key_store_tab == FARI_KEY_STORE_RBW ? 1 : 0, false, false,
                                  FARI_HIT_SETTINGS_KEY_STORE_TAB, FARI_ANIM_SEG_KEY_STORE, 0U);
    }

    if (K.store_list.h >= 18.0f * s) {
    push_fill(d, K.store_list, m.row_radius, card_bg, 0U);
    if (!sheet) {
        push_border(d, K.store_list, m.row_radius, 1.0f, p->divider, 0U);
    }
    const key_browse_fetch *kb = &app->key_browse[app->settings_key_store_tab == FARI_KEY_STORE_RBW ? 1 : 0];
    uint16_t sclip = push_clip(d, K.store_list);
    fari_rect msg_rect = {K.store_list.x + pad_x, K.store_list.y + 8.0f * s,
                          fmaxf(20.0f, K.store_list.w - 2.0f * pad_x), 24.0f * s};
    if (kb->state == FARI_KEY_BROWSE_LOADING) {
        push_text_font(app, d, msg_rect, "Loading entries...", app->skin->type.row_sub, p->text3, sclip, 0, true);
    } else if (kb->state == FARI_KEY_BROWSE_LOCKED) {
        push_text_font(app, d, msg_rect, "Bitwarden locked (run rbw unlock)", app->skin->type.row_sub, p->warning,
                       sclip, 0, true);
    } else if (kb->state == FARI_KEY_BROWSE_ABSENT) {
        push_text_font(app, d, msg_rect,
                       app->settings_key_store_tab == FARI_KEY_STORE_RBW ? "Bitwarden (rbw) is not installed"
                                                                         : "No password store found",
                       app->skin->type.row_sub, p->text3, sclip, 0, true);
    } else if (kb->state == FARI_KEY_BROWSE_ERROR) {
        push_text_font(app, d, msg_rect, kb->err_buf[0] != '\0' ? kb->err_buf : "Could not list store entries",
                       app->skin->type.row_sub, p->error, sclip, 0, true);
    } else if (store_count == 0U) {
        push_text_font(app, d, msg_rect,
                       app->settings_key_store_tab == FARI_KEY_STORE_RBW ? "No Bitwarden entries found"
                                                                         : "No pass entries found",
                       app->skin->type.row_sub, p->text3, sclip, 0, true);
    } else {
        bool needs_scroll = K.store_content_h > K.store_list.h + 1.0f;
        float right_inset = needs_scroll ? 8.0f * s : 0.0f;
        float max_s = fmaxf(0.0f, K.store_content_h - K.store_list.h);
        float scroll = fmaxf(0.0f, fminf(max_s, app->settings_key_store_scroll));
        const char *scheme = (app->settings_key_store_tab == FARI_KEY_STORE_RBW) ? "rbw:" : "pass:";
        size_t scheme_len = strlen(scheme);
        for (size_t i = 0U; i < store_count; ++i) {
            float ry = K.store_list.y + (float)i * K.store_row_h - scroll;
            if (ry + K.store_row_h < K.store_list.y || ry > K.store_list.y + K.store_list.h) {
                continue;
            }
            if (sheet && i > 0U) {
                push_fill(d, (fari_rect){K.store_list.x + 10.0f * s, ry, fmaxf(10.0f, K.store_list.w - 20.0f * s), 1.0f},
                          0.0f, p->divider, sclip);
            }
            fari_rect row = {K.store_list.x, ry + 1.0f, fmaxf(20.0f, K.store_list.w - right_inset),
                             fmaxf(14.0f, K.store_row_h - 2.0f)};
            bool is_sel = (strncmp(k->source, scheme, scheme_len) == 0 &&
                           strcmp(k->source + scheme_len, kb->entries[i].id) == 0);
            bool is_hov = (!busy && app->hover_hit.kind == FARI_HIT_SETTINGS_KEY_STORE_ENTRY &&
                           app->hover_hit.item_index == (int32_t)i);
            float tx = row.x + m.row_pad_x;
            draw_settings_select_row(app, d, row, is_sel, is_hov, sclip, &tx);
            push_text_font(app, d, (fari_rect){tx, row.y, fmaxf(20.0f, row.x + row.w - tx - 8.0f * s), row.h},
                           kb->entries[i].label, app->skin->type.row_sub, is_sel ? p->text : p->row_name, sclip, 0,
                           true);
        }
        if (needs_scroll) {
            float track_h = K.store_list.h - 4.0f * s;
            float thumb_h = fmaxf(18.0f * s, track_h * (K.store_list.h / K.store_content_h));
            float thumb_y = K.store_list.y + 2.0f * s + (scroll / fmaxf(1.0f, max_s)) * (track_h - thumb_h);
            push_fill(d, (fari_rect){K.store_list.x + K.store_list.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                      blend_alpha(p->text2, 110U), sclip);
        }
    }
    }

    /* Row 4: Unbind / Delete button */
    if (K.can_unbind) {
        bool del_kr = (strcmp(k->source_kind, "keyring") == 0);
        const char *ub_lbl = del_kr ? (m.lowercase ? "delete and unbind" : "Delete and unbind")
                                    : (m.lowercase ? "unbind" : "Unbind");
        draw_skin_button(app, d, K.btn_unbind, m.btn_radius, ub_lbl, NULL, app->skin->type.button, false,
                         !busy && app->hover_hit.kind == FARI_HIT_SETTINGS_KEY_UNBIND, busy, 0U);
    }

    if (app->key_status_msg[0] != '\0') {
        uint32_t scol = app->key_status_is_error ? p->error : p->free_text;
        push_text_font(app, d, K.status_msg, app->key_status_msg, app->skin->type.group_note, scol, 0U, 0, true);
    }
}

static void draw_storage_bar_segment(draw_ctx *d, float x, float y, float w, float h, float bar_r, bool round_left,
                                     bool round_right, uint32_t col, uint16_t clip) {
    if (w <= 0.0f || h <= 0.0f) {
        return;
    }
    if (!round_left && !round_right) {
        push_fill(d, (fari_rect){x, y, w, h}, 0.0f, col, clip);
        return;
    }
    float r = fminf(bar_r, fminf(w, h) * 0.5f);
    push_fill(d, (fari_rect){x, y, w, h}, r, col, clip);
    if (!round_left && w > r) {
        push_fill(d, (fari_rect){x, y, fminf(r, w), h}, 0.0f, col, clip);
    }
    if (!round_right && w > r) {
        push_fill(d, (fari_rect){x + w - fminf(r, w), y, fminf(r, w), h}, 0.0f, col, clip);
    }
}

static void draw_settings_small_btn(const player_app *app, draw_ctx *d, fari_rect r, const char *label, bool armed,
                                   bool disabled, bool hovered, bool focused, uint16_t clip) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    float rad = fminf(m.btn_radius, 7.0f * s);
    uint32_t fill = p->btn_fill;
    uint32_t brd = p->btn_border;
    uint32_t fg = p->btn_text;

    if (armed) {
        if (app->theme.dark_theme) {
            fill = blend_alpha(p->error, 68U);
            brd = blend_alpha(p->error, 185U);
            fg = pack_ui_rgba(0xFFU, 0xC4U, 0xBCU, 0xFFU);
        } else {
            fill = blend_alpha(p->error, 28U);
            brd = p->error;
            fg = p->error;
        }
    } else if (disabled) {
        fill = dim_rgba(p->btn_fill, 115U);
        brd = dim_rgba(p->btn_border, 115U);
        fg = dim_rgba(p->text3, 165U);
    } else if (hovered || focused) {
        fill = brighten_hover(p->btn_fill, app->theme.dark_theme);
        if (focused) {
            brd = p->accent;
        }
    }

    push_fill(d, r, rad, fill, clip);
    if ((brd >> 24U) > 0U) {
        push_border(d, r, rad, 1.0f, brd, clip);
    }
    push_text_font(app, d, r, label, app->skin->type.tag, fg, clip, 1, true);
}

static void draw_settings_storage(player_app *app, draw_ctx *d, fari_rect body) {
    const fari_palette *p = &app->pal;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    bool sheet = (m.header == FARI_HEADER_SHEET || app->skin->metrics.player == FARI_PLAYER_GLASS);
    bool ios_sw = ((fari_switch_style)m.toggle == FARI_SWITCH_IOS);
    bool studio = (m.select == FARI_SELECT_TALLY);
    uint64_t now = mono_ms();
    fari_clear_target armed = fari_clear_arm_is_armed(&app->storage_clear_arm, app->storage_clear_arm.armed, now)
                                  ? app->storage_clear_arm.armed
                                  : FARI_CLEAR_NONE;

    fari_settings_storage_layout ST = fari_layout_settings_storage(app->skin, s, body, &app->catalog, armed);
    bool needs_scroll = (ST.content_h > body.h + 1.0f);
    float scroll = 0.0f;
    if (needs_scroll) {
        float max_s = fmaxf(0.0f, ST.content_h - body.h);
        scroll = fmaxf(0.0f, fminf(max_s, app->settings_scroll));
    }
    uint16_t bclip = needs_scroll ? push_clip(d, body) : 0U;
    float dy = -scroll;

    fari_rect r_keep_card = shift_rect_y(ST.keep_card, dy);
    fari_rect r_keep_group = shift_rect_y(ST.keep_group, dy);
    fari_rect r_keep_reset = shift_rect_y(ST.keep_reset, dy);
    fari_rect r_keep_segs[3];
    for (int i = 0; i < 3; ++i) {
        r_keep_segs[i] = shift_rect_y(ST.keep_segs[i], dy);
    }
    fari_rect r_keep_hint = shift_rect_y(ST.keep_hint, dy);
    fari_rect r_logs_row = shift_rect_y(ST.logs_row, dy);
    fari_rect r_logs_reset = shift_rect_y(ST.logs_reset, dy);
    fari_rect r_space_group = shift_rect_y(ST.space_group, dy);
    fari_rect r_space_card = shift_rect_y(ST.space_card, dy);
    fari_rect r_bar_track = shift_rect_y(ST.bar_track, dy);
    fari_rect r_row_lib = shift_rect_y(ST.row_lib, dy);
    fari_rect r_row_audio = shift_rect_y(ST.row_audio, dy);
    fari_rect r_row_prep = shift_rect_y(ST.row_prep, dy);
    fari_rect r_btn_audio = shift_rect_y(ST.btn_clear_audio, dy);
    fari_rect r_btn_prep = shift_rect_y(ST.btn_clear_prep, dy);
    fari_rect r_space_err = shift_rect_y(ST.space_error, dy);
    fari_rect r_prune_row = shift_rect_y(ST.prune_row, dy);
    fari_rect r_prune_dec = shift_rect_y(ST.prune_dec, dy);
    fari_rect r_prune_val = shift_rect_y(ST.prune_val, dy);
    fari_rect r_prune_inc = shift_rect_y(ST.prune_inc, dy);
    fari_rect r_prune_reset = shift_rect_y(ST.prune_reset, dy);
    fari_rect r_kbd_hint = shift_rect_y(ST.kbd_hint, dy);

    uint32_t card_bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->chip_fill;

    /* 1. After a reading: segmented Keep nothing / Keep text / Keep everything + hint. */
    if (sheet && r_keep_card.h > 0.0f) {
        push_fill(d, r_keep_card, m.row_radius, card_bg, bclip);
    }
    float kright = draw_settings_origin(
        app, d, r_keep_group.x + r_keep_group.w, r_keep_group.y + r_keep_group.h * 0.5f,
        app->catalog.settings.library_keep.origin, fari_setting_str_can_reset(&app->catalog.settings.library_keep),
        r_keep_reset, FARI_SETKEY_LIBRARY_KEEP, bclip);
    const char *keep_title = m.lowercase ? "after a reading" : "After a reading";
    fari_font keep_hdr_font = sheet ? app->skin->type.chip_name : app->skin->type.group;
    uint32_t keep_hdr_col = sheet ? p->text : p->group;
    float ktw = push_text_font(app, d, r_keep_group, keep_title, keep_hdr_font, keep_hdr_col, bclip, 0, true);
    if (!sheet && r_keep_group.x + ktw + 14.0f * s < kright) {
        push_text_font(app, d,
                       (fari_rect){r_keep_group.x + ktw + 8.0f * s, r_keep_group.y,
                                   fmaxf(20.0f, kright - (r_keep_group.x + ktw + 8.0f * s)), r_keep_group.h},
                       "what stays in your library", app->skin->type.group_note, p->group_note, bclip, 0, true);
    }

    static const char *const keep_cap[3] = {"Keep nothing", "Keep text", "Keep everything"};
    static const char *const keep_low[3] = {"keep nothing", "keep text", "keep everything"};
    const char *keep_val =
        (app->catalog.settings.library_keep.value[0] != '\0') ? app->catalog.settings.library_keep.value : "everything";
    int keep_idx = (int)fari_keep_level_index(keep_val);
    bool keep_ro = fari_setting_origin_readonly(app->catalog.settings.library_keep.origin);
    draw_settings_segmented_n(app, d, r_keep_segs, m.lowercase ? keep_low : keep_cap, 3U, keep_idx, false, keep_ro,
                              FARI_HIT_SETTINGS_KEEP, FARI_ANIM_SEG_STORAGE_KEEP, bclip);
    draw_wrapped_hint(app, d, r_keep_hint, fari_keep_level_hint(keep_idx), app->skin->type.group_note, p->text3, bclip);

    /* 2. Cost and timing log toggle row. */
    bool logs_ro = fari_setting_origin_readonly(app->catalog.settings.logs_keep.origin);
    draw_settings_switch_row(
        app, d, r_logs_row, m.lowercase ? "cost and timing log" : "Cost and timing log",
        m.lowercase ? "never holds your text" : "Never holds your text", true, app->catalog.settings.logs_keep.value,
        logs_ro, app->hover_hit.kind == FARI_HIT_SETTINGS_LOGS_KEEP, false, app->catalog.settings.logs_keep.origin,
        fari_setting_bool_can_reset(&app->catalog.settings.logs_keep), r_logs_reset, FARI_SETKEY_LOGS_KEEP,
        FARI_ANIM_SW_STORAGE_LOGS, bclip);

    /* 3. Space section: header + stacked bar + 3 rows. */
    const char *space_title = m.lowercase ? "space" : "Space";
    char space_note[96] = "";
    if (!app->storage.has_data && app->storage.state == STORAGE_LOADING) {
        snprintf(space_note, sizeof space_note, "%s", m.lowercase ? "loading..." : "Loading...");
    } else if (!app->storage.has_data && app->storage.state == STORAGE_ERROR) {
        snprintf(space_note, sizeof space_note, "%s", m.lowercase ? "unavailable" : "Unavailable");
    } else if (app->storage.has_data && app->storage.info.total_bytes == 0ULL) {
        snprintf(space_note, sizeof space_note, "%s", m.lowercase ? "nothing stored yet" : "Nothing stored yet");
    } else if (app->storage.has_data) {
        char total_buf[32];
        fari_format_bytes(app->storage.info.total_bytes, total_buf, sizeof total_buf);
        snprintf(space_note, sizeof space_note, "%s on this computer", total_buf);
    } else {
        snprintf(space_note, sizeof space_note, "%s", m.lowercase ? "nothing stored yet" : "Nothing stored yet");
    }

    float stw = push_text_font(app, d, (fari_rect){r_space_group.x, r_space_group.y, 70.0f * s, r_space_group.h},
                               space_title, app->skin->type.group, p->group, bclip, 0, true);
    push_text_font(app, d,
                   (fari_rect){r_space_group.x + stw + 8.0f * s, r_space_group.y,
                               fmaxf(20.0f, r_space_group.w - stw - 8.0f * s), r_space_group.h},
                   space_note, app->skin->type.group_note, p->group_note, bclip, 0, true);

    if (sheet && r_space_card.h > 0.0f) {
        push_fill(d, r_space_card, m.row_radius, card_bg, bclip);
    }

    float bar_r = sheet ? (r_bar_track.h * 0.5f)
                        : (m.header == FARI_HEADER_PROMPT ? 1.0f * s : (studio ? 2.0f * s : 4.0f * s));
    push_fill(d, r_bar_track, bar_r, p->track, bclip);
    if (studio && !app->theme.dark_theme) {
        push_border(d, r_bar_track, bar_r, 1.0f, p->divider, bclip);
    }

    if (app->storage.has_data && app->storage.info.total_bytes > 0ULL) {
        float shares[3] = {0.0f, 0.0f, 0.0f};
        fari_storage_bar_shares(app->storage.info.library_bytes, app->storage.info.audio_cache_bytes,
                                app->storage.info.prep_cache_bytes, r_bar_track.w, 3.0f * s, shares);
        uint32_t cols[3] = {p->storage_lib, p->storage_audio, p->storage_prep};
        int first_nz = -1;
        int last_nz = -1;
        for (int i = 0; i < 3; ++i) {
            if (shares[i] > 0.0f) {
                if (first_nz < 0) {
                    first_nz = i;
                }
                last_nz = i;
            }
        }
        float sx = r_bar_track.x;
        for (int i = 0; i < 3; ++i) {
            if (shares[i] > 0.0f) {
                draw_storage_bar_segment(d, sx, r_bar_track.y, shares[i], r_bar_track.h, bar_r, i == first_nz,
                                         i == last_nz, cols[i], bclip);
                sx += shares[i];
            }
        }
    }

    fari_rect rows[3] = {r_row_lib, r_row_audio, r_row_prep};
    uint32_t dot_cols[3] = {p->storage_lib, p->storage_audio, p->storage_prep};
    float row_pad_x = sheet ? 12.0f * s : 2.0f * s;
    float dot_sz = sheet ? 8.5f * s : 8.0f * s;
    float dot_r = studio ? 2.0f * s : (m.header == FARI_HEADER_PROMPT ? 1.0f * s : -1.0f);

    if (!sheet) {
        push_fill(d, (fari_rect){r_row_lib.x, r_row_lib.y, r_row_lib.w, 1.0f}, 0.0f, p->divider, bclip);
    }

    if (!app->storage.has_data && app->storage.state == STORAGE_LOADING) {
        uint32_t skel = blend_alpha(p->text3, 55U);
        for (int i = 0; i < 3; ++i) {
            if (sheet && i > 0) {
                push_fill(d, (fari_rect){rows[i].x + 12.0f * s, rows[i].y, fmaxf(10.0f, rows[i].w - 24.0f * s), 1.0f},
                          0.0f, p->divider, bclip);
            } else if (!sheet) {
                push_fill(d, (fari_rect){rows[i].x, rows[i].y + rows[i].h, rows[i].w, 1.0f}, 0.0f, p->divider, bclip);
            }
            float cy = rows[i].y + rows[i].h * 0.5f;
            push_fill(d, (fari_rect){rows[i].x + row_pad_x, cy - dot_sz * 0.5f, dot_sz, dot_sz}, dot_r, skel, bclip);
            push_fill(d, (fari_rect){rows[i].x + row_pad_x + dot_sz + 9.0f * s, cy - 5.0f * s, 96.0f * s, 10.0f * s},
                      4.0f * s, skel, bclip);
            push_fill(d, (fari_rect){rows[i].x + rows[i].w - row_pad_x - 110.0f * s, cy - 5.0f * s, 46.0f * s, 10.0f * s},
                      4.0f * s, skel, bclip);
        }
    } else {
        static const char *const names_cap[3] = {"Library", "Voice cache", "Prep cache"};
        static const char *const names_low[3] = {"library", "voice cache", "prep cache"};
        const char *const *names = m.lowercase ? names_low : names_cap;

        char meta_buf[3][48];
        char size_buf[3][32];
        if (app->storage.has_data) {
            unsigned long long nread = (unsigned long long)app->storage.info.library_readings;
            snprintf(meta_buf[0], sizeof meta_buf[0], "%llu %s", nread, (nread == 1ULL) ? "reading" : "readings");
            char acap[32];
            char pcap[32];
            fari_format_bytes(app->storage.info.audio_cache_max_bytes, acap, sizeof acap);
            fari_format_bytes(app->storage.info.prep_cache_max_bytes, pcap, sizeof pcap);
            snprintf(meta_buf[1], sizeof meta_buf[1], "of %s", acap);
            snprintf(meta_buf[2], sizeof meta_buf[2], "of %s", pcap);

            fari_format_bytes(app->storage.info.library_bytes, size_buf[0], sizeof size_buf[0]);
            fari_format_bytes(app->storage.info.audio_cache_bytes, size_buf[1], sizeof size_buf[1]);
            fari_format_bytes(app->storage.info.prep_cache_bytes, size_buf[2], sizeof size_buf[2]);
        } else {
            snprintf(meta_buf[0], sizeof meta_buf[0], "-");
            snprintf(meta_buf[1], sizeof meta_buf[1], "-");
            snprintf(meta_buf[2], sizeof meta_buf[2], "-");
            snprintf(size_buf[0], sizeof size_buf[0], "-");
            snprintf(size_buf[1], sizeof size_buf[1], "-");
            snprintf(size_buf[2], sizeof size_buf[2], "-");
        }

        float norm_btn_w = sheet ? 56.0f * s : 52.0f * s;
        float size_w = 60.0f * s;
        float meta_w = 82.0f * s;

        for (int i = 0; i < 3; ++i) {
            if (sheet && i > 0) {
                push_fill(d, (fari_rect){rows[i].x + 12.0f * s, rows[i].y, fmaxf(10.0f, rows[i].w - 24.0f * s), 1.0f},
                          0.0f, p->divider, bclip);
            } else if (!sheet) {
                push_fill(d, (fari_rect){rows[i].x, rows[i].y + rows[i].h, rows[i].w, 1.0f}, 0.0f, p->divider, bclip);
            }
            float cy = rows[i].y + rows[i].h * 0.5f;
            float dx = rows[i].x + row_pad_x;
            push_fill(d, (fari_rect){dx, cy - dot_sz * 0.5f, dot_sz, dot_sz}, dot_r, dot_cols[i], bclip);

            float btn_left = rows[i].x + rows[i].w - row_pad_x - norm_btn_w;
            if (i == 1) {
                btn_left = r_btn_audio.x;
            } else if (i == 2) {
                btn_left = r_btn_prep.x;
            }

            float size_right = btn_left - 8.0f * s;
            float size_x = size_right - size_w;
            float meta_right = size_x - 6.0f * s;
            float meta_x = meta_right - meta_w;
            float name_x = dx + dot_sz + 9.0f * s;
            float name_w = fmaxf(40.0f, meta_x - name_x - 4.0f * s);

            push_text_font(app, d, (fari_rect){name_x, rows[i].y, name_w, rows[i].h}, names[i],
                           app->skin->type.chip_name, p->text, bclip, 0, true);
            push_text_font(app, d, (fari_rect){meta_x, rows[i].y, meta_w, rows[i].h}, meta_buf[i],
                           app->skin->type.group_note, p->text3, bclip, 0, true);
            push_text_font(app, d, (fari_rect){size_x, rows[i].y, size_w, rows[i].h}, size_buf[i],
                           app->skin->type.chip_name, p->text, bclip, 2, true);

            if (i == 1 || i == 2) {
                fari_clear_target t = (i == 1) ? FARI_CLEAR_AUDIO : FARI_CLEAR_PREP;
                fari_rect br = (i == 1) ? r_btn_audio : r_btn_prep;
                bool is_armed = (armed == t);
                uint64_t bval =
                    app->storage.has_data
                        ? ((i == 1) ? app->storage.info.audio_cache_bytes : app->storage.info.prep_cache_bytes)
                        : 0ULL;
                bool dis = (!app->storage.has_data || bval == 0ULL || app->cache_clear.pid > 0);
                bool hov = (!dis && app->hover_hit.kind ==
                                        ((i == 1) ? FARI_HIT_SETTINGS_CLEAR_AUDIO : FARI_HIT_SETTINGS_CLEAR_PREP));
                bool foc = (!dis && app->storage_kbd_target == t);
                char blbl[48];
                if (is_armed) {
                    snprintf(blbl, sizeof blbl, m.lowercase ? "clear %s?" : "Clear %s?", size_buf[i]);
                } else {
                    snprintf(blbl, sizeof blbl, "%s", m.lowercase ? "clear" : "Clear");
                }
                draw_settings_small_btn(app, d, br, blbl, is_armed, dis, hov, foc, bclip);
            }
        }
    }

    const char *err_line = NULL;
    if (app->storage.state == STORAGE_ERROR && app->storage.err_buf[0] != '\0') {
        err_line = app->storage.err_buf;
    } else if (app->settings_err_msg[0] != '\0' &&
               (strncmp(app->settings_err_key, "library.", 8U) == 0 ||
                strncmp(app->settings_err_key, "logs.", 5U) == 0)) {
        err_line = app->settings_err_msg;
    }
    if (err_line != NULL) {
        push_text_font(app, d, r_space_err, err_line, app->skin->type.group_note, p->error, bclip, 0, true);
    }

    /* 4. Drop old audio: toggle + day stepper (1 to 365, visible & disabled when off). */
    bool prune_on = (app->catalog.settings.library_prune_audio_days.value > 0);
    bool prune_ro = fari_setting_origin_readonly(app->catalog.settings.library_prune_audio_days.origin);
    bool prune_hov = (!prune_ro && app->hover_hit.kind == FARI_HIT_SETTINGS_PRUNE_TOGGLE);
    if (sheet) {
        uint32_t bg = prune_hov ? brighten_hover(card_bg, app->theme.dark_theme) : card_bg;
        push_fill(d, r_prune_row, m.row_radius, bg, bclip);
    } else if (prune_hov) {
        push_fill(d, r_prune_row, m.row_radius, p->hover, bclip);
    }

    float p_pad_x = sheet ? 12.0f * s : 4.0f * s;
    float p_cy = r_prune_row.y + r_prune_row.h * 0.5f;
    float lbl_x = r_prune_row.x + p_pad_x;
    float lbl_right = r_prune_dec.x - 6.0f * s;

    if (ios_sw) {
        float sw_x = r_prune_row.x + r_prune_row.w - p_pad_x - 46.0f * s;
        draw_switch(app, d, sw_x, p_cy, prune_on, prune_ro, FARI_ANIM_SW_STORAGE_PRUNE, bclip);
        if (r_prune_reset.w > 0.0f) {
            lbl_right = fminf(lbl_right, r_prune_reset.x - 4.0f * s);
            (void)draw_settings_origin(
                app, d, r_prune_reset.x + r_prune_reset.w, p_cy, app->catalog.settings.library_prune_audio_days.origin,
                fari_setting_int_can_reset(&app->catalog.settings.library_prune_audio_days), r_prune_reset,
                FARI_SETKEY_LIBRARY_PRUNE_AUDIO_DAYS, bclip);
        }
    } else {
        float sw_w = ((fari_switch_style)m.toggle == FARI_SWITCH_BOX) ? 10.0f * s : 24.0f * s;
        float sw_cy = r_prune_row.y + 13.0f * s;
        draw_switch(app, d, lbl_x, sw_cy, prune_on, prune_ro, FARI_ANIM_SW_STORAGE_PRUNE, bclip);
        lbl_x += sw_w + 10.0f * s;
        if (r_prune_reset.w > 0.0f) {
            (void)draw_settings_origin(
                app, d, r_prune_reset.x + r_prune_reset.w, p_cy, app->catalog.settings.library_prune_audio_days.origin,
                fari_setting_int_can_reset(&app->catalog.settings.library_prune_audio_days), r_prune_reset,
                FARI_SETKEY_LIBRARY_PRUNE_AUDIO_DAYS, bclip);
        }
    }

    float title_h = 18.0f * s;
    float ty = r_prune_row.y + 4.0f * s;
    push_text_font(app, d, (fari_rect){lbl_x, ty, fmaxf(20.0f, lbl_right - lbl_x), title_h},
                   m.lowercase ? "drop old audio" : "Drop old audio", app->skin->type.chip_name,
                   prune_ro ? p->text3 : p->text, bclip, 0, true);
    push_text_font(app, d,
                   (fari_rect){lbl_x, ty + title_h + 1.0f * s, fmaxf(20.0f, lbl_right - lbl_x),
                               fmaxf(12.0f, r_prune_row.y + r_prune_row.h - (ty + title_h + 1.0f * s))},
                   m.lowercase ? "default library only. text stays." : "Default library only. Text stays.",
                   app->skin->type.group_note, p->text3, bclip, 0, true);

    /* Day stepper */
    int32_t shown_days = storage_prune_stepper_days(app);
    bool step_dis = (prune_ro || !prune_on);
    bool at_min = (shown_days <= (int32_t)FARI_PRUNE_DAYS_MIN);
    bool at_max = (shown_days >= (int32_t)FARI_PRUNE_DAYS_MAX);
    float srad = sheet ? -1.0f : fminf(m.btn_radius, 5.0f * s);
    float vrad = fminf(m.btn_radius, 6.0f * s);
    bool dec_hov = (!step_dis && !at_min && app->hover_hit.kind == FARI_HIT_SETTINGS_PRUNE_DEC);
    bool inc_hov = (!step_dis && !at_max && app->hover_hit.kind == FARI_HIT_SETTINGS_PRUNE_INC);

    uint32_t dec_fill = step_dis ? dim_rgba(p->btn_fill, 120U)
                                 : (dec_hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill);
    uint32_t inc_fill = step_dis ? dim_rgba(p->btn_fill, 120U)
                                 : (inc_hov ? brighten_hover(p->btn_fill, app->theme.dark_theme) : p->btn_fill);
    uint32_t st_brd = step_dis ? dim_rgba(p->btn_border, 120U) : p->btn_border;
    uint32_t base_val_bg = ((p->field_fill >> 24U) > 0U) ? p->field_fill : p->btn_fill;
    uint32_t base_val_brd = ((p->field_border >> 24U) > 0U) ? p->field_border : p->btn_border;
    uint32_t val_bg = step_dis ? dim_rgba(base_val_bg, 120U) : base_val_bg;
    uint32_t val_brd = step_dis ? dim_rgba(base_val_brd, 120U) : base_val_brd;

    push_fill(d, r_prune_dec, srad, dec_fill, bclip);
    if ((st_brd >> 24U) > 0U) {
        push_border(d, r_prune_dec, srad, 1.0f, st_brd, bclip);
    }
    push_text_font(app, d, r_prune_dec, "-", app->skin->type.chip_name, (step_dis || at_min) ? p->text3 : p->btn_text,
                   bclip, 1, true);

    if (sheet || (val_bg >> 24U) > 0U) {
        push_fill(d, r_prune_val, vrad, val_bg, bclip);
    }
    if (!sheet && (val_brd >> 24U) > 0U) {
        push_border(d, r_prune_val, vrad, 1.0f, val_brd, bclip);
    }
    char days_buf[24];
    snprintf(days_buf, sizeof days_buf, "%d %s", (int)shown_days, (shown_days == 1) ? "day" : "days");
    push_text_font(app, d, r_prune_val, days_buf, app->skin->type.chip_name, step_dis ? p->text3 : p->text, bclip, 1,
                   true);

    push_fill(d, r_prune_inc, srad, inc_fill, bclip);
    if ((st_brd >> 24U) > 0U) {
        push_border(d, r_prune_inc, srad, 1.0f, st_brd, bclip);
    }
    push_text_font(app, d, r_prune_inc, "+", app->skin->type.chip_name, (step_dis || at_max) ? p->text3 : p->btn_text,
                   bclip, 1, true);

    if (r_kbd_hint.w > 40.0f) {
        const char *kh = m.lowercase ? "ctrl 1-5 tab  esc back" : "Ctrl 1 to 5 switch tabs";
        push_text_font(app, d, r_kbd_hint, kh, app->skin->type.kbd, p->text3, bclip, 0, true);
    }

    if (needs_scroll) {
        float max_s = fmaxf(1.0f, ST.content_h - body.h);
        float track_h = body.h - 4.0f * s;
        float thumb_h = fmaxf(18.0f * s, track_h * (body.h / ST.content_h));
        float thumb_y = body.y + 2.0f * s + (scroll / max_s) * (track_h - thumb_h);
        push_fill(d, (fari_rect){body.x + body.w - 4.0f * s, thumb_y, 3.0f * s, thumb_h}, -1.0f,
                  blend_alpha(p->text2, 110U), bclip);
    }
}

static void text_reader_text(const player_app *app, char *out, size_t cap) {
    const text_reader_row *r = &app->text_reader;
    if (r->info.known) {
        fari_text_reader_line(&r->info, out, cap);
    } else {
        snprintf(out, cap, "%s", r->failed ? "Could not find out what reads captures" : "Checking what reads captures");
    }
}

static void draw_settings_output(player_app *app, draw_ctx *d, fari_rect tab) {
    float s = app->ui_scale;
    const fari_setting_str *then = &app->catalog.settings.region_then;
    fari_capture_choice_layout C = fari_layout_capture_choice(app->skin, s, tab, &app->catalog);
    bool low = app->skin->metrics.lowercase;
    (void)draw_settings_origin(app, d, C.group.x + C.group.w, C.group.y + C.group.h * 0.5f, then->origin,
                               fari_setting_str_can_reset(then), C.reset, FARI_SETKEY_REGION_THEN, 0U);
    push_text_font(app, d, C.group, low ? "after a capture" : "After a capture", app->skin->type.title, app->pal.text,
                   0U, 0, true);
    static const char *const then_cap[2] = {"Put the text in the box", "Read it at once"};
    static const char *const then_low[2] = {"put the text in the box", "read it at once"};
    draw_settings_segmented_n(app, d, C.segs, low ? then_low : then_cap, 2U, strcmp(then->value, "read") == 0 ? 1 : 0,
                              false, fari_setting_origin_readonly(then->origin), FARI_HIT_SETTINGS_CAPTURE_THEN,
                              FARI_ANIM_SEG_CAPTURE_THEN, 0U);
    const fari_setting_str *next = &app->catalog.settings.region_next;
    (void)draw_settings_origin(app, d, C.next_title.x + C.next_title.w, C.next_title.y + C.next_title.h * 0.5f,
                               next->origin, fari_setting_str_can_reset(next), C.next_reset, FARI_SETKEY_REGION_NEXT,
                               0U);
    push_text_font(app, d, C.next_title, low ? "next capture" : "Next capture", app->skin->type.row_name,
                   C.next_applies ? app->pal.text : app->pal.text3, 0U, 0, true);
    static const char *const next_cap[2] = {"Add to the text", "Replace it"};
    static const char *const next_low[2] = {"add to the text", "replace it"};
    draw_settings_segmented_n(app, d, C.next_segs, low ? next_low : next_cap, 2U,
                              strcmp(next->value, "replace") == 0 ? 1 : 0, false,
                              !C.next_applies || fari_setting_origin_readonly(next->origin),
                              FARI_HIT_SETTINGS_CAPTURE_NEXT, FARI_ANIM_SEG_CAPTURE_NEXT, 0U);
    char reader[192];
    text_reader_text(app, reader, sizeof reader);
    push_text_font(app, d, C.reader_title, low ? "text reading" : "Text reading", app->skin->type.title,
                   app->pal.text, 0U, 0, true);
    float reader_w = app->text_reader.info.settings ? C.reader_note.w : C.group.w;
    push_text_font(app, d, (fari_rect){C.reader_note.x, C.reader_note.y, reader_w, C.reader_note.h}, reader,
                   app->skin->type.row_sub, app->pal.text2, 0U, 0, true);
    if (app->text_reader.info.settings) {
        draw_settings_small_btn(app, d, C.reader_btn, low ? "change" : "Change", false, false,
                                app->hover_hit.kind == FARI_HIT_SETTINGS_TEXT_READER, false, 0U);
    }
    fari_rect body = C.outputs;
    const sink_list *list = &app->picker_audio.list;
    const char *saved = app->state_store.preferred_sink;
    fari_sink_layout layout = fari_layout_sinks(body, s, list->count + 1U, app->settings_scroll);
    app->settings_scroll = layout.scroll;
    const fari_palette *p = &app->pal;
    bool missing = *saved != '\0';
    uint16_t clip = push_clip(d, layout.list);
    for (size_t i = 0; i <= list->count; ++i) {
        bool selected = i == 0U ? *saved == '\0' : strcmp(saved, list->items[i - 1U].id) == 0;
        missing &= !selected;
        fari_rect row = {layout.list.x, layout.list.y + layout.row_h * (float)i - layout.scroll,
                         layout.list.w - 6.0f * s, layout.row_h - 2.0f * s};
        if (row.y + row.h <= layout.list.y || row.y >= layout.list.y + layout.list.h) {
            continue;
        }
        bool hover = app->hover_hit.kind == FARI_HIT_SETTINGS_OUTPUT && app->hover_hit.item_index == (int32_t)i;
        float tx = row.x;
        draw_settings_select_row(app, d, row, selected, hover, clip, &tx);
        const char *label = i == 0U ? "System default" : list->items[i - 1U].label;
        push_text_font(app, d, (fari_rect){tx, row.y, row.x + row.w - tx - 8.0f * s, row.h}, label,
                       app->skin->type.row_name, p->row_name, clip, 0, true);
    }
    ush_rect thumb;
    ush_rect view = {layout.list.x, layout.list.y, layout.list.w, layout.list.h};
    if (ush_overlay_scrollbar_handle_rect(view, layout.scroll, layout.max_scroll, layout.list.h, &thumb)) {
        push_fill(d, (fari_rect){thumb.x, thumb.y, thumb.width, thumb.height}, -1.0f,
                  blend_alpha(p->text2, 110U), clip);
    }
    const char *hint = missing ? "Output offline. Using system default."
                               : "Use system default while the device is away.";
    if (list->count == 0U) {
        hint = "No PipeWire outputs detected.";
    }
    if (app->picker_audio.save_failed) {
        hint = "Could not save the output preference.";
    }
    push_text_font(app, d, (fari_rect){body.x, body.y, body.w, 24.0f * s}, "Playback output",
                   app->skin->type.title, p->text, 0U, 0, true);
    push_text_font(app, d, (fari_rect){body.x, body.y + 24.0f * s, body.w, 20.0f * s}, hint,
                   app->skin->type.row_sub, p->text2, 0U, 0, true);
}

static void draw_settings_ui(player_app *app, draw_ctx *d, float w, float h) {
    bool in_drill = (app->settings_sub != FARI_SETTINGS_SUB_NONE);
    fari_settings_header_layout H = fari_layout_settings_header(app->skin, app->ui_scale, w, h, app->settings_tab,
                                                                app->has_prev_mode, in_drill);
    const char *drill_title = NULL;
    const char *drill_sub = NULL;
    const char *prompt_prefix = NULL;
    char voice_sub_buf[64] = "";
    char entry_sub_buf[160] = "";
    if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
        int32_t ei = fari_prep_entry_find(&app->catalog, app->settings_entry_id);
        drill_title = (ei >= 0) ? app->catalog.prep_entries[ei].label : app->settings_entry_id;
        if (ei >= 0 && app->catalog.prep_entries[ei].note[0] != '\0') {
            const char *pv = (app->catalog.prep_entries[ei].provider[0] != '\0')
                                 ? app->catalog.prep_entries[ei].provider
                                 : app->catalog.prep_entries[ei].backend;
            snprintf(entry_sub_buf, sizeof entry_sub_buf, "%s, %s", pv, app->catalog.prep_entries[ei].note);
            drill_sub = entry_sub_buf;
        } else {
            drill_sub = "Prep model";
        }
        prompt_prefix = " ~ prep / ";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_ADD) {
        drill_title = app->skin->metrics.lowercase ? "add a model" : "Add a model";
        drill_sub = "Custom prep entry";
        prompt_prefix = " ~ prep / ";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_CAST) {
        drill_title = app->skin->metrics.lowercase ? "cast" : "Cast";
        drill_sub = "Voices for speakers";
        prompt_prefix = " ~ speech / ";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_VOICE) {
        drill_title = app->settings_cast_speaker;
        const fari_cast_family *fam = fari_cast_active_family(&app->catalog, app->settings_cast_family);
        if (fam != NULL) {
            snprintf(voice_sub_buf, sizeof voice_sub_buf, "%s voices", fam->label[0] != '\0' ? fam->label : fam->id);
            drill_sub = voice_sub_buf;
        } else {
            drill_sub = "Voice";
        }
        prompt_prefix = editing_default_voice(app) ? " ~ speech / " : " ~ speech / cast / ";
    } else if (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
        int32_t ki = resolve_settings_key_idx(app);
        if (ki >= 0) {
            drill_title = fari_key_provider_display_name(&app->catalog.keys[ki]);
            drill_sub = (app->catalog.keys[ki].host[0] != '\0') ? app->catalog.keys[ki].host : "API key";
        } else {
            drill_title = app->settings_key_provider;
            drill_sub = "API key";
        }
        prompt_prefix = " ~ privacy / keys / ";
    }
    draw_settings_header(app, d, &H, drill_title, drill_sub, prompt_prefix);

    if (app->settings_tab == FARI_SETTINGS_TAB_APPEARANCE) {
        draw_settings_appearance(app, d, w, h);
    } else if (app->settings_tab == FARI_SETTINGS_TAB_PREP) {
        if (app->settings_sub == FARI_SETTINGS_SUB_ENTRY) {
            draw_settings_entry_detail(app, d, H.body);
        } else if (app->settings_sub == FARI_SETTINGS_SUB_ADD) {
            draw_settings_add_model(app, d, H.body);
        } else {
            draw_settings_prep(app, d, H.body);
        }
    } else if (app->settings_tab == FARI_SETTINGS_TAB_SPEECH) {
        if (app->settings_sub == FARI_SETTINGS_SUB_CAST) {
            draw_settings_cast(app, d, H.body);
        } else if (app->settings_sub == FARI_SETTINGS_SUB_VOICE) {
            draw_settings_voice(app, d, H.body);
        } else {
            draw_settings_speech(app, d, H.body);
        }
    } else if (app->settings_tab == FARI_SETTINGS_TAB_PRIVACY) {
        if (app->settings_sub == FARI_SETTINGS_SUB_KEY_DETAIL) {
            draw_settings_key_detail(app, d, H.body);
        } else {
            draw_settings_privacy(app, d, H.body);
        }
    } else if (app->settings_tab == FARI_SETTINGS_TAB_STORAGE) {
        draw_settings_storage(app, d, H.body);
    } else if (app->settings_tab == FARI_SETTINGS_TAB_OUTPUT) {
        draw_settings_output(app, d, H.body);
    }
}

/* --- Cached out-of-process font list --- */

static bool parse_font_cache_text(const char *buf, size_t len, cached_font_list *out) {
    static const char header[] = "FARI_FONTS_V1\n";
    size_t hlen = sizeof header - 1U;
    if (buf == NULL || len <= hlen || memcmp(buf, header, hlen) != 0) {
        return false;
    }
    out->count = 0U;
    out->loaded = false;
    bool has_sans = false;
    const char *p = buf + hlen;
    const char *end = buf + len;
    while (p < end && out->count < (size_t)UMBER_MAX_FACES) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        size_t llen = (nl != NULL) ? (size_t)(nl - p) : (size_t)(end - p);
        if (llen > 0U && llen < 600U) {
            char line[600];
            memcpy(line, p, llen);
            line[llen] = '\0';
            int fam = 0;
            int wt = 400;
            int grp = 0;
            long idx = 0L;
            int path_off = 0;
            if (sscanf(line, "%d\t%d\t%d\t%ld\t%n", &fam, &wt, &grp, &idx, &path_off) == 4 && path_off > 0) {
                const char *fpath = line + path_off;
                size_t flen = strlen(fpath);
                if (flen > 0U && flen < sizeof out->paths[0] && access(fpath, R_OK) == 0) {
                    size_t slot = out->count;
                    memcpy(out->paths[slot], fpath, flen + 1U);
                    out->faces[slot] = (umber_face){
                        .path = out->paths[slot],
                        .index = idx,
                        .weight = wt,
                        .family = fam,
                        .group = grp,
                    };
                    if (fam == (int)USH_FONT_FAMILY_SANS) {
                        has_sans = true;
                    }
                    out->count += 1U;
                } else {
                    /* A cached font file disappeared; force fresh discovery. */
                    out->count = 0U;
                    return false;
                }
            }
        }
        if (nl == NULL) {
            break;
        }
        p = nl + 1;
    }
    if (out->count == 0U || !has_sans) {
        out->count = 0U;
        return false;
    }
    out->loaded = true;
    return true;
}

static bool load_font_cache_file(const char *path, cached_font_list *out) {
    if (path == NULL || path[0] == '\0') {
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st = {0};
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > 256L * 1024L) {
        close(fd);
        return false;
    }
    size_t sz = (size_t)st.st_size;
    void *mapped = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        return false;
    }
    bool ok = parse_font_cache_text((const char *)mapped, sz, out);
    munmap(mapped, sz);
    return ok;
}

static size_t format_font_set_text(const ush_font_set *fset, char *buf, size_t cap) {
    size_t pos = 0U;
    int n = snprintf(buf, cap, "FARI_FONTS_V1\n");
    if (n <= 0 || (size_t)n >= cap) {
        return 0U;
    }
    pos = (size_t)n;
    for (size_t i = 0U; i < fset->count && i < (size_t)UMBER_MAX_FACES; ++i) {
        const umber_face *f = &fset->faces[i];
        if (f->path == NULL || f->path[0] == '\0') {
            continue;
        }
        n = snprintf(buf + pos, cap - pos, "%d\t%d\t%d\t%ld\t%s\n", f->family, f->weight, f->group, f->index, f->path);
        if (n <= 0 || pos + (size_t)n >= cap) {
            break;
        }
        pos += (size_t)n;
    }
    return pos;
}

static void save_font_cache_atomic(const char *cache_path, const char *data, size_t len) {
    if (cache_path == NULL || cache_path[0] == '\0' || data == NULL || len == 0U) {
        return;
    }
    char dir[512];
    if (!resolve_cache_path(dir, sizeof dir, "") || !mkdir_p_mode(dir, 0700)) {
        return;
    }
    char tmp_path[560];
    int tn = snprintf(tmp_path, sizeof tmp_path, "%s.%d.tmp", cache_path, (int)getpid());
    if (tn <= 0 || (size_t)tn >= sizeof tmp_path) {
        return;
    }
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        return;
    }
    bool ok = write_all_fd(fd, data, len);
    close(fd);
    if (ok) {
        (void)rename(tmp_path, cache_path);
    } else {
        unlink(tmp_path);
    }
}

/* Runs Fontconfig discovery in a short-lived child so libfontconfig's heap never bloats the resident process. */
static bool discover_fonts_out_of_process(const char *cache_path, cached_font_list *out) {
    int pfd[2] = {-1, -1};
    if (pipe2(pfd, O_CLOEXEC) != 0) {
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return false;
    }
    if (pid == 0) {
        close(pfd[0]);
        ush_font_discover_config fcfg = {
            .sans_family = "sans-serif",
            .mono_family = "monospace",
            .group = 0,
        };
        ush_font_set fset = {0};
        if (ush_fonts_discover(&fcfg, &fset) == USH_OK && fset.count > 0U) {
            char *buf = malloc(65536U);
            if (buf != NULL) {
                size_t len = format_font_set_text(&fset, buf, 65536U);
                if (len > 0U) {
                    save_font_cache_atomic(cache_path, buf, len);
                    (void)write_all_fd(pfd[1], buf, len);
                }
                free(buf);
            }
            ush_font_set_deinit(&fset);
        }
        close(pfd[1]);
        _exit(0);
    }
    close(pfd[1]);
    char buf[65536];
    size_t len = 0U;
    while (len + 1U < sizeof buf) {
        ssize_t r = read(pfd[0], buf + len, sizeof buf - 1U - len);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (r == 0) {
            break;
        }
        len += (size_t)r;
    }
    close(pfd[0]);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    return len > 0U && parse_font_cache_text(buf, len, out);
}

static bool ensure_font_list(cached_font_list *fc) {
    if (fc->loaded) {
        return true;
    }
    char cache_path[512] = "";
    bool has_cache_path = resolve_cache_path(cache_path, sizeof cache_path, "/fonts.cache");
    if (has_cache_path && load_font_cache_file(cache_path, fc)) {
        return true;
    }
    if (discover_fonts_out_of_process(has_cache_path ? cache_path : NULL, fc)) {
        return true;
    }
    /* Fallback to in-process discovery only if fork failed. */
    ush_font_discover_config fcfg = {
        .sans_family = "sans-serif",
        .mono_family = "monospace",
        .group = 0,
    };
    ush_font_set fset = {0};
    if (ush_fonts_discover(&fcfg, &fset) == USH_OK && fset.count > 0U) {
        char buf[65536];
        size_t len = format_font_set_text(&fset, buf, sizeof buf);
        ush_font_set_deinit(&fset);
        if (len > 0U) {
            if (has_cache_path) {
                save_font_cache_atomic(cache_path, buf, len);
            }
            return parse_font_cache_text(buf, len, fc);
        }
    }
    return false;
}

static void build_skin_face_set(player_app *app) {
    (void)ensure_font_list(&app->font_cache);
    resolve_font_dir(app);
    const fari_skin *skin = fari_skin_get(app->theme.skin);

    app->skin_faces.count = 0U;
    app->skin_faces.skin = (int)app->theme.skin;

    /* Copy system fallback faces first (family < FARI_FAMILY_BASE). When vendored skin faces are
     * present, keep one regular (400) fallback face per system script family so every script/emoji
     * resolves without re-opening dozens of redundant weights in FreeType on every wake. */
    bool has_vendored = (app->font_dir[0] != '\0' && skin->faces[0].file != NULL && skin->faces[0].file[0] != '\0');
    size_t max_sys = (size_t)UMBER_MAX_FACES - (size_t)FARI_SKIN_MAX_FACES;
    for (size_t i = 0U; i < app->font_cache.count && app->skin_faces.count < max_sys; ++i) {
        const umber_face *f = &app->font_cache.faces[i];
        if (has_vendored && f->weight != 400) {
            continue;
        }
        app->skin_faces.faces[app->skin_faces.count++] = *f;
    }

    /* Append ONLY the active skin's vendored faces so other skins' fonts stay untouched until selected. */
    if (app->font_dir[0] == '\0') {
        return;
    }
    size_t added = 0U;
    for (size_t i = 0U; i < (size_t)FARI_SKIN_MAX_FACES && app->skin_faces.count < (size_t)UMBER_MAX_FACES; ++i) {
        const fari_skin_face *sf = &skin->faces[i];
        if (sf->file == NULL || sf->file[0] == '\0') {
            break;
        }
        int n = snprintf(app->skin_faces.paths[added], sizeof app->skin_faces.paths[added], "%s/%s", app->font_dir,
                         sf->file);
        if (n <= 0 || (size_t)n >= sizeof app->skin_faces.paths[added] ||
            access(app->skin_faces.paths[added], R_OK) != 0) {
            continue;
        }
        app->skin_faces.faces[app->skin_faces.count++] = (umber_face){
            .path = app->skin_faces.paths[added],
            .index = 0L,
            .weight = (int)sf->weight,
            .family = FARI_FAMILY_BASE + (int)sf->role,
            .group = 0,
        };
        added += 1U;
    }
}

static bool ensure_renderer_ready(player_app *app) {
    if (app->surface == NULL) {
        return false;
    }
    if (app->cpu_target != NULL && app->skin_faces.skin != (int)app->theme.skin) {
        ush_layer_cpu_target_close(app->cpu_target);
        app->cpu_target = NULL;
    }
    if (app->cpu_target != NULL) {
        if (!ush_layer_cpu_target_is_shed(app->cpu_target)) {
            return true;
        }
        if (ush_layer_cpu_target_restore(app->cpu_target, app->surface) != USH_OK) {
            return false;
        }
        if (app->trace.pending && app->trace.fonts_ns == 0U) {
            app->trace.fonts_ns = mono_ns();
        }
        return true;
    }
    build_skin_face_set(app);
    ush_layer_cpu_config ccfg = ush_layer_cpu_config_default();
    ccfg.faces = (app->skin_faces.count > 0U) ? app->skin_faces.faces : NULL;
    ccfg.face_count = (int)app->skin_faces.count;
    ccfg.transparent = true;
    ccfg.text_quarter = true;
    if (ush_layer_surface_open_cpu_target(app->surface, &ccfg, &app->cpu_target) != USH_OK) {
        return false;
    }
    if (app->trace.pending && app->trace.fonts_ns == 0U) {
        app->trace.fonts_ns = mono_ns();
    }
    return true;
}

static void menu_close(player_app *app) {
    if (app->menu_target != NULL) {
        ush_layer_cpu_target_close(app->menu_target);
        app->menu_target = NULL;
    }
    if (app->menu_surface != NULL) {
        bool grew = !app->picker_layout.above;
        ush_layer_surface_close(app->menu_surface);
        app->menu_surface = NULL;
        if (app->surface != NULL) {
            if (grew) {
                apply_surface_geometry(app, true);
            }
            (void)ush_layer_surface_commit(app->surface);
        }
    }
    app->menu_drawn_scale = 0U;
    app->picker_t = 0.0f;
    app->picker_anim_active = false;
    if (!app->picker_open) {
        app->picker_layout = (fari_picker_layout){0};
    }
    app->needs_redraw = true;
}

/* Opens the dropdown's child surface; without subsurface support the dropdown falls back to
 * extending the overlay surface. */
static void menu_open(player_app *app) {
    if (app->menu_surface != NULL || app->surface == NULL || app->layer == NULL ||
        !ush_layer_has_subcompositor(app->layer) || !ensure_renderer_ready(app)) {
        return;
    }
    if (app->menu_ctx == NULL) {
        app->menu_ctx = calloc(1U, sizeof *app->menu_ctx);
        if (app->menu_ctx == NULL) {
            return;
        }
    }
    if (ush_layer_child_open(app->surface, 0, 0, 1U, 1U, &app->menu_surface) != USH_OK) {
        app->menu_surface = NULL;
        return;
    }
    ush_layer_cpu_config ccfg = ush_layer_cpu_config_default();
    ccfg.faces = (app->skin_faces.count > 0U) ? app->skin_faces.faces : NULL;
    ccfg.face_count = (int)app->skin_faces.count;
    ccfg.transparent = true;
    ccfg.text_quarter = true;
    if (ush_layer_surface_open_cpu_target(app->menu_surface, &ccfg, &app->menu_target) != USH_OK) {
        ush_layer_surface_close(app->menu_surface);
        app->menu_surface = NULL;
        app->menu_target = NULL;
    }
}

/* Draws the list card into the child surface. The surface spans the grown part of the card plus
 * a shadow gutter on the three free sides; its edge on the chip side cuts the card's corners
 * there, so the card meets the chip square. Its commit shows with the overlay's next commit. */
static bool draw_menu_frame(player_app *app, float draw_ox, float draw_oy) {
    if (app->menu_surface == NULL || app->menu_target == NULL || app->menu_ctx == NULL ||
        app->picker_layout.panel.h <= 0.0f) {
        return false;
    }
    fari_rect panel = app->picker_layout.panel;
    bool above = app->picker_layout.above;
    float gh = fmaxf(1.0f, panel.h * picker_grow(app->picker_t));
    fari_rect grown = above ? (fari_rect){panel.x, panel.y + panel.h - gh, panel.w, gh}
                            : (fari_rect){panel.x, panel.y, panel.w, gh};
    float gut = (float)FARI_SHADOW_GUTTER;
    float x0 = grown.x - gut;
    float x1 = grown.x + grown.w + gut;
    float y0 = above ? grown.y - gut : grown.y;
    float y1 = above ? grown.y + grown.h : grown.y + grown.h + gut;
    int32_t sx = (int32_t)floorf(draw_ox + x0);
    int32_t sy = (int32_t)floorf(draw_oy + y0);
    uint32_t sw = (uint32_t)fmaxf(1.0f, ceilf(draw_ox + x1) - (float)sx);
    uint32_t sh = (uint32_t)fmaxf(1.0f, ceilf(draw_oy + y1) - (float)sy);
    (void)ush_layer_surface_request_geometry(app->menu_surface, sx, sy, sw, sh);

    uint32_t scale = ush_layer_surface_scale_num(app->menu_surface);
    uint32_t pw = ush_layer_scale_pixels(sw, scale);
    uint32_t ph = ush_layer_scale_pixels(sh, scale);
    if (pw == 0U || ph == 0U) {
        return false;
    }
    if (scale != app->menu_drawn_scale) {
        (void)ush_layer_cpu_target_resize(app->menu_target, scale);
        app->menu_drawn_scale = scale;
    }
    draw_ctx *d = app->menu_ctx;
    memset(d, 0, sizeof *d);
    d->scale_x = (float)pw / (float)sw;
    d->scale_y = (float)ph / (float)sh;
    d->text_scale = app->text_scale;
    d->ox = draw_ox - (float)sx;
    d->oy = draw_oy - (float)sy;
    d->g = app_measure_core(app);

    draw_unified_picker_panel(app, d, grown, above);
    draw_picker_panel(app, d, false);

    umber_frame frame = {
        .commands = d->cmds,
        .count = d->count,
        .clips = (d->clip_count > 0U) ? d->clips : NULL,
        .clip_count = d->clip_count,
        .lenses = (d->lens_count > 0U) ? d->lenses : NULL,
        .lens_count = d->lens_count,
        .clear = 0x00000000U,
        .materials = (d->material_count > 0U) ? d->materials : NULL,
        .material_count = d->material_count,
        .placements = (d->placement_count > 0U) ? d->placements : NULL,
        .placement_count = d->placement_count,
        .studio = d->has_studio ? &d->studio : NULL,
    };
    ush_layer_cpu_stats before = {0};
    ush_layer_cpu_target_stats(app->menu_target, &before);
    if (ush_layer_cpu_target_draw(app->menu_target, &frame) != USH_OK) {
        return false;
    }
    ush_layer_cpu_stats after = {0};
    ush_layer_cpu_target_stats(app->menu_target, &after);
    return after.frames_drawn != before.frames_drawn;
}

static bool init_overlay_backend(player_app *app) {
    if (ush_layer_open(NULL, &app->layer) != USH_OK || ush_layer_roundtrip(app->layer) != USH_OK) {
        return false;
    }
    if (!ush_layer_has_shell(app->layer) || !ush_layer_has_shm(app->layer)) {
        return false;
    }
    app->trace.vulkan_ns = mono_ns();

    (void)ensure_font_list(&app->font_cache);

    if (ush_portal_open(&app->portal) == USH_OK && app->portal != NULL) {
        ush_portal_appearance pa = {0};
        if (ush_portal_initial_read_done(app->portal) && ush_portal_appearance_get(app->portal, &pa)) {
            apply_portal_appearance(app, &pa);
        }
    }
    app->trace.portal_ns = mono_ns();

    app->clip_ops = ush_layer_clipboard_ops();
    ush_layer_set_pointer_callback(app->layer, on_overlay_pointer, app);
    ush_layer_set_keyboard_callback(app->layer, on_overlay_key, app);
    return true;
}

/* The compositor names the output of a surface it placed only once the surface is mapped. A fully
 * transparent first frame maps it, so the first visible frame already uses the state saved for that
 * output instead of appearing for one frame at the position of the previous one. */
static void resolve_placed_output(player_app *app) {
    if (app->requested_output[0] != '\0' || ush_layer_surface_output_name(app->surface) != NULL ||
        ush_layer_output_count(app->layer) < 2U) {
        return;
    }
    umber_frame blank = {.clear = 0x00000000U};
    if (ush_layer_cpu_target_draw(app->cpu_target, &blank) != USH_OK) {
        return;
    }
    for (int i = 0; i < 4 && ush_layer_surface_output_name(app->surface) == NULL; i++) {
        if (ush_layer_roundtrip(app->layer) != USH_OK) {
            return;
        }
    }
}

static bool show_overlay_surface(player_app *app, bool reload_state) {
    if (app->layer == NULL) {
        return false;
    }
    if (app->surface != NULL) {
        if (!ensure_renderer_ready(app)) {
            return false;
        }
        app->mapped = true;
        app->needs_redraw = true;
        return true;
    }
    if (app->job.pid <= 0 && app->capture.step == CAPTURE_NONE && !app->has_audio && app->mode == FARI_MODE_COMPOSE) {
        pid_t ext = detect_external_scroll_session(app);
        if (ext > 0) {
            app->external_capture_pid = ext;
            app->job.state = FARI_JOB_CAPTURING;
            app->job.started_ms = mono_ms();
            app->last_external_poll_ms = mono_ms();
            snprintf(app->job.stage, sizeof app->job.stage, "Capturing scroll");
            snprintf(app->job.route_label, sizeof app->job.route_label, "Scroll capture");
            app->mode = FARI_MODE_PLAYBACK;
        }
    }
    if (reload_state) {
        fari_theme_mode saved_explicit_tm = app->theme.theme_mode;
        fari_skin_id saved_explicit_skin = app->theme.skin;
        (void)player_appearance_load(&app->theme);
        if (app->explicit_theme) {
            (void)player_appearance_set_theme_mode(&app->theme, saved_explicit_tm);
        }
        if (app->explicit_skin) {
            (void)player_appearance_set_skin(&app->theme, saved_explicit_skin);
        }
        if (!app->explicit_speed) {
            app->reading_paced = false;
            app->speed = player_load_saved_speed(1.0);
        }
        if (app->portal != NULL) {
            ush_portal_appearance pa = {0};
            if (ush_portal_appearance_get(app->portal, &pa)) {
                apply_portal_appearance(app, &pa);
            }
        }
        fari_ui_state_load(&app->state_store);
        load_app_catalog(app);
    }

    restore_ui_state_for_output(app);
    int32_t sleft = 0;
    int32_t stop = 0;
    uint32_t sw = 0U;
    uint32_t sh = 0U;
    compute_surface_geom(app, &sleft, &stop, &sw, &sh, &app->card_ox, &app->card_oy);
    app->surface_left = sleft;
    app->surface_top = stop;
    app->surface_w = sw;
    app->surface_h = sh;

    ush_layer_surface_config scfg = ush_layer_surface_config_default();
    scfg.namespace_name = "fari-ui";
    if (app->requested_output[0] != '\0') {
        scfg.output_name = app->requested_output;
    }
    scfg.plane = USH_LAYER_OVERLAY;
    scfg.anchor = USH_LAYER_ANCHOR_TOP | USH_LAYER_ANCHOR_LEFT;
    scfg.exclusive_zone = -1;
    scfg.margins.left = sleft;
    scfg.margins.top = stop;
    scfg.width = sw;
    scfg.height = sh;
    scfg.keyboard = fari_mode_wants_keyboard(app->mode) ? USH_LAYER_KEYBOARD_ON_DEMAND : USH_LAYER_KEYBOARD_NONE;
    scfg.input_mode = USH_LAYER_INPUT_FULL;
    if (ush_layer_surface_open(app->layer, &scfg, &app->surface) != USH_OK) {
        return false;
    }
    /* Flush layer-surface request so compositor configure runs in parallel with FreeType/HarfBuzz init. */
    (void)ush_layer_flush(app->layer);
    if (!ensure_renderer_ready(app)) {
        ush_layer_surface_close(app->surface);
        app->surface = NULL;
        return false;
    }
    if (ush_layer_roundtrip(app->layer) != USH_OK) {
        ush_layer_cpu_target_shed(app->cpu_target);
        ush_layer_surface_close(app->surface);
        app->surface = NULL;
        return false;
    }
    app->trace.surface_ns = mono_ns();
    resolve_placed_output(app);

    /* Re-clamp once the compositor reports actual wl_output name and geometry. */
    uint32_t prev_ow = app->output_w;
    uint32_t prev_oh = app->output_h;
    refresh_output_metrics(app);
    if (app->output_w != prev_ow || app->output_h != prev_oh ||
        strcmp(app->output_name, app->restored_output_name) != 0) {
        restore_ui_state_for_output(app);
        apply_surface_geometry(app, true);
        (void)ush_layer_roundtrip(app->layer);
    }

    if (app->editor != NULL) {
        ush_text_area_set_focused(app->editor, app->mode == FARI_MODE_COMPOSE, mono_ms());
    }
    app->mapped = true;
    app->needs_redraw = true;
    return true;
}

/* Waits until the compositor has taken in the last commit of SURFACE. A hidden surface gets no answer. */
static void wait_for_frame(player_app *app, ush_layer_surface *surface) {
    enum { WAIT_MS = 100 };
    uint64_t until = mono_ms() + (uint64_t)WAIT_MS;
    while (ush_layer_roundtrip(app->layer) == USH_OK && ush_layer_surface_frame_pending(surface) && mono_ms() < until) {
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 2000000L};
        nanosleep(&ts, NULL);
    }
}

/* Presents SURFACE fully transparent, so that a compositor which fades a closing surface out has nothing left to
 * show in a picture taken right after. */
static void show_nothing(player_app *app, ush_layer_surface *surface, ush_layer_cpu_target *target) {
    if (surface == NULL || target == NULL || app->layer == NULL || !ush_layer_surface_is_configured(surface) ||
        ush_layer_cpu_target_is_shed(target)) {
        return;
    }
    (void)ush_layer_surface_set_blur(surface, NULL, 0U);
    (void)ush_layer_surface_set_glass(surface, NULL);
    ush_layer_surface_cancel_frame(surface);
    (void)ush_layer_surface_request_frame(surface);
    umber_frame blank = {.clear = 0x00000000U};
    if (ush_layer_cpu_target_draw(target, &blank) != USH_OK) {
        return;
    }
    wait_for_frame(app, surface);
}

/* --- Scroll beside the region --- */

/* CLEAN takes the button off at once for a picture. Otherwise the compositor may fade it. */
static void scroll_float_close(player_app *app, bool clean) {
    scroll_offer *so = &app->scroll;
    so->floating = false;
    so->hovered = false;
    so->pressed = false;
    so->left_ms = 0;
    if (so->surface == NULL) {
        return;
    }
    if (clean) {
        show_nothing(app, so->surface, so->target);
    }
    ush_layer_cpu_target_close(so->target);
    so->target = NULL;
    ush_layer_surface_close(so->surface);
    so->surface = NULL;
    free(so->ctx);
    so->ctx = NULL;
    so->drawn_scale = 0U;
    if (app->layer != NULL) {
        (void)(clean ? ush_layer_roundtrip(app->layer) : ush_layer_flush(app->layer));
    }
}

static void scroll_offer_end(player_app *app) {
    scroll_float_close(app, true);
    app->scroll.offered = false;
    app->scroll.float_due = false;
    app->scroll.geometry[0] = '\0';
}

static void scroll_float_draw(player_app *app, draw_ctx *d, float w, float h) {
    const fari_palette *p = &app->pal;
    const scroll_offer *so = &app->scroll;
    fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
    float s = app->ui_scale;
    float rad = app->theme.radius_follows_skin ? ((m.pill_radius < 0.0f) ? -1.0f : m.btn_radius)
                                               : app->theme.corner_radius;
    fari_rect r = {0.0f, 0.0f, w, h};
    rad = fminf(resolve_rad(r, rad), h * 0.5f);
    d->card = r;
    d->card_radius = rad;
    if (compositor_draws_glass(app)) {
        draw_card_over_glass(app, d, r, rad);
        draw_liquid_glass_edge(app, d, r, rad, p->card_border, 0U);
    } else {
        draw_surface_card(app, d, r, rad, p->card_top, p->card_bottom, 0U, 0U);
    }
    if (so->hovered) {
        push_fill(d, r, rad, blend_alpha(p->text, (uint8_t)((app->theme.dark_theme ? 22U : 12U) * (so->pressed ? 2U : 1U))), 0U);
    }

    const char *label = m.lowercase ? "scroll" : "Scroll";
    float lw = measure_text_logical_w(app, d, label, app->skin->type.button);
    float page_w = 11.0f * s;
    float page_h = 14.0f * s;
    float gap = 8.0f * s;
    float x = (w - page_w - gap - lw) * 0.5f;
    float y = (h - page_h) * 0.5f;
    /* The page runs empty with the time that is left. */
    float line = 1.5f * s;
    float inset = 3.0f * s;
    push_border(d, (fari_rect){x, y, page_w, page_h}, 2.4f * s, line, p->text, 0U);
    float full = page_h - 2.0f * inset;
    float level = full * fminf(1.0f, fmaxf(0.0f, (float)so->left_ms / (float)SCROLL_FLOAT_MS));
    if (level > 0.2f) {
        push_fill(d, (fari_rect){x + inset, y + inset + full - level, page_w - 2.0f * inset, level}, 0.8f * s,
                  scale_alpha(p->text, 0.8f), 0U);
    }
    push_text_font(app, d, (fari_rect){x + page_w + gap, 0.0f, lw + 4.0f, h}, label, app->skin->type.button, p->text,
                   0U, 0, true);
}

/* Opens the button beside REGION. Without a place for it only the card offers the scroll. */
static bool scroll_float_open(player_app *app, fari_area region) {
    enum { MAX_OUTPUTS = 16 };
    scroll_offer *so = &app->scroll;
    scroll_float_close(app, false);
    fari_area outputs[MAX_OUTPUTS];
    char names[MAX_OUTPUTS][64];
    size_t count = 0U;
    size_t offered = (app->layer != NULL) ? ush_layer_output_count(app->layer) : 0U;
    for (size_t i = 0U; i < offered && count < (size_t)MAX_OUTPUTS; ++i) {
        ush_layer_output_info oi = {0};
        if (ush_layer_output_info_at(app->layer, i, &oi) && oi.logical_w > 0U && oi.logical_h > 0U) {
            outputs[count] = (fari_area){oi.logical_x, oi.logical_y, (int32_t)oi.logical_w, (int32_t)oi.logical_h};
            snprintf(names[count], sizeof names[count], "%s", oi.name);
            count += 1U;
        }
    }
    int32_t ox = 0;
    int32_t oy = 0;
    uint32_t ow = 0U;
    uint32_t oh = 0U;
    current_output_global_rect(app, &ox, &oy, &ow, &oh);
    if (app->layer == NULL) {
        outputs[0] = (fari_area){ox, oy, (int32_t)ow, (int32_t)oh};
        count = 1U;
    }
    fari_area card = {ox + app->geom.margin_left, oy + app->geom.margin_top, (int32_t)app->geom.width,
                      (int32_t)app->geom.height};
    float bw = 0.0f;
    float bh = 0.0f;
    fari_scroll_float_size(app->skin, app->ui_scale, &bw, &bh);
    int32_t at = fari_place_beside_region(outputs, count, region, card, (int32_t)ceilf(bw), (int32_t)ceilf(bh),
                                          SCROLL_FLOAT_GAP, &so->button);
    if (at < 0) {
        return false;
    }
    if (app->layer != NULL) {
        fari_area o = outputs[at];
        fari_area b = so->button;
        int32_t left = (int32_t)fmaxf((float)(b.x - o.x - FARI_SHADOW_GUTTER), 0.0f);
        int32_t top = (int32_t)fmaxf((float)(b.y - o.y - FARI_SHADOW_GUTTER), 0.0f);
        int32_t right = (int32_t)fminf((float)(b.x - o.x + b.w + FARI_SHADOW_GUTTER), (float)o.w);
        int32_t bottom = (int32_t)fminf((float)(b.y - o.y + b.h + FARI_SHADOW_GUTTER), (float)o.h);
        ush_layer_rect input = {b.x - o.x - left, b.y - o.y - top, b.w, b.h};
        so->ox = (float)input.x;
        so->oy = (float)input.y;
        ush_layer_surface_config scfg = ush_layer_surface_config_default();
        scfg.namespace_name = "fari-ui";
        scfg.output_name = (names[at][0] != '\0') ? names[at] : NULL;
        scfg.plane = USH_LAYER_OVERLAY;
        scfg.anchor = USH_LAYER_ANCHOR_TOP | USH_LAYER_ANCHOR_LEFT;
        scfg.exclusive_zone = -1;
        scfg.margins.left = left;
        scfg.margins.top = top;
        scfg.width = (uint32_t)(right - left);
        scfg.height = (uint32_t)(bottom - top);
        scfg.keyboard = USH_LAYER_KEYBOARD_NONE;
        scfg.input_mode = USH_LAYER_INPUT_RECTS;
        scfg.input_rects = &input;
        scfg.input_rect_count = 1U;
        so->ctx = calloc(1U, sizeof *so->ctx);
        if (so->ctx == NULL || ush_layer_surface_open(app->layer, &scfg, &so->surface) != USH_OK) {
            free(so->ctx);
            so->ctx = NULL;
            so->surface = NULL;
            return false;
        }
        (void)ush_layer_flush(app->layer);
    }
    so->floating = true;
    so->dirty = true;
    so->left_ms = SCROLL_FLOAT_MS;
    so->ticked_ms = mono_ms();
    return true;
}

static void scroll_float_render(player_app *app) {
    scroll_offer *so = &app->scroll;
    if (so->surface == NULL || !ush_layer_surface_is_configured(so->surface) || app_measure_core(app) == NULL) {
        return;
    }
    sync_skin_state(app);
    if (so->target == NULL) {
        ush_layer_cpu_config ccfg = ush_layer_cpu_config_default();
        ccfg.faces = (app->skin_faces.count > 0U) ? app->skin_faces.faces : NULL;
        ccfg.face_count = (int)app->skin_faces.count;
        ccfg.transparent = true;
        ccfg.text_quarter = true;
        if (ush_layer_surface_open_cpu_target(so->surface, &ccfg, &so->target) != USH_OK) {
            so->target = NULL;
            scroll_float_close(app, false);
            return;
        }
    }
    uint32_t lw = 0U;
    uint32_t lh = 0U;
    ush_layer_surface_logical_size(so->surface, &lw, &lh);
    uint32_t scale = ush_layer_surface_scale_num(so->surface);
    uint32_t pw = ush_layer_scale_pixels(lw, scale);
    uint32_t ph = ush_layer_scale_pixels(lh, scale);
    if (pw == 0U || ph == 0U) {
        return;
    }
    if (scale != so->drawn_scale) {
        (void)ush_layer_cpu_target_resize(so->target, scale);
        so->drawn_scale = scale;
    }
    draw_ctx *d = so->ctx;
    memset(d, 0, sizeof *d);
    d->scale_x = (float)pw / (float)lw;
    d->scale_y = (float)ph / (float)lh;
    d->text_scale = umber_snap_text_scale(d->scale_x, (float)lw, 0.0f);
    d->ox = so->ox;
    d->oy = so->oy;
    d->g = app_measure_core(app);
    float w = (float)so->button.w;
    float h = (float)so->button.h;
    scroll_float_draw(app, d, w, h);

    bool translucent = (app->pal.card_top >> 24U) < 255U || (app->pal.card_bottom >> 24U) < 255U;
    ush_layer_blur_shape blur = {.rect = {(int32_t)so->ox, (int32_t)so->oy, so->button.w, so->button.h},
                                 .radius = (int32_t)lroundf(d->card_radius)};
    (void)ush_layer_surface_set_blur(so->surface, &blur, translucent ? 1U : 0U);
    float r = d->card_radius;
    ush_glass_material material = fari_liquid_glass(app->ui_scale * SCROLL_FLOAT_LENS, &app->pal);
    ush_glass_shape shape = {.x = so->ox, .y = so->oy, .width = w, .height = h, .radii = {r, r, r, r}};
    ush_glass glass = {.materials = &material, .material_count = 1U, .shapes = &shape, .shape_count = 1U};
    (void)ush_layer_surface_set_glass(so->surface, compositor_draws_glass(app) ? &glass : NULL);

    umber_frame frame = {
        .commands = d->cmds,
        .count = d->count,
        .clips = (d->clip_count > 0U) ? d->clips : NULL,
        .clip_count = d->clip_count,
        .lenses = (d->lens_count > 0U) ? d->lenses : NULL,
        .lens_count = d->lens_count,
        .clear = 0x00000000U,
        .materials = (d->material_count > 0U) ? d->materials : NULL,
        .material_count = d->material_count,
        .placements = (d->placement_count > 0U) ? d->placements : NULL,
        .placement_count = d->placement_count,
        .studio = d->has_studio ? &d->studio : NULL,
    };
    if (ush_layer_cpu_target_draw(so->target, &frame) == USH_OK) {
        so->dirty = false;
    }
}

/* Counts the time down while the pointer is elsewhere, and draws what changed. */
static void scroll_float_step(player_app *app) {
    scroll_offer *so = &app->scroll;
    if (!so->floating) {
        return;
    }
    if (so->surface != NULL && ush_layer_surface_is_closed(so->surface)) {
        scroll_float_close(app, false);
        return;
    }
    uint64_t now = mono_ms();
    if (!so->hovered && now >= so->ticked_ms + (uint64_t)SCROLL_FLOAT_TICK_MS) {
        so->left_ms -= (int64_t)(now - so->ticked_ms);
        so->ticked_ms = now;
        so->dirty = true;
    }
    if (so->left_ms <= 0) {
        scroll_float_close(app, false);
    } else if (so->dirty) {
        scroll_float_render(app);
    }
}

static void scroll_float_hover(player_app *app, bool over) {
    scroll_offer *so = &app->scroll;
    if (so->hovered == over) {
        return;
    }
    so->hovered = over;
    so->pressed = false;
    so->dirty = true;
    so->ticked_ms = mono_ms();
    if (!over && so->left_ms < SCROLL_FLOAT_LEAST_MS) {
        so->left_ms = SCROLL_FLOAT_LEAST_MS;
    }
}

static void scroll_float_pointer(player_app *app, const ush_layer_pointer_event *ev) {
    scroll_offer *so = &app->scroll;
    if (ev->kind == USH_LAYER_POINTER_ENTER) {
        (void)ush_layer_set_cursor_shape(app->layer, ev->serial, USH_LAYER_CURSOR_POINTER);
        app->has_last_cursor = false;
    }
    float x = (float)ev->x - so->ox;
    float y = (float)ev->y - so->oy;
    bool over = ev->kind != USH_LAYER_POINTER_LEAVE && x >= 0.0f && y >= 0.0f && x < (float)so->button.w &&
                y < (float)so->button.h;
    if (ev->kind != USH_LAYER_POINTER_BUTTON) {
        scroll_float_hover(app, over);
    } else if (ev->button == BTN_LEFT) {
        if (ev->pressed) {
            so->pressed = over;
        } else if (so->pressed) {
            so->pressed = false;
            if (over) {
                request_scroll_on(app);
            }
        }
        so->dirty = true;
    }
}

/* Offscreen input for the button beside the region: "over", "away" or "click". */
static void offscreen_scroll_float(player_app *app, const char *what) {
    if (!app->scroll.floating) {
        return;
    }
    if (strcmp(what, "click") == 0) {
        request_scroll_on(app);
    } else {
        scroll_float_hover(app, strcmp(what, "over") == 0);
    }
}

static void unmap_surface_for_capture(player_app *app) {
    if (app->surface == NULL) {
        app->mapped = false;
        return;
    }
    app->frame_req_ms = 0U;
    menu_close(app);
    show_nothing(app, app->surface, app->cpu_target);
    ush_layer_surface_close(app->surface);
    app->surface = NULL;
    if (app->layer != NULL) {
        (void)ush_layer_roundtrip(app->layer);
    }
    ush_layer_cpu_target_shed(app->cpu_target);
    app->mapped = false;
    app->drawn_scale = 0U;
    app->drawn_w = 0U;
    app->drawn_h = 0U;
    clear_morph(app);
    ui_anims_reset_all(app);
    picker_force_close(app);
    app->active_action = ACTION_NONE;
    app->pending_click_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->drag_dirty = false;
    app->left_button_held = false;
    app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->pointer_inside = false;
    app->needs_redraw = false;
}

static void hide_overlay_surface(player_app *app) {
    stop_voice_preview(app);
    if (!app->mapped && app->surface == NULL &&
        (app->cpu_target == NULL || ush_layer_cpu_target_is_shed(app->cpu_target)) && !app->has_audio &&
        app->job.pid <= 0 && app->mpv_lib.handle == NULL) {
        return;
    }
    persist_ui_state(app);
    stop_supervised_job(app);
    if (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_CAPTURING) {
        return_unheard_reading(app);
    }
    fari_capture_stop(&app->accents.fetch);
    fari_capture_stop(&app->text_reader.fetch);
    app->text_reader.was_open = false;
    stop_text_capture(app);
    scroll_offer_end(app);
    forget_submitted(app);
    app->region_is_due = false;
    app->opened_count = 0U;
    app->opened_waits = false;
    app->card_blank_until_ms = 0U;
    app->external_capture_pid = 0;
    app->capture_hidden_for_shot = false;
    app->capture_has_saved_geom = false;
    stop_catalog_refresh(app);
    teardown_playback_pipeline(app);
    spoken_reset(&app->spoken);
    leave_reading_pace(app);
    fari_notice_clear(&app->notice);
    widget_release(&app->widget);
    unload_mpv(&app->mpv_lib);
    app->standalone_status = false;
    app->job.state = FARI_JOB_IDLE;
    app->job.error_class[0] = '\0';
    app->job.error_msg[0] = '\0';
    if (app->surface != NULL) {
        ush_layer_surface_cancel_frame(app->surface);
    }
    app->frame_req_ms = 0U;
    menu_close(app);
    ush_layer_surface_close(app->surface);
    app->surface = NULL;
    if (app->layer != NULL) {
        (void)ush_layer_flush(app->layer);
    }
    ush_layer_cpu_target_shed(app->cpu_target);
    app->mapped = false;
    app->daemon_warmed = false;
    app->need_daemon_warm = false;
    app->drawn_scale = 0U;
    app->drawn_w = 0U;
    app->drawn_h = 0U;
    clear_morph(app);
    ui_anims_reset_all(app);
    picker_force_close(app);
    app->active_action = ACTION_NONE;
    app->pending_click_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->drag_dirty = false;
    app->left_button_held = false;
    clear_drawer_shifts(app);
    app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->pointer_inside = false;
    app->pointer_x = 0.0;
    app->pointer_y = 0.0;
    app->pointer_gx = 0.0;
    app->pointer_gy = 0.0;
    app->has_last_cursor = false;
    app->pointer_enter_serial = 0U;
    app->active_mods = 0U;
    app->eof_since = 0.0;
    app->needs_redraw = false;
    (void)malloc_trim(0);
}

static void dismiss_overlay(player_app *app) {
    if (app->resident_mode && app->layer != NULL) {
        hide_overlay_surface(app);
        return;
    }
    stop_supervised_job(app);
    persist_ui_state(app);
    app->quit = true;
}

static bool open_overlay_ui(player_app *app) {
    if (!init_overlay_backend(app)) {
        return false;
    }
    return show_overlay_surface(app, false);
}

static void draw_overlay_frame(player_app *app);

static bool retarget_overlay_output(player_app *app, const fari_output_rect *dst, fari_geom new_geom) {
    if (app->layer == NULL || app->surface == NULL || dst == NULL || dst->name[0] == '\0') {
        return false;
    }
    picker_force_close(app);
    ush_layer_surface *old_surface = app->surface;
    uint32_t prev_ow = app->output_w;
    uint32_t prev_oh = app->output_h;
    char prev_name[64];
    char prev_restored[64];
    fari_geom prev_geom = app->geom;
    snprintf(prev_name, sizeof prev_name, "%s", app->output_name);
    snprintf(prev_restored, sizeof prev_restored, "%s", app->restored_output_name);

    app->output_w = dst->w;
    app->output_h = dst->h;
    snprintf(app->output_name, sizeof app->output_name, "%s", dst->name);
    snprintf(app->restored_output_name, sizeof app->restored_output_name, "%s", dst->name);
    app->geom = new_geom;

    int32_t sleft = 0;
    int32_t stop = 0;
    uint32_t sw = 0U;
    uint32_t sh = 0U;
    float new_ox = 0.0f;
    float new_oy = 0.0f;
    compute_surface_geom(app, &sleft, &stop, &sw, &sh, &new_ox, &new_oy);

    ush_layer_surface_config scfg = ush_layer_surface_config_default();
    scfg.namespace_name = "fari-ui";
    scfg.output_name = dst->name;
    scfg.plane = USH_LAYER_OVERLAY;
    scfg.anchor = USH_LAYER_ANCHOR_TOP | USH_LAYER_ANCHOR_LEFT;
    scfg.exclusive_zone = -1;
    scfg.margins.left = sleft;
    scfg.margins.top = stop;
    scfg.width = sw;
    scfg.height = sh;
    scfg.keyboard = fari_mode_wants_keyboard(app->mode) ? USH_LAYER_KEYBOARD_ON_DEMAND : USH_LAYER_KEYBOARD_NONE;
    scfg.input_mode = USH_LAYER_INPUT_FULL;

    ush_layer_surface *new_surface = NULL;
    if (ush_layer_surface_open(app->layer, &scfg, &new_surface) != USH_OK) {
        app->output_w = prev_ow;
        app->output_h = prev_oh;
        snprintf(app->output_name, sizeof app->output_name, "%s", prev_name);
        snprintf(app->restored_output_name, sizeof app->restored_output_name, "%s", prev_restored);
        app->geom = prev_geom;
        return false;
    }
    if (app->cpu_target != NULL && ush_layer_cpu_target_restore(app->cpu_target, new_surface) != USH_OK) {
        ush_layer_surface_close(new_surface);
        app->output_w = prev_ow;
        app->output_h = prev_oh;
        snprintf(app->output_name, sizeof app->output_name, "%s", prev_name);
        snprintf(app->restored_output_name, sizeof app->restored_output_name, "%s", prev_restored);
        app->geom = prev_geom;
        return false;
    }
    (void)ush_layer_roundtrip(app->layer);

    app->surface = new_surface;
    app->card_ox = new_ox;
    app->card_oy = new_oy;
    app->surface_left = sleft;
    app->surface_top = stop;
    app->surface_w = sw;
    app->surface_h = sh;
    app->drawn_scale = 0U;
    clear_drawer_shifts(app);

    const fari_output_state *saved = fari_ui_state_find(&app->state_store, dst->name);
    if (saved != NULL) {
        app->saved_compose_w = saved->compose_w;
        app->saved_compose_h = saved->compose_h;
        app->saved_customize_w = saved->customize_w;
        app->saved_customize_h = saved->customize_h;
        app->saved_playback_w = saved->playback_w;
        app->saved_playback_h = saved->playback_h;
    }

    ush_layer_surface_cancel_frame(old_surface);
    app->frame_req_ms = 0U;
    ush_layer_surface_close(old_surface);
    app->needs_redraw = true;
    draw_overlay_frame(app);
    return true;
}

static bool try_retarget_on_drag_release(player_app *app) {
    if (app->layer == NULL || app->surface == NULL) {
        return false;
    }
    refresh_output_metrics(app);
    size_t n_out = ush_layer_output_count(app->layer);
    if (n_out < 2U) {
        return false;
    }
    fari_output_rect outputs[FARI_MAX_SAVED_OUTPUTS];
    size_t cap = (n_out < (size_t)FARI_MAX_SAVED_OUTPUTS) ? n_out : (size_t)FARI_MAX_SAVED_OUTPUTS;
    size_t got = 0U;
    size_t cur_idx = cap;
    for (size_t i = 0U; i < cap; ++i) {
        ush_layer_output_info oi = {0};
        if (ush_layer_output_info_at(app->layer, i, &oi) && oi.logical_w > 0U && oi.logical_h > 0U) {
            outputs[got] = (fari_output_rect){
                .x = oi.logical_x,
                .y = oi.logical_y,
                .w = oi.logical_w,
                .h = oi.logical_h,
            };
            snprintf(outputs[got].name, sizeof outputs[got].name, "%s", oi.name);
            if (strcmp(oi.name, app->output_name) == 0) {
                cur_idx = got;
            }
            ++got;
        }
    }
    if (cur_idx >= got || got < 2U) {
        return false;
    }
    int32_t dx = (int32_t)llround(app->pointer_x - app->grab_local_x);
    int32_t dy = (int32_t)llround(app->pointer_y - app->grab_local_y);
    fari_drag_transfer tr = fari_drag_check_output_transfer(
        outputs, got, cur_idx, app->mode, app->geom, dx, dy, app->pointer_x - app->card_ox,
        app->pointer_y - app->card_oy);
    if (!tr.switched) {
        return false;
    }
    return retarget_overlay_output(app, &outputs[tr.target_index], tr.new_geom);
}

static void apply_drag_move(player_app *app) {
    if (app->surface == NULL || !ush_layer_surface_is_configured(app->surface)) {
        return;
    }
    if (app->active_action != ACTION_DRAG_SURFACE || !app->drag_dirty ||
        ush_layer_surface_frame_pending(app->surface)) {
        return;
    }
    refresh_output_metrics(app);
    int32_t dx = (int32_t)llround(app->pointer_x - app->grab_local_x);
    int32_t dy = (int32_t)llround(app->pointer_y - app->grab_local_y);
    if (dx != 0 || dy != 0) {
        /* Keep the grabbed surface alive until button release so the implicit pointer grab stays intact. */
        fari_geom next = app->geom;
        next.margin_left += dx;
        next.margin_top += dy;
        next = fari_clamp_geometry(app->mode, next, app->output_w, app->output_h);
        if (next.margin_left != app->geom.margin_left || next.margin_top != app->geom.margin_top) {
            app->geom.margin_left = next.margin_left;
            app->geom.margin_top = next.margin_top;
            clear_drawer_shifts(app);
            int32_t sleft = 0;
            int32_t stop = 0;
            uint32_t sw = 0U;
            uint32_t sh = 0U;
            compute_surface_geom(app, &sleft, &stop, &sw, &sh, &app->card_ox, &app->card_oy);
            app->surface_left = sleft;
            app->surface_top = stop;
            app->surface_w = sw;
            app->surface_h = sh;
            ush_layer_geometry applied = {0};
            bool can_commit_move = ush_layer_surface_applied_geometry(app->surface, &applied) &&
                                   !ush_layer_surface_geometry_pending(app->surface) && applied.width == sw &&
                                   applied.height == sh;
            bool requested_frame = false;
            if (can_commit_move && ush_layer_surface_request_frame(app->surface) == USH_OK) {
                app->frame_req_ms = mono_ms();
                requested_frame = true;
            }
            (void)ush_layer_surface_request_geometry(app->surface, sleft, stop, sw, sh);
            if (ush_layer_surface_geometry_pending(app->surface)) {
                /* A pending size change defers commit until the next CPU target draw; cancel any
                 * uncommitted frame callback so draw_overlay_frame runs immediately. */
                if (requested_frame) {
                    ush_layer_surface_cancel_frame(app->surface);
                    app->frame_req_ms = 0U;
                }
                app->needs_redraw = true;
            } else {
                (void)ush_layer_flush(app->layer);
                ush_layer_surface_clear_dirty(app->surface);
            }
        }
    }
    app->drag_dirty = false;
}

static bool surface_needs_geometry_sync(player_app *app) {
    if (app->surface == NULL || !ush_layer_surface_is_configured(app->surface)) {
        return false;
    }
    if (app->active_action == ACTION_NONE) {
        uint32_t prev_ow = app->output_w;
        uint32_t prev_oh = app->output_h;
        refresh_output_metrics(app);
        if ((app->output_w != prev_ow || app->output_h != prev_oh) ||
            (strcmp(app->output_name, app->restored_output_name) != 0 && strcmp(app->output_name, "default") != 0)) {
            restore_ui_state_for_output(app);
            apply_surface_geometry(app, true);
            app->needs_redraw = true;
            return true;
        }
    }
    uint32_t scale = ush_layer_surface_scale_num(app->surface);
    ush_layer_geometry next = {0};
    (void)ush_layer_surface_pending_geometry(app->surface, &next);
    uint32_t log_w = (next.width > 0U) ? next.width : app->geom.width;
    uint32_t log_h = (next.height > 0U) ? next.height : app->geom.height;
    return ush_layer_surface_geometry_pending(app->surface) || app->cpu_target == NULL || ush_layer_cpu_target_is_shed(app->cpu_target) || scale != app->drawn_scale ||
           log_w != app->drawn_w || log_h != app->drawn_h;
}

/* True while the player's widget is moving: audio is playing or the drive is still settling. */
static bool player_widget_animating(const player_app *app) {
    if (!app->mapped || !app->has_audio || playback_showing_job_status(app) ||
        (app->mode != FARI_MODE_PLAYBACK && app->mode != FARI_MODE_NOWPLAYING)) {
        return false;
    }
    return (!app->paused && !app->eof_reached) || fari_signal_moving(&app->widget.sig);
}

static bool overlay_is_animating(const player_app *app) {
    if (!app->mapped || app->surface == NULL) {
        return false;
    }
    if (app->morph.active || app->picker_anim_active || player_widget_animating(app)) {
        return true;
    }
    if (app->mode == FARI_MODE_NOWPLAYING && app->spoken.scroll_animating) {
        return true;
    }
    if (compose_text_hint_animating(app)) {
        return true;
    }
    if (ui_anim_any_active(app, mono_ms())) {
        return true;
    }
    return false;
}

static bool playback_visual_changed(player_app *app) {
    if (!app->has_audio || (app->mode != FARI_MODE_PLAYBACK && app->mode != FARI_MODE_NOWPLAYING) ||
        playback_showing_job_status(app)) {
        return false;
    }
    if (player_widget_animating(app)) {
        return true;
    }
    size_t peaks = pcm_stream_peak_count(&app->stream);
    bool eof_now = playback_at_end(app);
    if (app->paused != app->last_drawn_paused || eof_now != app->last_drawn_eof || peaks != app->last_drawn_peaks) {
        return true;
    }
    if (fabs(effective_playhead(app) - app->last_drawn_time_pos) >= 0.04) {
        return true;
    }
    return false;
}

/* True when the card's body is left to the compositor, which bends the real desktop. */
static bool compositor_draws_glass(const player_app *app) {
    return app->theme.skin == FARI_SKIN_LIQUID && app->surface != NULL && ush_layer_has_glass(app->layer);
}

static void build_view_commands(player_app *app, draw_ctx *d, float w, float h, double playhead) {
    bool is_pill = (app->mode == FARI_MODE_PLAYBACK);
    float rad = effective_card_radius(app, h, is_pill);

    fari_rect card = {0.0f, 0.0f, w, h};
    d->card = card;
    d->card_radius = rad;
    uint32_t border_override = 0U;
    if (app->mode == FARI_MODE_PLAYBACK && app->job.state == FARI_JOB_REFUSED) {
        border_override = blend_alpha(app->pal.warning, 210U);
    } else if (app->mode == FARI_MODE_PLAYBACK && app->job.state == FARI_JOB_FAILED) {
        border_override = blend_alpha(app->pal.error, 210U);
    }
    app->glass_drawn = compositor_draws_glass(app);
    fari_rect light_r = {0};
    float settled_h = (app->morph.active && app->morph.to.height > 0U) ? (float)app->morph.to.height : h;
    if (app->theme.skin == FARI_SKIN_LIQUID && player_light_rect(app, w, settled_h, &light_r)) {
        if (app->glass_drawn) {
            draw_card_over_glass(app, d, card, rad);
        } else {
            draw_liquid_glass_body(app, d, card, rad, app->pal.card_top, app->pal.card_bottom, 0U);
        }
        draw_player_light(app, d, light_r, playhead);
        draw_liquid_glass_edge(app, d, card, rad, app->pal.card_border, 0U);
    } else if (app->glass_drawn) {
        draw_card_over_glass(app, d, card, rad);
        draw_liquid_glass_edge(app, d, card, rad, border_override != 0U ? border_override : app->pal.card_border, 0U);
    } else {
        draw_surface_card(app, d, card, rad, app->pal.card_top, app->pal.card_bottom, border_override, 0U);
    }

    bool frame_morph = app->morph.active &&
                       (app->morph_kind == FARI_MORPH_MODE_SWITCH || app->morph_kind == FARI_MORPH_PILL_RESIZE) &&
                       app->morph.to.height > 0U;
    if (frame_morph) {
        fari_skin_metrics m = fari_skin_metrics_scaled(&app->skin->metrics, app->ui_scale);
        float s = app->ui_scale;
        float layout_w = w;
        float layout_h = (float)app->morph.to.height;
        float bottom_clip_pad = (h + 1.0f < layout_h) ? fminf(m.pad_bottom * 0.5f, 6.0f * s) : 0.0f;
        d->has_frame_clip = true;
        d->frame_clip = (fari_rect){0.0f, 0.0f, w, fmaxf(1.0f, h - bottom_clip_pad)};
        uint16_t fclip = push_clip(d, d->frame_clip);
        uint32_t start_cmd = d->count;
        if (app->mode == FARI_MODE_COMPOSE) {
            draw_compose_ui(app, d, layout_w, layout_h);
        } else if (app->mode == FARI_MODE_PLAYBACK) {
            draw_playback_ui(app, d, layout_w, layout_h, playhead);
        } else if (app->mode == FARI_MODE_NOWPLAYING) {
            draw_nowplaying_ui(app, d, layout_w, layout_h, playhead);
        } else if (app->mode == FARI_MODE_SETTINGS) {
            draw_settings_ui(app, d, layout_w, layout_h);
        }
        if (fclip != 0U) {
            for (uint32_t i = start_cmd; i < d->count; ++i) {
                if (d->cmds[i].clip == 0U) {
                    d->cmds[i].clip = fclip;
                }
            }
        }
        d->has_frame_clip = false;
    } else if (app->mode == FARI_MODE_COMPOSE) {
        draw_compose_ui(app, d, w, h);
    } else if (app->mode == FARI_MODE_PLAYBACK) {
        draw_playback_ui(app, d, w, h, playhead);
    } else if (app->mode == FARI_MODE_NOWPLAYING) {
        draw_nowplaying_ui(app, d, w, h, playhead);
    } else if (app->mode == FARI_MODE_SETTINGS) {
        draw_settings_ui(app, d, w, h);
    }

    /* Subtle corner resize grip indicator in Compose & Customize */
    if (fari_mode_is_resizable(app->mode) && app->theme.skin != FARI_SKIN_LIQUID) {
        fari_rect grip = {w - 9.0f, h - 9.0f, 3.5f, 3.5f};
        push_fill(d, grip, 1.8f, blend_alpha(app->pal.text3, 120U), 0U);
    }
}

/* Asks for the desktop behind a translucent card to be blurred in the card's own outline, so neither its
 * shadow nor its corners blur. Compositors without the protocol fall back to the user's layer rules. */
static void request_card_blur(player_app *app, fari_rect card, float rad) {
    bool translucent = (app->pal.card_top >> 24U) < 255U || (app->pal.card_bottom >> 24U) < 255U;
    ush_layer_blur_shape shape = {
        .rect = {.x = (int32_t)lroundf(card.x), .y = (int32_t)lroundf(card.y), .width = (int32_t)lroundf(card.w),
                 .height = (int32_t)lroundf(card.h)},
        .radius = (int32_t)lroundf(resolve_rad(card, rad)),
    };
    (void)ush_layer_surface_set_blur(app->surface, &shape, translucent ? 1U : 0U);
}

/* The body that build_view_commands left out. The blur request stays for the moment glass is withdrawn. */
static void request_card_glass(player_app *app, fari_rect card, float rad) {
    ush_glass_material material = fari_liquid_glass(app->ui_scale, &app->pal);
    float r = resolve_rad(card, rad);
    ush_glass_shape shape = {
        .x = card.x, .y = card.y, .width = card.w, .height = card.h, .radii = {r, r, r, r}};
    ush_glass glass = {.materials = &material, .material_count = 1U, .shapes = &shape, .shape_count = 1U};
    (void)ush_layer_surface_set_glass(app->surface, app->glass_drawn ? &glass : NULL);
}

static void draw_overlay_frame(player_app *app) {
    if (app->card_blank_until_ms != 0U || app->surface == NULL || !ush_layer_surface_is_configured(app->surface)) {
        return;
    }
    if (app->has_audio && (app->seek_pending || app->mpv_seeking || (!app->paused && !app->eof_reached))) {
        refresh_mpv_state(app);
    }
    picker_step(app);

    if (app->morph.active) {
        refresh_output_metrics(app);
        fari_geom sampled = sample_app_morph(app, mono_ms());
        bool morph_landed = !app->morph.active;
        if (sampled.margin_left != app->geom.margin_left || sampled.margin_top != app->geom.margin_top ||
            sampled.width != app->geom.width || sampled.height != app->geom.height) {
            app->geom = sampled;
            apply_surface_geometry(app, true);
        }
        if (morph_landed) {
            refresh_hover_at_pointer(app);
        }
        app->needs_redraw = true;
    }

    sync_skin_state(app);
    if (!ensure_renderer_ready(app)) {
        return;
    }

    /* This draw presents the pending geometry: the buffer size and the card offset both come from it. */
    ush_layer_geometry next = {0};
    (void)ush_layer_surface_pending_geometry(app->surface, &next);
    uint32_t scale = ush_layer_surface_scale_num(app->surface);
    uint32_t log_w = (next.width > 0U) ? next.width : app->geom.width;
    uint32_t log_h = (next.height > 0U) ? next.height : app->geom.height;

    uint32_t target_pw_u = ush_layer_scale_pixels(log_w, scale);
    uint32_t target_ph_u = ush_layer_scale_pixels(log_h, scale);
    if (target_pw_u == 0U || target_ph_u == 0U) {
        return;
    }

    bool scale_changed = (app->drawn_scale == 0U || scale != app->drawn_scale);
    app->drawn_scale = scale;
    app->drawn_w = log_w;
    app->drawn_h = log_h;

    int target_pw = (int)target_pw_u;
    int target_ph = (int)target_ph_u;
    float scale_x = (target_pw > 0 && log_w > 0U) ? ((float)target_pw / (float)log_w)
                                                  : ((float)scale / (float)USH_LAYER_SCALE_UNIT);
    float scale_y = (target_ph > 0 && log_h > 0U) ? ((float)target_ph / (float)log_h)
                                                  : ((float)scale / (float)USH_LAYER_SCALE_UNIT);
    float max_logical = (log_w >= log_h) ? (float)log_w : (float)log_h;
    float raw_density = (log_w >= log_h) ? scale_x : scale_y;
    float snapped_ts = umber_snap_text_scale(raw_density, max_logical, scale_changed ? 0.0f : app->text_scale);
    if (!(snapped_ts > 0.0f) || !isfinite(snapped_ts)) {
        snapped_ts = (float)scale / (float)USH_LAYER_SCALE_UNIT;
    }
    app->text_scale = snapped_ts;

    float draw_ox = (float)(app->geom.margin_left - next.margins.left);
    float draw_oy = (float)(app->geom.margin_top - next.margins.top);
    float w = (float)app->geom.width;
    float h = (float)app->geom.height;
    if (draw_ox < 0.0f) {
        draw_ox = 0.0f;
    }
    if (draw_oy < 0.0f) {
        draw_oy = 0.0f;
    }
    if (draw_ox + w > (float)log_w) {
        w = fmaxf(1.0f, (float)log_w - draw_ox);
    }
    if (draw_oy + h > (float)log_h) {
        h = fmaxf(1.0f, (float)log_h - draw_oy);
    }

    uint64_t draw_start_ns = mono_ns();

    draw_ctx d = {
        .scale_x = scale_x,
        .scale_y = scale_y,
        .text_scale = snapped_ts,
        .ox = draw_ox,
        .oy = draw_oy,
        .g = app_measure_core(app),
    };
    double frame_playhead = effective_playhead(app);
    build_view_commands(app, &d, w, h, frame_playhead);
    request_card_blur(app, (fari_rect){draw_ox, draw_oy, w, h}, d.card_radius);
    request_card_glass(app, (fari_rect){draw_ox, draw_oy, w, h}, d.card_radius);

    umber_frame frame = {
        .commands = d.cmds,
        .count = d.count,
        .clips = (d.clip_count > 0U) ? d.clips : NULL,
        .clip_count = d.clip_count,
        .lenses = (d.lens_count > 0U) ? d.lenses : NULL,
        .lens_count = d.lens_count,
        .clear = 0x00000000U,
        .materials = (d.material_count > 0U) ? d.materials : NULL,
        .material_count = d.material_count,
        .placements = (d.placement_count > 0U) ? d.placements : NULL,
        .placement_count = d.placement_count,
        .studio = d.has_studio ? &d.studio : NULL,
    };
    if (scale_changed) {
        (void)ush_layer_cpu_target_resize(app->cpu_target, scale);
    }
    bool want_frame_cb =
        overlay_is_animating(app) || (app->mode == FARI_MODE_NOWPLAYING && app->seek_pending) ||
        app->active_action == ACTION_SCRUB_WAVEFORM ||
        app->active_action == ACTION_SLIDER_OPACITY || app->active_action == ACTION_SLIDER_SCALE ||
        app->active_action == ACTION_SLIDER_RADIUS || app->active_action == ACTION_RESIZE_RIGHT ||
        app->active_action == ACTION_RESIZE_BOTTOM || app->active_action == ACTION_RESIZE_CORNER;
    if (want_frame_cb) {
        if (ush_layer_surface_request_frame(app->surface) == USH_OK) {
            app->frame_req_ms = mono_ms();
        }
    }
    /* The dropdown's child surface commits first; the overlay's commit below makes both visible. */
    bool menu_drawn = draw_menu_frame(app, draw_ox, draw_oy);
    ush_layer_cpu_stats before_st = {0};
    ush_layer_cpu_target_stats(app->cpu_target, &before_st);
    bool presented = (ush_layer_cpu_target_draw(app->cpu_target, &frame) == USH_OK);
    ush_layer_cpu_stats after_st = {0};
    ush_layer_cpu_target_stats(app->cpu_target, &after_st);
    if (menu_drawn && (!presented || after_st.frames_drawn == before_st.frames_drawn)) {
        (void)ush_layer_surface_commit(app->surface);
        (void)ush_layer_flush(app->layer);
    }
    if (presented && after_st.frames_drawn == before_st.frames_drawn && want_frame_cb) {
        if (overlay_is_animating(app)) {
            (void)ush_layer_surface_commit(app->surface);
            (void)ush_layer_flush(app->layer);
        } else {
            ush_layer_surface_cancel_frame(app->surface);
            app->frame_req_ms = 0U;
        }
    } else if (!presented && want_frame_cb) {
        ush_layer_surface_cancel_frame(app->surface);
        app->frame_req_ms = 0U;
    }
    if (presented) {
        app->last_frame_ms = (double)(mono_ns() - draw_start_ns) / 1e6;
    }
    if (presented && app->skin_switch.pending) {
        double ms = (double)(mono_ns() - app->skin_switch.request_ns) / 1e6;
        app->last_skin_switch_ms = ms;
        log_skin_switch(&app->trace, &app->skin_switch, ms);
        app->skin_switch.pending = false;
    }
    if (presented && app->trace.pending && app->trace.log_path != NULL) {
        log_first_frame(&app->trace, app->mode);
        app->trace.pending = false;
    }
    if (presented && app->need_daemon_warm) {
        app->need_daemon_warm = false;
        maybe_warm_kokoro_daemon(app);
    }
    uint64_t now_ms = mono_ms();
    bool catalog_reloaded = false;
    if (presented && app->settings_writer.pid <= 0 && app->settings_writer.count == 0U &&
        (!app->refresh.started_once || (now_ms - app->last_catalog_refresh_ms) >= 30000U)) {
        app->last_catalog_refresh_ms = now_ms;
        catalog_reloaded = start_catalog_refresh(app, false);
    }
    ush_layer_surface_clear_dirty(app->surface);
    app->needs_redraw = !presented || catalog_reloaded;
    app->last_drawn_time_pos = frame_playhead;
    app->last_drawn_paused = app->paused;
    app->last_drawn_eof = playback_at_end(app);
    app->last_drawn_peaks = app->has_audio ? pcm_stream_peak_count(&app->stream) : 0U;
    app->last_drawn_notice_active = fari_notice_is_active(&app->notice, now_ms);
}

static void close_overlay_ui(player_app *app) {
    scroll_offer_end(app);
    ush_portal_close(app->portal);
    app->portal = NULL;
    if (app->menu_target != NULL) {
        ush_layer_cpu_target_close(app->menu_target);
        app->menu_target = NULL;
    }
    if (app->menu_surface != NULL) {
        ush_layer_surface_close(app->menu_surface);
        app->menu_surface = NULL;
    }
    free(app->menu_ctx);
    app->menu_ctx = NULL;
    app->menu_drawn_scale = 0U;
    app->picker_open = false;
    app->picker_t = 0.0f;
    app->picker_anim_active = false;
    app->picker_layout = (fari_picker_layout){0};
    ush_layer_cpu_target_close(app->cpu_target);
    app->cpu_target = NULL;
    ush_layer_surface_close(app->surface);
    app->surface = NULL;
    ush_layer_close(app->layer);
    app->layer = NULL;
}

static bool parse_offscreen_size(const char *spec, uint32_t *out_w, uint32_t *out_h) {
    if (spec == NULL || spec[0] == '\0' || out_w == NULL || out_h == NULL) {
        return false;
    }
    char *sep = NULL;
    errno = 0;
    unsigned long w = strtoul(spec, &sep, 10);
    if (errno != 0 || sep == spec || (*sep != 'x' && *sep != 'X')) {
        return false;
    }
    char *endp = NULL;
    unsigned long h = strtoul(sep + 1, &endp, 10);
    if (errno != 0 || endp == sep + 1 || *endp != '\0') {
        return false;
    }
    if (w == 0UL || h == 0UL || w > 8192UL || h > 8192UL) {
        return false;
    }
    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return true;
}

static bool parse_offscreen_scale(const char *spec, float *out_scale) {
    if (spec == NULL || spec[0] == '\0' || out_scale == NULL) {
        return false;
    }
    char *endp = NULL;
    errno = 0;
    double val = strtod(spec, &endp);
    if (errno != 0 || endp == spec || *endp != '\0' || !isfinite(val) || val < 0.25 || val > 4.0) {
        return false;
    }
    *out_scale = (float)val;
    return true;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

static bool parse_hex_colour(const char *spec, uint32_t *out_rgba) {
    if (spec == NULL || spec[0] != '#' || out_rgba == NULL) {
        return false;
    }
    size_t len = strlen(spec);
    if (len != 7U && len != 9U) {
        return false;
    }
    uint8_t ch[4] = {0U, 0U, 0U, 0xFFU};
    size_t pairs = (len - 1U) / 2U;
    for (size_t i = 0U; i < pairs; ++i) {
        int hi = hex_nibble(spec[1U + i * 2U]);
        int lo = hex_nibble(spec[2U + i * 2U]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        ch[i] = (uint8_t)((hi << 4) | lo);
    }
    *out_rgba = pack_ui_rgba(ch[0], ch[1], ch[2], ch[3]);
    return true;
}

static void close_offscreen_renderer(player_app *app) {
    if (app == NULL) {
        return;
    }
    if (app->offscreen.enabled) {
        widget_release(&app->widget);
        spoken_reset(&app->spoken);
    }
    umber_cpu_close(app->offscreen.cpu);
    app->offscreen.cpu = NULL;
    umber_close(app->offscreen.measure);
    app->offscreen.measure = NULL;
    free(app->offscreen.bg_rgba);
    app->offscreen.bg_rgba = NULL;
    app->offscreen.bg_w = 0;
    app->offscreen.bg_h = 0;
    app->offscreen.bg_uploaded = false;
    app->offscreen.loaded_skin = -1;
}

static bool init_offscreen_backdrop(player_app *app, const char *spec, char *err, size_t err_cap) {
    if (spec == NULL || spec[0] == '\0') {
        app->offscreen.bg_kind = OFFSCREEN_BG_GRADIENT;
        return true;
    }
    if (spec[0] == '#') {
        uint32_t col = 0U;
        if (!parse_hex_colour(spec, &col)) {
            snprintf(err, err_cap, "invalid backdrop colour '%s' (expected #RRGGBB)", spec);
            return false;
        }
        app->offscreen.bg_kind = OFFSCREEN_BG_SOLID;
        app->offscreen.bg_colour = col;
        return true;
    }
    ush_image img = {0};
    ush_status st = ush_image_decode_file(spec, NULL, &img);
    if (st != USH_OK || img.rgba == NULL || img.width == 0U || img.height == 0U || img.width > 16384U ||
        img.height > 16384U) {
        ush_image_deinit(&img);
        snprintf(err, err_cap, "cannot load backdrop image '%s'", spec);
        return false;
    }
    size_t bytes = (size_t)img.width * (size_t)img.height * 4U;
    uint8_t *copy = malloc(bytes);
    if (copy == NULL) {
        ush_image_deinit(&img);
        snprintf(err, err_cap, "out of memory allocating backdrop");
        return false;
    }
    memcpy(copy, img.rgba, bytes);
    app->offscreen.bg_kind = OFFSCREEN_BG_IMAGE;
    snprintf(app->offscreen.bg_image_path, sizeof app->offscreen.bg_image_path, "%s", spec);
    free(app->offscreen.bg_rgba);
    app->offscreen.bg_rgba = copy;
    app->offscreen.bg_w = (int)img.width;
    app->offscreen.bg_h = (int)img.height;
    app->offscreen.bg_uploaded = false;
    ush_image_deinit(&img);
    return true;
}

static bool ensure_offscreen_renderer_ready(player_app *app, char *err, size_t err_cap) {
    if (app->offscreen.cpu != NULL && app->offscreen.measure != NULL &&
        app->offscreen.loaded_skin == (int)app->theme.skin) {
        return true;
    }
    umber_cpu_close(app->offscreen.cpu);
    app->offscreen.cpu = NULL;
    umber_close(app->offscreen.measure);
    app->offscreen.measure = NULL;
    app->offscreen.bg_uploaded = false;

    build_skin_face_set(app);
    const umber_face *faces = (app->skin_faces.count > 0U) ? app->skin_faces.faces : NULL;
    int face_count = (int)app->skin_faces.count;
    char why[256] = "";
    umber_cpu *cpu = umber_cpu_open(faces, face_count, why, sizeof why);
    if (cpu == NULL && faces != NULL) {
        cpu = umber_cpu_open(NULL, 0, why, sizeof why);
    }
    if (cpu == NULL) {
        snprintf(err, err_cap, "umber_cpu_open failed: %s", why[0] != '\0' ? why : "unknown");
        return false;
    }
    umber *measure = umber_open(NULL, faces, face_count, why, sizeof why);
    if (measure == NULL && faces != NULL) {
        measure = umber_open(NULL, NULL, 0, why, sizeof why);
    }
    if (measure == NULL) {
        umber_cpu_close(cpu);
        snprintf(err, err_cap, "umber_open measure core failed: %s", why[0] != '\0' ? why : "unknown");
        return false;
    }
    umber_cpu_set_text_quarter(cpu, true);
    umber_set_text_quarter(measure, true);
    app->offscreen.cpu = cpu;
    app->offscreen.measure = measure;
    app->offscreen.loaded_skin = (int)app->theme.skin;
    return true;
}

static void offscreen_update_text_scale(player_app *app, int *out_pw, int *out_ph, float *out_sx, float *out_sy,
                                        float *out_ts) {
    uint32_t log_w = (app->offscreen.width > 0U) ? app->offscreen.width : 1U;
    uint32_t log_h = (app->offscreen.height > 0U) ? app->offscreen.height : 1U;
    float sc = (app->offscreen.scale > 0.0f && isfinite(app->offscreen.scale)) ? app->offscreen.scale : 1.0f;
    long pw_l = lroundf((float)log_w * sc);
    long ph_l = lroundf((float)log_h * sc);
    int pw = (pw_l < 1L) ? 1 : (int)pw_l;
    int ph = (ph_l < 1L) ? 1 : (int)ph_l;
    float sx = (float)pw / (float)log_w;
    float sy = (float)ph / (float)log_h;
    float max_logical = (log_w >= log_h) ? (float)log_w : (float)log_h;
    float raw_density = (log_w >= log_h) ? sx : sy;
    float ts = umber_snap_text_scale(raw_density, max_logical, 0.0f);
    if (!(ts > 0.0f) || !isfinite(ts)) {
        ts = sc;
    }
    app->text_scale = ts;
    if (out_pw != NULL) {
        *out_pw = pw;
    }
    if (out_ph != NULL) {
        *out_ph = ph;
    }
    if (out_sx != NULL) {
        *out_sx = sx;
    }
    if (out_sy != NULL) {
        *out_sy = sy;
    }
    if (out_ts != NULL) {
        *out_ts = ts;
    }
}

static void settle_offscreen_state(player_app *app, bool settle) {
    if (settle) {
        finish_morph(app);
        if (app->picker_anim_active) {
            app->picker_t = app->picker_t_to;
            app->picker_anim_active = false;
            if (app->picker_t <= 0.0f && !app->picker_open) {
                app->picker_layout = (fari_picker_layout){0};
            }
        }
        step_compose_text_hint(app, mono_ms(), true);
    } else {
        picker_step(app);
        if (app->morph.active) {
            refresh_output_metrics(app);
            fari_geom sampled = sample_app_morph(app, mono_ms());
            if (sampled.margin_left != app->geom.margin_left || sampled.margin_top != app->geom.margin_top ||
                sampled.width != app->geom.width || sampled.height != app->geom.height) {
                app->geom = sampled;
                apply_surface_geometry(app, true);
            }
        }
    }
}

static bool offscreen_render_and_save(player_app *app, const char *path, bool settle, int *out_w, int *out_h,
                                      char *err, size_t err_cap) {
    if (app == NULL || !app->offscreen.enabled || path == NULL || path[0] == '\0') {
        snprintf(err, err_cap, "invalid offscreen dump request");
        return false;
    }
    settle_offscreen_state(app, settle);
    sync_skin_state(app);
    if (!ensure_offscreen_renderer_ready(app, err, err_cap)) {
        return false;
    }

    int pw = 0;
    int ph = 0;
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float snapped_ts = 1.0f;
    offscreen_update_text_scale(app, &pw, &ph, &scale_x, &scale_y, &snapped_ts);
    if ((size_t)pw > SIZE_MAX / 4U / (size_t)ph) {
        snprintf(err, err_cap, "offscreen target dimensions overflow (%dx%d)", pw, ph);
        return false;
    }

    draw_ctx *d = calloc(1U, sizeof *d);
    uint8_t *rgba = calloc((size_t)pw * (size_t)ph * 4U, 1U);
    if (d == NULL || rgba == NULL) {
        free(d);
        free(rgba);
        snprintf(err, err_cap, "out of memory allocating offscreen frame");
        return false;
    }

    uint64_t draw_start_ns = mono_ns();
    d->scale_x = scale_x;
    d->scale_y = scale_y;
    d->text_scale = snapped_ts;
    d->ox = 0.0f;
    d->oy = 0.0f;
    d->g = app_measure_core(app);

    /* Draw the configured backdrop across the full offscreen canvas before the card and shadow. */
    if (app->offscreen.bg_kind == OFFSCREEN_BG_IMAGE && app->offscreen.bg_rgba != NULL) {
        if (!app->offscreen.bg_uploaded) {
            if (!umber_cpu_set_image_ex(app->offscreen.cpu, (uint32_t)BACKDROP_SLOT, app->offscreen.bg_w,
                                        app->offscreen.bg_h, app->offscreen.bg_rgba, 0U)) {
                free(d);
                free(rgba);
                snprintf(err, err_cap, "failed to upload backdrop image");
                return false;
            }
            app->offscreen.bg_uploaded = true;
        }
        d->cmds[d->count++] = (umber_command){
            .kind = UMBER_IMAGE,
            .x = 0.0f,
            .y = 0.0f,
            .w = (float)pw,
            .h = (float)ph,
            .colour = 0xFFFFFFFFU,
            .ref = (uint32_t)BACKDROP_SLOT,
        };
    } else if (app->offscreen.bg_kind == OFFSCREEN_BG_SOLID) {
        d->cmds[d->count++] = (umber_command){
            .kind = UMBER_FILL,
            .x = 0.0f,
            .y = 0.0f,
            .w = (float)pw,
            .h = (float)ph,
            .colour = app->offscreen.bg_colour,
        };
    } else {
        d->cmds[d->count++] = (umber_command){
            .kind = UMBER_GRADIENT,
            .x = 0.0f,
            .y = 0.0f,
            .w = (float)pw,
            .h = (float)ph,
            .colour = pack_ui_rgba(0x7EU, 0x82U, 0x88U, 0xFFU),
            .colour2 = pack_ui_rgba(0x52U, 0x56U, 0x5CU, 0xFFU),
            .p = {135.0f, 0.0f, 0.0f, 0.0f},
        };
    }

    d->ox = (float)app->geom.margin_left;
    d->oy = (float)app->geom.margin_top;
    app->offscreen.settle_animations = settle;
    double frame_playhead = effective_playhead(app);
    if (!app->capture_hidden_for_shot && app->card_blank_until_ms == 0U) {
        build_view_commands(app, d, (float)app->geom.width, (float)app->geom.height, frame_playhead);
    }
    if (app->scroll.floating) {
        d->ox = (float)app->scroll.button.x;
        d->oy = (float)app->scroll.button.y;
        scroll_float_draw(app, d, (float)app->scroll.button.w, (float)app->scroll.button.h);
    }
    app->offscreen.settle_animations = false;

    umber_frame frame = {
        .commands = d->cmds,
        .count = d->count,
        .clips = (d->clip_count > 0U) ? d->clips : NULL,
        .clip_count = d->clip_count,
        .lenses = (d->lens_count > 0U) ? d->lenses : NULL,
        .lens_count = d->lens_count,
        .clear = 0x00000000U,
        .materials = (d->material_count > 0U) ? d->materials : NULL,
        .material_count = d->material_count,
        .placements = (d->placement_count > 0U) ? d->placements : NULL,
        .placement_count = d->placement_count,
        .studio = d->has_studio ? &d->studio : NULL,
    };

    if (!umber_cpu_draw(app->offscreen.cpu, &frame, rgba, pw, ph)) {
        free(d);
        free(rgba);
        snprintf(err, err_cap, "umber_cpu_draw failed");
        return false;
    }
    ush_status saved = ush_host_save_png(NULL, rgba, pw, ph, path);
    free(d);
    free(rgba);
    if (saved != USH_OK) {
        snprintf(err, err_cap, "failed to write PNG '%s'", path);
        return false;
    }

    app->last_frame_ms = (double)(mono_ns() - draw_start_ns) / 1e6;
    app->offscreen.frames_drawn += 1U;
    app->needs_redraw = false;
    app->last_drawn_time_pos = frame_playhead;
    app->last_drawn_paused = app->paused;
    app->last_drawn_eof = playback_at_end(app);
    app->last_drawn_peaks = app->has_audio ? pcm_stream_peak_count(&app->stream) : 0U;
    if (out_w != NULL) {
        *out_w = pw;
    }
    if (out_h != NULL) {
        *out_h = ph;
    }
    return true;
}

/* Loads optional FARIPCM1 audio from stdin into pcm_stream without opening libmpv. */
static void init_offscreen_playback_from_stdin(player_app *app) {
    if (isatty(STDIN_FILENO)) {
        return;
    }
    uint32_t rate = 24000U;
    uint16_t ch = 1U;
    uint16_t width = 2U;
    if (!pcm_stream_read_header_fd(STDIN_FILENO, &rate, &ch, &width, NULL)) {
        return;
    }
    if (!pcm_stream_init(&app->stream, rate, ch, width, (size_t)FARI_PCM_DEFAULT_CAP_BYTES)) {
        return;
    }
    pcm_stream_pump_fd(&app->stream, STDIN_FILENO);
    app->has_audio = true;
    app->paused = false;
    app->eof_reached = false;
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    app->time_pos = (buffered > 0.0) ? (buffered * 0.35) : 0.0;
}

static int run_headless_self_check(player_app *app) {
    fari_ui_state_load(&app->state_store);
    load_app_catalog(app);

    size_t font_count = 0U;
    if (ensure_font_list(&app->font_cache)) {
        font_count = app->font_cache.count;
    }

    ush_text_area *ta = NULL;
    if (ush_text_area_open(&ta) != USH_OK || ta == NULL) {
        fprintf(stderr, "fari-ui: ush_text_area_open failed\n");
        return 1;
    }
    bool changed = false;
    (void)ush_text_area_insert_utf8(ta, "headless check", 14U, 0U, 360.0f, 120.0f, NULL, &changed);
    ush_text_area_close(ta);

    fari_geom pill_1080 = fari_default_geometry(FARI_MODE_PLAYBACK, 1920U, 1080U);
    fari_geom compose_1080 = fari_default_geometry(FARI_MODE_COMPOSE, 1920U, 1080U);
    fari_geom custom_1080 = fari_default_geometry(FARI_MODE_SETTINGS, 1920U, 1080U);
    fari_geom compose_tiny = fari_clamp_geometry(FARI_MODE_COMPOSE,
                                                 (fari_geom){.margin_left = -50, .margin_top = 999, .width = 900U, .height = 800U},
                                                 400U, 300U);

    const fari_route_item *sel = current_route_item(app);
    printf("{\"ok\": true, \"routes\": %zu, \"selected\": \"%s\", \"fonts\": %zu, "
           "\"theme\": {\"mode\": \"%s\", \"dark\": %s, \"opacity\": %.2f, \"scale\": %.2f, \"radius\": %.1f}, "
           "\"geometry\": {"
           "\"playback_1080p\": [%d, %d, %u, %u], "
           "\"compose_1080p\": [%d, %d, %u, %u], "
           "\"customize_1080p\": [%d, %d, %u, %u], "
           "\"compose_400x300_clamped\": [%d, %d, %u, %u]"
           "}}\n",
           app->catalog.count, (sel != NULL) ? sel->id : "local:kokoro", font_count,
           player_theme_mode_name(app->theme.theme_mode), app->theme.dark_theme ? "true" : "false",
           app->theme.opacity, app->theme.scale, app->theme.corner_radius, pill_1080.margin_left, pill_1080.margin_top,
           pill_1080.width, pill_1080.height, compose_1080.margin_left, compose_1080.margin_top, compose_1080.width,
           compose_1080.height, custom_1080.margin_left, custom_1080.margin_top, custom_1080.width,
           custom_1080.height, compose_tiny.margin_left, compose_tiny.margin_top, compose_tiny.width,
           compose_tiny.height);
    return 0;
}

static void on_mpv_wakeup(void *ctx) {
    int fd = *(int *)ctx;
    if (fd >= 0) {
        uint8_t b = 1U;
        ssize_t r = write(fd, &b, 1U);
        (void)r;
    }
}

static const char *node_string(const mpv_node *map, const char *key) {
    if (map->format == MPV_FORMAT_NODE_MAP) {
        const mpv_node_list *items = map->u.list;
        for (int i = 0; i < items->num; ++i) {
            if (strcmp(items->keys[i], key) == 0 && items->values[i].format == MPV_FORMAT_STRING) {
                return items->values[i].u.string;
            }
        }
    }
    return "";
}

static bool read_sinks(mpv_api *api, mpv_handle *player, sink_list *list, const char *preferred) {
    mpv_node devices = {0};
    bool found = false;
    if (list != NULL) {
        list->count = 0U;
    }
    if (api->get_property(player, "audio-device-list", MPV_FORMAT_NODE, &devices) < 0) {
        return false;
    }
    if (devices.format == MPV_FORMAT_NODE_ARRAY) {
        const mpv_node_list *items = devices.u.list;
        for (int i = 0; i < items->num; ++i) {
            const mpv_node *entry = &items->values[i];
            const char *name = node_string(entry, "name");
            if (strncmp(name, "pipewire/", 9U) != 0 || name[9] == '\0' || strlen(name) >= sizeof list->items[0].id) {
                continue;
            }
            bool selected = strcmp(preferred, name) == 0;
            found |= selected;
            if (list != NULL && (list->count < MAX_SINKS || selected)) {
                size_t index = list->count < MAX_SINKS ? list->count++ : MAX_SINKS - 1U;
                sink_item *item = &list->items[index];
                const char *description = node_string(entry, "description");
                snprintf(item->id, sizeof item->id, "%s", name);
                snprintf(item->label, sizeof item->label, "%s", *description ? description : name + 9);
            }
        }
    }
    api->free_node_contents(&devices);
    return found;
}

static void route_playback(player_app *app) {
    char *preferred = app->state_store.preferred_sink;
    bool available = preferred[0] != '\0' && read_sinks(&app->mpv_lib, app->mpv, NULL, preferred);
    if (available == app->using_preferred) {
        return;
    }
    char automatic[] = "auto";
    char *target = available ? preferred : automatic;
    if (app->mpv_lib.set_property(app->mpv, "audio-device", MPV_FORMAT_STRING, &target) >= 0) {
        app->using_preferred = available;
        if (!available) {
            fari_notice_set(&app->notice, "Output offline. Using system default.", mono_ms());
        }
    }
}

static void close_sink_picker(sink_picker *picker) {
    if (picker->player != NULL) {
        picker->api.set_wakeup_callback(picker->player, NULL, NULL);
        picker->api.terminate_destroy(picker->player);
        picker->player = NULL;
    }
    close_fd_slot(&picker->wake[0]);
    close_fd_slot(&picker->wake[1]);
    unload_mpv(&picker->api);
    picker->active = false;
    picker->list.count = 0U;
}

static void poll_sink_picker(player_app *app) {
    sink_picker *picker = &app->picker_audio;
    if (app->mode != FARI_MODE_SETTINGS || app->settings_tab != FARI_SETTINGS_TAB_OUTPUT ||
        (!app->mapped && !app->offscreen.enabled)) {
        if (picker->active) {
            close_sink_picker(picker);
        }
        return;
    }
    if (!picker->active) {
        picker->active = true;
        if (!ensure_mpv_loaded(&picker->api) || pipe2(picker->wake, O_CLOEXEC | O_NONBLOCK) < 0) {
            return;
        }
        picker->player = picker->api.create();
        if (picker->player == NULL || picker->api.initialize(picker->player) < 0) {
            close_sink_picker(picker);
            picker->active = true;
            return;
        }
        picker->api.set_wakeup_callback(picker->player, on_mpv_wakeup, &picker->wake[1]);
        (void)picker->api.observe_property(picker->player, 1U, "audio-device-list", MPV_FORMAT_NONE);
    }
    if (picker->player == NULL) {
        return;
    }
    uint8_t drain[64];
    while (read(picker->wake[0], drain, sizeof drain) > 0) {
    }
    for (;;) {
        mpv_event *ev = picker->api.wait_event(picker->player, 0.0);
        if (ev == NULL || ev->event_id == MPV_EVENT_NONE) {
            break;
        }
        if (ev->event_id == MPV_EVENT_PROPERTY_CHANGE) {
            (void)read_sinks(&picker->api, picker->player, &picker->list, app->state_store.preferred_sink);
            app->needs_redraw = true;
        }
    }
}

static void drain_mpv_events(player_app *app) {
    if (app->mpv_wake_pipe[0] >= 0) {
        uint8_t drain[64];
        while (read(app->mpv_wake_pipe[0], drain, sizeof drain) > 0) {
        }
    }
    if (app->mpv == NULL || app->mpv_lib.wait_event == NULL) {
        return;
    }
    bool changed = false;
    for (;;) {
        mpv_event *ev = app->mpv_lib.wait_event(app->mpv, 0.0);
        if (ev == NULL || ev->event_id == MPV_EVENT_NONE) {
            break;
        }
        if (ev->event_id == MPV_EVENT_PROPERTY_CHANGE && ev->reply_userdata == 5U) {
            route_playback(app);
        }
        if (ev->event_id == MPV_EVENT_END_FILE && ev->data != NULL) {
            const mpv_event_end_file *end = ev->data;
            if (end->reason == MPV_END_FILE_REASON_ERROR && end->error == MPV_ERROR_AO_INIT_FAILED) {
                stop_supervised_job(app);
                teardown_playback_pipeline(app);
                if (!app->overlay_mode && !app->offscreen.enabled) {
                    fprintf(stderr, "fari-ui: no shared audio output available\n");
                    app->output_failed = true;
                    app->quit = true;
                    return;
                }
                set_job_error(app, FARI_JOB_FAILED, "AudioOutput",
                              "No shared audio output. Check the system output and retry.");
                return;
            }
        }
        if (ev->event_id == MPV_EVENT_SHUTDOWN) {
            app->quit = true;
            break;
        }
        if (ev->event_id == MPV_EVENT_PROPERTY_CHANGE || ev->event_id == MPV_EVENT_END_FILE ||
            ev->event_id == MPV_EVENT_PLAYBACK_RESTART || ev->event_id == MPV_EVENT_SEEK) {
            changed = true;
        }
    }
    if (changed) {
        refresh_mpv_state(app);
        app->needs_redraw = true;
    }
}

static void teardown_playback_pipeline(player_app *app) {
    bool had_mpv = (app->mpv != NULL || app->mpv_lib.handle != NULL);
    if (app->has_audio) {
        pcm_stream_cancel(&app->stream);
        if (app->mpv != NULL) {
            if (app->mpv_lib.set_wakeup_callback != NULL) {
                app->mpv_lib.set_wakeup_callback(app->mpv, NULL, NULL);
            }
            if (app->mpv_lib.terminate_destroy != NULL) {
                app->mpv_lib.terminate_destroy(app->mpv);
            }
            app->mpv = NULL;
        }
        close_fd_slot(&app->mpv_wake_pipe[0]);
        close_fd_slot(&app->mpv_wake_pipe[1]);
        if (app->pump_running) {
            pthread_join(app->pump_thread, NULL);
            app->pump_running = false;
        }
        pcm_stream_deinit(&app->stream);
        app->has_audio = false;
        app->paused = false;
        app->eof_reached = false;
        app->mpv_seeking = false;
        app->seek_pending = false;
        app->seek_target = 0.0;
        app->seek_sent_mono = 0.0;
        app->time_pos = 0.0;
        app->time_pos_anchor = 0.0;
        app->time_pos_anchor_mono = 0.0;
        app->eof_since = 0.0;
    } else {
        close_fd_slot(&app->mpv_wake_pipe[0]);
        close_fd_slot(&app->mpv_wake_pipe[1]);
    }
    unload_mpv(&app->mpv_lib);
    if (had_mpv) {
        (void)malloc_trim(0);
    }
}

static bool init_playback_from_fd(player_app *app, int fd, bool close_fd) {
    if (!ensure_mpv_loaded(&app->mpv_lib)) {
        if (close_fd && fd >= 0) {
            close(fd);
        }
        return false;
    }
    uint32_t rate = 24000U;
    uint16_t ch = 1U;
    uint16_t width = 2U;
    if (!pcm_stream_read_header_fd(fd, &rate, &ch, &width, NULL)) {
        if (close_fd && fd >= 0) {
            close(fd);
        }
        unload_mpv(&app->mpv_lib);
        (void)malloc_trim(0);
        return false;
    }
    if (!pcm_stream_init(&app->stream, rate, ch, width, (size_t)FARI_PCM_DEFAULT_CAP_BYTES)) {
        if (close_fd && fd >= 0) {
            close(fd);
        }
        unload_mpv(&app->mpv_lib);
        (void)malloc_trim(0);
        return false;
    }
    app->has_audio = true;

    pump_args *pa = calloc(1, sizeof *pa);
    if (pa == NULL) {
        pcm_stream_deinit(&app->stream);
        app->has_audio = false;
        if (close_fd && fd >= 0) {
            close(fd);
        }
        return false;
    }
    pa->stream = &app->stream;
    pa->fd = fd;
    pa->close_fd = close_fd;

    if (pthread_create(&app->pump_thread, NULL, pump_thread_main, pa) != 0) {
        free(pa);
        pcm_stream_deinit(&app->stream);
        app->has_audio = false;
        if (close_fd && fd >= 0) {
            close(fd);
        }
        return false;
    }
    app->pump_running = true;

    app->mpv = app->mpv_lib.create();
    if (app->mpv == NULL) {
        teardown_playback_pipeline(app);
        return false;
    }

    char rate_str[32];
    char speed_str[32];
    snprintf(rate_str, sizeof rate_str, "%u", rate);
    snprintf(speed_str, sizeof speed_str, "%.3f", app->speed);

    app->mpv_lib.set_option_string(app->mpv, "terminal", "no");
    app->mpv_lib.set_option_string(app->mpv, "video", "no");
    app->mpv_lib.set_option_string(app->mpv, "demuxer", "rawaudio");
    app->mpv_lib.set_option_string(app->mpv, "demuxer-rawaudio-format", "s16le");
    app->mpv_lib.set_option_string(app->mpv, "demuxer-rawaudio-channels", "1");
    app->mpv_lib.set_option_string(app->mpv, "demuxer-rawaudio-rate", rate_str);
    app->mpv_lib.set_option_string(app->mpv, "audio-pitch-correction", "yes");
    app->mpv_lib.set_option_string(app->mpv, "speed", speed_str);
    app->mpv_lib.set_option_string(app->mpv, "keep-open",
                                   (app->linger_forever || app->linger_seconds > 0.0) ? "yes" : "no");
    if (app->audio_device != NULL) {
        app->mpv_lib.set_option_string(app->mpv, "ao", app->audio_device);
    } else {
        app->mpv_lib.set_option_string(app->mpv, "ao", "pipewire,pulse");
    }

    if (app->mpv_lib.initialize(app->mpv) < 0 ||
        app->mpv_lib.stream_cb_add_ro(app->mpv, "faripcm", &app->stream, cb_open) < 0) {
        teardown_playback_pipeline(app);
        return false;
    }

    if (pipe2(app->mpv_wake_pipe, O_CLOEXEC | O_NONBLOCK) == 0) {
        app->mpv_lib.set_wakeup_callback(app->mpv, on_mpv_wakeup, &app->mpv_wake_pipe[1]);
    }
    (void)app->mpv_lib.observe_property(app->mpv, 1U, "eof-reached", MPV_FORMAT_FLAG);
    (void)app->mpv_lib.observe_property(app->mpv, 2U, "pause", MPV_FORMAT_FLAG);
    (void)app->mpv_lib.observe_property(app->mpv, 3U, "speed", MPV_FORMAT_DOUBLE);
    (void)app->mpv_lib.observe_property(app->mpv, 4U, "seeking", MPV_FORMAT_FLAG);

    app->using_preferred = false;
    if (app->audio_device == NULL && app->state_store.preferred_sink[0] != '\0') {
        route_playback(app);
        if (!app->using_preferred) {
            fari_notice_set(&app->notice, "Preferred output unavailable. Using system default.", mono_ms());
        }
        (void)app->mpv_lib.observe_property(app->mpv, 5U, "audio-device-list", MPV_FORMAT_NONE);
    }
    const char *load_cmd[] = {"loadfile", "faripcm://live", NULL};
    app->mpv_lib.command(app->mpv, load_cmd);
    return true;
}

static bool init_playback_pipeline(player_app *app) {
    if (!init_playback_from_fd(app, STDIN_FILENO, false)) {
        fprintf(stderr, "fari-ui: missing or invalid FARIPCM1 header on stdin\n");
        return false;
    }
    return true;
}

/* The next route whose accents a visible control needs and nobody has asked for yet. */
static const char *wanted_accent_route(const player_app *app) {
    bool settings = app->mode == FARI_MODE_SETTINGS && app->settings_tab == FARI_SETTINGS_TAB_SPEECH &&
                    app->settings_sub == FARI_SETTINGS_SUB_NONE &&
                    (app->catalog.voice_prefs.accent.present || app->catalog.voice_prefs.has_accents);
    bool compose = app->mode == FARI_MODE_COMPOSE && (app->steer_open || reading_voice_set(app));
    if (!settings && !compose) {
        return NULL;
    }
    if (route_accents(app, compose_route(app)) == NULL) {
        return compose_route(app);
    }
    const fari_cast_family *fam =
        (settings && app->show_per_model) ? fari_cast_active_family(&app->catalog, app->per_model_family) : NULL;
    const char *route = (fam != NULL) ? family_route(app, fam->id) : NULL;
    return (route != NULL && route_accents(app, route) == NULL) ? route : NULL;
}

static void poll_accents(player_app *app) {
    accent_cache *a = &app->accents;
    fari_capture_state st = fari_capture_poll(&a->fetch);
    if (st == FARI_CAPTURE_DONE || st == FARI_CAPTURE_FAILED) {
        fari_accent_list list = {0};
        if (st == FARI_CAPTURE_DONE && fari_accents_parse_json(a->fetch.buf, &list)) {
            snprintf(list.route, sizeof list.route, "%s", a->fetch_route);
            a->lists[a->next] = list;
            a->next = (a->next + 1U) % (size_t)ACCENT_LIST_SLOTS;
            a->count += (a->count < (size_t)ACCENT_LIST_SLOTS) ? 1U : 0U;
            app->needs_redraw = true;
        } else {
            a->failed_ms = mono_ms();
        }
        fari_capture_stop(&a->fetch);
    }
    bool shown = app->mapped || app->offscreen.enabled;
    if (st == FARI_CAPTURE_RUNNING || !shown ||
        (a->failed_ms > 0U && mono_ms() < a->failed_ms + (uint64_t)ACCENT_RETRY_MS)) {
        return;
    }
    const char *route = wanted_accent_route(app);
    if (route == NULL || route[0] == '\0') {
        return;
    }
    snprintf(a->fetch_route, sizeof a->fetch_route, "%s", route);
    char bin[256];
    snprintf(bin, sizeof bin, "%s", fari_cli_bin());
    char verb[] = "voices";
    char arg_route[] = "--route";
    char arg_json[] = "--json";
    char *argv[] = {bin, verb, arg_route, a->fetch_route, arg_json, NULL};
    if (!fari_capture_start(&a->fetch, argv)) {
        a->failed_ms = mono_ms();
    }
}

static void poll_text_reader(player_app *app) {
    text_reader_row *r = &app->text_reader;
    bool open = app->mode == FARI_MODE_SETTINGS && (app->mapped || app->offscreen.enabled);
    r->wanted = open && (r->wanted || !r->was_open);
    r->was_open = open;
    fari_capture_state st = fari_capture_poll(&r->fetch);
    if (st == FARI_CAPTURE_DONE || st == FARI_CAPTURE_FAILED) {
        r->failed = st == FARI_CAPTURE_FAILED || !fari_text_reader_parse_json(r->fetch.buf, &r->info);
        fari_capture_stop(&r->fetch);
        app->needs_redraw = true;
    }
    if (!r->wanted || st == FARI_CAPTURE_RUNNING) {
        return;
    }
    r->wanted = false;
    r->asked_ms = mono_ms();
    char bin[256];
    snprintf(bin, sizeof bin, "%s", fari_cli_bin());
    char verb[] = "region";
    char what[] = "reader";
    char arg_json[] = "--json";
    char *argv[] = {bin, verb, what, arg_json, NULL};
    r->failed = !fari_capture_start(&r->fetch, argv);
}

int main(int argc, char **argv) {
    player_app app = {
        .mpv_wake_pipe = {-1, -1},
        .picker_audio = {.wake = {-1, -1}},
        .ipc_fd = -1,
        .ipc_lock_fd = -1,
        .job = {.pid = -1, .status_fd = -1, .pcm_fd = -1, .stderr_fd = -1, .capture_ack_fd = -1},
        .capture.job = {.pid = -1, .status_fd = -1, .pcm_fd = -1, .stderr_fd = -1, .capture_ack_fd = -1},
        .refresh = {.pid = -1, .fd = -1},
        .settings_writer = {.pid = -1, .stderr_fd = -1},
        .voice_preview = {.pid = -1, .stderr_fd = -1},
        .providers = {.pid = -1, .stdout_fd = -1, .stderr_fd = -1},
        .key_browse = {{.pid = -1, .stdout_fd = -1, .stderr_fd = -1}, {.pid = -1, .stdout_fd = -1, .stderr_fd = -1}},
        .key_action = {.pid = -1, .stdin_fd = -1, .stdout_fd = -1, .stderr_fd = -1},
        .settings_key_idx = -1,
        .storage = {.pid = -1, .stdout_fd = -1, .stderr_fd = -1},
        .recent_fetch = {.pid = -1, .stdout_fd = -1, .stderr_fd = -1},
        .recent_focus = -1,
        .cache_clear = {.pid = -1, .stdout_fd = -1, .stderr_fd = -1},
        .settings_add_backend = -1,
        .overlay_mode = true,
        .linger_seconds = 600.0,
        .speed = 1.0,
        .theme = player_appearance_default(),
        .mode = FARI_MODE_PLAYBACK,
        .output_w = FARI_DEFAULT_OUTPUT_W,
        .output_h = FARI_DEFAULT_OUTPUT_H,
        .needs_redraw = true,
        .skin_faces = {.skin = -1},
        .offscreen = {.scale = 1.0f, .loaded_skin = -1},
    };
    sync_skin_state(&app);
    const char *trace_env = getenv("FARI_UI_FIRST_FRAME_LOG");
    if (trace_env != NULL && trace_env[0] != '\0') {
        app.trace.log_path = trace_env;
        app.trace.pending = true;
        app.trace.start_ns = mono_ns();
    }
    bool check_headless = false;
    bool no_resident = false;
    bool explicit_mode = false;
    bool has_cli_theme = false;
    bool has_cli_skin = false;
    const char *cli_backdrop = NULL;
    fari_theme_mode cli_theme = FARI_THEME_SYSTEM;
    fari_skin_id cli_skin = FARI_SKIN_STUDIO;
    double cli_speed = 1.0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            explicit_mode = true;
            if (strcmp(m, "open") == 0 || strcmp(m, "compose") == 0) {
                app.mode = FARI_MODE_COMPOSE;
            } else if (strcmp(m, "resident") == 0) {
                app.mode = FARI_MODE_COMPOSE;
                app.start_hidden = true;
            } else if (strcmp(m, "customize") == 0 || strcmp(m, "settings") == 0) {
                app.mode = FARI_MODE_SETTINGS;
            } else if (strcmp(m, "playback") == 0) {
                app.mode = FARI_MODE_PLAYBACK;
            } else if (strcmp(m, "nowplaying") == 0) {
                app.mode = FARI_MODE_NOWPLAYING;
            }
        } else if (strcmp(argv[i], "--hidden") == 0) {
            app.start_hidden = true;
        } else if (strcmp(argv[i], "--offscreen") == 0) {
            if (i + 1 >= argc || !parse_offscreen_size(argv[++i], &app.offscreen.width, &app.offscreen.height)) {
                fprintf(stderr, "fari-ui: --offscreen requires WxH logical size (1..8192)\n");
                return 2;
            }
            app.offscreen.enabled = true;
        } else if (strcmp(argv[i], "--scale") == 0) {
            if (i + 1 >= argc || !parse_offscreen_scale(argv[++i], &app.offscreen.scale)) {
                fprintf(stderr, "fari-ui: --scale requires a positive number in [0.25, 4.0]\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--dump") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "fari-ui: --dump requires an output PNG path\n");
                return 2;
            }
            snprintf(app.offscreen.dump_path, sizeof app.offscreen.dump_path, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--backdrop") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "fari-ui: --backdrop requires PATH.png or #RRGGBB\n");
                return 2;
            }
            cli_backdrop = argv[++i];
        } else if (strcmp(argv[i], "--control-socket") == 0 && i + 1 < argc) {
            snprintf(app.ipc_path, sizeof app.ipc_path, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--catalog-json") == 0 && i + 1 < argc) {
            snprintf(app.catalog_json_path, sizeof app.catalog_json_path, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--route") == 0 && i + 1 < argc) {
            snprintf(app.initial_route, sizeof app.initial_route, "%s", argv[++i]);
            app.explicit_route = true;
        } else if (strcmp(argv[i], "--setup") == 0 && i + 1 < argc) {
            snprintf(app.initial_setup, sizeof app.initial_setup, "%s", argv[++i]);
            app.explicit_route = true;
        } else if (strcmp(argv[i], "--prep") == 0 && i + 1 < argc) {
            snprintf(app.initial_prep, sizeof app.initial_prep, "%s", argv[++i]);
            app.explicit_prep = true;
        } else if (strcmp(argv[i], "--theme") == 0 && i + 1 < argc) {
            fari_theme_mode tm = FARI_THEME_SYSTEM;
            if (player_theme_mode_from_name(argv[++i], &tm)) {
                cli_theme = tm;
                has_cli_theme = true;
                app.explicit_theme = true;
            }
        } else if (strcmp(argv[i], "--skin") == 0 && i + 1 < argc) {
            fari_skin_id sid = FARI_SKIN_STUDIO;
            if (fari_skin_from_name(argv[++i], &sid)) {
                cli_skin = sid;
                has_cli_skin = true;
                app.explicit_skin = true;
            }
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            snprintf(app.requested_output, sizeof app.requested_output, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--speed") == 0 && i + 1 < argc) {
            cli_speed = fari_speed_clamp(strtod(argv[++i], NULL));
            app.explicit_speed = true;
        } else if (strcmp(argv[i], "--linger") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "never") == 0) {
                app.linger_forever = true;
                app.linger_seconds = 0.0;
            } else {
                app.linger_forever = false;
                app.linger_seconds = strtod(v, NULL);
            }
        } else if (strcmp(argv[i], "--status-fd") == 0 && i + 1 < argc) {
            char *endp = NULL;
            long fd_val = strtol(argv[++i], &endp, 10);
            if (endp != NULL && *endp == '\0' && fd_val >= 0 && fd_val <= INT_MAX) {
                int sfd = (int)fd_val;
                int flags = fcntl(sfd, F_GETFL, 0);
                if (flags >= 0) {
                    (void)fcntl(sfd, F_SETFL, flags | O_NONBLOCK);
                    app.job.status_fd = sfd;
                    app.standalone_status = true;
                }
            }
        } else if (strcmp(argv[i], "--job-state") == 0 && i + 1 < argc) {
            const char *js = argv[++i];
            if (strcmp(js, "capturing") == 0) {
                app.job.state = FARI_JOB_CAPTURING;
                app.job.started_ms = mono_ms() - 4200U;
                snprintf(app.job.stage, sizeof app.job.stage, "Capturing scroll");
                snprintf(app.job.route_label, sizeof app.job.route_label, "Scroll capture");
            } else if (strcmp(js, "loading") == 0) {
                app.job.state = FARI_JOB_LOADING;
                app.job.started_ms = mono_ms() - 1500U;
                snprintf(app.job.stage, sizeof app.job.stage, "Reading text...");
                snprintf(app.job.route_label, sizeof app.job.route_label, "Region capture");
            }
        } else if (strcmp(argv[i], "--audio-device") == 0 && i + 1 < argc) {
            app.audio_device = argv[++i];
        } else if (strcmp(argv[i], "--no-window") == 0) {
            app.overlay_mode = false;
        } else if (strcmp(argv[i], "--overlay") == 0 || strcmp(argv[i], "--window") == 0) {
            app.overlay_mode = true;
        } else if (strcmp(argv[i], "--no-resident") == 0) {
            no_resident = true;
        } else if (strcmp(argv[i], "--check-headless") == 0) {
            check_headless = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            puts("usage: fari-ui [--mode open|resident|playback|nowplaying|customize] [--hidden]\n"
                 "               [--offscreen WxH] [--scale S] [--dump PATH] [--backdrop PATH.png|#RRGGBB]\n"
                 "               [--control-socket PATH] [--catalog-json PATH] [--route R] [--setup S]\n"
                 "               [--prep P] [--speed RATE] [--theme system|dark|light] [--skin NAME]\n"
                 "               [--output NAME] [--linger SEC|never] [--status-fd FD]\n"
                 "               [--overlay|--no-window] [--no-resident] [--check-headless]\n"
                 "\n"
                 "Offscreen rendering (--offscreen WxH) opens no Wayland display and writes 8-bit RGBA PNGs\n"
                 "via --dump PATH or the IPC verb {\"verb\":\"dump\",\"arg\":\"PATH\"}. Compositor-supplied\n"
                 "backdrop blur for translucent skins (glass, liquid) is skipped; translucent fills, rims,\n"
                 "and shadows composite directly over the configured backdrop (default neutral mid-grey gradient).");
            return 0;
        }
    }

    if (app.offscreen.dump_path[0] != '\0' && !app.offscreen.enabled) {
        fprintf(stderr, "fari-ui: --dump requires --offscreen WxH\n");
        return 2;
    }
    if (app.offscreen.enabled) {
        if (app.offscreen.dump_path[0] == '\0' && app.ipc_path[0] == '\0') {
            fprintf(stderr, "fari-ui: --offscreen requires --dump PATH or --control-socket PATH\n");
            return 2;
        }
        app.overlay_mode = false;
        no_resident = true;
        app.start_hidden = false;
    }

    if (app.start_hidden) {
        app.trace.pending = false;
        app.needs_redraw = false;
    }

    if (check_headless) {
        if (has_cli_theme) {
            (void)player_appearance_set_theme_mode(&app.theme, cli_theme);
        }
        if (has_cli_skin) {
            (void)player_appearance_set_skin(&app.theme, cli_skin);
        }
        if (app.explicit_speed) {
            app.speed = cli_speed;
        }
        sync_skin_state(&app);
        return run_headless_self_check(&app);
    }

    /* Default to Compose when launched directly on a TTY without --mode. */
    if (!explicit_mode && isatty(STDIN_FILENO)) {
        app.mode = FARI_MODE_COMPOSE;
    }

    app.resident_mode = app.overlay_mode && !no_resident &&
                        (app.start_hidden || app.mode == FARI_MODE_COMPOSE || app.mode == FARI_MODE_SETTINGS);
    if ((app.resident_mode || app.start_hidden) && app.ipc_path[0] == '\0') {
        if (!resolve_runtime_path(app.ipc_path, sizeof app.ipc_path, "ui.sock")) {
            fprintf(stderr, "fari-ui: cannot resolve control socket path under XDG_RUNTIME_DIR\n");
            return 1;
        }
    }

    signal(SIGPIPE, SIG_IGN);

    /* Fast path: wake an already-running resident fari-ui, or bind exclusively (never idle without a socket). */
    if (app.resident_mode || app.start_hidden) {
        size_t max_sun = sizeof((struct sockaddr_un){0}.sun_path) - 1U;
        size_t path_len = strlen(app.ipc_path);
        if (path_len == 0U || path_len > max_sun) {
            fprintf(stderr, "fari-ui: control socket path exceeds %zu-byte sun_path limit (%zu bytes): %s\n", max_sun,
                    path_len, app.ipc_path);
            return 1;
        }
        char wake_req[1024];
        if (app.start_hidden) {
            snprintf(wake_req, sizeof wake_req, "{\"verb\":\"status\"}\n");
        } else {
            build_wake_request(&app, has_cli_theme, cli_theme, wake_req, sizeof wake_req);
        }
        if (try_wake_existing_ui(app.ipc_path, wake_req)) {
            return 0;
        }
        bool woke = false;
        char bind_err[256] = "";
        app.ipc_fd =
            bind_resident_ipc_server(app.ipc_path, wake_req, &woke, &app.ipc_lock_fd, bind_err, sizeof bind_err);
        if (woke) {
            return 0;
        }
        if (app.ipc_fd < 0) {
            fprintf(stderr, "fari-ui: %s (%s)\n",
                    bind_err[0] != '\0' ? bind_err : "cannot bind resident control socket", app.ipc_path);
            return 1;
        }
    }

    (void)player_appearance_load(&app.theme);
    app.speed = player_load_saved_speed(1.0);
    if (has_cli_theme) {
        (void)player_appearance_set_theme_mode(&app.theme, cli_theme);
    }
    if (has_cli_skin) {
        (void)player_appearance_set_skin(&app.theme, cli_skin);
    }
    if (app.explicit_speed) {
        app.speed = cli_speed;
    }
    sync_skin_state(&app);

    signal(SIGTERM, on_stop_sig);
    signal(SIGINT, on_stop_sig);

    fari_ui_state_load(&app.state_store);
    app.recent_expanded = app.state_store.recent_expanded;
    app.keep_nothing = app.state_store.keep_nothing;
    load_app_catalog(&app);
    app.trace.catalog_ns = mono_ns();

    if (ush_text_area_open(&app.editor) == USH_OK && app.editor != NULL) {
        ush_text_area_set_focused(app.editor, !app.start_hidden && app.mode == FARI_MODE_COMPOSE, mono_ms());
    }

    /* Fetch recent readings asynchronously when Compose opens (skip single-shot dump runs). */
    if (!app.start_hidden && app.mode == FARI_MODE_COMPOSE && app.offscreen.dump_path[0] == '\0') {
        start_recent_fetch(&app);
    }

    /* Predictive preloading in Compose mode: deferred until after first paint so it never delays open latency. */
    if (!app.offscreen.enabled && !app.start_hidden && app.mode == FARI_MODE_COMPOSE) {
        if (app.overlay_mode) {
            app.need_daemon_warm = true;
        } else {
            maybe_warm_kokoro_daemon(&app);
        }
    }

    /* Only initialize libmpv and stdin PCM reader in Playback mode (lazy/non-blocking for Compose/Customize). */
    if (app.offscreen.enabled) {
        char oerr[256] = "";
        if (!init_offscreen_backdrop(&app, cli_backdrop, oerr, sizeof oerr)) {
            fprintf(stderr, "fari-ui: %s\n", oerr);
            ush_text_area_close(app.editor);
            return 1;
        }
        if (app.mode == FARI_MODE_PLAYBACK || app.mode == FARI_MODE_NOWPLAYING) {
            init_offscreen_playback_from_stdin(&app);
        }
        app.output_w = app.offscreen.width;
        app.output_h = app.offscreen.height;
        snprintf(app.output_name, sizeof app.output_name, "offscreen");
        offscreen_update_text_scale(&app, NULL, NULL, NULL, NULL, NULL);
        if (!ensure_offscreen_renderer_ready(&app, oerr, sizeof oerr)) {
            fprintf(stderr, "fari-ui: %s\n", oerr);
            close_offscreen_renderer(&app);
            ush_text_area_close(app.editor);
            teardown_playback_pipeline(&app);
            return 1;
        }
        restore_ui_state_for_output(&app);
        apply_surface_geometry(&app, true);
        if (app.job.status_fd >= 0) {
            poll_supervised_job(&app);
        }
        if (app.offscreen.dump_path[0] != '\0') {
            int dw = 0;
            int dh = 0;
            bool ok = offscreen_render_and_save(&app, app.offscreen.dump_path, true, &dw, &dh, oerr, sizeof oerr);
            close_offscreen_renderer(&app);
            ush_text_area_close(app.editor);
            teardown_playback_pipeline(&app);
            if (!ok) {
                fprintf(stderr, "fari-ui: %s\n", oerr);
                return 1;
            }
            return 0;
        }
    } else if (app.mode == FARI_MODE_PLAYBACK) {
        if (!init_playback_pipeline(&app)) {
            ush_text_area_close(app.editor);
            return 2;
        }
    }

    if (app.ipc_fd < 0 && app.ipc_path[0] != '\0') {
        int ipc_err = 0;
        app.ipc_fd = open_ipc_server(app.ipc_path, &ipc_err);
        if (app.offscreen.enabled && app.ipc_fd < 0) {
            fprintf(stderr, "fari-ui: cannot bind control socket %s: %s\n", app.ipc_path, strerror(ipc_err));
            close_offscreen_renderer(&app);
            ush_text_area_close(app.editor);
            teardown_playback_pipeline(&app);
            return 1;
        }
    }
    if (app.overlay_mode) {
        bool ok = app.start_hidden ? init_overlay_backend(&app) : open_overlay_ui(&app);
        if (!ok) {
            close_overlay_ui(&app);
            if (!app.has_audio) {
                fprintf(stderr, "fari-ui: Wayland layer-shell overlay unavailable\n");
                ush_text_area_close(app.editor);
                if (app.ipc_fd >= 0) {
                    close(app.ipc_fd);
                    unlink(app.ipc_path);
                }
                if (app.ipc_lock_fd >= 0) {
                    close(app.ipc_lock_fd);
                }
                return 1;
            }
        } else if (app.start_hidden) {
            (void)malloc_trim(0);
        }
    }

    uint64_t last_loading_tick_ms = 0U;

    while (!app.quit && !g_stop_signal) {
        if (app.mpv != NULL) {
            drain_mpv_events(&app);
            if (app.quit) {
                break;
            }
        }

        poll_sink_picker(&app);
        struct pollfd pfds[24];
        nfds_t nfds = 0;
        int wl_idx = -1;
        bool prepared = false;

        if (app.layer != NULL) {
            if (ush_layer_dispatch(app.layer) != USH_OK) {
                app.quit = true;
                break;
            }
            (void)ush_layer_flush(app.layer);
            if (ush_layer_prepare_read(app.layer) == USH_OK) {
                prepared = true;
                wl_idx = (int)nfds;
                pfds[nfds++] = (struct pollfd){.fd = ush_layer_display_fd(app.layer), .events = POLLIN};
            }
        }
        if (app.picker_audio.wake[0] >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.picker_audio.wake[0], .events = POLLIN};
        }
        if (app.mpv_wake_pipe[0] >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.mpv_wake_pipe[0], .events = POLLIN};
        }
        if (app.ipc_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.ipc_fd, .events = POLLIN};
        }
        if (app.job.status_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.job.status_fd, .events = POLLIN};
        }
        if (app.job.pcm_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.job.pcm_fd, .events = POLLIN};
        }
        if (app.job.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.job.stderr_fd, .events = POLLIN};
        }
        if (app.capture.job.status_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.capture.job.status_fd, .events = POLLIN};
        }
        if (app.capture.job.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.capture.job.stderr_fd, .events = POLLIN};
        }
        if (app.refresh.fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.refresh.fd, .events = POLLIN};
        }
        if (app.settings_writer.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.settings_writer.stderr_fd, .events = POLLIN};
        }
        if (app.voice_preview.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.voice_preview.stderr_fd, .events = POLLIN};
        }
        if (app.providers.stdout_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.providers.stdout_fd, .events = POLLIN};
        }
        if (app.providers.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.providers.stderr_fd, .events = POLLIN};
        }
        if (app.storage.stdout_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.storage.stdout_fd, .events = POLLIN};
        }
        if (app.storage.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.storage.stderr_fd, .events = POLLIN};
        }
        if (app.recent_fetch.stdout_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.recent_fetch.stdout_fd, .events = POLLIN};
        }
        if (app.recent_fetch.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.recent_fetch.stderr_fd, .events = POLLIN};
        }
        if (app.cache_clear.stdout_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.cache_clear.stdout_fd, .events = POLLIN};
        }
        if (app.cache_clear.stderr_fd >= 0) {
            pfds[nfds++] = (struct pollfd){.fd = app.cache_clear.stderr_fd, .events = POLLIN};
        }

        bool frame_busy = (app.surface != NULL && ush_layer_surface_frame_pending(app.surface));
        bool animating = overlay_is_animating(&app);
        bool want_draw =
            app.mapped &&
            app.card_blank_until_ms == 0U && (app.needs_redraw || animating || surface_needs_geometry_sync(&app) || playback_visual_changed(&app));

        int timeout_ms = -1;
        if (app.mapped) {
            if ((want_draw || app.drag_dirty) && !frame_busy) {
                timeout_ms = 0;
            } else if (frame_busy) {
                /* Wait on the compositor's wl_surface frame callback; 250 ms guards against occlusion stalls. */
                timeout_ms = 250;
            } else if (app.job.state == FARI_JOB_LOADING || app.job.state == FARI_JOB_CAPTURING) {
                timeout_ms = 100;
            } else if (app.portal != NULL) {
                timeout_ms = 1000;
            }
        }
        if (app.region_is_due) {
            timeout_ms = 0;
        } else if (app.scroll.floating && (timeout_ms < 0 || timeout_ms > SCROLL_FLOAT_TICK_MS)) {
            timeout_ms = SCROLL_FLOAT_TICK_MS;
        }
        if ((app.external_capture_pid > 0 || app.opened_count > 0U) && (timeout_ms < 0 || timeout_ms > 250)) {
            timeout_ms = 250;
        }
        if (app.capture.note_until_ms != 0U && (timeout_ms < 0 || timeout_ms > 250)) {
            timeout_ms = 250;
        }
        if ((app.job.pid > 0 || app.capture.job.pid > 0 || app.refresh.pid > 0 || app.settings_writer.pid > 0 || app.voice_preview.pid > 0 ||
             app.providers.pid > 0 || app.accents.fetch.pid > 0 || app.text_reader.fetch.pid > 0 || app.storage.pid > 0 || app.recent_fetch.pid > 0 || app.cache_clear.pid > 0 ||
             app.key_browse[0].pid > 0 || app.key_browse[1].pid > 0 || app.key_action.pid > 0) &&
            (timeout_ms < 0 || timeout_ms > 50)) {
            timeout_ms = 50;
        }
        int forget_ms = fari_forget_timeout_ms(&app.forget, mono_ms());
        if (forget_ms >= 0 && (timeout_ms < 0 || timeout_ms > forget_ms)) {
            timeout_ms = forget_ms;
        }
        if (app.storage_clear_arm.armed != FARI_CLEAR_NONE) {
            uint64_t now_a = mono_ms();
            uint64_t exp_a = app.storage_clear_arm.armed_at_ms + (uint64_t)FARI_CLEAR_ARM_TIMEOUT_MS;
            int rem_a = (now_a >= exp_a) ? 0 : (int)(exp_a - now_a + 1U);
            if (timeout_ms < 0 || rem_a < timeout_ms) {
                timeout_ms = rem_a;
            }
        }
        if (app.has_audio && app.eof_reached && !app.linger_forever && app.linger_seconds > 0.0 &&
            (timeout_ms < 0 || timeout_ms > 500)) {
            timeout_ms = 500;
        }
        if (app.mapped && app.layer != NULL) {
            int rep_ms = ush_layer_repeat_timeout_ms(app.layer, mono_ms());
            if (rep_ms >= 0 && (timeout_ms < 0 || rep_ms < timeout_ms)) {
                timeout_ms = rep_ms;
            }
        }
        if (app.mapped) {
            uint64_t now_n = mono_ms();
            if (fari_notice_is_active(&app.notice, now_n)) {
                uint64_t rem = app.notice.expires_ms - now_n + 1U;
                int rem_ms = (rem > 60000U) ? 60000 : (int)rem;
                if (timeout_ms < 0 || rem_ms < timeout_ms) {
                    timeout_ms = rem_ms;
                }
            } else if (app.last_drawn_notice_active) {
                app.needs_redraw = true;
                timeout_ms = 0;
            }
        }

        int pr = (nfds > 0U) ? poll(pfds, nfds, timeout_ms) : 0;
        if (prepared) {
            if (pr > 0 && wl_idx >= 0 && (pfds[wl_idx].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                ush_layer_cancel_read(app.layer);
                app.quit = true;
                break;
            }
            if (pr > 0 && wl_idx >= 0 && (pfds[wl_idx].revents & POLLIN) != 0) {
                if (ush_layer_read_events(app.layer) != USH_OK) {
                    app.quit = true;
                    break;
                }
            } else {
                ush_layer_cancel_read(app.layer);
            }
        }
        if (app.layer != NULL) {
            if (ush_layer_dispatch(app.layer) != USH_OK) {
                app.quit = true;
                break;
            }
            if (app.mapped) {
                ush_layer_dispatch_repeat(app.layer, mono_ms());
            }
            if (app.glass_drawn != compositor_draws_glass(&app)) {
                app.needs_redraw = true;
            }
        }

        if (app.mpv != NULL) {
            drain_mpv_events(&app);
            if (app.quit) {
                break;
            }
        }

        start_due_region(&app);
        start_opened_picture(&app);
        poll_supervised_job(&app);
        poll_text_capture(&app);
        poll_reading_picture(&app);
        find_box_picture(&app);
        if (app.card_blank_until_ms != 0U && mono_ms() >= app.card_blank_until_ms) {
            card_show_again(&app); /* it stands still, or the capture hangs */
        }
        if (app.capture.note_until_ms != 0U && mono_ms() >= app.capture.note_until_ms) {
            app.capture.note_until_ms = 0U;
            app.needs_redraw = true;
        }
        scroll_float_step(&app);
        if (app.external_capture_pid > 0) {
            uint64_t now_ext = mono_ms();
            if (now_ext >= app.last_external_poll_ms + 250U) {
                app.last_external_poll_ms = now_ext;
                if (kill(app.external_capture_pid, 0) != 0) {
                    app.external_capture_pid = 0;
                    if (app.job.pid <= 0 && !app.has_audio && app.job.state == FARI_JOB_CAPTURING) {
                        app.job.state = FARI_JOB_IDLE;
                        app.job.stage[0] = '\0';
                        if (app.mapped) {
                            morph_to_mode(&app, FARI_MODE_COMPOSE);
                        }
                    }
                }
            }
        }
        poll_settings_writer(&app);
        poll_voice_preview(&app);
        poll_provider_fetch(&app);
        poll_accents(&app);
        poll_text_reader(&app);
        poll_key_browse(&app);
        poll_key_action(&app);
        poll_storage_fetch(&app);
        poll_recent_fetch(&app);
        poll_cache_clear(&app);
        poll_forget(&app);
        bool eof_done = playback_at_end(&app);
        if (eof_done && !app.prev_playback_eof) {
            start_recent_fetch(&app);
        }
        app.prev_playback_eof = eof_done;
        if (fari_clear_arm_tick(&app.storage_clear_arm, mono_ms())) {
            app.storage_arm_from_pointer = false;
            app.needs_redraw = true;
        }
        poll_catalog_refresh(&app);

        if (app.ipc_fd >= 0) {
            for (;;) {
                int cfd = accept4(app.ipc_fd, NULL, NULL, SOCK_CLOEXEC);
                if (cfd < 0) {
                    break;
                }
                handle_ipc_client(&app, cfd);
                close(cfd);
            }
        }

        if (app.portal != NULL) {
            ush_portal_appearance pa = {0};
            if (ush_portal_poll_appearance(app.portal, &pa)) {
                apply_portal_appearance(&app, &pa);
            }
        }

        if (app.surface != NULL && ush_layer_surface_is_closed(app.surface)) {
            dismiss_overlay(&app);
            if (app.quit) {
                break;
            }
        }

        if (app.layer != NULL && app.mapped && app.drag_dirty) {
            apply_drag_move(&app);
        }

        if (app.mapped && (app.job.state == FARI_JOB_LOADING || app.job.state == FARI_JOB_CAPTURING)) {
            uint64_t now_tick = mono_ms();
            if (now_tick >= last_loading_tick_ms + 100U) {
                last_loading_tick_ms = now_tick;
                app.needs_redraw = true;
            }
        }

        frame_busy = (app.surface != NULL && ush_layer_surface_frame_pending(app.surface));
        if (frame_busy) {
            uint64_t now_f = mono_ms();
            if (app.morph.active && now_f >= app.morph.start_ms + (uint64_t)app.morph.duration_ms) {
                refresh_output_metrics(&app);
                app.geom = sample_app_morph(&app, now_f);
                apply_surface_geometry(&app, true);
                refresh_hover_at_pointer(&app);
                app.needs_redraw = true;
            }
            if ((app.needs_redraw || app.drag_dirty) && app.frame_req_ms > 0U && now_f >= app.frame_req_ms + 200U) {
                /* Compositor throttled frame callbacks (e.g. DPMS off / occluded); allow explicit redraws to commit. */
                ush_layer_surface_cancel_frame(app.surface);
                app.frame_req_ms = 0U;
                frame_busy = false;
            }
        }
        if (app.mapped && app.last_drawn_notice_active && !fari_notice_is_active(&app.notice, mono_ms())) {
            app.needs_redraw = true;
        }
        if (app.layer != NULL && app.mapped && !frame_busy &&
            (app.needs_redraw || overlay_is_animating(&app) || surface_needs_geometry_sync(&app) ||
             playback_visual_changed(&app))) {
            draw_overlay_frame(&app);
        }

        if (app.has_audio && app.eof_reached) {
            if (!app.linger_forever && app.linger_seconds <= 0.0) {
                dismiss_overlay(&app);
                if (app.quit) {
                    break;
                }
            } else if (app.eof_since <= 0.0) {
                app.eof_since = mono_now();
            } else if (!app.linger_forever && (mono_now() - app.eof_since) >= app.linger_seconds) {
                dismiss_overlay(&app);
                if (app.quit) {
                    break;
                }
            }
        } else {
            app.eof_since = 0.0;
        }
    }

    stop_text_capture(&app);
    stop_supervised_job(&app);
    forget_submitted(&app);
    fari_capture_box_clear(&app.box);
    fari_forget_finish(&app.forget, fari_cli_bin());
    drain_settings_writer(&app);
    stop_voice_preview(&app);
    stop_provider_fetch(&app);
    fari_capture_stop(&app.accents.fetch);
    fari_capture_stop(&app.text_reader.fetch);
    stop_key_browse_all(&app);
    stop_key_action(&app);
    stop_storage_fetch(&app);
    stop_recent_fetch(&app);
    stop_cache_clear(&app);
    stop_catalog_refresh(&app);
    close_overlay_ui(&app);
    close_offscreen_renderer(&app);
    ush_text_area_close(app.editor);
    app.editor = NULL;
    if (app.steer_editor != NULL) {
        ush_text_area_close(app.steer_editor);
        app.steer_editor = NULL;
    }
    if (app.add_model_editor != NULL) {
        ush_text_area_close(app.add_model_editor);
        app.add_model_editor = NULL;
    }
    if (app.ipc_fd >= 0) {
        close(app.ipc_fd);
        unlink(app.ipc_path);
    }
    if (app.ipc_lock_fd >= 0) {
        close(app.ipc_lock_fd);
    }
    close_sink_picker(&app.picker_audio);
    teardown_playback_pipeline(&app);
    unload_mpv(&app.mpv_lib);
    fari_catalog_deinit(&app.catalog);
    return app.output_failed ? 1 : 0;
}
