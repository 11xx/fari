#define _GNU_SOURCE

#include "pcm_stream.h"
#include "ui_layout.h"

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
#include <umber-shell/layer.h>
#include <umber-shell/plat.h>
#include <umber.h>
#include <umber/cpu.h>
#include <unistd.h>
#include <wayland-client.h>

#if !defined(MPV_CLIENT_API_VERSION) || MPV_CLIENT_API_VERSION < MPV_MAKE_VERSION(2, 0)
#error "libmpv >= 2.0 (stream_cb.h) is required to build fari-ui"
#endif

enum {
    MAX_WAVE_BINS = 96,
    MAX_DRAW_CMDS = 768,
    MAX_DRAW_CLIPS = 16,
    TEXT_ARENA_BYTES = 8192,
    BTN_LEFT = 272U,
};

typedef enum pointer_action {
    ACTION_NONE = 0,
    ACTION_DRAG_SURFACE,
    ACTION_RESIZE_RIGHT,
    ACTION_RESIZE_BOTTOM,
    ACTION_RESIZE_CORNER,
    ACTION_TEXT_SELECT,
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
    char text_arena[TEXT_ARENA_BYTES];
    size_t text_used;
    float scale_x;
    float scale_y;
    float text_scale;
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
    fari_job_state state;
    char stage[64];
    char route_label[96];
    char error_class[64];
    char error_msg[256];
    uint64_t started_ms;
    char status_buf[4096];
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
    int (*command)(mpv_handle *, const char **);
    mpv_event *(*wait_event)(mpv_handle *, double);
    int (*stream_cb_add_ro)(mpv_handle *, const char *, void *, mpv_stream_cb_open_ro_fn);
} mpv_api;

typedef struct catalog_refresh {
    pid_t pid;
    int fd;
    char *buf;
    size_t len;
    size_t cap;
    bool started_once;
} catalog_refresh;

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

typedef struct shm_slot {
    struct wl_shm_pool *pool;
    struct wl_buffer *buf;
    uint32_t *pixels;
    size_t byte_size;
    int fd;
    uint32_t w;
    uint32_t h;
    bool busy;
    bool retired;
    struct shm_slot *next;
} shm_slot;

typedef struct shm_surface {
    shm_slot *slots[2];
    shm_slot *retired_head;
    uint8_t *rgba;
    size_t rgba_cap;
    uint32_t pixel_w;
    uint32_t pixel_h;
} shm_surface;

typedef struct cached_font_list {
    umber_face faces[UMBER_MAX_FACES];
    char paths[UMBER_MAX_FACES][512];
    size_t count;
    bool loaded;
} cached_font_list;

typedef struct player_app {
    /* Audio / playback state (lazy: only active when PCM stream is loaded) */
    pcm_stream stream;
    bool has_audio;
    bool pump_running;
    pthread_t pump_thread;
    mpv_api mpv_lib;
    mpv_handle *mpv;
    const char *audio_device;

    /* Supervised `fari speak` child job */
    supervised_job job;
    catalog_refresh refresh;

    /* IPC server */
    int ipc_fd;
    char ipc_path[256];

    /* Catalog & selection state */
    fari_route_catalog catalog;
    size_t selected_idx;
    bool prep_enabled;
    char initial_route[96];
    char initial_setup[96];
    char initial_prep[32];
    char catalog_json_path[512];
    bool dropdown_open;
    size_t dropdown_scroll;
    bool daemon_warmed;
    bool need_daemon_warm;

    /* Lifecycle & playback controls */
    bool overlay_mode;
    bool resident_mode;
    bool start_hidden;
    bool mapped;
    bool explicit_speed;
    bool explicit_theme;
    bool explicit_route;
    bool explicit_prep;
    bool linger_forever;
    double linger_seconds;
    double eof_since;
    uint64_t last_catalog_refresh_ms;
    bool quit;
    bool paused;
    bool eof_reached;
    double time_pos;
    double speed;
    double last_drawn_time_pos;
    size_t last_drawn_peaks;
    bool last_drawn_paused;

    /* Appearance & mode state machine */
    ush_portal *portal;
    player_appearance theme;
    fari_ui_state_store state_store;
    fari_ui_mode mode;
    fari_ui_mode prev_mode;
    bool has_prev_mode;
    fari_geom geom;
    fari_morph morph;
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
    bool state_restored;
    float text_scale;

    /* Interactive editor & pointer state */
    ush_text_area *editor;
    ush_clipboard_ops clip_ops;
    pointer_action active_action;
    double pointer_x;
    double pointer_y;
    double grab_local_x;
    double grab_local_y;
    bool drag_dirty;
    uint32_t resize_start_w;
    uint32_t resize_start_h;
    double resize_start_x;
    double resize_start_y;
    uint32_t pointer_enter_serial;
    ush_layer_cursor last_cursor;
    bool has_last_cursor;
    fari_hit_result hover_hit;
    uint32_t active_mods;
    bool needs_redraw;
    bool frame_requested;

    /* Wayland layer-shell + wl_shm + umber_cpu renderer */
    ush_layer *layer;
    ush_layer_surface *surface;
    struct wl_registry *wl_registry;
    struct wl_shm *wl_shm;
    shm_surface shm;
    umber_cpu *cpu;
    umber *graphics;
    cached_font_list font_cache;
    uint32_t drawn_scale;
    uint32_t drawn_w;
    uint32_t drawn_h;
    open_trace trace;
} player_app;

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

static const fari_route_item *current_route_item(const player_app *app) {
    if (app->catalog.count == 0U) {
        return NULL;
    }
    size_t idx = (app->selected_idx < app->catalog.count) ? app->selected_idx : 0U;
    return &app->catalog.items[idx];
}

static const char *active_prep_backend(const player_app *app) {
    const fari_route_item *item = current_route_item(app);
    if (item != NULL && item->prep_backend[0] != '\0' && strcmp(item->prep_backend, "none") != 0) {
        return item->prep_backend;
    }
    if (app->catalog.prep_on_backend[0] != '\0' && strcmp(app->catalog.prep_on_backend, "none") != 0) {
        return app->catalog.prep_on_backend;
    }
    return NULL;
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
    if (app->daemon_warmed || !daemon_warmup_enabled()) {
        return;
    }
    const fari_route_item *item = current_route_item(app);
    const char *route = (item != NULL && item->route[0] != '\0') ? item->route : app->catalog.default_route;
    if (route != NULL && strcmp(route, "local:kokoro") == 0) {
        app->daemon_warmed = true;
        char bin_buf[256];
        snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
        char arg1[] = "daemon";
        char arg2[] = "start";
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
        return false;
    }
    mpv_api loaded = {.handle = h};
    bool ok = load_mpv_symbol(h, "mpv_create", &loaded.create, sizeof loaded.create) &&
              load_mpv_symbol(h, "mpv_initialize", &loaded.initialize, sizeof loaded.initialize) &&
              load_mpv_symbol(h, "mpv_terminate_destroy", &loaded.terminate_destroy, sizeof loaded.terminate_destroy) &&
              load_mpv_symbol(h, "mpv_set_option_string", &loaded.set_option_string, sizeof loaded.set_option_string) &&
              load_mpv_symbol(h, "mpv_set_property", &loaded.set_property, sizeof loaded.set_property) &&
              load_mpv_symbol(h, "mpv_get_property", &loaded.get_property, sizeof loaded.get_property) &&
              load_mpv_symbol(h, "mpv_command", &loaded.command, sizeof loaded.command) &&
              load_mpv_symbol(h, "mpv_wait_event", &loaded.wait_event, sizeof loaded.wait_event) &&
              load_mpv_symbol(h, "mpv_stream_cb_add_ro", &loaded.stream_cb_add_ro, sizeof loaded.stream_cb_add_ro);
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
        }
    } else if (app->state_store.has_choice_prep) {
        app->prep_enabled = app->state_store.choice_prep_enabled && (active_prep_backend(app) != NULL);
    } else {
        app->prep_enabled = (app->catalog.default_prep[0] != '\0' && strcmp(app->catalog.default_prep, "none") != 0 &&
                             active_prep_backend(app) != NULL);
    }
}

static void load_app_catalog(player_app *app) {
    fari_catalog_init_fallback(&app->catalog);
    const char *env_path = getenv("FARI_UI_CATALOG_JSON");
    const char *path = (app->catalog_json_path[0] != '\0') ? app->catalog_json_path : env_path;
    bool loaded = false;
    if (path != NULL && path[0] != '\0') {
        loaded = fari_catalog_load_file(path, &app->catalog);
    }
    if (!loaded) {
        char cache_snap[512];
        if (resolve_cache_path(cache_snap, sizeof cache_snap, "/ui-catalog.json")) {
            loaded = fari_catalog_load_file(cache_snap, &app->catalog);
        }
    }
    if (!loaded) {
        const char *rt = getenv("XDG_RUNTIME_DIR");
        if (rt != NULL && rt[0] != '\0') {
            char runtime_snap[512];
            snprintf(runtime_snap, sizeof runtime_snap, "%s/fari/ui-catalog.json", rt);
            loaded = fari_catalog_load_file(runtime_snap, &app->catalog);
        }
    }
    apply_catalog_selection(app, NULL, NULL);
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

static void start_catalog_refresh(player_app *app) {
    if (app->refresh.pid > 0 || app->catalog_json_path[0] != '\0') {
        return;
    }
    const char *env_path = getenv("FARI_UI_CATALOG_JSON");
    if (env_path != NULL && env_path[0] != '\0') {
        return;
    }
    int pfd[2] = {-1, -1};
    if (pipe2(pfd, O_CLOEXEC) != 0) {
        return;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return;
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
        char arg1[] = "open";
        char arg2[] = "--snapshot";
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
}

static void poll_catalog_refresh(player_app *app) {
    if (app->refresh.fd >= 0) {
        for (;;) {
            if (app->refresh.len + 4096U >= app->refresh.cap) {
                if (app->refresh.cap >= 256U * 1024U) {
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
                    bool prev_prep = app->prep_enabled;
                    app->catalog = next;
                    apply_catalog_selection(app, prev_route, prev_setup);
                    if (prev_prep && active_prep_backend(app) != NULL) {
                        app->prep_enabled = true;
                    }
                    app->needs_redraw = true;
                }
            }
            free(app->refresh.buf);
            app->refresh.buf = NULL;
            app->refresh.len = 0U;
            app->refresh.cap = 0U;
        }
    }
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
    app->state_store.has_choice_prep = true;
    app->state_store.choice_prep_enabled = app->prep_enabled && (active_prep_backend(app) != NULL);
}

static void persist_ui_state(player_app *app) {
    sync_overlay_choices_into_store(app);
    if (app->state_restored) {
        if (app->mode == FARI_MODE_COMPOSE) {
            app->saved_compose_w = app->geom.width;
            app->saved_compose_h = app->geom.height;
        } else if (app->mode == FARI_MODE_CUSTOMIZE) {
            app->saved_customize_w = app->geom.width;
            app->saved_customize_h = app->geom.height;
        } else if (app->mode == FARI_MODE_PLAYBACK) {
            app->saved_playback_w = app->geom.width;
            app->saved_playback_h = app->geom.height;
        }
        fari_output_state entry = {
            .margin_left = app->geom.margin_left,
            .margin_top = app->geom.margin_top,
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

static void restore_ui_state_for_output(player_app *app) {
    refresh_output_metrics(app);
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
    if (saved != NULL) {
        if (saved->has_position) {
            g.margin_left = saved->margin_left;
            g.margin_top = saved->margin_top;
        }
        if (app->mode == FARI_MODE_COMPOSE && saved->compose_w > 0U && saved->compose_h > 0U) {
            g.width = saved->compose_w;
            g.height = saved->compose_h;
        } else if (app->mode == FARI_MODE_CUSTOMIZE && saved->customize_w > 0U && saved->customize_h > 0U) {
            g.width = saved->customize_w;
            g.height = saved->customize_h;
        } else if (app->mode == FARI_MODE_PLAYBACK && saved->playback_w > 0U && saved->playback_h > 0U) {
            g.width = saved->playback_w;
            g.height = saved->playback_h;
        }
    }
    app->geom = fari_clamp_geometry(app->mode, g, app->output_w, app->output_h);
    snprintf(app->restored_output_name, sizeof app->restored_output_name, "%s", app->output_name);
    app->state_restored = true;
}

static void apply_surface_geometry(player_app *app, bool commit_now) {
    if (app->surface == NULL) {
        return;
    }
    ush_layer_margins m = {
        .top = app->geom.margin_top,
        .left = app->geom.margin_left,
        .right = 0,
        .bottom = 0,
    };
    (void)ush_layer_surface_set_anchor(app->surface, USH_LAYER_ANCHOR_TOP | USH_LAYER_ANCHOR_LEFT);
    (void)ush_layer_surface_set_size(app->surface, app->geom.width, app->geom.height);
    (void)ush_layer_surface_set_margin(app->surface, m);
    if (commit_now) {
        (void)ush_layer_surface_commit(app->surface);
        (void)ush_layer_flush(app->layer);
    }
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

static void morph_to_mode(player_app *app, fari_ui_mode next_mode) {
    if (app->mode == next_mode) {
        apply_surface_keyboard_mode(app);
        if (next_mode == FARI_MODE_COMPOSE && app->editor != NULL) {
            ush_text_area_set_focused(app->editor, true, mono_ms());
        }
        app->needs_redraw = true;
        return;
    }
    if (app->mode == FARI_MODE_COMPOSE) {
        app->saved_compose_w = app->geom.width;
        app->saved_compose_h = app->geom.height;
    } else if (app->mode == FARI_MODE_CUSTOMIZE) {
        app->saved_customize_w = app->geom.width;
        app->saved_customize_h = app->geom.height;
    } else if (app->mode == FARI_MODE_PLAYBACK) {
        app->saved_playback_w = app->geom.width;
        app->saved_playback_h = app->geom.height;
    }
    app->prev_mode = app->mode;
    app->has_prev_mode = true;
    app->mode = next_mode;
    app->dropdown_open = false;
    app->active_action = ACTION_NONE;

    refresh_output_metrics(app);
    uint32_t tw = 0U;
    uint32_t th = 0U;
    if (next_mode == FARI_MODE_COMPOSE) {
        tw = app->saved_compose_w;
        th = app->saved_compose_h;
    } else if (next_mode == FARI_MODE_CUSTOMIZE) {
        tw = app->saved_customize_w;
        th = app->saved_customize_h;
    } else if (next_mode == FARI_MODE_PLAYBACK) {
        tw = app->saved_playback_w;
        th = app->saved_playback_h;
    }
    fari_geom target = fari_morph_target_geometry(app->geom, next_mode, tw, th, app->output_w, app->output_h);
    fari_morph_start(&app->morph, app->geom, target, mono_ms(), app->theme.reduced_motion);
    if (!app->morph.active) {
        app->geom = target;
        apply_surface_geometry(app, false);
    }
    apply_surface_keyboard_mode(app);

    if (app->editor != NULL) {
        ush_text_area_set_focused(app->editor, next_mode == FARI_MODE_COMPOSE, mono_ms());
    }
    if (next_mode == FARI_MODE_COMPOSE) {
        if (app->overlay_mode && app->layer != NULL) {
            app->need_daemon_warm = true;
        } else {
            maybe_warm_kokoro_daemon(app);
        }
    }
    app->needs_redraw = true;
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
    if (app->mpv_lib.get_property(app->mpv, "eof-reached", MPV_FORMAT_FLAG, &eof) == 0) {
        app->eof_reached = eof != 0;
    }
    double pos = 0.0;
    if (app->mpv_lib.get_property(app->mpv, "time-pos", MPV_FORMAT_DOUBLE, &pos) == 0) {
        app->time_pos = pos;
    }
    double sp = 1.0;
    if (app->mpv_lib.get_property(app->mpv, "speed", MPV_FORMAT_DOUBLE, &sp) == 0) {
        app->speed = sp;
    }
}

static void apply_speed(player_app *app, double new_speed, bool persist) {
    new_speed = fari_speed_clamp(new_speed);
    if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
        app->mpv_lib.set_property(app->mpv, "speed", MPV_FORMAT_DOUBLE, &new_speed);
    }
    app->speed = new_speed;
    if (persist && !app->explicit_speed) {
        (void)player_save_speed(new_speed);
    }
    app->needs_redraw = true;
}

static void apply_seek_abs(player_app *app, double target_secs) {
    if (app->mpv == NULL || app->mpv_lib.command == NULL || !app->has_audio) {
        return;
    }
    double buffered = pcm_stream_buffered_seconds(&app->stream);
    if (target_secs < 0.0 || buffered <= 0.0) {
        target_secs = 0.0;
    } else if (target_secs > buffered) {
        target_secs = buffered;
    }
    char pos_str[64];
    snprintf(pos_str, sizeof pos_str, "%.3f", target_secs);
    const char *cmd[] = {"seek", pos_str, "absolute", NULL};
    app->mpv_lib.command(app->mpv, cmd);
    refresh_mpv_state(app);
    app->needs_redraw = true;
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
        app->needs_redraw = true;
    }
}

static void reset_overlay_defaults(player_app *app) {
    bool sys_light = app->theme.system_prefers_light;
    (void)player_appearance_reset(&app->theme, sys_light);
    (void)player_reset_saved_speed();
    (void)fari_ui_state_reset(&app->state_store);

    app->explicit_speed = false;
    app->explicit_theme = false;
    app->explicit_route = false;
    app->explicit_prep = false;
    apply_speed(app, 1.0, false);

    app->selected_idx = fari_catalog_find_selection(&app->catalog, "", "");
    app->prep_enabled = (app->catalog.default_prep[0] != '\0' && strcmp(app->catalog.default_prep, "none") != 0 &&
                         active_prep_backend(app) != NULL);

    app->saved_compose_w = 0U;
    app->saved_compose_h = 0U;
    app->saved_customize_w = 0U;
    app->saved_customize_h = 0U;
    app->saved_playback_w = 0U;
    app->saved_playback_h = 0U;

    if (app->surface != NULL) {
        refresh_output_metrics(app);
        fari_geom def = fari_default_geometry(app->mode, app->output_w, app->output_h);
        fari_morph_start(&app->morph, app->geom, def, mono_ms(), app->theme.reduced_motion);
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
    apply_seek_abs(app, 0.0);
    int flag = 0;
    app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &flag);
    app->paused = false;
    app->eof_reached = false;
    app->eof_since = 0.0;
    app->needs_redraw = true;
}

static void apply_toggle_pause(player_app *app) {
    if (app->mpv == NULL || app->mpv_lib.set_property == NULL || !app->has_audio) {
        return;
    }
    int flag = app->paused ? 0 : 1;
    app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &flag);
    app->paused = flag != 0;
    app->needs_redraw = true;
}

static void close_overlay_ui(player_app *app);
static bool show_overlay_surface(player_app *app, bool reload_state);
static void hide_overlay_surface(player_app *app);
static void dismiss_overlay(player_app *app);
static bool init_playback_from_fd(player_app *app, int fd, bool close_fd);
static void teardown_playback_pipeline(player_app *app);

static void morph_pill_size(player_app *app, uint32_t target_w, uint32_t target_h) {
    if (app->mode != FARI_MODE_PLAYBACK) {
        return;
    }
    refresh_output_metrics(app);
    fari_geom target =
        fari_morph_target_geometry(app->geom, FARI_MODE_PLAYBACK, target_w, target_h, app->output_w, app->output_h);
    fari_morph_start(&app->morph, app->geom, target, mono_ms(), app->theme.reduced_motion);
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

static void stop_supervised_job(player_app *app) {
    close_fd_slot(&app->job.status_fd);
    close_fd_slot(&app->job.pcm_fd);
    close_fd_slot(&app->job.stderr_fd);
    if (app->job.pid <= 0) {
        return;
    }
    (void)kill(app->job.pid, SIGTERM);
    int wstatus = 0;
    for (int i = 0; i < 15; ++i) {
        pid_t r = waitpid(app->job.pid, &wstatus, WNOHANG);
        if (r == app->job.pid || (r < 0 && errno != EINTR)) {
            app->job.pid = -1;
            return;
        }
        struct timespec ts = {.tv_sec = 0, .tv_nsec = 10000000L};
        nanosleep(&ts, NULL);
    }
    (void)kill(app->job.pid, SIGKILL);
    while (waitpid(app->job.pid, &wstatus, 0) < 0 && errno == EINTR) {
    }
    app->job.pid = -1;
}

static void set_job_error(player_app *app, fari_job_state state, const char *err_cls, const char *msg) {
    app->job.state = state;
    snprintf(app->job.error_class, sizeof app->job.error_class, "%s",
             (err_cls != NULL && err_cls[0] != '\0') ? err_cls : "Error");
    snprintf(app->job.error_msg, sizeof app->job.error_msg, "%s",
             (msg != NULL && msg[0] != '\0') ? msg : "Job failed");
    morph_pill_size(app, 460U, 88U);
    app->needs_redraw = true;
}

static void handle_job_status_event(player_app *app, const fari_status_event *ev) {
    if (ev->route[0] != '\0') {
        snprintf(app->job.route_label, sizeof app->job.route_label, "%s", ev->route);
    }
    switch (ev->kind) {
    case FARI_STATUS_ACCEPTED:
        snprintf(app->job.stage, sizeof app->job.stage, "Accepted...");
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
    case FARI_STATUS_REFUSED:
        app->job.got_terminal_event = true;
        set_job_error(app, FARI_JOB_REFUSED, ev->error_class[0] != '\0' ? ev->error_class : "PolicyError",
                      ev->message[0] != '\0' ? ev->message : "Request refused by policy");
        return;
    case FARI_STATUS_FAILED:
        app->job.got_terminal_event = true;
        set_job_error(app, FARI_JOB_FAILED, ev->error_class[0] != '\0' ? ev->error_class : "Error",
                      ev->message[0] != '\0' ? ev->message : "Synthesis failed");
        return;
    case FARI_STATUS_UNKNOWN:
        break;
    }
    app->needs_redraw = true;
}

static void drain_job_status(player_app *app) {
    if (app->job.status_fd < 0) {
        return;
    }
    for (;;) {
        size_t avail = sizeof app->job.status_buf - 1U - app->job.status_buf_len;
        if (avail == 0U) {
            app->job.status_buf_len = 0U;
            avail = sizeof app->job.status_buf - 1U;
        }
        ssize_t r = read(app->job.status_fd, app->job.status_buf + app->job.status_buf_len, avail);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_fd_slot(&app->job.status_fd);
            break;
        }
        if (r == 0) {
            close_fd_slot(&app->job.status_fd);
            break;
        }
        app->job.status_buf_len += (size_t)r;
        app->job.status_buf[app->job.status_buf_len] = '\0';

        char *line_start = app->job.status_buf;
        for (;;) {
            char *nl = strchr(line_start, '\n');
            if (nl == NULL) {
                break;
            }
            *nl = '\0';
            fari_status_event ev = {0};
            if (fari_status_parse_line(line_start, &ev)) {
                handle_job_status_event(app, &ev);
            }
            line_start = nl + 1;
        }
        size_t rem = strlen(line_start);
        if (rem > 0U && line_start != app->job.status_buf) {
            memmove(app->job.status_buf, line_start, rem);
        }
        app->job.status_buf_len = rem;
        app->job.status_buf[rem] = '\0';
    }
}

static void drain_job_stderr(player_app *app) {
    if (app->job.stderr_fd < 0) {
        return;
    }
    char chunk[256];
    for (;;) {
        ssize_t r = read(app->job.stderr_fd, chunk, sizeof chunk);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            close_fd_slot(&app->job.stderr_fd);
            break;
        }
        if (r == 0) {
            close_fd_slot(&app->job.stderr_fd);
            break;
        }
        size_t n = (size_t)r;
        size_t cap = sizeof app->job.stderr_buf - 1U;
        if (app->job.stderr_buf_len + n > cap) {
            size_t drop = (app->job.stderr_buf_len + n) - cap;
            if (drop >= app->job.stderr_buf_len) {
                app->job.stderr_buf_len = 0U;
            } else {
                memmove(app->job.stderr_buf, app->job.stderr_buf + drop, app->job.stderr_buf_len - drop);
                app->job.stderr_buf_len -= drop;
            }
        }
        size_t copy_n = (n <= cap - app->job.stderr_buf_len) ? n : (cap - app->job.stderr_buf_len);
        memcpy(app->job.stderr_buf + app->job.stderr_buf_len, chunk, copy_n);
        app->job.stderr_buf_len += copy_n;
        app->job.stderr_buf[app->job.stderr_buf_len] = '\0';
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
        if (init_playback_from_fd(app, fd, true)) {
            app->job.pcm_fd = -1;
            app->job.audio_started = true;
            app->job.state = FARI_JOB_PLAYING;
            morph_pill_size(app, app->saved_playback_w, app->saved_playback_h);
            app->needs_redraw = true;
        } else {
            close_fd_slot(&app->job.pcm_fd);
        }
    } else if ((pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
        close_fd_slot(&app->job.pcm_fd);
    }
}

static void poll_supervised_job(player_app *app) {
    drain_job_status(app);
    drain_job_stderr(app);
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

    drain_job_status(app);
    drain_job_stderr(app);
    try_start_job_audio(app);
    close_fd_slot(&app->job.status_fd);
    close_fd_slot(&app->job.stderr_fd);
    close_fd_slot(&app->job.pcm_fd);

    if (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        return;
    }
    if (app->job.audio_started && app->has_audio) {
        app->job.state = FARI_JOB_PLAYING;
        app->needs_redraw = true;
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

static pid_t spawn_supervised_speak_child(int tfd, int status_pipe[2], int pcm_pipe[2], int stderr_pipe[2],
                                          const fari_route_item *item, const char *prep_val) {
    char bin_buf[256];
    char route_buf[128] = "";
    char prep_buf[64] = "";
    char status_fd_buf[16];
    char pcm_fd_buf[16];
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    snprintf(prep_buf, sizeof prep_buf, "%s", prep_val);
    snprintf(status_fd_buf, sizeof status_fd_buf, "%d", status_pipe[1]);
    snprintf(pcm_fd_buf, sizeof pcm_fd_buf, "%d", pcm_pipe[1]);

    char *argv[20];
    int argc = 0;
    char arg_speak[] = "speak";
    char arg_source[] = "--source";
    char arg_overlay[] = "overlay";
    char arg_surface[] = "--surface";
    char arg_status_fd[] = "--status-fd";
    char arg_pcm_fd[] = "--pcm-fd";
    char arg_prep[] = "--prep";
    char arg_setup[] = "--setup";
    char arg_route[] = "--route";

    argv[argc++] = bin_buf;
    argv[argc++] = arg_speak;
    argv[argc++] = arg_source;
    argv[argc++] = arg_overlay;
    argv[argc++] = arg_surface;
    argv[argc++] = arg_overlay;
    argv[argc++] = arg_status_fd;
    argv[argc++] = status_fd_buf;
    argv[argc++] = arg_pcm_fd;
    argv[argc++] = pcm_fd_buf;
    argv[argc++] = arg_prep;
    argv[argc++] = prep_buf;
    if (item != NULL && item->id[0] != '\0') {
        snprintf(route_buf, sizeof route_buf, "%s", item->id);
        argv[argc++] = item->is_setup ? arg_setup : arg_route;
        argv[argc++] = route_buf;
    }
    argv[argc] = NULL;

    pid_t child = fork();
    if (child != 0) {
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

static void submit_compose_speak(player_app *app) {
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

    persist_ui_state(app);
    stop_supervised_job(app);
    teardown_playback_pipeline(app);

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
    pid_t child = spawn_supervised_speak_child(tfd, status_pipe, pcm_pipe, stderr_pipe, item, prep_val);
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
    app->job = (supervised_job){
        .pid = child,
        .status_fd = status_pipe[0],
        .pcm_fd = pcm_pipe[0],
        .stderr_fd = stderr_pipe[0],
        .state = FARI_JOB_LOADING,
        .started_ms = mono_ms(),
    };
    snprintf(app->job.stage, sizeof app->job.stage, "Starting...");
    snprintf(app->job.route_label, sizeof app->job.route_label, "%s",
             (item != NULL && item->label[0] != '\0') ? item->label : app->catalog.default_route);

    if (app->mode == FARI_MODE_PLAYBACK) {
        morph_pill_size(app, app->saved_playback_w, app->saved_playback_h);
    } else {
        morph_to_mode(app, FARI_MODE_PLAYBACK);
    }
    app->needs_redraw = true;
}

static void trigger_capture_handoff(player_app *app, bool scroll_mode) {
    persist_ui_state(app);
    app->mode = FARI_MODE_CAPTURE_HANDOFF;
    /* Unmap the Wayland layer-shell surface BEFORE slurp/rotulus starts capturing. */
    if (app->resident_mode && app->layer != NULL) {
        hide_overlay_surface(app);
        (void)ush_layer_roundtrip(app->layer);
    } else {
        close_overlay_ui(app);
    }

    const fari_route_item *item = current_route_item(app);
    const char *backend = active_prep_backend(app);
    const char *prep_val = (app->prep_enabled && backend != NULL) ? backend : "none";

    char bin_buf[256];
    char route_buf[128] = "";
    char prep_buf[64] = "";
    snprintf(bin_buf, sizeof bin_buf, "%s", fari_cli_bin());
    snprintf(prep_buf, sizeof prep_buf, "%s", prep_val);

    char *argv[16];
    int argc = 0;
    char arg_region[] = "region";
    char arg_action_single[] = "single";
    char arg_action_scroll[] = "scroll";
    char arg_window[] = "--window";
    char arg_prep[] = "--prep";
    char arg_setup[] = "--setup";
    char arg_route[] = "--route";

    argv[argc++] = bin_buf;
    argv[argc++] = arg_region;
    argv[argc++] = scroll_mode ? arg_action_scroll : arg_action_single;
    argv[argc++] = arg_window;
    argv[argc++] = arg_prep;
    argv[argc++] = prep_buf;
    if (item != NULL && item->id[0] != '\0') {
        snprintf(route_buf, sizeof route_buf, "%s", item->id);
        argv[argc++] = item->is_setup ? arg_setup : arg_route;
        argv[argc++] = route_buf;
    }
    argv[argc] = NULL;

    (void)spawn_detached(argv, -1);
    if (!app->resident_mode) {
        app->quit = true;
    }
}

/* --- IPC server (8 playback verbs + open/customize mode morph) --- */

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
    stop_supervised_job(app);
    app->job.state = app->has_audio ? FARI_JOB_PLAYING : FARI_JOB_IDLE;
    app->job.error_class[0] = '\0';
    app->job.error_msg[0] = '\0';
    morph_to_mode(app, FARI_MODE_COMPOSE);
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
        app->need_daemon_warm = true;
    }
    app->needs_redraw = true;
}

static void handle_ipc_client(player_app *app, int fd) {
    char req[1024] = "";
    ssize_t n = read(fd, req, sizeof req - 1U);
    if (n <= 0) {
        return;
    }
    req[n] = '\0';
    char verb[32] = "";
    char arg[64] = "";
    if (!extract_json_string(req, "verb", verb, sizeof verb)) {
        const char *err = "{\"ok\": false, \"error\": \"missing verb\"}\n";
        (void)write(fd, err, strlen(err));
        return;
    }
    bool has_arg = extract_json_string(req, "arg", arg, sizeof arg);

    refresh_mpv_state(app);
    if (strcmp(verb, "pause") == 0) {
        if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
            int f = 1;
            app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &f);
        }
        app->paused = true;
        app->needs_redraw = true;
    } else if (strcmp(verb, "resume") == 0) {
        if (app->mpv != NULL && app->mpv_lib.set_property != NULL) {
            int f = 0;
            app->mpv_lib.set_property(app->mpv, "pause", MPV_FORMAT_FLAG, &f);
        }
        app->paused = false;
        app->needs_redraw = true;
    } else if (strcmp(verb, "toggle") == 0) {
        apply_toggle_pause(app);
    } else if (strcmp(verb, "speed") == 0 && has_arg) {
        apply_speed(app, strtod(arg, NULL), true);
    } else if (strcmp(verb, "seek") == 0 && has_arg) {
        double val = strtod(arg, NULL);
        if (arg[0] == '+' || arg[0] == '-') {
            apply_seek_abs(app, app->time_pos + val);
        } else {
            apply_seek_abs(app, val);
        }
    } else if (strcmp(verb, "replay") == 0) {
        apply_replay(app);
    } else if (strcmp(verb, "stop_playback") == 0) {
        stop_supervised_job(app);
        teardown_playback_pipeline(app);
        app->job.state = FARI_JOB_IDLE;
        if (app->resident_mode && app->mapped && app->mode == FARI_MODE_PLAYBACK) {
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
        char speak_text[512] = "";
        if (extract_json_string(req, "text", speak_text, sizeof speak_text) && speak_text[0] != '\0' &&
            app->editor != NULL) {
            (void)ush_text_area_set_text(app->editor, speak_text, strlen(speak_text));
        }
        submit_compose_speak(app);
    } else if (strcmp(verb, "retry") == 0) {
        submit_compose_speak(app);
    } else if (strcmp(verb, "back") == 0) {
        handle_job_back_to_compose(app);
    } else if (strcmp(verb, "open") == 0) {
        handle_open_or_customize_ipc(app, req, FARI_MODE_COMPOSE);
    } else if (strcmp(verb, "customize") == 0) {
        handle_open_or_customize_ipc(app, req, FARI_MODE_CUSTOMIZE);
    } else if (strcmp(verb, "theme") == 0 && has_arg) {
        fari_theme_mode tm = FARI_THEME_SYSTEM;
        if (player_theme_mode_from_name(arg, &tm) && player_appearance_set_theme_mode(&app->theme, tm)) {
            if (!app->explicit_theme) {
                (void)player_appearance_save(&app->theme);
            }
            app->needs_redraw = true;
        }
    } else if (strcmp(verb, "reset") == 0) {
        reset_overlay_defaults(app);
    }
    refresh_mpv_state(app);
    double buffered = app->has_audio ? pcm_stream_buffered_seconds(&app->stream) : 0.0;
    size_t compose_len = (app->editor != NULL) ? ush_text_area_text(app->editor).len : 0U;
    const fari_route_item *sel = current_route_item(app);
    const char *active_route = (sel != NULL && sel->id[0] != '\0') ? sel->id : app->catalog.default_route;
    const char *prep_be = active_prep_backend(app);
    uint32_t scale_num =
        (app->surface != NULL) ? ush_layer_surface_scale_num(app->surface) : (uint32_t)USH_LAYER_SCALE_UNIT;
    int tpw = (int)app->shm.pixel_w;
    int tph = (int)app->shm.pixel_h;
    if ((tpw == 0 || tph == 0) && app->surface != NULL) {
        uint32_t spw = 0U;
        uint32_t sph = 0U;
        ush_layer_surface_pixel_size(app->surface, &spw, &sph);
        tpw = (int)spw;
        tph = (int)sph;
    }
    char esc_stage[128] = "";
    char esc_err_cls[128] = "";
    char esc_err_msg[512] = "";
    char esc_route[160] = "";
    char esc_prep[64] = "";
    escape_json_str(app->job.stage, esc_stage, sizeof esc_stage);
    escape_json_str(app->job.error_class, esc_err_cls, sizeof esc_err_cls);
    escape_json_str(app->job.error_msg, esc_err_msg, sizeof esc_err_msg);
    escape_json_str(active_route, esc_route, sizeof esc_route);
    escape_json_str((prep_be != NULL) ? prep_be : "", esc_prep, sizeof esc_prep);
    char resp[2048];
    int m = snprintf(resp, sizeof resp,
                     "{\"ok\": true, \"mode\": \"%s\", \"mapped\": %s, \"resident\": %s, \"has_audio\": %s, "
                     "\"job_state\": \"%s\", \"job_running\": %s, \"job_stage\": \"%s\", "
                     "\"job_error_class\": \"%s\", \"job_error\": \"%s\", "
                     "\"route\": \"%s\", \"prep_enabled\": %s, \"prep_backend\": \"%s\", "
                     "\"theme_mode\": \"%s\", \"dark_theme\": %s, \"scale_num\": %u, "
                     "\"pixel_w\": %d, \"pixel_h\": %d, \"margin_left\": %d, \"margin_top\": %d, "
                     "\"compose_len\": %zu, \"time_pos\": %.3f, \"duration\": %.3f, "
                     "\"buffered_seconds\": %.3f, \"paused\": %s, \"speed\": %.3f, \"eof_reached\": %s, "
                     "\"seekable_ranges\": [{\"start\": 0.0, \"end\": %.3f}]}\n",
                     fari_mode_name(app->mode), app->mapped ? "true" : "false", app->resident_mode ? "true" : "false",
                     app->has_audio ? "true" : "false", fari_job_state_name(app->job.state),
                     app->job.pid > 0 ? "true" : "false", esc_stage, esc_err_cls, esc_err_msg, esc_route,
                     app->prep_enabled ? "true" : "false", esc_prep, player_theme_mode_name(app->theme.theme_mode),
                     app->theme.dark_theme ? "true" : "false", scale_num, tpw, tph, app->geom.margin_left,
                     app->geom.margin_top, compose_len, app->time_pos, buffered, buffered,
                     app->paused ? "true" : "false", app->speed, app->eof_reached ? "true" : "false", buffered);
    if (m > 0) {
        (void)write(fd, resp, (size_t)m);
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

static int open_ipc_server(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return -1;
    }
    unlink(path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof addr.sun_path) {
        close(fd);
        return -1;
    }
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof addr) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int bind_resident_ipc_server(const char *sock_path, const char *req_json, bool *woke_existing) {
    *woke_existing = false;
    char lock_path[300];
    int ln = snprintf(lock_path, sizeof lock_path, "%s.lock", sock_path);
    int lfd = -1;
    if (ln > 0 && (size_t)ln < sizeof lock_path) {
        lfd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (lfd >= 0) {
            while (flock(lfd, LOCK_EX) < 0 && errno == EINTR) {
            }
        }
    }
    if (try_wake_existing_ui(sock_path, req_json)) {
        *woke_existing = true;
        if (lfd >= 0) {
            (void)flock(lfd, LOCK_UN);
            close(lfd);
        }
        return -1;
    }
    int srv = open_ipc_server(sock_path);
    if (lfd >= 0) {
        (void)flock(lfd, LOCK_UN);
        close(lfd);
    }
    return srv;
}

static void build_wake_request(const player_app *app, bool has_cli_theme, fari_theme_mode cli_theme, char *out,
                               size_t cap) {
    const char *verb = (app->mode == FARI_MODE_CUSTOMIZE) ? "customize" : "open";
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
    float density = (app->theme.scale >= 0.80f && app->theme.scale <= 1.35f) ? app->theme.scale : 1.0f;
    return snap_font_px(13.5f * density, surface_scale_f(app));
}

static ush_text_area_ops build_editor_ops(player_app *app, ush_text_measure_umber_ctx *mctx) {
    *mctx = (ush_text_measure_umber_ctx){
        .core = app->graphics,
        .size = editor_font_px(app),
        .weight = 400,
        .family = USH_FONT_FAMILY_SANS,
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
    fari_customize_layout L = fari_layout_customize((float)app->geom.width, (float)app->geom.height, app->has_prev_mode);
    if (act == ACTION_SLIDER_OPACITY) {
        app->theme.opacity = fari_slider_value_from_x(L.slider_opacity, px, 0.65f, 1.00f);
        app->theme.bg_rgba = player_appearance_bg_with_opacity(&app->theme);
    } else if (act == ACTION_SLIDER_SCALE) {
        app->theme.scale = fari_slider_value_from_x(L.slider_scale, px, 0.85f, 1.20f);
    } else if (act == ACTION_SLIDER_RADIUS) {
        app->theme.corner_radius = fari_slider_value_from_x(L.slider_radius, px, 6.0f, 26.0f);
    }
    (void)player_appearance_save(&app->theme);
    app->needs_redraw = true;
}

static void apply_waveform_scrub(player_app *app, float px) {
    fari_playback_layout L = fari_layout_playback((float)app->geom.width, (float)app->geom.height);
    if (L.waveform.w <= 0.0f) {
        return;
    }
    double frac = (double)(px - L.waveform.x) / (double)L.waveform.w;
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
           (app->job.state == FARI_JOB_LOADING || app->job.state == FARI_JOB_REFUSED ||
            app->job.state == FARI_JOB_FAILED);
}

static fari_hit_result hit_test_app(const player_app *app, float w, float h, float px, float py) {
    if (playback_showing_job_status(app)) {
        return fari_hit_test_job(app->job.state, w, h, px, py);
    }
    return fari_hit_test(app->mode, w, h, px, py, app->has_audio, app->dropdown_open, app->catalog.count,
                         app->has_prev_mode);
}

/* --- Pointer & keyboard callbacks --- */

static void on_overlay_pointer(void *user_data, const ush_layer_pointer_event *ev) {
    player_app *app = user_data;
    if (ev->kind == USH_LAYER_POINTER_ENTER) {
        app->pointer_enter_serial = ev->serial;
        app->pointer_x = ev->x;
        app->pointer_y = ev->y;
        app->has_last_cursor = false;
    } else if (ev->kind == USH_LAYER_POINTER_LEAVE) {
        app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
        app->needs_redraw = true;
        return;
    } else if (ev->kind == USH_LAYER_POINTER_MOTION) {
        app->pointer_x = ev->x;
        app->pointer_y = ev->y;
    }

    float w = (float)app->geom.width;
    float h = (float)app->geom.height;
    float px = (float)ev->x;
    float py = (float)ev->y;

    if (ev->kind == USH_LAYER_POINTER_AXIS) {
        if (app->mode == FARI_MODE_COMPOSE) {
            fari_compose_layout L = fari_layout_compose(w, h, app->has_audio, app->dropdown_open, app->catalog.count);
            if (app->dropdown_open && fari_rect_contains(L.dropdown_panel, px, py)) {
                if (ev->axis_value > 0.0 && app->dropdown_scroll + L.dropdown_visible_count < app->catalog.count) {
                    app->dropdown_scroll += 1U;
                    app->needs_redraw = true;
                } else if (ev->axis_value < 0.0 && app->dropdown_scroll > 0U) {
                    app->dropdown_scroll -= 1U;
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
        } else if (app->mode == FARI_MODE_PLAYBACK && !playback_showing_job_status(app)) {
            int steps = 0;
            if (ev->axis_discrete != 0) {
                steps = -ev->axis_discrete;
            } else if (ev->axis_value < 0.0) {
                steps = 1;
            } else if (ev->axis_value > 0.0) {
                steps = -1;
            }
            if (steps != 0) {
                fari_playback_layout L = fari_layout_playback(w, h);
                if (fari_rect_contains(L.waveform, px, py) && app->has_audio) {
                    apply_seek_abs(app, app->time_pos + (double)steps * 2.0);
                } else if (fari_rect_contains(L.btn_speed, px, py)) {
                    apply_speed(app, fari_speed_step(app->speed, steps), true);
                }
            }
        }
        return;
    }

    if (ev->kind == USH_LAYER_POINTER_MOTION) {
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
            app->morph.active = false;
            apply_surface_geometry(app, true);
            app->needs_redraw = true;
            return;
        }
        if (app->active_action == ACTION_TEXT_SELECT && app->editor != NULL) {
            fari_compose_layout L = fari_layout_compose(w, h, app->has_audio, false, app->catalog.count);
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
        if (app->active_action == ACTION_SCRUB_WAVEFORM) {
            apply_waveform_scrub(app, px);
            return;
        }
        if (app->active_action == ACTION_SLIDER_OPACITY || app->active_action == ACTION_SLIDER_SCALE ||
            app->active_action == ACTION_SLIDER_RADIUS) {
            apply_customizer_slider(app, app->active_action, px);
            return;
        }
        fari_hit_result hit = hit_test_app(app, w, h, px, py);
        if (hit.kind != app->hover_hit.kind || hit.item_index != app->hover_hit.item_index) {
            app->hover_hit = hit;
            app->needs_redraw = true;
        }
        fari_cursor_hint cur_hint =
            (hit.kind == FARI_HIT_PREP_TOGGLE && active_prep_backend(app) == NULL)
                ? FARI_CURSOR_DEFAULT
                : fari_cursor_for_hit(hit.kind, false);
        update_cursor_shape(app, to_layer_cursor(cur_hint));
        return;
    }

    if (ev->kind == USH_LAYER_POINTER_BUTTON && ev->button == BTN_LEFT) {
        if (!ev->pressed) {
            if (app->active_action == ACTION_TEXT_SELECT && app->editor != NULL) {
                (void)ush_text_area_mouse_up(app->editor);
            }
            if (app->active_action == ACTION_DRAG_SURFACE || app->active_action == ACTION_RESIZE_RIGHT ||
                app->active_action == ACTION_RESIZE_BOTTOM || app->active_action == ACTION_RESIZE_CORNER) {
                persist_ui_state(app);
            }
            bool was_drag = (app->active_action == ACTION_DRAG_SURFACE);
            app->active_action = ACTION_NONE;
            app->drag_dirty = false;
            fari_hit_result hit = hit_test_app(app, w, h, px, py);
            update_cursor_shape(app, to_layer_cursor(fari_cursor_for_hit(hit.kind, false)));
            if (!was_drag) {
                app->needs_redraw = true;
            }
            return;
        }

        fari_hit_result hit = hit_test_app(app, w, h, px, py);
        if (app->dropdown_open && hit.kind != FARI_HIT_ROUTE_ITEM && hit.kind != FARI_HIT_ROUTE_PICKER) {
            app->dropdown_open = false;
            app->needs_redraw = true;
        }

        switch (hit.kind) {
        case FARI_HIT_DRAG:
            app->active_action = ACTION_DRAG_SURFACE;
            app->grab_local_x = ev->x;
            app->grab_local_y = ev->y;
            app->drag_dirty = false;
            app->morph.active = false;
            update_cursor_shape(app, USH_LAYER_CURSOR_GRABBING);
            break;
        case FARI_HIT_RESIZE_RIGHT:
        case FARI_HIT_RESIZE_BOTTOM:
        case FARI_HIT_RESIZE_CORNER:
            app->active_action = (hit.kind == FARI_HIT_RESIZE_RIGHT)
                                     ? ACTION_RESIZE_RIGHT
                                     : ((hit.kind == FARI_HIT_RESIZE_BOTTOM) ? ACTION_RESIZE_BOTTOM : ACTION_RESIZE_CORNER);
            app->resize_start_w = app->geom.width;
            app->resize_start_h = app->geom.height;
            app->resize_start_x = ev->x;
            app->resize_start_y = ev->y;
            app->morph.active = false;
            break;
        case FARI_HIT_TEXT_AREA:
            if (app->editor != NULL) {
                fari_compose_layout L = fari_layout_compose(w, h, app->has_audio, false, app->catalog.count);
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
        case FARI_HIT_BTN_SPEAK:
            submit_compose_speak(app);
            break;
        case FARI_HIT_BTN_REGION:
            trigger_capture_handoff(app, false);
            break;
        case FARI_HIT_BTN_SCROLL:
            trigger_capture_handoff(app, true);
            break;
        case FARI_HIT_BTN_CUSTOMIZE:
            morph_to_mode(app, FARI_MODE_CUSTOMIZE);
            break;
        case FARI_HIT_BTN_BACK_PLAYBACK:
            if (app->has_audio) {
                morph_to_mode(app, FARI_MODE_PLAYBACK);
            }
            break;
        case FARI_HIT_ROUTE_PICKER:
            if (app->catalog.count > 1U) {
                app->dropdown_open = !app->dropdown_open;
                if (app->dropdown_open && app->selected_idx >= (size_t)FARI_MAX_DROPDOWN_VISIBLE) {
                    app->dropdown_scroll = app->selected_idx - (size_t)FARI_MAX_DROPDOWN_VISIBLE + 1U;
                } else {
                    app->dropdown_scroll = 0U;
                }
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_ROUTE_ITEM:
            if (hit.item_index >= 0) {
                size_t idx = app->dropdown_scroll + (size_t)hit.item_index;
                if (idx < app->catalog.count) {
                    app->selected_idx = idx;
                    app->dropdown_open = false;
                    if (active_prep_backend(app) == NULL) {
                        app->prep_enabled = false;
                    }
                    persist_ui_state(app);
                    maybe_warm_kokoro_daemon(app);
                    app->needs_redraw = true;
                }
            }
            break;
        case FARI_HIT_PREP_TOGGLE:
            if (active_prep_backend(app) != NULL) {
                app->prep_enabled = !app->prep_enabled;
                persist_ui_state(app);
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
        case FARI_HIT_BTN_REPLAY:
            apply_replay(app);
            break;
        case FARI_HIT_BTN_COMPOSE:
            morph_to_mode(app, FARI_MODE_COMPOSE);
            break;
        case FARI_HIT_BTN_RETRY:
            submit_compose_speak(app);
            break;
        case FARI_HIT_BTN_BACK_COMPOSE:
            handle_job_back_to_compose(app);
            break;
        case FARI_HIT_THEME_MODE:
            if (hit.item_index >= 0 &&
                player_appearance_set_theme_mode(&app->theme, (fari_theme_mode)hit.item_index)) {
                app->explicit_theme = false;
                (void)player_appearance_save(&app->theme);
                app->needs_redraw = true;
            }
            break;
        case FARI_HIT_ACCENT:
            if (hit.item_index >= 0 && player_appearance_apply_accent(&app->theme, (uint32_t)hit.item_index)) {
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
            if (app->has_prev_mode) {
                morph_to_mode(app, app->prev_mode);
            } else {
                morph_to_mode(app, app->has_audio ? FARI_MODE_PLAYBACK : FARI_MODE_COMPOSE);
            }
            break;
        case FARI_HIT_BTN_CLOSE:
            dismiss_overlay(app);
            break;
        case FARI_HIT_NONE:
        default:
            break;
        }
    }
}

static void on_overlay_key(void *user_data, const ush_layer_key_event *ev) {
    player_app *app = user_data;
    if (ev->kind == USH_LAYER_KEY_ENTER) {
        if (app->editor != NULL && app->mode == FARI_MODE_COMPOSE) {
            ush_text_area_set_focused(app->editor, true, mono_ms());
            app->needs_redraw = true;
        }
        return;
    }
    if (ev->kind == USH_LAYER_KEY_LEAVE) {
        app->active_mods = 0U;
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
            if (app->dropdown_open) {
                app->dropdown_open = false;
                app->needs_redraw = true;
            } else if (app->has_audio) {
                morph_to_mode(app, FARI_MODE_PLAYBACK);
            } else {
                dismiss_overlay(app);
            }
        } else if (app->mode == FARI_MODE_CUSTOMIZE) {
            if (app->has_prev_mode) {
                morph_to_mode(app, app->prev_mode);
            } else {
                dismiss_overlay(app);
            }
        }
        return;
    }

    if (app->mode == FARI_MODE_COMPOSE && app->editor != NULL) {
        if (ev->key == USH_KEY_ENTER && (ev->mods & USH_MOD_CTRL) != 0U) {
            submit_compose_speak(app);
            return;
        }
        fari_compose_layout L = fari_layout_compose((float)app->geom.width, (float)app->geom.height, app->has_audio,
                                                    app->dropdown_open, app->catalog.count);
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
        if (handled || changed) {
            app->needs_redraw = true;
        }
    }
}

/* --- Drawing helpers (umber GPU command list) --- */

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

static uint16_t push_clip(draw_ctx *d, fari_rect r) {
    if (d->clip_count >= (uint32_t)MAX_DRAW_CLIPS) {
        return 0U;
    }
    int32_t *slot = &d->clips[d->clip_count * 4U];
    umber_snap_clip(r.x, r.y, r.w, r.h, d->scale_x, d->scale_y, slot);
    d->clip_count += 1U;
    return (uint16_t)d->clip_count;
}

static void push_fill_radii(draw_ctx *d, fari_rect r, const float radii[4], uint32_t colour, uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x, r.y, r.w, r.h, d->scale_x, d->scale_y);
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
    float radii[4] = {radius, radius, radius, radius};
    push_fill_radii(d, r, radii, colour, clip);
}

static void push_border(draw_ctx *d, fari_rect r, float radius, float width_px, uint32_t colour, uint16_t clip) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || r.w <= 0.0f || r.h <= 0.0f) {
        return;
    }
    umber_rect sr = umber_snap_rect(r.x, r.y, r.w, r.h, d->scale_x, d->scale_y);
    if (sr.w <= 0.0f || sr.h <= 0.0f) {
        return;
    }
    float ts = d->text_scale;
    float rad = radius * ts;
    float bw = fmaxf(1.0f, roundf(width_px * ts));
    d->cmds[d->count++] = (umber_command){
        .kind = UMBER_BORDER,
        .clip = clip,
        .x = sr.x,
        .y = sr.y,
        .w = sr.w,
        .h = sr.h,
        .radii = {rad, rad, rad, rad},
        .colour = colour,
        .p = {bw, 0.0f, 0.0f, 0.0f},
    };
}

static void push_text(draw_ctx *d, umber *graphics, fari_rect box, const char *str, float font_size, int weight,
                      uint32_t colour, uint16_t clip, bool center_x, bool center_y) {
    if (d->count >= (uint32_t)MAX_DRAW_CMDS || str == NULL || str[0] == '\0') {
        return;
    }
    umber_rect sb = umber_snap_rect(box.x, box.y, box.w, box.h, d->scale_x, d->scale_y);
    if (sb.w <= 0.0f || sb.h <= 0.0f) {
        return;
    }
    float px_size = snap_font_px(font_size, d->text_scale);

    char ellip[192];
    const char *draw_str = str;
    size_t draw_len = strlen(str);
    umber_extent ext = {.width = 0.0f, .line = px_size * 1.25f, .lines = 1U};

    if (graphics != NULL && sb.w > 4.0f) {
        if (umber_ellipsize(graphics, str, (uint32_t)draw_len, px_size, weight, USH_FONT_FAMILY_SANS, sb.w,
                            UMBER_ELLIPSIZE_END, ellip, sizeof ellip, &ext)) {
            draw_str = ellip;
            draw_len = strlen(ellip);
        } else {
            ext = umber_measure(graphics, str, (uint32_t)draw_len, px_size, weight, USH_FONT_FAMILY_SANS, 0.0f, NULL,
                                0U);
        }
    }
    if (draw_len == 0U) {
        return;
    }
    const char *owned = arena_copy(d, draw_str, draw_len);
    if (owned == NULL) {
        return;
    }
    float tx = sb.x;
    if (center_x && ext.width > 0.0f && sb.w > ext.width) {
        tx = floorf(sb.x + (sb.w - ext.width) * 0.5f + 0.5f);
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
        .p = {px_size, (float)weight, 0.0f, 0.0f},
        .ref = USH_FONT_FAMILY_SANS,
        .length = (uint32_t)draw_len,
        .text = owned,
    };
}

static uint32_t blend_alpha(uint32_t rgba, uint8_t alpha) {
    return (rgba & 0x00FFFFFFU) | ((uint32_t)alpha << 24U);
}

static uint32_t accent_text_colour(const player_appearance *theme) {
    uint32_t c = (theme != NULL) ? theme->accent_rgba : pack_ui_rgba(0x4DU, 0xA6U, 0xE8U, 0xFFU);
    float r = (float)(c & 0xFFU) / 255.0f;
    float g = (float)((c >> 8U) & 0xFFU) / 255.0f;
    float b = (float)((c >> 16U) & 0xFFU) / 255.0f;
    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return (luma > 0.45f) ? pack_ui_rgba(0x14U, 0x16U, 0x1CU, 0xFFU) : pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0xFFU);
}

static uint32_t subtle_button_fill(const player_appearance *th) {
    return th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x1AU) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x14U);
}

static uint32_t status_badge_colour(const player_appearance *th, bool is_refused) {
    if (th->dark_theme) {
        return is_refused ? pack_ui_rgba(0xF5U, 0xB9U, 0x71U, 0xFFU) : pack_ui_rgba(0xF0U, 0x71U, 0x78U, 0xFFU);
    }
    return is_refused ? pack_ui_rgba(0xB4U, 0x69U, 0x0EU, 0xFFU) : pack_ui_rgba(0xC9U, 0x37U, 0x48U, 0xFFU);
}

static void draw_pill_button(draw_ctx *d, umber *g, fari_rect r, const char *label, float font_px, uint32_t fill,
                             uint32_t text_col, uint32_t border_col, bool hovered) {
    uint32_t bg = hovered ? blend_alpha(fill, (uint8_t)(((fill >> 24U) < 220U) ? ((fill >> 24U) + 32U) : 255U)) : fill;
    push_fill(d, r, 7.0f, bg, 0U);
    if ((border_col >> 24U) > 0U) {
        push_border(d, r, 7.0f, 1.0f, border_col, 0U);
    }
    fari_rect inner = {r.x + 5.0f, r.y, fmaxf(4.0f, r.w - 10.0f), r.h};
    push_text(d, g, inner, label, font_px, 500, text_col, 0U, true, true);
}

static void draw_compose_ui(player_app *app, draw_ctx *d, float w, float h) {
    const player_appearance *th = &app->theme;
    float ui_s = (th->scale >= 0.80f && th->scale <= 1.35f) ? th->scale : 1.0f;
    fari_compose_layout L = fari_layout_compose(w, h, app->has_audio, app->dropdown_open, app->catalog.count);

    uint32_t subtle_btn = subtle_button_fill(th);
    uint32_t accent_btn_fg = accent_text_colour(th);

    /* Header */
    fari_rect title_box = {L.header.x, L.header.y, 120.0f, L.header.h};
    push_text(d, app->graphics, title_box, "fari", 13.0f * ui_s, 600, th->text_rgba, 0U, false, true);
    if (app->has_audio) {
        draw_pill_button(d, app->graphics, L.btn_back_playback, "Pill", 11.0f * ui_s, subtle_btn, th->text_rgba,
                         th->border_rgba, app->hover_hit.kind == FARI_HIT_BTN_BACK_PLAYBACK);
    }
    draw_pill_button(d, app->graphics, L.btn_customize, "UI", 10.5f * ui_s, subtle_btn, th->muted_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_CUSTOMIZE);
    draw_pill_button(d, app->graphics, L.btn_close, "x", 12.0f * ui_s, subtle_btn, th->muted_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_CLOSE);

    /* Multiline wrapped text area */
    push_fill(d, L.text_area, 9.0f, th->surface_rgba, 0U);
    uint32_t ed_border = (app->editor != NULL && ush_text_area_is_focused(app->editor))
                             ? blend_alpha(th->accent_rgba, 180U)
                             : th->border_rgba;
    push_border(d, L.text_area, 9.0f, 1.0f, ed_border, 0U);

    if (app->editor != NULL) {
        uint16_t clip_id = push_clip(d, L.text_inner);
        umber_rect ti = umber_snap_rect(L.text_inner.x, L.text_inner.y, L.text_inner.w, L.text_inner.h, d->scale_x,
                                        d->scale_y);
        float ts = d->text_scale;
        ush_text_measure_umber_ctx mctx = {0};
        ush_text_area_ops ops = build_editor_ops(app, &mctx);
        float inner_w_px = ti.w;
        float inner_h_px = ti.h;
        ush_text_area_ensure_layout(app->editor, inner_w_px, &ops);

        ush_text_view tv = ush_text_area_text(app->editor);
        if (tv.len == 0U) {
            push_text(d, app->graphics, L.text_inner, "Type or paste text to speak... (Ctrl+Enter)", 12.5f * ui_s,
                      400, th->muted_rgba, clip_id, false, false);
        } else {
            /* Selection highlights */
            if (ush_text_area_has_selection(app->editor)) {
                ush_rect sel_rects[32];
                size_t sc = ush_text_area_selection_rects(app->editor, inner_w_px, inner_h_px, &ops, sel_rects, 32U);
                uint32_t sel_col = blend_alpha(th->accent_rgba, 96U);
                for (size_t i = 0U; i < sc && d->count < (uint32_t)MAX_DRAW_CMDS; ++i) {
                    d->cmds[d->count++] = (umber_command){
                        .kind = UMBER_FILL,
                        .clip = clip_id,
                        .x = ti.x + roundf(sel_rects[i].x),
                        .y = ti.y + roundf(sel_rects[i].y),
                        .w = fmaxf(1.0f, roundf(sel_rects[i].width)),
                        .h = fmaxf(1.0f, roundf(sel_rects[i].height)),
                        .radii = {2.0f * ts, 2.0f * ts, 2.0f * ts, 2.0f * ts},
                        .colour = sel_col,
                    };
                }
            }

            /* Wrapped text lines */
            float scroll_y = ush_text_area_scroll_y(app->editor);
            size_t lcount = ush_text_area_line_count(app->editor);
            for (size_t i = 0U; i < lcount && d->count < (uint32_t)MAX_DRAW_CMDS; ++i) {
                ush_text_area_line line = {0};
                if (!ush_text_area_line_at(app->editor, i, &line)) {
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
                    .colour = th->text_rgba,
                    .p = {mctx.size, 400.0f, 1.0f, 0.0f},
                    .ref = USH_FONT_FAMILY_SANS,
                    .length = (uint32_t)llen,
                    .text = owned,
                };
            }
        }

        /* Caret */
        if (ush_text_area_is_focused(app->editor)) {
            ush_rect cr = {0};
            if (ush_text_area_caret_rect(app->editor, inner_w_px, &ops, &cr) &&
                d->count < (uint32_t)MAX_DRAW_CMDS) {
                d->cmds[d->count++] = (umber_command){
                    .kind = UMBER_FILL,
                    .clip = clip_id,
                    .x = ti.x + roundf(cr.x),
                    .y = ti.y + roundf(cr.y),
                    .w = fmaxf(1.0f, roundf(1.5f * ts)),
                    .h = roundf(fmaxf(cr.height, mctx.size * 1.15f)),
                    .colour = th->accent_rgba,
                };
            }
        }
    }

    /* Two persisted overlay knobs: (1) Model / Setup selector, (2) Prep toggle */
    const fari_route_item *sel = current_route_item(app);
    char route_pill_text[160] = "local:kokoro  [local  free]";
    if (sel != NULL) {
        char price_buf[32];
        fari_catalog_format_price(sel, price_buf, sizeof price_buf);
        snprintf(route_pill_text, sizeof route_pill_text, "%s%s  [%s  %s]", sel->is_setup ? "setup:" : "", sel->label,
                 sel->badge[0] != '\0' ? sel->badge : "route", price_buf);
    }
    push_fill(d, L.route_picker, 7.0f,
              app->hover_hit.kind == FARI_HIT_ROUTE_PICKER ? blend_alpha(th->surface_rgba, 255U) : subtle_btn, 0U);
    push_border(d, L.route_picker, 7.0f, 1.0f, app->dropdown_open ? th->accent_rgba : th->border_rgba, 0U);
    fari_rect rp_inner = {L.route_picker.x + 8.0f, L.route_picker.y, fmaxf(10.0f, L.route_picker.w - 16.0f),
                          L.route_picker.h};
    push_text(d, app->graphics, rp_inner, route_pill_text, 11.2f * ui_s, 500, th->text_rgba, 0U, false, true);

    const char *prep_be = active_prep_backend(app);
    char prep_label[64];
    uint32_t prep_fill = subtle_btn;
    uint32_t prep_border = th->border_rgba;
    uint32_t prep_fg = th->text_rgba;
    bool prep_hover = false;
    if (prep_be == NULL) {
        snprintf(prep_label, sizeof prep_label, "set [prep] backend in config");
        prep_fill = th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x0CU) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x0AU);
        prep_border = blend_alpha(th->border_rgba, 24U);
        prep_fg = blend_alpha(th->muted_rgba, 185U);
    } else if (app->prep_enabled) {
        snprintf(prep_label, sizeof prep_label, "Prep: %s", prep_be);
        prep_fill = blend_alpha(th->accent_rgba, 55U);
        prep_border = blend_alpha(th->accent_rgba, 200U);
        prep_hover = (app->hover_hit.kind == FARI_HIT_PREP_TOGGLE);
    } else {
        snprintf(prep_label, sizeof prep_label, "Prep: Off");
        prep_hover = (app->hover_hit.kind == FARI_HIT_PREP_TOGGLE);
    }
    draw_pill_button(d, app->graphics, L.prep_toggle, prep_label, (prep_be == NULL ? 9.8f : 11.0f) * ui_s, prep_fill,
                     prep_fg, prep_border, prep_hover);

    /* Action buttons: Speak, Region, Scroll */
    draw_pill_button(d, app->graphics, L.btn_speak, "Speak", 12.2f * ui_s, th->accent_rgba, accent_btn_fg, 0U,
                     app->hover_hit.kind == FARI_HIT_BTN_SPEAK);
    draw_pill_button(d, app->graphics, L.btn_region, "Region", 11.8f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_REGION);
    draw_pill_button(d, app->graphics, L.btn_scroll, "Scroll", 11.8f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_SCROLL);

    /* Inline route/setup selector popover when expanded */
    if (app->dropdown_open && L.dropdown_visible_count > 0U) {
        push_fill(d, L.dropdown_panel, 9.0f, blend_alpha(th->bg_rgba, 250U), 0U);
        push_border(d, L.dropdown_panel, 9.0f, 1.2f, th->accent_rgba, 0U);
        for (uint32_t i = 0U; i < L.dropdown_visible_count; ++i) {
            size_t idx = app->dropdown_scroll + (size_t)i;
            if (idx >= app->catalog.count) {
                break;
            }
            const fari_route_item *it = &app->catalog.items[idx];
            bool is_sel = (idx == app->selected_idx);
            bool is_hov = (app->hover_hit.kind == FARI_HIT_ROUTE_ITEM && app->hover_hit.item_index == (int32_t)i);
            if (is_sel || is_hov) {
                push_fill(d, L.dropdown_items[i], 5.0f,
                          is_sel ? blend_alpha(th->accent_rgba, 72U) : subtle_btn, 0U);
            }
            char price_buf[32];
            char row_label[160];
            fari_catalog_format_price(it, price_buf, sizeof price_buf);
            snprintf(row_label, sizeof row_label, "%s%s  [%s  %s]", it->is_setup ? "setup:" : "", it->label,
                     it->badge[0] != '\0' ? it->badge : "route", price_buf);
            fari_rect tx = {L.dropdown_items[i].x + 6.0f, L.dropdown_items[i].y,
                            fmaxf(12.0f, L.dropdown_items[i].w - 12.0f), L.dropdown_items[i].h};
            push_text(d, app->graphics, tx, row_label, 11.0f * ui_s, is_sel ? 600 : 400, th->text_rgba, 0U, false,
                      true);
        }
    }
}

static void format_timecode(double secs, char *out, size_t cap) {
    if (secs < 0.0 || !isfinite(secs)) {
        secs = 0.0;
    }
    int total = (int)floor(secs + 0.5);
    snprintf(out, cap, "%d:%02d", total / 60, total % 60);
}

static void draw_playback_loading(player_app *app, draw_ctx *d, float w, float h) {
    const player_appearance *th = &app->theme;
    float ui_s = (th->scale >= 0.80f && th->scale <= 1.35f) ? th->scale : 1.0f;
    fari_job_layout L = fari_layout_job_status(w, h, false);

    push_fill(d, L.status_bar, 5.0f,
              th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x14U) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x12U), 0U);
    const size_t bars = 28U;
    float step = L.status_bar.w / (float)bars;
    float bar_w = (step > 3.0f) ? (step - 1.6f) : fmaxf(1.5f, step * 0.72f);
    float mid_y = L.status_bar.y + L.status_bar.h * 0.5f;
    float max_bh = fmaxf(4.0f, L.status_bar.h - 6.0f);
    double elapsed_s = (double)(mono_ms() - app->job.started_ms) / 1000.0;
    double head = fmod(elapsed_s * 1.15, 1.0);
    uint32_t dim_col =
        th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x44U) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x38U);

    for (size_t i = 0U; i < bars; ++i) {
        double pos = (double)i / (double)bars;
        float energy = 0.28f;
        uint32_t col = dim_col;
        if (!th->reduced_motion) {
            double dist = fabs(pos - head);
            if (dist > 0.5) {
                dist = 1.0 - dist;
            }
            double pulse = fmax(0.0, 1.0 - dist * 4.5);
            energy = 0.22f + 0.74f * (float)(pulse * pulse);
            if (pulse > 0.25) {
                uint8_t alpha = (uint8_t)(110.0 + 145.0 * pulse);
                col = blend_alpha(th->accent_rgba, alpha);
            }
        } else if (i % 4U == 0U) {
            energy = 0.55f;
            col = blend_alpha(th->accent_rgba, 180U);
        }
        float bh = energy * max_bh;
        fari_rect bar = {L.status_bar.x + (float)i * step + 0.5f, mid_y - bh * 0.5f, bar_w, bh};
        push_fill(d, bar, 1.5f, col, 0U);
    }

    char el_buf[24];
    snprintf(el_buf, sizeof el_buf, "%.1fs", elapsed_s);
    push_text(d, app->graphics, L.elapsed_label, el_buf, 10.5f * ui_s, 500, th->muted_rgba, 0U, true, true);

    char stage_line[180];
    if (app->job.route_label[0] != '\0') {
        snprintf(stage_line, sizeof stage_line, "%s  %s",
                 app->job.stage[0] != '\0' ? app->job.stage : "Starting...", app->job.route_label);
    } else {
        snprintf(stage_line, sizeof stage_line, "%s", app->job.stage[0] != '\0' ? app->job.stage : "Starting...");
    }
    push_text(d, app->graphics, L.message_area, stage_line, 11.0f * ui_s, 500, th->text_rgba, 0U, false, true);

    uint32_t subtle_btn = subtle_button_fill(th);
    draw_pill_button(d, app->graphics, L.btn_back, "Back", 10.5f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_BACK_COMPOSE);
    draw_pill_button(d, app->graphics, L.btn_close, "x", 10.5f * ui_s, subtle_btn, th->muted_rgba, 0U,
                     app->hover_hit.kind == FARI_HIT_BTN_CLOSE);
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

static void split_two_lines(const char *msg, size_t target_chars, char *line1, size_t cap1, char *line2, size_t cap2) {
    line1[0] = '\0';
    line2[0] = '\0';
    if (msg == NULL || msg[0] == '\0') {
        return;
    }
    size_t len = strlen(msg);
    if (len <= target_chars) {
        copy_bounded(line1, cap1, msg, len);
        return;
    }
    size_t cut = target_chars;
    while (cut > target_chars / 2U && msg[cut] != ' ') {
        --cut;
    }
    if (msg[cut] != ' ') {
        cut = target_chars;
    }
    copy_bounded(line1, cap1, msg, cut);
    const char *rest = msg + cut;
    while (*rest == ' ') {
        ++rest;
    }
    copy_bounded(line2, cap2, rest, strlen(rest));
}

static void draw_playback_error(player_app *app, draw_ctx *d, float w, float h) {
    const player_appearance *th = &app->theme;
    float ui_s = (th->scale >= 0.80f && th->scale <= 1.35f) ? th->scale : 1.0f;
    fari_job_layout L = fari_layout_job_status(w, h, true);
    bool is_refused = (app->job.state == FARI_JOB_REFUSED);
    uint32_t badge_col = status_badge_colour(th, is_refused);
    const char *kind_label = is_refused ? "Refused" : "Failed";

    if (L.message_area.h >= 34.0f) {
        char header[128];
        if (app->job.error_class[0] != '\0') {
            snprintf(header, sizeof header, "%s: %s", kind_label, app->job.error_class);
        } else {
            snprintf(header, sizeof header, "%s", kind_label);
        }
        fari_rect hdr_box = {L.message_area.x, L.message_area.y, L.message_area.w, 15.0f};
        push_text(d, app->graphics, hdr_box, header, 11.0f * ui_s, 600, badge_col, 0U, false, true);

        char line1[160];
        char line2[160];
        size_t chars_per_line = (size_t)fmaxf(32.0f, L.message_area.w / (6.4f * ui_s));
        split_two_lines(app->job.error_msg, chars_per_line, line1, sizeof line1, line2, sizeof line2);
        float row_h = (line2[0] != '\0') ? floorf((L.message_area.h - 16.0f) * 0.5f) : (L.message_area.h - 16.0f);
        fari_rect r1 = {L.message_area.x, L.message_area.y + 16.0f, L.message_area.w, fmaxf(13.0f, row_h)};
        push_text(d, app->graphics, r1, line1, 10.4f * ui_s, 400, th->text_rgba, 0U, false, true);
        if (line2[0] != '\0') {
            fari_rect r2 = {L.message_area.x, r1.y + r1.h, L.message_area.w, fmaxf(13.0f, row_h)};
            push_text(d, app->graphics, r2, line2, 10.4f * ui_s, 400, th->muted_rgba, 0U, false, true);
        }
    } else {
        char one_line[300];
        snprintf(one_line, sizeof one_line, "%s: %s", kind_label, app->job.error_msg);
        push_text(d, app->graphics, L.message_area, one_line, 10.6f * ui_s, 500, badge_col, 0U, false, true);
    }

    uint32_t subtle_btn = subtle_button_fill(th);
    draw_pill_button(d, app->graphics, L.btn_retry, "Retry", 11.0f * ui_s, th->accent_rgba, accent_text_colour(th), 0U,
                     app->hover_hit.kind == FARI_HIT_BTN_RETRY);
    draw_pill_button(d, app->graphics, L.btn_back, "Back", 11.0f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_BACK_COMPOSE);
    draw_pill_button(d, app->graphics, L.btn_close, "x", 10.5f * ui_s, subtle_btn, th->muted_rgba, 0U,
                     app->hover_hit.kind == FARI_HIT_BTN_CLOSE);
}

static void format_speed_label(double speed, char *out, size_t cap) {
    double tenths = speed * 10.0;
    if (fabs(tenths - round(tenths)) < 0.01) {
        snprintf(out, cap, "%.1fx", speed);
    } else {
        snprintf(out, cap, "%.2fx", speed);
    }
}

static void draw_speed_segmented(const player_app *app, draw_ctx *d, const fari_playback_layout *L, uint32_t subtle_btn,
                                 float ui_s) {
    const player_appearance *th = &app->theme;
    uint32_t hover_bg =
        blend_alpha(subtle_btn, (uint8_t)(((subtle_btn >> 24U) < 220U) ? ((subtle_btn >> 24U) + 32U) : 255U));
    push_fill(d, L->btn_speed, 7.0f, subtle_btn, 0U);

    if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_DEC && app->speed > 0.251) {
        float r_left[4] = {7.0f, 0.0f, 0.0f, 7.0f};
        push_fill_radii(d, L->btn_speed_dec, r_left, hover_bg, 0U);
    } else if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_RESET) {
        float r_mid[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        push_fill_radii(d, L->btn_speed_mid, r_mid, hover_bg, 0U);
    } else if (app->hover_hit.kind == FARI_HIT_BTN_SPEED_INC && app->speed < 3.999) {
        float r_right[4] = {0.0f, 7.0f, 7.0f, 0.0f};
        push_fill_radii(d, L->btn_speed_inc, r_right, hover_bg, 0U);
    }

    /* Subtle snapped vertical dividers between -, speed, and + segments */
    uint32_t div_col = th->border_rgba;
    fari_rect d1 = {L->btn_speed_mid.x, L->btn_speed.y + 4.0f, 1.0f, fmaxf(4.0f, L->btn_speed.h - 8.0f)};
    fari_rect d2 = {L->btn_speed_inc.x, L->btn_speed.y + 4.0f, 1.0f, fmaxf(4.0f, L->btn_speed.h - 8.0f)};
    push_fill(d, d1, 0.0f, div_col, 0U);
    push_fill(d, d2, 0.0f, div_col, 0U);
    push_border(d, L->btn_speed, 7.0f, 1.0f, th->border_rgba, 0U);

    uint32_t dec_col = (app->speed <= 0.251) ? blend_alpha(th->muted_rgba, 120U) : th->text_rgba;
    uint32_t inc_col = (app->speed >= 3.999) ? blend_alpha(th->muted_rgba, 120U) : th->text_rgba;
    uint32_t mid_col = (fabs(app->speed - 1.0) > 0.01) ? th->accent_rgba : th->text_rgba;

    char speed_buf[24];
    format_speed_label(app->speed, speed_buf, sizeof speed_buf);
    push_text(d, app->graphics, L->btn_speed_dec, "-", 11.0f * ui_s, 600, dec_col, 0U, true, true);
    push_text(d, app->graphics, L->btn_speed_mid, speed_buf, 10.2f * ui_s, 500, mid_col, 0U, true, true);
    push_text(d, app->graphics, L->btn_speed_inc, "+", 11.0f * ui_s, 600, inc_col, 0U, true, true);
}

static void draw_playback_ui(player_app *app, draw_ctx *d, float w, float h) {
    if (app->job.state == FARI_JOB_LOADING) {
        draw_playback_loading(app, d, w, h);
        return;
    }
    if (app->job.state == FARI_JOB_REFUSED || app->job.state == FARI_JOB_FAILED) {
        draw_playback_error(app, d, w, h);
        return;
    }

    const player_appearance *th = &app->theme;
    float ui_s = (th->scale >= 0.80f && th->scale <= 1.35f) ? th->scale : 1.0f;
    fari_playback_layout L = fari_layout_playback(w, h);
    uint32_t subtle_btn = subtle_button_fill(th);

    /* 20 ms peak waveform scrubber */
    float peaks[MAX_WAVE_BINS];
    size_t bins = app->has_audio ? pcm_stream_copy_peaks(&app->stream, peaks, 56U) : 0U;
    double buffered = app->has_audio ? pcm_stream_buffered_seconds(&app->stream) : 0.0;
    double progress = (buffered > 0.0) ? (app->time_pos / buffered) : 0.0;
    if (progress < 0.0) {
        progress = 0.0;
    }
    if (progress > 1.0) {
        progress = 1.0;
    }

    push_fill(d, L.waveform, 5.0f,
              th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x14U) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x12U), 0U);
    if (bins > 0U) {
        float step = L.waveform.w / (float)bins;
        float bar_w = (step > 2.6f) ? (step - 1.2f) : fmaxf(1.0f, step * 0.8f);
        float mid_y = L.waveform.y + L.waveform.h * 0.5f;
        float max_bh = fmaxf(4.0f, L.waveform.h - 4.0f);
        uint32_t unplayed_col =
            th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x52U) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x42U);
        for (size_t i = 0U; i < bins; ++i) {
            float bh = (0.14f + 0.86f * peaks[i]) * max_bh;
            bool played = ((double)i / (double)bins) <= progress;
            fari_rect bar = {L.waveform.x + (float)i * step, mid_y - bh * 0.5f, bar_w, bh};
            push_fill(d, bar, 1.5f, played ? th->accent_rgba : unplayed_col, 0U);
        }
    }

    char pos_s[24];
    char dur_s[24];
    char tc[56];
    format_timecode(app->time_pos, pos_s, sizeof pos_s);
    format_timecode(buffered, dur_s, sizeof dur_s);
    snprintf(tc, sizeof tc, "%s/%s", pos_s, dur_s);
    push_text(d, app->graphics, L.time_label, tc, 10.2f * ui_s, 500, th->muted_rgba, 0U, true, true);

    /* Top-right controls: Expand (back to compose) immediately left of Close (x). */
    draw_pill_button(d, app->graphics, L.btn_compose, "^", 11.5f * ui_s, subtle_btn, th->accent_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_COMPOSE);
    draw_pill_button(d, app->graphics, L.btn_close, "x", 10.8f * ui_s, subtle_btn, th->muted_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_CLOSE);

    /* Lower transport controls: Play/Pause, segmented speed, Replay, and route/prep badge. */
    uint32_t play_fill = app->paused ? subtle_btn : th->accent_rgba;
    uint32_t play_fg = app->paused ? th->text_rgba : accent_text_colour(th);
    draw_pill_button(d, app->graphics, L.btn_play_pause, app->paused ? "Play" : "||", 10.5f * ui_s, play_fill, play_fg,
                     0U, app->hover_hit.kind == FARI_HIT_BTN_PLAY_PAUSE);
    draw_speed_segmented(app, d, &L, subtle_btn, ui_s);
    draw_pill_button(d, app->graphics, L.btn_replay, "R", 10.2f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_REPLAY);

    if (L.route_badge.w > 12.0f) {
        const fari_route_item *sel = current_route_item(app);
        const char *route_lbl = (app->job.route_label[0] != '\0')
                                    ? app->job.route_label
                                    : ((sel != NULL && sel->label[0] != '\0') ? sel->label : app->catalog.default_route);
        const char *prep_be = active_prep_backend(app);
        char badge_text[160];
        if (app->prep_enabled && prep_be != NULL) {
            snprintf(badge_text, sizeof badge_text, "%s · %s", route_lbl, prep_be);
        } else {
            snprintf(badge_text, sizeof badge_text, "%s · prep off", route_lbl);
        }
        push_text(d, app->graphics, L.route_badge, badge_text, 10.0f * ui_s, 400, th->muted_rgba, 0U, false, true);
    }
}

static void draw_slider_row(draw_ctx *d, umber *g, const player_appearance *th, fari_rect track, float label_x,
                            const char *label, const char *readout, float frac, float font_px) {
    fari_rect lbl = {label_x, track.y, 64.0f, track.h};
    push_text(d, g, lbl, label, font_px, 500, th->muted_rgba, 0U, false, true);

    float cy = track.y + track.h * 0.5f;
    fari_rect bg_bar = {track.x, cy - 3.0f, track.w, 6.0f};
    push_fill(d, bg_bar, 3.0f,
              th->dark_theme ? pack_ui_rgba(0xFFU, 0xFFU, 0xFFU, 0x30U) : pack_ui_rgba(0x18U, 0x1CU, 0x24U, 0x26U), 0U);
    float fill_w = track.w * frac;
    if (fill_w > 1.0f) {
        fari_rect fg_bar = {track.x, cy - 3.0f, fill_w, 6.0f};
        push_fill(d, fg_bar, 3.0f, th->accent_rgba, 0U);
    }
    fari_rect knob = {track.x + fill_w - 6.0f, cy - 6.0f, 12.0f, 12.0f};
    push_fill(d, knob, 6.0f, th->text_rgba, 0U);
    push_border(d, knob, 6.0f, 1.0f, th->accent_rgba, 0U);

    fari_rect val_box = {track.x + track.w + 6.0f, track.y, 44.0f, track.h};
    push_text(d, g, val_box, readout, font_px, 500, th->text_rgba, 0U, false, true);
}

static void draw_customize_ui(player_app *app, draw_ctx *d, float w, float h) {
    const player_appearance *th = &app->theme;
    float ui_s = (th->scale >= 0.80f && th->scale <= 1.35f) ? th->scale : 1.0f;
    fari_customize_layout L = fari_layout_customize(w, h, app->has_prev_mode);
    uint32_t subtle_btn = subtle_button_fill(th);

    fari_rect title = {L.header.x, L.header.y, 140.0f, L.header.h};
    push_text(d, app->graphics, title, "Appearance", 13.0f * ui_s, 600, th->text_rgba, 0U, false, true);
    if (app->has_prev_mode) {
        draw_pill_button(d, app->graphics, L.btn_back, "Back", 11.0f * ui_s, subtle_btn, th->text_rgba, th->border_rgba,
                         app->hover_hit.kind == FARI_HIT_BTN_BACK);
    }
    draw_pill_button(d, app->graphics, L.btn_close, "x", 12.0f * ui_s, subtle_btn, th->muted_rgba, th->border_rgba,
                     app->hover_hit.kind == FARI_HIT_BTN_CLOSE);

    /* Theme mode: System / Dark / Light */
    for (uint32_t i = 0U; i < (uint32_t)FARI_THEME_MODE_COUNT; ++i) {
        bool selected = ((fari_theme_mode)i == th->theme_mode);
        bool hovered = (app->hover_hit.kind == FARI_HIT_THEME_MODE && app->hover_hit.item_index == (int32_t)i);
        draw_pill_button(d, app->graphics, L.theme_modes[i], player_theme_mode_label((fari_theme_mode)i), 11.2f * ui_s,
                         selected ? th->accent_rgba : subtle_btn, selected ? accent_text_colour(th) : th->text_rgba,
                         selected ? 0U : th->border_rgba, hovered);
    }

    /* Accent swatches */
    fari_rect acc_lbl = {L.header.x, L.accents[0].y, 64.0f, L.accents[0].h};
    push_text(d, app->graphics, acc_lbl, "Accent", 11.5f * ui_s, 500, th->muted_rgba, 0U, false, true);
    for (uint32_t i = 0U; i < (uint32_t)FARI_ACCENT_COUNT; ++i) {
        uint32_t sw_col = player_appearance_accent_swatch(i);
        float rad = L.accents[i].w * 0.5f;
        push_fill(d, L.accents[i], rad, sw_col, 0U);
        if (i == th->accent_index) {
            push_border(d, L.accents[i], rad, 2.0f, th->text_rgba, 0U);
        }
    }

    /* Sliders: Opacity, Scale, Corner Radius */
    char op_buf[16];
    char sc_buf[16];
    char rd_buf[16];
    snprintf(op_buf, sizeof op_buf, "%d%%", (int)lroundf(th->opacity * 100.0f));
    snprintf(sc_buf, sizeof sc_buf, "%.2fx", th->scale);
    snprintf(rd_buf, sizeof rd_buf, "%dpx", (int)lroundf(th->corner_radius));

    float op_frac = (th->opacity - 0.65f) / 0.35f;
    float sc_frac = (th->scale - 0.85f) / 0.35f;
    float rd_frac = (th->corner_radius - 6.0f) / 20.0f;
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

    draw_slider_row(d, app->graphics, th, L.slider_opacity, L.header.x, "Opacity", op_buf, op_frac, 11.5f * ui_s);
    draw_slider_row(d, app->graphics, th, L.slider_scale, L.header.x, "Scale", sc_buf, sc_frac, 11.5f * ui_s);
    draw_slider_row(d, app->graphics, th, L.slider_radius, L.header.x, "Radius", rd_buf, rd_frac, 11.5f * ui_s);

    draw_pill_button(d, app->graphics, L.btn_reset_defaults, "Reset to defaults", 11.0f * ui_s, subtle_btn,
                     th->text_rgba, th->border_rgba, app->hover_hit.kind == FARI_HIT_BTN_RESET_DEFAULTS);
}

/* --- Wayland wl_shm double-buffered surface + cached out-of-process font list --- */

static void on_shm_buffer_release(void *data, struct wl_buffer *buf) {
    (void)buf;
    shm_slot *slot = data;
    slot->busy = false;
}

static const struct wl_buffer_listener g_shm_buffer_listener = {
    .release = on_shm_buffer_release,
};

static void on_wl_registry_global(void *data, struct wl_registry *reg, uint32_t name, const char *iface,
                                  uint32_t ver) {
    player_app *app = data;
    if (app->wl_shm == NULL && strcmp(iface, wl_shm_interface.name) == 0) {
        uint32_t bind_ver = (ver < 1U) ? ver : 1U;
        app->wl_shm = wl_registry_bind(reg, name, &wl_shm_interface, bind_ver);
    }
}

static void on_wl_registry_remove(void *data, struct wl_registry *reg, uint32_t name) {
    (void)data;
    (void)reg;
    (void)name;
}

static const struct wl_registry_listener g_wl_registry_listener = {
    .global = on_wl_registry_global,
    .global_remove = on_wl_registry_remove,
};

static void shm_slot_destroy(shm_slot *slot) {
    if (slot == NULL) {
        return;
    }
    if (slot->buf != NULL) {
        wl_buffer_destroy(slot->buf);
    }
    if (slot->pool != NULL) {
        wl_shm_pool_destroy(slot->pool);
    }
    if (slot->pixels != NULL && slot->byte_size > 0U) {
        munmap(slot->pixels, slot->byte_size);
    }
    if (slot->fd >= 0) {
        close(slot->fd);
    }
    free(slot);
}

static shm_slot *shm_slot_create(struct wl_shm *shm, uint32_t w, uint32_t h) {
    if (shm == NULL || w == 0U || h == 0U || w > 8192U || h > 8192U) {
        return NULL;
    }
    size_t stride = (size_t)w * 4U;
    size_t byte_size = stride * (size_t)h;
    int fd = memfd_create("fari-ui-shm", MFD_CLOEXEC);
    if (fd < 0) {
        return NULL;
    }
    if (ftruncate(fd, (off_t)byte_size) != 0) {
        close(fd);
        return NULL;
    }
    void *mapped = mmap(NULL, byte_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, fd, (int32_t)byte_size);
    if (pool == NULL) {
        munmap(mapped, byte_size);
        close(fd);
        return NULL;
    }
    struct wl_buffer *buf =
        wl_shm_pool_create_buffer(pool, 0, (int32_t)w, (int32_t)h, (int32_t)stride, WL_SHM_FORMAT_ARGB8888);
    if (buf == NULL) {
        wl_shm_pool_destroy(pool);
        munmap(mapped, byte_size);
        close(fd);
        return NULL;
    }
    shm_slot *slot = calloc(1U, sizeof *slot);
    if (slot == NULL) {
        wl_buffer_destroy(buf);
        wl_shm_pool_destroy(pool);
        munmap(mapped, byte_size);
        close(fd);
        return NULL;
    }
    slot->pool = pool;
    slot->buf = buf;
    slot->pixels = mapped;
    slot->byte_size = byte_size;
    slot->fd = fd;
    slot->w = w;
    slot->h = h;
    wl_buffer_add_listener(buf, &g_shm_buffer_listener, slot);
    return slot;
}

static void shm_surface_reap_retired(shm_surface *s) {
    shm_slot **pp = &s->retired_head;
    while (*pp != NULL) {
        shm_slot *cur = *pp;
        if (!cur->busy) {
            *pp = cur->next;
            shm_slot_destroy(cur);
        } else {
            pp = &cur->next;
        }
    }
}

static void shm_surface_deinit(shm_surface *s) {
    for (size_t i = 0U; i < 2U; ++i) {
        shm_slot_destroy(s->slots[i]);
        s->slots[i] = NULL;
    }
    shm_slot *cur = s->retired_head;
    while (cur != NULL) {
        shm_slot *next = cur->next;
        shm_slot_destroy(cur);
        cur = next;
    }
    s->retired_head = NULL;
    free(s->rgba);
    s->rgba = NULL;
    s->rgba_cap = 0U;
    s->pixel_w = 0U;
    s->pixel_h = 0U;
}

static shm_slot *shm_surface_acquire(shm_surface *s, struct wl_shm *shm, uint32_t w, uint32_t h) {
    shm_surface_reap_retired(s);
    for (size_t i = 0U; i < 2U; ++i) {
        shm_slot *cur = s->slots[i];
        if (cur != NULL && !cur->busy) {
            if (cur->w == w && cur->h == h) {
                return cur;
            }
            shm_slot_destroy(cur);
            s->slots[i] = shm_slot_create(shm, w, h);
            return s->slots[i];
        }
    }
    for (size_t i = 0U; i < 2U; ++i) {
        if (s->slots[i] == NULL) {
            s->slots[i] = shm_slot_create(shm, w, h);
            return s->slots[i];
        }
    }
    /* Both slots are still busy (e.g. rapid resize/morph): retire slot 0 once released and allocate fresh. */
    shm_slot *old = s->slots[0];
    old->retired = true;
    old->next = s->retired_head;
    s->retired_head = old;
    s->slots[0] = shm_slot_create(shm, w, h);
    return s->slots[0];
}

static void rgba_to_premul_argb8888(const uint8_t *src, uint32_t *dst, size_t count) {
    for (size_t i = 0U; i < count; ++i) {
        uint32_t r = src[i * 4U + 0U];
        uint32_t g = src[i * 4U + 1U];
        uint32_t b = src[i * 4U + 2U];
        uint32_t a = src[i * 4U + 3U];
        if (a == 255U) {
            dst[i] = (UINT32_C(255) << 24U) | (r << 16U) | (g << 8U) | b;
        } else if (a == 0U) {
            dst[i] = 0U;
        } else {
            uint32_t rp = (r * a + 127U) / 255U;
            uint32_t gp = (g * a + 127U) / 255U;
            uint32_t bp = (b * a + 127U) / 255U;
            dst[i] = (a << 24U) | (rp << 16U) | (gp << 8U) | bp;
        }
    }
}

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

static bool ensure_renderer_ready(player_app *app) {
    if (app->cpu != NULL && app->graphics != NULL) {
        return true;
    }
    (void)ensure_font_list(&app->font_cache);
    const umber_face *faces = (app->font_cache.count > 0U) ? app->font_cache.faces : NULL;
    int face_count = (int)app->font_cache.count;
    char why[256] = "";
    if (app->cpu == NULL) {
        app->cpu = umber_cpu_open(faces, face_count, why, sizeof why);
        if (app->cpu == NULL && faces != NULL) {
            app->cpu = umber_cpu_open(NULL, 0, why, sizeof why);
        }
        if (app->cpu == NULL) {
            return false;
        }
        umber_cpu_set_text_quarter(app->cpu, true);
    }
    if (app->graphics == NULL) {
        app->graphics = umber_open(NULL, faces, face_count, why, sizeof why);
        if (app->graphics == NULL && faces != NULL) {
            app->graphics = umber_open(NULL, NULL, 0, why, sizeof why);
        }
        if (app->graphics == NULL) {
            umber_cpu_close(app->cpu);
            app->cpu = NULL;
            return false;
        }
        umber_set_text_quarter(app->graphics, true);
    }
    if (app->trace.pending && app->trace.fonts_ns == 0U) {
        app->trace.fonts_ns = mono_ns();
    }
    return true;
}

static void shed_renderer_resources(player_app *app) {
    shm_surface_deinit(&app->shm);
    umber_cpu_close(app->cpu);
    app->cpu = NULL;
    umber_close(app->graphics);
    app->graphics = NULL;
    (void)malloc_trim(0);
}

static bool init_overlay_backend(player_app *app) {
    if (ush_layer_open(NULL, &app->layer) != USH_OK || ush_layer_roundtrip(app->layer) != USH_OK) {
        return false;
    }
    if (!ush_layer_has_shell(app->layer) || !ush_layer_has_shm(app->layer)) {
        return false;
    }
    struct wl_display *dpy = ush_layer_wl_display(app->layer);
    if (dpy == NULL) {
        return false;
    }
    app->wl_registry = wl_display_get_registry(dpy);
    if (app->wl_registry == NULL) {
        return false;
    }
    wl_registry_add_listener(app->wl_registry, &g_wl_registry_listener, app);
    if (wl_display_roundtrip(dpy) < 0 || app->wl_shm == NULL) {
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
    if (reload_state) {
        fari_theme_mode saved_explicit_tm = app->theme.theme_mode;
        (void)player_appearance_load(&app->theme);
        if (app->explicit_theme) {
            (void)player_appearance_set_theme_mode(&app->theme, saved_explicit_tm);
        }
        if (!app->explicit_speed) {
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

    ush_layer_surface_config scfg = ush_layer_surface_config_default();
    scfg.namespace_name = "fari-ui";
    if (app->requested_output[0] != '\0') {
        scfg.output_name = app->requested_output;
    }
    scfg.plane = USH_LAYER_OVERLAY;
    scfg.anchor = USH_LAYER_ANCHOR_TOP | USH_LAYER_ANCHOR_LEFT;
    scfg.margins.left = app->geom.margin_left;
    scfg.margins.top = app->geom.margin_top;
    scfg.width = app->geom.width;
    scfg.height = app->geom.height;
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
        ush_layer_surface_close(app->surface);
        app->surface = NULL;
        return false;
    }
    app->trace.surface_ns = mono_ns();

    /* Re-clamp once the compositor reports actual wl_output name and geometry. */
    uint32_t prev_ow = app->output_w;
    uint32_t prev_oh = app->output_h;
    refresh_output_metrics(app);
    if (app->output_w != prev_ow || app->output_h != prev_oh ||
        strcmp(app->output_name, app->restored_output_name) != 0) {
        restore_ui_state_for_output(app);
        apply_surface_geometry(app, true);
    }
    if (app->editor != NULL) {
        ush_text_area_set_focused(app->editor, app->mode == FARI_MODE_COMPOSE, mono_ms());
    }
    app->mapped = true;
    app->needs_redraw = true;
    return true;
}

static void hide_overlay_surface(player_app *app) {
    if (!app->mapped && app->surface == NULL && app->cpu == NULL && app->graphics == NULL && !app->has_audio &&
        app->job.pid <= 0) {
        return;
    }
    persist_ui_state(app);
    stop_supervised_job(app);
    stop_catalog_refresh(app);
    teardown_playback_pipeline(app);
    unload_mpv(&app->mpv_lib);
    app->job.state = FARI_JOB_IDLE;
    app->job.error_class[0] = '\0';
    app->job.error_msg[0] = '\0';
    if (app->surface != NULL) {
        ush_layer_surface_cancel_frame(app->surface);
    }
    ush_layer_surface_close(app->surface);
    app->surface = NULL;
    if (app->layer != NULL) {
        (void)ush_layer_flush(app->layer);
    }
    shed_renderer_resources(app);
    app->mapped = false;
    app->daemon_warmed = false;
    app->need_daemon_warm = false;
    app->drawn_scale = 0U;
    app->drawn_w = 0U;
    app->drawn_h = 0U;
    app->morph.active = false;
    app->dropdown_open = false;
    app->active_action = ACTION_NONE;
    app->drag_dirty = false;
    app->hover_hit = (fari_hit_result){.kind = FARI_HIT_NONE, .item_index = -1};
    app->has_last_cursor = false;
    app->pointer_enter_serial = 0U;
    app->active_mods = 0U;
    app->eof_since = 0.0;
    app->needs_redraw = false;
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
        fari_geom next = app->geom;
        next.margin_left += dx;
        next.margin_top += dy;
        next = fari_clamp_geometry(app->mode, next, app->output_w, app->output_h);
        if (next.margin_left != app->geom.margin_left || next.margin_top != app->geom.margin_top) {
            app->geom.margin_left = next.margin_left;
            app->geom.margin_top = next.margin_top;
            ush_layer_margins m = {
                .top = app->geom.margin_top,
                .left = app->geom.margin_left,
                .right = 0,
                .bottom = 0,
            };
            (void)ush_layer_surface_request_frame(app->surface);
            (void)ush_layer_surface_set_margin(app->surface, m);
            (void)ush_layer_surface_commit(app->surface);
            (void)ush_layer_flush(app->layer);
            ush_layer_surface_clear_dirty(app->surface);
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
    uint32_t srv_w = 0U;
    uint32_t srv_h = 0U;
    ush_layer_surface_logical_size(app->surface, &srv_w, &srv_h);
    uint32_t log_w = (srv_w > 0U) ? srv_w : app->geom.width;
    uint32_t log_h = (srv_h > 0U) ? srv_h : app->geom.height;
    return app->cpu == NULL || scale != app->drawn_scale || log_w != app->drawn_w || log_h != app->drawn_h;
}

static bool playback_visual_changed(player_app *app) {
    if (!app->has_audio || app->mode != FARI_MODE_PLAYBACK || playback_showing_job_status(app)) {
        return false;
    }
    size_t peaks = pcm_stream_peak_count(&app->stream);
    if (app->paused != app->last_drawn_paused || peaks != app->last_drawn_peaks) {
        return true;
    }
    if (!app->paused && fabs(app->time_pos - app->last_drawn_time_pos) >= 0.04) {
        return true;
    }
    return false;
}

static void draw_overlay_frame(player_app *app) {
    if (app->surface == NULL || !ush_layer_surface_is_configured(app->surface)) {
        return;
    }

    /* Advance eased morph animation with strict per-frame viewport clamping. */
    if (app->morph.active) {
        refresh_output_metrics(app);
        fari_geom sampled = fari_morph_sample(&app->morph, app->mode, mono_ms(), app->output_w, app->output_h);
        if (sampled.margin_left != app->geom.margin_left || sampled.margin_top != app->geom.margin_top ||
            sampled.width != app->geom.width || sampled.height != app->geom.height) {
            app->geom = sampled;
            apply_surface_geometry(app, true);
        }
        app->needs_redraw = true;
    }

    if (!ensure_renderer_ready(app)) {
        return;
    }

    uint32_t scale = ush_layer_surface_scale_num(app->surface);
    uint32_t log_w = app->geom.width;
    uint32_t log_h = app->geom.height;
    uint32_t srv_w = 0U;
    uint32_t srv_h = 0U;
    ush_layer_surface_logical_size(app->surface, &srv_w, &srv_h);
    if (srv_w > 0U && srv_h > 0U) {
        log_w = srv_w;
        log_h = srv_h;
    }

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

    draw_ctx d = {
        .scale_x = scale_x,
        .scale_y = scale_y,
        .text_scale = snapped_ts,
    };
    float w = (float)log_w;
    float h = (float)log_h;
    float rad = app->theme.corner_radius;
    if (rad > h * 0.45f) {
        rad = h * 0.45f;
    }

    /* Card backdrop + subtle border */
    fari_rect card = {0.0f, 0.0f, w, h};
    uint32_t border_col = app->theme.border_rgba;
    if (app->mode == FARI_MODE_PLAYBACK && app->job.state == FARI_JOB_REFUSED) {
        border_col = blend_alpha(status_badge_colour(&app->theme, true), 204U);
    } else if (app->mode == FARI_MODE_PLAYBACK && app->job.state == FARI_JOB_FAILED) {
        border_col = blend_alpha(status_badge_colour(&app->theme, false), 204U);
    }
    push_fill(&d, card, rad, player_appearance_bg_with_opacity(&app->theme), 0U);
    push_border(&d, card, rad, 1.0f, border_col, 0U);

    if (app->mode == FARI_MODE_COMPOSE) {
        draw_compose_ui(app, &d, w, h);
    } else if (app->mode == FARI_MODE_PLAYBACK) {
        draw_playback_ui(app, &d, w, h);
    } else if (app->mode == FARI_MODE_CUSTOMIZE) {
        draw_customize_ui(app, &d, w, h);
    }

    /* Subtle corner resize grip indicator in Compose & Customize */
    if (fari_mode_is_resizable(app->mode)) {
        fari_rect grip = {w - 9.0f, h - 9.0f, 4.0f, 4.0f};
        push_fill(&d, grip, 2.0f, blend_alpha(app->theme.muted_rgba, 110U), 0U);
    }

    size_t rgba_need = (size_t)target_pw_u * (size_t)target_ph_u * 4U;
    if (rgba_need > app->shm.rgba_cap) {
        uint8_t *grown = realloc(app->shm.rgba, rgba_need);
        if (grown == NULL) {
            return;
        }
        app->shm.rgba = grown;
        app->shm.rgba_cap = rgba_need;
    }
    shm_slot *slot = shm_surface_acquire(&app->shm, app->wl_shm, target_pw_u, target_ph_u);
    if (slot == NULL) {
        return;
    }

    umber_frame frame = {
        .commands = d.cmds,
        .count = d.count,
        .clips = (d.clip_count > 0U) ? d.clips : NULL,
        .clip_count = d.clip_count,
        .clear = 0x00000000U,
    };
    bool presented = false;
    if (umber_cpu_draw(app->cpu, &frame, app->shm.rgba, target_pw, target_ph)) {
        rgba_to_premul_argb8888(app->shm.rgba, slot->pixels, (size_t)target_pw_u * (size_t)target_ph_u);
        struct wl_surface *wl_surf = ush_layer_surface_wl_surface(app->surface);
        if (wl_surf != NULL) {
            (void)ush_layer_surface_apply_buffer_scale(app->surface, scale);
            wl_surface_attach(wl_surf, slot->buf, 0, 0);
            if (wl_surface_get_version(wl_surf) >= 4U) {
                wl_surface_damage_buffer(wl_surf, 0, 0, target_pw, target_ph);
            } else {
                wl_surface_damage(wl_surf, 0, 0, (int32_t)log_w, (int32_t)log_h);
            }
            wl_surface_commit(wl_surf);
            (void)ush_layer_flush(app->layer);
            slot->busy = true;
            app->shm.pixel_w = target_pw_u;
            app->shm.pixel_h = target_ph_u;
            presented = true;
        }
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
    if (presented && (!app->refresh.started_once || (now_ms - app->last_catalog_refresh_ms) >= 30000U)) {
        app->last_catalog_refresh_ms = now_ms;
        start_catalog_refresh(app);
    }
    ush_layer_surface_clear_dirty(app->surface);
    app->needs_redraw = !presented;
    app->last_drawn_time_pos = app->time_pos;
    app->last_drawn_paused = app->paused;
    app->last_drawn_peaks = app->has_audio ? pcm_stream_peak_count(&app->stream) : 0U;
}

static void close_overlay_ui(player_app *app) {
    ush_portal_close(app->portal);
    app->portal = NULL;
    ush_layer_surface_close(app->surface);
    app->surface = NULL;
    shed_renderer_resources(app);
    if (app->wl_shm != NULL) {
        wl_shm_destroy(app->wl_shm);
        app->wl_shm = NULL;
    }
    if (app->wl_registry != NULL) {
        wl_registry_destroy(app->wl_registry);
        app->wl_registry = NULL;
    }
    ush_layer_close(app->layer);
    app->layer = NULL;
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
    fari_geom custom_1080 = fari_default_geometry(FARI_MODE_CUSTOMIZE, 1920U, 1080U);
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

static void teardown_playback_pipeline(player_app *app) {
    if (!app->has_audio) {
        return;
    }
    pcm_stream_cancel(&app->stream);
    if (app->mpv != NULL && app->mpv_lib.terminate_destroy != NULL) {
        app->mpv_lib.terminate_destroy(app->mpv);
        app->mpv = NULL;
    }
    if (app->pump_running) {
        pthread_join(app->pump_thread, NULL);
        app->pump_running = false;
    }
    pcm_stream_deinit(&app->stream);
    app->has_audio = false;
    app->paused = false;
    app->eof_reached = false;
    app->time_pos = 0.0;
    app->eof_since = 0.0;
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
        return false;
    }
    if (!pcm_stream_init(&app->stream, rate, ch, width, (size_t)FARI_PCM_DEFAULT_CAP_BYTES)) {
        if (close_fd && fd >= 0) {
            close(fd);
        }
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
    }

    if (app->mpv_lib.initialize(app->mpv) < 0 ||
        app->mpv_lib.stream_cb_add_ro(app->mpv, "faripcm", &app->stream, cb_open) < 0) {
        teardown_playback_pipeline(app);
        return false;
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

int main(int argc, char **argv) {
    player_app app = {
        .ipc_fd = -1,
        .job = {.pid = -1, .status_fd = -1, .pcm_fd = -1, .stderr_fd = -1},
        .refresh = {.pid = -1, .fd = -1},
        .overlay_mode = true,
        .linger_seconds = 600.0,
        .speed = 1.0,
        .theme = player_appearance_default(),
        .mode = FARI_MODE_PLAYBACK,
        .output_w = FARI_DEFAULT_OUTPUT_W,
        .output_h = FARI_DEFAULT_OUTPUT_H,
        .needs_redraw = true,
    };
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
    fari_theme_mode cli_theme = FARI_THEME_SYSTEM;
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
            } else if (strcmp(m, "customize") == 0) {
                app.mode = FARI_MODE_CUSTOMIZE;
            } else if (strcmp(m, "playback") == 0) {
                app.mode = FARI_MODE_PLAYBACK;
            }
        } else if (strcmp(argv[i], "--hidden") == 0) {
            app.start_hidden = true;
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
            puts("usage: fari-ui [--mode open|resident|playback|customize] [--hidden] [--control-socket PATH] "
                 "[--catalog-json PATH] [--route R] [--setup S] [--prep P] [--speed RATE] "
                 "[--theme system|dark|light] [--output NAME] [--linger SEC|never] "
                 "[--overlay|--no-window] [--no-resident] [--check-headless]");
            return 0;
        }
    }

    if (app.start_hidden) {
        app.trace.pending = false;
        app.needs_redraw = false;
    }

    if (check_headless) {
        if (has_cli_theme) {
            (void)player_appearance_set_theme_mode(&app.theme, cli_theme);
        }
        if (app.explicit_speed) {
            app.speed = cli_speed;
        }
        return run_headless_self_check(&app);
    }

    /* Default to Compose when launched directly on a TTY without --mode. */
    if (!explicit_mode && isatty(STDIN_FILENO)) {
        app.mode = FARI_MODE_COMPOSE;
    }

    app.resident_mode = app.overlay_mode && !no_resident &&
                        (app.start_hidden || app.mode == FARI_MODE_COMPOSE || app.mode == FARI_MODE_CUSTOMIZE);
    if (app.resident_mode && app.ipc_path[0] == '\0') {
        (void)resolve_runtime_path(app.ipc_path, sizeof app.ipc_path, "ui.sock");
    }

    signal(SIGPIPE, SIG_IGN);

    /* Fast path: wake an already-running resident fari-ui (or exit quietly when starting --hidden). */
    if (app.resident_mode && app.ipc_path[0] != '\0') {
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
        app.ipc_fd = bind_resident_ipc_server(app.ipc_path, wake_req, &woke);
        if (woke) {
            return 0;
        }
    }

    (void)player_appearance_load(&app.theme);
    app.speed = player_load_saved_speed(1.0);
    if (has_cli_theme) {
        (void)player_appearance_set_theme_mode(&app.theme, cli_theme);
    }
    if (app.explicit_speed) {
        app.speed = cli_speed;
    }

    signal(SIGTERM, on_stop_sig);
    signal(SIGINT, on_stop_sig);

    fari_ui_state_load(&app.state_store);
    load_app_catalog(&app);
    app.trace.catalog_ns = mono_ns();

    if (ush_text_area_open(&app.editor) == USH_OK && app.editor != NULL) {
        ush_text_area_set_focused(app.editor, !app.start_hidden && app.mode == FARI_MODE_COMPOSE, mono_ms());
    }

    /* Predictive preloading in Compose mode: deferred until after first paint so it never delays open latency. */
    if (!app.start_hidden && app.mode == FARI_MODE_COMPOSE) {
        if (app.overlay_mode) {
            app.need_daemon_warm = true;
        } else {
            maybe_warm_kokoro_daemon(&app);
        }
    }

    /* Only initialize libmpv and stdin PCM reader in Playback mode (lazy/non-blocking for Compose/Customize). */
    if (app.mode == FARI_MODE_PLAYBACK) {
        if (!init_playback_pipeline(&app)) {
            ush_text_area_close(app.editor);
            return 2;
        }
    }

    if (app.ipc_fd < 0 && app.ipc_path[0] != '\0') {
        app.ipc_fd = open_ipc_server(app.ipc_path);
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
                return 1;
            }
        } else if (app.start_hidden) {
            (void)malloc_trim(0);
        }
    }

    while (!app.quit && !g_stop_signal) {
        if (app.mpv != NULL && app.mpv_lib.wait_event != NULL) {
            mpv_event *ev = app.mpv_lib.wait_event(app.mpv, app.morph.active ? 0.008 : 0.025);
            if (ev != NULL && ev->event_id == MPV_EVENT_SHUTDOWN) {
                app.quit = true;
                break;
            }
            refresh_mpv_state(&app);
        } else {
            struct pollfd pfds[7];
            nfds_t nfds = 0;
            int wl_idx = -1;
            bool prepared = false;

            if (app.layer != NULL) {
                (void)ush_layer_dispatch(app.layer);
                (void)ush_layer_flush(app.layer);
                if (ush_layer_prepare_read(app.layer) == USH_OK) {
                    prepared = true;
                    wl_idx = (int)nfds;
                    pfds[nfds++] = (struct pollfd){.fd = ush_layer_display_fd(app.layer), .events = POLLIN};
                }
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
            if (app.refresh.fd >= 0) {
                pfds[nfds++] = (struct pollfd){.fd = app.refresh.fd, .events = POLLIN};
            }

            int timeout_ms = -1;
            if (app.mapped) {
                if (app.needs_redraw || app.drag_dirty) {
                    timeout_ms = 0;
                } else {
                    timeout_ms = (app.morph.active || app.job.state == FARI_JOB_LOADING) ? 16 : 250;
                    if (app.morph.active) {
                        timeout_ms = 8;
                    }
                    if ((app.job.pid > 0 || app.refresh.pid > 0) && timeout_ms > 50) {
                        timeout_ms = 50;
                    }
                    if (app.layer != NULL) {
                        int rep_ms = ush_layer_repeat_timeout_ms(app.layer, mono_ms());
                        if (rep_ms >= 0 && rep_ms < timeout_ms) {
                            timeout_ms = rep_ms;
                        }
                    }
                }
            } else if (app.job.pid > 0 || app.refresh.pid > 0) {
                timeout_ms = 50;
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
            }
        }

        poll_supervised_job(&app);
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

        if (app.layer != NULL && app.mpv != NULL) {
            if (ush_layer_dispatch(app.layer) != USH_OK) {
                app.quit = true;
                break;
            }
            (void)ush_layer_flush(app.layer);
            if (ush_layer_prepare_read(app.layer) == USH_OK) {
                struct pollfd pfd = {.fd = ush_layer_display_fd(app.layer), .events = POLLIN};
                if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0) {
                    (void)ush_layer_read_events(app.layer);
                } else {
                    ush_layer_cancel_read(app.layer);
                }
            }
            if (ush_layer_dispatch(app.layer) != USH_OK) {
                app.quit = true;
                break;
            }
            if (app.mapped) {
                ush_layer_dispatch_repeat(app.layer, mono_ms());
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

        if (app.layer != NULL && app.mapped &&
            (app.needs_redraw || app.morph.active || surface_needs_geometry_sync(&app) ||
             playback_visual_changed(&app) || app.job.state == FARI_JOB_LOADING)) {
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

    stop_supervised_job(&app);
    stop_catalog_refresh(&app);
    close_overlay_ui(&app);
    ush_text_area_close(app.editor);
    app.editor = NULL;
    if (app.ipc_fd >= 0) {
        close(app.ipc_fd);
        unlink(app.ipc_path);
    }
    teardown_playback_pipeline(&app);
    unload_mpv(&app.mpv_lib);
    return 0;
}
