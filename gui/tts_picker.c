#define _POSIX_C_SOURCE 200809L

#include "pcm_stream.h"

#include <json-c/json.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <umber-shell/host.h>
#include <umber.h>
#include <unistd.h>

enum {
    MAX_ROUTES = 64,
    MAX_DRAW_CMDS = 256,
};

typedef enum picker_mode {
    MODE_PICKER = 0,
    MODE_QUICK_SPEAK,
    MODE_CUSTOMIZE,
} picker_mode;

typedef struct route_row {
    char route[96];
    char provider[32];
    char privacy[32];
    char voices_url[256];
    double standard_per_1k;
} route_row;

static size_t load_catalog_routes(route_row *rows, size_t max_rows) {
    FILE *pipe = popen("tts models --json 2>/dev/null", "r");
    if (pipe == NULL) {
        return 0U;
    }
    char *buf = NULL;
    size_t len = 0;
    size_t cap = 0;
    char chunk[4096];
    size_t got = 0;
    while ((got = fread(chunk, 1U, sizeof chunk, pipe)) > 0U) {
        if (len + got + 1U > cap) {
            size_t next_cap = (cap == 0U) ? 8192U : cap * 2U;
            while (next_cap < len + got + 1U) {
                next_cap *= 2U;
            }
            char *grown = realloc(buf, next_cap);
            if (grown == NULL) {
                free(buf);
                pclose(pipe);
                return 0U;
            }
            buf = grown;
            cap = next_cap;
        }
        memcpy(buf + len, chunk, got);
        len += got;
    }
    pclose(pipe);
    if (buf == NULL) {
        return 0U;
    }
    buf[len] = '\0';

    struct json_object *root = json_tokener_parse(buf);
    free(buf);
    if (root == NULL || !json_object_is_type(root, json_type_array)) {
        if (root != NULL) {
            json_object_put(root);
        }
        return 0U;
    }

    size_t n = json_object_array_length(root);
    size_t count = 0;
    for (size_t i = 0; i < n && count < max_rows; ++i) {
        struct json_object *item = json_object_array_get_idx(root, i);
        struct json_object *f_route = NULL;
        struct json_object *f_prov = NULL;
        struct json_object *f_priv = NULL;
        struct json_object *f_url = NULL;
        struct json_object *f_rate = NULL;
        if (!json_object_object_get_ex(item, "route", &f_route)) {
            continue;
        }
        route_row r = {0};
        snprintf(r.route, sizeof r.route, "%s", json_object_get_string(f_route));
        if (json_object_object_get_ex(item, "provider", &f_prov)) {
            snprintf(r.provider, sizeof r.provider, "%s", json_object_get_string(f_prov));
        }
        if (json_object_object_get_ex(item, "privacy_badge", &f_priv)) {
            snprintf(r.privacy, sizeof r.privacy, "%s", json_object_get_string(f_priv));
        }
        if (json_object_object_get_ex(item, "voices_url", &f_url) && json_object_get_string(f_url) != NULL) {
            snprintf(r.voices_url, sizeof r.voices_url, "%s", json_object_get_string(f_url));
        }
        if (json_object_object_get_ex(item, "standard_per_1k_chars_usd", &f_rate)) {
            r.standard_per_1k = json_object_get_double(f_rate);
        }
        rows[count++] = r;
    }
    json_object_put(root);
    return count;
}

static void launch_browser(const char *url) {
    if (url == NULL || url[0] == '\0') {
        return;
    }
    pid_t pid = fork();
    if (pid == 0) {
        execlp("xdg-open", "xdg-open", url, (char *)NULL);
        _exit(127);
    }
}

static void preview_local_voice(void) {
    pid_t pid = fork();
    if (pid == 0) {
        execlp("tts", "tts", "speak", "--route", "local:kokoro", "--ephemeral", "--no-window",
               "The harbour was still at first light.", (char *)NULL);
        _exit(127);
    }
}

static void speak_clipboard(const char *route, bool batch_mode) {
    pid_t pid = fork();
    if (pid == 0) {
        char cmd[512];
        if (batch_mode) {
            snprintf(cmd, sizeof cmd,
                     "wl-paste --no-newline | tts batch submit --route '%s' --allow-batch-retention -i -", route);
        } else {
            snprintf(cmd, sizeof cmd, "wl-paste --no-newline | tts speak --route '%s' -i -", route);
        }
        execlp("sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
}

static void render_picker_frame(ush_host *host, picker_mode mode, const route_row *rows, size_t row_count,
                                size_t selected, const player_appearance *theme, bool batch_toggle) {
    int pw = 0;
    int ph = 0;
    ush_host_size(host, NULL, NULL, &pw, &ph);
    float w = (float)(pw > 0 ? pw : 560);
    float h = (float)(ph > 0 ? ph : 420);

    umber_command cmds[MAX_DRAW_CMDS];
    uint32_t n = 0;

    /* Background panel. */
    cmds[n++] = (umber_command){
        .kind = UMBER_FILL,
        .x = 0.0f,
        .y = 0.0f,
        .w = w,
        .h = h,
        .colour = theme->dark_theme ? 0xFF191724U : 0xFFFAF4EDU,
    };

    /* Top 3 mode tabs: Picker | Quick-Speak | Customize. */
    float tab_w = (w - 40.0f) / 3.0f;
    for (int t = 0; t < 3; ++t) {
        bool active = (int)mode == t;
        cmds[n++] = (umber_command){
            .kind = UMBER_FILL,
            .x = 16.0f + (float)t * (tab_w + 4.0f),
            .y = 14.0f,
            .w = tab_w,
            .h = 34.0f,
            .radii = {8.0f, 8.0f, 8.0f, 8.0f},
            .colour = active ? theme->accent_rgba : 0x2AFFFFFFU,
        };
    }

    if (mode == MODE_PICKER) {
        size_t visible = (row_count < 8U) ? row_count : 8U;
        for (size_t i = 0; i < visible && n + 2U < MAX_DRAW_CMDS; ++i) {
            bool sel = (i == selected);
            float row_y = 64.0f + (float)i * 40.0f;
            cmds[n++] = (umber_command){
                .kind = UMBER_FILL,
                .x = 16.0f,
                .y = row_y,
                .w = w - 32.0f,
                .h = 34.0f,
                .radii = {8.0f, 8.0f, 8.0f, 8.0f},
                .colour = sel ? 0x4477C1F6U : 0x18FFFFFFU,
            };
            bool is_local = strcmp(rows[i].provider, "local") == 0;
            cmds[n++] = (umber_command){
                .kind = UMBER_FILL,
                .x = 20.0f,
                .y = row_y + 7.0f,
                .w = 4.0f,
                .h = 20.0f,
                .radii = {2.0f, 2.0f, 2.0f, 2.0f},
                .colour = is_local ? 0xFF9CCFD8U : theme->accent_rgba,
            };
        }
    } else if (mode == MODE_QUICK_SPEAK) {
        cmds[n++] = (umber_command){
            .kind = UMBER_FILL,
            .x = 16.0f,
            .y = 72.0f,
            .w = w - 32.0f,
            .h = 180.0f,
            .radii = {12.0f, 12.0f, 12.0f, 12.0f},
            .colour = 0x1AFFFFFFU,
        };
        cmds[n++] = (umber_command){
            .kind = UMBER_FILL,
            .x = 16.0f,
            .y = 272.0f,
            .w = 180.0f,
            .h = 40.0f,
            .radii = {10.0f, 10.0f, 10.0f, 10.0f},
            .colour = batch_toggle ? 0xFF9CCFD8U : theme->accent_rgba,
        };
    } else {
        /* Appearance customizer live preview pill + preset swatches. */
        float pw_pill = (float)theme->width * 0.8f;
        float ph_pill = (float)theme->height * 0.8f;
        cmds[n++] = (umber_command){
            .kind = UMBER_FILL,
            .x = (w - pw_pill) * 0.5f,
            .y = 84.0f,
            .w = pw_pill,
            .h = ph_pill,
            .radii = {theme->corner_radius, theme->corner_radius, theme->corner_radius, theme->corner_radius},
            .colour = theme->bg_rgba,
        };
        const uint32_t swatches[4] = {0xFF77C1F6U, 0xFFD8CF9CU, 0xFF926FEBU, 0xFFF7A6C4U};
        for (int i = 0; i < 4; ++i) {
            cmds[n++] = (umber_command){
                .kind = UMBER_FILL,
                .x = 16.0f + (float)i * 64.0f,
                .y = 220.0f,
                .w = 48.0f,
                .h = 48.0f,
                .radii = {24.0f, 24.0f, 24.0f, 24.0f},
                .colour = swatches[i],
            };
        }
    }

    umber_frame frame = {
        .commands = cmds,
        .count = n,
        .clear = theme->dark_theme ? 0xFF191724U : 0xFFFAF4EDU,
    };
    (void)ush_host_submit_frame(host, &frame);
}

int main(int argc, char **argv) {
    picker_mode mode = MODE_PICKER;
    bool check_headless = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick-speak") == 0) {
            mode = MODE_QUICK_SPEAK;
        } else if (strcmp(argv[i], "--customize") == 0) {
            mode = MODE_CUSTOMIZE;
        } else if (strcmp(argv[i], "--picker") == 0) {
            mode = MODE_PICKER;
        } else if (strcmp(argv[i], "--check-headless") == 0) {
            check_headless = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            puts("usage: tts-picker [--picker|--quick-speak|--customize] [--check-headless]");
            return 0;
        }
    }

    player_appearance theme = player_appearance_default();
    player_appearance_load(&theme);

    route_row rows[MAX_ROUTES];
    size_t row_count = load_catalog_routes(rows, MAX_ROUTES);

    if (check_headless) {
        printf("tts-picker headless check: routes=%zu theme=%ux%u\n", row_count, theme.width, theme.height);
        return (row_count > 0U) ? 0 : 1;
    }

    ush_host_config hcfg = ush_host_config_default();
    hcfg.title = (mode == MODE_CUSTOMIZE)
                     ? "tts — Player Appearance"
                     : ((mode == MODE_QUICK_SPEAK) ? "tts — Quick Speak" : "tts — Voice & Setup Picker");
    hcfg.width = 560;
    hcfg.height = 420;
    hcfg.resizable = true;

    ush_host *host = NULL;
    if (ush_host_open(&hcfg, &host) != USH_OK) {
        fprintf(stderr, "tts-picker: failed to open umber-shell window\n");
        return 1;
    }

    size_t selected = 0;
    bool batch_toggle = false;
    bool running = true;
    const uint32_t swatches[4] = {0xFF77C1F6U, 0xFFD8CF9CU, 0xFF926FEBU, 0xFFF7A6C4U};

    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_KEY_DOWN) {
                if (ev.key.key == SDLK_ESCAPE) {
                    running = false;
                } else if (ev.key.key == SDLK_DOWN && row_count > 0U) {
                    selected = (selected + 1U) % row_count;
                } else if (ev.key.key == SDLK_UP && row_count > 0U) {
                    selected = (selected + row_count - 1U) % row_count;
                } else if (ev.key.key == SDLK_P) {
                    preview_local_voice();
                } else if (ev.key.key == SDLK_O && selected < row_count) {
                    launch_browser(rows[selected].voices_url);
                } else if (ev.key.key == SDLK_B) {
                    batch_toggle = !batch_toggle;
                } else if (ev.key.key == SDLK_RETURN && selected < row_count) {
                    speak_clipboard(rows[selected].route, batch_toggle);
                } else if (ev.key.key == SDLK_S && mode == MODE_CUSTOMIZE) {
                    player_appearance_save(&theme);
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.button == SDL_BUTTON_LEFT) {
                float mx = ev.button.x;
                float my = ev.button.y;
                if (my >= 14.0f && my <= 48.0f) {
                    int tab = (int)((mx - 16.0f) / 176.0f);
                    if (tab >= 0 && tab < 3) {
                        mode = (picker_mode)tab;
                    }
                } else if (mode == MODE_PICKER && my >= 64.0f) {
                    size_t idx = (size_t)((my - 64.0f) / 40.0f);
                    if (idx < row_count) {
                        selected = idx;
                    }
                } else if (mode == MODE_CUSTOMIZE && my >= 220.0f && my <= 268.0f) {
                    int sw = (int)((mx - 16.0f) / 64.0f);
                    if (sw >= 0 && sw < 4) {
                        theme.accent_rgba = swatches[sw];
                        player_appearance_save(&theme);
                    }
                }
            }
        }
        render_picker_frame(host, mode, rows, row_count, selected, &theme, batch_toggle);
        SDL_Delay(16);
    }

    ush_host_close(host);
    return 0;
}
