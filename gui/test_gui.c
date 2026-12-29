#define _POSIX_C_SOURCE 200809L

#include "capture_box.h"
#include "forget.h"
#include "light.h"
#include "pcm_stream.h"
#include "ui_layout.h"
#include "widgets.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <umber-shell/controls.h>
#include <umber-shell/media.h>
#include <umber.h>
#include <umber/cpu.h>
#include <unistd.h>

static volatile sig_atomic_t g_test_child_pid = 0;
static char g_test_cleanup_sock[256] = "";
static char g_test_cleanup_dir[256] = "";

static void cleanup_tracked_child(void) {
    pid_t pid = (pid_t)g_test_child_pid;
    if (pid > 0) {
        g_test_child_pid = 0;
        (void)kill(pid, SIGKILL);
        int st = 0;
        while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
        }
    }
    if (g_test_cleanup_sock[0] != '\0') {
        unlink(g_test_cleanup_sock);
        g_test_cleanup_sock[0] = '\0';
    }
    if (g_test_cleanup_dir[0] != '\0') {
        rmdir(g_test_cleanup_dir);
        g_test_cleanup_dir[0] = '\0';
    }
}

static void on_test_fatal_signal(int sig) {
    cleanup_tracked_child();
    signal(sig, SIG_DFL);
    raise(sig);
}

static void sleep_ms(long ms) {
    struct timespec ts = {.tv_sec = ms / 1000L, .tv_nsec = (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

static void write_u32_le(uint8_t p[4], uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void write_u16_le(uint8_t p[2], uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

static void *cancel_soon_thread(void *arg) {
    pcm_stream *s = arg;
    sleep_ms(50);
    pcm_stream_cancel(s);
    return NULL;
}

static void test_pcm_stream_growable_peaks_cap_seek_and_cancel_wakeup(void) {
    pcm_stream s = {0};
    assert(pcm_stream_init(&s, 24000U, 1U, 2U, 48000U)); /* 1.0 s RAM cap */

    /* Append 0.1 s (2400 samples = 4800 bytes) -> 5 peak bins of 20 ms each. */
    uint8_t chunk[4800];
    for (size_t i = 0; i < 2400U; ++i) {
        int16_t sv = (i % 2U == 0U) ? 16384 : -16384;
        memcpy(chunk + i * 2U, &sv, 2U);
    }
    assert(pcm_stream_append(&s, chunk, sizeof chunk));
    assert(fabs(pcm_stream_buffered_seconds(&s) - 0.1) < 0.001);

    float peaks[16];
    size_t bins = pcm_stream_copy_peaks(&s, peaks, 16U);
    assert(bins == 5U);
    assert(fabsf(peaks[0] - 0.5f) < 0.02f);

    /* A Nyquist square wave lands in the high band; reads past the written extent fail. */
    float level = 0.0f;
    float bands[3] = {0.0f, 0.0f, 0.0f};
    assert(pcm_stream_level_at(&s, 0.05, &level, bands));
    assert(fabsf(level - 0.5f) < 0.02f);
    assert(bands[2] > bands[0] && bands[2] > bands[1]);
    assert(!pcm_stream_level_at(&s, 0.5, &level, bands));

    /* Seeking within written extent succeeds; seeking past written extent fails cleanly. */
    assert(pcm_stream_seek(&s, 2400) == 2400);
    assert(pcm_stream_seek(&s, 9600) == -1);

    /* Reading at offset >= len blocks until cancel wakes it cleanly (no deadlock). */
    pthread_t killer;
    assert(pthread_create(&killer, NULL, cancel_soon_thread, &s) == 0);
    uint8_t out[64];
    int64_t r = pcm_stream_read(&s, 4800U, out, sizeof out);
    assert(r == -1);
    pthread_join(killer, NULL);
    pcm_stream_deinit(&s);

    /* Explicit cap refuses append cleanly without corrupting buffer. */
    assert(pcm_stream_init(&s, 24000U, 1U, 2U, 6000U));
    assert(pcm_stream_append(&s, chunk, sizeof chunk));
    assert(!pcm_stream_append(&s, chunk, sizeof chunk));
    pcm_stream_deinit(&s);
}

static void test_viewport_clamping_and_taste_bounds(void) {
    /* 1. Playback pill defaults & bounds on 1920x1080 */
    fari_geom pill = fari_default_geometry(FARI_MODE_PLAYBACK, 1920U, 1080U);
    assert(pill.width == 360U && pill.height == 64U);
    assert(pill.margin_left >= FARI_VIEWPORT_MARGIN);
    assert(pill.margin_top >= FARI_VIEWPORT_MARGIN);
    assert((uint32_t)pill.margin_left + pill.width <= 1920U - FARI_VIEWPORT_MARGIN);
    assert((uint32_t)pill.margin_top + pill.height <= 1080U - FARI_VIEWPORT_MARGIN);

    /* Oversized resize on Playback pill clamps to 560x180 */
    fari_geom pill_big = fari_clamp_geometry(FARI_MODE_PLAYBACK,
                                             (fari_geom){.margin_left = 100, .margin_top = 100, .width = 1200U, .height = 500U},
                                             1920U, 1080U);
    assert(pill_big.width == 560U && pill_big.height == 180U);

    /* Undersized resize on Playback pill clamps to 300x52 */
    fari_geom pill_small = fari_clamp_geometry(FARI_MODE_PLAYBACK,
                                               (fari_geom){.margin_left = 100, .margin_top = 100, .width = 50U, .height = 10U},
                                               1920U, 1080U);
    assert(pill_small.width == 300U && pill_small.height == 52U);

    /* 2. Compose bounds on 1920x1080: max 720x540, default 460x240 */
    fari_geom comp_def = fari_default_geometry(FARI_MODE_COMPOSE, 1920U, 1080U);
    assert(comp_def.width == 460U && comp_def.height == 240U);
    fari_geom comp_over = fari_clamp_geometry(FARI_MODE_COMPOSE,
                                              (fari_geom){.margin_left = -500, .margin_top = -300, .width = 1800U, .height = 999U},
                                              1920U, 1080U);
    assert(comp_over.width == 720U && comp_over.height == 540U);
    assert(comp_over.margin_left == FARI_VIEWPORT_MARGIN);
    assert(comp_over.margin_top == FARI_VIEWPORT_MARGIN);

    /* 3. Settings bounds on 1000x800 match the expanded player: <= min(760, 65%)=650 x <= min(640, 70%)=560 */
    fari_geom cust_over = fari_clamp_geometry(FARI_MODE_SETTINGS,
                                              (fari_geom){.margin_left = 9999, .margin_top = 9999, .width = 900U, .height = 900U},
                                              1000U, 800U);
    assert(cust_over.width == 650U && cust_over.height == 560U);
    assert(cust_over.margin_left == 1000 - 650 - FARI_VIEWPORT_MARGIN);
    assert(cust_over.margin_top == 800 - 560 - FARI_VIEWPORT_MARGIN);

    /* 4. Tiny 400x300 monitor: overlay and margins NEVER escape monitor */
    fari_geom tiny_comp = fari_clamp_geometry(FARI_MODE_COMPOSE,
                                              (fari_geom){.margin_left = 350, .margin_top = 280, .width = 720U, .height = 540U},
                                              400U, 300U);
    assert(tiny_comp.width <= 400U - 2U * FARI_VIEWPORT_MARGIN);
    assert(tiny_comp.height <= 300U - 2U * FARI_VIEWPORT_MARGIN);
    assert(tiny_comp.width == 260U && tiny_comp.height == 180U);
    assert(tiny_comp.margin_left >= FARI_VIEWPORT_MARGIN);
    assert(tiny_comp.margin_top >= FARI_VIEWPORT_MARGIN);
    assert((uint32_t)tiny_comp.margin_left + tiny_comp.width <= 400U - FARI_VIEWPORT_MARGIN);
    assert((uint32_t)tiny_comp.margin_top + tiny_comp.height <= 300U - FARI_VIEWPORT_MARGIN);

    fari_geom tiny_cust = fari_clamp_geometry(FARI_MODE_SETTINGS,
                                              (fari_geom){.margin_left = -100, .margin_top = 999, .width = 500U, .height = 500U},
                                              400U, 300U);
    assert(tiny_cust.width == 260U && tiny_cust.height == 210U);
    assert(tiny_cust.margin_left == FARI_VIEWPORT_MARGIN);
    assert((uint32_t)tiny_cust.margin_top + tiny_cust.height == 300U - FARI_VIEWPORT_MARGIN);

    /* 5. Morph expansion near bottom-right corner shifts inward and clamps every frame */
    fari_geom corner_pill = {.margin_left = 1548, .margin_top = 1004, .width = 360U, .height = 64U};
    corner_pill = fari_clamp_geometry(FARI_MODE_PLAYBACK, corner_pill, 1920U, 1080U);
    fari_geom target = fari_morph_target_geometry(corner_pill, FARI_MODE_COMPOSE, 460U, 240U, 1920U, 1080U);
    assert((uint32_t)target.margin_left + target.width <= 1920U - FARI_VIEWPORT_MARGIN);
    assert((uint32_t)target.margin_top + target.height <= 1080U - FARI_VIEWPORT_MARGIN);
    assert(target.margin_left >= FARI_VIEWPORT_MARGIN && target.margin_top >= FARI_VIEWPORT_MARGIN);

    fari_morph m = {0};
    fari_morph_start(&m, corner_pill, target, 1000U, false);
    assert(m.active);
    for (uint64_t t = 1000U; t <= 1220U; t += 15U) {
        fari_geom s = fari_morph_sample(&m, FARI_MODE_COMPOSE, t, 1920U, 1080U);
        assert(s.margin_left >= FARI_VIEWPORT_MARGIN);
        assert(s.margin_top >= FARI_VIEWPORT_MARGIN);
        assert((uint32_t)s.margin_left + s.width <= 1920U - FARI_VIEWPORT_MARGIN);
        assert((uint32_t)s.margin_top + s.height <= 1080U - FARI_VIEWPORT_MARGIN);
    }
    assert(!m.active);

    /* 6. Drawer toggle (PLAYBACK <-> NOWPLAYING) keeps title row (margin_top) fixed in both directions,
     * shifting up by the minimum needed near the bottom edge and restoring on collapse. */
    bool shifted = false;
    int32_t saved_top = 0;
    fari_geom mid_pill = {.margin_left = 700, .margin_top = 400, .width = 470U, .height = 66U};
    fari_geom mid_exp =
        fari_drawer_toggle_geometry(mid_pill, FARI_MODE_NOWPLAYING, 470U, 300U, 2560U, 1440U, &shifted, &saved_top);
    assert(mid_exp.margin_top == 400 && mid_exp.height == 300U && !shifted);
    fari_geom mid_back =
        fari_drawer_toggle_geometry(mid_exp, FARI_MODE_PLAYBACK, 470U, 66U, 2560U, 1440U, &shifted, &saved_top);
    assert(mid_back.margin_top == 400 && mid_back.height == 66U && !shifted);

    /* Near bottom edge of 2560x1440: pill at y=1338 (bottom=1404) shifts up to 1440-12-300=1128, then restores. */
    fari_geom bot_pill = {.margin_left = 1045, .margin_top = 1338, .width = 470U, .height = 66U};
    fari_geom bot_exp =
        fari_drawer_toggle_geometry(bot_pill, FARI_MODE_NOWPLAYING, 470U, 300U, 2560U, 1440U, &shifted, &saved_top);
    assert(bot_exp.margin_top == 1440 - FARI_VIEWPORT_MARGIN - 300);
    assert(bot_exp.height == 300U && shifted && saved_top == 1338);
    fari_geom bot_back =
        fari_drawer_toggle_geometry(bot_exp, FARI_MODE_PLAYBACK, 470U, 66U, 2560U, 1440U, &shifted, &saved_top);
    assert(bot_back.margin_top == 1338 && bot_back.height == 66U && !shifted);

    /* If the expanded drawer was moved after shifting (shifted cleared), collapse keeps its new top edge. */
    bot_exp =
        fari_drawer_toggle_geometry(bot_pill, FARI_MODE_NOWPLAYING, 470U, 300U, 2560U, 1440U, &shifted, &saved_top);
    assert(shifted);
    bot_exp.margin_top = 520;
    shifted = false;
    bot_back = fari_drawer_toggle_geometry(bot_exp, FARI_MODE_PLAYBACK, 470U, 66U, 2560U, 1440U, &shifted, &saved_top);
    assert(bot_back.margin_top == 520 && bot_back.height == 66U);

    /* Compose retains its own bottom-anchored rule for mode morphs. */
    fari_geom comp_base = {.margin_left = 700, .margin_top = 500, .width = 460U, .height = 240U};
    fari_geom comp_grown = fari_morph_target_geometry(comp_base, FARI_MODE_COMPOSE, 460U, 320U, 2560U, 1440U);
    assert(comp_grown.margin_top + (int32_t)comp_grown.height == comp_base.margin_top + (int32_t)comp_base.height);
    assert(comp_grown.margin_top == 420);

    /* Compose drawer/height resize anchors the top edge, clamps at the bottom, and restores on collapse. */
    bool cshifted = false;
    int32_t csaved_top = 0;
    fari_geom ce1 = fari_compose_resize_geometry(comp_base, 460U, 360U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(ce1.margin_top == 500 && ce1.height == 360U && !cshifted);
    fari_geom cc1 = fari_compose_resize_geometry(ce1, 460U, 240U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(cc1.margin_top == 500 && cc1.height == 240U && !cshifted);

    /* Near bottom edge of 2560x1440: expand shifts up minimally, further growth preserves saved_top,
     * partial shrink steps toward saved_top, and full collapse restores saved_top exactly. */
    fari_geom bot_comp = {.margin_left = 1045, .margin_top = 1140, .width = 460U, .height = 240U};
    fari_geom be1 = fari_compose_resize_geometry(bot_comp, 460U, 340U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(be1.margin_top == 1440 - FARI_VIEWPORT_MARGIN - 340);
    assert(be1.height == 340U && cshifted && csaved_top == 1140);
    fari_geom be2 = fari_compose_resize_geometry(be1, 460U, 420U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(be2.margin_top == 1440 - FARI_VIEWPORT_MARGIN - 420);
    assert(be2.height == 420U && cshifted && csaved_top == 1140);
    fari_geom bs1 = fari_compose_resize_geometry(be2, 460U, 310U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(bs1.margin_top == 1440 - FARI_VIEWPORT_MARGIN - 310);
    assert(bs1.height == 310U && cshifted && csaved_top == 1140);
    fari_geom bs2 = fari_compose_resize_geometry(bs1, 460U, 240U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(bs2.margin_top == 1140 && bs2.height == 240U && !cshifted);

    /* Manual drag clears shifted state so collapse keeps the user's new top edge. */
    be1 = fari_compose_resize_geometry(bot_comp, 460U, 360U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(cshifted);
    be1.margin_top = 480;
    cshifted = false;
    bs2 = fari_compose_resize_geometry(be1, 460U, 240U, 2560U, 1440U, &cshifted, &csaved_top);
    assert(bs2.margin_top == 480 && bs2.height == 240U && !cshifted);
}

static void test_hit_testing_and_cursor_routing(void) {
    const fari_skin *studio = fari_skin_get(FARI_SKIN_STUDIO);
    fari_hit_ctx ctx = {
        .mode = FARI_MODE_COMPOSE,
        .skin = studio,
        .scale = 1.0f,
        .width = 460.0f,
        .height = 240.0f,
        .has_audio = true,
        .has_back = false,
        .job_state = FARI_JOB_IDLE,
    };

    /* Compose hit routing */
    fari_compose_layout cl = fari_layout_compose(studio, 1.0f, 460.0f, 240.0f, true);
    fari_hit_result h =
        fari_hit_test(&ctx, cl.text_area.x + cl.text_area.w * 0.5f, cl.text_area.y + cl.text_area.h * 0.5f);
    assert(h.kind == FARI_HIT_TEXT_AREA);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_TEXT);

    /* Non-interactive chrome routes to whole-surface drag */
    h = fari_hit_test(&ctx, 40.0f, 16.0f);
    assert(h.kind == FARI_HIT_DRAG);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_GRAB);
    assert(fari_cursor_for_hit(h.kind, true) == FARI_CURSOR_GRABBING);

    /* Resize zones: right edge, bottom edge, bottom-right corner */
    h = fari_hit_test(&ctx, 458.0f, 100.0f);
    assert(h.kind == FARI_HIT_RESIZE_RIGHT);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_EW_RESIZE);

    h = fari_hit_test(&ctx, 200.0f, 238.0f);
    assert(h.kind == FARI_HIT_RESIZE_BOTTOM);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_NS_RESIZE);

    h = fari_hit_test(&ctx, 456.0f, 236.0f);
    assert(h.kind == FARI_HIT_RESIZE_CORNER);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_NWSE_RESIZE);

    /* Buttons & two knobs in Compose */
    h = fari_hit_test(&ctx, cl.btn_speak.x + 10.0f, cl.btn_speak.y + 10.0f);
    assert(h.kind == FARI_HIT_BTN_SPEAK);
    assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_POINTER);

    h = fari_hit_test(&ctx, cl.btn_region.x + 10.0f, cl.btn_region.y + 10.0f);
    assert(h.kind == FARI_HIT_BTN_REGION);

    h = fari_hit_test(&ctx, cl.btn_region.x + cl.btn_region.w - 4.0f, cl.btn_region.y + 10.0f);
    assert(h.kind == FARI_HIT_BTN_REGION);

    h = fari_hit_test(&ctx, cl.route_picker.x + 10.0f, cl.route_picker.y + 10.0f);
    assert(h.kind == FARI_HIT_ROUTE_PICKER);

    h = fari_hit_test(&ctx, cl.prep_toggle.x + 10.0f, cl.prep_toggle.y + 10.0f);
    assert(h.kind == FARI_HIT_PREP_TOGGLE);

    /* Tall searchable grouped model picker: opens upward when room_above > room_below, filters, and hits items */
    fari_route_catalog pcat = {0};
    const char *pjson =
        "{\"items\":["
        "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\","
        "\"subtitle\":\"54 voices\",\"group\":\"On this computer\",\"group_note\":\"private\","
        "\"tier\":\"free\",\"first_audio_ms\":800},"
        "{\"kind\":\"route\",\"id\":\"gemini:flash-lite\",\"route\":\"gemini:flash-lite\",\"name\":\"Gemini 3.8 Flash Lite\","
        "\"subtitle\":\"30 voices, style prompts\",\"group\":\"Google\",\"group_note\":\"keyring, free tier\","
        "\"tier\":\"free tier\",\"first_audio_ms\":2500},"
        "{\"kind\":\"route\",\"id\":\"openai:gpt-4o-mini-tts\",\"route\":\"openai:gpt-4o-mini-tts\",\"name\":\"GPT-4o mini TTS\","
        "\"subtitle\":\"11 voices\",\"group\":\"OpenAI\",\"group_note\":\"env, paid\",\"tier\":\"paid\"},"
        "{\"kind\":\"route\",\"id\":\"elevenlabs:eleven-v4\",\"route\":\"elevenlabs:eleven-v4\",\"name\":\"Eleven v4\","
        "\"subtitle\":\"streaming\",\"group\":\"ElevenLabs\",\"group_note\":\"pass, paid\",\"tier\":\"paid\"},"
        "{\"kind\":\"route\",\"id\":\"openrouter:gemini-flash\",\"route\":\"openrouter:gemini-flash\",\"name\":\"Gemini 3.8 Flash\","
        "\"subtitle\":\"30 voices, via OpenRouter\",\"group\":\"OpenRouter\",\"group_note\":\"keyring, paid\",\"tier\":\"paid\"}"
        "]}";
    assert(fari_catalog_parse_json(pjson, &pcat));
    assert(pcat.count == 5U);
    assert(pcat.items[0].first_audio_ms == 800);
    assert(pcat.items[2].first_audio_ms == -1);

    fari_picker_model pmodel = {0};
    fari_picker_build(&pcat, "", studio, 1.0f, &pmodel);
    assert(pmodel.item_count == 5U);
    assert(pmodel.count == 10U); /* 5 group headers + 5 items */
    /* Anchored to the chip row, the dropdown hangs flush off it: above with room there, else below. */
    fari_compose_layout pcl = fari_layout_compose(studio, 1.0f, 460.0f, 240.0f, false);
    fari_rect row = {pcl.route_picker.x, pcl.route_picker.y,
                     pcl.prep_toggle.x + pcl.prep_toggle.w - pcl.route_picker.x, pcl.route_picker.h};
    fari_picker_layout up = fari_layout_picker(studio, 1.0f, 460.0f, 240.0f, pmodel.content_h, 600.0f, 60.0f, row);
    assert(up.attached && up.above);
    assert(fabsf(up.panel.y + up.panel.h - row.y) < 0.01f);
    assert(up.panel.x == row.x && up.panel.w == row.w);
    fari_picker_layout down = fari_layout_picker(studio, 1.0f, 460.0f, 240.0f, pmodel.content_h, 40.0f, 600.0f, row);
    assert(down.attached && !down.above);
    assert(fabsf(down.panel.y - (row.y + row.h)) < 0.01f);
    fari_picker_layout playout = fari_layout_picker(studio, 1.0f, 460.0f, 240.0f, pmodel.content_h, 600.0f, 60.0f,
                                                    (fari_rect){0.0f, 0.0f, 0.0f, 0.0f});
    assert(playout.above && !playout.attached);
    assert(playout.panel.y < 0.0f);

    ctx.picker_open = true;
    ctx.picker = &playout;
    ctx.model = &pmodel;
    ctx.picker_scroll = 0.0f;
    h = fari_hit_test(&ctx, playout.search.x + 12.0f, playout.search.y + 8.0f);
    assert(h.kind == FARI_HIT_PICKER_SEARCH);
    /* First item sits at entries[1] */
    h = fari_hit_test(&ctx, playout.list.x + 20.0f, playout.list.y + pmodel.entries[1].y + 10.0f);
    assert(h.kind == FARI_HIT_ROUTE_ITEM && h.item_index == 0);

    /* Type-to-filter narrows groups and items cleanly across name, group, and subtitle */
    fari_picker_model pfilt = {0};
    fari_picker_build(&pcat, "gemini", studio, 1.0f, &pfilt);
    assert(pfilt.item_count == 2U); /* Google + OpenRouter */
    assert(pfilt.count == 4U);
    fari_picker_build(&pcat, "google", studio, 1.0f, &pfilt);
    assert(pfilt.item_count == 1U);
    assert(pfilt.entries[1].index == 1U);
    fari_picker_build(&pcat, "openai", studio, 1.0f, &pfilt);
    assert(pfilt.item_count == 1U);
    assert(pfilt.entries[1].index == 2U);
    fari_picker_build(&pcat, "openrouter", studio, 1.0f, &pfilt);
    assert(pfilt.item_count == 1U);
    assert(pfilt.entries[1].index == 4U);
    fari_picker_build(&pcat, "elevenlabs", studio, 1.0f, &pfilt);
    assert(pfilt.item_count == 1U);
    assert(pfilt.entries[1].index == 3U);

    /* Playback pill hit routing across Studio and Liquid skins */
    uint32_t pw = 0U, ph = 0U;
    fari_playback_size(studio, 1.0f, &pw, &ph);
    fari_playback_layout pl = fari_layout_playback(studio, 1.0f, (float)pw, (float)ph);
    fari_hit_ctx pctx = {
        .mode = FARI_MODE_PLAYBACK,
        .skin = studio,
        .scale = 1.0f,
        .width = (float)pw,
        .height = (float)ph,
        .has_audio = true,
        .job_state = FARI_JOB_PLAYING,
    };

    h = fari_hit_test(&pctx, pl.progress.x + 10.0f, pl.progress.y + 6.0f);
    assert(h.kind == FARI_HIT_WAVEFORM);
    /* The title opens the expanded player; the widget and the gaps drag the pill. */
    h = fari_hit_test(&pctx, pl.label.x + 6.0f, pl.label.y + pl.label.h * 0.5f);
    assert(h.kind == FARI_HIT_TITLE);
    h = fari_hit_test(&pctx, pl.widget.x + pl.widget.w * 0.5f, pl.widget.y + pl.widget.h * 0.5f);
    assert(h.kind == FARI_HIT_DRAG);
    h = fari_hit_test(&pctx, pl.btn_play_pause.x + 5.0f, pl.btn_play_pause.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_PLAY_PAUSE);
    /* No part of the pill jumps straight to compose. */
    for (float hx = 1.0f; hx < (float)pw; hx += 3.0f) {
        for (float hy = 1.0f; hy < (float)ph; hy += 3.0f) {
            fari_hit_result any = fari_hit_test(&pctx, hx, hy);
            assert(any.kind != FARI_HIT_BTN_COMPOSE);
        }
    }
    /* Without audio the seek bar is inert. */
    pctx.has_audio = false;
    h = fari_hit_test(&pctx, pl.progress.x + 10.0f, pl.progress.y + 6.0f);
    assert(h.kind != FARI_HIT_WAVEFORM);
    pctx.has_audio = true;

    /* Every skin shares the pill geometry with the controls in order and inside the pill. */
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t sw = 0U, sh = 0U;
        fari_playback_size(sk, 1.0f, &sw, &sh);
        assert(sw == 470U && sh == 66U);
        fari_playback_layout q = fari_layout_playback(sk, 1.0f, (float)sw, (float)sh);
        assert(q.widget.x > 0.0f && q.widget.x + q.widget.w < q.label.x);
        assert(q.label.x + q.label.w <= q.btn_speed.x);
        assert(q.progress.x + q.progress.w < q.time_label.x);
        assert(q.btn_speed.x + q.btn_speed.w < q.btn_play_pause.x);
        assert(q.btn_play_pause.x + q.btn_play_pause.w < q.btn_close.x);
        assert(q.btn_close.x + q.btn_close.w <= (float)sw);
    }

    /* Expanded player: header play/pause aligned with pill top-right, title toggles, footer seek + speed. */
    fari_nowplaying_layout np = fari_layout_nowplaying(studio, 1.0f, 470.0f, 300.0f, true);
    assert(fabsf((470.0f - np.btn_play_pause.x) - ((float)pw - pl.btn_play_pause.x)) < 0.01f);
    assert(fabsf(np.btn_play_pause.y - pl.btn_play_pause.y) < 0.01f);
    assert(fabsf((470.0f - np.btn_close.x) - ((float)pw - pl.btn_close.x)) < 0.01f);
    assert(fabsf(np.btn_close.y - pl.btn_close.y) < 0.01f);
    assert(np.btn_speed.x > np.time_label.x + np.time_label.w);
    assert(np.btn_forget.x > np.btn_speed.x + np.btn_speed.w);
    fari_nowplaying_layout plain = fari_layout_nowplaying(studio, 1.0f, 470.0f, 300.0f, false);
    assert(fabsf((plain.btn_speed.x + plain.btn_speed.w) - (np.btn_forget.x + np.btn_forget.w)) < 0.01f);
    assert(np.time_label.x > np.progress.x + np.progress.w);
    fari_hit_ctx nctx = pctx;
    nctx.mode = FARI_MODE_NOWPLAYING;
    nctx.footer_badge = true;
    nctx.forget_visible = true;
    nctx.width = 470.0f;
    nctx.height = 300.0f;
    h = fari_hit_test(&nctx, np.btn_new.x + 5.0f, np.btn_new.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_NEW);
    h = fari_hit_test(&nctx, np.btn_play_pause.x + 5.0f, np.btn_play_pause.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_PLAY_PAUSE);
    h = fari_hit_test(&nctx, np.title.x + 5.0f, np.title.y + 5.0f);
    assert(h.kind == FARI_HIT_TITLE);
    h = fari_hit_test(&nctx, np.btn_close.x + 5.0f, np.btn_close.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_CLOSE);
    h = fari_hit_test(&nctx, np.progress.x + 10.0f, np.progress.y + 6.0f);
    assert(h.kind == FARI_HIT_WAVEFORM);
    h = fari_hit_test(&nctx, np.btn_speed_mid.x + np.btn_speed_mid.w * 0.5f, np.btn_speed_mid.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_SPEED_RESET);
    h = fari_hit_test(&nctx, np.btn_forget.x + 10.0f, np.btn_forget.y + 10.0f);
    assert(h.kind == FARI_HIT_BTN_FORGET);
    h = fari_hit_test(&nctx, np.body.x + 30.0f, np.body.y + 20.0f);
    assert(h.kind == FARI_HIT_DRAG);
    assert(np.body.y > np.title.y + np.title.h && np.body.y + np.body.h < np.progress.y);
    h = fari_hit_test(&pctx, pl.btn_close.x + 5.0f, pl.btn_close.y + 5.0f);
    assert(h.kind == FARI_HIT_BTN_CLOSE);

    /* Click-vs-drag threshold and expanded text wheel direction */
    assert(!fari_drag_exceeds_threshold(10.0, 10.0, 12.0, 12.0));
    assert(fari_drag_exceeds_threshold(10.0, 10.0, 14.1, 10.0));
    /* Wheel down (axis_value > 0): pill seeks backward (-1), speed slows (-1), expanded body seeks forward (+1). */
    assert(fari_player_wheel_steps(FARI_MODE_PLAYBACK, false, false, 15.0, 1) == -1);
    assert(fari_player_wheel_steps(FARI_MODE_PLAYBACK, true, false, 15.0, 1) == -1);
    assert(fari_player_wheel_steps(FARI_MODE_NOWPLAYING, true, false, 15.0, 1) == -1);
    assert(fari_player_wheel_steps(FARI_MODE_NOWPLAYING, false, true, 15.0, 1) == 1);
    assert(fari_player_wheel_steps(FARI_MODE_NOWPLAYING, false, true, -15.0, -1) == -1);
    assert(fari_player_wheel_steps(FARI_MODE_NOWPLAYING, false, false, 15.0, 1) == -1);

    /* Hi-res wheel accumulator: discrete+value pair yields exactly 1 step; sub-detent deltas accumulate to 15.0. */
    double wacc = 0.0;
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 1.875, 0) == 0);
    for (int wi = 0; wi < 6; ++wi) {
        assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 1.875, 0) == 0);
    }
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 1.875, 0) == 1);
    assert(fabs(wacc) < 1e-9);
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 30.0, 0) == 2);
    /* Direction reversal discards stale opposite-sign remainder immediately. */
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 7.5, 0) == 0);
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, -15.0, 0) == -1);
    assert(fabs(wacc) < 1e-9);
    /* Discrete event carrying both axis_value and axis_discrete never double-counts and clears remainder. */
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 7.5, 0) == 0);
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, false, true, 15.0, 1) == 1);
    assert(fabs(wacc) < 1e-9);
    assert(fari_player_wheel_accum_steps(&wacc, FARI_MODE_NOWPLAYING, true, true, 15.0, 1) == -1);

    /* Compose auto-grow: clamps to [2, 7] lines + chrome and respects manual resize floor. */
    uint32_t h_empty = fari_compose_auto_height(studio, 1.0f, 0.0f, 20.0f, 0U, 1080U);
    uint32_t h_2lines = fari_compose_auto_height(studio, 1.0f, 40.0f, 20.0f, 0U, 1080U);
    uint32_t h_5lines = fari_compose_auto_height(studio, 1.0f, 100.0f, 20.0f, 0U, 1080U);
    uint32_t h_7lines = fari_compose_auto_height(studio, 1.0f, 140.0f, 20.0f, 0U, 1080U);
    uint32_t h_12lines = fari_compose_auto_height(studio, 1.0f, 240.0f, 20.0f, 0U, 1080U);
    assert(h_empty == h_2lines);
    assert(h_5lines > h_2lines && h_7lines > h_5lines);
    assert(h_12lines == h_7lines);
    assert(fari_compose_auto_height(studio, 1.0f, 40.0f, 20.0f, 340U, 1080U) == 340U);

    /* Speed grid snap & formatting */
    assert(fabs(fari_speed_snap(2.03) - 2.05) < 1e-6);
    assert(fabs(fari_speed_snap(2.02) - 2.0) < 1e-6);
    char sfmt[16];
    fari_format_speed(2.0, sfmt, sizeof sfmt);
    assert(strcmp(sfmt, "2.0\xC3\x97") == 0);
    fari_format_speed(2.25, sfmt, sizeof sfmt);
    assert(strcmp(sfmt, "2.25\xC3\x97") == 0);
    fari_format_speed(2.05, sfmt, sizeof sfmt);
    assert(strcmp(sfmt, "2.05\xC3\x97") == 0);

    float sy = pl.btn_speed.y + pl.btn_speed.h * 0.5f;
    h = fari_hit_test(&pctx, pl.btn_speed_dec.x + 4.0f, sy);
    assert(h.kind == FARI_HIT_BTN_SPEED_DEC);
    h = fari_hit_test(&pctx, pl.btn_speed_mid.x + pl.btn_speed_mid.w * 0.5f, sy);
    assert(h.kind == FARI_HIT_BTN_SPEED_RESET);
    h = fari_hit_test(&pctx, pl.btn_speed_inc.x + 4.0f, sy);
    assert(h.kind == FARI_HIT_BTN_SPEED_INC);

    /* Speed step & cycle math */
    assert(fabs(fari_speed_step(1.0, 1) - 1.1) < 1e-6);
    assert(fabs(fari_speed_step(1.0, -1) - 0.9) < 1e-6);
    assert(fabs(fari_speed_step(0.3, -1) - 0.25) < 1e-6);
    assert(fabs(fari_speed_step(0.25, -1) - 0.25) < 1e-6);
    assert(fabs(fari_speed_step(4.0, 1) - 4.0) < 1e-6);
    assert(fabs(fari_speed_step(3.95, 1) - 4.0) < 1e-6);
    assert(fabs(fari_speed_cycle(1.0) - 1.25) < 1e-6);
    assert(fabs(fari_speed_cycle(2.0) - 0.75) < 1e-6);

    /* Playback pill corner drags rather than resizes */
    h = fari_hit_test(&pctx, (float)pw - 2.0f, (float)ph - 2.0f);
    assert(h.kind == FARI_HIT_DRAG);

    /* Settings Appearance tab hit routing: 5 skins + System/Dark/Light + Skin/Custom Accents + Sliders + Reset */
    fari_customize_layout cu = fari_layout_customize(studio, 1.0f, 484.0f, 420.0f, true);
    fari_hit_ctx cctx = {
        .mode = FARI_MODE_SETTINGS,
        .skin = studio,
        .scale = 1.0f,
        .width = 484.0f,
        .height = 420.0f,
        .has_back = true,
        .settings_tab = FARI_SETTINGS_TAB_APPEARANCE,
    };
    h = fari_hit_test(&cctx, cu.skins[FARI_SKIN_LIQUID].x + 10.0f, cu.skins[FARI_SKIN_LIQUID].y + 10.0f);
    assert(h.kind == FARI_HIT_SKIN && h.item_index == (int32_t)FARI_SKIN_LIQUID);
    h = fari_hit_test(&cctx, cu.theme_modes[2].x + 8.0f, cu.theme_modes[2].y + 8.0f);
    assert(h.kind == FARI_HIT_THEME_MODE && h.item_index == (int32_t)FARI_THEME_LIGHT);
    h = fari_hit_test(&cctx, cu.accents[0].x + 5.0f, cu.accents[0].y + 5.0f);
    assert(h.kind == FARI_HIT_ACCENT && h.item_index == 0);
    h = fari_hit_test(&cctx, cu.accents[3].x + 5.0f, cu.accents[3].y + 5.0f);
    assert(h.kind == FARI_HIT_ACCENT && h.item_index == 3);
    h = fari_hit_test(&cctx, cu.slider_opacity.x + 20.0f, cu.slider_opacity.y + 8.0f);
    assert(h.kind == FARI_HIT_SLIDER_OPACITY);
    h = fari_hit_test(&cctx, cu.btn_reset_defaults.x + 20.0f, cu.btn_reset_defaults.y + 8.0f);
    assert(h.kind == FARI_HIT_BTN_RESET_DEFAULTS);
}

static void test_mode_state_catalog_and_persistence(void) {
    /* Keyboard interactivity contract per mode */
    assert(fari_mode_wants_keyboard(FARI_MODE_COMPOSE) == true);
    assert(fari_mode_wants_keyboard(FARI_MODE_SETTINGS) == true);
    assert(fari_mode_wants_keyboard(FARI_MODE_PLAYBACK) == false);
    assert(fari_mode_wants_keyboard(FARI_MODE_CAPTURE_HANDOFF) == false);

    /* Catalog snapshot JSON parsing (setups + routes + badges + prices) */
    const char *snap_json =
        "{"
        "\"default_route\": \"openrouter:kokoro-82m\","
        "\"default_setup\": \"fast\","
        "\"default_prep\": \"none\","
        "\"prep_on_backend\": \"gemini\","
        "\"items\": ["
        "  {\"kind\": \"setup\", \"id\": \"fast\", \"label\": \"fast\", \"route\": \"local:kokoro\", \"badge\": \"local\", \"price_per_1k\": 0.0},"
        "  {\"kind\": \"route\", \"id\": \"local:kokoro\", \"label\": \"local:kokoro\", \"route\": \"local:kokoro\", \"badge\": \"local\", \"price_per_1k\": 0.0},"
        "  {\"kind\": \"route\", \"id\": \"openrouter:kokoro-82m\", \"label\": \"openrouter:kokoro-82m\", \"route\": \"openrouter:kokoro-82m\", \"badge\": \"ZDR\", \"price_per_1k\": 0.00099}"
        "]"
        "}";
    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(snap_json, &cat));
    assert(cat.count == 3U);
    assert(cat.items[0].is_setup && strcmp(cat.items[0].id, "fast") == 0);
    assert(!cat.items[2].is_setup && strcmp(cat.items[2].badge, "ZDR") == 0);
    assert(fabs(cat.items[2].price_per_1k - 0.00099) < 1e-6);
    assert(fari_catalog_find_selection(&cat, "", "") == 0U); /* default_setup "fast" */
    assert(fari_catalog_find_selection(&cat, "openrouter:kokoro-82m", "") == 2U);

    char price_str[32];
    fari_catalog_format_price(&cat.items[0], price_str, sizeof price_str);
    assert(strcmp(price_str, "free") == 0);
    fari_catalog_format_price(&cat.items[2], price_str, sizeof price_str);
    assert(strcmp(price_str, "$0.0010/1k") == 0);

    /* Fallback compatibility with `fari models --json` array output; prep_on_backend must NOT default to gemini. */
    const char *models_json =
        "[{\"route\": \"local:kokoro\", \"provider\": \"local\", \"standard_usd_per_1k_chars\": 0.0, \"privacy\": {\"training\": \"none\", \"retention\": \"zero\"}}]";
    fari_route_catalog cat2 = {0};
    assert(fari_catalog_parse_json(models_json, &cat2));
    assert(cat2.count == 1U && strcmp(cat2.items[0].badge, "local") == 0);
    assert(cat2.prep_on_backend[0] == '\0');

    fari_route_catalog fb = {0};
    fari_catalog_init_fallback(&fb);
    assert(fb.prep_on_backend[0] == '\0');

    /* Isolated XDG_STATE_HOME and XDG_CONFIG_HOME for migration, persistence, and reset checks. */
    char state_dir[] = "/tmp/fari-gui-state-XXXXXX";
    char config_dir[] = "/tmp/fari-gui-cfg-XXXXXX";
    assert(mkdtemp(state_dir) != NULL);
    assert(mkdtemp(config_dir) != NULL);
    setenv("XDG_STATE_HOME", state_dir, 1);
    setenv("XDG_CONFIG_HOME", config_dir, 1);

    /* 1. Legacy ~/.config/fari/appearance.toml migrates ONCE into $XDG_STATE_HOME/fari/appearance.toml. */
    char legacy_dir[256];
    char legacy_file[300];
    char state_app_file[300];
    snprintf(legacy_dir, sizeof legacy_dir, "%s/fari", config_dir);
    assert(mkdir(legacy_dir, 0755) == 0);
    snprintf(legacy_file, sizeof legacy_file, "%s/appearance.toml", legacy_dir);
    snprintf(state_app_file, sizeof state_app_file, "%s/fari/appearance.toml", state_dir);

    FILE *lf = fopen(legacy_file, "w");
    assert(lf != NULL);
    fputs("preset = \"paper\"\naccent_index = 4\nopacity = 0.84\nscale = 1.10\ncorner_radius = 20.0\ndark_theme = 0\n",
          lf);
    fclose(lf);

    player_appearance migrated = {0};
    assert(player_appearance_load(&migrated));
    assert(migrated.theme_mode == FARI_THEME_LIGHT);
    assert(!migrated.dark_theme);
    assert(migrated.accent_index == 4U);
    assert(fabsf(migrated.opacity - 0.84f) < 0.01f);
    assert(fabsf(migrated.scale - 1.10f) < 0.01f);
    assert(fabsf(migrated.corner_radius - 20.0f) < 0.1f);
    assert(access(state_app_file, F_OK) == 0);

    /* Mutating the legacy config copy after migration has zero effect; config copy is never read/written again. */
    lf = fopen(legacy_file, "w");
    assert(lf != NULL);
    fputs("preset = \"obsidian\"\naccent_index = 1\ndark_theme = 1\n", lf);
    fclose(lf);

    player_appearance reloaded_app = {0};
    assert(player_appearance_load(&reloaded_app));
    assert(reloaded_app.theme_mode == FARI_THEME_LIGHT);
    assert(reloaded_app.accent_index == 4U);

    /* Saving updates only state, never config copy. */
    assert(player_appearance_set_theme_mode(&reloaded_app, FARI_THEME_SYSTEM));
    assert(player_appearance_set_system_light(&reloaded_app, true));
    assert(!reloaded_app.dark_theme);
    assert(player_appearance_set_system_light(&reloaded_app, false));
    assert(reloaded_app.dark_theme);
    assert(player_appearance_set_skin(&reloaded_app, FARI_SKIN_CONSOLE));
    assert(player_appearance_save(&reloaded_app));

    player_appearance skin_reloaded = {0};
    assert(player_appearance_load(&skin_reloaded));
    assert(skin_reloaded.skin == FARI_SKIN_CONSOLE);

    /* All 5 skins resolve cleanly in both light and dark modes */
    for (uint32_t s = 0U; s < (uint32_t)FARI_SKIN_COUNT; ++s) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)s);
        fari_skin_id parsed = FARI_SKIN_STUDIO;
        assert(fari_skin_from_name(sk->id, &parsed) && parsed == (fari_skin_id)s);
        fari_palette pl = {0}, pd = {0};
        fari_skin_resolve_palette(sk, false, 1.0f, 0U, &pl);
        fari_skin_resolve_palette(sk, true, 1.0f, 0U, &pd);
        assert((pl.card_top >> 24U) > 0U && (pd.card_top >> 24U) > 0U);
        assert(pl.card_top != pd.card_top);
    }

    /* Reset writes clean defaults into state so legacy config copy is still ignored on next load. */
    assert(player_appearance_reset(&reloaded_app, false));
    assert(reloaded_app.skin == FARI_SKIN_LIQUID);
    assert(reloaded_app.theme_mode == FARI_THEME_SYSTEM);
    assert(reloaded_app.accent_index == 0U);
    player_appearance after_reset = {0};
    assert(player_appearance_load(&after_reset));
    assert(after_reset.skin == FARI_SKIN_LIQUID);
    assert(after_reset.theme_mode == FARI_THEME_SYSTEM);
    assert(after_reset.accent_index == 0U);

    /* 2. Speed persistence & reset in $XDG_STATE_HOME/fari/player.json. */
    assert(fabs(player_load_saved_speed(1.0) - 1.0) < 0.001);
    assert(player_save_speed(1.35));
    assert(fabs(player_load_saved_speed(1.0) - 1.35) < 0.001);
    assert(player_reset_saved_speed());
    assert(fabs(player_load_saved_speed(1.0) - 1.0) < 0.001);

    /* 3. Overlay choices (route/setup) + per-output size/position persistence & reset. */
    fari_ui_state_store store = {0};
    snprintf(store.preferred_sink, sizeof store.preferred_sink, "pipewire/desk.analog-stereo");
    store.has_choice_route = true;
    store.choice_is_setup = true;
    snprintf(store.choice_setup, sizeof store.choice_setup, "fast");
    snprintf(store.choice_route, sizeof store.choice_route, "local:kokoro");
    fari_output_state out_dp1 = {
        .output_name = "DP-1",
        .margin_left = 3200,
        .margin_top = 2400,
        .compose_w = 900U,
        .compose_h = 700U,
        .has_position = true,
    };
    fari_ui_state_upsert(&store, &out_dp1);
    assert(fari_ui_state_save(&store));

    fari_ui_state_store reloaded = {0};
    fari_ui_state_load(&reloaded);
    assert(strcmp(reloaded.preferred_sink, store.preferred_sink) == 0);
    assert(reloaded.has_choice_route && reloaded.choice_is_setup);
    assert(strcmp(reloaded.choice_setup, "fast") == 0);
    assert(strcmp(reloaded.choice_route, "local:kokoro") == 0);
    const fari_output_state *found = fari_ui_state_find(&reloaded, "DP-1");
    assert(found != NULL);
    assert(found->margin_left == 3200 && found->compose_w == 900U);

    /* Legacy ui-state.json carrying old choice_prep_* fields loads cleanly and does not write them back. */
    const char *state_home = getenv("XDG_STATE_HOME");
    assert(state_home != NULL && state_home[0] != '\0');
    char ui_state_file[512];
    snprintf(ui_state_file, sizeof ui_state_file, "%s/fari/ui-state.json", state_home);
    FILE *lfp = fopen(ui_state_file, "w");
    assert(lfp != NULL);
    fputs("{\n"
          "  \"choice_route\": \"local:kokoro\",\n"
          "  \"choice_setup\": \"fast\",\n"
          "  \"choice_is_setup\": true,\n"
          "  \"choice_prep_enabled\": true,\n"
          "  \"choice_prep_backend\": \"openrouter\",\n"
          "  \"choice_prep_model\": \"qwen/qwen3.8-27b\",\n"
          "  \"outputs\": [\n"
          "    {\"output\": \"DP-1\", \"margin_left\": 3200, \"margin_top\": 2400, \"compose_w\": 900, \"compose_h\": 700}\n"
          "  ]\n"
          "}\n",
          lfp);
    fclose(lfp);

    fari_ui_state_store from_legacy = {0};
    fari_ui_state_load(&from_legacy);
    assert(from_legacy.has_choice_route && from_legacy.choice_is_setup);
    assert(strcmp(from_legacy.choice_setup, "fast") == 0);
    assert(fari_ui_state_find(&from_legacy, "DP-1") != NULL);
    assert(fari_ui_state_save(&from_legacy));
    FILE *rfp = fopen(ui_state_file, "r");
    assert(rfp != NULL);
    char saved_buf[2048] = "";
    size_t saved_n = fread(saved_buf, 1U, sizeof saved_buf - 1U, rfp);
    fclose(rfp);
    saved_buf[saved_n] = '\0';
    assert(strstr(saved_buf, "choice_prep_") == NULL);

    /* Re-clamp loaded off-screen state onto a 1280x720 monitor */
    fari_geom restored = fari_clamp_geometry(
        FARI_MODE_COMPOSE,
        (fari_geom){.margin_left = found->margin_left, .margin_top = found->margin_top, .width = found->compose_w, .height = found->compose_h},
        1280U, 720U);
    /* Tall enough for the instruction with its voice choice, and no taller. */
    assert(restored.width <= 720U && restored.height <= 450U);
    assert((uint32_t)restored.margin_left + restored.width <= 1280U - FARI_VIEWPORT_MARGIN);
    assert((uint32_t)restored.margin_top + restored.height <= 720U - FARI_VIEWPORT_MARGIN);

    assert(fari_ui_state_reset(&reloaded));
    fari_ui_state_store empty_after_reset = {0};
    fari_ui_state_load(&empty_after_reset);
    assert(!empty_after_reset.has_choice_route);
    assert(empty_after_reset.count == 0U);
}

static bool send_ipc(const char *sock_path, const char *req, char *resp, size_t cap) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        close(fd);
        return false;
    }
    ssize_t w = write(fd, req, strlen(req));
    ssize_t r = (w > 0) ? read(fd, resp, cap - 1U) : -1;
    close(fd);
    if (r <= 0) {
        return false;
    }
    resp[r] = '\0';
    return true;
}

static void test_live_libmpv_fari_ui_ipc_roundtrip(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-test-%d.sock", (int)getpid());
    unlink(sock_path);

    int pipefd[2];
    int statusfd[2];
    assert(pipe(pipefd) == 0);
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        close(statusfd[1]);
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "10",
              "--control-socket", sock_path, "--route", "fixture:tone", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    close(pipefd[0]);
    close(statusfd[0]);

    /* Emit a text event with a prep title and an ignored lifecycle event over the standalone status pipe. */
    const char *st_lines =
        "{\"event\":\"text\",\"index\":1,\"start_sample\":0,\"sample_rate\":24000,"
        "\"text\":\"Hello standalone spoken text.\",\"title\":\"Prep Headline\"}\n"
        "{\"event\":\"failed\",\"error_class\":\"Ignored\",\"message\":\"must not disturb standalone\"}\n";
    assert(write(statusfd[1], st_lines, strlen(st_lines)) == (ssize_t)strlen(st_lines));
    close(statusfd[1]);

    /* Write FARIPCM1 header + 1.0s of 24 kHz PCM + clean EOF frame. */
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, 24000U);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    uint8_t flen[4];
    size_t pcm_bytes = 24000U * 2U;
    uint8_t *pcm = calloc(1, pcm_bytes);
    assert(pcm != NULL);
    write_u32_le(flen, (uint32_t)pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    assert(write(pipefd[1], pcm, pcm_bytes) == (ssize_t)pcm_bytes);
    free(pcm);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    /* Wait up to 2s for IPC socket to appear and verify 8 playback verbs + open/customize morph verbs. */
    char resp[2048] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"ok\": true") != NULL);
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    /* Wait briefly for the standalone status pipe to be drained. */
    bool got_spoken = false;
    for (int i = 0; i < 50; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"spoken_chars\": 29") != NULL) {
            got_spoken = true;
            break;
        }
        sleep_ms(20);
    }
    assert(got_spoken);
    assert(strstr(resp, "\"title\": \"Prep Headline\"") != NULL);
    assert(strstr(resp, "\"job_state\": \"idle\"") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"resume\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"toggle\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"speed\", \"arg\": \"1.5\"}\n", resp, sizeof resp));
    assert(strstr(resp, "1.500") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"0.25\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"ok\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"replay\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);

    /* Mode-morph IPC verbs: open -> compose, customize -> settings (appearance tab) */
    assert(send_ipc(sock_path, "{\"verb\": \"open\", \"prep\": \"none\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"customize\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"settings\"") != NULL);
    assert(strstr(resp, "\"settings_tab\": \"appearance\"") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));

    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
}

static void test_live_compose_mode_lazy_mpv_and_ipc_morph(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    char cat_path[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-open-%d.sock", (int)getpid());
    snprintf(cat_path, sizeof cat_path, "/tmp/fari-ui-cat-%d.json", (int)getpid());
    unlink(sock_path);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\": \"openrouter:kokoro-82m\", \"default_prep\": \"none\", \"prep_on_backend\": \"\", "
          "\"items\": ["
          "{\"kind\": \"route\", \"id\": \"openrouter:kokoro-82m\", \"label\": \"openrouter:kokoro-82m\", "
          "\"route\": \"openrouter:kokoro-82m\", \"badge\": \"ZDR\", \"price_per_1k\": 0.00099}"
          "]}\n",
          cf);
    fclose(cf);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--no-window", "--control-socket", sock_path, "--catalog-json", cat_path,
              (char *)NULL);
        _exit(127);
    }

    char resp[2048] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"ok\": true") != NULL);
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(strstr(resp, "\"has_audio\": false") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"\"") != NULL);
    assert(strstr(resp, "\"prep_enabled\": false") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"set_text\", \"text\": \"keep across skins\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"compose_len\": 17") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"skin\", \"arg\": \"liquid\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"skin\": \"liquid\"") != NULL);
    assert(strstr(resp, "\"compose_len\": 17") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"skin\", \"arg\": \"console\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"skin\": \"console\"") != NULL);
    assert(strstr(resp, "\"compose_len\": 17") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"theme\", \"arg\": \"light\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"theme_mode\": \"light\"") != NULL);
    assert(strstr(resp, "\"dark_theme\": false") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"reset\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"theme_mode\": \"system\"") != NULL);
    assert(strstr(resp, "\"skin\": \"liquid\"") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"customize\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"settings\"") != NULL);
    assert(strstr(resp, "\"settings_tab\": \"appearance\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"open\", \"route\": \"openrouter:kokoro-82m\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));

    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    unlink(cat_path);
}

static void test_status_parser_and_job_layout_hits(void) {
    fari_status_event ev = {0};
    assert(fari_status_parse_line(
        "{\"schema\":\"fari/status-1\",\"event\":\"accepted\",\"route\":\"fixture:tone\",\"prep_backend\":\"none\"}",
        &ev));
    assert(ev.kind == FARI_STATUS_ACCEPTED);
    assert(strcmp(ev.route, "fixture:tone") == 0);
    assert(strcmp(ev.prep_backend, "none") == 0);

    assert(fari_status_parse_line(
        "{\"event\":\"refused\",\"error_class\":\"PolicyError\",\"reason\":\"pass --allow-subscription-prep\"}", &ev));
    assert(ev.kind == FARI_STATUS_REFUSED);
    assert(strcmp(ev.error_class, "PolicyError") == 0);
    assert(strcmp(ev.message, "pass --allow-subscription-prep") == 0);

    assert(fari_status_parse_line("{\"event\":\"prepping\",\"prep_backend\":\"groq\"}", &ev));
    assert(ev.kind == FARI_STATUS_PREPPING && strcmp(ev.prep_backend, "groq") == 0);

    /* Spoken text with its start time, prep title, and JSON escapes decoded to UTF-8. */
    assert(fari_status_parse_line("{\"event\":\"text\",\"index\":1,\"start_sample\":48000,\"sample_rate\":24000,"
                                  "\"text\":\"Caf\\u00e9 \\\"quoted\\\"\\nline \\ud83d\\ude00\",\"title\":\"Short title\"}",
                                  &ev));
    assert(ev.kind == FARI_STATUS_TEXT);
    assert(strcmp(ev.text, "Caf\xC3\xA9 \"quoted\"\nline \xF0\x9F\x98\x80") == 0 ||
           strcmp(ev.text, "Caf\xC3\xA9 \"quoted\" line \xF0\x9F\x98\x80") == 0);
    assert(strcmp(ev.title, "Short title") == 0);
    assert(fabs(ev.start_seconds - 2.0) < 1e-9);
    assert(fari_status_parse_line("{\"event\":\"text\",\"index\":2,\"start_sample\":0,\"sample_rate\":24000,"
                                  "\"text\":\"second\",\"title\":null}",
                                  &ev));
    assert(ev.kind == FARI_STATUS_TEXT && strcmp(ev.text, "second") == 0 && ev.title[0] == '\0');

    assert(fari_status_parse_line("{\"event\":\"synthesizing\",\"route\":\"local:kokoro\"}", &ev));
    assert(ev.kind == FARI_STATUS_SYNTHESIZING);

    assert(fari_status_parse_line("{\"event\":\"first_audio\",\"first_audio_seconds\":0.25}", &ev));
    assert(ev.kind == FARI_STATUS_FIRST_AUDIO);

    assert(fari_status_parse_line("{\"event\":\"playing\",\"sample_rate\":24000}", &ev));
    assert(ev.kind == FARI_STATUS_PLAYING);

    assert(fari_status_parse_line("{\"event\":\"complete\",\"stopped\":true}", &ev));
    assert(ev.kind == FARI_STATUS_COMPLETE && ev.stopped);

    assert(fari_status_parse_line(
        "{\"event\":\"failed\",\"error_class\":\"HttpRequestError\",\"message\":\"route x: HTTP 400: bad voice\"}",
        &ev));
    assert(ev.kind == FARI_STATUS_FAILED);
    assert(strcmp(ev.error_class, "HttpRequestError") == 0);
    assert(strstr(ev.message, "HTTP 400") != NULL);

    /* Notice with route fallback fields and unknown future fields ignored. */
    assert(fari_status_parse_line(
        "{\"schema\":\"fari/status-1\",\"event\":\"notice\","
        "\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"from_route\":\"openai:gpt-4o-mini-tts\","
        "\"reason\":\"rejected API key (HTTP 401)\","
        "\"message\":\"Continuing on gemini:gemini-3.8-flash-lite-tts: rejected API key (HTTP 401)\","
        "\"chunk_index\":2,\"future_flag\":true,\"future_obj\":{\"k\":\"v\"}}",
        &ev));
    assert(ev.kind == FARI_STATUS_NOTICE);
    assert(strcmp(ev.route, "gemini:gemini-3.8-flash-lite-tts") == 0);
    assert(strcmp(ev.from_route, "openai:gpt-4o-mini-tts") == 0);
    assert(strcmp(ev.reason, "rejected API key (HTTP 401)") == 0);
    assert(strstr(ev.message, "HTTP 401") != NULL);
    assert(ev.chunk_index == 2);

    /* Notice without route fields (e.g. promotion ended). */
    assert(fari_status_parse_line(
        "{\"schema\":\"fari/status-1\",\"event\":\"notice\",\"message\":\"Promotion ended on 2026-12-31\"}", &ev));
    assert(ev.kind == FARI_STATUS_NOTICE);
    assert(ev.route[0] == '\0' && ev.from_route[0] == '\0' && ev.reason[0] == '\0');
    assert(strcmp(ev.message, "Promotion ended on 2026-12-31") == 0);
    assert(ev.chunk_index == -1);

    /* Reject malformed or unknown events cleanly. */
    assert(!fari_status_parse_line("not json", &ev));
    assert(!fari_status_parse_line("{\"event\":\"unknown_stage\"}", &ev));
    assert(!fari_status_parse_line("{}", &ev));

    /* Capture lifecycle status events */
    assert(fari_status_parse_line("{\"event\":\"selecting\",\"mode\":\"scroll\"}", &ev));
    assert(ev.kind == FARI_STATUS_SELECTING);
    assert(strcmp(ev.capture_mode, "scroll") == 0);
    assert(fari_status_parse_line(
        "{\"event\":\"capture_region\",\"geometry\":\"120,240 600x400\",\"mode\":\"single\"}", &ev));
    assert(ev.kind == FARI_STATUS_CAPTURE_REGION);
    assert(strcmp(ev.geometry, "120,240 600x400") == 0);
    assert(strcmp(ev.capture_mode, "single") == 0);
    assert(fari_status_parse_line(
        "{\"event\":\"capturing\",\"geometry\":\"120,240 600x400\",\"mode\":\"scroll\"}", &ev));
    assert(ev.kind == FARI_STATUS_CAPTURING);
    assert(strcmp(ev.geometry, "120,240 600x400") == 0);
    assert(strcmp(ev.capture_mode, "scroll") == 0);
    assert(fari_status_parse_line("{\"event\":\"ocr\",\"mode\":\"scroll\"}", &ev));
    assert(ev.kind == FARI_STATUS_OCR);
    assert(strcmp(ev.capture_mode, "scroll") == 0);
    assert(fari_status_parse_line("{\"event\":\"cancelled\",\"mode\":\"scroll\",\"reason\":\"user\"}", &ev));
    assert(ev.kind == FARI_STATUS_CANCELLED);
    assert(strcmp(ev.reason, "user") == 0);

    /* Loading state hit routing */
    const fari_skin *studio = fari_skin_get(FARI_SKIN_STUDIO);
    fari_job_layout jl_load = fari_layout_job_status(studio, 1.0f, 470.0f, 110.0f, false);
    fari_hit_ctx jctx = {
        .mode = FARI_MODE_PLAYBACK,
        .skin = studio,
        .scale = 1.0f,
        .width = 470.0f,
        .height = 110.0f,
        .job_state = FARI_JOB_LOADING,
    };
    fari_hit_result h = fari_hit_test(&jctx, jl_load.btn_back.x + 8.0f, jl_load.btn_back.y + 6.0f);
    assert(h.kind == FARI_HIT_BTN_BACK_COMPOSE);
    h = fari_hit_test(&jctx, jl_load.btn_close.x + 6.0f, jl_load.btn_close.y + 6.0f);
    assert(h.kind == FARI_HIT_BTN_CLOSE);
    h = fari_hit_test(&jctx, jl_load.status_bar.x + 12.0f, jl_load.status_bar.y + 6.0f);
    assert(h.kind == FARI_HIT_DRAG);

    /* Capturing state hit routing (Finish, Close, Drag) */
    fari_job_layout jl_cap = fari_layout_job_status_for(studio, 1.0f, 470.0f, 110.0f, FARI_JOB_CAPTURING);
    assert(jl_cap.btn_back.w > jl_load.btn_back.w);
    jctx.job_state = FARI_JOB_CAPTURING;
    h = fari_hit_test(&jctx, jl_cap.btn_back.x + 8.0f, jl_cap.btn_back.y + 6.0f);
    assert(h.kind == FARI_HIT_BTN_FINISH_CAPTURE);
    h = fari_hit_test(&jctx, jl_cap.btn_close.x + 6.0f, jl_cap.btn_close.y + 6.0f);
    assert(h.kind == FARI_HIT_BTN_CLOSE);
    h = fari_hit_test(&jctx, jl_cap.status_bar.x + 12.0f, jl_cap.status_bar.y + 6.0f);
    assert(h.kind == FARI_HIT_DRAG);
    assert(strcmp(fari_job_state_name(FARI_JOB_CAPTURING), "capturing") == 0);

    /* Refused / failed state hit routing (Retry, Back, Privacy, Close) across all 5 skins */
    assert(fari_job_error_shows_privacy(FARI_JOB_REFUSED, "Error"));
    assert(fari_job_error_shows_privacy(FARI_JOB_FAILED, "PolicyError"));
    assert(fari_job_error_shows_privacy(FARI_JOB_FAILED, "AuthenticationError"));
    assert(fari_job_error_shows_privacy(FARI_JOB_FAILED, "MissingCredentialError"));
    assert(!fari_job_error_shows_privacy(FARI_JOB_FAILED, "HttpRequestError"));
    assert(!fari_job_error_shows_privacy(FARI_JOB_FAILED, NULL));
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t h1 = fari_job_error_height(sk, 1.0f, 1);
        uint32_t h2 = fari_job_error_height(sk, 1.0f, 2);
        uint32_t h3 = fari_job_error_height(sk, 1.0f, 3);
        assert(h1 < h2 && h2 < h3 && h3 <= 180U);
        assert(fari_job_error_height(sk, 1.0f, 0) == h1);
        assert(fari_job_error_height(sk, 1.0f, 5) == h3);

        fari_job_layout jl_ref =
            fari_layout_job_status_ex(sk, 1.0f, 460.0f, (float)h3, FARI_JOB_REFUSED, "PolicyError");
        assert(jl_ref.show_privacy);
        assert(jl_ref.btn_privacy.x >= jl_ref.btn_back.x + jl_ref.btn_back.w);
        assert(jl_ref.btn_privacy.x + jl_ref.btn_privacy.w <= jl_ref.btn_close.x);
        fari_hit_ctx rctx = {
            .mode = FARI_MODE_PLAYBACK,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = (float)h3,
            .job_state = FARI_JOB_REFUSED,
            .job_error_class = "PolicyError",
        };
        assert(fari_hit_test(&rctx, jl_ref.btn_retry.x + 10.0f, jl_ref.btn_retry.y + 8.0f).kind == FARI_HIT_BTN_RETRY);
        assert(fari_hit_test(&rctx, jl_ref.btn_back.x + 10.0f, jl_ref.btn_back.y + 8.0f).kind ==
               FARI_HIT_BTN_BACK_COMPOSE);
        assert(fari_hit_test(&rctx, jl_ref.btn_privacy.x + 10.0f, jl_ref.btn_privacy.y + 8.0f).kind ==
               FARI_HIT_BTN_ERROR_PRIVACY);
        assert(fari_hit_test(&rctx, jl_ref.btn_close.x + 8.0f, jl_ref.btn_close.y + 8.0f).kind == FARI_HIT_BTN_CLOSE);

        fari_job_layout jl_fail =
            fari_layout_job_status_ex(sk, 1.0f, 460.0f, (float)h2, FARI_JOB_FAILED, "HttpRequestError");
        assert(!jl_fail.show_privacy);
        rctx.height = (float)h2;
        rctx.job_state = FARI_JOB_FAILED;
        rctx.job_error_class = "HttpRequestError";
        assert(fari_hit_test(&rctx, jl_fail.btn_back.x + 10.0f, jl_fail.btn_back.y + 8.0f).kind ==
               FARI_HIT_BTN_BACK_COMPOSE);
    }
    assert(strcmp(fari_job_state_name(FARI_JOB_REFUSED), "refused") == 0);
}

static void test_live_supervised_job_failure_and_back_restore(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    char cat_path[128];
    char fake_fari[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-job-%d.sock", (int)getpid());
    snprintf(cat_path, sizeof cat_path, "/tmp/fari-ui-job-cat-%d.json", (int)getpid());
    snprintf(fake_fari, sizeof fake_fari, "/tmp/fari-fake-bin-%d.sh", (int)getpid());
    unlink(sock_path);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"fixture:tone\",\"default_prep\":\"none\",\"prep_on_backend\":\"antigravity\","
          "\"items\":[{\"kind\":\"route\",\"id\":\"fixture:tone\",\"label\":\"fixture:tone\","
          "\"route\":\"fixture:tone\",\"badge\":\"local\",\"price_per_1k\":0.0}]}\n",
          cf);
    fclose(cf);

    /* Mock fari that emits a refused status event on --status-fd and exits 2 (no audio). */
    FILE *ff = fopen(fake_fari, "w");
    assert(ff != NULL);
    fputs("#!/bin/sh\n"
          "SFD=\"\"\n"
          "while [ $# -gt 0 ]; do\n"
          "  if [ \"$1\" = \"--status-fd\" ]; then SFD=\"$2\"; shift 2; continue; fi\n"
          "  shift\n"
          "done\n"
          "if [ -n \"$SFD\" ]; then\n"
          "  printf '{\"event\":\"refused\",\"error_class\":\"PolicyError\",\"reason\":\"subscription prep blocked\"}\\n' >&$SFD\n"
          "fi\n"
          "exit 2\n",
          ff);
    fclose(ff);
    assert(chmod(fake_fari, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("FARI_BIN", fake_fari, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--offscreen", "540x520", "--skin", "liquid", "--theme", "light",
              "--audio-device", "null", "--control-socket", sock_path, "--catalog-json", cat_path, (char *)NULL);
        _exit(127);
    }

    char resp[2048] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"speak\", \"text\": \"keep my text\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);

    bool saw_refused = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"job_state\": \"refused\"") != NULL) {
            saw_refused = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_refused);
    assert(strstr(resp, "PolicyError") != NULL);
    assert(strstr(resp, "subscription prep blocked") != NULL);
    assert(strstr(resp, "\"compose_len\": 12") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"back\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(strstr(resp, "\"compose_len\": 12") != NULL);

    /* Rewrite mock fari to crash silently without emitting any status event -> fallback Failed state. */
    char fake_tmp[256];
    snprintf(fake_tmp, sizeof fake_tmp, "%s.tmp", fake_fari);
    ff = fopen(fake_tmp, "w");
    assert(ff != NULL);
    fputs("#!/bin/sh\necho \"unexpected boom\" >&2\nexit 1\n", ff);
    fclose(ff);
    assert(chmod(fake_tmp, 0755) == 0);
    assert(rename(fake_tmp, fake_fari) == 0);

    assert(send_ipc(sock_path, "{\"verb\": \"speak\"}\n", resp, sizeof resp));
    bool saw_failed = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"job_state\": \"failed\"") != NULL) {
            saw_failed = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_failed);
    assert(strstr(resp, "unexpected boom") != NULL);

    /* A malformed audio header is a player failure even if the child exits cleanly. */
    ff = fopen(fake_tmp, "w");
    assert(ff != NULL);
    fputs("#!/usr/bin/env python3\n"
          "import os, sys, struct\n"
          "if '--pcm-fd' not in sys.argv: sys.exit(0)\n"
          "fd = int(sys.argv[sys.argv.index('--pcm-fd') + 1])\n"
          "os.write(fd, bytes(20))\n", ff);
    fclose(ff);
    assert(chmod(fake_tmp, 0755) == 0);
    assert(rename(fake_tmp, fake_fari) == 0);
    assert(send_ipc(sock_path, "{\"verb\":\"speak\"}\n", resp, sizeof resp));
    for (int i = 0; i < 100; ++i) {
        sleep_ms(20);
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "PlaybackError") != NULL) {
            break;
        }
    }
    assert(strstr(resp, "PlaybackError") != NULL);

    /* Exercise repeated libmpv loads in one process, beyond glibc's static TLS reserve. */
    ff = fopen(fake_tmp, "w");
    assert(ff != NULL);
    fputs("#!/usr/bin/env python3\n"
          "import os, sys, struct\n"
          "if '--pcm-fd' not in sys.argv: sys.exit(0)\n"
          "fd = int(sys.argv[sys.argv.index('--pcm-fd') + 1])\n"
          "with os.fdopen(fd, 'wb') as out:\n"
          "    out.write(struct.pack('<8sIHHII', b'FARIPCM1', 24000, 1, 2, 0, 48000) + bytes(48004))\n", ff);
    fclose(ff);
    assert(chmod(fake_tmp, 0755) == 0);
    assert(rename(fake_tmp, fake_fari) == 0);
    for (int cycle = 0; cycle < 16; ++cycle) {
        assert(send_ipc(sock_path, "{\"verb\":\"speak\"}\n", resp, sizeof resp));
        bool playing = false;
        for (int i = 0; i < 100; ++i) {
            sleep_ms(20);
            if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
                strstr(resp, "\"has_audio\": true") != NULL) {
                playing = true;
                break;
            }
        }
        assert(playing);
        assert(send_ipc(sock_path, "{\"verb\":\"back\"}\n", resp, sizeof resp));
    }

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    unlink(cat_path);
    unlink(fake_fari);
}

typedef struct mock_wake_server {
    int srv_fd;
    char received[1024];
    bool accepted;
} mock_wake_server;

static void *mock_wake_server_thread(void *arg) {
    mock_wake_server *s = arg;
    int cfd = accept(s->srv_fd, NULL, NULL);
    if (cfd >= 0) {
        ssize_t n = read(cfd, s->received, sizeof s->received - 1U);
        if (n > 0) {
            s->received[n] = '\0';
            s->accepted = true;
            const char *ok = "{\"ok\": true, \"mode\": \"compose\", \"mapped\": true}\n";
            (void)write(cfd, ok, strlen(ok));
        }
        close(cfd);
    }
    return NULL;
}

static void test_catalog_cache_load_without_python(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    char cache_root[] = "/tmp/fari-s3-cache-XXXXXX";
    char rt_root[] = "/tmp/fari-s3-rt-XXXXXX";
    assert(mkdtemp(cache_root) != NULL);
    assert(mkdtemp(rt_root) != NULL);

    char cache_fari[64];
    char cache_file[96];
    snprintf(cache_fari, sizeof cache_fari, "%s/fari", cache_root);
    assert(mkdir(cache_fari, 0755) == 0);
    snprintf(cache_file, sizeof cache_file, "%s/ui-catalog.json", cache_fari);
    FILE *cf = fopen(cache_file, "w");
    assert(cf != NULL);
    fputs("{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"openrouter:kokoro-82m\","
          "\"default_prep\":\"none\",\"prep_on_backend\":\"groq\","
          "\"items\":[{\"kind\":\"route\",\"id\":\"openrouter:kokoro-82m\","
          "\"label\":\"openrouter:kokoro-82m\",\"route\":\"openrouter:kokoro-82m\","
          "\"badge\":\"ZDR\",\"price_per_1k\":0.00099}]}\n",
          cf);
    fclose(cf);

    char sock_path[96];
    snprintf(sock_path, sizeof sock_path, "%s/cache-test.sock", rt_root);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("XDG_CACHE_HOME", cache_root, 1);
        setenv("XDG_RUNTIME_DIR", rt_root, 1);
        setenv("FARI_BIN", "/nonexistent/fari-must-not-run", 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--no-window", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[2048] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(15);
    }
    assert(ready);
    assert(strstr(resp, "\"route\": \"openrouter:kokoro-82m\"") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"groq\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"stop_playback\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"ok\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    unlink(cache_file);
    rmdir(cache_fari);
    rmdir(cache_root);
    rmdir(rt_root);
}

static void test_resident_wake_and_stale_socket_recovery(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    char rt_root[] = "/tmp/fari-s3-wake-XXXXXX";
    assert(mkdtemp(rt_root) != NULL);

    char rt_fari[64];
    char ui_sock[96];
    snprintf(rt_fari, sizeof rt_fari, "%s/fari", rt_root);
    assert(mkdir(rt_fari, 0700) == 0);
    snprintf(ui_sock, sizeof ui_sock, "%s/ui.sock", rt_fari);

    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(srv >= 0);
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", ui_sock);
    assert(bind(srv, (struct sockaddr *)&addr, sizeof addr) == 0);
    assert(listen(srv, 4) == 0);

    mock_wake_server ms = {.srv_fd = srv};
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_wake_server_thread, &ms) == 0);

    pid_t wake_pid = fork();
    assert(wake_pid >= 0);
    if (wake_pid == 0) {
        setenv("XDG_RUNTIME_DIR", rt_root, 1);
        setenv("WAYLAND_DISPLAY", "", 1);
        execl(bin, bin, "--mode", "open", "--route", "openrouter:kokoro-82m", "--prep", "none", (char *)NULL);
        _exit(127);
    }
    int wstatus = 0;
    assert(waitpid(wake_pid, &wstatus, 0) == wake_pid);
    pthread_join(th, NULL);
    close(srv);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    assert(ms.accepted);
    assert(strstr(ms.received, "\"verb\":\"open\"") != NULL);
    assert(strstr(ms.received, "\"route\":\"openrouter:kokoro-82m\"") != NULL);
    assert(strstr(ms.received, "\"prep\":\"none\"") != NULL);

    /* Stale socket recovery: dead ui.sock left on disk is unlinked and replaced, not treated as alive. */
    assert(access(ui_sock, F_OK) == 0);
    pid_t stale_pid = fork();
    assert(stale_pid >= 0);
    if (stale_pid == 0) {
        setenv("XDG_RUNTIME_DIR", rt_root, 1);
        setenv("WAYLAND_DISPLAY", "", 1);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", (char *)NULL);
        _exit(127);
    }
    assert(waitpid(stale_pid, &wstatus, 0) == stale_pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 1);
    assert(access(ui_sock, F_OK) != 0);

    char lock_file[112];
    snprintf(lock_file, sizeof lock_file, "%s.lock", ui_sock);
    unlink(lock_file);
    rmdir(rt_fari);
    rmdir(rt_root);
}

static void test_resident_hidden_startup_does_not_wake_existing(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    char rt_root[] = "/tmp/fari-s3-hid-XXXXXX";
    assert(mkdtemp(rt_root) != NULL);
    char rt_fari[64];
    char ui_sock[96];
    snprintf(rt_fari, sizeof rt_fari, "%s/fari", rt_root);
    assert(mkdir(rt_fari, 0700) == 0);
    snprintf(ui_sock, sizeof ui_sock, "%s/ui.sock", rt_fari);

    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(srv >= 0);
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", ui_sock);
    assert(bind(srv, (struct sockaddr *)&addr, sizeof addr) == 0);
    assert(listen(srv, 4) == 0);

    mock_wake_server ms = {.srv_fd = srv};
    pthread_t th;
    assert(pthread_create(&th, NULL, mock_wake_server_thread, &ms) == 0);

    /* A duplicate `--mode resident --hidden` sends status (never open) and exits 0. */
    pid_t dup_pid = fork();
    assert(dup_pid >= 0);
    if (dup_pid == 0) {
        setenv("XDG_RUNTIME_DIR", rt_root, 1);
        setenv("WAYLAND_DISPLAY", "", 1);
        execl(bin, bin, "--mode", "resident", "--hidden", (char *)NULL);
        _exit(127);
    }
    int wstatus = 0;
    assert(waitpid(dup_pid, &wstatus, 0) == dup_pid);
    pthread_join(th, NULL);
    close(srv);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    assert(ms.accepted);
    assert(strstr(ms.received, "\"verb\":\"status\"") != NULL);
    assert(strstr(ms.received, "\"verb\":\"open\"") == NULL);

    unlink(ui_sock);
    rmdir(rt_fari);
    rmdir(rt_root);
}

static int run_fari_ui_capture_stderr(const char *bin, const char *rt_dir, const char *const argv[], char *err_out,
                                        size_t err_cap) {
    int pfd[2] = {-1, -1};
    assert(pipe(pfd) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDERR_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        close(pfd[1]);
        setenv("XDG_RUNTIME_DIR", rt_dir, 1);
        setenv("WAYLAND_DISPLAY", "", 1);
        setenv("FARI_DAEMON_ENABLED", "0", 1);
        char *exec_argv[16];
        size_t i = 0U;
        for (; argv[i] != NULL && i < 15U; ++i) {
            /* Safe: execv takes non-const char* by POSIX convention. */
            memcpy(&exec_argv[i], &argv[i], sizeof exec_argv[i]);
        }
        exec_argv[i] = NULL;
        execv(bin, exec_argv);
        _exit(127);
    }
    close(pfd[1]);
    size_t pos = 0U;
    while (pos + 1U < err_cap) {
        ssize_t r = read(pfd[0], err_out + pos, err_cap - 1U - pos);
        if (r <= 0) {
            break;
        }
        pos += (size_t)r;
    }
    err_out[pos] = '\0';
    close(pfd[0]);
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    assert(WIFEXITED(st));
    return WEXITSTATUS(st);
}

static size_t count_newlines(const char *s) {
    size_t n = 0U;
    for (const char *p = s; *p != '\0'; ++p) {
        if (*p == '\n') {
            n++;
        }
    }
    return n;
}

static void test_resident_socket_guard_overlong_and_dead_lock(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    /* 1. Over-long XDG_RUNTIME_DIR (> 108 bytes for $XDG_RUNTIME_DIR/fari/ui.sock). */
    char base[] = "/tmp/fari-s4-long-XXXXXX";
    assert(mkdtemp(base) != NULL);
    char d1[160];
    char d2[256];
    snprintf(d1, sizeof d1, "%s/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", base);
    snprintf(d2, sizeof d2, "%s/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", d1);
    assert(mkdir(d1, 0700) == 0);
    assert(mkdir(d2, 0700) == 0);
    assert(strlen(d2) + strlen("/fari/ui.sock") >= 108U);

    char err[512] = "";
    const char *argv_hidden[] = {bin, "--mode", "resident", "--hidden", NULL};
    int rc = run_fari_ui_capture_stderr(bin, d2, argv_hidden, err, sizeof err);
    assert(rc != 0);
    assert(err[0] != '\0' && count_newlines(err) == 1U);
    assert(strstr(err, "sun_path") != NULL || strstr(err, "socket") != NULL);

    err[0] = '\0';
    const char *argv_open[] = {bin, "--mode", "open", NULL};
    rc = run_fari_ui_capture_stderr(bin, d2, argv_open, err, sizeof err);
    assert(rc != 0);
    assert(err[0] != '\0' && count_newlines(err) == 1U);
    assert(strstr(err, "sun_path") != NULL || strstr(err, "socket") != NULL);

    char long_fari[280];
    snprintf(long_fari, sizeof long_fari, "%s/fari", d2);
    rmdir(long_fari);
    rmdir(d2);
    rmdir(d1);
    rmdir(base);

    /* 2. Exclusive lock held with no answering socket: --mode open and --mode resident --hidden must refuse. */
    char rt_root[] = "/tmp/fari-s4-lck-XXXXXX";
    assert(mkdtemp(rt_root) != NULL);
    char rt_fari[64];
    char ui_sock[96];
    char lock_file[112];
    snprintf(rt_fari, sizeof rt_fari, "%s/fari", rt_root);
    assert(mkdir(rt_fari, 0700) == 0);
    snprintf(ui_sock, sizeof ui_sock, "%s/ui.sock", rt_fari);
    snprintf(lock_file, sizeof lock_file, "%s.lock", ui_sock);

    int lfd = open(lock_file, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    assert(lfd >= 0);
    assert(flock(lfd, LOCK_EX | LOCK_NB) == 0);

    err[0] = '\0';
    rc = run_fari_ui_capture_stderr(bin, rt_root, argv_open, err, sizeof err);
    assert(rc != 0);
    assert(err[0] != '\0' && count_newlines(err) == 1U);
    assert(strstr(err, "lock") != NULL);
    assert(access(ui_sock, F_OK) != 0);

    err[0] = '\0';
    rc = run_fari_ui_capture_stderr(bin, rt_root, argv_hidden, err, sizeof err);
    assert(rc != 0);
    assert(err[0] != '\0' && count_newlines(err) == 1U);
    assert(strstr(err, "lock") != NULL);

    close(lfd);
    unlink(lock_file);
    rmdir(rt_fari);
    rmdir(rt_root);
}

/* The rim is a lens over the frame's own light: a line of light well inside the glass shows up mirrored in
 * the rim, the middle stays as drawn, and nothing leaves the outline. */
/* The compositor's glass carries the skin: its colours and the opacity the user set, and a rim that grows with
 * the interface. */
static void test_liquid_glass_follows_skin_and_scale(void) {
    fari_palette solid = {0};
    fari_palette faint = {0};
    fari_skin_resolve_palette(fari_skin_get(FARI_SKIN_LIQUID), true, 1.0f, 0U, &solid);
    fari_skin_resolve_palette(fari_skin_get(FARI_SKIN_LIQUID), true, 0.5f, 0U, &faint);
    ush_glass_material a = fari_liquid_glass(1.0f, &solid);
    ush_glass_material b = fari_liquid_glass(2.0f, &faint);
    float top = (float)(solid.card_top >> 24U) / 255.0f;
    float bottom = (float)(solid.card_bottom >> 24U) / 255.0f;
    assert(a.optics.tint[3] < fmaxf(top, bottom) && a.optics.tint[3] > fminf(top, bottom));
    assert(fabsf(b.optics.tint[3] - 0.5f * a.optics.tint[3]) < 0.01f);
    assert(fabsf(b.optics.frost - 2.0f * a.optics.frost) < 1e-4f && fabsf(b.clear_rim - 2.0f * a.clear_rim) < 1e-4f);
    assert(a.clear_rim > a.optics.rim_band && a.clear_tint < 0.5f);
}

static void test_liquid_rim_bends_the_light_inside(void) {
    enum { W = 200, H = 66, LINE_Y = 24 };
    char why[256] = "";
    umber_cpu *cpu = umber_cpu_open(NULL, 0, why, sizeof why);
    assert(cpu != NULL);
    assert(umber_cpu_set_backdrop(cpu, &(umber_cpu_backdrop){0}));
    static uint8_t plain[W * H * 4];
    static uint8_t rimmed[W * H * 4];
    umber_command cmds[3] = {
        {.kind = UMBER_FILL, .w = W, .h = H, .radii = {33.0f, 33.0f, 33.0f, 33.0f}, .colour = 0x80101010U},
        {.kind = UMBER_FILL, .x = 60.0f, .y = LINE_Y, .w = 80.0f, .h = 6.0f, .colour = 0xFFFFFFFFU},
        {.kind = UMBER_MATERIAL, .w = W, .h = H, .radii = {33.0f, 33.0f, 33.0f, 33.0f}},
    };
    umber_material mat = {0};
    umber_material_placement pl = {0};
    fari_liquid_rim(1.0f, 2U, 0U, &mat, &pl);
    umber_frame frame = {
        .commands = cmds,
        .count = 2U,
        .materials = &mat,
        .material_count = 1U,
        .placements = &pl,
        .placement_count = 1U,
    };
    assert(umber_cpu_draw(cpu, &frame, plain, W, H));
    frame.count = 3U;
    assert(umber_cpu_draw(cpu, &frame, rimmed, W, H));

    int before = 0;
    int after = 0;
    for (int y = 0; y < 9; ++y) {
        before += plain[(y * W + 100) * 4] > 90U ? 1 : 0;
        after += rimmed[(y * W + 100) * 4] > 90U ? 1 : 0;
    }
    assert(before == 0 && after >= 1);
    for (int y = 12; y < H - 12; ++y) {
        assert(memcmp(plain + (y * W + 60) * 4, rimmed + (y * W + 60) * 4, 80U * 4U) == 0);
    }
    assert(rimmed[3] == 0U && rimmed[(W * H - 1) * 4 + 3] == 0U);
    umber_cpu_close(cpu);
}

static void test_widgets_render_and_settle(void) {
    fari_signal sig = {0};
    float bands[3] = {0.6f, 0.4f, 0.2f};
    for (int i = 0; i < 30; ++i) {
        fari_signal_step(&sig, 0.7f, bands, true, (double)i / 60.0, 1.0f / 60.0f);
    }
    assert(sig.level > 0.2f && sig.level <= 1.0f);
    assert(fari_signal_moving(&sig));
    float silent[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 600; ++i) {
        fari_signal_step(&sig, 0.0f, silent, false, 1.0 + (double)i / 60.0, 1.0f / 60.0f);
    }
    assert(!fari_signal_moving(&sig));

    for (int i = 0; i < 30; ++i) {
        fari_signal_step(&sig, 0.8f, bands, true, 20.0 + (double)i / 60.0, 1.0f / 60.0f);
    }
    fari_widget_scratch scratch = {0};
    enum { WW = 73, WH = 50 };
    static uint8_t px[WW * WH * 4];
    for (int dark = 0; dark < 2; ++dark) {
        fari_widget_style st = {
            .accent = fari_rgba(0x0A84FFFFU),
            .text = dark ? fari_rgba(0xF5F5F7FFU) : fari_rgba(0x1D1D1FFFU),
            .muted = fari_rgba(0x8E8E93FFU),
            .alert = fari_rgba(0xFF453AFFU),
            .dark = dark != 0,
        };
        for (int k = FARI_WIDGET_VIBRANCY; k <= FARI_WIDGET_BLOCKS; ++k) {
            memset(px, 0, sizeof px);
            assert(fari_widget_render((fari_widget_kind)k, &st, &sig, 20.5, WW, WH, &scratch, px));
            size_t lit = 0U;
            for (size_t i = 0U; i < (size_t)WW * WH; ++i) {
                if (px[i * 4U + 3U] > 8U) {
                    ++lit;
                }
            }
            /* Something is drawn, and no widget paints a background over its whole rect. */
            assert(lit > 20U);
            assert(lit < (size_t)WW * WH * 9U / 10U);
            assert(px[3] < 8U);
        }
    }
    fari_widget_style none = {0};
    assert(!fari_widget_render(FARI_WIDGET_VIBRANCY, NULL, &sig, 0.0, WW, WH, &scratch, px));
    assert(!fari_widget_render(FARI_WIDGET_VU, &none, &sig, 0.0, 0, 0, &scratch, px));
    fari_widget_scratch_free(&scratch);
}

static void check_slot_fits(umber *g, const fari_skin *sk, float s, const char *slot_name, const char *text,
                            fari_font font, float avail_w, int *failures) {
    float px_size = roundf(font.size * s);
    if (px_size < 1.0f) {
        px_size = 1.0f;
    }
    uint32_t fam = (uint32_t)(FARI_FAMILY_BASE + (int)font.role);
    umber_extent ext = umber_measure(g, text, (uint32_t)strlen(text), px_size, (int)font.weight, fam, 0.0f, NULL, 0U);
    if (ext.width > avail_w) {
        fprintf(stderr, "TRUNCATION: skin=%s scale=%.2f slot=%s text=\"%s\" measured=%.2f > avail=%.2f\n", sk->id,
                (double)s, slot_name, text, (double)ext.width, (double)avail_w);
        *failures += 1;
    }
}

static void test_truncation_sweep_all_skins(void) {
    const float scales[3] = {1.0f, 1.2f, 1.25f};
    int failures = 0;
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        umber_face faces[FARI_SKIN_MAX_FACES];
        char paths[FARI_SKIN_MAX_FACES][256];
        int fcount = 0;
        for (int i = 0; i < FARI_SKIN_MAX_FACES; ++i) {
            if (sk->faces[i].file == NULL || sk->faces[i].file[0] == '\0') {
                break;
            }
            snprintf(paths[fcount], sizeof paths[fcount], "fonts/%s", sk->faces[i].file);
            if (access(paths[fcount], R_OK) != 0) {
                snprintf(paths[fcount], sizeof paths[fcount], "gui/fonts/%s", sk->faces[i].file);
            }
            assert(access(paths[fcount], R_OK) == 0);
            faces[fcount] = (umber_face){
                .path = paths[fcount],
                .index = 0L,
                .weight = (int)sk->faces[i].weight,
                .family = FARI_FAMILY_BASE + (int)sk->faces[i].role,
                .group = 0,
            };
            ++fcount;
        }
        char why[256] = "";
        umber *g = umber_open(NULL, faces, fcount, why, sizeof why);
        assert(g != NULL);
        umber_set_text_quarter(g, true);
        for (int k = 0; k < 3; ++k) {
            float s = scales[k];
            uint32_t pw = 0U, ph = 0U;
            fari_playback_size(sk, s, &pw, &ph);
            fari_playback_layout pl = fari_layout_playback(sk, s, (float)pw, (float)ph);
            check_slot_fits(g, sk, s, "pill.speed_dec", "\xE2\x88\x92", sk->type.pill_small, pl.btn_speed_dec.w,
                            &failures);
            check_slot_fits(g, sk, s, "pill.speed_mid", "2.25\xC3\x97", sk->type.pill_small, pl.btn_speed_mid.w,
                            &failures);
            check_slot_fits(g, sk, s, "pill.speed_inc", "+", sk->type.pill_small, pl.btn_speed_inc.w, &failures);
            check_slot_fits(g, sk, s, "pill.time", "12:34 / 12:34", sk->type.pill_time, pl.time_label.w, &failures);

            fari_nowplaying_layout np = fari_layout_nowplaying(sk, s, 470.0f * s, 300.0f * s, true);
            check_slot_fits(g, sk, s, "np.btn_new", sk->metrics.lowercase ? "new" : "New", sk->type.hbtn,
                            np.btn_new.w - 6.0f * s, &failures);
            check_slot_fits(g, sk, s, "np.speed_mid", "2.25\xC3\x97", sk->type.pill_small, np.btn_speed_mid.w,
                            &failures);
            check_slot_fits(g, sk, s, "np.time", "12:34 / 12:34", sk->type.pill_time, np.time_label.w, &failures);

            fari_compose_layout cl = fari_layout_compose(sk, s, 460.0f * s, 240.0f * s, true);
            if (sk->metrics.header != FARI_HEADER_SHEET) {
                bool prompt = (sk->metrics.header == FARI_HEADER_PROMPT);
                check_slot_fits(g, sk, s, "compose.title", prompt ? "fari ~ compose" : sk->title,
                                prompt ? sk->type.hbtn : sk->type.wordmark, cl.title.w, &failures);
                check_slot_fits(g, sk, s, "compose.btn_customize", prompt ? "settings" : "Settings", sk->type.hbtn,
                                cl.btn_customize.w - 6.0f * s, &failures);
                check_slot_fits(g, sk, s, "compose.btn_back_playback", prompt ? "player" : "Player", sk->type.hbtn,
                                cl.btn_back_playback.w - 6.0f * s, &failures);
            } else {
                check_slot_fits(g, sk, s, "compose.title", sk->title, sk->type.wordmark, cl.title.w, &failures);
            }
            /* The button keeps its place and width through a whole capture. */
            static const char *const steps[] = {"Region", "Selecting", "Reading", "Starting", "Finish"};
            for (size_t step = 0U; step < sizeof steps / sizeof steps[0]; ++step) {
                float icon = sk->metrics.icons ? 22.0f * s : 0.0f;
                check_slot_fits(g, sk, s, "compose.btn_region", steps[step], sk->type.button,
                                cl.btn_region.w - 10.0f * s - icon, &failures);
            }
            {
                fari_rect body = {0.0f, 0.0f, 400.0f * s, 300.0f * s};
                fari_capture_choice_layout ch = fari_layout_capture_choice(sk, s, body, NULL);
                check_slot_fits(g, sk, s, "output.then_text", "Put the text in the box", sk->type.button,
                                ch.segs[0].w - 8.0f * s, &failures);
                check_slot_fits(g, sk, s, "output.next_add", "Add to the text", sk->type.button,
                                ch.next_segs[0].w - 8.0f * s, &failures);
                check_slot_fits(g, sk, s, "output.next_replace", "Replace it", sk->type.button,
                                ch.next_segs[1].w - 8.0f * s, &failures);
                check_slot_fits(g, sk, s, "output.next_title", "Next capture", sk->type.row_name,
                                ch.next_title.w - 26.0f * s, &failures);
                check_slot_fits(g, sk, s, "output.reader_btn", "Change", sk->type.tag, ch.reader_btn.w - 8.0f * s,
                                &failures);
                check_slot_fits(g, sk, s, "output.reader_note", "Tesseract. PP-OCR small can be added, 39 MB",
                                sk->type.row_sub, ch.reader_note.w, &failures);
            }
            assert(cl.btn_speak.w > cl.btn_region.w * 1.4f);
            {
                const char *on = sk->metrics.lowercase ? "scroll" : "Scroll";
                fari_job_layout jo = fari_layout_job_offer(sk, s, 470.0f * s, 66.0f * s, FARI_JOB_LOADING, true);
                check_slot_fits(g, sk, s, "job.btn_scroll", on, sk->type.pill_small, jo.btn_scroll.w - 10.0f * s,
                                &failures);
                check_slot_fits(g, sk, s, "job.message", "Reading text...", sk->type.pill_label, jo.message_area.w,
                                &failures);
                fari_nowplaying_layout no =
                    fari_layout_nowplaying_offer(sk, s, 470.0f * s, 300.0f * s, true, NULL, true);
                check_slot_fits(g, sk, s, "np.btn_scroll", on, sk->type.hbtn, no.btn_scroll.w - 6.0f * s, &failures);
                float fw = 0.0f;
                float fh = 0.0f;
                fari_scroll_float_size(sk, s, &fw, &fh);
                check_slot_fits(g, sk, s, "scroll_float", on, sk->type.button, fw - 39.0f * s, &failures);
            }
            check_slot_fits(g, sk, s, "compose.btn_speak", sk->speak_label, sk->type.button_pri,
                            cl.btn_speak.w - 10.0f * s, &failures);
            {
                fari_text_action_metrics tm = fari_compose_text_action_metrics(&sk->metrics, s);
                float paste_avail =
                    cl.btn_text_paste.w - (tm.paste_pad_l + tm.paste_icon_sz + tm.icon_gap + tm.paste_pad_r);
                check_slot_fits(g, sk, s, "compose.btn_text_paste", sk->metrics.lowercase ? "paste" : "Paste",
                                sk->type.pill_small, paste_avail, &failures);
                check_slot_fits(g, sk, s, "compose.text_action_hint",
                                sk->metrics.lowercase ? "paste clipboard (shift: speak)"
                                                      : "Paste clipboard (Shift: speak)",
                                sk->type.kbd, cl.text_action_hint.w, &failures);
            }
            if (sk->metrics.toggle == FARI_SWITCH_IOS) {
                check_slot_fits(g, sk, s, "compose.prep_ios", "Prep", sk->type.chip_name,
                                cl.prep_toggle.w - (16.0f + 46.0f + 12.0f) * s, &failures);
            } else {
                float sw_w = (sk->metrics.toggle == FARI_SWITCH_BOX) ? 10.0f * s : 24.0f * s;
                float avail = cl.prep_toggle.w - 2.0f * sk->metrics.chip_pad_x * s - sw_w - 7.0f * s;
                check_slot_fits(g, sk, s, "compose.prep", sk->metrics.lowercase ? "prep" : "Prep", sk->type.chip_name,
                                avail, &failures);
                fari_font tiny = sk->type.chip_sub;
                tiny.size = 7.0f;
                check_slot_fits(g, sk, s, "compose.prep_tiny", "DeepSeek Flash", tiny, avail, &failures);
            }

            fari_size_bounds cub = fari_mode_bounds(FARI_MODE_SETTINGS, 1920U, 1080U);
            float cu_w = fminf((sk->metrics.select == FARI_SELECT_TALLY ? 484.0f : 460.0f) * s, (float)cub.max_w);
            float cu_h = fminf(420.0f * s, (float)cub.max_h);
            fari_customize_layout cu = fari_layout_customize(sk, s, cu_w, cu_h, true);
            static const char *const tab_cap[FARI_SETTINGS_TAB_COUNT] = {
                "Style", "Prep", "Speech", "Privacy", "Storage", "Output",
            };
            static const char *const tab_low[FARI_SETTINGS_TAB_COUNT] = {
                "style", "prep", "speech", "privacy", "storage", "output",
            };
            const char *const *tlabs = sk->metrics.lowercase ? tab_low : tab_cap;
            for (int at = 0; at < (int)FARI_SETTINGS_TAB_COUNT; ++at) {
                fari_settings_header_layout sh =
                    fari_layout_settings_header(sk, s, cu_w, cu_h, (fari_settings_tab)at, true, false);
                for (int ti = 0; ti < (int)FARI_SETTINGS_TAB_COUNT; ++ti) {
                    bool is_on = (ti == at);
                    bool sheet_hdr =
                        (sk->metrics.header == FARI_HEADER_SHEET || sk->metrics.player == FARI_PLAYER_GLASS);
                    fari_font tf = (!sheet_hdr && sk->metrics.header == FARI_HEADER_WORDMARK && is_on)
                                       ? sk->type.title
                                       : sk->type.hbtn;
                    float pad = (sk->metrics.header == FARI_HEADER_PROMPT && is_on) ? 8.0f * s
                                : ((sk->metrics.select == FARI_SELECT_TALLY && is_on) ? 12.0f * s : 0.0f);
                    check_slot_fits(g, sk, s, "settings.tab", tlabs[ti], tf, sh.tabs[ti].w - pad, &failures);
                }
            }
            if (sk->metrics.header != FARI_HEADER_SHEET) {
                bool prompt = (sk->metrics.header == FARI_HEADER_PROMPT);
                check_slot_fits(g, sk, s, "customize.title", prompt ? "fari ~ skin" : "Appearance", sk->type.title,
                                cu.title.w, &failures);
                check_slot_fits(g, sk, s, "customize.btn_back", prompt ? "back" : "Back", sk->type.hbtn,
                                cu.btn_back.w - 6.0f * s, &failures);
            } else {
                check_slot_fits(g, sk, s, "customize.title", "Appearance", sk->type.title, cu.title.w, &failures);
            }
            for (int i = 0; i < (int)FARI_SKIN_COUNT; ++i) {
                check_slot_fits(g, sk, s, "customize.skin_tile", fari_skin_get((fari_skin_id)i)->short_name,
                                sk->type.tag, cu.skins[i].w - 4.0f * s, &failures);
            }
            for (int i = 0; i < (int)FARI_THEME_MODE_COUNT; ++i) {
                check_slot_fits(g, sk, s, "customize.theme_mode", player_theme_mode_label((fari_theme_mode)i),
                                sk->type.chip_name, cu.theme_modes[i].w - 10.0f * s, &failures);
            }
            check_slot_fits(g, sk, s, "customize.slider_label", "Opacity", sk->type.label, 68.0f * s, &failures);
            check_slot_fits(g, sk, s, "customize.slider_val", "1.20\xC3\x97", sk->type.label, 44.0f * s, &failures);
            check_slot_fits(g, sk, s, "customize.reset",
                            sk->metrics.lowercase ? "reset to defaults" : "Reset to defaults", sk->type.button,
                            cu.btn_reset_defaults.w - 10.0f * s, &failures);

            /* Settings Speech Expression, Cast drill-in, and Voice picker truncation checks. */
            const char *cast_sweep_json =
                "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
                "\"settings\":{\"speech.expression\":{\"value\":\"directed\",\"origin\":\"settings\",\"config_value\":\"clean\"}},"
                "\"cast\":{"
                "\"families\":["
                "{\"id\":\"kokoro\",\"label\":\"Kokoro\",\"active\":true,\"voices\":[{\"id\":\"af_heart\",\"label\":\"Heart\",\"description\":\"warm\"}]},"
                "{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,\"voices\":["
                "{\"id\":\"Aoede\",\"label\":\"Aoede\",\"description\":\"breezy\"},"
                "{\"id\":\"Callirrhoe\",\"label\":\"Callirrhoe\",\"description\":\"easy-going\"},"
                "{\"id\":\"Kore\",\"label\":\"Kore\",\"description\":\"firm\"}"
                "]},"
                "{\"id\":\"elevenlabs\",\"label\":\"ElevenLabs\",\"active\":true,\"voices\":[{\"id\":\"rachel\",\"label\":\"Rachel\",\"description\":\"calm\"}]}"
                "],"
                "\"pins\":{\"Pneuma\":{\"gemini\":\"Aoede\"},\"Host\":{\"gemini\":\"Puck\"}},"
                "\"last_reading\":{\"run_id\":\"r1\",\"speakers\":["
                "{\"name\":\"Narrator\",\"is_narrator\":true,\"voices\":{\"gemini\":\"Kore\"},\"pinned_families\":[]},"
                "{\"name\":\"Pneuma\",\"is_narrator\":false,\"voices\":{\"gemini\":\"Aoede\"},\"pinned_families\":[\"gemini\"]}"
                "]},"
                "\"summary\":{\"kokoro\":\"Narrator Heart, others chosen per reading\"},"
                "\"expression_hints\":{\"directed\":\"Each speaker gets a voice.\"}"
                "},"
                "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";
            fari_route_catalog *cast_cat = calloc(1U, sizeof *cast_cat);
            assert(cast_cat != NULL);
            assert(fari_catalog_parse_json(cast_sweep_json, cast_cat));

            fari_settings_header_layout sp_hdr =
                fari_layout_settings_header(sk, s, cu_w, cu_h, FARI_SETTINGS_TAB_SPEECH, true, false);
            fari_settings_speech_layout sp_lay = fari_layout_settings_speech(sk, s, sp_hdr.body, cast_cat);
            static const char *const expr_cap[3] = {"Clean", "Voices", "Directed"};
            static const char *const expr_low[3] = {"clean", "voices", "directed"};
            const char *const *elabs = sk->metrics.lowercase ? expr_low : expr_cap;
            for (int ei = 0; ei < 3; ++ei) {
                check_slot_fits(g, sk, s, "speech.expr_seg", elabs[ei], sk->type.button,
                                sp_lay.expr_segs[ei].w - 8.0f * s, &failures);
            }

            /* Storage tab truncation checks: Keep segmented control, armed Clear button, and day stepper. */
            fari_settings_header_layout st_hdr =
                fari_layout_settings_header(sk, s, cu_w, cu_h, FARI_SETTINGS_TAB_STORAGE, true, false);
            fari_settings_storage_layout st_lay =
                fari_layout_settings_storage(sk, s, st_hdr.body, cast_cat, FARI_CLEAR_AUDIO);
            static const char *const keep_cap[3] = {"Keep nothing", "Keep text", "Keep everything"};
            static const char *const keep_low[3] = {"keep nothing", "keep text", "keep everything"};
            const char *const *klabs = sk->metrics.lowercase ? keep_low : keep_cap;
            for (int ki = 0; ki < 3; ++ki) {
                check_slot_fits(g, sk, s, "storage.keep_seg", klabs[ki], sk->type.button,
                                st_lay.keep_segs[ki].w - 6.0f * s, &failures);
            }
            check_slot_fits(g, sk, s, "storage.clear_armed",
                            sk->metrics.lowercase ? "clear 162 MB?" : "Clear 162 MB?", sk->type.tag,
                            st_lay.btn_clear_audio.w - 6.0f * s, &failures);
            check_slot_fits(g, sk, s, "storage.prune_val", "365 days", sk->type.chip_name,
                            st_lay.prune_val.w - 4.0f * s, &failures);
            check_slot_fits(g, sk, s, "speech.cast_row", sk->metrics.lowercase ? "cast" : "Cast", sk->type.row_name,
                            sp_lay.cast_row.w - 40.0f * s, &failures);

            fari_settings_header_layout cast_hdr =
                fari_layout_settings_header(sk, s, cu_w, cu_h, FARI_SETTINGS_TAB_SPEECH, true, true);
            bool prompt_hdr = (sk->metrics.header == FARI_HEADER_PROMPT);
            check_slot_fits(g, sk, s, "cast.title",
                            prompt_hdr ? "fari ~ speech / cast" : (sk->metrics.lowercase ? "cast" : "Cast"),
                            prompt_hdr ? sk->type.hbtn : sk->type.title, cast_hdr.title.w, &failures);
            if (cast_hdr.subtitle.w > 0.0f) {
                check_slot_fits(g, sk, s, "cast.subtitle", "Voices for speakers", sk->type.row_sub,
                                cast_hdr.subtitle.w, &failures);
            }
            fari_settings_cast_layout cast_lay = fari_layout_settings_cast(sk, s, cast_hdr.body, cast_cat, 1);
            assert(cast_lay.active_family_count == 3U);
            static const char *const fam_names[3] = {"Kokoro", "Gemini", "ElevenLabs"};
            for (size_t fi = 0U; fi < cast_lay.active_family_count; ++fi) {
                check_slot_fits(g, sk, s, "cast.family_seg", fam_names[fi], sk->type.button,
                                cast_lay.fam_segs[fi].w - 8.0f * s, &failures);
            }
            check_slot_fits(g, sk, s, "cast.speaker_name", "Narrator", sk->type.row_name,
                            cast_lay.last_rows[0].w - 140.0f * s, &failures);

            fari_settings_voice_layout vox_lay =
                fari_layout_settings_voice(sk, s, cast_hdr.body, cast_cat, 1, "Pneuma");
            check_slot_fits(g, sk, s, "voice.title",
                            prompt_hdr ? "fari ~ speech / cast / Pneuma" : "Pneuma",
                            prompt_hdr ? sk->type.hbtn : sk->type.title, cast_hdr.title.w, &failures);
            check_slot_fits(g, sk, s, "voice.auto", "auto", sk->type.row_name, vox_lay.list.w - 140.0f * s, &failures);
            check_slot_fits(g, sk, s, "voice.preview", sk->metrics.lowercase ? "preview" : "Preview", sk->type.tag,
                            vox_lay.preview_w - 16.0f * s, &failures);
            if (vox_lay.kbd_hint.w > 0.0f) {
                check_slot_fits(g, sk, s, "voice.kbd_hint", "enter pin   space preview   u unpin   esc back",
                                sk->type.kbd, vox_lay.kbd_hint.w, &failures);
            }
            fari_catalog_deinit(cast_cat);
    free(cast_cat);

            fari_job_layout jl_load = fari_layout_job_status(sk, s, (float)pw, (float)ph, false);
            check_slot_fits(g, sk, s, "job.load.back", sk->metrics.lowercase ? "back" : "Back", sk->type.pill_small,
                            jl_load.btn_back.w - 10.0f * s, &failures);
            fari_job_layout jl_cap = fari_layout_job_status_for(sk, s, (float)pw, (float)ph, FARI_JOB_CAPTURING);
            check_slot_fits(g, sk, s, "job.cap.finish", sk->metrics.lowercase ? "finish" : "Finish", sk->type.pill_small,
                            jl_cap.btn_back.w - 10.0f * s, &failures);
            uint32_t err_h = fari_job_error_height(sk, s, 3);
            fari_job_layout jl_err =
                fari_layout_job_status_ex(sk, s, fminf(460.0f * s, 560.0f), (float)err_h, FARI_JOB_REFUSED,
                                          "PolicyError");
            check_slot_fits(g, sk, s, "job.err.retry", sk->metrics.lowercase ? "retry" : "Retry", sk->type.pill_small,
                            jl_err.btn_retry.w - 10.0f * s, &failures);
            check_slot_fits(g, sk, s, "job.err.back", sk->metrics.lowercase ? "back" : "Back", sk->type.pill_small,
                            jl_err.btn_back.w - 10.0f * s, &failures);
            check_slot_fits(g, sk, s, "job.err.privacy", sk->metrics.lowercase ? "privacy" : "Privacy",
                            sk->type.pill_small, jl_err.btn_privacy.w - 10.0f * s, &failures);
            /* Compact inline key detail controls & Privacy ZDR subtitle fit on all skins and scales. */
            fari_key_record gem_key = {.provider = "gemini", .configured = true, .tier_applicable = true};
            fari_settings_header_layout kh =
                fari_layout_settings_header(sk, s, cu_w, cu_h, FARI_SETTINGS_TAB_PRIVACY, true, true);
            fari_settings_key_layout kl = fari_layout_settings_key(sk, s, kh.body, &gem_key, true, 3U);
            check_slot_fits(g, sk, s, "key.tier.label", sk->metrics.lowercase ? "tier" : "Tier", sk->type.group,
                            kl.tier_group.w, &failures);
            check_slot_fits(g, sk, s, "key.tier.free", sk->metrics.lowercase ? "free" : "Free", sk->type.button,
                            kl.tier_segs[0].w - 6.0f * s, &failures);
            check_slot_fits(g, sk, s, "key.tier.paid", sk->metrics.lowercase ? "paid" : "Paid", sk->type.button,
                            kl.tier_segs[1].w - 6.0f * s, &failures);
            check_slot_fits(g, sk, s, "key.store.label", sk->metrics.lowercase ? "secret store" : "Secret store",
                            sk->type.group, kl.store_group.w, &failures);
            check_slot_fits(g, sk, s, "key.store.pass", "pass", sk->type.button,
                            kl.store_tabs[0].w - 6.0f * s, &failures);
            check_slot_fits(g, sk, s, "key.store.bitwarden", sk->metrics.lowercase ? "bitwarden" : "Bitwarden",
                            sk->type.button, kl.store_tabs[1].w - 6.0f * s, &failures);
            fari_settings_header_layout ph_lay =
                fari_layout_settings_header(sk, s, cu_w, cu_h, FARI_SETTINGS_TAB_PRIVACY, true, false);
            fari_settings_privacy_layout pv = fari_layout_settings_privacy(sk, s, ph_lay.body, NULL);
            float zdr_avail = pv.zdr_row.w - ((sk->metrics.toggle == FARI_SWITCH_IOS)
                                                  ? (12.0f + 46.0f + 8.0f + 12.0f) * s
                                                  : (4.0f + 24.0f + 10.0f + 4.0f) * s);
            check_slot_fits(g, sk, s, "privacy.zdr_sub",
                            sk->metrics.lowercase ? "blocks direct google, openai, and elevenlabs"
                                                  : "Blocks direct Google, OpenAI, and ElevenLabs",
                            sk->type.group_note, zdr_avail, &failures);
            /* Loading widget sits at the exact playback pill widget rect. */
            assert(fabsf(jl_load.status_bar.x - pl.widget.x) < 0.01f);
            assert(fabsf(jl_load.status_bar.y - pl.widget.y) < 0.01f);
            assert(fabsf(jl_load.status_bar.w - pl.widget.w) < 0.01f);
            assert(fabsf(jl_load.status_bar.h - pl.widget.h) < 0.01f);
        }
        umber_close(g);
    }
    assert(failures == 0);
}

static void test_highlight_envelope_alignment(void) {
    const char *passage = "First sentence here. Second sentence is a bit longer! Third sentence ends.";
    size_t len = strlen(passage);
    fari_sentence_timing out[16];
    bool used_gaps = false;

    /* 1. Clear inter-sentence pauses + minor intra-sentence dip + 1.0s trailing silence.
     * 20 ms bins, 250 bins = 5.0 s:
     *   [0..50)    voiced (1.0 s)  -- sentence 0 (with tiny 4-bin comma dip at [20..24))
     *   [50..70)   silent (0.4 s)  -- pause 0 midpoint = 60 -> 1.20 s
     *   [70..135)  voiced (1.3 s)  -- sentence 1
     *   [135..155) silent (0.4 s)  -- pause 1 midpoint = 145 -> 2.90 s
     *   [155..200) voiced (0.9 s)  -- sentence 2
     *   [200..250) silent (1.0 s)  -- trailing silence (must NOT drag boundaries late) */
    float env[250];
    for (size_t i = 0U; i < 250U; ++i) {
        env[i] = 0.001f;
    }
    for (size_t i = 0U; i < 50U; ++i) {
        env[i] = (i >= 20U && i < 24U) ? 0.002f : 0.6f;
    }
    for (size_t i = 70U; i < 135U; ++i) {
        env[i] = 0.65f;
    }
    for (size_t i = 155U; i < 200U; ++i) {
        env[i] = 0.55f;
    }
    size_t n = fari_align_passage_sentences(passage, len, 10.0, 5.0, env, 250U, 0.02, out, 16U, &used_gaps);
    assert(n == 3U);
    assert(used_gaps);
    assert(fabs(out[0].start_s - 10.0) < 1e-6);
    assert(fabs(out[0].end_s - 11.20) < 0.03);
    assert(fabs(out[1].start_s - 11.20) < 0.03);
    assert(fabs(out[1].end_s - 12.90) < 0.03);
    assert(fabs(out[2].start_s - 12.90) < 0.03);
    assert(fabs(out[2].end_s - 15.0) < 1e-6);
    assert(fari_sentence_index_at(out, n, 10.5) == 0U);
    assert(fari_sentence_index_at(out, n, 11.5) == 1U);
    assert(fari_sentence_index_at(out, n, 13.1) == 2U);

    /* 2. Continuous audio with ZERO pauses + 1.5 s trailing silence -> voiced-time proportion fallback
     * excludes trailing silence so boundary 1 lands well before the trailing silence starts. */
    float flat[200]; /* 4.0 s total: [0..125) voiced (2.5 s), [125..200) trailing silence (1.5 s) */
    for (size_t i = 0U; i < 200U; ++i) {
        flat[i] = (i < 125U) ? 0.5f : 0.0f;
    }
    n = fari_align_passage_sentences(passage, len, 0.0, 4.0, flat, 200U, 0.02, out, 16U, &used_gaps);
    assert(n == 3U);
    assert(!used_gaps);
    /* Linear over 4.0 s would put boundary 1 at ~2.9s; voiced-time over 2.5 s puts it at ~1.8s. */
    assert(out[1].end_s < 2.2);
    assert(out[0].end_s > 0.4 && out[0].end_s < 1.0);

    /* 3. Ambiguous uniform pauses (5 equal 200 ms pauses for 3 sentences) -> falls back to voiced-time. */
    float ambig[200];
    for (size_t i = 0U; i < 200U; ++i) {
        ambig[i] = 0.5f;
    }
    const size_t starts[5] = {25U, 55U, 85U, 115U, 145U};
    for (size_t g = 0U; g < 5U; ++g) {
        for (size_t i = starts[g]; i < starts[g] + 10U; ++i) {
            ambig[i] = 0.0f;
        }
    }
    n = fari_align_passage_sentences(passage, len, 0.0, 4.0, ambig, 200U, 0.02, out, 16U, &used_gaps);
    assert(n == 3U);
    assert(!used_gaps);
    assert(out[0].end_s < out[1].end_s && out[1].end_s < out[2].end_s);
}

static void test_sentence_stepper_and_scroll_snapping(void) {
    /* Multi-chunk layout with sentences longer than 2s and an empty middle chunk. */
    const fari_sentence_timing c0[2] = {
        {.off = 0U, .len = 20U, .start_s = 0.0, .end_s = 5.0},
        {.off = 21U, .len = 22U, .start_s = 5.0, .end_s = 11.0},
    };
    const fari_sentence_timing c2[2] = {
        {.off = 44U, .len = 18U, .start_s = 11.0, .end_s = 16.0},
        {.off = 63U, .len = 25U, .start_s = 16.0, .end_s = 22.0},
    };
    const fari_sentence_chunk_view chunks[3] = {
        {.sentences = c0, .count = 2U, .start_s = 0.0},
        {.sentences = NULL, .count = 0U, .start_s = 11.0},
        {.sentences = c2, .count = 2U, .start_s = 11.0},
    };

    /* No-sentence fallback returns found = false. */
    fari_highlight_step_result r =
        fari_step_sentence_target(NULL, 0U, false, 0U, 0U, 1.0, 1, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(!r.found);
    r = fari_step_sentence_target(&chunks[1], 1U, false, 0U, 0U, 1.0, 1, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(!r.found);

    /* One wheel step moves one whole 5s/6s sentence and crosses empty chunk boundaries cleanly. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 0.2, 1, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 1U && fabs(r.target_s - 5.0) < 1e-6);
    r = fari_step_sentence_target(chunks, 3U, true, r.chunk_idx, r.sentence_idx, r.target_s, 1, true,
                                  FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 2U && r.sentence_idx == 0U && fabs(r.target_s - 11.0) < 1e-6);
    r = fari_step_sentence_target(chunks, 3U, true, r.chunk_idx, r.sentence_idx, r.target_s, -1, false,
                                  FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 1U && fabs(r.target_s - 5.0) < 1e-6);

    /* Backward from noticeably inside a sentence (> 0.35s) snaps to that sentence's start on first notch only. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 6.2, -1, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 1U && fabs(r.target_s - 5.0) < 1e-6);
    /* Second backward notch from anchored sentence start steps straight to previous sentence. */
    r = fari_step_sentence_target(chunks, 3U, true, r.chunk_idx, r.sentence_idx, r.target_s, -1, true,
                                  FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 0U && fabs(r.target_s - 0.0) < 1e-6);

    /* Backward from near sentence start (<= 0.35s) steps straight to previous sentence. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 5.2, -1, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 0U && fabs(r.target_s - 0.0) < 1e-6);
    /* Rapid burst backward from mid-sentence is never trapped on the current sentence. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 13.5, -1, true, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 1U && fabs(r.target_s - 5.0) < 1e-6);
    /* Multi-step backward notch from mid-sentence snaps once then steps back two more sentences. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 18.0, -3, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 1U && fabs(r.target_s - 5.0) < 1e-6);

    /* Clamps to last seekable sentence when trailing chunks are not yet buffered. */
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 5.0, 5, false, FARI_WHEEL_BACK_SNAP_S, 14.0);
    assert(r.found && r.chunk_idx == 2U && r.sentence_idx == 0U && fabs(r.target_s - 11.0) < 1e-6);
    r = fari_step_sentence_target(chunks, 3U, false, 0U, 0U, 0.0, -3, false, FARI_WHEEL_BACK_SNAP_S, 22.0);
    assert(r.found && r.chunk_idx == 0U && r.sentence_idx == 0U && fabs(r.target_s - 0.0) < 1e-6);

    /* Device-pixel snapping locks inter-line pitch and highlight mark offsets across fractional scroll frames. */
    const float scales[4] = {1.0f, 1.25f, 1.5f, 2.0f};
    const float raw_lh = 15.0f * 1.12f * 1.55f;
    for (size_t si = 0U; si < 4U; ++si) {
        float sy = scales[si];
        int want_pitch = -1;
        int want_mark_off = -1;
        int want_mark_h = -1;
        for (int f = 0; f < 40; ++f) {
            float scroll = (float)f * 0.73f;
            fari_spoken_scroll_metrics sm = fari_spoken_scroll_metrics_for(84.3f, 16.0f, raw_lh * sy, scroll, sy);
            int prev_y = -1;
            for (size_t li = 0U; li < 6U; ++li) {
                float y = fari_spoken_line_y(&sm, li, 16.0f, sy);
                int py = (int)lroundf((y + 16.0f) * sy);
                int my0 = (int)lroundf((y + sm.mark_off_y + 16.0f) * sy);
                int my1 = (int)lroundf((y + sm.mark_off_y + sm.mark_h + 16.0f) * sy);
                if (prev_y >= 0) {
                    int pitch = py - prev_y;
                    if (want_pitch < 0) {
                        want_pitch = pitch;
                    }
                    assert(pitch == want_pitch);
                }
                if (want_mark_off < 0) {
                    want_mark_off = my0 - py;
                    want_mark_h = my1 - my0;
                }
                assert(my0 - py == want_mark_off);
                assert(my1 - my0 == want_mark_h);
                prev_y = py;
            }
        }
    }
}

static uint64_t fnv1a_64_bytes(const uint8_t *buf, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0U; i < n; ++i) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void test_glass_light_band(void) {
    enum { WW = 58, WH = 40 };
    static uint8_t px_a[WW * WH * 4];
    static uint8_t px_b[WW * WH * 4];
    fari_widget_scratch scratch = {0};
    fari_widget_style st = {
        .accent = fari_rgba(0x0A84FFFFU),
        .text = fari_rgba(0xFFFFFFFFU),
        .muted = fari_rgba(0x8E8E93FFU),
        .alert = fari_rgba(0xFF453AFFU),
        .dark = true,
    };
    fari_signal sig_idle = {0};
    fari_signal sig_peak = {.level = 1.0f, .bands = {1.0f, 1.0f, 1.0f}};
    fari_signal sig_sib = {.level = 0.9f, .bands = {0.1f, 0.2f, 0.95f}};

    /* The band follows the drive only: no wave travels along it as time passes. */
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st, &sig_peak, 0.1, WW, WH, &scratch, px_a));
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st, &sig_peak, 4.7, WW, WH, &scratch, px_b));
    assert(memcmp(px_a, px_b, sizeof px_a) == 0);

    /* The dark rendering is pinned at fixed drives. */
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st, &sig_idle, 0.0, WW, WH, &scratch, px_a));
    assert(fnv1a_64_bytes(px_a, sizeof px_a) == 0x17b07ba96923a02dULL);
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st, &sig_peak, 0.0, WW, WH, &scratch, px_a));
    assert(fnv1a_64_bytes(px_a, sizeof px_a) == 0x0fa88a49acebdd45ULL);
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st, &sig_sib, 0.0, WW, WH, &scratch, px_a));
    assert(fnv1a_64_bytes(px_a, sizeof px_a) == 0x8bfadbc764ccea34ULL);

    fari_widget_style st_light = st;
    st_light.dark = false;
    /* Glass light (vibrancy): bright high-exposure coral-red top, electric indigo-violet bottom,
     * luminous orchid idle seam, and unclipped border rows. */
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st_light, &sig_peak, 0.0, WW, WH, &scratch, px_b));
    bool g_coral = false, g_indigo = false;
    for (int y = 0; y < WH; ++y) {
        const uint8_t *p = px_b + ((size_t)y * WW + (size_t)(WW / 2)) * 4U;
        uint8_t r = p[0], g = p[1], b = p[2], a = p[3];
        if (a < 128U) {
            continue;
        }
        uint8_t mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
        assert(mx >= 245U);
        if (y < WH / 2 && r >= 250U && g < 110U && b < 80U) g_coral = true;
        if (y >= WH / 2 && b >= 250U && r > 70U && r < 170U && g < 110U) g_indigo = true;
    }
    assert(g_coral && g_indigo);
    for (int x = 0; x < WW; ++x) {
        assert(px_b[(size_t)x * 4U + 3U] < 96U);
        assert(px_b[((size_t)(WH - 1) * WW + (size_t)x) * 4U + 3U] < 96U);
    }
    assert(fari_widget_render(FARI_WIDGET_VIBRANCY, &st_light, &sig_idle, 0.0, WW, WH, &scratch, px_a));
    const uint8_t *g_mid = px_a + ((size_t)(WH / 2) * WW + (size_t)(WW / 2)) * 4U;
    assert(g_mid[0] >= 250U && g_mid[2] >= 220U && g_mid[1] < 180U && g_mid[3] >= 220U);
    fari_widget_scratch_free(&scratch);
}

typedef struct light_shot {
    fari_pixel_box box;
    uint8_t *pixels;
} light_shot;

static light_shot shoot_light(const fari_light *light) {
    fari_pixel_box box = fari_light_paint_box(light);
    light_shot shot = {.box = box, .pixels = calloc((size_t)box.width * (size_t)box.height, 4U)};
    assert(shot.pixels != NULL);
    fari_light_paint(light, shot.pixels);
    return shot;
}

/* Straight RGBA at a body position; the shot must cover it. */
static const uint8_t *light_at(const light_shot *shot, int x, int y) {
    x -= shot->box.x;
    y -= shot->box.y;
    assert(x >= 0 && y >= 0 && x < shot->box.width && y < shot->box.height);
    return shot->pixels + ((size_t)y * (size_t)shot->box.width + (size_t)x) * 4U;
}

static int bright_rows(const light_shot *shot, int x, int y0, int y1) {
    int rows = 0;
    for (int y = y0; y < y1; ++y) {
        rows += light_at(shot, x, y)[3] > 110U ? 1 : 0;
    }
    return rows;
}

static void drive_light(fari_signal *sig, float level, bool active, int frames) {
    float bands[FARI_SIGNAL_BANDS] = {0.8f * level, 0.6f * level, 0.5f * level};
    for (int i = 0; i < frames; ++i) {
        fari_signal_step(sig, level, bands, active, 0.0, 1.0f / 60.0f);
    }
}

static void test_liquid_light_in_its_glass(void) {
    enum { PILL_W = 470, PILL_H = 66, SEAM_X = 40, SEAM_Y = 33 };
    fari_glass_body body = {
        .width = (float)PILL_W,
        .height = (float)PILL_H,
        .radius = 33.0f,
        .seam_x = (float)SEAM_X,
        .seam_y = (float)SEAM_Y,
        .seam_half = 34.0f,
        .density = 1.0f,
        .dark = true,
    };
    fari_light light = {0};
    fari_signal idle = {0};
    drive_light(&idle, 0.9f, true, 30);
    drive_light(&idle, 0.0f, true, 240);
    fari_signal loud = idle;
    drive_light(&loud, 0.9f, true, 30);

    for (int pale = 0; pale < 2; ++pale) {
        body.dark = pale == 0;
        assert(fari_light_solve(&light, &body, &idle));
        light_shot rest = shoot_light(&light);
        assert(fari_light_solve(&light, &body, &loud));
        light_shot peak = shoot_light(&light);

        /* A thin line at rest that opens under speech while its ends stay put. */
        int thin = 0;
        int open = 0;
        for (int x = SEAM_X - 12; x <= SEAM_X + 12; ++x) {
            thin = bright_rows(&rest, x, 14, 52) > thin ? bright_rows(&rest, x, 14, 52) : thin;
            open = bright_rows(&peak, x, 14, 52) > open ? bright_rows(&peak, x, 14, 52) : open;
        }
        assert(thin >= 1 && thin <= 4);
        assert(open >= 3 * thin && open <= 34);
        assert(bright_rows(&peak, SEAM_X + 36, 14, 52) == 0);

        /* White inside, warm and cool colour at its edges. */
        int white = 0;
        int warm = 0;
        int cool = 0;
        for (int y = 14; y < 52; ++y) {
            for (int x = SEAM_X - 30; x <= SEAM_X + 30; ++x) {
                const uint8_t *p = light_at(&peak, x, y);
                if (p[3] < 110U) {
                    continue;
                }
                white += (p[0] > 225U && p[1] > 225U && p[2] > 225U) ? 1 : 0;
                warm += ((int)p[0] - (int)p[2] > 60) ? 1 : 0;
                cool += ((int)p[2] - (int)p[0] > 60) ? 1 : 0;
            }
        }
        assert(white > 40 && warm > 20 && cool > 20);

        /* Nothing leaks outside the outline, and the painted region ends without an edge. */
        assert(light_at(&peak, 0, 0)[3] == 0U && light_at(&peak, 3, 63)[3] == 0U);
        int right = peak.box.x + peak.box.width - 1;
        for (int y = 0; y < PILL_H; ++y) {
            assert(light_at(&peak, right, y)[3] <= 2U);
        }
        free(rest.pixels);
        free(peak.pixels);
    }

    /* Once playback stops the braid comes to rest, so the overlay can stop redrawing. */
    drive_light(&loud, 0.0f, false, 600);
    assert(!fari_signal_moving(&loud));
    float phase = loud.light_phase;
    drive_light(&loud, 0.0f, false, 60);
    assert(phase == loud.light_phase);

    body.width = 2.0f;
    assert(!fari_light_solve(&light, &body, &idle));
    fari_light_deinit(&light);
    assert(light.pixels == NULL);
}

static void test_cross_monitor_drag_transfer(void) {
    /* Side-by-side layout matching DP-2 (2048x1152 at 0,0) left of DP-1 (2560x1440 at 2048,0). */
    const fari_output_rect outs[2] = {
        {.name = "DP-2", .x = 0, .y = 0, .w = 2048U, .h = 1152U},
        {.name = "DP-1", .x = 2048, .y = 0, .w = 2560U, .h = 1440U},
    };
    fari_geom pill = {.margin_left = 12, .margin_top = 400, .width = 470U, .height = 66U};

    /* 1. Dragging well inside DP-1 does not switch outputs. */
    fari_drag_transfer t0 =
        fari_drag_check_output_transfer(outs, 2U, 1U, FARI_MODE_PLAYBACK, pill, 50, 0, 100.0, 30.0);
    assert(!t0.switched);

    /* 2. Pushing past DP-1's left edge with pointer entering DP-2 transfers seamlessly to DP-2's right edge. */
    fari_drag_transfer t1 =
        fari_drag_check_output_transfer(outs, 2U, 1U, FARI_MODE_PLAYBACK, pill, -30, 0, -20.0, 30.0);
    assert(t1.switched && t1.target_index == 0U);
    assert(t1.new_geom.margin_left == (int32_t)(2048U - 470U) - FARI_VIEWPORT_MARGIN);
    assert(t1.new_geom.margin_top == 400);

    /* 3. Pushing past DP-1's right edge (no monitor there) stays on DP-1. */
    fari_geom right_pill = {.margin_left = 2078, .margin_top = 400, .width = 470U, .height = 66U};
    fari_drag_transfer t2 =
        fari_drag_check_output_transfer(outs, 2U, 1U, FARI_MODE_PLAYBACK, right_pill, 100, 0, 520.0, 30.0);
    assert(!t2.switched);

    /* 4. Dragging from DP-2 right edge across onto DP-1 lands near DP-1's left edge and preserves y. */
    fari_geom dp2_right = {.margin_left = 1566, .margin_top = 1000, .width = 470U, .height = 66U};
    fari_drag_transfer t3 =
        fari_drag_check_output_transfer(outs, 2U, 0U, FARI_MODE_PLAYBACK, dp2_right, 80, 0, 500.0, 30.0);
    assert(t3.switched && t3.target_index == 1U);
    assert(t3.new_geom.margin_left == FARI_VIEWPORT_MARGIN);
    assert(t3.new_geom.margin_top == 1000);

    /* 5. Crossing from tall DP-1 (y=1350) onto shorter DP-2 (h=1152) clamps y safely inside DP-2. */
    fari_geom low_pill = {.margin_left = 12, .margin_top = 1350, .width = 470U, .height = 66U};
    /* Pointer at card_x=-30 -> gx = 2048+12-30 = 2030 (in DP-2 x), gy = 1380 (below DP-2 h=1152), so test card center or gy inside DP-2. */
    fari_geom mid_low = {.margin_left = 12, .margin_top = 1120, .width = 470U, .height = 66U};
    fari_drag_transfer t4 =
        fari_drag_check_output_transfer(outs, 2U, 1U, FARI_MODE_PLAYBACK, mid_low, -40, 0, -25.0, 20.0);
    assert(t4.switched && t4.target_index == 0U);
    assert((uint32_t)t4.new_geom.margin_top + t4.new_geom.height <= 1152U - FARI_VIEWPORT_MARGIN);
    (void)low_pill;

    /* 6. Vertical stacking (top monitor above bottom monitor) transfers across horizontal seam. */
    const fari_output_rect vert[2] = {
        {.name = "TOP", .x = 0, .y = 0, .w = 1920U, .h = 1080U},
        {.name = "BOT", .x = 0, .y = 1080, .w = 1920U, .h = 1080U},
    };
    fari_geom bot_top = {.margin_left = 700, .margin_top = 12, .width = 470U, .height = 66U};
    fari_drag_transfer t5 =
        fari_drag_check_output_transfer(vert, 2U, 1U, FARI_MODE_PLAYBACK, bot_top, 0, -40, 200.0, -25.0);
    assert(t5.switched && t5.target_index == 0U);
    assert(t5.new_geom.margin_left == 700);
    assert(t5.new_geom.margin_top == (int32_t)(1080U - 66U) - FARI_VIEWPORT_MARGIN);

    /* 7. Release hand-off after dragging far into DP-2 preserves the grab offset at the pointer. */
    /* Pill clamped at DP-1 left edge (margin_left=12), grabbed at card_x=100, pointer dragged 900 px left
     * to ptr_card_x=-800 (global x = 2048 + 12 - 800 = 1260 on DP-2) -> card left lands at 1260 - 100 = 1160. */
    fari_drag_transfer t6 =
        fari_drag_check_output_transfer(outs, 2U, 1U, FARI_MODE_PLAYBACK, pill, -900, 0, -800.0, 30.0);
    assert(t6.switched && t6.target_index == 0U);
    assert(t6.new_geom.margin_left == 1160);
    assert(t6.new_geom.margin_top == 400);
}

static bool extract_json_num_field(const char *json, const char *key, double *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (p == NULL) {
        return false;
    }
    p += strlen(pat);
    while (*p == ' ') {
        ++p;
    }
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) {
        return false;
    }
    *out = v;
    return true;
}

static bool wait_seek_settled(const char *sock_path, double min_tp, double max_tp, bool require_paused, double *out_tp,
                              double *out_lit_s, double *out_lit_e) {
    char resp[4096] = "";
    for (int i = 0; i < 125; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            double tp = -1.0;
            double ph = -1.0;
            double ls = -1.0;
            double le = -1.0;
            bool paused_ok = !require_paused || strstr(resp, "\"paused\": true") != NULL;
            if (paused_ok && extract_json_num_field(resp, "time_pos", &tp) &&
                extract_json_num_field(resp, "playhead", &ph) && extract_json_num_field(resp, "lit_start", &ls) &&
                extract_json_num_field(resp, "lit_end", &le) && tp >= min_tp && tp <= max_tp &&
                fabs(tp - ph) <= 0.35) {
                if (out_tp != NULL) {
                    *out_tp = tp;
                }
                if (out_lit_s != NULL) {
                    *out_lit_s = ls;
                }
                if (out_lit_e != NULL) {
                    *out_lit_e = le;
                }
                return true;
            }
        }
        sleep_ms(20);
    }
    return false;
}

static void test_live_fast_scroll_seek_burst_highlight(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-ui-seekburst-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char sock_path[192];
    snprintf(sock_path, sizeof sock_path, "%s/seek.sock", dir);
    snprintf(g_test_cleanup_dir, sizeof g_test_cleanup_dir, "%s", dir);
    snprintf(g_test_cleanup_sock, sizeof g_test_cleanup_sock, "%s", sock_path);

    int pipefd[2];
    int statusfd[2];
    assert(pipe(pipefd) == 0);
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);
    pid_t parent_pid = getpid();
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent_pid) {
            _exit(1);
        }
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        close(statusfd[1]);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "20",
              "--control-socket", sock_path, "--route", "fixture:tone", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    close(pipefd[0]);
    close(statusfd[0]);

    /* Five sentences over 20.0s: each 3.6s voiced + 0.4s silent gap (boundaries at 3.8, 7.8, 11.8, 15.8s). */
    const char *text = "Sentence one starts here. Sentence two comes next. Sentence three sits middle. "
                       "Sentence four moves along. Sentence five ends cleanly.";
    char st_line[1024];
    snprintf(st_line, sizeof st_line,
             "{\"event\":\"text\",\"index\":1,\"start_sample\":0,\"sample_rate\":24000,"
             "\"text\":\"%s\",\"title\":\"Burst Test\"}\n",
             text);
    assert(write(statusfd[1], st_line, strlen(st_line)) == (ssize_t)strlen(st_line));
    close(statusfd[1]);

    const uint32_t rate = 24000U;
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, rate);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    const size_t total_samples = (size_t)rate * 20U;
    int16_t *samples = calloc(total_samples, sizeof *samples);
    assert(samples != NULL);
    for (size_t s = 0U; s < 5U; ++s) {
        size_t base = s * (size_t)rate * 4U;
        size_t voiced = (size_t)rate * 36U / 10U;
        for (size_t i = 0U; i < voiced; ++i) {
            samples[base + i] = ((i / 20U) % 2U == 0U) ? 14000 : -14000;
        }
    }
    uint8_t flen[4];
    uint32_t pcm_bytes = (uint32_t)(total_samples * 2U);
    write_u32_le(flen, pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    size_t sent = 0U;
    while (sent < pcm_bytes) {
        ssize_t w = write(pipefd[1], (const uint8_t *)samples + sent, pcm_bytes - sent);
        assert(w > 0);
        sent += (size_t)w;
    }
    free(samples);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    char want_chars[64];
    snprintf(want_chars, sizeof want_chars, "\"spoken_chars\": %zu", strlen(text));
    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"buffered_seconds\": 20.") != NULL && strstr(resp, want_chars) != NULL) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    /* Expected sentence byte offsets inside TEXT. */
    fari_sentence_timing sents[8];
    size_t scount = fari_split_sentences(text, strlen(text), sents, 8U);
    assert(scount == 5U);

    /* Pause so audible position is deterministic, wait for 0.2s settle, then send a rapid back-and-forth burst
     * (+2 x5 = +10, -2 x2 = +6, +2 x4 = +14, -2 x2 = +10s net from ~0.2s -> sentence 2 [7.8..11.8s]). */
    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"0.2\"}\n", resp, sizeof resp));
    double tp = 0.0, lit_s = -1.0, lit_e = -1.0;
    assert(wait_seek_settled(sock_path, 0.0, 0.8, true, &tp, &lit_s, &lit_e));
    const char *burst[] = {"+2", "+2", "+2", "+2", "+2", "-2", "-2", "+2", "+2", "+2", "+2", "-2", "-2"};
    for (size_t i = 0U; i < sizeof burst / sizeof burst[0]; ++i) {
        char req[64];
        snprintf(req, sizeof req, "{\"verb\": \"seek\", \"arg\": \"%s\"}\n", burst[i]);
        assert(send_ipc(sock_path, req, resp, sizeof resp));
    }
    /* Net +10.0s burst stacks cleanly even while seeks are in flight (accounting for rawaudio
     * packet-boundary snapping ~0.18s per settled step), and the lit sentence matches settled time_pos. */
    assert(wait_seek_settled(sock_path, 7.8, 11.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[2].off);
    assert((size_t)llround(lit_e) == sents[2].off + sents[2].len);

    /* Burst to EOF (20s), settle, then burst backward 4 steps (-8s), and verify lit sentence matches settled time_pos. */
    for (int i = 0; i < 6; ++i) {
        assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"+2\"}\n", resp, sizeof resp));
    }
    assert(wait_seek_settled(sock_path, 18.0, 20.5, true, &tp, &lit_s, &lit_e));
    for (int i = 0; i < 4; ++i) {
        assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"-2\"}\n", resp, sizeof resp));
    }
    /* Must move back well before EOF into sentence 2 or 3, and lit range must match the exact sentence at tp. */
    assert(wait_seek_settled(sock_path, 9.0, 14.5, true, &tp, &lit_s, &lit_e));
    size_t want_idx = (tp < 11.8) ? 2U : 3U;
    assert((size_t)llround(lit_s) == sents[want_idx].off);
    assert((size_t)llround(lit_e) == sents[want_idx].off + sents[want_idx].len);

    /* Resume playback, burst back to sentence 0, settle, and confirm highlight matches sentence 0. */
    assert(send_ipc(sock_path, "{\"verb\": \"resume\"}\n", resp, sizeof resp));
    for (int i = 0; i < 8; ++i) {
        assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"-2\"}\n", resp, sizeof resp));
    }
    assert(wait_seek_settled(sock_path, 0.0, 3.6, false, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[0].off);
    assert((size_t)llround(lit_e) == sents[0].off + sents[0].len);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    rmdir(dir);
    g_test_cleanup_sock[0] = '\0';
    g_test_cleanup_dir[0] = '\0';
}
static void test_live_sentence_step_burst_and_fallback(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-ui-sentstep-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char sock_path[192];
    snprintf(sock_path, sizeof sock_path, "%s/step.sock", dir);
    snprintf(g_test_cleanup_dir, sizeof g_test_cleanup_dir, "%s", dir);
    snprintf(g_test_cleanup_sock, sizeof g_test_cleanup_sock, "%s", sock_path);

    int pipefd[2];
    int statusfd[2];
    assert(pipe(pipefd) == 0);
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);
    pid_t parent_pid = getpid();
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent_pid) {
            _exit(1);
        }
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        close(statusfd[1]);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "20",
              "--control-socket", sock_path, "--route", "fixture:tone", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    close(pipefd[0]);
    close(statusfd[0]);

    const char *text = "Sentence one starts here. Sentence two comes next. Sentence three sits middle. "
                       "Sentence four moves along. Sentence five ends cleanly.";
    char st_line[1024];
    snprintf(st_line, sizeof st_line,
             "{\"event\":\"text\",\"index\":1,\"start_sample\":0,\"sample_rate\":24000,"
             "\"text\":\"%s\",\"title\":\"Step Test\"}\n",
             text);
    assert(write(statusfd[1], st_line, strlen(st_line)) == (ssize_t)strlen(st_line));
    close(statusfd[1]);

    const uint32_t rate = 24000U;
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, rate);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    const size_t total_samples = (size_t)rate * 20U;
    int16_t *samples = calloc(total_samples, sizeof *samples);
    assert(samples != NULL);
    for (size_t s = 0U; s < 5U; ++s) {
        size_t base = s * (size_t)rate * 4U;
        size_t voiced = (size_t)rate * 36U / 10U;
        for (size_t i = 0U; i < voiced; ++i) {
            samples[base + i] = ((i / 20U) % 2U == 0U) ? 14000 : -14000;
        }
    }
    uint8_t flen[4];
    uint32_t pcm_bytes = (uint32_t)(total_samples * 2U);
    write_u32_le(flen, pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    size_t sent = 0U;
    while (sent < pcm_bytes) {
        ssize_t w = write(pipefd[1], (const uint8_t *)samples + sent, pcm_bytes - sent);
        assert(w > 0);
        sent += (size_t)w;
    }
    free(samples);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    char want_chars[64];
    snprintf(want_chars, sizeof want_chars, "\"spoken_chars\": %zu", strlen(text));
    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"buffered_seconds\": 20.") != NULL && strstr(resp, want_chars) != NULL) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    fari_sentence_timing sents[8];
    assert(fari_split_sentences(text, strlen(text), sents, 8U) == 5U);

    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"0.2\"}\n", resp, sizeof resp));
    double tp = 0.0, lit_s = -1.0, lit_e = -1.0;
    assert(wait_seek_settled(sock_path, 0.0, 0.8, true, &tp, &lit_s, &lit_e));

    /* Single +1 steps past sentence 0 (3.8s wide) to sentence 1; pin prevents ao-null latency snapback. */
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 3.3, 4.1, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[1].off);
    assert((size_t)llround(lit_e) == sents[1].off + sents[1].len);

    /* Settled second +1 advances to sentence 2 instead of re-selecting sentence 1. */
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 7.3, 8.1, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[2].off);
    assert((size_t)llround(lit_e) == sents[2].off + sents[2].len);

    /* Fast burst (+1, +1, -1) lands cleanly on sentence 3. */
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 11.3, 12.1, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[3].off);
    assert((size_t)llround(lit_e) == sents[3].off + sents[3].len);

    /* Backward from mid-sentence (9.2s in sentence 2) snaps to sentence 2 start first, then sentence 1. */
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"9.2\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 8.7, 9.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[2].off);
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 7.3, 8.1, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[2].off);
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 3.3, 4.1, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == sents[1].off);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);

    /* Audio without text falls back to fixed 2.0s steps. */
    assert(pipe(pipefd) == 0);
    pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent_pid) {
            _exit(1);
        }
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "20",
              "--control-socket", sock_path, "--route", "fixture:tone", (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    close(pipefd[0]);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);
    int16_t *zero_samples = calloc(rate * 10U, sizeof *zero_samples);
    assert(zero_samples != NULL);
    pcm_bytes = (uint32_t)(rate * 10U * 2U);
    write_u32_le(flen, pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    sent = 0U;
    while (sent < pcm_bytes) {
        ssize_t w = write(pipefd[1], (const uint8_t *)zero_samples + sent, pcm_bytes - sent);
        assert(w > 0);
        sent += (size_t)w;
    }
    free(zero_samples);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);
    ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"buffered_seconds\": 10.") != NULL) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"0.2\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 0.0, 0.6, true, &tp, &lit_s, &lit_e));
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 1.7, 2.5, true, &tp, &lit_s, &lit_e));
    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    assert(waitpid(pid, &wstatus, 0) == pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    rmdir(dir);
    g_test_cleanup_sock[0] = '\0';
    g_test_cleanup_dir[0] = '\0';
}

static void test_live_sentence_step_crosses_unvisited_chunks(void) {
    /* Verify replay-style text events carrying only start_seconds parse their timestamp. */
    fari_status_event ev = {0};
    const char *replay_ev =
        "{\"event\":\"text\",\"title\":\"Replay\",\"text\":\"Second chunk text.\",\"start_seconds\":6.5}";
    assert(fari_status_parse_line(replay_ev, &ev));
    assert(ev.kind == FARI_STATUS_TEXT);
    assert(fabs(ev.start_seconds - 6.5) < 1e-6);

    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-ui-multichunk-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char sock_path[192];
    snprintf(sock_path, sizeof sock_path, "%s/step.sock", dir);
    snprintf(g_test_cleanup_dir, sizeof g_test_cleanup_dir, "%s", dir);
    snprintf(g_test_cleanup_sock, sizeof g_test_cleanup_sock, "%s", sock_path);

    int pipefd[2];
    int statusfd[2];
    assert(pipe(pipefd) == 0);
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);
    pid_t parent_pid = getpid();
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != parent_pid) {
            _exit(1);
        }
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        close(statusfd[1]);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "20",
              "--control-socket", sock_path, "--route", "fixture:tone", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    close(pipefd[0]);
    close(statusfd[0]);

    /* Three multi-sentence chunks across 18 seconds (3 sentences x 2.0 s each per chunk). */
    const char *c0 = "Chunk zero first. Chunk zero second. Chunk zero third.";
    const char *c1 = "Chunk one first. Chunk one second. Chunk one third.";
    const char *c2 = "Chunk two first. Chunk two second. Chunk two third.";
    char st_buf[2048];
    int n = snprintf(
        st_buf, sizeof st_buf,
        "{\"event\":\"text\",\"index\":1,\"start_sample\":0,\"sample_rate\":24000,\"text\":\"%s\",\"title\":\"Multi\"}\n"
        "{\"event\":\"text\",\"index\":2,\"start_sample\":144000,\"sample_rate\":24000,\"text\":\"%s\"}\n"
        "{\"event\":\"text\",\"index\":3,\"start_seconds\":12.0,\"text\":\"%s\"}\n",
        c0, c1, c2);
    assert(n > 0 && (size_t)n < sizeof st_buf);
    assert(write(statusfd[1], st_buf, (size_t)n) == (ssize_t)n);
    close(statusfd[1]);

    const uint32_t rate = 24000U;
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, rate);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    const size_t total_samples = (size_t)rate * 18U;
    int16_t *samples = calloc(total_samples, sizeof *samples);
    assert(samples != NULL);
    for (size_t s = 0U; s < 9U; ++s) {
        size_t base = s * (size_t)rate * 2U;
        size_t voiced = (size_t)rate * 17U / 10U;
        for (size_t i = 0U; i < voiced; ++i) {
            samples[base + i] = ((i / 20U) % 2U == 0U) ? 14000 : -14000;
        }
    }
    uint8_t flen[4];
    uint32_t pcm_bytes = (uint32_t)(total_samples * 2U);
    write_u32_le(flen, pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    size_t sent = 0U;
    while (sent < pcm_bytes) {
        ssize_t w = write(pipefd[1], (const uint8_t *)samples + sent, pcm_bytes - sent);
        assert(w > 0);
        sent += (size_t)w;
    }
    free(samples);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    size_t total_chars = strlen(c0) + 1U + strlen(c1) + 1U + strlen(c2);
    char want_chars[64];
    snprintf(want_chars, sizeof want_chars, "\"spoken_chars\": %zu", total_chars);
    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"buffered_seconds\": 18.") != NULL && strstr(resp, want_chars) != NULL) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    /* Jump straight into chunk 1 so chunk 0 (before) and chunk 2 (after) have never been aligned. */
    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"6.25\"}\n", resp, sizeof resp));
    double tp = 0.0, lit_s = -1.0, lit_e = -1.0;
    assert(wait_seek_settled(sock_path, 5.95, 6.45, true, &tp, &lit_s, &lit_e));
    size_t c1_off = strlen(c0) + 1U;
    size_t c2_off = c1_off + strlen(c1) + 1U;
    assert((size_t)llround(lit_s) >= c1_off && (size_t)llround(lit_s) < c2_off);

    /* Stepping backward one notch at a time must cross into unvisited chunk 0 and reach offset 0. */
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 3.5, 4.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) < c1_off);

    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 1.5, 2.5, true, &tp, &lit_s, &lit_e));
    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"-1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 0.0, 0.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) == 0U);

    /* Stepping forward from the end of chunk 1 must cross into unvisited chunk 2 (parsed via start_seconds). */
    assert(send_ipc(sock_path, "{\"verb\": \"seek\", \"arg\": \"10.35\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 10.0, 10.6, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) >= c1_off && (size_t)llround(lit_s) < c2_off);

    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 11.5, 12.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) >= c2_off);

    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 13.5, 14.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) > c2_off);

    assert(send_ipc(sock_path, "{\"verb\": \"seek_step\", \"arg\": \"+1\"}\n", resp, sizeof resp));
    assert(wait_seek_settled(sock_path, 15.5, 16.5, true, &tp, &lit_s, &lit_e));
    assert((size_t)llround(lit_s) > c2_off);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    rmdir(dir);
    g_test_cleanup_sock[0] = '\0';
    g_test_cleanup_dir[0] = '\0';
}

static void test_replay_glyph_choice_and_render(void) {
    /* Exhaustive state matrix for glyph selection. */
    for (int paused = 0; paused <= 1; ++paused) {
        for (int eof = 0; eof <= 1; ++eof) {
            for (int done = 0; done <= 1; ++done) {
                /* Without audio, the button always shows play. */
                assert(fari_play_button_glyph(false, paused != 0, eof != 0, done != 0) == FARI_PLAY_GLYPH_PLAY);
                /* With audio, replay appears only when both EOF and stream completion hold. */
                fari_play_glyph want =
                    (eof && done) ? FARI_PLAY_GLYPH_REPLAY : (paused ? FARI_PLAY_GLYPH_PLAY : FARI_PLAY_GLYPH_PAUSE);
                assert(fari_play_button_glyph(true, paused != 0, eof != 0, done != 0) == want);
            }
        }
    }

    /* Render the replay glyph via umber_cpu at ui scale 1.0 and 1.25 on an empty transparent buffer. */
    char why[256] = "";
    umber_cpu *cpu = umber_cpu_open(NULL, 0, why, sizeof why);
    assert(cpu != NULL);

    const float scales[2] = {1.0f, 1.25f};
    for (size_t si = 0U; si < 2U; ++si) {
        float ui_scale = scales[si];
        int dim = (int)ceilf(32.0f * ui_scale);
        umber_command cmds[512];
        float cx = 16.0f * ui_scale;
        float cy = 16.0f * ui_scale;
        uint32_t count = fari_emit_replay_glyph(cmds, 0U, 512U, cx, cy, 1.0f, 1.0f, ui_scale * 0.9f, 0xFFFFFFFFU, 0U);
        assert(count > 8U && count < 300U);

        uint8_t *px = calloc((size_t)dim * (size_t)dim * 4U, 1U);
        assert(px != NULL);
        umber_frame fr = {
            .commands = cmds,
            .count = count,
            .clear = 0x00000000U,
        };
        umber_cpu_target tgt = {
            .pixels = px,
            .width = dim,
            .height = dim,
            .stride = (size_t)dim * 4U,
            .format = UMBER_CPU_FORMAT_ARGB8888,
        };
        assert(umber_cpu_draw_target(cpu, &fr, &tgt));

        /* Hollow centre and clean outer button margin (fits inside square console button too). */
        int mid = (int)lroundf(cx);
        assert(px[((size_t)mid * (size_t)dim + (size_t)mid) * 4U + 3U] == 0U);
        for (int i = 0; i < dim; ++i) {
            assert(px[(size_t)i * 4U + 3U] == 0U);
            assert(px[((size_t)(dim - 1) * (size_t)dim + (size_t)i) * 4U + 3U] == 0U);
            assert(px[((size_t)i * (size_t)dim) * 4U + 3U] == 0U);
            assert(px[((size_t)i * (size_t)dim + (size_t)(dim - 1)) * 4U + 3U] == 0U);
        }

        /* Arc coverage on left, bottom, top; open gap at 0 deg on the right; antialiased edges. */
        float r = 5.65f * ui_scale * 0.9f;
        int lx = (int)floorf(cx - r);
        int ly = (int)floorf(cy);
        int bx = (int)floorf(cx);
        int by = (int)floorf(cy + r);
        int tx = (int)floorf(cx);
        int ty = (int)floorf(cy - r);
        int gx = (int)floorf(cx + r);
        int gy = (int)floorf(cy);
        assert(px[((size_t)ly * (size_t)dim + (size_t)lx) * 4U + 3U] >= 180U);
        assert(px[((size_t)by * (size_t)dim + (size_t)bx) * 4U + 3U] >= 180U);
        assert(px[((size_t)ty * (size_t)dim + (size_t)tx) * 4U + 3U] >= 180U);
        assert(px[((size_t)gy * (size_t)dim + (size_t)gx) * 4U + 3U] < 32U);

        size_t solid = 0U;
        size_t aa_edge = 0U;
        for (int y = 0; y < dim; ++y) {
            for (int x = 0; x < dim; ++x) {
                uint8_t a = px[((size_t)y * (size_t)dim + (size_t)x) * 4U + 3U];
                if (a >= 240U) {
                    ++solid;
                } else if (a >= 16U) {
                    ++aa_edge;
                }
            }
        }
        assert(solid > 12U && aa_edge > 12U);
        free(px);
    }
    umber_cpu_close(cpu);
}

static void test_live_replay_at_eof_toggle_and_resume(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-replay-eof-%d.sock", (int)getpid());
    unlink(sock_path);

    int pipefd[2];
    int statusfd[2];
    assert(pipe(pipefd) == 0);
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        close(statusfd[1]);
        execl(bin, bin, "--mode", "playback", "--no-window", "--audio-device", "null", "--linger", "20",
              "--control-socket", sock_path, "--route", "fixture:tone", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    close(pipefd[0]);
    close(statusfd[0]);

    const char *text = "First sentence plays now. Second sentence ends the clip.";
    char st_line[512];
    snprintf(st_line, sizeof st_line,
             "{\"event\":\"text\",\"index\":1,\"start_sample\":0,\"sample_rate\":24000,"
             "\"text\":\"%s\",\"title\":\"Replay Test\"}\n",
             text);
    assert(write(statusfd[1], st_line, strlen(st_line)) == (ssize_t)strlen(st_line));
    close(statusfd[1]);

    const uint32_t rate = 24000U;
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, rate);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    /* Write 1.2s of PCM while leaving the stream open (incomplete) first. */
    const size_t total_samples = (size_t)rate * 12U / 10U;
    int16_t *samples = calloc(total_samples, sizeof *samples);
    assert(samples != NULL);
    for (size_t i = 0U; i < total_samples; ++i) {
        samples[i] = ((i / 24U) % 2U == 0U) ? 10000 : -10000;
    }
    uint8_t flen[4];
    uint32_t pcm_bytes = (uint32_t)(total_samples * 2U);
    write_u32_le(flen, pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    size_t sent = 0U;
    while (sent < pcm_bytes) {
        ssize_t w = write(pipefd[1], (const uint8_t *)samples + sent, pcm_bytes - sent);
        assert(w > 0);
        sent += (size_t)w;
    }
    free(samples);

    /* Wait until buffered and playing past 0.3s while the stream is still open. */
    char resp[4096] = "";
    bool streaming_mid = false;
    for (int i = 0; i < 100; ++i) {
        double tp = 0.0;
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            extract_json_num_field(resp, "time_pos", &tp) && tp >= 0.30) {
            streaming_mid = true;
            break;
        }
        sleep_ms(25);
    }
    assert(streaming_mid);
    assert(strstr(resp, "\"eof_reached\": false") != NULL);

    /* Pausing and toggling mid-stream while incomplete keeps position rather than restarting from 0. */
    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": true") != NULL);
    double mid_tp = 0.0;
    assert(extract_json_num_field(resp, "time_pos", &mid_tp));
    assert(mid_tp >= 0.30);
    assert(send_ipc(sock_path, "{\"verb\": \"toggle\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);
    double after_toggle_tp = 0.0;
    assert(extract_json_num_field(resp, "time_pos", &after_toggle_tp));
    assert(after_toggle_tp >= mid_tp - 0.15);

    /* Close the PCM stream cleanly and wait for playback to reach EOF. */
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    bool reached_eof = false;
    for (int i = 0; i < 160; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"eof_reached\": true") != NULL) {
            reached_eof = true;
            break;
        }
        sleep_ms(25);
    }
    assert(reached_eof);

    /* Toggle at EOF seeks back to 0, clears eof_reached, and unpauses. */
    assert(send_ipc(sock_path, "{\"verb\": \"toggle\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);
    assert(strstr(resp, "\"eof_reached\": false") != NULL);
    bool restarted = false;
    for (int i = 0; i < 40; ++i) {
        double tp = 99.0;
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"eof_reached\": false") != NULL && strstr(resp, "\"paused\": false") != NULL &&
            extract_json_num_field(resp, "time_pos", &tp) && tp < 0.6) {
            restarted = true;
            break;
        }
        sleep_ms(20);
    }
    assert(restarted);

    /* Let playback reach EOF a second time and verify IPC resume also replays from 0. */
    reached_eof = false;
    for (int i = 0; i < 160; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"eof_reached\": true") != NULL) {
            reached_eof = true;
            break;
        }
        sleep_ms(25);
    }
    assert(reached_eof);

    assert(send_ipc(sock_path, "{\"verb\": \"resume\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);
    assert(strstr(resp, "\"eof_reached\": false") != NULL);
    restarted = false;
    for (int i = 0; i < 40; ++i) {
        double tp = 99.0;
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"eof_reached\": false") != NULL && strstr(resp, "\"paused\": false") != NULL &&
            extract_json_num_field(resp, "time_pos", &tp) && tp < 0.6) {
            restarted = true;
            break;
        }
        sleep_ms(20);
    }
    assert(restarted);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
}

static void test_prep_picker_catalog_rows_and_hits(void) {
    const fari_skin *studio = fari_skin_get(FARI_SKIN_STUDIO);
    /* "models" comes before the item's own keys, so a model's name must not stand in for the item's. */
    const char *json =
        "{\"schema\":\"fari/ui-catalog-1\",\"prep_on_backend\":\"openrouter\","
        "\"prep_default_backend\":\"openrouter\",\"prep_default_model\":\"deepseek/flash\","
        "\"prep_items\":["
        "{\"models\":[{\"id\":\"deepseek/flash\",\"name\":\"DeepSeek Flash\",\"short\":\"DS Flash\"},"
        "{\"id\":\"qwen/qwen3.8-27b\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\"}],"
        "\"backend\":\"openrouter\",\"name\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\","
        "\"provider\":\"OpenRouter\",\"group\":\"API\",\"badge\":\"ZDR\",\"available\":true,\"reason\":\"\","
        "\"model\":\"deepseek/flash\"},"
        "{\"backend\":\"gemini\",\"name\":\"Gemini Flash Lite\",\"short\":\"Flash Lite\",\"provider\":\"Gemini API\","
        "\"group\":\"API\",\"badge\":\"\",\"available\":false,\"reason\":\"needs a Gemini API key\","
        "\"model\":\"gemini-lite\",\"models\":[{\"id\":\"gemini-lite\",\"name\":\"Gemini Flash Lite\",\"short\":\"Lite\"}]},"
        "{\"backend\":\"antigravity\",\"name\":\"Gemini Helium\",\"short\":\"Helium\",\"provider\":\"Antigravity\","
        "\"group\":\"Subscription CLI\",\"available\":true,\"model\":\"gemini-helium-low\","
        "\"models\":[{\"id\":\"gemini-helium-low\",\"name\":\"Gemini Helium\",\"short\":\"Helium\"}]}"
        "],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";
    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(json, &cat));
    assert(cat.count == 1U);
    assert(cat.prep_count == 3U);
    assert(strcmp(cat.prep_default_backend, "openrouter") == 0);
    assert(strcmp(cat.prep_default_model, "deepseek/flash") == 0);
    const fari_prep_item *orr = &cat.prep_items[0];
    assert(strcmp(orr->backend, "openrouter") == 0);
    assert(strcmp(orr->name, "DeepSeek V4.1 Flash") == 0);
    assert(strcmp(orr->short_name, "DeepSeek Flash") == 0);
    assert(strcmp(orr->badge, "ZDR") == 0 && orr->available);
    assert(orr->model_count == 2U && strcmp(orr->models[1].id, "qwen/qwen3.8-27b") == 0);
    assert(strcmp(orr->models[1].short_name, "Qwen 3.8") == 0);
    assert(!cat.prep_items[1].available && strcmp(cat.prep_items[1].reason, "needs a Gemini API key") == 0);
    assert(fari_prep_find(&cat, "antigravity") == 2 && fari_prep_find(&cat, "codex") == -1);

    /* The prep chip has only the switch and label (no dropdown segment); model chip width is restored. */
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_skin_metrics m = fari_skin_metrics_scaled(&sk->metrics, 1.0f);
        float inner_w = 460.0f - 2.0f * m.pad_x;
        fari_compose_layout cl = fari_layout_compose(sk, 1.0f, 460.0f, 240.0f, false);
        assert(cl.prep_switch.w > 0.0f && cl.prep_label.w > 0.0f);
        assert(cl.prep_toggle.w <= inner_w * 0.45f + 0.01f);
        assert(cl.route_picker.w >= inner_w * 0.55f - 8.0f - 0.01f);
        fari_hit_ctx hc = {.mode = FARI_MODE_COMPOSE, .skin = sk, .scale = 1.0f, .width = 460.0f, .height = 240.0f};
        fari_hit_result h = fari_hit_test(&hc, cl.prep_switch.x + cl.prep_switch.w * 0.5f, cl.prep_switch.y + 4.0f);
        assert(h.kind == FARI_HIT_PREP_TOGGLE);
        h = fari_hit_test(&hc, cl.prep_label.x + cl.prep_label.w * 0.5f, cl.prep_label.y + 4.0f);
        assert(h.kind == FARI_HIT_PREP_SETTINGS);
        for (float px = cl.prep_toggle.x + 1.0f; px < cl.prep_toggle.x + cl.prep_toggle.w; px += 4.0f) {
            fari_hit_kind k = fari_hit_test(&hc, px, cl.prep_toggle.y + cl.prep_toggle.h * 0.5f).kind;
            assert(k == FARI_HIT_PREP_TOGGLE || k == FARI_HIT_PREP_SETTINGS);
        }
    }
    (void)studio;
}

static int run_offscreen_cmd(const char *wayland_val, char *const argv[]) {
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        if (wayland_val == NULL) {
            unsetenv("WAYLAND_DISPLAY");
        } else {
            setenv("WAYLAND_DISPLAY", wayland_val, 1);
        }
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execv(argv[0], argv);
        _exit(127);
    }
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    return WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -1;
}

static bool images_differ(const ush_image *a, const ush_image *b) {
    if (a->width != b->width || a->height != b->height) {
        return true;
    }
    size_t n = (size_t)a->width * (size_t)a->height * 4U;
    return memcmp(a->rgba, b->rgba, n) != 0;
}

static void test_offscreen_one_shot_driven_and_no_wayland(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[128];
    snprintf(dir, sizeof dir, "/tmp/fari-ui-offscreen-%d", (int)getpid());
    (void)mkdir(dir, 0700);

    char one_shot[192];
    char scale2[192];
    char with_bg[192];
    char before_png[192];
    char picker_png[192];
    char after_png[192];
    char unsettled_png[192];
    char fail_png[192];
    char sock_path[192];
    char cat_path[192];
    snprintf(one_shot, sizeof one_shot, "%s/one_shot.png", dir);
    snprintf(scale2, sizeof scale2, "%s/scale2.png", dir);
    snprintf(with_bg, sizeof with_bg, "%s/with_bg.png", dir);
    snprintf(before_png, sizeof before_png, "%s/before.png", dir);
    snprintf(picker_png, sizeof picker_png, "%s/picker.png", dir);
    snprintf(after_png, sizeof after_png, "%s/after.png", dir);
    snprintf(unsettled_png, sizeof unsettled_png, "%s/unsettled.png", dir);
    snprintf(fail_png, sizeof fail_png, "%s/fail.png", dir);
    snprintf(sock_path, sizeof sock_path, "%s/ctrl.sock", dir);
    snprintf(cat_path, sizeof cat_path, "%s/cat.json", dir);
    unlink(sock_path);

    /* 1. One-shot customize dump with WAYLAND_DISPLAY unset. */
    char *argv_one[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--offscreen", (char *)(uintptr_t)"640x480",
                        (char *)(uintptr_t)"--mode", (char *)(uintptr_t)"customize", (char *)(uintptr_t)"--dump",
                        one_shot, NULL};
    assert(run_offscreen_cmd(NULL, argv_one) == 0);

    ush_image img_one = {0};
    assert(ush_image_decode_file(one_shot, NULL, &img_one) == USH_OK);
    assert(img_one.format == USH_IMAGE_FORMAT_PNG);
    assert(img_one.width == 640U && img_one.height == 480U);
    size_t center_off = ((size_t)240U * 640U + 320U) * 4U;
    size_t corner_off = ((size_t)4U * 640U + 4U) * 4U;
    assert(img_one.rgba[center_off + 3U] == 255U);
    assert(memcmp(img_one.rgba + center_off, img_one.rgba + corner_off, 3U) != 0);

    /* 2. Never connects to Wayland (bogus WAYLAND_DISPLAY), plus --scale 2 and solid #RRGGBB backdrop. */
    char *argv_scale[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--offscreen", (char *)(uintptr_t)"640x480",
                          (char *)(uintptr_t)"--scale", (char *)(uintptr_t)"2", (char *)(uintptr_t)"--mode",
                          (char *)(uintptr_t)"customize", (char *)(uintptr_t)"--backdrop",
                          (char *)(uintptr_t)"#104080", (char *)(uintptr_t)"--dump", scale2, NULL};
    assert(run_offscreen_cmd("nonexistent-socket", argv_scale) == 0);

    ush_image img_s2 = {0};
    assert(ush_image_decode_file(scale2, NULL, &img_s2) == USH_OK);
    assert(img_s2.format == USH_IMAGE_FORMAT_PNG);
    assert(img_s2.width == 1280U && img_s2.height == 960U);
    size_t bg_off = ((size_t)2U * 1280U + 2U) * 4U;
    assert(img_s2.rgba[bg_off + 0U] == 0x10U && img_s2.rgba[bg_off + 1U] == 0x40U &&
           img_s2.rgba[bg_off + 2U] == 0x80U && img_s2.rgba[bg_off + 3U] == 0xFFU);
    ush_image_deinit(&img_s2);

    /* 3. PNG backdrop with translucent liquid skin. */
    char *argv_bg[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--offscreen", (char *)(uintptr_t)"640x480",
                       (char *)(uintptr_t)"--mode", (char *)(uintptr_t)"customize", (char *)(uintptr_t)"--skin",
                       (char *)(uintptr_t)"liquid", (char *)(uintptr_t)"--theme", (char *)(uintptr_t)"light",
                       (char *)(uintptr_t)"--backdrop", scale2, (char *)(uintptr_t)"--dump", with_bg, NULL};
    assert(run_offscreen_cmd(NULL, argv_bg) == 0);
    ush_image img_bg = {0};
    assert(ush_image_decode_file(with_bg, NULL, &img_bg) == USH_OK);
    assert(img_bg.width == 640U && img_bg.height == 480U);
    assert(images_differ(&img_one, &img_bg));
    ush_image_deinit(&img_bg);
    ush_image_deinit(&img_one);

    /* 4. Validation failures exit non-zero cleanly. */
    char *argv_bad_dump[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--dump", fail_png, NULL};
    assert(run_offscreen_cmd(NULL, argv_bad_dump) != 0);
    char *argv_bad_size[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--offscreen", (char *)(uintptr_t)"badsize",
                             (char *)(uintptr_t)"--dump", fail_png, NULL};
    assert(run_offscreen_cmd(NULL, argv_bad_size) != 0);
    char *argv_bad_bg[] = {(char *)(uintptr_t)bin, (char *)(uintptr_t)"--offscreen", (char *)(uintptr_t)"640x480",
                           (char *)(uintptr_t)"--backdrop", (char *)(uintptr_t)"/nonexistent/fari-backdrop.png",
                           (char *)(uintptr_t)"--dump", fail_png, NULL};
    assert(run_offscreen_cmd(NULL, argv_bad_bg) != 0);

    /* 5. Driven mode over --control-socket with bogus WAYLAND_DISPLAY. */
    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"local:kokoro\",\"default_prep\":\"none\",\"prep_on_backend\":\"\","
          "\"items\":["
          "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"},"
          "{\"kind\":\"route\",\"id\":\"openrouter:gemini-3.8-flash-lite-tts\","
          "\"route\":\"openrouter:gemini-3.8-flash-lite-tts\",\"name\":\"Gemini Flash Lite\",\"badge\":\"ZDR\"}"
          "]}\n",
          cf);
    fclose(cf);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("WAYLAND_DISPLAY", "nonexistent-socket", 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "640x480", "--mode", "open", "--control-socket", sock_path, "--catalog-json",
              cat_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"ok\": true") != NULL);
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);

    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", before_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);
    assert(strstr(resp, "\"w\":640") != NULL && strstr(resp, "\"h\":480") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"set_text\",\"text\":\"Offscreen check\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"picker\",\"arg\":\"open\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", picker_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"skin\",\"arg\":\"console\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"theme\",\"arg\":\"light\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"customize\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", after_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);
    assert(strstr(resp, "\"w\":640") != NULL && strstr(resp, "\"h\":480") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"settings\"") != NULL);
    assert(strstr(resp, "\"settings_tab\": \"appearance\"") != NULL);
    assert(strstr(resp, "\"skin\": \"console\"") != NULL);
    assert(strstr(resp, "\"dark_theme\": false") != NULL);
    assert(strstr(resp, "\"frames_drawn\": 3") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"open\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\",\"settle\":false}\n", unsettled_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    ush_image img_before = {0};
    ush_image img_picker = {0};
    ush_image img_after = {0};
    ush_image img_unsettled = {0};
    assert(ush_image_decode_file(before_png, NULL, &img_before) == USH_OK);
    assert(ush_image_decode_file(picker_png, NULL, &img_picker) == USH_OK);
    assert(ush_image_decode_file(after_png, NULL, &img_after) == USH_OK);
    assert(ush_image_decode_file(unsettled_png, NULL, &img_unsettled) == USH_OK);
    assert(img_before.width == 640U && img_before.height == 480U);
    assert(img_picker.width == 640U && img_picker.height == 480U);
    assert(img_after.width == 640U && img_after.height == 480U);
    assert(img_unsettled.width == 640U && img_unsettled.height == 480U);
    assert(images_differ(&img_before, &img_picker));
    assert(images_differ(&img_before, &img_after));
    ush_image_deinit(&img_before);
    ush_image_deinit(&img_picker);
    ush_image_deinit(&img_after);
    ush_image_deinit(&img_unsettled);

    unlink(one_shot);
    unlink(scale2);
    unlink(with_bg);
    unlink(before_png);
    unlink(picker_png);
    unlink(after_png);
    unlink(unsettled_png);
    unlink(fail_png);
    unlink(sock_path);
    unlink(cat_path);
    rmdir(dir);
}

static void test_widened_chip_gap_hit_testing(void) {
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *skin = fari_skin_get((fari_skin_id)si);
        fari_compose_layout cl = fari_layout_compose(skin, 1.0f, 460.0f, 240.0f, false);
        float gap_left = cl.route_picker.x + cl.route_picker.w;
        float gap_right = cl.prep_toggle.x;
        assert(gap_right > gap_left + 1.0f);
        float gap_x = (gap_left + gap_right) * 0.5f;
        float row_y = cl.route_picker.y + cl.route_picker.h * 0.5f;

        /* Closed or non-widened chip row: gap hit-tests as surface drag. */
        fari_hit_ctx hc = {
            .mode = FARI_MODE_COMPOSE,
            .skin = skin,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 240.0f,
        };
        assert(fari_hit_test(&hc, gap_x, row_y).kind == FARI_HIT_DRAG);
        hc.picker_open = true;
        assert(fari_hit_test(&hc, gap_x, row_y).kind == FARI_HIT_DRAG);

        /* Widened route chip: gap and both chips resolve to FARI_HIT_ROUTE_PICKER (pointer cursor). */
        hc.chip_widened = true;
        fari_hit_result h = fari_hit_test(&hc, gap_x, row_y);
        assert(h.kind == FARI_HIT_ROUTE_PICKER);
        assert(fari_cursor_for_hit(h.kind, false) == FARI_CURSOR_POINTER);
        assert(fari_hit_test(&hc, cl.prep_toggle.x + 6.0f, row_y).kind == FARI_HIT_ROUTE_PICKER);
        assert(fari_hit_test(&hc, cl.prep_toggle.x + cl.prep_toggle.w - 4.0f, row_y).kind == FARI_HIT_ROUTE_PICKER);
    }
}

static void test_live_picker_bounds_catalog_shrink_and_reset(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    char cat_full[128];
    char cat_small[128];
    char state_root[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-picker-repairs-%d.sock", (int)getpid());
    snprintf(cat_full, sizeof cat_full, "/tmp/fari-ui-picker-full-%d.json", (int)getpid());
    snprintf(cat_small, sizeof cat_small, "/tmp/fari-ui-picker-small-%d.json", (int)getpid());
    snprintf(state_root, sizeof state_root, "/tmp/fari-ui-picker-state-%d", (int)getpid());
    unlink(sock_path);
    (void)mkdir(state_root, 0700);

    FILE *cf = fopen(cat_full, "w");
    assert(cf != NULL);
    fputs("{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\",\"default_prep\":\"none\","
          "\"prep_on_backend\":\"openrouter\",\"prep_default_backend\":\"openrouter\","
          "\"prep_default_model\":\"deepseek/flash\","
          "\"prep_items\":["
          "{\"backend\":\"openrouter\",\"name\":\"DeepSeek Flash\",\"short\":\"DS Flash\",\"provider\":\"OpenRouter\","
          "\"group\":\"API\",\"available\":true,\"model\":\"deepseek/flash\","
          "\"models\":[{\"id\":\"deepseek/flash\",\"name\":\"DeepSeek Flash\",\"short\":\"DS Flash\"},"
          "{\"id\":\"qwen/qwen3.8-27b\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\"}]},"
          "{\"backend\":\"groq\",\"name\":\"Llama 3.3\",\"short\":\"Llama\",\"provider\":\"Groq\","
          "\"group\":\"API\",\"available\":true,\"model\":\"llama-3.3\","
          "\"models\":[{\"id\":\"llama-3.3\",\"name\":\"Llama 3.3\",\"short\":\"Llama\"},"
          "{\"id\":\"qwen-32b\",\"name\":\"Qwen 32B\",\"short\":\"Qwen\"}]},"
          "{\"backend\":\"emptybe\",\"name\":\"Empty\",\"short\":\"Empty\",\"provider\":\"Empty\","
          "\"group\":\"API\",\"available\":true,\"model\":\"\",\"models\":[]}"
          "],"
          "\"items\":["
          "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"},"
          "{\"kind\":\"route\",\"id\":\"local:piper\",\"route\":\"local:piper\",\"name\":\"Piper\"}"
          "]}\n",
          cf);
    fclose(cf);

    cf = fopen(cat_small, "w");
    assert(cf != NULL);
    fputs("{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\",\"default_prep\":\"none\","
          "\"prep_on_backend\":\"openrouter\",\"prep_default_backend\":\"openrouter\","
          "\"prep_default_model\":\"deepseek/flash\","
          "\"items\":["
          "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}"
          "]}\n",
          cf);
    fclose(cf);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("XDG_STATE_HOME", state_root, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--no-window", "--control-socket", sock_path, "--catalog-json", cat_full,
              (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(strstr(resp, "\"skin\": \"liquid\"") != NULL);
    assert(strstr(resp, "\"picker_open\": false") != NULL);

    /* IPC reset with the default skin already active still closes an open route dropdown. */
    assert(send_ipc(sock_path, "{\"verb\": \"picker\", \"arg\": \"open\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"picker_open\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"reset\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"skin\": \"liquid\"") != NULL);
    assert(strstr(resp, "\"picker_open\": false") != NULL);

    /* Legacy prep dropdown picker args are ignored. */
    assert(send_ipc(sock_path, "{\"verb\": \"picker\", \"arg\": \"prep\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"picker_open\": false") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"picker\", \"arg\": \"open\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"picker_open\": true") != NULL);

    /* Shrinking the route catalog to a single route closes the open route picker cleanly. */
    char open_req[256];
    snprintf(open_req, sizeof open_req, "{\"verb\": \"open\", \"catalog_json\": \"%s\"}\n", cat_small);
    assert(send_ipc(sock_path, open_req, resp, sizeof resp));
    assert(strstr(resp, "\"picker_open\": false") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    unlink(cat_full);
    unlink(cat_small);
    char state_file[256];
    char state_dir[192];
    snprintf(state_file, sizeof state_file, "%s/fari/ui-state.json", state_root);
    snprintf(state_dir, sizeof state_dir, "%s/fari", state_root);
    unlink(state_file);
    rmdir(state_dir);
    rmdir(state_root);
}

static void test_prep_choice_invokes_settings_cli_and_ignores_ui_state(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    char root[] = "/tmp/fari-s1-gui-XXXXXX";
    assert(mkdtemp(root) != NULL);

    char cache_fari[128];
    char state_fari[128];
    char cache_file[160];
    char state_file[160];
    char shim_path[160];
    char log_path[160];
    char sock_path[160];

    snprintf(cache_fari, sizeof cache_fari, "%s/cache", root);
    assert(mkdir(cache_fari, 0755) == 0);
    snprintf(cache_fari, sizeof cache_fari, "%s/cache/fari", root);
    assert(mkdir(cache_fari, 0755) == 0);

    snprintf(state_fari, sizeof state_fari, "%s/state", root);
    assert(mkdir(state_fari, 0755) == 0);
    snprintf(state_fari, sizeof state_fari, "%s/state/fari", root);
    assert(mkdir(state_fari, 0755) == 0);

    snprintf(cache_file, sizeof cache_file, "%s/ui-catalog.json", cache_fari);
    const char *snap_json =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"none\",\"prep_on_backend\":\"openrouter\","
        "\"prep_default_backend\":\"openrouter\",\"prep_default_model\":\"deepseek/flash\","
        "\"prep_entry\":\"openrouter:deepseek/flash\",\"prep_fallback_entry\":\"groq:qwen/qwen3.8-27b\","
        "\"prep_entries\":["
        "{\"id\":\"openrouter:deepseek/flash\",\"backend\":\"openrouter\",\"model\":\"deepseek/flash\","
        "\"effort\":\"lowest\",\"label\":\"DeepSeek Flash\",\"short\":\"DeepSeek\",\"provider\":\"OpenRouter\","
        "\"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "\"reason\":\"\",\"badge\":\"ZDR\",\"effort_supported\":true},"
        "{\"id\":\"groq:qwen/qwen3.8-27b\",\"backend\":\"groq\",\"model\":\"qwen/qwen3.8-27b\","
        "\"effort\":\"lowest\",\"label\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\",\"provider\":\"Groq\","
        "\"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "\"reason\":\"\",\"badge\":\"\",\"effort_supported\":true}],"
        "\"prep_items\":["
        "{\"backend\":\"openrouter\",\"name\":\"DeepSeek Flash\",\"short\":\"DeepSeek\","
        "\"provider\":\"OpenRouter\",\"group\":\"API\",\"badge\":\"ZDR\",\"available\":true,"
        "\"reason\":\"\",\"model\":\"deepseek/flash\",\"models\":["
        "{\"id\":\"deepseek/flash\",\"name\":\"DeepSeek Flash\",\"short\":\"DeepSeek\"},"
        "{\"id\":\"qwen/qwen3.8-27b\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\"}]},"
        "{\"backend\":\"groq\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\","
        "\"provider\":\"Groq\",\"group\":\"API\",\"badge\":\"ZDR\",\"available\":true,"
        "\"reason\":\"\",\"model\":\"qwen/qwen3.8-27b\",\"models\":["
        "{\"id\":\"qwen/qwen3.8-27b\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\"}]}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"label\":\"local:kokoro\","
        "\"route\":\"local:kokoro\",\"badge\":\"local\",\"price_per_1k\":0.0}]}\n";
    fari_route_catalog parsed_snap = {0};
    assert(fari_catalog_parse_json(snap_json, &parsed_snap));
    assert(strcmp(parsed_snap.prep_entry, "openrouter:deepseek/flash") == 0);
    assert(strcmp(parsed_snap.prep_fallback_entry, "groq:qwen/qwen3.8-27b") == 0);
    assert(parsed_snap.prep_count == 2U);
    assert(parsed_snap.count == 1U);
    FILE *cf = fopen(cache_file, "w");
    assert(cf != NULL);
    fputs(snap_json, cf);
    fclose(cf);

    /* Legacy choice_prep_* in ui-state.json must be ignored by fari-ui and never rewritten by settings writes. */
    snprintf(state_file, sizeof state_file, "%s/ui-state.json", state_fari);
    const char *legacy_state =
        "{\n"
        "  \"choice_prep_enabled\": true,\n"
        "  \"choice_prep_backend\": \"groq\",\n"
        "  \"choice_prep_model\": \"legacy-model\",\n"
        "  \"outputs\": []\n"
        "}\n";
    FILE *sf = fopen(state_file, "w");
    assert(sf != NULL);
    fputs(legacy_state, sf);
    fclose(sf);

    snprintf(log_path, sizeof log_path, "%s/fari-argv.log", root);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", root);
    FILE *sh = fopen(shim_path, "w");
    assert(sh != NULL);
    fprintf(sh,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "fi\n",
            log_path, cache_file);
    fclose(sh);
    assert(chmod(shim_path, 0755) == 0);

    snprintf(sock_path, sizeof sock_path, "%s/s1.sock", root);
    char cache_home[128];
    char state_home[128];
    snprintf(cache_home, sizeof cache_home, "%s/cache", root);
    snprintf(state_home, sizeof state_home, "%s/state", root);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("XDG_CACHE_HOME", cache_home, 1);
        setenv("XDG_STATE_HOME", state_home, 1);
        setenv("XDG_RUNTIME_DIR", root, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--no-window", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(15);
    }
    assert(ready);
    /* Snapshot wins over legacy choice_prep_* in ui-state.json. */
    assert(strstr(resp, "\"prep_enabled\": false") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"openrouter\"") != NULL);
    assert(strstr(resp, "\"prep_model\": \"deepseek/flash\"") != NULL);

    /* Choose groq entry and enable prep through the Settings IPC verbs. */
    assert(send_ipc(sock_path,
                    "{\"verb\": \"settings_set\", \"arg\": \"prep.entry\", \"value\": \"groq:qwen/qwen3.8-27b\"}\n",
                    resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"settings_set\", \"arg\": \"prep.enabled\", \"value\": \"true\"}\n", resp,
                    sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"groq\"") != NULL);
    assert(strstr(resp, "\"prep_model\": \"qwen/qwen3.8-27b\"") != NULL);

    /* Wait for the async settings writes and the follow-up snapshot refresh to run. */
    bool saw_refresh = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf_poll = fopen(log_path, "r");
        if (lf_poll != NULL) {
            char poll_buf[4096] = "";
            size_t poll_got = fread(poll_buf, 1U, sizeof poll_buf - 1U, lf_poll);
            fclose(lf_poll);
            poll_buf[poll_got] = '\0';
            if (strstr(poll_buf, "settings snapshot\n") != NULL) {
                saw_refresh = true;
                break;
            }
        }
        sleep_ms(15);
    }
    assert(saw_refresh);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    /* Assert the shim received fari settings set prep.entry before settings snapshot. */
    FILE *lf = fopen(log_path, "r");
    assert(lf != NULL);
    char log_buf[4096] = "";
    size_t got = fread(log_buf, 1U, sizeof log_buf - 1U, lf);
    fclose(lf);
    log_buf[got] = '\0';
    const char *p_ent = strstr(log_buf, "settings set prep.entry groq:qwen/qwen3.8-27b\n");
    const char *p_en = strstr(log_buf, "settings set prep.enabled true\n");
    const char *p_sn = strstr(log_buf, "settings snapshot\n");
    assert(p_ent != NULL && p_en != NULL && p_sn != NULL);
    assert(p_ent < p_sn && p_en < p_sn);
    assert(strstr(log_buf, "settings set prep.backend ") == NULL);
    assert(strstr(log_buf, "settings set prep.model ") == NULL);

    /* ui-state.json was not written by choosing a prep entry. */
    FILE *sf2 = fopen(state_file, "r");
    assert(sf2 != NULL);
    char st_buf[1024] = "";
    size_t st_got = fread(st_buf, 1U, sizeof st_buf - 1U, sf2);
    fclose(sf2);
    st_buf[st_got] = '\0';
    assert(strcmp(st_buf, legacy_state) == 0);

    unlink(sock_path);
    unlink(log_path);
    unlink(shim_path);
    unlink(state_file);
    unlink(cache_file);
    rmdir(state_fari);
    rmdir(state_home);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(root);
}

static void test_run_notice_format_replace_clear_and_expiry(void) {
    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(
        "{\"default_route\":\"local:kokoro\",\"default_prep\":\"none\",\"prep_on_backend\":\"\","
        "\"items\":["
        "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro 82M\"},"
        "{\"kind\":\"route\",\"id\":\"gemini:gemini-3.8-flash-lite-tts\","
        "\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"name\":\"Gemini Flash Lite\"}"
        "]}",
        &cat));

    /* Route present and in catalog -> display name + reason. */
    fari_status_event ev = {0};
    assert(fari_status_parse_line(
        "{\"event\":\"notice\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\","
        "\"from_route\":\"openai:gpt-4o-mini-tts\",\"reason\":\"rejected API key (HTTP 401)\","
        "\"message\":\"Continuing on gemini:gemini-3.8-flash-lite-tts: rejected API key (HTTP 401)\","
        "\"chunk_index\":0}",
        &ev));
    assert(ev.chunk_index == 0);
    char formatted[FARI_NOTICE_BYTES] = "";
    char short_fmt[FARI_NOTICE_BYTES] = "";
    assert(fari_notice_format(&cat, &ev, formatted, sizeof formatted));
    assert(strcmp(formatted, "Continuing on Gemini Flash Lite: rejected API key (HTTP 401)") == 0);
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Key rejected, now Gemini Flash Lite") == 0);

    /* Provider error falling back to Kokoro leads with cause and short route name. */
    assert(fari_status_parse_line(
        "{\"event\":\"notice\",\"route\":\"local:kokoro\",\"from_route\":\"openai:gpt-4o-mini-tts\","
        "\"reason\":\"provider error (HTTP 503)\"}",
        &ev));
    assert(fari_notice_format(&cat, &ev, formatted, sizeof formatted));
    assert(strcmp(formatted, "Continuing on Kokoro 82M: provider error (HTTP 503)") == 0);
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Voice failed, now Kokoro") == 0);

    /* Cost ceiling reached falling back to Kokoro. */
    assert(fari_status_parse_line(
        "{\"event\":\"notice\",\"route\":\"local:kokoro\",\"reason\":\"cost ceiling reached\"}", &ev));
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Cost limit, now Kokoro") == 0);

    /* Explicit short field on status notice overrides GUI derivation. */
    assert(fari_status_parse_line(
        "{\"event\":\"notice\",\"route\":\"local:kokoro\",\"reason\":\"rate limited (HTTP 429)\","
        "\"short\":\"Quota low, now Kokoro\"}",
        &ev));
    assert(fari_notice_format(&cat, &ev, formatted, sizeof formatted));
    assert(strcmp(formatted, "Continuing on Kokoro 82M: rate limited (HTTP 429)") == 0);
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Quota low, now Kokoro") == 0);

    /* Route present but missing from catalog -> full uses route id, short strips provider prefix. */
    assert(fari_status_parse_line(
        "{\"event\":\"notice\",\"route\":\"openai:unknown-tts\",\"reason\":\"quota exhausted\"}", &ev));
    assert(fari_notice_format(&cat, &ev, formatted, sizeof formatted));
    assert(strcmp(formatted, "Continuing on openai:unknown-tts: quota exhausted") == 0);
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Quota hit, now unknown-tts") == 0);

    /* No route fields -> message as is in both forms. */
    assert(fari_status_parse_line("{\"event\":\"notice\",\"message\":\"Promotion ended on 2026-12-31\"}", &ev));
    assert(fari_notice_format(&cat, &ev, formatted, sizeof formatted));
    assert(strcmp(formatted, "Promotion ended on 2026-12-31") == 0);
    assert(fari_notice_format_short(&cat, &ev, short_fmt, sizeof short_fmt));
    assert(strcmp(short_fmt, "Promotion ended on 2026-12-31") == 0);

    /* Active window expires after 6000 ms; latest text remains for expanded now-playing until cleared. */
    fari_run_notice n = {0};
    assert(!fari_notice_is_active(&n, 1000U));
    assert(fari_notice_active_text(&n, 1000U)[0] == '\0');
    assert(fari_notice_active_short_text(&n, 1000U)[0] == '\0');
    assert(fari_notice_latest_text(&n)[0] == '\0');

    fari_notice_set_forms(&n, "Continuing on Gemini Flash Lite: rejected API key (HTTP 401)",
                          "Key rejected, now Gemini Flash Lite", 1000U);
    assert(n.arrived_ms == 1000U && n.expires_ms == 7000U);
    assert(fari_notice_is_active(&n, 1000U));
    assert(fari_notice_is_active(&n, 6999U));
    assert(strcmp(fari_notice_active_text(&n, 6999U),
                  "Continuing on Gemini Flash Lite: rejected API key (HTTP 401)") == 0);
    assert(strcmp(fari_notice_active_short_text(&n, 6999U), "Key rejected, now Gemini Flash Lite") == 0);
    assert(!fari_notice_is_active(&n, 7000U));
    assert(fari_notice_active_text(&n, 7000U)[0] == '\0');
    assert(fari_notice_active_short_text(&n, 7000U)[0] == '\0');
    assert(strcmp(fari_notice_latest_text(&n),
                  "Continuing on Gemini Flash Lite: rejected API key (HTTP 401)") == 0);

    /* Newer notice replaces older one and resets expiry. */
    fari_notice_set(&n, "Promotion ended on 2026-12-31", 4000U);
    assert(n.expires_ms == 10000U);
    assert(strcmp(fari_notice_active_text(&n, 9999U), "Promotion ended on 2026-12-31") == 0);
    assert(strcmp(fari_notice_active_short_text(&n, 9999U), "Promotion ended on 2026-12-31") == 0);
    assert(!fari_notice_is_active(&n, 10000U));

    /* Clear removes both active and latest run notice. */
    fari_notice_clear(&n);
    assert(!fari_notice_is_active(&n, 4000U));
    assert(fari_notice_active_text(&n, 4000U)[0] == '\0');
    assert(fari_notice_active_short_text(&n, 4000U)[0] == '\0');
    assert(fari_notice_latest_text(&n)[0] == '\0');
}

static void test_offscreen_run_notices_and_clear_on_new_run(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[128];
    snprintf(dir, sizeof dir, "/tmp/fari-ui-notice-%d", (int)getpid());
    (void)mkdir(dir, 0700);

    char sock_path[192];
    char cat_path[192];
    char pcm_path[192];
    char before_png[192];
    char after_png[192];
    char np_png[192];
    char fake_fari[192];
    char sock2_path[192];
    char load_png[192];
    snprintf(sock_path, sizeof sock_path, "%s/play.sock", dir);
    snprintf(cat_path, sizeof cat_path, "%s/cat.json", dir);
    snprintf(pcm_path, sizeof pcm_path, "%s/audio.faripcm", dir);
    snprintf(before_png, sizeof before_png, "%s/before.png", dir);
    snprintf(after_png, sizeof after_png, "%s/after.png", dir);
    snprintf(np_png, sizeof np_png, "%s/nowplaying.png", dir);
    snprintf(fake_fari, sizeof fake_fari, "%s/fake-fari.sh", dir);
    snprintf(sock2_path, sizeof sock2_path, "%s/compose.sock", dir);
    snprintf(load_png, sizeof load_png, "%s/loading.png", dir);
    unlink(sock_path);
    unlink(sock2_path);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"local:kokoro\",\"default_prep\":\"none\",\"prep_on_backend\":\"\","
          "\"items\":["
          "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro 82M\"},"
          "{\"kind\":\"route\",\"id\":\"gemini:gemini-3.8-flash-lite-tts\","
          "\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"name\":\"Gemini Flash Lite\",\"badge\":\"ZDR\"}"
          "]}\n",
          cf);
    fclose(cf);

    /* Write a 1.0 s 24 kHz mono s16le FARIPCM1 fixture file. */
    FILE *pf = fopen(pcm_path, "wb");
    assert(pf != NULL);
    uint8_t hdr[20] = {0};
    memcpy(hdr, FARI_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, 24000U);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(fwrite(hdr, 1U, sizeof hdr, pf) == sizeof hdr);
    uint8_t flen[4];
    size_t pcm_bytes = 24000U * 2U;
    uint8_t *pcm = calloc(1U, pcm_bytes);
    assert(pcm != NULL);
    write_u32_le(flen, (uint32_t)pcm_bytes);
    assert(fwrite(flen, 1U, 4U, pf) == 4U);
    assert(fwrite(pcm, 1U, pcm_bytes, pf) == pcm_bytes);
    free(pcm);
    write_u32_le(flen, 0U);
    assert(fwrite(flen, 1U, 4U, pf) == 4U);
    fclose(pf);

    /* Part A: driven offscreen playback fed notices over --status-fd. */
    int statusfd[2] = {-1, -1};
    assert(pipe(statusfd) == 0);
    char sfd_str[16];
    snprintf(sfd_str, sizeof sfd_str, "%d", statusfd[0]);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("WAYLAND_DISPLAY", "nonexistent-socket", 1);
        int in_fd = open(pcm_path, O_RDONLY);
        assert(in_fd >= 0);
        dup2(in_fd, STDIN_FILENO);
        if (in_fd > 2) {
            close(in_fd);
        }
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) {
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        close(statusfd[1]);
        execl(bin, bin, "--offscreen", "640x480", "--mode", "playback", "--control-socket", sock_path,
              "--catalog-json", cat_path, "--route", "local:kokoro", "--status-fd", sfd_str, (char *)NULL);
        _exit(127);
    }
    close(statusfd[0]);

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"notice\": \"\"") != NULL);
    assert(strstr(resp, "\"route\": \"local:kokoro\"") != NULL);

    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", before_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    const char *notice1 =
        "{\"schema\":\"fari/status-1\",\"event\":\"notice\","
        "\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"from_route\":\"local:kokoro\","
        "\"reason\":\"rejected API key (HTTP 401)\","
        "\"message\":\"Continuing on gemini:gemini-3.8-flash-lite-tts: rejected API key (HTTP 401)\","
        "\"chunk_index\":0}\n";
    assert(write(statusfd[1], notice1, strlen(notice1)) == (ssize_t)strlen(notice1));

    bool saw_notice1 = false;
    for (int i = 0; i < 50; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"notice\": \"Continuing on Gemini Flash Lite: rejected API key (HTTP 401)\"") != NULL &&
            strstr(resp, "\"notice_short\": \"Key rejected, now Gemini Flash Lite\"") != NULL) {
            saw_notice1 = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_notice1);
    assert(strstr(resp, "\"route\": \"local:kokoro\"") != NULL);

    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", after_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    /* A newer notice without route fields replaces the older one. */
    const char *notice2 =
        "{\"schema\":\"fari/status-1\",\"event\":\"notice\",\"message\":\"Promotion ended on 2026-12-31\"}\n";
    assert(write(statusfd[1], notice2, strlen(notice2)) == (ssize_t)strlen(notice2));
    close(statusfd[1]);

    bool saw_notice2 = false;
    for (int i = 0; i < 50; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"notice\": \"Promotion ended on 2026-12-31\"") != NULL) {
            saw_notice2 = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_notice2);

    assert(send_ipc(sock_path, "{\"verb\":\"expand\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", np_png);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    ush_image img_before = {0};
    ush_image img_after = {0};
    ush_image img_np = {0};
    assert(ush_image_decode_file(before_png, NULL, &img_before) == USH_OK);
    assert(ush_image_decode_file(after_png, NULL, &img_after) == USH_OK);
    assert(ush_image_decode_file(np_png, NULL, &img_np) == USH_OK);
    assert(images_differ(&img_before, &img_after));
    ush_image_deinit(&img_before);
    ush_image_deinit(&img_after);
    ush_image_deinit(&img_np);

    /* Part B: supervised run shows notice during loading and clears it when a new run starts. */
    FILE *ff = fopen(fake_fari, "w");
    assert(ff != NULL);
    fputs("#!/bin/sh\n"
          "SFD=\"\"\n"
          "while [ $# -gt 0 ]; do\n"
          "  if [ \"$1\" = \"--status-fd\" ]; then SFD=\"$2\"; shift 2; continue; fi\n"
          "  shift\n"
          "done\n"
          "if [ -n \"$SFD\" ]; then\n"
          "  printf '{\"event\":\"accepted\",\"route\":\"local:kokoro\"}\\n' >&$SFD\n"
          "  printf '{\"event\":\"notice\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"from_route\":\"local:kokoro\",\"reason\":\"network error\",\"chunk_index\":0}\\n' >&$SFD\n"
          "fi\n"
          "sleep 5\n",
          ff);
    fclose(ff);
    assert(chmod(fake_fari, 0755) == 0);

    pid_t pid2 = fork();
    assert(pid2 >= 0);
    if (pid2 == 0) {
        setenv("WAYLAND_DISPLAY", "nonexistent-socket", 1);
        setenv("FARI_BIN", fake_fari, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "640x480", "--mode", "open", "--control-socket", sock2_path, "--catalog-json",
              cat_path, "--route", "local:kokoro", (char *)NULL);
        _exit(127);
    }

    ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock2_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(send_ipc(sock2_path, "{\"verb\":\"speak\",\"text\":\"First notice run\"}\n", resp, sizeof resp));

    bool saw_load_notice = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock2_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"notice\": \"Continuing on Gemini Flash Lite: network error\"") != NULL) {
            saw_load_notice = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_load_notice);
    assert(strstr(resp, "\"job_state\": \"loading\"") != NULL);
    assert(strstr(resp, "\"route\": \"local:kokoro\"") != NULL);

    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", load_png);
    assert(send_ipc(sock2_path, req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    /* Rewrite fake fari without a notice; starting a new run clears the prior notice. */
    char fake_tmp2[256];
    snprintf(fake_tmp2, sizeof fake_tmp2, "%s.tmp", fake_fari);
    ff = fopen(fake_tmp2, "w");
    assert(ff != NULL);
    fputs("#!/bin/sh\n"
          "if [ \"$1\" = \"readings\" ]; then exit 0; fi\n"
          "SFD=\"\"\n"
          "while [ $# -gt 0 ]; do\n"
          "  if [ \"$1\" = \"--status-fd\" ]; then SFD=\"$2\"; shift 2; continue; fi\n"
          "  shift\n"
          "done\n"
          "if [ -n \"$SFD\" ]; then\n"
          "  printf '{\"event\":\"accepted\",\"route\":\"local:kokoro\"}\\n' >&$SFD\n"
          "fi\n"
          "sleep 5\n",
          ff);
    fclose(ff);
    assert(chmod(fake_tmp2, 0755) == 0);
    assert(rename(fake_tmp2, fake_fari) == 0);

    assert(send_ipc(sock2_path, "{\"verb\":\"speak\",\"text\":\"Second clean run\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"notice\": \"\"") != NULL);

    assert(send_ipc(sock2_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    assert(waitpid(pid2, &wstatus, 0) == pid2);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    unlink(before_png);
    unlink(after_png);
    unlink(np_png);
    unlink(load_png);
    unlink(fake_fari);
    unlink(pcm_path);
    unlink(cat_path);
    unlink(sock_path);
    unlink(sock2_path);
    rmdir(dir);
}

static void test_settings_snapshot_prep_entries_providers_and_cost_step(void) {
    const char *snap =
        "{"
        "\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"openrouter\","
        "\"prep_entry\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\","
        "\"prep_fallback_entry\":\"groq:qwen/qwen3.8-27b\","
        "\"prep_entries\":["
        "  {\"id\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"backend\":\"openrouter\","
        "   \"model\":\"deepseek/deepseek-v4.1-flash-1214\",\"effort\":\"lowest\","
        "   \"label\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\",\"provider\":\"OpenRouter\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"default_enabled\":true,"
        "   \"hidden\":false,\"available\":true,\"note\":\"Fast, zero retention\","
        "   \"badge\":\"ZDR\",\"effort_supported\":true,"
        "   \"pin\":{\"tag\":\"modal/fast\",\"prompt_usd_per_mtok\":0.14,\"completion_usd_per_mtok\":0.28,"
        "            \"discount\":0.5,\"set_at\":\"2026-12-19\",\"state\":\"active\"}},"
        "  {\"id\":\"claude:claude-opus-5-5#low\",\"backend\":\"claude\",\"model\":\"claude-opus-5-5\","
        "   \"effort\":\"low\",\"label\":\"Claude Opus\",\"short\":\"Opus\",\"provider\":\"Claude Code\","
        "   \"group\":\"Subscription CLI\",\"origin\":\"custom\",\"enabled\":false,\"default_enabled\":false,"
        "   \"hidden\":false,\"available\":true,\"note\":\"Direct API, metered\","
        "   \"badge\":\"\",\"effort_supported\":true,\"pin\":null}"
        "],"
        "\"settings\":{"
        "  \"prep.enabled\":{\"value\":true,\"origin\":\"settings\",\"config_value\":false},"
        "  \"prep.entry\":{\"value\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"origin\":\"config\","
        "                  \"config_value\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\"},"
        "  \"prep.fallback_entry\":{\"value\":\"groq:qwen/qwen3.8-27b\",\"origin\":\"settings\","
        "                           \"config_value\":\"\"},"
        "  \"speech.fallback_route\":{\"value\":\"gemini:gemini-3.8-flash-lite-tts\",\"origin\":\"config\","
        "                             \"config_value\":\"gemini:gemini-3.8-flash-lite-tts\"},"
        "  \"speech.local_fallback\":{\"value\":false,\"origin\":\"settings\",\"config_value\":true},"
        "  \"routing.zdr\":{\"value\":false,\"origin\":\"env\",\"config_value\":true},"
        "  \"routing.training\":{\"value\":\"allow\",\"origin\":\"cli\",\"config_value\":\"forbid\"},"
        "  \"routing.max_cost_usd\":{\"value\":0.05,\"origin\":\"settings\",\"config_value\":0.25}"
        "},"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]"
        "}";

    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(snap, &cat));
    assert(cat.prep_entry_count == 2U);
    assert(strcmp(cat.prep_entries[0].id, "openrouter:deepseek/deepseek-v4.1-flash-1214") == 0);
    assert(cat.prep_entries[0].pin.active);
    assert(strcmp(cat.prep_entries[0].pin.tag, "modal/fast") == 0);
    assert(fabs(cat.prep_entries[0].pin.discount - 0.5) < 1e-6);
    assert(strcmp(cat.prep_entries[0].pin.state, "active") == 0);
    assert(strcmp(cat.prep_entries[1].origin, "custom") == 0);
    assert(!cat.prep_entries[1].pin.active);
    assert(cat.prep_entries[0].default_enabled);
    assert(strcmp(cat.prep_entries[0].note, "Fast, zero retention") == 0);
    assert(!cat.prep_entries[1].enabled && !cat.prep_entries[1].default_enabled);
    assert(strcmp(cat.prep_entries[1].note, "Direct API, metered") == 0);
    assert(fari_prep_entry_find(&cat, "claude:claude-opus-5-5#low") == 1);
    assert(fari_prep_entry_find(&cat, "missing") == -1);

    assert(cat.settings.prep_enabled.present && cat.settings.prep_enabled.value == true);
    assert(cat.settings.prep_enabled.config_value == false);
    assert(cat.settings.prep_enabled.origin == FARI_ORIGIN_SETTINGS);
    assert(fari_setting_bool_can_reset(&cat.settings.prep_enabled));

    assert(cat.settings.prep_entry.origin == FARI_ORIGIN_CONFIG);
    assert(!fari_setting_str_can_reset(&cat.settings.prep_entry));
    assert(cat.settings.prep_fallback_entry.origin == FARI_ORIGIN_SETTINGS);
    assert(fari_setting_str_can_reset(&cat.settings.prep_fallback_entry));

    assert(cat.settings.speech_fallback_route.origin == FARI_ORIGIN_CONFIG);
    assert(strcmp(cat.settings.speech_fallback_route.value, "gemini:gemini-3.8-flash-lite-tts") == 0);
    assert(fari_setting_bool_can_reset(&cat.settings.speech_local_fallback));

    assert(cat.settings.routing_zdr.origin == FARI_ORIGIN_ENV);
    assert(fari_setting_origin_readonly(cat.settings.routing_zdr.origin));
    assert(cat.settings.routing_training.origin == FARI_ORIGIN_CLI);
    assert(cat.settings.routing_training.value == true && cat.settings.routing_training.config_value == false);
    assert(fari_setting_origin_readonly(cat.settings.routing_training.origin));
    assert(fabs(cat.settings.routing_max_cost_usd.value - 0.05) < 1e-6);
    assert(fari_setting_double_can_reset(&cat.settings.routing_max_cost_usd));

    /* Providers JSON parsing */
    const char *prov_json =
        "["
        "  {\"tag\":\"modal/fast\",\"provider_name\":\"Modal\",\"zdr\":true,"
        "   \"prompt_usd_per_mtok\":0.14,\"completion_usd_per_mtok\":0.28,\"discount\":0.5,"
        "   \"estimated_seconds\":0.48,\"throughput_tps\":220.0,\"estimated_cost_usd\":0.000238},"
        "  {\"tag\":\"deepinfra\",\"provider_name\":\"DeepInfra\",\"zdr\":true,"
        "   \"prompt_usd_per_mtok\":0.20,\"completion_usd_per_mtok\":0.40,\"discount\":0.0,"
        "   \"estimated_seconds\":0.81,\"throughput_tps\":null,\"estimated_cost_usd\":0.00034}"
        "]";
    fari_or_provider provs[4];
    size_t pcount = 0U;
    assert(fari_providers_parse_json(prov_json, provs, 4U, &pcount));
    assert(pcount == 2U);
    assert(strcmp(provs[0].tag, "modal/fast") == 0 && provs[0].has_est_seconds && provs[0].has_tps);
    assert(fabs(provs[0].discount - 0.5) < 1e-6 && fabs(provs[0].estimated_seconds - 0.48) < 1e-6);
    assert(strcmp(provs[1].tag, "deepinfra") == 0 && provs[1].has_est_seconds && !provs[1].has_tps);

    /* Enveloped fari.result/1 provider list parsing */
    const char *env_prov_json =
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":["
        "{\"tag\":\"modal/fast\",\"provider_name\":\"Modal\",\"zdr\":true,"
        "\"prompt_usd_per_mtok\":0.14,\"completion_usd_per_mtok\":0.28,\"discount\":0.5,"
        "\"estimated_seconds\":0.48,\"throughput_tps\":220.0,\"estimated_cost_usd\":0.000238}]}";
    size_t epcount = 0U;
    assert(fari_providers_parse_json(env_prov_json, provs, 4U, &epcount));
    assert(epcount == 1U && strcmp(provs[0].tag, "modal/fast") == 0);
    const char *err_prov_json =
        "{\"schema\":\"fari.result/1\",\"ok\":false,\"error\":{\"code\":\"authentication\",\"message\":\"no key\"}}";
    assert(!fari_providers_parse_json(err_prov_json, provs, 4U, &epcount));

    /* Max cost stepping: 0.01 up to 0.10, then 0.05 */
    assert(fabs(fari_cost_step(0.00, 1) - 0.01) < 1e-6);
    assert(fabs(fari_cost_step(0.09, 1) - 0.10) < 1e-6);
    assert(fabs(fari_cost_step(0.10, 1) - 0.15) < 1e-6);
    assert(fabs(fari_cost_step(0.15, -1) - 0.10) < 1e-6);
    assert(fabs(fari_cost_step(0.10, -1) - 0.09) < 1e-6);
    assert(fabs(fari_cost_step(0.01, -1) - 0.00) < 1e-6);
    assert(fabs(fari_cost_step(0.00, -1) - 0.00) < 1e-6);
}

static void test_settings_view_layouts_and_hit_testing(void) {
    const char *snap =
        "{"
        "\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"openrouter\","
        "\"prep_entry\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\","
        "\"prep_fallback_entry\":\"groq:qwen/qwen3.8-27b\","
        "\"prep_items\":["
        "  {\"backend\":\"openrouter\",\"name\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\","
        "   \"provider\":\"OpenRouter\",\"group\":\"API\",\"badge\":\"ZDR\",\"available\":true,"
        "   \"model\":\"deepseek/deepseek-v4.1-flash-1214\","
        "   \"models\":[{\"id\":\"deepseek/deepseek-v4.1-flash-1214\",\"name\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\"}]},"
        "  {\"backend\":\"claude\",\"name\":\"Claude Haiku 5.5\",\"short\":\"Haiku 5.5\","
        "   \"provider\":\"Claude Code\",\"group\":\"Subscription CLI\",\"badge\":\"\",\"available\":true,"
        "   \"model\":\"claude-haiku-5-5\","
        "   \"models\":[{\"id\":\"claude-haiku-5-5\",\"name\":\"Claude Haiku 5.5\",\"short\":\"Haiku 5.5\"}]}"
        "],"
        "\"prep_entries\":["
        "  {\"id\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"backend\":\"openrouter\","
        "   \"model\":\"deepseek/deepseek-v4.1-flash-1214\",\"effort\":\"lowest\","
        "   \"label\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\",\"provider\":\"OpenRouter\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "   \"badge\":\"ZDR\",\"effort_supported\":true,"
        "   \"pin\":{\"tag\":\"modal/fast\",\"discount\":0.5,\"state\":\"active\"}},"
        "  {\"id\":\"groq:qwen/qwen3.8-27b\",\"backend\":\"groq\",\"model\":\"qwen/qwen3.8-27b\","
        "   \"effort\":\"lowest\",\"label\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\",\"provider\":\"Groq\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":true,\"available\":true,"
        "   \"badge\":\"ZDR\",\"effort_supported\":false,\"pin\":null}"
        "],"
        "\"settings\":{"
        "  \"prep.enabled\":{\"value\":true,\"origin\":\"settings\",\"config_value\":false},"
        "  \"prep.entry\":{\"value\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"origin\":\"settings\","
        "                  \"config_value\":\"groq:qwen/qwen3.8-27b\"},"
        "  \"prep.fallback_entry\":{\"value\":\"groq:qwen/qwen3.8-27b\",\"origin\":\"settings\",\"config_value\":\"\"},"
        "  \"speech.fallback_route\":{\"value\":\"gemini:gemini-3.8-flash-lite-tts\",\"origin\":\"settings\",\"config_value\":\"\"},"
        "  \"speech.local_fallback\":{\"value\":false,\"origin\":\"settings\",\"config_value\":true},"
        "  \"routing.zdr\":{\"value\":false,\"origin\":\"settings\",\"config_value\":true},"
        "  \"routing.training\":{\"value\":\"allow\",\"origin\":\"settings\",\"config_value\":\"forbid\"},"
        "  \"routing.max_cost_usd\":{\"value\":0.05,\"origin\":\"settings\",\"config_value\":0.25}"
        "},"
        "\"items\":["
        "  {\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"},"
        "  {\"kind\":\"route\",\"id\":\"gemini:gemini-3.8-flash-lite-tts\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\","
        "   \"name\":\"Gemini Flash Lite TTS\",\"group\":\"Gemini API\",\"tier\":\"free\"}"
        "]"
        "}";

    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(snap, &cat));

    for (uint32_t si = 0U; si < (uint32_t)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        float w = (sk->metrics.select == FARI_SELECT_TALLY) ? 484.0f : 460.0f;
        float h = 420.0f;

        /* Header tabs and Back button hit test cleanly in every skin, with no Close X. */
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_PREP, true, false);
        assert(H.btn_close.w == 0.0f && H.btn_close.h == 0.0f);
        assert(H.btn_back.w > 0.0f && H.btn_back.h > 0.0f);
        fari_hit_ctx ctx = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = w,
            .height = h,
            .has_back = true,
            .settings_tab = FARI_SETTINGS_TAB_PREP,
            .catalog = &cat,
        };
        assert(fari_hit_test(&ctx, H.btn_back.x + H.btn_back.w * 0.5f, H.btn_back.y + H.btn_back.h * 0.5f).kind ==
               FARI_HIT_BTN_BACK);
        ctx.has_back = false;
        assert(fari_hit_test(&ctx, H.btn_back.x + H.btn_back.w * 0.5f, H.btn_back.y + H.btn_back.h * 0.5f).kind ==
               FARI_HIT_BTN_BACK);
        ctx.has_back = true;
        for (int t = 0; t < (int)FARI_SETTINGS_TAB_COUNT; ++t) {
            fari_hit_result r =
                fari_hit_test(&ctx, H.tabs[t].x + H.tabs[t].w * 0.5f, H.tabs[t].y + H.tabs[t].h * 0.5f);
            assert(r.kind == FARI_HIT_SETTINGS_TAB && r.item_index == t);
        }

        ctx.settings_tab = FARI_SETTINGS_TAB_OUTPUT;
        ctx.output_rows = 22U;
        fari_capture_choice_layout ch = fari_layout_capture_choice(sk, 1.0f, H.body, &cat);
        for (int32_t t = 0; t < 2; ++t) {
            fari_hit_result then = fari_hit_test(&ctx, ch.segs[t].x + 9.0f, ch.segs[t].y + 9.0f);
            assert(then.kind == FARI_HIT_SETTINGS_CAPTURE_THEN && then.item_index == t);
            /* Where a further capture goes only matters while captures go to the box. */
            fari_hit_result next = fari_hit_test(&ctx, ch.next_segs[t].x + 9.0f, ch.next_segs[t].y + 9.0f);
            assert(next.kind == FARI_HIT_SETTINGS_CAPTURE_NEXT && next.item_index == t);
            fari_setting_str was = cat.settings.region_then;
            snprintf(cat.settings.region_then.value, sizeof cat.settings.region_then.value, "read");
            assert(fari_hit_test(&ctx, ch.next_segs[t].x + 9.0f, ch.next_segs[t].y + 9.0f).kind == FARI_HIT_NONE);
            cat.settings.region_then = was;
        }
        assert(fari_hit_test(&ctx, ch.reader_btn.x + 5.0f, ch.reader_btn.y + 5.0f).kind == FARI_HIT_NONE);
        ctx.reader_button = true;
        assert(fari_hit_test(&ctx, ch.reader_btn.x + 5.0f, ch.reader_btn.y + 5.0f).kind == FARI_HIT_SETTINGS_TEXT_READER);
        assert(ch.next_segs[0].y > ch.segs[0].y + ch.segs[0].h && ch.reader_btn.y > ch.next_segs[0].y + ch.next_segs[0].h);
        assert(ch.outputs.y > ch.reader_note.y + ch.reader_note.h);
        assert(ch.outputs.y >= ch.segs[0].y + ch.segs[0].h && ch.outputs.y + ch.outputs.h <= H.body.y + H.body.h + 0.1f);
        fari_sink_layout sinks = fari_layout_sinks(ch.outputs, 1.0f, ctx.output_rows, 0.0f);
        float sx = sinks.list.x + 30.0f;
        float sy = sinks.list.y + 5.0f;
        assert(fari_hit_test(&ctx, sx, sy).kind == FARI_HIT_SETTINGS_OUTPUT);
        assert(fari_hit_test(&ctx, sx, sy).item_index == 0);
        assert(fari_hit_test(&ctx, sx, sy - 10.0f).kind == FARI_HIT_NONE);
        ctx.settings_scroll = 9999.0f;
        assert(fari_hit_test(&ctx, sx, sinks.list.y + sinks.list.h - 4.0f).item_index == 21);
        ctx.settings_scroll = 0.0f;
        ctx.settings_tab = FARI_SETTINGS_TAB_PREP;

        /* Prep tab: switch, reset, row select, chevron detail, hidden unhide, add button. */
        fari_settings_prep_layout P = fari_layout_settings_prep(sk, 1.0f, H.body, &cat, false);
        assert(P.visible_count == 1U && P.hidden_count == 1U);
        assert(fari_hit_test(&ctx, P.sw_reset.x + 4.0f, P.sw_reset.y + 4.0f).kind == FARI_HIT_SETTINGS_RESET);
        assert(fari_hit_test(&ctx, P.sw_row.x + 12.0f, P.sw_row.y + P.sw_row.h * 0.5f).kind ==
               FARI_HIT_SETTINGS_PREP_ENABLED);
        assert(fari_hit_test(&ctx, P.list.x + 40.0f, P.list.y + P.row_h * 0.5f).kind ==
               FARI_HIT_SETTINGS_ENTRY_SELECT);
        assert(fari_hit_test(&ctx, P.list.x + P.list.w - 4.0f, P.list.y + P.row_h * 0.5f).kind ==
               FARI_HIT_SETTINGS_ENTRY_DETAIL);
        assert(fari_hit_test(&ctx, P.btn_add.x + 12.0f, P.btn_add.y + 8.0f).kind == FARI_HIT_SETTINGS_ADD_MODEL);
        assert(fari_hit_test(&ctx, P.btn_hidden.x + 12.0f, P.btn_hidden.y + 8.0f).kind ==
               FARI_HIT_SETTINGS_SHOW_HIDDEN);

        /* Prep detail: drill-down has Back and no Close X; provider list grows with body.h without collision. */
        ctx.settings_sub = FARI_SETTINGS_SUB_ENTRY;
        ctx.settings_entry_idx = 0;
        ctx.settings_prov_count = 2U;
        fari_settings_header_layout Hd =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_PREP, true, true);
        assert(Hd.btn_close.w == 0.0f && Hd.btn_close.h == 0.0f);
        assert(Hd.btn_back.w > 0.0f && Hd.btn_back.h > 0.0f);
        assert(fari_hit_test(&ctx, Hd.btn_back.x + Hd.btn_back.w * 0.5f, Hd.btn_back.y + Hd.btn_back.h * 0.5f).kind ==
               FARI_HIT_BTN_BACK);
        fari_settings_entry_layout E = fari_layout_settings_entry(sk, 1.0f, Hd.body, &cat, 0, 2U);
        assert(E.has_providers && !E.is_custom);
        assert(E.prov_note.y >= E.prov_list.y + E.prov_list.h);
        assert(E.effort_group.y >= E.prov_note.y + E.prov_note.h);
        assert(E.effort_segs[0].y >= E.effort_group.y + E.effort_group.h);
        assert(E.sw_enabled.y >= E.effort_segs[0].y + E.effort_segs[0].h);
        assert(E.sw_fallback.y >= E.sw_enabled.y + E.sw_enabled.h);
        assert(E.sw_hide.y >= E.sw_fallback.y + E.sw_fallback.h);
        assert(E.sw_hide.y + E.sw_hide.h <= Hd.body.y + Hd.body.h + 0.5f);

        fari_settings_header_layout Hd_tall =
            fari_layout_settings_header(sk, 1.0f, w, 560.0f, FARI_SETTINGS_TAB_PREP, true, true);
        fari_settings_entry_layout E_tall = fari_layout_settings_entry(sk, 1.0f, Hd_tall.body, &cat, 0, 10U);
        assert(fabsf((E_tall.prov_list.h - E.prov_list.h) - (Hd_tall.body.h - Hd.body.h)) < 0.01f);
        assert(E_tall.prov_list.h >= 6.5f * E_tall.prov_row_h);
        assert(E_tall.prov_note.y >= E_tall.prov_list.y + E_tall.prov_list.h);
        assert(E_tall.effort_group.y >= E_tall.prov_note.y + E_tall.prov_note.h);
        assert(E_tall.effort_segs[0].y >= E_tall.effort_group.y + E_tall.effort_group.h);
        assert(E_tall.sw_enabled.y >= E_tall.effort_segs[0].y + E_tall.effort_segs[0].h);
        assert(E_tall.sw_fallback.y >= E_tall.sw_enabled.y + E_tall.sw_enabled.h);
        assert(E_tall.sw_hide.y >= E_tall.sw_fallback.y + E_tall.sw_fallback.h);
        assert(E_tall.sw_hide.y + E_tall.sw_hide.h <= Hd_tall.body.y + Hd_tall.body.h + 0.5f);

        fari_settings_header_layout Hd_600 =
            fari_layout_settings_header(sk, 1.0f, w, 600.0f, FARI_SETTINGS_TAB_PREP, true, true);
        fari_settings_entry_layout E_600 = fari_layout_settings_entry(sk, 1.0f, Hd_600.body, &cat, 0, 10U);
        assert(fabsf((E_600.prov_list.h - E.prov_list.h) - (Hd_600.body.h - Hd.body.h)) < 0.01f);
        assert(E_600.prov_list.h >= 7.5f * E_600.prov_row_h);

        fari_settings_header_layout Hd_tiny =
            fari_layout_settings_header(sk, 1.0f, w, 240.0f, FARI_SETTINGS_TAB_PREP, true, true);
        fari_settings_entry_layout E_tiny = fari_layout_settings_entry(sk, 1.0f, Hd_tiny.body, &cat, 0, 10U);
        assert(fabsf(E_tiny.prov_list.h - 44.0f) < 0.01f);
        fari_hit_result hp = fari_hit_test(&ctx, E.prov_list.x + 30.0f, E.prov_list.y + E.prov_row_h * 0.5f);
        assert(hp.kind == FARI_HIT_SETTINGS_PROVIDER && hp.item_index == 0);
        hp = fari_hit_test(&ctx, E.prov_list.x + 30.0f, E.prov_list.y + E.prov_row_h * 2.5f);
        assert(hp.kind == FARI_HIT_SETTINGS_PROVIDER && hp.item_index == -1);
        hp = fari_hit_test(&ctx, E.effort_segs[1].x + 8.0f, E.effort_segs[1].y + 8.0f);
        assert(hp.kind == FARI_HIT_SETTINGS_EFFORT && hp.item_index == 1);
        assert(fari_hit_test(&ctx, E.sw_enabled.x + 20.0f, E.sw_enabled.y + 8.0f).kind ==
               FARI_HIT_SETTINGS_ENTRY_ENABLED);
        assert(fari_hit_test(&ctx, E.sw_fallback.x + 20.0f, E.sw_fallback.y + 8.0f).kind ==
               FARI_HIT_SETTINGS_USE_FALLBACK);
        assert(fari_hit_test(&ctx, E.sw_hide.x + 20.0f, E.sw_hide.y + 8.0f).kind == FARI_HIT_SETTINGS_HIDE_ENTRY);

        /* Add model: 9 backends laid out in 3 columns with model_input ALWAYS enabled for API backends. */
        fari_route_catalog add_cat = {0};
        const char *be_ids[9] = {"openrouter", "groq", "gemini", "openai", "antigravity",
                                 "codex", "claude", "pi", "opencode"};
        for (size_t bi = 0U; bi < 9U; ++bi) {
            snprintf(add_cat.prep_items[bi].backend, sizeof add_cat.prep_items[bi].backend, "%s", be_ids[bi]);
            snprintf(add_cat.prep_items[bi].provider, sizeof add_cat.prep_items[bi].provider, "%s", be_ids[bi]);
            snprintf(add_cat.prep_items[bi].group, sizeof add_cat.prep_items[bi].group, "%s",
                     bi < 4U ? "API" : "Subscription CLI");
            add_cat.prep_items[bi].available = true;
            add_cat.prep_items[bi].model_count = 2U;
        }
        add_cat.prep_count = 9U;
        fari_settings_add_layout A = fari_layout_settings_add(sk, 1.0f, Hd.body, &add_cat, 0);
        assert(A.avail_count == 9U);
        assert(A.backend_cols == 3U);
        assert(A.model_input.w > 80.0f && A.model_input.h >= 24.0f);
        assert(A.model_list.y >= A.model_input.y + A.model_input.h);
        fari_hit_ctx actx = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = w,
            .height = h,
            .settings_tab = FARI_SETTINGS_TAB_PREP,
            .settings_sub = FARI_SETTINGS_SUB_ADD,
            .settings_add_backend = 0,
            .catalog = &add_cat,
        };
        assert(fari_hit_test(&actx, A.model_input.x + 20.0f, A.model_input.y + 10.0f).kind ==
               FARI_HIT_SETTINGS_ADD_MODEL_INPUT);
        fari_hit_result hb = fari_hit_test(&actx, A.backend_list.x + A.backend_list.w - 20.0f,
                                           A.backend_list.y + A.backend_list.h - 10.0f);
        assert(hb.kind == FARI_HIT_SETTINGS_ADD_BACKEND && hb.item_index == 8); /* opencode reachable! */

        /* Speech tab: route chip, fallback picker (None + cloud routes), Kokoro switch + reset. */
        ctx.settings_tab = FARI_SETTINGS_TAB_SPEECH;
        ctx.settings_sub = FARI_SETTINGS_SUB_NONE;
        fari_settings_header_layout Hs =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_SPEECH, true, false);
        fari_settings_speech_layout S = fari_layout_settings_speech(sk, 1.0f, Hs.body, &cat);
        assert(S.cloud_count == 1U);
        assert(fari_hit_test(&ctx, S.route_reset.x + 4.0f, S.route_reset.y + 4.0f).kind == FARI_HIT_SETTINGS_RESET);
        assert(fari_hit_test(&ctx, S.route_chip.x + 20.0f, S.route_chip.y + 12.0f).kind ==
               FARI_HIT_SETTINGS_FALLBACK_ROUTE);
        assert(fari_hit_test(&ctx, S.kokoro_row.x + 20.0f, S.kokoro_row.y + 12.0f).kind ==
               FARI_HIT_SETTINGS_LOCAL_FALLBACK);
        ctx.settings_fallback_open = true;
        fari_hit_result hf0 = fari_hit_test(&ctx, S.picker_list.x + 20.0f, S.picker_list.y + S.picker_row_h * 0.5f);
        assert(hf0.kind == FARI_HIT_SETTINGS_FALLBACK_ITEM && hf0.item_index == -1);
        fari_hit_result hf1 = fari_hit_test(&ctx, S.picker_list.x + 20.0f, S.picker_list.y + S.picker_row_h * 1.5f);
        assert(hf1.kind == FARI_HIT_SETTINGS_FALLBACK_ITEM && hf1.item_index == 1);
        ctx.settings_fallback_open = false;

        /* Privacy tab: ZDR, Training, Cost stepper +/- and reset. */
        ctx.settings_tab = FARI_SETTINGS_TAB_PRIVACY;
        fari_settings_header_layout Hv =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_PRIVACY, true, false);
        fari_settings_privacy_layout V = fari_layout_settings_privacy(sk, 1.0f, Hv.body, &cat);
        assert(fari_hit_test(&ctx, V.zdr_row.x + 20.0f, V.zdr_row.y + 10.0f).kind == FARI_HIT_SETTINGS_ZDR);
        assert(fari_hit_test(&ctx, V.training_row.x + 20.0f, V.training_row.y + 10.0f).kind ==
               FARI_HIT_SETTINGS_TRAINING);
        assert(fari_hit_test(&ctx, V.cost_dec.x + 6.0f, V.cost_dec.y + 6.0f).kind == FARI_HIT_SETTINGS_COST_DEC);
        assert(fari_hit_test(&ctx, V.cost_inc.x + 6.0f, V.cost_inc.y + 6.0f).kind == FARI_HIT_SETTINGS_COST_INC);
        assert(fari_hit_test(&ctx, V.cost_reset.x + 4.0f, V.cost_reset.y + 4.0f).kind == FARI_HIT_SETTINGS_RESET);
    }

    /* Glass drill-in header title and subtitle match Liquid's vertical spacing. */
    const fari_skin *glass = fari_skin_get(FARI_SKIN_GLASS);
    const fari_skin *liquid = fari_skin_get(FARI_SKIN_LIQUID);
    fari_settings_header_layout hg =
        fari_layout_settings_header(glass, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_PREP, false, true);
    fari_settings_header_layout hl =
        fari_layout_settings_header(liquid, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_PREP, false, true);
    assert(hg.body.y >= hg.subtitle.y + hg.subtitle.h);
    float glass_gap = (hg.subtitle.y + hg.subtitle.h * 0.5f) - (hg.title.y + hg.title.h * 0.5f) -
                      0.5f * (glass->type.title.size + glass->type.row_sub.size);
    float liquid_gap = (hl.subtitle.y + hl.subtitle.h * 0.5f) - (hl.title.y + hl.title.h * 0.5f) -
                       0.5f * (liquid->type.title.size + liquid->type.row_sub.size);
    assert(glass_gap >= 5.0f && fabsf(glass_gap - liquid_gap) <= 0.5f);
}

static void test_offscreen_settings_ipc_writes_resets_and_provider_pins(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[128];
    snprintf(dir, sizeof dir, "/tmp/fari-ui-settings-ipc-%d", (int)getpid());
    (void)mkdir(dir, 0700);

    char sock_path[192];
    char cache_home[192];
    char cache_fari[224];
    char cat_path[256];
    char shim_path[192];
    char log_path[192];
    char png_path[192];
    snprintf(sock_path, sizeof sock_path, "%s/settings.sock", dir);
    snprintf(cache_home, sizeof cache_home, "%s/cache", dir);
    snprintf(cache_fari, sizeof cache_fari, "%s/fari", cache_home);
    snprintf(cat_path, sizeof cat_path, "%s/ui-catalog.json", cache_fari);
    snprintf(shim_path, sizeof shim_path, "%s/fake-fari.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/cli.log", dir);
    snprintf(png_path, sizeof png_path, "%s/detail.png", dir);
    (void)mkdir(cache_home, 0700);
    (void)mkdir(cache_fari, 0700);
    unlink(sock_path);
    unlink(log_path);

    const char *cat_json =
        "{"
        "\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"openrouter\","
        "\"prep_on_backend\":\"openrouter\","
        "\"prep_default_backend\":\"openrouter\","
        "\"prep_default_model\":\"deepseek/deepseek-v4.1-flash-1214\","
        "\"prep_entry\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\","
        "\"prep_fallback_entry\":\"groq:qwen/qwen3.8-27b\","
        "\"prep_entries\":["
        "  {\"id\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"backend\":\"openrouter\","
        "   \"model\":\"deepseek/deepseek-v4.1-flash-1214\",\"effort\":\"lowest\","
        "   \"label\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\",\"provider\":\"OpenRouter\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "   \"badge\":\"ZDR\",\"effort_supported\":true,\"pin\":null},"
        "  {\"id\":\"groq:qwen/qwen3.8-27b\",\"backend\":\"groq\",\"model\":\"qwen/qwen3.8-27b\","
        "   \"effort\":\"lowest\",\"label\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\",\"provider\":\"Groq\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "   \"badge\":\"ZDR\",\"effort_supported\":false,\"pin\":null}"
        "],"
        "\"settings\":{"
        "  \"prep.enabled\":{\"value\":false,\"origin\":\"config\",\"config_value\":false},"
        "  \"prep.entry\":{\"value\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"origin\":\"config\","
        "                  \"config_value\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\"},"
        "  \"prep.fallback_entry\":{\"value\":\"groq:qwen/qwen3.8-27b\",\"origin\":\"default\",\"config_value\":\"\"},"
        "  \"speech.fallback_route\":{\"value\":\"gemini:gemini-3.8-flash-lite-tts\",\"origin\":\"config\","
        "                             \"config_value\":\"gemini:gemini-3.8-flash-lite-tts\"},"
        "  \"speech.local_fallback\":{\"value\":false,\"origin\":\"settings\",\"config_value\":true},"
        "  \"routing.zdr\":{\"value\":true,\"origin\":\"default\",\"config_value\":true},"
        "  \"routing.training\":{\"value\":\"forbid\",\"origin\":\"config\",\"config_value\":\"forbid\"},"
        "  \"routing.max_cost_usd\":{\"value\":0.25,\"origin\":\"default\",\"config_value\":0.25}"
        "},"
        "\"items\":["
        "  {\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro 82M\"},"
        "  {\"kind\":\"route\",\"id\":\"gemini:gemini-3.8-flash-lite-tts\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\","
        "   \"name\":\"Gemini 3.8 Flash Lite TTS\",\"group\":\"Gemini API\",\"tier\":\"free\"}"
        "]"
        "}\n";
    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs(cat_json, cf);
    fclose(cf);

    FILE *sf = fopen(shim_path, "w");
    assert(sf != NULL);
    fprintf(sf,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "  exit 0\n"
            "fi\n"
            "if [ \"$1\" = \"prep\" ] && [ \"$2\" = \"providers\" ]; then\n"
            "  printf '[{\"tag\":\"modal/fast\",\"provider_name\":\"Modal\",\"zdr\":true,"
            "\"prompt_usd_per_mtok\":0.14,\"completion_usd_per_mtok\":0.28,\"discount\":0.5,"
            "\"estimated_seconds\":0.5,\"throughput_tps\":220.0,\"estimated_cost_usd\":0.00024},"
            "{\"tag\":\"deepinfra\",\"provider_name\":\"DeepInfra\",\"zdr\":true,"
            "\"prompt_usd_per_mtok\":0.20,\"completion_usd_per_mtok\":0.40,\"discount\":0.0,"
            "\"estimated_seconds\":0.8,\"throughput_tps\":140.0,\"estimated_cost_usd\":0.00034}]\\n'\n"
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
            log_path, cat_path);
    fclose(sf);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("WAYLAND_DISPLAY", "nonexistent-socket", 1);
        setenv("FARI_BIN", shim_path, 1);
        setenv("XDG_CACHE_HOME", cache_home, 1);
        unsetenv("FARI_UI_CATALOG_JSON");
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "800x640", "--mode", "settings", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"mode\": \"settings\"") != NULL);
    assert(strstr(resp, "\"settings_tab\": \"appearance\"") != NULL);

    /* Visit each tab and confirm status reports the tab and fixed 420px card height. */
    const char *tabs[] = {"appearance", "prep", "speech", "privacy", "storage", "output"};
    for (int i = 0; i < FARI_SETTINGS_TAB_COUNT; ++i) {
        char req[128];
        snprintf(req, sizeof req, "{\"verb\":\"settings\",\"arg\":\"%s\"}\n", tabs[i]);
        assert(send_ipc(sock_path, req, resp, sizeof resp));
        char expect[64];
        snprintf(expect, sizeof expect, "\"settings_tab\": \"%s\"", tabs[i]);
        assert(strstr(resp, expect) != NULL);
        assert(strstr(resp, "\"height\": 420") != NULL);
    }

    /* Toggle a switch (prep.enabled), reset a changed value (speech.local_fallback), select a prep entry. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_set\",\"arg\":\"prep.enabled\",\"value\":\"true\"}\n", resp,
                    sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"settings_unset\",\"arg\":\"speech.local_fallback\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path,
                    "{\"verb\":\"settings_set\",\"arg\":\"prep.entry\",\"value\":\"groq:qwen/qwen3.8-27b\"}\n", resp,
                    sizeof resp));

    /* Open entry detail for an OpenRouter model; wait for async providers fetch, then pin and unpin. */
    assert(send_ipc(sock_path,
                    "{\"verb\":\"settings_open_entry\",\"arg\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\"}\n",
                    resp, sizeof resp));
    assert(strstr(resp, "\"settings_tab\": \"prep\"") != NULL);
    assert(strstr(resp, "\"settings_sub\": \"openrouter:deepseek/deepseek-v4.1-flash-1214\"") != NULL);

    bool providers_ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"settings_providers_state\": \"ready\"") != NULL &&
            strstr(resp, "\"settings_providers_count\": 2") != NULL) {
            providers_ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(providers_ready);

    assert(send_ipc(sock_path,
                    "{\"verb\":\"settings_pin\",\"arg\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\","
                    "\"value\":\"modal/fast\"}\n",
                    resp, sizeof resp));
    char dump_req[256];
    snprintf(dump_req, sizeof dump_req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_path);
    assert(send_ipc(sock_path, dump_req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path,
                    "{\"verb\":\"settings_unpin\",\"arg\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\"}\n", resp,
                    sizeof resp));

    /* Wait for all CLI commands + follow-up snapshot refresh to be logged. */
    bool saw_all = false;
    for (int i = 0; i < 150; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char lbuf[4096] = "";
            size_t lg = fread(lbuf, 1U, sizeof lbuf - 1U, lf);
            fclose(lf);
            lbuf[lg] = '\0';
            if (strstr(lbuf, "prep unpin openrouter:deepseek/deepseek-v4.1-flash-1214\n") != NULL &&
                strstr(lbuf, "settings snapshot\n") != NULL) {
                saw_all = true;
                break;
            }
        }
        sleep_ms(20);
    }
    assert(saw_all);

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    FILE *lf = fopen(log_path, "r");
    assert(lf != NULL);
    char log_buf[4096] = "";
    size_t got = fread(log_buf, 1U, sizeof log_buf - 1U, lf);
    fclose(lf);
    log_buf[got] = '\0';
    assert(strstr(log_buf, "settings set prep.enabled true\n") != NULL);
    assert(strstr(log_buf, "settings unset speech.local_fallback\n") != NULL);
    assert(strstr(log_buf, "settings set prep.entry groq:qwen/qwen3.8-27b\n") != NULL);
    assert(strstr(log_buf, "prep providers deepseek/deepseek-v4.1-flash-1214 --json\n") != NULL);
    assert(strstr(log_buf, "prep pin openrouter:deepseek/deepseek-v4.1-flash-1214 modal/fast\n") != NULL);
    assert(strstr(log_buf, "prep unpin openrouter:deepseek/deepseek-v4.1-flash-1214\n") != NULL);

    ush_image img = {0};
    assert(ush_image_decode_file(png_path, NULL, &img) == USH_OK);
    assert(img.width == 800U && img.height == 640U);
    ush_image_deinit(&img);

    unlink(png_path);
    unlink(log_path);
    unlink(shim_path);
    unlink(cat_path);
    unlink(sock_path);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(dir);
}

static size_t count_occurrences(const char *hay, const char *needle) {
    size_t n = 0U;
    size_t nlen = strlen(needle);
    if (nlen == 0U) {
        return 0U;
    }
    const char *p = hay;
    while ((p = strstr(p, needle)) != NULL) {
        ++n;
        p += nlen;
    }
    return n;
}

static void test_ipc_open_prep_override_survives_refresh_and_does_not_persist(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }

    char root[] = "/tmp/fari-ipc-prep-XXXXXX";
    assert(mkdtemp(root) != NULL);

    char cache_home[128];
    char cache_fari[144];
    char state_home[128];
    char state_fari[144];
    char cache_file[180];
    char state_file[180];
    char shim_path[180];
    char log_path[180];
    char sock_path[180];

    snprintf(cache_home, sizeof cache_home, "%s/cache", root);
    snprintf(cache_fari, sizeof cache_fari, "%s/cache/fari", root);
    snprintf(state_home, sizeof state_home, "%s/state", root);
    snprintf(state_fari, sizeof state_fari, "%s/state/fari", root);
    assert(mkdir(cache_home, 0755) == 0);
    assert(mkdir(cache_fari, 0755) == 0);
    assert(mkdir(state_home, 0755) == 0);
    assert(mkdir(state_fari, 0755) == 0);

    snprintf(cache_file, sizeof cache_file, "%s/ui-catalog.json", cache_fari);
    snprintf(state_file, sizeof state_file, "%s/ui-state.json", state_fari);
    snprintf(log_path, sizeof log_path, "%s/fari-argv.log", root);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", root);
    snprintf(sock_path, sizeof sock_path, "%s/ipc-prep.sock", root);

    const char *snap_json =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"openrouter\",\"prep_on_backend\":\"openrouter\","
        "\"prep_default_backend\":\"openrouter\",\"prep_default_model\":\"deepseek/flash\","
        "\"prep_entry\":\"openrouter:deepseek/flash\","
        "\"settings\":{\"prep.enabled\":{\"value\":true,\"origin\":\"config\",\"config_value\":true},"
        "\"routing.zdr\":{\"value\":true,\"origin\":\"default\",\"config_value\":true}},"
        "\"prep_items\":["
        "{\"backend\":\"openrouter\",\"name\":\"DeepSeek Flash\",\"short\":\"DS Flash\","
        "\"provider\":\"OpenRouter\",\"group\":\"API\",\"badge\":\"ZDR\",\"available\":true,"
        "\"model\":\"deepseek/flash\",\"models\":[{\"id\":\"deepseek/flash\",\"name\":\"DeepSeek Flash\",\"short\":\"DS Flash\"}]},"
        "{\"backend\":\"groq\",\"name\":\"Qwen 3.8 27B\",\"short\":\"Qwen 3.8\","
        "\"provider\":\"Groq\",\"group\":\"API\",\"badge\":\"\",\"available\":false,"
        "\"reason\":\"needs GROQ_API_KEY\",\"model\":\"qwen/qwen3.8-27b\",\"models\":[]}"
        "],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";
    FILE *cf = fopen(cache_file, "w");
    assert(cf != NULL);
    fputs(snap_json, cf);
    fclose(cf);

    FILE *sh = fopen(shim_path, "w");
    assert(sh != NULL);
    fprintf(sh,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "fi\n",
            log_path, cache_file);
    fclose(sh);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("XDG_CACHE_HOME", cache_home, 1);
        setenv("XDG_STATE_HOME", state_home, 1);
        setenv("XDG_RUNTIME_DIR", root, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--no-window", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(15);
    }
    assert(ready);
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"openrouter\"") != NULL);

    /* 1. IPC open with prep: "none" disables prep and survives a background catalog refresh. */
    assert(send_ipc(sock_path, "{\"verb\": \"open\", \"prep\": \"none\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": false") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"settings_set\", \"arg\": \"routing.zdr\", \"value\": \"false\"}\n", resp,
                    sizeof resp));
    bool refreshed = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char buf[4096] = "";
            size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
            fclose(lf);
            buf[got] = '\0';
            if (count_occurrences(buf, "settings snapshot\n") >= 1U) {
                refreshed = true;
                break;
            }
        }
        sleep_ms(15);
    }
    assert(refreshed);
    sleep_ms(40);
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": false") != NULL);

    /* 2. IPC open with an unavailable backend ("groq") survives a background catalog refresh. */
    assert(send_ipc(sock_path, "{\"verb\": \"open\", \"prep\": \"groq\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"groq\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"settings_set\", \"arg\": \"routing.zdr\", \"value\": \"true\"}\n", resp,
                    sizeof resp));
    refreshed = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char buf[4096] = "";
            size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
            fclose(lf);
            buf[got] = '\0';
            if (count_occurrences(buf, "settings snapshot\n") >= 2U) {
                refreshed = true;
                break;
            }
        }
        sleep_ms(15);
    }
    assert(refreshed);
    sleep_ms(40);
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"groq\"") != NULL);

    /* 3. IPC open with a backend absent from the snapshot ("unlisted") also survives refresh. */
    assert(send_ipc(sock_path, "{\"verb\": \"open\", \"prep\": \"unlisted\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"unlisted\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"settings_set\", \"arg\": \"routing.zdr\", \"value\": \"false\"}\n", resp,
                    sizeof resp));
    refreshed = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char buf[4096] = "";
            size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
            fclose(lf);
            buf[got] = '\0';
            if (count_occurrences(buf, "settings snapshot\n") >= 3U) {
                refreshed = true;
                break;
            }
        }
        sleep_ms(15);
    }
    assert(refreshed);
    sleep_ms(40);
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"prep_enabled\": true") != NULL);
    assert(strstr(resp, "\"prep_backend\": \"unlisted\"") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    /* Never persisted to settings or ui-state. */
    FILE *lf = fopen(log_path, "r");
    assert(lf != NULL);
    char log_buf[4096] = "";
    size_t got = fread(log_buf, 1U, sizeof log_buf - 1U, lf);
    fclose(lf);
    log_buf[got] = '\0';
    assert(strstr(log_buf, "settings set prep.") == NULL);
    assert(strstr(log_buf, "settings unset prep.") == NULL);
    assert(access(state_file, F_OK) != 0);

    unlink(sock_path);
    unlink(log_path);
    unlink(shim_path);
    unlink(cache_file);
    rmdir(state_fari);
    rmdir(state_home);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(root);
}

static void test_settings_privacy_keys_parsing_and_layout(void) {
    const char *snap =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"keys\":["
        "{\"host\":\"openrouter.ai\",\"provider\":\"openrouter\",\"tier\":\"paid\","
        "\"source\":\"env:OPENROUTER_API_KEY\",\"source_kind\":\"env\",\"fingerprint_short\":\"088518ab\","
        "\"secret\":\"sk-or-secret-value\",\"warning\":\"env shadows keyring\","
        "\"fingerprint\":\"sha256:0123456789abcdef\",\"configured\":true,"
        "\"capabilities\":[],\"missing_permissions\":[],\"disabled_features\":[],\"allowance\":null},"
        "{\"host\":\"generativelanguage.googleapis.com\",\"provider\":\"gemini\",\"tier\":\"free\","
        "\"source\":\"authinfo:generativelanguage.googleapis.com\",\"source_kind\":\"authinfo\","
        "\"fingerprint_short\":\"d6639b11\",\"configured\":true,"
        "\"capabilities\":[],\"missing_permissions\":[],\"disabled_features\":[],\"allowance\":null},"
        "{\"host\":\"api.elevenlabs.io\",\"provider\":\"elevenlabs\",\"tier\":\"free\","
        "\"source\":\"pass:api/elevenlabs\",\"source_kind\":\"pass\","
        "\"fingerprint_short\":\"12345678\",\"configured\":true,"
        "\"capabilities\":[\"tts\",\"sfx\"],"
        "\"missing_permissions\":[\"voices_read\"],\"disabled_features\":[\"voices_read\"],"
        "\"allowance\":{\"character_count\":0,\"character_limit\":10000,\"remaining\":10000}},"
        "{\"host\":\"api.groq.com\",\"provider\":\"groq\",\"tier\":\"paid\","
        "\"source\":\"env:GROQ_API_KEY\",\"source_kind\":\"env\",\"configured\":true,"
        "\"capabilities\":[],\"missing_permissions\":[],\"disabled_features\":[],\"allowance\":null},"
        "{\"host\":\"api.openai.com\",\"provider\":\"openai\",\"tier\":\"paid\","
        "\"source\":\"env:OPENAI_API_KEY\",\"source_kind\":\"env\",\"configured\":true,"
        "\"capabilities\":[],\"missing_permissions\":[\"models_read\"],\"disabled_features\":[\"models\"],"
        "\"allowance\":{\"character_count\":500,\"character_limit\":10000,\"remaining\":9500}},"
        "{\"host\":\"extra.example.com\",\"provider\":\"elevenlabs\",\"tier\":\"paid\","
        "\"source\":\"pass:extra\",\"configured\":true,"
        "\"capabilities\":[],\"missing_permissions\":[],\"disabled_features\":[],\"allowance\":null}"
        "],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";

    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(snap, &cat));
    assert(cat.key_count == 6U);

    char can_do[96] = "";
    char allow[32] = "";
    char note[160] = "";

    /* OpenRouter: empty capabilities -> default "prep speech"; no training warning. */
    assert(strcmp(cat.keys[0].host, "openrouter.ai") == 0);
    assert(strcmp(cat.keys[0].tier, "paid") == 0);
    assert(!fari_key_may_train(&cat.keys[0]));
    fari_key_format_can_do(&cat, &cat.keys[0], can_do, sizeof can_do);
    assert(strcmp(can_do, "prep speech") == 0);
    fari_key_format_allowance(&cat.keys[0], allow, sizeof allow);
    assert(allow[0] == '\0');
    fari_key_format_note(&cat.keys[0], false, note, sizeof note);
    assert(note[0] == '\0');

    /* Gemini free: triggers may train warning tag. */
    assert(fari_key_may_train(&cat.keys[1]));
    fari_key_format_can_do(&cat, &cat.keys[1], can_do, sizeof can_do);
    assert(strcmp(can_do, "prep speech") == 0);

    /* ElevenLabs free with tts+sfx, allowance 10k left, and missing voices_read note. */
    assert(!fari_key_may_train(&cat.keys[2]));
    assert(fari_key_has_capability(&cat.keys[2], "sfx"));
    assert(fari_catalog_find_key_with_capability(&cat, "sfx") == &cat.keys[2]);
    fari_key_format_can_do(&cat, &cat.keys[2], can_do, sizeof can_do);
    assert(strcmp(can_do, "speech sfx") == 0);
    fari_key_format_allowance(&cat.keys[2], allow, sizeof allow);
    assert(strcmp(allow, "10k left") == 0);
    fari_key_format_note(&cat.keys[2], false, note, sizeof note);
    assert(strcmp(note, "Missing: voices_read") == 0);
    fari_key_format_note(&cat.keys[2], true, note, sizeof note);
    assert(strcmp(note, "missing: voices_read") == 0);

    /* Groq: empty capabilities -> default "prep". */
    fari_key_format_can_do(&cat, &cat.keys[3], can_do, sizeof can_do);
    assert(strcmp(can_do, "prep") == 0);

    /* OpenAI: 9.5k left allowance and distinct missing/disabled note. */
    fari_key_format_allowance(&cat.keys[4], allow, sizeof allow);
    assert(strcmp(allow, "9.5k left") == 0);
    fari_key_format_note(&cat.keys[4], false, note, sizeof note);
    assert(strcmp(note, "Missing: models_read; disabled: models") == 0);

    /* ElevenLabs empty capabilities -> default "speech". */
    fari_key_format_can_do(&cat, &cat.keys[5], can_do, sizeof can_do);
    assert(strcmp(can_do, "speech") == 0);

    /* Backward-compatible fallback for tier_applicable when omitted from older snapshots. */
    assert(!cat.keys[0].tier_applicable && cat.keys[0].available_tier_count == 0U); /* OpenRouter */
    assert(cat.keys[1].tier_applicable && cat.keys[1].available_tier_count == 2U);  /* Gemini */
    assert(cat.keys[2].tier_applicable && cat.keys[2].available_tier_count == 2U);  /* ElevenLabs */
    assert(!cat.keys[3].tier_applicable && cat.keys[3].available_tier_count == 0U); /* Groq */
    assert(!cat.keys[4].tier_applicable && cat.keys[4].available_tier_count == 0U); /* OpenAI */

    /* Safe provenance IS parsed, while raw secrets and full fingerprints are NEVER stored. */
    char pbuf[192] = "";
    assert(strcmp(cat.keys[0].source, "env:OPENROUTER_API_KEY") == 0);
    assert(strcmp(cat.keys[0].source_kind, "env") == 0);
    assert(strcmp(cat.keys[0].fingerprint_short, "088518ab") == 0);
    assert(strcmp(cat.keys[0].warning, "env shadows keyring") == 0);
    fari_key_format_provenance(&cat.keys[0], false, pbuf, sizeof pbuf);
    assert(strcmp(pbuf, "env:OPENROUTER_API_KEY #088518ab") == 0);
    fari_key_format_provenance(&cat.keys[1], false, pbuf, sizeof pbuf);
    assert(strcmp(pbuf, "legacy authinfo #d6639b11") == 0);
    fari_key_format_provenance(&cat.keys[2], false, pbuf, sizeof pbuf);
    assert(strcmp(pbuf, "pass:api/elevenlabs #12345678") == 0);
    assert(!fari_key_can_unbind(&cat.keys[0]));
    assert(fari_key_can_unbind(&cat.keys[2]));
    fari_key_record unset_k = {.provider = "openai", .configured = false};
    fari_key_format_provenance(&unset_k, false, pbuf, sizeof pbuf);
    assert(strcmp(pbuf, "Not set") == 0);

    const unsigned char *raw_keys = (const unsigned char *)cat.keys;
    size_t raw_len = sizeof cat.keys;
    const char *forbidden[] = {"sk-or-secret-value", "sha256:0123456789abcdef"};
    for (size_t fi = 0U; fi < sizeof forbidden / sizeof forbidden[0]; ++fi) {
        size_t flen = strlen(forbidden[fi]);
        for (size_t off = 0U; off + flen <= raw_len; ++off) {
            assert(memcmp(raw_keys + off, forbidden[fi], flen) != 0);
        }
    }

    /* Browse JSON parsing: pass entries, rbw unlocked objects, and locked status. */
    fari_key_browse_entry bentries[8] = {0};
    size_t bcount = 0U;
    char bstatus[32] = "";
    char berr[128] = "";
    assert(fari_key_browse_parse_json(
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":{\"backend\":\"pass\",\"status\":\"available\","
        "\"entries\":[\"api/gemini\",\"api/elevenlabs\"]}}",
        bstatus, sizeof bstatus, bentries, 8U, &bcount, berr, sizeof berr));
    assert(strcmp(bstatus, "available") == 0 && bcount == 2U);
    assert(strcmp(bentries[0].id, "api/gemini") == 0);
    assert(fari_key_browse_parse_json(
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":{\"backend\":\"rbw\",\"status\":\"unlocked\","
        "\"entries\":[{\"id\":\"uuid-1\",\"name\":\"Gemini\",\"folder\":\"AI\"}]}}",
        bstatus, sizeof bstatus, bentries, 8U, &bcount, berr, sizeof berr));
    assert(strcmp(bstatus, "unlocked") == 0 && bcount == 1U);
    assert(strcmp(bentries[0].id, "uuid-1") == 0 && strcmp(bentries[0].label, "AI/Gemini") == 0);
    assert(fari_key_browse_parse_json(
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":{\"backend\":\"rbw\",\"status\":\"locked\",\"entries\":[]}}",
        bstatus, sizeof bstatus, bentries, 8U, &bcount, berr, sizeof berr));
    assert(strcmp(bstatus, "locked") == 0 && bcount == 0U);

    /* Layout across all five skins: clickable key rows, taller note rows, scrolling, and Key detail hit tests. */
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_PRIVACY, false, false);
        fari_settings_privacy_layout V = fari_layout_settings_privacy(sk, 1.0f, H.body, &cat);
        assert(V.keys_count == 6U);
        assert(V.keys_group.y >= V.cost_row.y + V.cost_row.h);
        assert(V.keys_cols.y >= V.keys_group.y + V.keys_group.h);
        assert(V.keys_list.y >= V.keys_cols.y + V.keys_cols.h);
        assert(V.keys_list.h >= 36.0f);
        assert(V.keys_col_host_w > 80.0f && V.keys_col_tier_w > 40.0f && V.keys_col_cando_w > 120.0f);
        assert(V.keys_row_h[2] > V.keys_row_h[1]); /* row with missing_permissions note is taller */
        assert(V.keys_row_h[0] > V.keys_row_h[1]); /* row with warning note is taller */
        assert(V.keys_content_h > V.keys_list.h);  /* 6 keys overflow the card and scroll inside keys_list */

        fari_hit_ctx hc = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 420.0f,
            .settings_tab = FARI_SETTINGS_TAB_PRIVACY,
            .catalog = &cat,
        };
        fari_hit_result hrow = fari_hit_test(&hc, V.keys_list.x + 20.0f, V.keys_list.y + 10.0f);
        assert(hrow.kind == FARI_HIT_SETTINGS_KEY_ROW && hrow.item_index == 0);

        /* Key detail subview layout + hit-testing at 1.0x, 1.2x, 1.25x. */
        static const float scales[3] = {1.0f, 1.2f, 1.25f};
        for (int sci = 0; sci < 3; ++sci) {
            float sc = scales[sci];
            fari_settings_header_layout Hk = fari_layout_settings_header(
                sk, sc, 460.0f * sc, 420.0f * sc, FARI_SETTINGS_TAB_PRIVACY, true, true);
            fari_settings_key_layout K = fari_layout_settings_key(sk, sc, Hk.body, &cat.keys[2], true, 3U);
            fari_settings_key_layout Kor = fari_layout_settings_key(sk, sc, Hk.body, &cat.keys[0], true, 3U);
            assert(K.show_tier && K.tier_count == 2U);
            assert(!Kor.show_tier && Kor.tier_count == 0U);
            assert(Kor.store_list.h > K.store_list.h + 20.0f * sc); /* OpenRouter reclaims the hidden Tier row */
            assert(K.btn_paste.y >= K.status_card.y + K.status_card.h);
            assert(K.tier_segs[0].y >= K.btn_paste.y + K.btn_paste.h);
            assert(K.tier_segs[1].x + K.tier_segs[1].w <= Hk.body.x + Hk.body.w + 0.01f);
            assert(K.tier_segs[0].x > Hk.body.x + Hk.body.w * 0.5f); /* compact right-aligned pill */
            assert(K.store_tabs[0].y >= K.tier_segs[0].y + K.tier_segs[0].h);
            assert(K.store_tabs[0].x > Hk.body.x + Hk.body.w * 0.4f); /* compact right-aligned pill */
            assert(K.store_list.y >= K.store_tabs[0].y + K.store_tabs[0].h);
            assert(K.can_unbind && K.btn_unbind.y >= K.store_list.y + K.store_list.h - 0.01f);
            assert(K.status_msg.y >= K.btn_unbind.y + K.btn_unbind.h);
            /* Also verify zero overlap even on a tight 340x336 output-clamped card. */
            fari_settings_header_layout Htight = fari_layout_settings_header(
                sk, sc, 340.0f * sc, 336.0f * sc, FARI_SETTINGS_TAB_PRIVACY, true, true);
            fari_settings_key_layout Ktight = fari_layout_settings_key(sk, sc, Htight.body, &cat.keys[2], true, 3U);
            assert(Ktight.btn_unbind.y >= Ktight.store_list.y + Ktight.store_list.h - 0.01f);
            fari_hit_ctx kc = {
                .mode = FARI_MODE_SETTINGS,
                .skin = sk,
                .scale = sc,
                .width = 460.0f * sc,
                .height = 420.0f * sc,
                .settings_tab = FARI_SETTINGS_TAB_PRIVACY,
                .settings_sub = FARI_SETTINGS_SUB_KEY_DETAIL,
                .settings_key_idx = 2,
                .settings_key_show_rbw = true,
                .settings_key_store_tab = FARI_KEY_STORE_PASS,
                .settings_key_store_count = 3U,
                .catalog = &cat,
            };
            assert(fari_hit_test(&kc, K.btn_paste.x + 10.0f, K.btn_paste.y + 8.0f).kind == FARI_HIT_SETTINGS_KEY_PASTE);
            assert(fari_hit_test(&kc, K.tier_segs[1].x + 8.0f, K.tier_segs[1].y + 8.0f).kind ==
                   FARI_HIT_SETTINGS_KEY_TIER);
            assert(fari_hit_test(&kc, K.store_tabs[1].x + 8.0f, K.store_tabs[1].y + 8.0f).kind ==
                   FARI_HIT_SETTINGS_KEY_STORE_TAB);
            assert(fari_hit_test(&kc, K.store_list.x + 12.0f, K.store_list.y + 8.0f).kind ==
                   FARI_HIT_SETTINGS_KEY_STORE_ENTRY);
            assert(fari_hit_test(&kc, K.btn_unbind.x + 12.0f, K.btn_unbind.y + 8.0f).kind ==
                   FARI_HIT_SETTINGS_KEY_UNBIND);
            kc.settings_key_idx = 0; /* OpenRouter has no tier segments */
            assert(fari_hit_test(&kc, K.tier_segs[1].x + 8.0f, K.tier_segs[1].y + 8.0f).kind !=
                   FARI_HIT_SETTINGS_KEY_TIER);
        }
    }
}

static void test_offscreen_speech_sound_effects_row_and_ipc(void) {
    /* 1. Layout and hit testing: row appears only when some key lists sfx in capabilities. */
    const char *snap_no_sfx =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{\"speech.sound_effects\":{\"value\":false,\"origin\":\"default\",\"config_value\":false}},"
        "\"keys\":[{\"host\":\"openrouter.ai\",\"provider\":\"openrouter\",\"tier\":\"paid\",\"capabilities\":[]}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";
    const char *snap_with_sfx =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{\"speech.sound_effects\":{\"value\":true,\"origin\":\"settings\",\"config_value\":false}},"
        "\"keys\":[{\"host\":\"api.elevenlabs.io\",\"provider\":\"elevenlabs\",\"tier\":\"free\","
        "\"capabilities\":[\"tts\",\"sfx\"]}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";

    fari_route_catalog cat_no = {0};
    fari_route_catalog cat_yes = {0};
    assert(fari_catalog_parse_json(snap_no_sfx, &cat_no));
    assert(fari_catalog_parse_json(snap_with_sfx, &cat_yes));
    assert(!cat_no.settings.speech_sound_effects.value);
    assert(cat_yes.settings.speech_sound_effects.value);
    assert(fari_setting_bool_can_reset(&cat_yes.settings.speech_sound_effects));
    assert(fari_setting_key_from_name("speech.sound_effects") == FARI_SETKEY_SPEECH_SOUND_EFFECTS);
    assert(strcmp(fari_setting_key_name(FARI_SETKEY_SPEECH_SOUND_EFFECTS), "speech.sound_effects") == 0);

    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_SPEECH, false, false);
        fari_settings_speech_layout Sno = fari_layout_settings_speech(sk, 1.0f, H.body, &cat_no);
        assert(!Sno.has_sfx_key && Sno.sfx_row.w == 0.0f);

        fari_settings_speech_layout Syes = fari_layout_settings_speech(sk, 1.0f, H.body, &cat_yes);
        assert(Syes.has_sfx_key && Syes.sfx_row.w > 100.0f && Syes.sfx_row.h > 30.0f);
        assert(Syes.sfx_reset.w > 0.0f);

        fari_hit_ctx hc = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 420.0f,
            .settings_tab = FARI_SETTINGS_TAB_SPEECH,
            .catalog = &cat_yes,
        };
        fari_hit_result h_reset =
            fari_hit_test(&hc, Syes.sfx_reset.x + Syes.sfx_reset.w * 0.5f, Syes.sfx_reset.y + Syes.sfx_reset.h * 0.5f);
        assert(h_reset.kind == FARI_HIT_SETTINGS_RESET && h_reset.item_index == (int32_t)FARI_SETKEY_SPEECH_SOUND_EFFECTS);
        fari_hit_result h_row = fari_hit_test(&hc, Syes.sfx_row.x + 20.0f, Syes.sfx_row.y + Syes.sfx_row.h * 0.5f);
        assert(h_row.kind == FARI_HIT_SETTINGS_SOUND_EFFECTS);
    }

    /* 2. Offscreen IPC test with CLI stub: renders row and spawns fari settings set speech.sound_effects true. */
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-sfx-ipc-XXXXXX";
    assert(mkdtemp(dir) != NULL);

    char cache_home[128];
    char cache_fari[144];
    char cat_sfx[180];
    char cat_plain[180];
    char shim_path[180];
    char log_path[180];
    char sock_path[180];
    char png_plain[180];
    char png_off[180];
    char png_on[180];

    snprintf(cache_home, sizeof cache_home, "%s/cache", dir);
    snprintf(cache_fari, sizeof cache_fari, "%s/cache/fari", dir);
    assert(mkdir(cache_home, 0755) == 0);
    assert(mkdir(cache_fari, 0755) == 0);
    snprintf(cat_sfx, sizeof cat_sfx, "%s/ui-catalog.json", cache_fari);
    snprintf(cat_plain, sizeof cat_plain, "%s/plain.json", dir);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/argv.log", dir);
    snprintf(sock_path, sizeof sock_path, "%s/sfx.sock", dir);
    snprintf(png_plain, sizeof png_plain, "%s/plain.png", dir);
    snprintf(png_off, sizeof png_off, "%s/sfx-off.png", dir);
    snprintf(png_on, sizeof png_on, "%s/sfx-on.png", dir);

    const char *snap_off =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{\"speech.sound_effects\":{\"value\":false,\"origin\":\"default\",\"config_value\":false}},"
        "\"keys\":[{\"host\":\"api.elevenlabs.io\",\"provider\":\"elevenlabs\",\"tier\":\"free\","
        "\"capabilities\":[\"tts\",\"sfx\"],\"allowance\":{\"remaining\":10000,\"character_limit\":10000}}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";
    FILE *f1 = fopen(cat_sfx, "w");
    assert(f1 != NULL);
    fputs(snap_off, f1);
    fclose(f1);

    FILE *f2 = fopen(cat_plain, "w");
    assert(f2 != NULL);
    fputs(snap_no_sfx, f2);
    fclose(f2);

    FILE *sh = fopen(shim_path, "w");
    assert(sh != NULL);
    fprintf(sh,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "fi\n",
            log_path, cat_sfx);
    fclose(sh);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_CACHE_HOME", cache_home, 1);
        setenv("XDG_RUNTIME_DIR", dir, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "800x640", "--mode", "open", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    assert(send_ipc(sock_path, "{\"verb\":\"settings\",\"arg\":\"speech\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_tab\": \"speech\"") != NULL);

    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_off);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    assert(send_ipc(sock_path, "{\"verb\":\"settings_set\",\"arg\":\"speech.sound_effects\",\"value\":\"true\"}\n", resp,
                    sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_on);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    bool saw_write = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char buf[2048] = "";
            size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
            fclose(lf);
            buf[got] = '\0';
            if (strstr(buf, "settings set speech.sound_effects true\n") != NULL) {
                saw_write = true;
                break;
            }
        }
        sleep_ms(20);
    }
    assert(saw_write);

    /* Load catalog without an sfx key and dump again; image must differ because the Sound effects row disappears. */
    snprintf(req, sizeof req, "{\"verb\":\"settings\",\"arg\":\"speech\",\"catalog_json\":\"%s\"}\n", cat_plain);
    assert(send_ipc(sock_path, req, resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_plain);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    ush_image img_off = {0};
    ush_image img_on = {0};
    ush_image img_plain = {0};
    assert(ush_image_decode_file(png_off, NULL, &img_off) == USH_OK);
    assert(ush_image_decode_file(png_on, NULL, &img_on) == USH_OK);
    assert(ush_image_decode_file(png_plain, NULL, &img_plain) == USH_OK);
    assert(img_off.width == 800U && img_off.height == 640U);
    size_t px_bytes = (size_t)img_off.width * (size_t)img_off.height * 4U;
    assert(memcmp(img_off.rgba, img_on.rgba, px_bytes) != 0);
    assert(memcmp(img_off.rgba, img_plain.rgba, px_bytes) != 0);
    ush_image_deinit(&img_off);
    ush_image_deinit(&img_on);
    ush_image_deinit(&img_plain);

    unlink(png_plain);
    unlink(png_off);
    unlink(png_on);
    unlink(log_path);
    unlink(shim_path);
    unlink(cat_plain);
    unlink(cat_sfx);
    unlink(sock_path);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(dir);
}

static void test_offscreen_speech_rendering_steppers_and_ipc(void) {
    /* 1. Stepping, formatting, key mapping, snapshot parsing, and 420px card fit in all 5 skins. */
    assert(fari_setting_key_from_name("speech.horizon_seconds") == FARI_SETKEY_SPEECH_HORIZON_SECONDS);
    assert(strcmp(fari_setting_key_name(FARI_SETKEY_SPEECH_HORIZON_SECONDS), "speech.horizon_seconds") == 0);
    assert(fari_setting_key_from_name("speech.max_in_flight") == FARI_SETKEY_SPEECH_MAX_IN_FLIGHT);
    assert(strcmp(fari_setting_key_name(FARI_SETKEY_SPEECH_MAX_IN_FLIGHT), "speech.max_in_flight") == 0);

    assert(fabs(fari_horizon_step(30.0, -1) - 30.0) < 1e-6);
    assert(fabs(fari_horizon_step(30.0, 1) - 60.0) < 1e-6);
    assert(fabs(fari_horizon_step(60.0, 1) - 90.0) < 1e-6);
    assert(fabs(fari_horizon_step(90.0, 1) - 120.0) < 1e-6);
    assert(fabs(fari_horizon_step(120.0, 1) - 300.0) < 1e-6);
    assert(fabs(fari_horizon_step(300.0, 1) - 300.0) < 1e-6);
    assert(fabs(fari_horizon_step(90.0, -1) - 60.0) < 1e-6);

    assert(fari_in_flight_step(1, -1) == 1);
    assert(fari_in_flight_step(3, -1) == 2);
    assert(fari_in_flight_step(3, 1) == 4);
    assert(fari_in_flight_step(4, 1) == 4);

    char fbuf[24] = "";
    fari_format_horizon(30.0, fbuf, sizeof fbuf);
    assert(strcmp(fbuf, "30 s") == 0);
    fari_format_horizon(60.0, fbuf, sizeof fbuf);
    assert(strcmp(fbuf, "60 s") == 0);
    fari_format_horizon(90.0, fbuf, sizeof fbuf);
    assert(strcmp(fbuf, "90 s") == 0);
    fari_format_horizon(120.0, fbuf, sizeof fbuf);
    assert(strcmp(fbuf, "2 min") == 0);
    fari_format_horizon(300.0, fbuf, sizeof fbuf);
    assert(strcmp(fbuf, "5 min") == 0);

    const char *snap_render =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{"
        "\"speech.sound_effects\":{\"value\":true,\"origin\":\"settings\",\"config_value\":false},"
        "\"speech.horizon_seconds\":{\"value\":60.0,\"origin\":\"settings\",\"config_value\":90.0},"
        "\"speech.max_in_flight\":{\"value\":2,\"origin\":\"settings\",\"config_value\":3}"
        "},"
        "\"keys\":[{\"host\":\"api.elevenlabs.io\",\"provider\":\"elevenlabs\",\"tier\":\"free\","
        "\"capabilities\":[\"tts\",\"sfx\"]}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";

    fari_route_catalog cat;
    assert(fari_catalog_parse_json(snap_render, &cat));
    assert(fabs(cat.settings.speech_horizon_seconds.value - 60.0) < 1e-6);
    assert(fabs(cat.settings.speech_horizon_seconds.config_value - 90.0) < 1e-6);
    assert(fari_setting_double_can_reset(&cat.settings.speech_horizon_seconds));
    assert(cat.settings.speech_max_in_flight.value == 2);
    assert(cat.settings.speech_max_in_flight.config_value == 3);
    assert(fari_setting_int_can_reset(&cat.settings.speech_max_in_flight));

    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_SPEECH, false, false);
        fari_settings_speech_layout S = fari_layout_settings_speech(sk, 1.0f, H.body, &cat);
        assert(S.has_sfx_key);
        assert(S.expr_group.y >= S.kokoro_row.y + S.kokoro_row.h);
        assert(S.cast_row.y >= S.expr_segs[0].y + S.expr_segs[0].h);
        assert(S.sfx_row.y >= S.cast_row.y + S.cast_row.h);
        assert(S.render_group.y >= S.sfx_row.y + S.sfx_row.h);
        assert(S.horizon_row.y >= S.render_group.y + S.render_group.h);
        assert(S.in_flight_row.y >= S.horizon_row.y + S.horizon_row.h);
        /* Rendering group sits below Expression, Cast, and Sound effects and scrolls into view. */
        assert(S.content_h > H.body.h);
        assert(S.horizon_reset.w > 0.0f && S.in_flight_reset.w > 0.0f);

        float scroll = fmaxf(0.0f, S.content_h - H.body.h);
        fari_hit_ctx hc = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 420.0f,
            .settings_tab = FARI_SETTINGS_TAB_SPEECH,
            .settings_scroll = scroll,
            .catalog = &cat,
        };
        assert(fari_hit_test(&hc, S.horizon_dec.x + 6.0f, S.horizon_dec.y + 6.0f - scroll).kind ==
               FARI_HIT_SETTINGS_HORIZON_DEC);
        assert(fari_hit_test(&hc, S.horizon_inc.x + 6.0f, S.horizon_inc.y + 6.0f - scroll).kind ==
               FARI_HIT_SETTINGS_HORIZON_INC);
        fari_hit_result hr = fari_hit_test(&hc, S.horizon_reset.x + 6.0f, S.horizon_reset.y + 6.0f - scroll);
        assert(hr.kind == FARI_HIT_SETTINGS_RESET && hr.item_index == (int32_t)FARI_SETKEY_SPEECH_HORIZON_SECONDS);

        assert(fari_hit_test(&hc, S.in_flight_dec.x + 6.0f, S.in_flight_dec.y + 6.0f - scroll).kind ==
               FARI_HIT_SETTINGS_IN_FLIGHT_DEC);
        assert(fari_hit_test(&hc, S.in_flight_inc.x + 6.0f, S.in_flight_inc.y + 6.0f - scroll).kind ==
               FARI_HIT_SETTINGS_IN_FLIGHT_INC);
        fari_hit_result ir = fari_hit_test(&hc, S.in_flight_reset.x + 6.0f, S.in_flight_reset.y + 6.0f - scroll);
        assert(ir.kind == FARI_HIT_SETTINGS_RESET && ir.item_index == (int32_t)FARI_SETKEY_SPEECH_MAX_IN_FLIGHT);
    }

    /* 2. Offscreen IPC test with CLI stub: spawns fari settings set speech.horizon_seconds 60
     *    and fari settings set speech.max_in_flight 2. */
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-render-ipc-XXXXXX";
    assert(mkdtemp(dir) != NULL);

    char cache_home[128];
    char cache_fari[144];
    char cat_path[180];
    char shim_path[180];
    char log_path[180];
    char sock_path[180];
    char png_before[180];
    char png_after[180];

    snprintf(cache_home, sizeof cache_home, "%s/cache", dir);
    snprintf(cache_fari, sizeof cache_fari, "%s/cache/fari", dir);
    assert(mkdir(cache_home, 0755) == 0);
    assert(mkdir(cache_fari, 0755) == 0);
    snprintf(cat_path, sizeof cat_path, "%s/ui-catalog.json", cache_fari);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/argv.log", dir);
    snprintf(sock_path, sizeof sock_path, "%s/render.sock", dir);
    snprintf(png_before, sizeof png_before, "%s/before.png", dir);
    snprintf(png_after, sizeof png_after, "%s/after.png", dir);

    const char *snap_init =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{"
        "\"speech.sound_effects\":{\"value\":false,\"origin\":\"default\",\"config_value\":false},"
        "\"speech.horizon_seconds\":{\"value\":90.0,\"origin\":\"default\",\"config_value\":90.0},"
        "\"speech.max_in_flight\":{\"value\":3,\"origin\":\"default\",\"config_value\":3}"
        "},"
        "\"keys\":[{\"host\":\"api.elevenlabs.io\",\"provider\":\"elevenlabs\",\"tier\":\"free\","
        "\"capabilities\":[\"tts\",\"sfx\"]}],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";
    FILE *f1 = fopen(cat_path, "w");
    assert(f1 != NULL);
    fputs(snap_init, f1);
    fclose(f1);

    FILE *sh = fopen(shim_path, "w");
    assert(sh != NULL);
    fprintf(sh,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "fi\n",
            log_path, cat_path);
    fclose(sh);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_CACHE_HOME", cache_home, 1);
        setenv("XDG_RUNTIME_DIR", dir, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "800x640", "--mode", "open", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    assert(send_ipc(sock_path, "{\"verb\":\"settings\",\"arg\":\"speech\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_tab\": \"speech\"") != NULL);

    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_before);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    assert(send_ipc(sock_path, "{\"verb\":\"settings_set\",\"arg\":\"speech.horizon_seconds\",\"value\":\"60\"}\n",
                    resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"settings_set\",\"arg\":\"speech.max_in_flight\",\"value\":\"2\"}\n", resp,
                    sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_after);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    bool saw_both = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(log_path, "r");
        if (lf != NULL) {
            char buf[2048] = "";
            size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
            fclose(lf);
            buf[got] = '\0';
            if (strstr(buf, "settings set speech.horizon_seconds 60\n") != NULL &&
                strstr(buf, "settings set speech.max_in_flight 2\n") != NULL) {
                saw_both = true;
                break;
            }
        }
        sleep_ms(20);
    }
    assert(saw_both);

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    ush_image img_before = {0};
    ush_image img_after = {0};
    assert(ush_image_decode_file(png_before, NULL, &img_before) == USH_OK);
    assert(ush_image_decode_file(png_after, NULL, &img_after) == USH_OK);
    assert(img_before.width == 800U && img_before.height == 640U);
    size_t px_bytes = (size_t)img_before.width * (size_t)img_before.height * 4U;
    assert(memcmp(img_before.rgba, img_after.rgba, px_bytes) != 0);
    ush_image_deinit(&img_before);
    ush_image_deinit(&img_after);

    unlink(png_before);
    unlink(png_after);
    unlink(log_path);
    unlink(shim_path);
    unlink(cat_path);
    unlink(sock_path);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(dir);
}

static void test_settings_expression_cast_and_voice_picker(void) {
    assert(fari_setting_key_from_name("speech.expression") == FARI_SETKEY_SPEECH_EXPRESSION);
    assert(strcmp(fari_setting_key_name(FARI_SETKEY_SPEECH_EXPRESSION), "speech.expression") == 0);
    assert(fari_cast_expression_index("clean") == 0);
    assert(fari_cast_expression_index("speakers") == 1);
    assert(fari_cast_expression_index("directed") == 2);

    char kbuf[256] = "";
    assert(fari_cast_pin_key("Pneuma", "gemini", kbuf, sizeof kbuf));
    assert(strcmp(kbuf, "cast.\"Pneuma\".voices.gemini") == 0);
    assert(fari_cast_pin_key("Ren\xC3\xA9 Moreau", "gemini", kbuf, sizeof kbuf));
    assert(strcmp(kbuf, "cast.\"Ren\xC3\xA9 Moreau\".voices.gemini") == 0);

    const char *snap_cast =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{"
        "\"speech.expression\":{\"value\":\"directed\",\"origin\":\"settings\",\"config_value\":\"clean\"}"
        "},"
        "\"cast\":{"
        "\"families\":["
        "{\"id\":\"kokoro\",\"label\":\"Kokoro\",\"active\":true,\"voices\":["
        "{\"id\":\"af_heart\",\"label\":\"Heart\",\"description\":\"warm\"},"
        "{\"id\":\"af_bella\",\"label\":\"Bella\",\"description\":\"clear\"}"
        "]},"
        "{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,\"voices\":["
        "{\"id\":\"Aoede\",\"label\":\"Aoede\",\"description\":\"breezy\"},"
        "{\"id\":\"Leda\",\"label\":\"Leda\",\"description\":\"youthful\"},"
        "{\"id\":\"Kore\",\"label\":\"Kore\",\"description\":\"firm\"},"
        "{\"id\":\"Puck\",\"label\":\"Puck\",\"description\":\"spirited\"}"
        "]},"
        "{\"id\":\"elevenlabs\",\"label\":\"ElevenLabs\",\"active\":false,\"voices\":["
        "{\"id\":\"rachel\",\"label\":\"Rachel\",\"description\":\"calm\"}"
        "]}"
        "],"
        "\"pins\":{"
        "\"Pneuma\":{\"gemini\":\"Aoede\"},"
        "\"Host\":{\"gemini\":\"Puck\"},"
        "\"Ren\\u00e9 Moreau\":{\"gemini\":\"Leda\"}"
        "},"
        "\"last_reading\":{\"run_id\":\"run-42\",\"speakers\":["
        "{\"name\":\"Narrator\",\"is_narrator\":true,\"voices\":{\"kokoro\":\"af_heart\",\"gemini\":\"Kore\"},\"pinned_families\":[]},"
        "{\"name\":\"Pneuma\",\"is_narrator\":false,\"voices\":{\"kokoro\":\"af_bella\",\"gemini\":\"Aoede\"},\"pinned_families\":[\"gemini\"]},"
        "{\"name\":\"Xyris\",\"is_narrator\":false,\"voices\":{\"kokoro\":\"af_bella\",\"gemini\":\"Leda\"},\"pinned_families\":[]}"
        "]},"
        "\"summary\":{"
        "\"kokoro\":\"Narrator Heart, others chosen per reading\","
        "\"gemini\":\"Narrator Kore, 3 pinned, others chosen per reading\""
        "},"
        "\"expression_hints\":{"
        "\"clean\":\"One voice cleanly.\","
        "\"speakers\":\"Separate voices per speaker.\","
        "\"directed\":\"Each speaker gets a voice, and Gemini plays the mood of each line.\""
        "}"
        "},"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";

    fari_route_catalog *cat = calloc(1U, sizeof *cat);
    assert(cat != NULL);
    assert(fari_catalog_parse_json(snap_cast, cat));
    assert(cat->cast.present);
    assert(cat->cast.family_count == 3U);
    assert(fari_cast_active_family_count(cat) == 2U);
    assert(strcmp(fari_cast_summary_line(cat), "Narrator Heart, others chosen per reading") == 0);
    assert(strcmp(fari_cast_expression_hint(cat, "speakers"), "Separate voices per speaker.") == 0);
    assert(fari_setting_str_can_reset(&cat->settings.speech_expression));
    assert(cat->cast.has_last_reading && cat->cast.last_speaker_count == 3U);
    assert(strcmp(fari_cast_pin_find(cat, "Ren\xC3\xA9 Moreau", "gemini"), "Leda") == 0);
    assert(fari_cast_speaker_is_pinned(cat, "Pneuma", "gemini"));
    assert(!fari_cast_speaker_is_pinned(cat, "Pneuma", "kokoro"));
    assert(fari_cast_is_narrator_voice_for_speaker(cat, "gemini", "Pneuma", "Kore"));
    assert(!fari_cast_is_narrator_voice_for_speaker(cat, "gemini", "Narrator", "Kore"));
    assert(!fari_cast_is_narrator_voice_for_speaker(cat, "gemini", "Pneuma", "Leda"));

    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);

        /* 1. Speech tab: Expression segments, reset mark, and Cast row hits. */
        fari_settings_header_layout Hs =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_SPEECH, false, false);
        fari_settings_speech_layout S = fari_layout_settings_speech(sk, 1.0f, Hs.body, cat);
        assert(S.expr_reset.w > 0.0f);
        assert(S.expr_hint.h > 0.0f);
        assert(S.cast_row.y >= S.expr_hint.y + S.expr_hint.h);
        fari_hit_ctx hc = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 420.0f,
            .settings_tab = FARI_SETTINGS_TAB_SPEECH,
            .settings_sub = FARI_SETTINGS_SUB_NONE,
            .catalog = cat,
        };
        for (int ei = 0; ei < 3; ++ei) {
            fari_hit_result he = fari_hit_test(&hc, S.expr_segs[ei].x + 12.0f, S.expr_segs[ei].y + 12.0f);
            assert(he.kind == FARI_HIT_SETTINGS_EXPRESSION && he.item_index == ei);
        }
        fari_hit_result hr = fari_hit_test(&hc, S.expr_reset.x + 8.0f, S.expr_reset.y + 8.0f);
        assert(hr.kind == FARI_HIT_SETTINGS_RESET && hr.item_index == (int32_t)FARI_SETKEY_SPEECH_EXPRESSION);
        assert(fari_hit_test(&hc, S.cast_row.x + 20.0f, S.cast_row.y + 16.0f).kind == FARI_HIT_SETTINGS_CAST_OPEN);

        /* 2. Cast drill-in: only active families shown; speaker and pinned-elsewhere hits. */
        fari_settings_header_layout Hc =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_SPEECH, false, true);
        fari_settings_cast_layout C = fari_layout_settings_cast(sk, 1.0f, Hc.body, cat, 1);
        assert(C.active_family_count == 2U);
        assert(C.has_last_reading && C.last_count == 3U);
        assert(C.pinned_count == 2U); /* Host + Rene Moreau (Pneuma is in last_reading) */

        hc.settings_sub = FARI_SETTINGS_SUB_CAST;
        hc.settings_cast_family = 1;
        fari_hit_result hf0 = fari_hit_test(&hc, C.fam_segs[0].x + 12.0f, C.fam_segs[0].y + 12.0f);
        assert(hf0.kind == FARI_HIT_SETTINGS_CAST_FAMILY && hf0.item_index == 0);
        fari_hit_result hf1 = fari_hit_test(&hc, C.fam_segs[1].x + 12.0f, C.fam_segs[1].y + 12.0f);
        assert(hf1.kind == FARI_HIT_SETTINGS_CAST_FAMILY && hf1.item_index == 1);
        fari_hit_result hsp =
            fari_hit_test(&hc, C.list.x + 20.0f, C.list.y + C.last_rows[1].y + C.last_rows[1].h * 0.5f);
        assert(hsp.kind == FARI_HIT_SETTINGS_CAST_SPEAKER && hsp.item_index == 1);
        float c_scroll = fmaxf(0.0f, C.content_h - C.list.h);
        hc.settings_scroll = c_scroll;
        fari_hit_result hpin = fari_hit_test(&hc, C.list.x + 20.0f,
                                             C.list.y + C.pinned_rows[0].y + C.pinned_rows[0].h * 0.5f - c_scroll);
        assert(hpin.kind == FARI_HIT_SETTINGS_CAST_PINNED_SPEAKER && hpin.item_index == C.pinned_indices[0]);

        /* 3. Voice picker: auto, normal voice, preview rect, and non-pickable narrator voice. */
        hc.settings_sub = FARI_SETTINGS_SUB_VOICE;
        hc.settings_cast_family = 1;
        hc.settings_cast_speaker = "Pneuma";
        hc.settings_scroll = 0.0f;
        fari_settings_voice_layout VL = fari_layout_settings_voice(sk, 1.0f, Hc.body, cat, 1, "Pneuma");
        assert(VL.voice_count == 4U);
        assert(VL.pinned_voice_idx == 0);   /* Aoede */
        assert(VL.narrator_voice_idx == 2); /* Kore */
        assert(fari_settings_voice_preview_rect(&VL, sk, 1.0f, 2U, 0.0f).w == 0.0f);

        fari_hit_result hauto = fari_hit_test(&hc, VL.list.x + 20.0f, VL.list.y + VL.row_h * 0.5f);
        assert(hauto.kind == FARI_HIT_SETTINGS_VOICE_PICK && hauto.item_index == -1);

        fari_hit_result hleda = fari_hit_test(&hc, VL.list.x + 20.0f, VL.list.y + VL.row_h * 2.5f);
        assert(hleda.kind == FARI_HIT_SETTINGS_VOICE_PICK && hleda.item_index == 1);

        fari_rect lprev = fari_settings_voice_preview_rect(&VL, sk, 1.0f, 1U, 0.0f);
        assert(lprev.w > 20.0f);
        fari_hit_result hprev = fari_hit_test(&hc, lprev.x + lprev.w * 0.5f, lprev.y + lprev.h * 0.5f);
        assert(hprev.kind == FARI_HIT_SETTINGS_VOICE_PREVIEW && hprev.item_index == 1);

        /* Narrator voice (Kore, row 3 = voice index 2) is NOT pickable or previewable for Pneuma. */
        float kore_y = VL.list.y + VL.row_h * 3.5f;
        assert(fari_hit_test(&hc, VL.list.x + 20.0f, kore_y).kind == FARI_HIT_DRAG);
        assert(fari_hit_test(&hc, VL.list.x + VL.list.w - 30.0f, kore_y).kind == FARI_HIT_DRAG);

        /* For Narrator itself, Kore IS pickable. */
        hc.settings_cast_speaker = "Narrator";
        fari_settings_voice_layout VLn = fari_layout_settings_voice(sk, 1.0f, Hc.body, cat, 1, "Narrator");
        assert(VLn.is_narrator_speaker && VLn.narrator_voice_idx == -1);
        fari_hit_result hkore_n = fari_hit_test(&hc, VLn.list.x + 20.0f, VLn.list.y + VLn.row_h * 3.5f);
        assert(hkore_n.kind == FARI_HIT_SETTINGS_VOICE_PICK && hkore_n.item_index == 2);
    }

    /* 4. Single active family hides the family capsule; null last_reading shows empty hint and pins. */
    const char *snap_null_lr =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"cast\":{"
        "\"families\":[{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,\"voices\":[{\"id\":\"Puck\",\"label\":\"Puck\",\"description\":\"spirited\"}]},"
        "{\"id\":\"kokoro\",\"label\":\"Kokoro\",\"active\":false,\"voices\":[{\"id\":\"af_heart\",\"label\":\"Heart\",\"description\":\"warm\"}]}],"
        "\"pins\":{\"Host\":{\"gemini\":\"Puck\"}},"
        "\"last_reading\":null,"
        "\"summary\":{\"gemini\":\"1 pinned\"},"
        "\"expression_hints\":{\"clean\":\"Clean.\"}"
        "},"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";
    fari_route_catalog *cat_null = calloc(1U, sizeof *cat_null);
    assert(cat_null != NULL);
    assert(fari_catalog_parse_json(snap_null_lr, cat_null));
    assert(!cat_null->cast.has_last_reading);
    assert(fari_cast_active_family_count(cat_null) == 1U);
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_settings_header_layout Hn =
            fari_layout_settings_header(sk, 1.0f, 460.0f, 420.0f, FARI_SETTINGS_TAB_SPEECH, false, true);
        fari_settings_cast_layout Cn = fari_layout_settings_cast(sk, 1.0f, Hn.body, cat_null, 0);
        assert(Cn.active_family_count == 1U);
        assert(Cn.selected_family_idx == 0);
        assert(Cn.selected_catalog_family == 0);
        assert(Cn.fam_bar.w == 0.0f && Cn.fam_bar.h == 0.0f);
        assert(Cn.fam_segs[0].w == 0.0f && Cn.fam_segs[0].h == 0.0f);
        assert(Cn.list.y <= Hn.body.y + 4.0f);
        assert(!Cn.has_last_reading && Cn.last_count == 0U);
        assert(Cn.hint_rect.h > 0.0f);
        assert(Cn.pinned_count == 1U);
        fari_hit_ctx h1 = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = 420.0f,
            .settings_tab = FARI_SETTINGS_TAB_SPEECH,
            .settings_sub = FARI_SETTINGS_SUB_CAST,
            .settings_cast_family = 0,
            .catalog = cat_null,
        };
        fari_hit_result htop = fari_hit_test(&h1, Hn.body.x + 20.0f, Hn.body.y + 10.0f);
        assert(htop.kind != FARI_HIT_SETTINGS_CAST_FAMILY);
    }
    fari_catalog_deinit(cat_null);
    fari_catalog_deinit(cat);
    free(cat_null);
    free(cat);
}

static bool log_contains(const char *path, const char *needle) {
    FILE *lf = fopen(path, "r");
    if (lf == NULL) {
        return false;
    }
    char buf[8192] = "";
    size_t got = fread(buf, 1U, sizeof buf - 1U, lf);
    fclose(lf);
    buf[got] = '\0';
    return strstr(buf, needle) != NULL;
}

static bool wait_log_contains(const char *path, const char *needle) {
    for (int i = 0; i < 150; ++i) {
        if (log_contains(path, needle)) {
            return true;
        }
        sleep_ms(20);
    }
    return false;
}

static void test_offscreen_cast_ipc_and_cli_argv(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-cast-ipc-XXXXXX";
    assert(mkdtemp(dir) != NULL);

    char cache_home[128];
    char cache_fari[144];
    char cat_path[180];
    char shim_path[180];
    char log_path[180];
    char sock_path[180];
    char png_speech[180];
    char png_cast[180];
    char png_voice[180];

    snprintf(cache_home, sizeof cache_home, "%s/cache", dir);
    snprintf(cache_fari, sizeof cache_fari, "%s/cache/fari", dir);
    assert(mkdir(cache_home, 0755) == 0);
    assert(mkdir(cache_fari, 0755) == 0);
    snprintf(cat_path, sizeof cat_path, "%s/ui-catalog.json", cache_fari);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/argv.log", dir);
    snprintf(sock_path, sizeof sock_path, "%s/cast.sock", dir);
    snprintf(png_speech, sizeof png_speech, "%s/speech.png", dir);
    snprintf(png_cast, sizeof png_cast, "%s/cast.png", dir);
    snprintf(png_voice, sizeof png_voice, "%s/voice.png", dir);

    const char *snap_init =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"settings\":{"
        "\"speech.expression\":{\"value\":\"directed\",\"origin\":\"default\",\"config_value\":\"directed\"}"
        "},"
        "\"cast\":{"
        "\"families\":["
        "{\"id\":\"kokoro\",\"label\":\"Kokoro\",\"active\":true,\"voices\":[{\"id\":\"af_heart\",\"label\":\"Heart\",\"description\":\"warm\"}]},"
        "{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,\"voices\":["
        "{\"id\":\"Aoede\",\"label\":\"Aoede\",\"description\":\"breezy\"},"
        "{\"id\":\"Leda\",\"label\":\"Leda\",\"description\":\"youthful\"},"
        "{\"id\":\"Kore\",\"label\":\"Kore\",\"description\":\"firm\"},"
        "{\"id\":\"Puck\",\"label\":\"Puck\",\"description\":\"spirited\"}"
        "]},"
        "{\"id\":\"elevenlabs\",\"label\":\"ElevenLabs\",\"active\":false,\"voices\":[{\"id\":\"rachel\",\"label\":\"Rachel\",\"description\":\"calm\"}]}"
        "],"
        "\"pins\":{\"Pneuma\":{\"gemini\":\"Aoede\"},\"Host\":{\"gemini\":\"Puck\"}},"
        "\"last_reading\":{\"run_id\":\"r1\",\"speakers\":["
        "{\"name\":\"Narrator\",\"is_narrator\":true,\"voices\":{\"kokoro\":\"af_heart\",\"gemini\":\"Kore\"},\"pinned_families\":[]},"
        "{\"name\":\"Pneuma\",\"is_narrator\":false,\"voices\":{\"kokoro\":\"af_heart\",\"gemini\":\"Aoede\"},\"pinned_families\":[\"gemini\"]},"
        "{\"name\":\"Xyris\",\"is_narrator\":false,\"voices\":{\"kokoro\":\"af_heart\",\"gemini\":\"Leda\"},\"pinned_families\":[]}"
        "]},"
        "\"summary\":{\"kokoro\":\"Narrator Heart\",\"gemini\":\"Narrator Kore, 2 pinned\"},"
        "\"expression_hints\":{\"clean\":\"Clean.\",\"speakers\":\"Speakers.\",\"directed\":\"Directed.\"}"
        "},"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";
    FILE *f1 = fopen(cat_path, "w");
    assert(f1 != NULL);
    fputs(snap_init, f1);
    fclose(f1);

    /* Log each argv element wrapped in <> so argument boundaries are verified exactly. */
    FILE *sh = fopen(shim_path, "w");
    assert(sh != NULL);
    fprintf(sh,
            "#!/bin/sh\n"
            "printf 'ARGV:' >> '%s'\n"
            "for a in \"$@\"; do printf '<%%s>' \"$a\" >> '%s'; done\n"
            "printf '\\n' >> '%s'\n"
            "if [ \"$1\" = \"settings\" ] && [ \"$2\" = \"snapshot\" ]; then\n"
            "  cat '%s'\n"
            "fi\n",
            log_path, log_path, log_path, cat_path);
    fclose(sh);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_CACHE_HOME", cache_home, 1);
        setenv("XDG_RUNTIME_DIR", dir, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "800x640", "--mode", "open", "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);

    /* 1. Open Speech tab and set Expression to speakers. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings\",\"arg\":\"speech\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_tab\": \"speech\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\":\"settings_set\",\"arg\":\"speech.expression\",\"value\":\"speakers\"}\n",
                    resp, sizeof resp));
    assert(wait_log_contains(log_path, "ARGV:<settings><set><speech.expression><speakers>\n"));

    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_speech);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    /* 2. Open Cast (defaults to first active family: kokoro). */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"cast\"") != NULL);
    assert(strstr(resp, "\"settings_cast_family\": \"kokoro\"") != NULL);
    assert(strstr(resp, "\"settings_cast_speaker\": \"\"") != NULL);

    /* 3. Switch family to index 1 (gemini). */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_family\",\"arg\":\"1\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_cast_family\": \"gemini\"") != NULL);
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_cast);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    /* 4. Open Pneuma in voice picker. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Pneuma\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"voice\"") != NULL);
    assert(strstr(resp, "\"settings_cast_speaker\": \"Pneuma\"") != NULL);
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_voice);
    assert(send_ipc(sock_path, req, resp, sizeof resp));

    /* 5. Narrator voice Kore is rejected for Pneuma (stays in voice picker). */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_pick\",\"arg\":\"Kore\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"voice\"") != NULL);

    /* 6. Preview Leda on gemini. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_preview\",\"arg\":\"Leda\"}\n", resp, sizeof resp));
    assert(wait_log_contains(log_path, "ARGV:<voices><preview><gemini><Leda>\n"));

    /* 7. Pick Leda -> pins Pneuma and returns to Cast list. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_pick\",\"arg\":\"Leda\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"cast\"") != NULL);
    assert(strstr(resp, "\"settings_cast_speaker\": \"\"") != NULL);
    assert(wait_log_contains(log_path, "ARGV:<settings><set><cast.\"Pneuma\".voices.gemini><Leda>\n"));

    /* 8. Re-open Pneuma and pick auto -> unpins Pneuma. */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Pneuma\"}\n", resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_pick\",\"arg\":\"auto\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"cast\"") != NULL);
    assert(wait_log_contains(log_path, "ARGV:<settings><unset><cast.\"Pneuma\".voices.gemini>\n"));

    /* 9. Speaker name containing a space and an accented letter (via \u00e9 JSON escape). */
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Ren\\u00e9 Moreau\"}\n", resp,
                    sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"voice\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_pick\",\"arg\":\"Leda\"}\n", resp, sizeof resp));
    assert(wait_log_contains(log_path, "ARGV:<settings><set><cast.\"Ren\xC3\xA9 Moreau\".voices.gemini><Leda>\n"));

    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Ren\xC3\xA9 Moreau\"}\n", resp,
                    sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"settings_cast_pick\",\"arg\":\"auto\"}\n", resp, sizeof resp));
    assert(wait_log_contains(log_path, "ARGV:<settings><unset><cast.\"Ren\xC3\xA9 Moreau\".voices.gemini>\n"));

    /* Confirm narrator voice Kore was never written for Pneuma. */
    assert(!log_contains(log_path, "ARGV:<settings><set><cast.\"Pneuma\".voices.gemini><Kore>\n"));

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);

    ush_image img_s = {0};
    ush_image img_c = {0};
    ush_image img_v = {0};
    assert(ush_image_decode_file(png_speech, NULL, &img_s) == USH_OK);
    assert(ush_image_decode_file(png_cast, NULL, &img_c) == USH_OK);
    assert(ush_image_decode_file(png_voice, NULL, &img_v) == USH_OK);
    size_t px_bytes = (size_t)img_s.width * (size_t)img_s.height * 4U;
    assert(memcmp(img_s.rgba, img_c.rgba, px_bytes) != 0);
    assert(memcmp(img_c.rgba, img_v.rgba, px_bytes) != 0);
    ush_image_deinit(&img_s);
    ush_image_deinit(&img_c);
    ush_image_deinit(&img_v);

    unlink(png_speech);
    unlink(png_cast);
    unlink(png_voice);
    unlink(log_path);
    unlink(shim_path);
    unlink(cat_path);
    unlink(sock_path);
    rmdir(cache_fari);
    rmdir(cache_home);
    rmdir(dir);
}

/* A snapshot whose "gemini" family holds `count` voices named V000.., after `extra` voices named N000... */
static char *big_cast_snapshot(size_t extra, size_t count, size_t routes) {
    size_t cap = 4096U + (extra + count) * 160U + routes * 160U;
    char *json = malloc(cap);
    assert(json != NULL);
    size_t n = (size_t)snprintf(json, cap,
                                "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\",\"cast\":{"
                                "\"families\":[{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,"
                                "\"accents\":[{\"id\":\"british\",\"label\":\"British\",\"support\":\"directed\"}],"
                                "\"voices\":[");
    for (size_t i = 0U; i < extra + count; ++i) {
        bool is_extra = i < extra;
        size_t k = is_extra ? i : i - extra;
        n += (size_t)snprintf(json + n, cap - n,
                              "%s{\"id\":\"%c%03zu\",\"label\":\"%c%03zu\",\"description\":\"calm\","
                              "\"gender\":\"%s\",\"accent\":\"%s\",\"unknown\":[{\"id\":\"x\"}]}",
                              (i > 0U) ? "," : "", is_extra ? 'N' : 'V', k, is_extra ? 'N' : 'V', k,
                              (k % 2U == 0U) ? "female" : "male", (k % 10U == 0U) ? "british" : "");
    }
    n += (size_t)snprintf(json + n, cap - n,
                          "]}],\"pins\":{\"Host\":{\"gemini\":\"V050\"}},\"last_reading\":{\"run_id\":\"r\",\"speakers\":["
                          "{\"name\":\"Narrator\",\"is_narrator\":true,\"voices\":{\"gemini\":\"V003\"}}]}},"
                          "\"items\":[");
    for (size_t i = 0U; i < routes; ++i) {
        n += (size_t)snprintf(json + n, cap - n,
                              "%s{\"kind\":\"route\",\"id\":\"r:%zu\",\"route\":\"r:%zu\",\"name\":\"Route %zu\","
                              "\"group\":\"G\"}",
                              (i > 0U) ? "," : "", i, i, i);
    }
    n += (size_t)snprintf(json + n, cap - n, "]}\n");
    assert(n < cap);
    return json;
}

static void test_voice_list_reaches_filters_and_keeps_geometry(void) {
    enum { VOICES = 2150, NARRATOR = 3 };
    char *json = big_cast_snapshot(0U, VOICES, 1U);
    fari_route_catalog *cat = calloc(1U, sizeof *cat);
    assert(cat != NULL && fari_catalog_parse_json(json, cat));
    free(json);
    fari_cast_family *fam = &cat->cast.families[0];
    assert(fam->voice_count == (size_t)VOICES);
    assert(strcmp(fam->voices[VOICES - 1].id, "V2149") == 0);

    assert(fari_cast_voice_matches(&fam->voices[0], "fem"));
    assert(!fari_cast_voice_matches(&fam->voices[0], "male")); /* V000 is female */
    assert(fari_cast_voice_matches(&fam->voices[10], " BRIT  v010"));
    assert(!fari_cast_voice_matches(&fam->voices[11], "british"));
    char detail[80];
    fari_cast_voice_detail(&fam->voices[10], detail, sizeof detail);
    assert(strcmp(detail, "british, female, calm") == 0);
    fari_cast_voice told = {.description = "British male", .gender = "male", .accent = "british"};
    fari_cast_voice_detail(&told, detail, sizeof detail);
    assert(strcmp(detail, "british, male") == 0);

    static const float sizes[2][2] = {{460.0f, 420.0f}, {340.0f, 210.0f}};
    static const char *const filters[4] = {NULL, "male", "british", "zzz"};
    for (int si = 0; si < (int)FARI_SKIN_COUNT * 2; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)(si / 2));
        float w = sizes[si % 2][0];
        float h = sizes[si % 2][1];
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_SPEECH, false, true);
        for (size_t fi = 0U; fi < 4U; ++fi) {
            fari_cast_family_set_filter(fam, filters[fi]);
            fari_settings_voice_layout L = fari_layout_settings_voice(sk, 1.0f, H.body, cat, 0, "Guest");
            fari_hit_ctx hc = {
                .mode = FARI_MODE_SETTINGS,
                .skin = sk,
                .scale = 1.0f,
                .width = w,
                .height = h,
                .settings_tab = FARI_SETTINGS_TAB_SPEECH,
                .settings_sub = FARI_SETTINGS_SUB_VOICE,
                .settings_cast_speaker = "Guest",
                .catalog = cat,
            };
            assert(L.narrator_voice_idx == NARRATOR);
            assert(L.list.y >= H.body.y && L.list.y + L.list.h <= H.body.y + H.body.h + 0.5f);
            size_t shown = 0U;
            for (int32_t v = 0; v < VOICES; ++v) {
                bool want = fari_cast_voice_matches(&fam->voices[v], filters[fi]);
                int32_t row = fari_settings_voice_row(&L, v);
                assert((row >= 0) == want);
                if (!want) {
                    continue;
                }
                ++shown;
                assert(fari_settings_voice_at_row(&L, (size_t)row) == v);
                if (v > 12 && v % 97 != 0 && v < VOICES - 12) {
                    continue; /* the ends and a sample between them */
                }
                /* From either end of the list, revealing the row puts all of it under the pointer. */
                for (int from = 0; from < 2; ++from) {
                    float scroll = fari_settings_voice_reveal(&L, v, (from == 0) ? 0.0f : L.content_h);
                    float top = L.list.y + (float)row * L.row_h - scroll;
                    assert(top >= L.list.y - 0.1f && top + L.row_h <= L.list.y + L.list.h + 0.1f);
                    hc.settings_scroll = scroll;
                    fari_hit_result hr = fari_hit_test(&hc, L.list.x + 20.0f, top + L.row_h * 0.5f);
                    if (v == NARRATOR) {
                        assert(hr.kind == FARI_HIT_DRAG);
                        continue;
                    }
                    assert(hr.kind == FARI_HIT_SETTINGS_VOICE_PICK && hr.item_index == v);
                    fari_rect pr = fari_settings_voice_preview_rect(&L, sk, 1.0f, (size_t)v, scroll);
                    hr = fari_hit_test(&hc, pr.x + pr.w * 0.5f, pr.y + pr.h * 0.5f);
                    assert(hr.kind == FARI_HIT_SETTINGS_VOICE_PREVIEW && hr.item_index == v);
                }
            }
            assert(L.row_count == shown + ((filters[fi] == NULL) ? 1U : 0U));

            /* An offset left over from a longer list is brought back before anything is hit. */
            hc.settings_scroll = 1.0e6f;
            int32_t last = fari_settings_voice_at_row(&L, L.row_count - 1U);
            fari_hit_result he = fari_hit_test(&hc, L.list.x + 20.0f,
                                               L.list.y + fminf(L.content_h, L.list.h) - L.row_h * 0.5f);
            if (shown == 0U) {
                assert(he.kind == FARI_HIT_DRAG);
                assert(fari_settings_voice_resolve(&L, 5) == FARI_VOICE_NONE);
                assert(fari_settings_voice_step(&L, 5, 1) == FARI_VOICE_NONE);
                continue;
            }
            assert(he.kind == FARI_HIT_SETTINGS_VOICE_PICK && he.item_index == last);

            /* The arrow keys visit every pickable row once and come round; long steps stop at the ends. */
            int32_t first = fari_settings_voice_resolve(&L, FARI_VOICE_NONE);
            int32_t at = first;
            size_t visited = 0U;
            do {
                assert(fari_settings_voice_pickable(&L, at));
                at = fari_settings_voice_step(&L, at, 1);
                ++visited;
            } while (at != first && visited <= L.row_count);
            size_t barred = fari_settings_voice_row(&L, NARRATOR) >= 0 ? 1U : 0U;
            assert(visited == L.row_count - barred);
            assert(fari_settings_voice_step(&L, first, -1) == last);
            assert(fari_settings_voice_step(&L, first, 5000) == last);
            assert(fari_settings_voice_step(&L, last, 5) == last);
            assert(fari_settings_voice_step(&L, last, -5000) == first);
        }
    }
    fari_catalog_deinit(cat);
    assert(cat->cast.families[0].voices == NULL);
    free(cat);
}

static void test_cli_args_grow_and_never_truncate(void) {
    fari_args a = {0};
    assert(fari_args_argv(&a) == NULL);
    char *longv = malloc(20001U);
    assert(longv != NULL);
    memset(longv, 'x', 20000U);
    longv[20000] = '\0';
    fari_args_add(&a, "fari");
    for (int i = 0; i < 300; ++i) {
        fari_args_option(&a, "--steer", longv);
    }
    fari_args_option(&a, "--absent", NULL);
    fari_args_option(&a, "--absent", "");
    fari_args_option(&a, "--steer", "-slowly");
    char *const *argv = fari_args_argv(&a);
    assert(argv != NULL && a.count == 602U && argv[602] == NULL);
    assert(strcmp(argv[599], "--steer") == 0 && strcmp(argv[600], longv) == 0);
    assert(strcmp(argv[601], "--steer=-slowly") == 0);
    /* A vector that lost a value launches nothing. */
    fari_args_add(&a, NULL);
    fari_args_add(&a, "later");
    assert(a.failed && fari_args_argv(&a) == NULL);
    fari_args_free(&a);
    assert(a.items == NULL && a.count == 0U);
    free(longv);
}

static void write_text_file(const char *path, const char *text) {
    char tmp[256];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    assert(f != NULL && fputs(text, f) >= 0);
    assert(fclose(f) == 0 && rename(tmp, path) == 0);
}

static bool wait_status_contains(const char *sock, const char *needle, char *resp, size_t cap) {
    for (int i = 0; i < 150; ++i) {
        if (send_ipc(sock, "{\"verb\":\"status\"}\n", resp, cap) && strstr(resp, needle) != NULL) {
            return true;
        }
        sleep_ms(20);
    }
    return false;
}

static double status_number(const char *resp, const char *key) {
    char k[64];
    snprintf(k, sizeof k, "\"%s\": ", key);
    const char *p = strstr(resp, k);
    assert(p != NULL);
    return strtod(p + strlen(k), NULL);
}

/* Waits for the preview shim to name its player process. */
static pid_t wait_preview_player(const char *dir, const char *voice) {
    char path[256];
    snprintf(path, sizeof path, "%s/player-%s", dir, voice);
    for (int i = 0; i < 150; ++i) {
        FILE *f = fopen(path, "r");
        int pid = 0;
        if (f != NULL) {
            int got = fscanf(f, "%d", &pid);
            fclose(f);
            if (got == 1 && pid > 0) {
                unlink(path);
                return (pid_t)pid;
            }
        }
        sleep_ms(20);
    }
    return -1;
}

/* A process nobody has reaped yet still answers a signal, so its state is read instead. */
static bool process_runs(pid_t pid) {
    char path[64];
    char buf[256] = "";
    snprintf(path, sizeof path, "/proc/%d/stat", (int)pid);
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return false;
    }
    (void)fread(buf, 1U, sizeof buf - 1U, f);
    fclose(f);
    const char *p = strrchr(buf, ')');
    return p != NULL && strlen(p) > 2U && p[2] != 'Z' && p[2] != 'X';
}

static bool wait_process_gone(pid_t pid) {
    for (int i = 0; i < 100 && process_runs(pid); ++i) {
        sleep_ms(10);
    }
    return !process_runs(pid);
}

static void test_offscreen_voice_list_preview_and_reload(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-voices-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char cache[64], cache_fari[80], cat_path[128], shim[128], log_path[128], sock[128], req[256];
    snprintf(cache, sizeof cache, "%s/cache", dir);
    snprintf(cache_fari, sizeof cache_fari, "%s/fari", cache);
    snprintf(cat_path, sizeof cat_path, "%s/ui-catalog.json", cache_fari);
    snprintf(shim, sizeof shim, "%s/shim.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/argv.log", dir);
    snprintf(sock, sizeof sock, "%s/ui.sock", dir);
    assert(mkdir(cache, 0755) == 0 && mkdir(cache_fari, 0755) == 0);
    /* The voices are not known yet when the overlay opens. */
    write_text_file(cat_path, "{\"items\":[{\"kind\":\"route\",\"id\":\"r:0\",\"route\":\"r:0\",\"name\":\"R\"}]}\n");
    char *json = big_cast_snapshot(0U, 60U, 12U);
    FILE *sh = fopen(shim, "w");
    assert(sh != NULL);
    /* The preview starts a player of its own, as the CLI does, and is slow to notice a signal. */
    fprintf(sh,
            "#!/bin/sh\n"
            "echo \"$*\" >> '%s'\n"
            "case \"$1 $2\" in\n"
            "'settings snapshot') cat '%s' ;;\n"
            "'voices preview') trap 'sleep 0.1; exit 130' TERM; sleep 60 & echo $! > '%s/p'; "
            "mv '%s/p' \"%s/player-$4\"; wait ;;\n"
            "esac\n",
            log_path, cat_path, dir, dir, dir);
    fclose(sh);
    assert(chmod(shim, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_CACHE_HOME", cache, 1);
        setenv("XDG_RUNTIME_DIR", dir, 1);
        setenv("FARI_BIN", shim, 1);
        execl(bin, bin, "--offscreen", "800x640", "--mode", "open", "--control-socket", sock, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    char resp[8192] = "";
    assert(wait_status_contains(sock, "\"ok\": true", resp, sizeof resp));

    /* Voices that arrive while the list is open show in it, at the pinned one; the last is reachable. */
    assert(send_ipc(sock, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Host\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_voice\": \"auto\"") != NULL);
    write_text_file(cat_path, json);
    free(json);
    assert(send_ipc(sock, "{\"verb\":\"settings_set\",\"arg\":\"speech.expression\",\"value\":\"clean\"}\n", resp,
                    sizeof resp));
    assert(wait_status_contains(sock, "\"settings_voice\": \"V050\"", resp, sizeof resp));
    assert(strstr(resp, "\"settings_sub\": \"voice\"") != NULL);
    assert(status_number(resp, "settings_scroll") > 0.0);
    assert(send_ipc(sock, "{\"verb\":\"settings_cast_move\",\"arg\":\"1000\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_voice\": \"V059\"") != NULL);
    double end = status_number(resp, "settings_scroll");
    assert(send_ipc(sock, "{\"verb\":\"settings_scroll\",\"arg\":\"bottom\"}\n", resp, sizeof resp));
    assert(fabs(status_number(resp, "settings_scroll") - end) < 0.2);

    /* A filter moves the cursor onto a match and pulls the scroll back; clearing keeps the voice in view. */
    assert(send_ipc(sock, "{\"verb\":\"settings_cast_filter\",\"arg\":\"british\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_voice\": \"V000\"") != NULL);
    assert(status_number(resp, "settings_scroll") < 1.0);
    assert(send_ipc(sock, "{\"verb\":\"settings_cast_move\",\"arg\":\"-1\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_voice\": \"V050\"") != NULL);
    assert(send_ipc(sock, "{\"verb\":\"settings_cast_filter\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"settings_voice\": \"V050\"") != NULL);
    double before = status_number(resp, "settings_scroll");
    assert(before > 0.0);

    /* Voices that arrive above the cursor move the list with it: same voice, still in view. */
    json = big_cast_snapshot(40U, 60U, 12U);
    write_text_file(cat_path, json);
    free(json);
    assert(send_ipc(sock, "{\"verb\":\"settings_set\",\"arg\":\"speech.expression\",\"value\":\"clean\"}\n", resp,
                    sizeof resp));
    bool moved = false;
    for (int i = 0; i < 150 && !moved; ++i) {
        sleep_ms(20);
        assert(send_ipc(sock, "{\"verb\":\"status\"}\n", resp, sizeof resp));
        moved = status_number(resp, "settings_scroll") > before + 100.0;
    }
    assert(moved && strstr(resp, "\"settings_voice\": \"V050\"") != NULL);

    /* A preview ends with its player when another starts, when the list closes, when the settings
     * close, when a reading starts, and when the overlay quits. */
    static const char *const enders[5] = {
        "{\"verb\":\"settings_cast_preview\",\"arg\":\"V002\"}\n",
        "{\"verb\":\"settings_back\"}\n",
        "{\"verb\":\"open\"}\n",
        "{\"verb\":\"speak\",\"text\":\"Hello\"}\n",
        "{\"verb\":\"stop\"}\n",
    };
    for (size_t i = 0U; i < 5U; ++i) {
        assert(send_ipc(sock, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"Host\"}\n", resp, sizeof resp));
        if (i == 3U) {
            /* From Compose, so that only the reading itself can end the preview. */
            assert(send_ipc(sock, "{\"verb\":\"open\"}\n", resp, sizeof resp));
            assert(send_ipc(sock, "{\"verb\":\"set_text\",\"text\":\"Hello\"}\n", resp, sizeof resp));
        }
        assert(send_ipc(sock, "{\"verb\":\"settings_cast_preview\",\"arg\":\"V001\"}\n", resp, sizeof resp));
        assert(strstr(resp, "\"voice_preview\": \"V001\"") != NULL);
        pid_t player = wait_preview_player(dir, "V001");
        assert(player > 0 && process_runs(player));
        assert(send_ipc(sock, enders[i], resp, sizeof resp));
        assert(wait_process_gone(player));
        if (i == 0U) {
            pid_t second = wait_preview_player(dir, "V002");
            assert(second > 0);
        }
    }
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    /* Listening writes no setting. */
    assert(!log_contains(log_path, "cast."));
    assert(!log_contains(log_path, "speech.voice"));

    unlink(cat_path);
    unlink(shim);
    unlink(log_path);
    unlink(sock);
    snprintf(req, sizeof req, "%s/player-V002", dir);
    unlink(req);
    snprintf(req, sizeof req, "%s/fonts.cache", cache_fari);
    unlink(req);
    rmdir(cache_fari);
    rmdir(cache);
    snprintf(req, sizeof req, "%s/fari", dir);
    rmdir(req);
    rmdir(dir);
}

static void test_offscreen_route_list_surface_follows_reload(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[] = "/tmp/fari-routes-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char cat_path[128], sock[128];
    snprintf(cat_path, sizeof cat_path, "%s/catalog.json", dir);
    snprintf(sock, sizeof sock, "%s/ui.sock", dir);
    char *big = big_cast_snapshot(0U, 1U, 14U);
    char *small = big_cast_snapshot(0U, 1U, 2U);
    write_text_file(cat_path, big);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_RUNTIME_DIR", dir, 1);
        setenv("FARI_BIN", "/bin/true", 1);
        execl(bin, bin, "--offscreen", "800x640", "--mode", "open", "--control-socket", sock, "--catalog-json",
              cat_path, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    char resp[8192] = "";
    assert(wait_status_contains(sock, "\"ok\": true", resp, sizeof resp));
    assert(send_ipc(sock, "{\"verb\":\"picker\",\"arg\":\"open\"}\n", resp, sizeof resp));
    double tall = status_number(resp, "surface_h");
    write_text_file(cat_path, small);
    char req[256];
    assert(send_ipc(sock, "{\"verb\":\"settings_set\",\"arg\":\"speech.expression\",\"value\":\"clean\"}\n", resp,
                    sizeof resp));
    double reloaded = tall;
    for (int i = 0; i < 150 && reloaded >= tall; ++i) {
        sleep_ms(20);
        assert(send_ipc(sock, "{\"verb\":\"status\"}\n", resp, sizeof resp));
        reloaded = status_number(resp, "surface_h");
    }
    double top = status_number(resp, "surface_top");
    assert(strstr(resp, "\"picker_open\": true") != NULL);
    assert(reloaded < tall);
    /* The surface has the very box a list opened on the new catalog gets. */
    assert(send_ipc(sock, "{\"verb\":\"picker\",\"arg\":\"close\"}\n", resp, sizeof resp));
    assert(send_ipc(sock, "{\"verb\":\"picker\",\"arg\":\"open\"}\n", resp, sizeof resp));
    assert(fabs(status_number(resp, "surface_h") - reloaded) < 0.5);
    assert(fabs(status_number(resp, "surface_top") - top) < 0.5);
    assert(send_ipc(sock, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    g_test_child_pid = 0;
    free(big);
    free(small);
    unlink(cat_path);
    unlink(sock);
    snprintf(req, sizeof req, "%s/fari", dir);
    rmdir(req);
    rmdir(dir);
}

static void test_settings_prep_inline_error_banner(void) {
    const char *snap_err =
        "{"
        "\"default_route\":\"local:kokoro\","
        "\"default_prep\":\"none\","
        "\"prep_entry\":\"\","
        "\"prep_fallback_entry\":\"\","
        "\"prep\":{\"error\":\"prep.entry references unknown prep entry 'groq:openai/gpt-oss-20b'\"},"
        "\"prep_entries\":["
        "  {\"id\":\"openrouter:deepseek/deepseek-v4.1-flash-1214\",\"backend\":\"openrouter\","
        "   \"model\":\"deepseek/deepseek-v4.1-flash-1214\",\"effort\":\"lowest\","
        "   \"label\":\"DeepSeek V4.1 Flash\",\"short\":\"DeepSeek Flash\",\"provider\":\"OpenRouter\","
        "   \"group\":\"API\",\"origin\":\"curated\",\"enabled\":true,\"hidden\":false,\"available\":true,"
        "   \"badge\":\"ZDR\",\"effort_supported\":true,\"pin\":null}"
        "],"
        "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]"
        "}";
    fari_route_catalog cat_err = {0};
    assert(fari_catalog_parse_json(snap_err, &cat_err));
    assert(strstr(cat_err.prep_error, "unknown prep entry") != NULL);

    fari_route_catalog cat_ok = cat_err;
    cat_ok.prep_error[0] = '\0';

    const fari_skin *skin = fari_skin_get(FARI_SKIN_LIQUID);
    fari_rect body = {16.0f, 56.0f, 428.0f, 320.0f};
    fari_settings_prep_layout L_ok = fari_layout_settings_prep(skin, 1.0f, body, &cat_ok, false);
    fari_settings_prep_layout L_err = fari_layout_settings_prep(skin, 1.0f, body, &cat_err, false);

    assert(L_ok.error_banner.h == 0.0f);
    assert(L_err.error_banner.h > 20.0f);
    assert(L_err.error_banner.y >= L_err.group_hdr.y + L_err.group_hdr.h);
    assert(L_err.list.y >= L_err.error_banner.y + L_err.error_banner.h);
    assert(L_err.list.y > L_ok.list.y);
}

static void test_settings_storage_helpers_layout_and_state_machine(void) {
    /* 1. Storage JSON parsing: valid envelope, error envelope, malformed, and all-zero. */
    const char *ok_json =
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":{"
        "\"root\":\"/home/user/.local/share/fari/library\",\"root_source\":\"default\","
        "\"library\":{\"bytes\":46137344,\"readings\":54,\"takes\":61},"
        "\"audio_cache\":{\"bytes\":169869312,\"entries\":120,\"max_bytes\":2147483648},"
        "\"prep_cache\":{\"bytes\":6291456,\"entries\":42,\"max_bytes\":268435456},"
        "\"total_bytes\":222298112,"
        "\"keep\":\"everything\",\"logs_keep\":true,\"prune_audio_days\":30}}";
    fari_storage_info info = {0};
    char err[128] = "";
    assert(fari_storage_parse_json(ok_json, &info, err, sizeof err));
    assert(info.valid);
    assert(err[0] == '\0');
    assert(strcmp(info.root_source, "default") == 0);
    assert(info.library_bytes == 46137344ULL);
    assert(info.library_readings == 54ULL);
    assert(info.library_takes == 61ULL);
    assert(info.audio_cache_bytes == 169869312ULL);
    assert(info.audio_cache_entries == 120ULL);
    assert(info.audio_cache_max_bytes == 2147483648ULL);
    assert(info.prep_cache_bytes == 6291456ULL);
    assert(info.prep_cache_entries == 42ULL);
    assert(info.prep_cache_max_bytes == 268435456ULL);
    assert(info.total_bytes == 222298112ULL);
    assert(strcmp(info.keep, "everything") == 0);
    assert(info.logs_keep);
    assert(info.prune_audio_days == 30);

    const char *err_json =
        "{\"schema\":\"fari.result/1\",\"ok\":false,\"error\":{\"code\":\"storage\",\"message\":\"disk unreadable\"}}";
    assert(!fari_storage_parse_json(err_json, &info, err, sizeof err));
    assert(strcmp(err, "disk unreadable") == 0);

    assert(!fari_storage_parse_json("{invalid", &info, err, sizeof err));
    assert(!fari_storage_parse_json("{\"ok\":true,\"result\":{}}", &info, err, sizeof err));

    const char *zero_json =
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":{"
        "\"root\":\"/tmp/lib\",\"root_source\":\"default\","
        "\"library\":{\"bytes\":0,\"readings\":0,\"takes\":0},"
        "\"audio_cache\":{\"bytes\":0,\"entries\":0,\"max_bytes\":2147483648},"
        "\"prep_cache\":{\"bytes\":0,\"entries\":0,\"max_bytes\":268435456},"
        "\"total_bytes\":0,\"keep\":\"nothing\",\"logs_keep\":false,\"prune_audio_days\":0}}";
    assert(fari_storage_parse_json(zero_json, &info, err, sizeof err));
    assert(info.total_bytes == 0ULL);
    assert(strcmp(info.keep, "nothing") == 0);
    assert(!info.logs_keep);
    assert(info.prune_audio_days == 0);

    /* 2. Byte size formatting (B, KB, MB, GB; one decimal under 10). */
    char sz[32];
    fari_format_bytes(0ULL, sz, sizeof sz);
    assert(strcmp(sz, "0 B") == 0);
    fari_format_bytes(512ULL, sz, sizeof sz);
    assert(strcmp(sz, "512 B") == 0);
    fari_format_bytes(1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "1 KB") == 0);
    fari_format_bytes(1536ULL, sz, sizeof sz);
    assert(strcmp(sz, "1.5 KB") == 0);
    fari_format_bytes(10ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "10 KB") == 0);
    fari_format_bytes(6ULL * 1024ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "6 MB") == 0);
    fari_format_bytes(6710886ULL, sz, sizeof sz); /* ~6.4 MB */
    assert(strcmp(sz, "6.4 MB") == 0);
    fari_format_bytes(44ULL * 1024ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "44 MB") == 0);
    fari_format_bytes(162ULL * 1024ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "162 MB") == 0);
    fari_format_bytes(212ULL * 1024ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "212 MB") == 0);
    fari_format_bytes(1610612736ULL, sz, sizeof sz); /* 1.5 GB */
    assert(strcmp(sz, "1.5 GB") == 0);
    fari_format_bytes(2ULL * 1024ULL * 1024ULL * 1024ULL, sz, sizeof sz);
    assert(strcmp(sz, "2 GB") == 0);

    /* 3. Stacked bar share math: all zero, single nonzero, minimum 3 px rule, sum == track_w. */
    float shares[3] = {1.0f, 1.0f, 1.0f};
    fari_storage_bar_shares(0ULL, 0ULL, 0ULL, 400.0f, 3.0f, shares);
    assert(shares[0] == 0.0f && shares[1] == 0.0f && shares[2] == 0.0f);

    fari_storage_bar_shares(0ULL, 500ULL, 0ULL, 400.0f, 3.0f, shares);
    assert(shares[0] == 0.0f && fabsf(shares[1] - 400.0f) < 0.01f && shares[2] == 0.0f);

    fari_storage_bar_shares(1000000ULL, 1000000ULL, 1ULL, 400.0f, 3.0f, shares);
    assert(shares[2] >= 3.0f - 0.001f);
    assert(shares[0] >= 3.0f && shares[1] >= 3.0f);
    assert(fabsf((shares[0] + shares[1] + shares[2]) - 400.0f) < 0.05f);

    fari_storage_bar_shares(1ULL, 1000000ULL, 1ULL, 400.0f, 3.0f, shares);
    assert(shares[0] >= 3.0f - 0.001f && shares[2] >= 3.0f - 0.001f);
    assert(fabsf((shares[0] + shares[1] + shares[2]) - 400.0f) < 0.05f);

    fari_storage_bar_shares(44ULL * 1024ULL * 1024ULL, 162ULL * 1024ULL * 1024ULL, 6ULL * 1024ULL * 1024ULL,
                            400.0f, 3.0f, shares);
    assert(shares[0] > 70.0f && shares[1] > 280.0f && shares[2] > 10.0f);
    assert(fabsf((shares[0] + shares[1] + shares[2]) - 400.0f) < 0.05f);

    /* 4. Clear arm / confirm / disarm state machine and 4 s timer. */
    fari_clear_arm_state arm = {0};
    assert(!fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 1000U));
    assert(fari_clear_arm_press(&arm, FARI_CLEAR_AUDIO, 1000U) == FARI_CLEAR_ACT_ARMED);
    assert(fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 1000U));
    assert(fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 4999U));
    assert(!fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 5000U));
    assert(!fari_clear_arm_tick(&arm, 4999U));
    assert(fari_clear_arm_tick(&arm, 5000U));
    assert(!fari_clear_arm_tick(&arm, 5001U));

    assert(fari_clear_arm_press(&arm, FARI_CLEAR_AUDIO, 10000U) == FARI_CLEAR_ACT_ARMED);
    assert(fari_clear_arm_press(&arm, FARI_CLEAR_AUDIO, 12500U) == FARI_CLEAR_ACT_CONFIRM);
    assert(!fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 12500U));

    /* Press after 4 s re-arms instead of confirming. */
    assert(fari_clear_arm_press(&arm, FARI_CLEAR_PREP, 20000U) == FARI_CLEAR_ACT_ARMED);
    assert(fari_clear_arm_press(&arm, FARI_CLEAR_PREP, 24500U) == FARI_CLEAR_ACT_ARMED);
    assert(fari_clear_arm_is_armed(&arm, FARI_CLEAR_PREP, 25000U));

    /* Switching targets arms the new target. */
    assert(fari_clear_arm_press(&arm, FARI_CLEAR_AUDIO, 25000U) == FARI_CLEAR_ACT_ARMED);
    assert(!fari_clear_arm_is_armed(&arm, FARI_CLEAR_PREP, 25000U));
    assert(fari_clear_arm_is_armed(&arm, FARI_CLEAR_AUDIO, 25000U));

    /* Explicit disarm. */
    assert(fari_clear_arm_disarm(&arm));
    assert(!fari_clear_arm_disarm(&arm));

    /* 5. Stepper bounds (1 to 365, step 1). */
    assert(fari_prune_days_clamp(-10) == 1);
    assert(fari_prune_days_clamp(0) == 1);
    assert(fari_prune_days_clamp(1) == 1);
    assert(fari_prune_days_clamp(30) == 30);
    assert(fari_prune_days_clamp(365) == 365);
    assert(fari_prune_days_clamp(999) == 365);
    assert(fari_prune_days_step(1, -1) == 1);
    assert(fari_prune_days_step(1, 1) == 2);
    assert(fari_prune_days_step(30, -1) == 29);
    assert(fari_prune_days_step(30, 1) == 31);
    assert(fari_prune_days_step(365, 1) == 365);
    assert(fari_prune_days_step(365, -1) == 364);

    /* 6. Keep level helpers and settings snapshot parsing. */
    assert(fari_keep_level_index("nothing") == 0);
    assert(fari_keep_level_index("text") == 1);
    assert(fari_keep_level_index("everything") == 2);
    assert(strcmp(fari_keep_level_value(0), "nothing") == 0);
    assert(strcmp(fari_keep_level_value(1), "text") == 0);
    assert(strcmp(fari_keep_level_value(2), "everything") == 0);

    const char *snap_json =
        "{\"default_route\":\"local:kokoro\",\"settings\":{"
        "\"library.keep\":{\"value\":\"text\",\"origin\":\"settings\",\"config_value\":\"everything\"},"
        "\"logs.keep\":{\"value\":false,\"origin\":\"settings\",\"config_value\":true},"
        "\"library.prune_audio_days\":{\"value\":45,\"origin\":\"settings\",\"config_value\":0}"
        "},\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}";
    fari_route_catalog *cat = calloc(1U, sizeof *cat);
    assert(cat != NULL);
    assert(fari_catalog_parse_json(snap_json, cat));
    assert(strcmp(cat->settings.library_keep.value, "text") == 0);
    assert(fari_setting_str_can_reset(&cat->settings.library_keep));
    assert(!cat->settings.logs_keep.value);
    assert(fari_setting_bool_can_reset(&cat->settings.logs_keep));
    assert(cat->settings.library_prune_audio_days.value == 45);
    assert(fari_setting_int_can_reset(&cat->settings.library_prune_audio_days));

    /* 7. ui-state.json persistence of prune_audio_days_last. */
    fari_ui_state_store st_save = {.prune_audio_days_last = 45};
    assert(fari_ui_state_save(&st_save));
    fari_ui_state_store st_load = {0};
    fari_ui_state_load(&st_load);
    assert(st_load.prune_audio_days_last == 45);
    assert(fari_ui_state_reset(&st_load));
    assert(st_load.prune_audio_days_last == (int32_t)FARI_PRUNE_DAYS_DEFAULT);

    /* 8. Storage tab layout and hit testing across all skins. */
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        float w = (sk->metrics.select == FARI_SELECT_TALLY) ? 484.0f : 460.0f;
        float h = 420.0f;
        fari_settings_header_layout H =
            fari_layout_settings_header(sk, 1.0f, w, h, FARI_SETTINGS_TAB_STORAGE, true, false);
        fari_settings_storage_layout L =
            fari_layout_settings_storage(sk, 1.0f, H.body, cat, FARI_CLEAR_AUDIO);
        assert(L.btn_clear_audio.w > L.btn_clear_prep.w);

        fari_hit_ctx ctx = {
            .mode = FARI_MODE_SETTINGS,
            .skin = sk,
            .scale = 1.0f,
            .width = w,
            .height = h,
            .has_back = true,
            .settings_tab = FARI_SETTINGS_TAB_STORAGE,
            .settings_clear_armed = FARI_CLEAR_AUDIO,
            .catalog = cat,
        };
        for (int ki = 0; ki < 3; ++ki) {
            fari_hit_result r =
                fari_hit_test(&ctx, L.keep_segs[ki].x + L.keep_segs[ki].w * 0.5f,
                              L.keep_segs[ki].y + L.keep_segs[ki].h * 0.5f);
            assert(r.kind == FARI_HIT_SETTINGS_KEEP && r.item_index == ki);
        }
        fari_hit_result hr_logs = fari_hit_test(&ctx, L.logs_row.x + 20.0f, L.logs_row.y + L.logs_row.h * 0.5f);
        assert(hr_logs.kind == FARI_HIT_SETTINGS_LOGS_KEEP);
        fari_hit_result hr_ca = fari_hit_test(&ctx, L.btn_clear_audio.x + 10.0f,
                                              L.btn_clear_audio.y + L.btn_clear_audio.h * 0.5f);
        assert(hr_ca.kind == FARI_HIT_SETTINGS_CLEAR_AUDIO);
        fari_hit_result hr_cp =
            fari_hit_test(&ctx, L.btn_clear_prep.x + 10.0f, L.btn_clear_prep.y + L.btn_clear_prep.h * 0.5f);
        assert(hr_cp.kind == FARI_HIT_SETTINGS_CLEAR_PREP);
        fari_hit_result hr_dec =
            fari_hit_test(&ctx, L.prune_dec.x + L.prune_dec.w * 0.5f, L.prune_dec.y + L.prune_dec.h * 0.5f);
        assert(hr_dec.kind == FARI_HIT_SETTINGS_PRUNE_DEC);
        fari_hit_result hr_inc =
            fari_hit_test(&ctx, L.prune_inc.x + L.prune_inc.w * 0.5f, L.prune_inc.y + L.prune_inc.h * 0.5f);
        assert(hr_inc.kind == FARI_HIT_SETTINGS_PRUNE_INC);
        fari_hit_result hr_tog =
            fari_hit_test(&ctx, L.prune_toggle.x + 12.0f, L.prune_toggle.y + L.prune_toggle.h * 0.5f);
        assert(hr_tog.kind == FARI_HIT_SETTINGS_PRUNE_TOGGLE);
    }
    free(cat);
}

static void test_recent_readings_parsing_formatting_layout_and_persistence(void) {
    /* 1. JSON parsing: envelope, error, empty list, missing optional fields, cap at 5. */
    fari_recent_list list = {0};
    char err[128] = "";
    const char *env_json =
        "{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":["
        "{\"id\":\"rdg_01\",\"title\":\"Harbour \\\"North\\\" bulletin\",\"kind\":\"speak\","
        "\"created_at\":\"2026-12-20T00:56:00Z\",\"voice\":\"Gemini Flash\",\"speakers\":3,"
        "\"has_audio\":true,\"audio_seconds\":339.0},"
        "{\"id\":\"rdg_02\",\"title\":\"Tide notes\",\"kind\":\"speak\","
        "\"created_at\":\"2026-12-19T19:22:00Z\",\"voice\":\"Kokoro\",\"speakers\":1,"
        "\"has_audio\":true,\"audio_seconds\":1034.0},"
        "{\"id\":\"rdg_03\",\"title\":\"Field checklist\",\"kind\":\"region\","
        "\"created_at\":\"2026-12-19T01:06:00Z\",\"voice\":\"\",\"speakers\":1,"
        "\"has_audio\":true,\"audio_seconds\":48.0},"
        "{\"id\":\"rdg_04\",\"title\":\"Workshop summary\",\"kind\":\"speak\","
        "\"created_at\":\"2026-12-15T12:00:00Z\",\"voice\":\"OpenAI\",\"speakers\":1,"
        "\"has_audio\":false,\"audio_seconds\":null},"
        "{\"id\":\"rdg_05\"},"
        "{\"id\":\"rdg_06\",\"title\":\"Sixth should be capped\"}"
        "]}";
    assert(fari_recent_parse_json(env_json, &list, err, sizeof err));
    assert(list.count == 5U);
    assert(strcmp(list.items[0].id, "rdg_01") == 0);
    assert(strcmp(list.items[0].title, "Harbour \"North\" bulletin") == 0);
    assert(strcmp(list.items[0].voice, "Gemini Flash") == 0);
    assert(list.items[0].speakers == 3);
    assert(list.items[0].has_audio);
    assert(list.items[0].has_duration && fabs(list.items[0].audio_seconds - 339.0) < 0.01);

    assert(strcmp(list.items[2].kind, "region") == 0);
    assert(list.items[2].voice[0] == '\0');
    assert(list.items[2].has_audio);

    assert(!list.items[3].has_audio);
    assert(!list.items[3].has_duration);

    /* Missing optional fields default cleanly. */
    assert(strcmp(list.items[4].id, "rdg_05") == 0);
    assert(list.items[4].title[0] == '\0');
    assert(strcmp(list.items[4].kind, "speak") == 0);
    assert(list.items[4].speakers == 1);
    assert(!list.items[4].has_audio);
    assert(!list.items[4].has_duration);

    /* Empty list succeeds with count == 0. */
    assert(fari_recent_parse_json("{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":[]}", &list, err, sizeof err));
    assert(list.count == 0U);

    /* Error envelope fails and captures message. */
    assert(!fari_recent_parse_json(
        "{\"schema\":\"fari.result/1\",\"ok\":false,\"error\":{\"code\":\"io\",\"message\":\"index busy\"}}", &list,
        err, sizeof err));
    assert(strcmp(err, "index busy") == 0);
    assert(!fari_recent_parse_json("not json", &list, err, sizeof err));

    /* 2. Duration formatting: m:ss and h:mm:ss at an hour or more. */
    char dbuf[32];
    fari_recent_format_duration(false, 12.0, dbuf, sizeof dbuf);
    assert(dbuf[0] == '\0');
    fari_recent_format_duration(true, 0.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "0:00") == 0);
    fari_recent_format_duration(true, 48.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "0:48") == 0);
    fari_recent_format_duration(true, 59.6, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "1:00") == 0);
    fari_recent_format_duration(true, 339.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "5:39") == 0);
    fari_recent_format_duration(true, 1034.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "17:14") == 0);
    fari_recent_format_duration(true, 3600.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "1:00:00") == 0);
    fari_recent_format_duration(true, 3909.0, dbuf, sizeof dbuf);
    assert(strcmp(dbuf, "1:05:09") == 0);

    /* 3. Meta line formatting with a fixed clock in UTC. */
    const char *prev_tz = getenv("TZ");
    char saved_tz[128] = "";
    bool had_tz = (prev_tz != NULL);
    if (had_tz) {
        snprintf(saved_tz, sizeof saved_tz, "%s", prev_tz);
    }
    setenv("TZ", "UTC", 1);
    tzset();

    /* Fixed clock: 2026-12-20T12:00:00Z */
    const int64_t now_utc = 1797768000LL;
    char mbuf[160];

    fari_recent_reading r_multi = {
        .id = "r1",
        .kind = "speak",
        .created_at = "2026-12-20T00:56:00Z",
        .voice = "Gemini Flash",
        .speakers = 3,
        .has_audio = true,
    };
    fari_recent_format_meta(&r_multi, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "Today 00:56, Gemini Flash, 3 voices") == 0);

    fari_recent_reading r_kokoro = {
        .id = "r2",
        .kind = "speak",
        .created_at = "2026-12-19T19:22:00Z",
        .voice = "Kokoro",
        .speakers = 1,
        .has_audio = true,
    };
    fari_recent_format_meta(&r_kokoro, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "Yesterday 19:22, Kokoro") == 0);

    fari_recent_reading r_region = {
        .id = "r3",
        .kind = "region",
        .created_at = "2026-12-19T01:06:00Z",
        .voice = "",
        .speakers = 1,
        .has_audio = true,
    };
    fari_recent_format_meta(&r_region, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "Yesterday 01:06, screen capture") == 0);

    fari_recent_reading r_region_voice = {
        .id = "r3b",
        .kind = "region",
        .created_at = "2026-12-19T01:06:00Z",
        .voice = "Kokoro",
        .speakers = 1,
        .has_audio = true,
    };
    fari_recent_format_meta(&r_region_voice, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "Yesterday 01:06, Kokoro, screen capture") == 0);

    fari_recent_reading r_older_text = {
        .id = "r4",
        .kind = "speak",
        .created_at = "2026-12-15T08:30:00Z",
        .voice = "OpenAI",
        .speakers = 1,
        .has_audio = false,
    };
    fari_recent_format_meta(&r_older_text, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "Dec 15, text only") == 0);

    fari_recent_reading r_nodate = {
        .id = "r5",
        .kind = "speak",
        .created_at = "",
        .voice = "OpenAI",
        .speakers = 2,
        .has_audio = true,
    };
    fari_recent_format_meta(&r_nodate, now_utc, mbuf, sizeof mbuf);
    assert(strcmp(mbuf, "OpenAI, 2 voices") == 0);

    if (had_tz) {
        setenv("TZ", saved_tz, 1);
    } else {
        unsetenv("TZ");
    }
    tzset();

    /* 4. Layout fit rule, row hit testing, and keyboard focus movement across all skins. */
    for (uint32_t si = 0U; si < (uint32_t)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t h_none = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 0U, false);
        uint32_t h_coll = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 5U, false);
        uint32_t h_exp = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 5U, true);
        assert(h_coll > h_none);
        assert(h_exp > h_coll);
        assert(h_exp <= 540U);

        /* At 1080p, all 5 expanded rows fit cleanly within the card without overlapping buttons. */
        fari_compose_layout L5 = fari_layout_compose_recent(sk, 1.0f, 460.0f, (float)h_exp, false, 5U, true);
        assert(L5.recent_visible && L5.recent_expanded && L5.recent_shown == 5U);
        assert(L5.recent_box.y >= L5.btn_speak.y + L5.btn_speak.h + 4.0f);
        assert(L5.recent_box.y + L5.recent_box.h <= (float)h_exp - sk->metrics.pad_bottom + 0.5f);

        /* Collapsed hit test hits FARI_HIT_RECENT_TOGGLE. */
        fari_compose_layout Lc = fari_layout_compose_recent(sk, 1.0f, 460.0f, (float)h_coll, false, 5U, false);
        assert(Lc.recent_visible && !Lc.recent_expanded && Lc.recent_shown == 0U);
        fari_hit_ctx ctx_c = {
            .mode = FARI_MODE_COMPOSE,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = (float)h_coll,
            .recent_count = 5U,
            .recent_expanded = false,
        };
        fari_hit_result hc = fari_hit_test(&ctx_c, Lc.recent_toggle.x + 20.0f,
                                           Lc.recent_toggle.y + Lc.recent_toggle.h * 0.5f);
        assert(hc.kind == FARI_HIT_RECENT_TOGGLE);
        assert(fari_cursor_for_hit(hc.kind, false) == FARI_CURSOR_POINTER);

        /* Expanded hit test hits header toggle and each row index 0..4. */
        fari_hit_ctx ctx_e = ctx_c;
        ctx_e.height = (float)h_exp;
        ctx_e.recent_expanded = true;
        fari_hit_result hhdr = fari_hit_test(&ctx_e, L5.recent_toggle.x + 20.0f,
                                             L5.recent_toggle.y + L5.recent_toggle.h * 0.5f);
        assert(hhdr.kind == FARI_HIT_RECENT_TOGGLE);
        for (size_t ri = 0U; ri < L5.recent_shown; ++ri) {
            fari_hit_result hr = fari_hit_test(&ctx_e, L5.recent_rows[ri].x + 24.0f,
                                               L5.recent_rows[ri].y + L5.recent_rows[ri].h * 0.5f);
            assert(hr.kind == FARI_HIT_RECENT_ROW && hr.item_index == (int32_t)ri);
            assert(fari_cursor_for_hit(hr.kind, false) == FARI_CURSOR_POINTER);
            fari_rect trash = fari_recent_delete_rect(L5.recent_rows[ri], 1.0f);
            fari_hit_result hd = fari_hit_test(&ctx_e, trash.x + trash.w * 0.5f, trash.y + trash.h * 0.5f);
            assert(hd.kind == FARI_HIT_RECENT_DELETE && hd.item_index == (int32_t)ri);
        }

        /* Fit rule: when card height is constrained so 5 rows exceed height, fewer rows are shown with no clipping. */
        uint32_t h_tight = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 580U, 5U, true);
        assert(h_tight <= 348U);
        fari_compose_layout Lt = fari_layout_compose_recent(sk, 1.0f, 460.0f, (float)h_tight, false, 5U, true);
        assert(Lt.recent_visible && Lt.recent_expanded);
        assert(Lt.recent_shown >= 1U && Lt.recent_shown < 5U);
        assert(Lt.recent_box.y >= Lt.btn_speak.y + Lt.btn_speak.h + 4.0f);
        assert(Lt.recent_box.y + Lt.recent_box.h <= (float)h_tight - sk->metrics.pad_bottom + 0.5f);
    }

    /* Keyboard focus movement. */
    assert(fari_recent_focus_move(-1, 0U, 1) == -1);
    assert(fari_recent_focus_move(-1, 4U, 1) == 0);
    assert(fari_recent_focus_move(0, 4U, 1) == 1);
    assert(fari_recent_focus_move(3, 4U, 1) == 3);
    assert(fari_recent_focus_move(3, 4U, -1) == 2);
    assert(fari_recent_focus_move(0, 4U, -1) == -1);
    assert(fari_recent_focus_move(-1, 4U, -1) == -1);
    assert(fari_recent_focus_move(5, 3U, 0) == 2);

    /* 5. Collapse and expand persistence round-trip in ui-state.json. */
    char tmp_dir[] = "/tmp/fari-recent-state-XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);
    const char *prev_state = getenv("XDG_STATE_HOME");
    char saved_state[512] = "";
    bool had_state = (prev_state != NULL);
    if (had_state) {
        snprintf(saved_state, sizeof saved_state, "%s", prev_state);
    }
    setenv("XDG_STATE_HOME", tmp_dir, 1);

    fari_ui_state_store st = {.prune_audio_days_last = 30, .recent_expanded = true, .keep_nothing = true};
    assert(fari_ui_state_save(&st));
    fari_ui_state_store loaded = {0};
    fari_ui_state_load(&loaded);
    assert(loaded.recent_expanded == true);
    assert(loaded.keep_nothing == true);
    loaded.keep_nothing = false;

    loaded.recent_expanded = false;
    assert(fari_ui_state_save(&loaded));
    fari_ui_state_store loaded2 = {0};
    fari_ui_state_load(&loaded2);
    assert(loaded2.recent_expanded == false);
    assert(loaded2.keep_nothing == false);

    assert(fari_ui_state_reset(&loaded2));
    if (had_state) {
        setenv("XDG_STATE_HOME", saved_state, 1);
    } else {
        unsetenv("XDG_STATE_HOME");
    }
    char sub[600];
    snprintf(sub, sizeof sub, "%s/fari", tmp_dir);
    (void)rmdir(sub);
    (void)rmdir(tmp_dir);
}

static void test_offscreen_recent_readings_fetch_toggle_and_activation(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || bin[0] == '\0') {
        return;
    }
    char dir[] = "/tmp/fari-recent-e2e-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char state_dir[192];
    char cfg_dir[192];
    char cache_dir[192];
    char data_dir[192];
    char rt_dir[192];
    char sock_path[224];
    char cat_path[224];
    char shim_path[224];
    char log_path[224];
    char fail_flag[224];
    snprintf(state_dir, sizeof state_dir, "%s/state", dir);
    snprintf(cfg_dir, sizeof cfg_dir, "%s/config", dir);
    snprintf(cache_dir, sizeof cache_dir, "%s/cache", dir);
    snprintf(data_dir, sizeof data_dir, "%s/data", dir);
    snprintf(rt_dir, sizeof rt_dir, "%s/runtime", dir);
    snprintf(sock_path, sizeof sock_path, "%s/recent.sock", rt_dir);
    snprintf(cat_path, sizeof cat_path, "%s/catalog.json", dir);
    snprintf(shim_path, sizeof shim_path, "%s/fari-shim.sh", dir);
    snprintf(log_path, sizeof log_path, "%s/argv.log", dir);
    snprintf(fail_flag, sizeof fail_flag, "%s/fail-readings", dir);
    assert(mkdir(state_dir, 0700) == 0);
    assert(mkdir(cfg_dir, 0700) == 0);
    assert(mkdir(cache_dir, 0700) == 0);
    assert(mkdir(data_dir, 0700) == 0);
    assert(mkdir(rt_dir, 0700) == 0);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"local:kokoro\",\"default_prep\":\"none\","
          "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n",
          cf);
    fclose(cf);

    FILE *sf = fopen(shim_path, "w");
    assert(sf != NULL);
    fprintf(sf,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> \"%s\"\n"
            "if [ \"$1\" = \"readings\" ]; then\n"
            "  if [ -f \"%s\" ]; then\n"
            "    echo 'boom' >&2\n"
            "    exit 1\n"
            "  fi\n"
            "  printf '{\"schema\":\"fari.result/1\",\"ok\":true,\"result\":["
            "{\"id\":\"rdg_audio01\",\"title\":\"Audio item\",\"kind\":\"speak\","
            "\"created_at\":\"2026-12-20T09:00:00Z\",\"voice\":\"Kokoro\",\"speakers\":1,"
            "\"has_audio\":true,\"audio_seconds\":125.0},"
            "{\"id\":\"rdg_text02\",\"title\":\"Text item\",\"kind\":\"speak\","
            "\"created_at\":\"2026-12-19T09:00:00Z\",\"voice\":\"OpenAI\",\"speakers\":1,"
            "\"has_audio\":false,\"audio_seconds\":null}]}\\n'\n"
            "  exit 0\n"
            "fi\n"
            "SFD=\"\"\n"
            "while [ $# -gt 0 ]; do\n"
            "  if [ \"$1\" = \"--status-fd\" ]; then SFD=\"$2\"; shift 2; continue; fi\n"
            "  shift\n"
            "done\n"
            "if [ -n \"$SFD\" ]; then\n"
            "  printf '{\"event\":\"accepted\",\"route\":\"local:kokoro\"}\\n' >&$SFD\n"
            "fi\n"
            "exit 0\n",
            log_path, fail_flag);
    fclose(sf);
    assert(chmod(shim_path, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("FARI_DAEMON_ENABLED", "0", 1);
        setenv("XDG_STATE_HOME", state_dir, 1);
        setenv("XDG_CONFIG_HOME", cfg_dir, 1);
        setenv("XDG_CACHE_HOME", cache_dir, 1);
        setenv("XDG_DATA_HOME", data_dir, 1);
        setenv("XDG_RUNTIME_DIR", rt_dir, 1);
        setenv("FARI_BIN", shim_path, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "640x920", "--mode", "open", "--control-socket", sock_path, "--catalog-json",
              cat_path, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 150; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"recent_state\": \"ready\"") != NULL) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"recent_count\": 2") != NULL);
    assert(strstr(resp, "\"recent_expanded\": false") != NULL);
    assert(wait_log_contains(log_path, "readings --json --limit 5"));

    /* Expand and confirm persistence in ui-state.json. */
    assert(send_ipc(sock_path, "{\"verb\":\"recent\",\"arg\":\"expand\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"recent_expanded\": true") != NULL);
    char state_file[256];
    snprintf(state_file, sizeof state_file, "%s/fari/ui-state.json", state_dir);
    assert(log_contains(state_file, "\"recent_expanded\": true"));

    /* Failed refresh keeps the previous list (recent_count stays 2) and stays in compose without error. */
    FILE *ff = fopen(fail_flag, "w");
    assert(ff != NULL);
    fclose(ff);
    assert(send_ipc(sock_path, "{\"verb\":\"recent\",\"arg\":\"refresh\"}\n", resp, sizeof resp));
    bool saw_err = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"recent_state\": \"error\"") != NULL) {
            saw_err = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_err);
    assert(strstr(resp, "\"recent_count\": 2") != NULL);
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    unlink(fail_flag);

    /* Activate audio row 0 -> spawns `fari replay rdg_audio01` and morphs to playback. */
    assert(send_ipc(sock_path, "{\"verb\":\"recent_activate\",\"arg\":\"0\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    assert(wait_log_contains(log_path, "replay rdg_audio01 --status-fd "));

    /* Return to compose and activate text-only row 1 -> spawns `fari script render rdg_text02`. */
    assert(send_ipc(sock_path, "{\"verb\":\"back\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);
    assert(send_ipc(sock_path, "{\"verb\":\"recent_activate\",\"arg\":\"1\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    assert(wait_log_contains(log_path, "script render rdg_text02 --surface overlay --status-fd "));

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    g_test_child_pid = 0;
    unlink(sock_path);
    unlink(cat_path);
    unlink(shim_path);
    unlink(log_path);
    unlink(state_file);
    char state_fari[224];
    snprintf(state_fari, sizeof state_fari, "%s/fari", state_dir);
    (void)rmdir(state_fari);
    (void)rmdir(state_dir);
    (void)rmdir(cfg_dir);
    (void)rmdir(cache_dir);
    (void)rmdir(data_dir);
    (void)rmdir(rt_dir);
    (void)rmdir(dir);
}

static void test_capture_region_dodge(void) {
    fari_geom cur = {.margin_left = 700, .margin_top = 480, .width = 480, .height = 84};

    /* Non-overlapping on same monitor. */
    fari_capture_dodge_result r =
        fari_dodge_capture_region(cur, 0, 0, 1920, 1080, 100, 100, 400, 300, 16);
    assert(!r.overlaps && !r.moved && !r.hide_needed);
    assert(r.geom.margin_left == cur.margin_left && r.geom.margin_top == cur.margin_top);

    /* Non-overlapping when capture is on a different monitor. */
    r = fari_dodge_capture_region(cur, 1920, 0, 1920, 1080, 700, 480, 480, 200, 16);
    assert(!r.overlaps && !r.moved && !r.hide_needed);

    /* Overlapping on a secondary monitor with positive global x offset. */
    r = fari_dodge_capture_region(cur, 1920, 0, 1920, 1080, 1920 + 680, 440, 500, 200, 16);
    assert(r.overlaps && r.moved && !r.hide_needed);
    assert(r.geom.margin_top + (int32_t)r.geom.height <= 440 - 16 || r.geom.margin_top >= 440 + 200 + 16);

    /* Overlapping on a secondary monitor with negative global x offset. */
    fari_geom left_cur = {.margin_left = 100, .margin_top = 400, .width = 400, .height = 80};
    r = fari_dodge_capture_region(left_cur, -1920, 0, 1920, 1080, -1920 + 50, 360, 450, 220, 16);
    assert(r.overlaps && r.moved && !r.hide_needed);
    assert(r.geom.margin_top + (int32_t)r.geom.height <= 360 - 16 || r.geom.margin_top >= 360 + 220 + 16);

    /* Padded clearance triggers dodge when raw rects are only 8px apart. */
    r = fari_dodge_capture_region(cur, 0, 0, 1920, 1080, 700, 480 - 108, 400, 100, 16);
    assert(r.overlaps && r.moved && !r.hide_needed);
    assert(r.geom.margin_top >= 480 - 8 + 16);

    /* Dodge prefers right when top, bottom, and left are blocked. */
    fari_geom near_tl = {.margin_left = 40, .margin_top = 40, .width = 400, .height = 80};
    r = fari_dodge_capture_region(near_tl, 0, 0, 1920, 1080, 0, 0, 500, 1080, 16);
    assert(r.overlaps && r.moved && !r.hide_needed);
    assert(r.geom.margin_left == 516);
    assert(r.geom.margin_top == 40);

    /* Dodge prefers left when right edge is blocked. */
    fari_geom near_tr = {.margin_left = 1480, .margin_top = 40, .width = 400, .height = 80};
    r = fari_dodge_capture_region(near_tr, 0, 0, 1920, 1080, 1400, 0, 520, 1080, 16);
    assert(r.overlaps && r.moved && !r.hide_needed);
    assert(r.geom.margin_left == 1400 - 16 - 400);

    /* Fullscreen capture requires hiding for the grab frame. */
    r = fari_dodge_capture_region(cur, 0, 0, 1920, 1080, 0, 0, 1920, 1080, 16);
    assert(r.overlaps && !r.moved && r.hide_needed);

    /* Zero-sized capture region is ignored safely. */
    r = fari_dodge_capture_region(cur, 0, 0, 1920, 1080, 700, 480, 0, 100, 16);
    assert(!r.overlaps && !r.moved && !r.hide_needed);
}

static bool areas_apart(fari_area a, fari_area b) {
    return a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
}

static void test_scroll_button_place(void) {
    enum { W = 98, H = 36, GAP = 10 };
    const fari_area two[] = {{0, 0, 1920, 1080}, {1920, -200, 2560, 1440}};
    const fari_area far_card = {5000, 5000, 10, 10};
    fari_area at = {0};

    /* Below the right corner, then above, right and left as room runs out. */
    assert(fari_place_beside_region(two, 1U, (fari_area){400, 300, 500, 200}, far_card, W, H, GAP, &at) == 0);
    assert(at.x == 900 - W && at.y == 510);
    assert(fari_place_beside_region(two, 1U, (fari_area){400, 700, 500, 380}, far_card, W, H, GAP, &at) == 0);
    assert(at.x == 900 - W && at.y == 700 - GAP - H);
    assert(fari_place_beside_region(two, 1U, (fari_area){400, 0, 500, 1080}, far_card, W, H, GAP, &at) == 0);
    assert(at.x == 910 && at.y == 1080 - GAP - H);
    assert(fari_place_beside_region(two, 1U, (fari_area){400, 0, 1520, 1080}, far_card, W, H, GAP, &at) == 0);
    assert(at.x == 400 - GAP - W);

    /* No room: the whole output, a gap too small on every side, nothing selected. */
    assert(fari_place_beside_region(two, 1U, two[0], far_card, W, H, GAP, &at) == -1);
    assert(fari_place_beside_region(two, 1U, (fari_area){30, 30, 1860, 1020}, far_card, W, H, GAP, &at) == -1);
    assert(fari_place_beside_region(two, 1U, (fari_area){30, 30, 0, 10}, far_card, W, H, GAP, &at) == -1);
    assert(fari_place_beside_region(two, 1U, (fari_area){-900, 0, 300, 300}, far_card, W, H, GAP, &at) == -1);

    /* The card holds the first place. */
    fari_area region = {400, 300, 500, 200};
    fari_area card = {700, 516, 470, 66};
    assert(fari_place_beside_region(two, 1U, region, card, W, H, GAP, &at) == 0);
    assert(at.y == 300 - GAP - H && areas_apart(at, card));

    /* The second output, at an offset, and a region across both: the corner decides. */
    assert(fari_place_beside_region(two, 2U, (fari_area){2000, -100, 300, 200}, far_card, W, H, GAP, &at) == 1);
    assert(at.x == 2300 - W && at.y == 110);
    assert(fari_place_beside_region(two, 2U, (fari_area){1800, 200, 300, 200}, far_card, W, H, GAP, &at) == 1);
    assert(at.x == 2100 - W && at.y == 410);
    /* An output filled to the brim leaves the other one that the region touches. */
    assert(fari_place_beside_region(two, 2U, (fari_area){1700, -200, 2780, 1440}, far_card, W, H, GAP, &at) == 0);
    assert(at.x + W <= 1700);

    /* Wherever a region lies, the button is whole on its output and off the region and the card. */
    const int32_t xs[] = {-40, 0, 3, 700, 1500, 1890, 1919, 1990, 4300};
    const int32_t ys[] = {-230, -200, 0, 5, 500, 1000, 1070, 1200};
    const int32_t sizes[] = {1, 40, 300, 1080, 2600};
    size_t placed = 0U;
    for (size_t i = 0U; i < sizeof xs / sizeof xs[0]; ++i) {
        for (size_t j = 0U; j < sizeof ys / sizeof ys[0]; ++j) {
            for (size_t k = 0U; k < 25U; ++k) {
                region = (fari_area){xs[i], ys[j], sizes[k / 5U], sizes[k % 5U]};
                card = (fari_area){xs[i] - 100, ys[j] + sizes[k % 5U] + 16, 470, 66};
                int32_t o = fari_place_beside_region(two, 2U, region, card, W, H, GAP, &at);
                if (o < 0) {
                    continue;
                }
                placed += 1U;
                assert(at.w == W && at.h == H && areas_apart(at, region) && areas_apart(at, card));
                assert(at.x >= two[o].x && at.y >= two[o].y && at.x + W <= two[o].x + two[o].w &&
                       at.y + H <= two[o].y + two[o].h);
            }
        }
    }
    assert(placed > 200U);
}

static void test_scroll_offer_on_cards(void) {
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_job_layout none = fari_layout_job_offer(sk, 1.0f, 470.0f, 66.0f, FARI_JOB_LOADING, false);
        fari_job_layout job = fari_layout_job_offer(sk, 1.0f, 470.0f, 66.0f, FARI_JOB_LOADING, true);
        assert(none.btn_scroll.w <= 0.0f && job.btn_scroll.w > 0.0f);
        assert(job.message_area.x + job.message_area.w < job.btn_scroll.x);
        assert(job.btn_scroll.x + job.btn_scroll.w < job.btn_back.x);
        /* A scroll under way offers Finish alone. */
        assert(fari_layout_job_offer(sk, 1.0f, 470.0f, 66.0f, FARI_JOB_CAPTURING, true).btn_scroll.w <= 0.0f);
        fari_nowplaying_layout np = fari_layout_nowplaying_offer(sk, 1.0f, 470.0f, 300.0f, true, NULL, true);
        assert(np.title.x + np.title.w < np.btn_scroll.x && np.btn_scroll.x + np.btn_scroll.w < np.btn_new.x);
        assert(np.title.w > 100.0f);
        fari_hit_ctx c = {.mode = FARI_MODE_PLAYBACK, .skin = sk, .scale = 1.0f, .width = 470.0f, .height = 66.0f,
                          .job_state = FARI_JOB_LOADING, .scroll_offered = true};
        assert(fari_hit_test(&c, job.btn_scroll.x + 4.0f, job.btn_scroll.y + 4.0f).kind == FARI_HIT_BTN_SCROLL);
        c.scroll_offered = false;
        assert(fari_hit_test(&c, job.btn_scroll.x + 4.0f, job.btn_scroll.y + 4.0f).kind == FARI_HIT_DRAG);
        c = (fari_hit_ctx){.mode = FARI_MODE_NOWPLAYING, .skin = sk, .scale = 1.0f, .width = 470.0f, .height = 300.0f,
                           .has_audio = true, .footer_badge = true, .scroll_offered = true};
        assert(fari_hit_test(&c, np.btn_scroll.x + 4.0f, np.btn_scroll.y + 4.0f).kind == FARI_HIT_BTN_SCROLL);
    }

    fari_status_event ev;
    assert(fari_status_parse_line("{\"event\":\"recognized\",\"capture\":\"cap-1\",\"text_path\":\"/run/t.txt\","
                                  "\"picture_path\":\"/run/p.jxl\",\"geometry\":\"1,2 3x4\",\"chars\":9}", &ev));
    assert(ev.kind == FARI_STATUS_RECOGNIZED && strcmp(ev.capture, "cap-1") == 0);
    assert(strcmp(ev.text_path, "/run/t.txt") == 0 && strcmp(ev.picture_path, "/run/p.jxl") == 0);
    assert(!fari_status_parse_line("{\"event\":\"recognized\",\"capture\":\"cap-1\"}", &ev));
    char at[64];
    assert(fari_capture_record_picture("{\"path\":\"/a/b.png\"}", "/d", at, sizeof at) && strcmp(at, "/a/b.png") == 0);
    assert(fari_capture_record_picture("{\"path\":\"b.png\"}", "/d", at, sizeof at) && strcmp(at, "/d/b.png") == 0);
    assert(!fari_capture_record_picture("{\"strips\":[{\"path\":\"s.png\"}]}", "/d", at, sizeof at) && at[0] == '\0');
    assert(fari_status_parse_line("{\"event\":\"capture_region\",\"mode\":\"scroll\",\"geometry\":\"1,2 3x4\"}", &ev));
    assert(!ev.scroll);
    assert(fari_status_parse_line(
        "{\"event\":\"capture_region\",\"mode\":\"single\",\"geometry\":\"1,2 3x4\",\"scroll\":true}", &ev));
    assert(ev.scroll && !ev.clear);
    assert(fari_status_parse_line("{\"event\":\"capture_region\",\"mode\":\"single\",\"geometry\":\"1,2 3x4\","
                                  "\"scroll\":true,\"clear\":true}", &ev));
    assert(ev.clear);
    assert(fari_status_parse_line("{\"event\":\"recognized\",\"capture\":\"c\",\"text_path\":\"/t\",\"languages\":[\"de\"],"
                                  "\"warnings\":[\"Read with Tesseract. It \\\"failed\\\".\",\"Second.\"]}", &ev));
    assert(strcmp(ev.warning, "Read with Tesseract. It \"failed\".") == 0 && ev.facts.language[0] == '\0');
    char first[64];
    fari_first_sentence(ev.warning, first, sizeof first);
    assert(strcmp(first, "Read with Tesseract") == 0);
    fari_first_sentence("Version 1.2 has no data for de.", first, sizeof first);
    assert(strcmp(first, "Version 1.2 has no data for de") == 0);
    assert(fari_status_parse_line("{\"event\":\"recognized\",\"capture\":\"c\",\"text_path\":\"/t\",\"warnings\":[]}", &ev));
    assert(ev.warning[0] == '\0');
}

/* The row of settings in the words a person reads. */
static void test_text_reader_line(void) {
    static const struct {
        const char *result;
        const char *line;
        bool settings;
    } cases[] = {
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"ppocr/small\",\"label\":\"PP-OCR small\",\"state\":\"ready\","
         "\"suggested\":null", "PP-OCR small", true},
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"tesseract/system\",\"label\":\"Tesseract\",\"state\":\"ready\","
         "\"suggested\":{\"reader\":\"ppocr/small\",\"label\":\"PP-OCR small\",\"download_bytes\":39100000}",
         "Tesseract. PP-OCR small can be added, 39 MB", true},
        {"\"rotulus\":true,\"settings\":false,\"reader\":\"tesseract\",\"label\":\"Tesseract\",\"state\":\"ready\","
         "\"suggested\":{\"reader\":\"a/b\",\"label\":\"B\",\"download_bytes\":null}", "Tesseract. B can be added", false},
        {"\"rotulus\":false,\"settings\":false,\"reader\":\"tesseract\",\"label\":\"Tesseract\",\"state\":\"ready\"",
         "Tesseract. Rotulus is not installed", false},
        {"\"rotulus\":false,\"settings\":false,\"reader\":\"tesseract\",\"label\":\"Tesseract\","
         "\"state\":\"unavailable\"", "Rotulus and Tesseract are not installed", false},
        {"\"rotulus\":false,\"settings\":false,\"reader\":\"\",\"label\":\"\",\"state\":\"unavailable\"",
         "Rotulus is not installed", false},
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"\",\"label\":\"\",\"state\":\"unavailable\"",
         "No text reader is ready", true},
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"ppocr/small\",\"label\":\"PP-OCR small\","
         "\"state\":\"not-enabled\"", "PP-OCR small, not installed", true},
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"ppocr/small\",\"label\":\"PP-OCR small\",\"state\":\"damaged\"",
         "PP-OCR small, damaged", true},
        {"\"rotulus\":true,\"settings\":true,\"reader\":\"x/y\",\"label\":\"Cloud\",\"state\":\"ready\","
         "\"network\":\"example.com\"", "Cloud, sends pictures to example.com", true},
    };
    for (size_t i = 0U; i < sizeof cases / sizeof cases[0]; ++i) {
        char json[512];
        char line[192];
        fari_text_reader r = {0};
        snprintf(json, sizeof json, "{\"ok\":true,\"result\":{%s}}", cases[i].result);
        assert(fari_text_reader_parse_json(json, &r) && r.known && r.settings == cases[i].settings);
        fari_text_reader_line(&r, line, sizeof line);
        assert(strcmp(line, cases[i].line) == 0);
        char small[12];
        fari_text_reader_line(&r, small, sizeof small);
        assert(strlen(small) < sizeof small);
    }
    fari_text_reader kept = {.known = true, .settings = true};
    assert(!fari_text_reader_parse_json("", &kept) && !fari_text_reader_parse_json("{\"ok\":false}", &kept));
    assert(kept.known && kept.settings);

    assert(fari_reading_language("en") == NULL && fari_reading_language("en-GB") == NULL);
    assert(fari_reading_language("") == NULL && fari_reading_language("auto") == NULL);
    assert(strcmp(fari_reading_language("pt-BR"), "Portuguese") == 0);
    assert(strcmp(fari_reading_language("eo"), "eo") == 0 && strcmp(fari_reading_language("enm"), "enm") == 0);
}

static bool extract_test_json_int(const char *json, const char *key, int32_t *out) {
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
    ++p;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    char *endp = NULL;
    long v = strtol(p, &endp, 10);
    if (endp == p) {
        return false;
    }
    *out = (int32_t)v;
    return true;
}

static void test_offscreen_capture_ux_lifecycle(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char dir[128];
    snprintf(dir, sizeof dir, "/tmp/fari-ui-capux-%d", (int)getpid());
    char rt_dir[160], state_dir[160], cfg_dir[160], cache_dir[160], data_dir[160], rot_dir[192];
    char sock_path[192], cat_path[192], shim_path[192], mode_path[192], ack_log[192], png_path[192];
    snprintf(rt_dir, sizeof rt_dir, "%s/rt", dir);
    snprintf(state_dir, sizeof state_dir, "%s/state", dir);
    snprintf(cfg_dir, sizeof cfg_dir, "%s/cfg", dir);
    snprintf(cache_dir, sizeof cache_dir, "%s/cache", dir);
    snprintf(data_dir, sizeof data_dir, "%s/data", dir);
    snprintf(rot_dir, sizeof rot_dir, "%s/rotulus", rt_dir);
    snprintf(sock_path, sizeof sock_path, "%s/ui.sock", rt_dir);
    snprintf(cat_path, sizeof cat_path, "%s/cat.json", dir);
    snprintf(shim_path, sizeof shim_path, "%s/fake_fari.py", dir);
    snprintf(mode_path, sizeof mode_path, "%s/mode.txt", dir);
    snprintf(ack_log, sizeof ack_log, "%s/ack.log", dir);
    snprintf(png_path, sizeof png_path, "%s/capturing.png", dir);
    (void)mkdir(dir, 0700);
    (void)mkdir(rt_dir, 0700);
    (void)mkdir(rot_dir, 0700);
    (void)mkdir(state_dir, 0700);
    (void)mkdir(cfg_dir, 0700);
    (void)mkdir(cache_dir, 0700);
    (void)mkdir(data_dir, 0700);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"fixture:tone\",\"default_prep\":\"none\",\"prep_on_backend\":\"groq\","
          "\"items\":[{\"kind\":\"route\",\"id\":\"fixture:tone\",\"label\":\"fixture:tone\","
          "\"route\":\"fixture:tone\",\"badge\":\"local\",\"price_per_1k\":0.0}]}\n",
          cf);
    fclose(cf);

    FILE *sf = fopen(shim_path, "w");
    assert(sf != NULL);
    fputs("#!/usr/bin/env python3\n"
          "import json, os, signal, struct, sys, time\n"
          "args = sys.argv[1:]\n"
          "def opt(name):\n"
          "    return int(args[args.index(name) + 1]) if name in args else None\n"
          "sfd = opt('--status-fd')\n"
          "pfd = opt('--pcm-fd')\n"
          "afd = opt('--capture-ack-fd')\n"
          "mode = open(os.environ['CAP_MODE_FILE']).read().strip()\n"
          "def emit(ev, **kw):\n"
          "    kw['schema'] = 'fari/status-1'\n"
          "    kw['event'] = ev\n"
          "    os.write(sfd, (json.dumps(kw) + '\\n').encode())\n"
          "if mode == 'cancel':\n"
          "    emit('selecting', mode='scroll')\n"
          "    time.sleep(0.05)\n"
          "    emit('cancelled', mode='scroll', reason='user')\n"
          "    sys.exit(130)\n"
          "got_finish = False\n"
          "def on_usr1(_s, _f):\n"
          "    global got_finish\n"
          "    got_finish = True\n"
          "signal.signal(signal.SIGUSR1, on_usr1)\n"
          "emit('selecting', mode='scroll')\n"
          "geom = os.environ['CAP_GEOM']\n"
          "time.sleep(0.05)\n"
          "emit('capture_region', geometry=geom, mode='scroll')\n"
          "ack = os.read(afd, 32)\n"
          "if ack == b'covered\\n':\n"
          "    emit('capture_region', geometry=geom, mode='scroll', clear=True)\n"
          "    ack = os.read(afd, 32)\n"
          "open(os.environ['CAP_ACK_LOG'], 'w').write(ack.decode('utf-8', 'replace'))\n"
          "emit('capturing', geometry=geom, mode='scroll')\n"
          "deadline = time.monotonic() + 5.0\n"
          "while not got_finish and time.monotonic() < deadline:\n"
          "    time.sleep(0.02)\n"
          "if not got_finish:\n"
          "    sys.exit(3)\n"
          "emit('ocr', mode='scroll', geometry=geom)\n"
          "time.sleep(0.20)\n"
          "emit('accepted', route='fixture:tone')\n"
          "emit('synthesizing', route='fixture:tone')\n"
          "hdr = b'FARIPCM1' + struct.pack('<IHH I', 24000, 1, 2, 0)\n"
          "pcm = b'\\x00\\x00' * 4800\n"
          "chunk = struct.pack('<I', len(pcm)) + pcm\n"
          "eof = struct.pack('<I', 0)\n"
          "os.write(pfd, hdr + chunk + eof)\n"
          "os.close(pfd)\n"
          "emit('first_audio', route='fixture:tone')\n"
          "emit('playing', route='fixture:tone')\n"
          "emit('text', index=1, start_sample=0, sample_rate=24000, text='Captured scroll words.')\n"
          "emit('complete', route='fixture:tone')\n",
          sf);
    fclose(sf);
    assert(chmod(shim_path, 0755) == 0);

    FILE *mf = fopen(mode_path, "w");
    assert(mf != NULL);
    fputs("scroll", mf);
    fclose(mf);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("XDG_RUNTIME_DIR", rt_dir, 1);
        setenv("XDG_STATE_HOME", state_dir, 1);
        setenv("XDG_CONFIG_HOME", cfg_dir, 1);
        setenv("XDG_CACHE_HOME", cache_dir, 1);
        setenv("XDG_DATA_HOME", data_dir, 1);
        setenv("FARI_BIN", shim_path, 1);
        setenv("CAP_MODE_FILE", mode_path, 1);
        setenv("CAP_ACK_LOG", ack_log, 1);
        setenv("CAP_GEOM", "0,420 1280x300", 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "1280x720", "--mode", "open", "--control-socket", sock_path,
              "--catalog-json", cat_path, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = pid;

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    int32_t orig_left = 0, orig_top = 0;
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);

    /* Start supervised scroll capture overlapping the bottom pill so dodge moves it upward. */
    assert(send_ipc(sock_path, "{\"verb\":\"capture_scroll\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    bool saw_capturing = false;
    for (int i = 0; i < 150; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"job_state\": \"capturing\"") != NULL) {
            saw_capturing = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_capturing);
    assert(wait_log_contains(ack_log, "ok"));
    int32_t dodged_top = 0;
    int32_t pill_h = 0;
    assert(extract_test_json_int(resp, "margin_top", &dodged_top));
    assert(extract_test_json_int(resp, "height", &pill_h));
    assert(dodged_top + pill_h <= 420 - 16);

    char dump_req[256];
    snprintf(dump_req, sizeof dump_req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_path);
    assert(send_ipc(sock_path, dump_req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL);
    struct stat pst = {0};
    assert(stat(png_path, &pst) == 0 && pst.st_size > 1000);

    /* Finish capture -> transitions to OCR (restoring pill position) -> playback audio. */
    assert(send_ipc(sock_path, "{\"verb\":\"finish_capture\"}\n", resp, sizeof resp));
    bool saw_playing = false;
    for (int i = 0; i < 200; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"job_state\": \"playing\"") != NULL &&
            strstr(resp, "\"has_audio\": true") != NULL) {
            saw_playing = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_playing);

    /* Confirm pill restored below the temporary dodge region after OCR began. */
    assert(extract_test_json_int(resp, "margin_left", &orig_left));
    assert(extract_test_json_int(resp, "margin_top", &orig_top));
    assert(orig_top > dodged_top);
    assert(send_ipc(sock_path, "{\"verb\":\"back\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"compose\"") != NULL);

    /* Test cancellation returns cleanly to compose with no error. */
    mf = fopen(mode_path, "w");
    assert(mf != NULL);
    fputs("cancel", mf);
    fclose(mf);
    assert(send_ipc(sock_path, "{\"verb\":\"capture_scroll\"}\n", resp, sizeof resp));
    bool saw_cancel_back = false;
    for (int i = 0; i < 150; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"mode\": \"compose\"") != NULL &&
            strstr(resp, "\"job_state\": \"idle\"") != NULL) {
            saw_cancel_back = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_cancel_back);
    assert(strstr(resp, "\"job_error\": \"\"") != NULL);

    /* Test external global rotulus session detection + Finish signalling. */
    pid_t ext = fork();
    assert(ext >= 0);
    if (ext == 0) {
        /* Default SIGUSR1 terminates sleep cleanly so we can verify delivery. */
        execlp("sleep", "sleep", "30", (char *)NULL);
        _exit(127);
    }
    char sess_path[224];
    snprintf(sess_path, sizeof sess_path, "%s/session.json", rot_dir);
    FILE *rs = fopen(sess_path, "w");
    assert(rs != NULL);
    fprintf(rs, "{\"pid\": %d, \"geometry\": \"0,0 400x300\"}\n", (int)ext);
    fclose(rs);
    assert(send_ipc(sock_path, "{\"verb\":\"open\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    assert(strstr(resp, "\"job_state\": \"capturing\"") != NULL);
    int32_t ext_reported = 0;
    assert(extract_test_json_int(resp, "external_capture_pid", &ext_reported));
    assert(ext_reported == (int32_t)ext);
    assert(send_ipc(sock_path, "{\"verb\":\"finish_capture\"}\n", resp, sizeof resp));
    int ext_status = 0;
    assert(waitpid(ext, &ext_status, 0) == ext);
    assert(WIFSIGNALED(ext_status) && WTERMSIG(ext_status) == SIGUSR1);
    unlink(sess_path);

    assert(send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    g_test_child_pid = 0;

    unlink(sock_path);
    unlink(cat_path);
    unlink(shim_path);
    unlink(mode_path);
    unlink(ack_log);
    unlink(png_path);
    char state_fari[224];
    snprintf(state_fari, sizeof state_fari, "%s/fari", state_dir);
    (void)rmdir(rot_dir);
    (void)rmdir(state_fari);
    (void)rmdir(state_dir);
    (void)rmdir(cfg_dir);
    (void)rmdir(cache_dir);
    (void)rmdir(data_dir);
    (void)rmdir(rt_dir);
    (void)rmdir(dir);
}

typedef struct test_fake_clip {
    const char *text;
    size_t len;
    ush_status status;
    int get_calls;
    int free_calls;
} test_fake_clip;

static ush_status test_fake_clip_get(void *userdata, char **out_utf8, size_t *out_len) {
    test_fake_clip *fc = userdata;
    fc->get_calls++;
    if (fc->status != USH_OK) {
        *out_utf8 = NULL;
        *out_len = 0U;
        return fc->status;
    }
    if (fc->text == NULL || fc->len == 0U) {
        *out_utf8 = NULL;
        *out_len = 0U;
        return USH_OK;
    }
    char *copy = malloc(fc->len + 1U);
    assert(copy != NULL);
    memcpy(copy, fc->text, fc->len);
    copy[fc->len] = '\0';
    *out_utf8 = copy;
    *out_len = fc->len;
    return USH_OK;
}

static void test_fake_clip_free(void *userdata, char *utf8) {
    test_fake_clip *fc = userdata;
    fc->free_calls++;
    free(utf8);
}

static bool test_paste_replace_helper(ush_text_area *ta, const ush_clipboard_ops *clip, float vw, float vh,
                                      uint64_t now_ms, bool *out_would_speak) {
    *out_would_speak = false;
    char *clip_utf8 = NULL;
    size_t clip_len = 0U;
    ush_status st = clip->get_text(clip->userdata, &clip_utf8, &clip_len);
    if (st != USH_OK || clip_utf8 == NULL || clip_len == 0U) {
        if (clip_utf8 != NULL) {
            clip->free_text(clip->userdata, clip_utf8);
        }
        return false;
    }
    bool has_valid = false;
    for (size_t i = 0U; i < clip_len; ++i) {
        unsigned char b = (unsigned char)clip_utf8[i];
        if (b != 0U && ((b >= 0x20U && b != 0x7FU) || b == '\n' || b == '\r' || b == '\t')) {
            has_valid = true;
            break;
        }
    }
    bool changed = false;
    if (has_valid) {
        ush_text_area_select_all(ta);
        assert(ush_text_area_insert_utf8(ta, clip_utf8, clip_len, now_ms, vw, vh, NULL, &changed) == USH_OK);
    }
    clip->free_text(clip->userdata, clip_utf8);
    if (has_valid) {
        ush_text_view tv = ush_text_area_text(ta);
        for (size_t i = 0U; i < tv.len; ++i) {
            if (tv.data[i] != ' ' && tv.data[i] != '\t' && tv.data[i] != '\n' && tv.data[i] != '\r') {
                *out_would_speak = true;
                break;
            }
        }
    }
    return has_valid;
}

static bool test_files_equal(const char *pa, const char *pb) {
    FILE *fa = fopen(pa, "rb");
    FILE *fb = fopen(pb, "rb");
    if (fa == NULL || fb == NULL) {
        if (fa != NULL) {
            fclose(fa);
        }
        if (fb != NULL) {
            fclose(fb);
        }
        return false;
    }
    bool eq = true;
    unsigned char ba[4096];
    unsigned char bb[4096];
    for (;;) {
        size_t na = fread(ba, 1U, sizeof ba, fa);
        size_t nb = fread(bb, 1U, sizeof bb, fb);
        if (na != nb || (na > 0U && memcmp(ba, bb, na) != 0)) {
            eq = false;
            break;
        }
        if (na == 0U) {
            break;
        }
    }
    fclose(fa);
    fclose(fb);
    return eq;
}

static void test_compose_text_quick_actions(void) {
    /* 1. Skin-proportional sizing, uniform scaling, and hit-testing invariants across all 5 skins and 4 scales. */
    const float expected_pill_h[FARI_SKIN_COUNT] = {
        [FARI_SKIN_STUDIO] = 24.0f,
        [FARI_SKIN_READER] = 25.0f,
        [FARI_SKIN_GLASS] = 26.0f,
        [FARI_SKIN_LIQUID] = 28.0f,
        [FARI_SKIN_CONSOLE] = 21.0f,
    };
    const float expected_lane_h[FARI_SKIN_COUNT] = {
        [FARI_SKIN_STUDIO] = 32.0f,
        [FARI_SKIN_READER] = 33.0f,
        [FARI_SKIN_GLASS] = 34.0f,
        [FARI_SKIN_LIQUID] = 36.0f,
        [FARI_SKIN_CONSOLE] = 28.0f,
    };
    const fari_text_action_metrics m_liquid =
        fari_compose_text_action_metrics(&fari_skin_get(FARI_SKIN_LIQUID)->metrics, 1.0f);
    const fari_text_action_metrics m_glass =
        fari_compose_text_action_metrics(&fari_skin_get(FARI_SKIN_GLASS)->metrics, 1.0f);
    const fari_text_action_metrics m_reader =
        fari_compose_text_action_metrics(&fari_skin_get(FARI_SKIN_READER)->metrics, 1.0f);
    const fari_text_action_metrics m_studio =
        fari_compose_text_action_metrics(&fari_skin_get(FARI_SKIN_STUDIO)->metrics, 1.0f);
    const fari_text_action_metrics m_console =
        fari_compose_text_action_metrics(&fari_skin_get(FARI_SKIN_CONSOLE)->metrics, 1.0f);
    assert(m_liquid.pill_h > m_glass.pill_h && m_glass.pill_h > m_reader.pill_h &&
           m_reader.pill_h > m_studio.pill_h && m_studio.pill_h > m_console.pill_h);
    assert(m_liquid.lane_h > m_glass.lane_h && m_glass.lane_h > m_reader.lane_h &&
           m_reader.lane_h > m_studio.lane_h && m_studio.lane_h > m_console.lane_h);

    const float scales[4] = {1.0f, 1.25f, 1.5f, 2.0f};
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        fari_text_action_metrics tm1 = fari_compose_text_action_metrics(&sk->metrics, 1.0f);
        assert(fabsf(tm1.pill_h - expected_pill_h[si]) < 0.01f);
        assert(fabsf(tm1.lane_h - expected_lane_h[si]) < 0.01f);
        assert(fabsf(tm1.icon_btn_w - (expected_pill_h[si] + 2.0f)) < 0.01f);
        assert(tm1.pill_h >= 21.0f && tm1.pill_h <= 28.0f);
        assert(tm1.pill_h < sk->metrics.btn_h * 0.72f);

        fari_compose_layout cl1 =
            fari_layout_compose(sk, 1.0f, 460.0f,
                                (float)fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 0U, false),
                                true);

        for (int ki = 0; ki < 4; ++ki) {
            float s = scales[ki];
            fari_text_action_metrics tm = fari_compose_text_action_metrics(&sk->metrics, s);
            uint32_t auto_h = fari_compose_auto_height_recent(sk, s, 0.0f, 0.0f, 0U, 1080U, 0U, false);
            float w = 460.0f * s;
            float h = (float)auto_h;
            fari_compose_layout cl = fari_layout_compose(sk, s, w, h, true);

            /* Always-reserved skin-proportional bottom lane inside text_area. */
            assert(fabsf(cl.text_action_lane.h - tm.lane_h) < 0.01f);
            assert(fabsf(cl.text_action_pill.h - tm.pill_h) < 0.01f);
            assert(fabsf((cl.text_action_lane.y + cl.text_action_lane.h) - (cl.text_area.y + cl.text_area.h)) < 0.5f);
            assert(cl.text_inner.y + cl.text_inner.h <= cl.text_action_lane.y - tm.lane_gap + 0.5f);
            assert(cl.text_inner.h >= 16.0f * s - 0.5f);

            /* Uniform scaling by s across metrics and pill/button geometry (including s = 1.25f). */
            assert(fabsf(tm.lane_h - tm1.lane_h * s) < 0.01f);
            assert(fabsf(tm.lane_gap - tm1.lane_gap * s) < 0.01f);
            assert(fabsf(tm.pill_h - tm1.pill_h * s) < 0.01f);
            assert(fabsf(tm.pill_inset_b - tm1.pill_inset_b * s) < 0.01f);
            assert(fabsf(tm.pill_inset_r - tm1.pill_inset_r * s) < 0.01f);
            assert(fabsf(tm.hint_pad_l - tm1.hint_pad_l * s) < 0.01f);
            assert(fabsf(tm.hint_gap_r - tm1.hint_gap_r * s) < 0.01f);
            assert(fabsf(tm.pad_out - tm1.pad_out * s) < 0.01f);
            assert(fabsf(tm.paste_pad_l - tm1.paste_pad_l * s) < 0.01f);
            assert(fabsf(tm.paste_pad_r - tm1.paste_pad_r * s) < 0.01f);
            assert(fabsf(tm.icon_gap - tm1.icon_gap * s) < 0.01f);
            assert(fabsf(tm.paste_icon_sz - tm1.paste_icon_sz * s) < 0.01f);
            assert(fabsf(tm.select_icon_sz - tm1.select_icon_sz * s) < 0.01f);
            assert(fabsf(tm.close_icon_sz - tm1.close_icon_sz * s) < 0.01f);
            assert(fabsf(tm.sep_h - tm1.sep_h * s) < 0.01f);
            assert(fabsf(tm.sep_w - tm1.sep_w * s) < 0.01f);
            assert(fabsf(tm.sep_space - tm1.sep_space * s) < 0.01f);
            assert(fabsf(tm.icon_btn_w - tm1.icon_btn_w * s) < 0.01f);
            assert(fabsf(tm.icon_btn_gap - tm1.icon_btn_gap * s) < 0.01f);
            assert(fabsf(cl.text_action_pill.w - cl1.text_action_pill.w * s) < 0.02f);
            assert(fabsf(cl.text_action_pill.h - cl1.text_action_pill.h * s) < 0.02f);
            assert(fabsf(cl.btn_text_paste.w - cl1.btn_text_paste.w * s) < 0.02f);
            assert(fabsf(cl.btn_text_paste.h - cl1.btn_text_paste.h * s) < 0.02f);
            assert(fabsf(cl.btn_text_select_all.w - cl1.btn_text_select_all.w * s) < 0.02f);
            assert(fabsf(cl.btn_text_clear.w - cl1.btn_text_clear.w * s) < 0.02f);

            /* Pill fits completely inside the lane; buttons stay inside pill; hint never overlaps pill. */
            assert(cl.text_action_pill.x >= cl.text_action_lane.x);
            assert(cl.text_action_pill.x + cl.text_action_pill.w <= cl.text_action_lane.x + cl.text_action_lane.w + 0.5f);
            assert(cl.text_action_pill.y >= cl.text_action_lane.y);
            assert(cl.text_action_pill.y + cl.text_action_pill.h <= cl.text_action_lane.y + cl.text_action_lane.h + 0.5f);
            assert(cl.btn_text_ghost.x >= cl.text_action_pill.x);
            assert(fabsf(cl.btn_text_ghost.w - cl.btn_text_clear.w) < 0.01f);
            assert(cl.btn_text_paste.x >= cl.btn_text_ghost.x + cl.btn_text_ghost.w);
            assert(cl.btn_undo.x >= cl.text_action_hint.x);
            assert(cl.btn_undo.x + cl.btn_undo.w <= cl.text_action_hint.x + cl.text_action_hint.w + 0.01f);
            assert(cl.btn_text_paste.y >= cl.text_action_pill.y);
            assert(cl.btn_text_paste.y + cl.btn_text_paste.h <= cl.text_action_pill.y + cl.text_action_pill.h + 0.01f);
            assert(cl.btn_text_select_all.x >= cl.btn_text_paste.x + cl.btn_text_paste.w);
            assert(cl.btn_text_clear.x >= cl.btn_text_select_all.x + cl.btn_text_select_all.w);
            assert(cl.btn_text_clear.x + cl.btn_text_clear.w <= cl.text_action_pill.x + cl.text_action_pill.w + 0.01f);
            assert(cl.text_action_hint.x + cl.text_action_hint.w <= cl.text_action_pill.x - 1.0f);

            /* Hit-testing routes each button cleanly, masks when picker_open, falls through above pill. */
            fari_hit_ctx ctx = {
                .mode = FARI_MODE_COMPOSE,
                .skin = sk,
                .scale = s,
                .width = w,
                .height = h,
                .has_audio = true,
                .picker_open = false,
            };
            fari_hit_result hp = fari_hit_test(&ctx, cl.btn_text_paste.x + cl.btn_text_paste.w * 0.5f,
                                               cl.btn_text_paste.y + cl.btn_text_paste.h * 0.5f);
            fari_hit_result hs = fari_hit_test(&ctx, cl.btn_text_select_all.x + cl.btn_text_select_all.w * 0.5f,
                                               cl.btn_text_select_all.y + cl.btn_text_select_all.h * 0.5f);
            fari_hit_result hc = fari_hit_test(&ctx, cl.btn_text_clear.x + cl.btn_text_clear.w * 0.5f,
                                               cl.btn_text_clear.y + cl.btn_text_clear.h * 0.5f);
            assert(hp.kind == FARI_HIT_BTN_TEXT_PASTE);
            assert(hs.kind == FARI_HIT_BTN_TEXT_SELECT_ALL);
            assert(hc.kind == FARI_HIT_BTN_TEXT_CLEAR);
            assert(fari_cursor_for_hit(hp.kind, false) == FARI_CURSOR_POINTER);
            assert(fari_cursor_for_hit(hs.kind, false) == FARI_CURSOR_POINTER);
            assert(fari_cursor_for_hit(hc.kind, false) == FARI_CURSOR_POINTER);

            fari_hit_result hg = fari_hit_test(&ctx, cl.btn_text_ghost.x + cl.btn_text_ghost.w * 0.5f,
                                               cl.btn_text_ghost.y + cl.btn_text_ghost.h * 0.5f);
            assert(hg.kind == FARI_HIT_BTN_TEXT_GHOST);
            /* Undo is a target only while a deletion can be undone. */
            float undo_x = cl.btn_undo.x + cl.btn_undo.w * 0.5f;
            float undo_y = cl.btn_undo.y + cl.btn_undo.h * 0.5f;
            assert(fari_hit_test(&ctx, undo_x, undo_y).kind == FARI_HIT_TEXT_AREA);
            ctx.undo_visible = true;
            assert(fari_hit_test(&ctx, undo_x, undo_y).kind == FARI_HIT_BTN_UNDO);
            ctx.undo_visible = false;

            /* Area above the lane routes to FARI_HIT_TEXT_AREA. */
            fari_hit_result ht =
                fari_hit_test(&ctx, cl.text_inner.x + cl.text_inner.w * 0.5f, cl.text_inner.y + 4.0f * s);
            assert(ht.kind == FARI_HIT_TEXT_AREA);
            /* Empty hint portion of lane falls through to FARI_HIT_TEXT_AREA. */
            fari_hit_result hl =
                fari_hit_test(&ctx, cl.text_action_hint.x + 6.0f * s, cl.text_action_hint.y + 6.0f * s);
            assert(hl.kind == FARI_HIT_TEXT_AREA);

            /* Masked when picker_open is true. */
            ctx.picker_open = true;
            fari_hit_result hm = fari_hit_test(&ctx, cl.btn_text_paste.x + cl.btn_text_paste.w * 0.5f,
                                               cl.btn_text_paste.y + cl.btn_text_paste.h * 0.5f);
            assert(hm.kind != FARI_HIT_BTN_TEXT_PASTE);
            assert(hm.kind != FARI_HIT_BTN_TEXT_SELECT_ALL);
            assert(hm.kind != FARI_HIT_BTN_TEXT_CLEAR);
        }
    }

    /* 2. Fade-animated inline hover hint state machine (130 ms in, 150 ms out, reduced-motion snap). */
    float alpha = 0.0f;
    uint64_t last_ms = 0U;
    char hint[64] = "";
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, NULL, 1000U, false));
    assert(alpha == 0.0f && hint[0] == '\0');
    /* Start hover enter after resting idle: first frame initializes timer without snapping. */
    assert(fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, "Paste clipboard (Shift: speak)", 5000U,
                               false));
    assert(alpha == 0.0f && strcmp(hint, "Paste clipboard (Shift: speak)") == 0);
    assert(fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, "Paste clipboard (Shift: speak)", 5065U,
                               false));
    assert(alpha > 0.45f && alpha < 0.55f);
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, "Paste clipboard (Shift: speak)", 5130U,
                                false));
    assert(alpha == 1.0f && last_ms == 0U);
    /* Switch hint text while visible stays at 1.0. */
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, "Clear text", 6000U, false));
    assert(alpha == 1.0f && strcmp(hint, "Clear text") == 0);
    /* Hover leave fades out over 150 ms while keeping previous text until alpha hits 0. */
    assert(fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, NULL, 9000U, false));
    assert(alpha == 1.0f && strcmp(hint, "Clear text") == 0);
    assert(fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, NULL, 9075U, false));
    assert(alpha > 0.45f && alpha < 0.55f && strcmp(hint, "Clear text") == 0);
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, NULL, 9150U, false));
    assert(alpha == 0.0f && hint[0] == '\0' && last_ms == 0U);
    /* Snap mode (reduced motion / settled offscreen). */
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, "Select all (Ctrl+A)", 9500U, true));
    assert(alpha == 1.0f && strcmp(hint, "Select all (Ctrl+A)") == 0);
    assert(!fari_text_hint_step(&alpha, &last_ms, hint, sizeof hint, NULL, 9600U, true));
    assert(alpha == 0.0f && hint[0] == '\0');

    /* 3. Editor actions (Select all, Clear + Undo, Paste & replace + Undo, empty/null clipboard, scroll clearance). */
    ush_text_area *ta = NULL;
    assert(ush_text_area_open(&ta) == USH_OK && ta != NULL);
    bool changed = false;
    bool would_speak = false;

    /* Select all on empty buffer is a clean no-op. */
    ush_text_area_select_all(ta);
    assert(!ush_text_area_has_selection(ta));

    /* Paste into empty buffer works and sets text cleanly. */
    test_fake_clip fc = {.text = "Hello world", .len = 11U, .status = USH_OK};
    ush_clipboard_ops clip = {.get_text = test_fake_clip_get, .free_text = test_fake_clip_free, .userdata = &fc};
    assert(test_paste_replace_helper(ta, &clip, 400.0f, 80.0f, 100U, &would_speak));
    assert(would_speak && fc.get_calls == 1 && fc.free_calls == 1);
    assert(strcmp(ush_text_area_text(ta).data, "Hello world") == 0);

    /* Select all selects full buffer. */
    ush_text_area_select_all(ta);
    size_t ss = 0U, se = 0U;
    ush_text_area_selection_range(ta, &ss, &se);
    assert(ush_text_area_has_selection(ta) && ss == 0U && se == 11U);

    /* Empty clipboard and all-NUL clipboard leave existing text untouched. */
    fc = (test_fake_clip){.text = "", .len = 0U, .status = USH_OK};
    assert(!test_paste_replace_helper(ta, &clip, 400.0f, 80.0f, 200U, &would_speak));
    assert(!would_speak && strcmp(ush_text_area_text(ta).data, "Hello world") == 0);
    fc = (test_fake_clip){.text = "\0\0", .len = 2U, .status = USH_OK};
    assert(!test_paste_replace_helper(ta, &clip, 400.0f, 80.0f, 250U, &would_speak));
    assert(!would_speak && strcmp(ush_text_area_text(ta).data, "Hello world") == 0);

    /* Paste & replace replaces entire text and preserves Ctrl+Z undo. */
    fc = (test_fake_clip){.text = "Replacement line", .len = 16U, .status = USH_OK};
    assert(test_paste_replace_helper(ta, &clip, 400.0f, 80.0f, 300U, &would_speak));
    assert(would_speak && strcmp(ush_text_area_text(ta).data, "Replacement line") == 0);
    assert(ush_text_area_undo(ta, 350U, 400.0f, 80.0f, NULL, &changed) == USH_OK && changed);
    assert(strcmp(ush_text_area_text(ta).data, "Hello world") == 0);

    /* Clear empties text and Ctrl+Z undo restores original text. */
    assert(ush_text_area_clear(ta, &changed) == USH_OK && changed);
    assert(ush_text_area_text(ta).len == 0U);
    assert(ush_text_area_undo(ta, 400U, 400.0f, 80.0f, NULL, &changed) == USH_OK && changed);
    assert(strcmp(ush_text_area_text(ta).data, "Hello world") == 0);

    /* Whitespace-only paste replaces text without triggering Shift+Paste speak. */
    fc = (test_fake_clip){.text = "   \n\t", .len = 5U, .status = USH_OK};
    assert(test_paste_replace_helper(ta, &clip, 400.0f, 80.0f, 450U, &would_speak));
    assert(!would_speak);

    /* Scroll-to-bottom brings the last line cleanly above text_action_lane.y on every skin. */
    const char *ml = "Line 1\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7\nLine 8\nLine 9\nLine 10\nLine 11\nLine 12";
    assert(ush_text_area_set_text(ta, ml, strlen(ml)) == USH_OK);
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t sh = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 0U, false);
        fari_compose_layout sl = fari_layout_compose(sk, 1.0f, 460.0f, (float)sh, false);
        ush_text_area_ensure_layout(ta, sl.text_inner.w, NULL);
        (void)ush_text_area_scroll_wheel(ta, 10000.0f, sl.text_inner.h);
        size_t lc = ush_text_area_line_count(ta);
        assert(lc >= 12U);
        ush_text_area_line last_ln = {0};
        assert(ush_text_area_line_at(ta, lc - 1U, &last_ln));
        float last_bottom_card_y = sl.text_inner.y + (last_ln.y - ush_text_area_scroll_y(ta)) + last_ln.height;
        assert(last_bottom_card_y <= sl.text_action_lane.y + 0.5f);
    }
    ush_text_area_close(ta);

    /* 4. Offscreen IPC smoke check: scrolled text, hover hint on/off PNG diff. */
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || bin[0] == '\0') {
        bin = "./build/fari-ui";
    }
    char dir[] = "/tmp/fari-test-qa-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char rt_dir[128], state_dir[128], cfg_dir[128], cache_dir[128], data_dir[128];
    char sock_path[256], png_idle[256], png_hover[256], png_left[256];
    assert(snprintf(rt_dir, sizeof rt_dir, "%s/rt", dir) < (int)sizeof rt_dir);
    assert(snprintf(state_dir, sizeof state_dir, "%s/state", dir) < (int)sizeof state_dir);
    assert(snprintf(cfg_dir, sizeof cfg_dir, "%s/cfg", dir) < (int)sizeof cfg_dir);
    assert(snprintf(cache_dir, sizeof cache_dir, "%s/cache", dir) < (int)sizeof cache_dir);
    assert(snprintf(data_dir, sizeof data_dir, "%s/data", dir) < (int)sizeof data_dir);
    assert(snprintf(sock_path, sizeof sock_path, "%s/ctl.sock", rt_dir) < (int)sizeof sock_path);
    assert(snprintf(png_idle, sizeof png_idle, "%s/idle.png", dir) < (int)sizeof png_idle);
    assert(snprintf(png_hover, sizeof png_hover, "%s/hover.png", dir) < (int)sizeof png_hover);
    assert(snprintf(png_left, sizeof png_left, "%s/left.png", dir) < (int)sizeof png_left);
    assert(mkdir(rt_dir, 0700) == 0);
    assert(mkdir(state_dir, 0700) == 0);
    assert(mkdir(cfg_dir, 0700) == 0);
    assert(mkdir(cache_dir, 0700) == 0);
    assert(mkdir(data_dir, 0700) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        unsetenv("WAYLAND_DISPLAY");
        setenv("FARI_DAEMON_ENABLED", "0", 1);
        setenv("XDG_STATE_HOME", state_dir, 1);
        setenv("XDG_CONFIG_HOME", cfg_dir, 1);
        setenv("XDG_CACHE_HOME", cache_dir, 1);
        setenv("XDG_DATA_HOME", data_dir, 1);
        setenv("XDG_RUNTIME_DIR", rt_dir, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--offscreen", "540x420", "--mode", "open", "--skin", "studio", "--theme", "dark",
              "--control-socket", sock_path, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)pid;
    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 150; ++i) {
        if (send_ipc(sock_path, "{\"verb\":\"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(send_ipc(sock_path,
                    "{\"verb\":\"set_text\",\"text\":\"Line 1\\nLine 2\\nLine 3\\nLine 4\\nLine 5\\nLine 6\\nLine 7\\nLine 8\\nLine 9\\nLine 10\"}\n",
                    resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\":\"scroll_text\",\"arg\":\"bottom\"}\n", resp, sizeof resp));
    char req[512];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_idle);
    assert(send_ipc(sock_path, req, resp, sizeof resp) && strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"text_action_hover\",\"arg\":\"paste\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_hover);
    assert(send_ipc(sock_path, req, resp, sizeof resp) && strstr(resp, "\"ok\":true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\":\"text_action_hover\",\"arg\":\"none\"}\n", resp, sizeof resp));
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s\"}\n", png_left);
    assert(send_ipc(sock_path, req, resp, sizeof resp) && strstr(resp, "\"ok\":true") != NULL);

    assert(!test_files_equal(png_idle, png_hover));
    assert(test_files_equal(png_idle, png_left));

    (void)send_ipc(sock_path, "{\"verb\":\"stop\"}\n", resp, sizeof resp);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    g_test_child_pid = 0;
    unlink(png_idle);
    unlink(png_hover);
    unlink(png_left);
    unlink(sock_path);
    rmdir(rt_dir);
    rmdir(state_dir);
    rmdir(cfg_dir);
    rmdir(cache_dir);
    rmdir(data_dir);
    rmdir(dir);
}

static void test_zdr_blocked_and_ui_anim_step(void) {
    /* 1. zdr_blocked parsing (defaults false) and explicit tier_applicable / available_tiers parsing. */
    const char *snap =
        "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\","
        "\"items\":["
        "{\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"label\":\"Kokoro\",\"provider\":\"local\"},"
        "{\"id\":\"gemini:flash\",\"route\":\"gemini:flash\",\"label\":\"Gemini\",\"provider\":\"gemini\",\"zdr_blocked\":true}"
        "],"
        "\"keys\":["
        "{\"host\":\"generativelanguage.googleapis.com\",\"provider\":\"gemini\",\"configured\":true,\"tier\":\"paid\","
        "\"tier_applicable\":true,\"available_tiers\":[\"free\",\"paid\"]},"
        "{\"host\":\"openrouter.ai\",\"provider\":\"openrouter\",\"configured\":true,\"tier\":\"unknown\","
        "\"tier_applicable\":false,\"available_tiers\":[]}"
        "]}";
    fari_route_catalog cat = {0};
    assert(fari_catalog_parse_json(snap, &cat));
    assert(cat.count == 2U);
    assert(!cat.items[0].zdr_blocked);
    assert(cat.items[1].zdr_blocked);
    assert(cat.key_count == 2U);
    assert(cat.keys[0].tier_applicable && cat.keys[0].available_tier_count == 2U);
    assert(strcmp(cat.keys[0].available_tiers[0], "free") == 0);
    assert(strcmp(cat.keys[0].available_tiers[1], "paid") == 0);
    assert(!cat.keys[1].tier_applicable && cat.keys[1].available_tier_count == 0U);

    /* 2. fari_ui_anim_step: initial snap, cubic ease-out midpoint, settle, retarget, and reduced-motion snap. */
    fari_ui_anim a = {0};
    assert(!fari_ui_anim_step(&a, 0.0f, 1000U, 150U, false));
    assert(a.initialized && !a.active && fabsf(a.current - 0.0f) < 0.0001f);

    /* Start 0 -> 1 over 160 ms */
    assert(fari_ui_anim_step(&a, 1.0f, 1000U, 160U, false));
    assert(a.active && fabsf(a.current - 0.0f) < 0.0001f);

    /* Midpoint u = 0.5 -> cubic ease-out 1 - (0.5)^3 = 0.875 */
    assert(fari_ui_anim_step(&a, 1.0f, 1080U, 160U, false));
    assert(a.active && fabsf(a.current - 0.875f) < 0.001f);

    /* Retarget mid-flight 1 -> 2 at u = 0.5: starts smoothly from 0.875 without jumping */
    assert(fari_ui_anim_step(&a, 2.0f, 1080U, 160U, false));
    assert(a.active && fabsf(a.from - 0.875f) < 0.001f && fabsf(a.current - 0.875f) < 0.001f);

    /* Settle at t = 1080 + 160 */
    assert(!fari_ui_anim_step(&a, 2.0f, 1240U, 160U, false));
    assert(!a.active && fabsf(a.current - 2.0f) < 0.0001f);

    /* Reduced motion instant snap */
    assert(!fari_ui_anim_step(&a, 0.0f, 1300U, 160U, true));
    assert(!a.active && fabsf(a.current - 0.0f) < 0.0001f);
}

static void test_top_anchored_geometry_and_recent_morph_layout(void) {
    /* 1. General top-anchored geometry for COMPOSE <-> SETTINGS, NOWPLAYING <-> SETTINGS,
     * COMPOSE <-> PLAYBACK, and PLAYBACK <-> Refused pill resize. */
    bool shifted = false;
    int32_t saved_top = 0;

    /* Mid-screen COMPOSE -> SETTINGS expands downward, Settings -> Compose collapses upward. */
    fari_geom comp = {.margin_left = 700, .margin_top = 320, .width = 460U, .height = 260U};
    fari_geom settings =
        fari_top_anchored_geometry(comp, FARI_MODE_SETTINGS, 484U, 420U, 1920U, 1080U, &shifted, &saved_top);
    assert(settings.margin_top == 320 && settings.width == 484U && settings.height == 420U && !shifted);
    assert(settings.margin_left == 688);
    fari_geom back_comp =
        fari_top_anchored_geometry(settings, FARI_MODE_COMPOSE, 460U, 260U, 1920U, 1080U, &shifted, &saved_top);
    assert(back_comp.margin_top == 320 && back_comp.width == 460U && back_comp.height == 260U && !shifted);
    assert(back_comp.margin_left == 700);

    /* Near bottom edge of 1920x1080: COMPOSE -> SETTINGS shifts up minimally, Back restores saved_top. */
    fari_geom bot_comp = {.margin_left = 700, .margin_top = 790, .width = 460U, .height = 260U};
    fari_geom bot_set =
        fari_top_anchored_geometry(bot_comp, FARI_MODE_SETTINGS, 460U, 420U, 1920U, 1080U, &shifted, &saved_top);
    assert(bot_set.margin_top == 1080 - FARI_VIEWPORT_MARGIN - 420);
    assert(bot_set.height == 420U && shifted && saved_top == 790);
    fari_geom bot_back =
        fari_top_anchored_geometry(bot_set, FARI_MODE_COMPOSE, 460U, 260U, 1920U, 1080U, &shifted, &saved_top);
    assert(bot_back.margin_top == 790 && bot_back.height == 260U && !shifted);

    /* Multi-step grow preserves original saved_top; partial shrink stays shifted until full restore. */
    fari_geom pill = {.margin_left = 700, .margin_top = 980, .width = 360U, .height = 66U};
    fari_geom g1 =
        fari_top_anchored_geometry(pill, FARI_MODE_PLAYBACK, 460U, 120U, 1920U, 1080U, &shifted, &saved_top);
    assert(g1.margin_top == 1080 - FARI_VIEWPORT_MARGIN - 120);
    assert(shifted && saved_top == 980);
    fari_geom g2 =
        fari_top_anchored_geometry(g1, FARI_MODE_PLAYBACK, 460U, 160U, 1920U, 1080U, &shifted, &saved_top);
    assert(g2.margin_top == 1080 - FARI_VIEWPORT_MARGIN - 160);
    assert(shifted && saved_top == 980);
    fari_geom s1 =
        fari_top_anchored_geometry(g2, FARI_MODE_PLAYBACK, 460U, 100U, 1920U, 1080U, &shifted, &saved_top);
    assert(s1.margin_top == 1080 - FARI_VIEWPORT_MARGIN - 100);
    assert(shifted && saved_top == 980);
    fari_geom s2 =
        fari_top_anchored_geometry(s1, FARI_MODE_PLAYBACK, 360U, 66U, 1920U, 1080U, &shifted, &saved_top);
    assert(s2.margin_top == 980 && s2.height == 66U && !shifted);

    /* Manual drag clears shifted state so collapse keeps the dragged top edge. */
    g1 = fari_top_anchored_geometry(pill, FARI_MODE_PLAYBACK, 460U, 140U, 1920U, 1080U, &shifted, &saved_top);
    assert(shifted);
    g1.margin_top = 420;
    shifted = false;
    s2 = fari_top_anchored_geometry(g1, FARI_MODE_PLAYBACK, 360U, 66U, 1920U, 1080U, &shifted, &saved_top);
    assert(s2.margin_top == 420 && s2.height == 66U && !shifted);

    /* NULL shift pointers still anchor top edge and clamp cleanly (used by apply_skin_change). */
    fari_geom skin_set =
        fari_top_anchored_geometry(comp, FARI_MODE_SETTINGS, 484U, 420U, 1920U, 1080U, NULL, NULL);
    assert(skin_set.margin_top == 320 && skin_set.width == 484U && skin_set.height == 420U);
    fari_geom skin_clamp =
        fari_top_anchored_geometry(bot_comp, FARI_MODE_SETTINGS, 460U, 420U, 1920U, 1080U, NULL, NULL);
    assert(skin_clamp.margin_top == 1080 - FARI_VIEWPORT_MARGIN - 420);

    /* 2. Compose Recent morph layout invariants across all 5 skins in both directions. */
    static const float fracs[] = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f};
    for (uint32_t si = 0U; si < (uint32_t)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t h_coll = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 5U, false);
        uint32_t h_exp = fari_compose_auto_height_recent(sk, 1.0f, 0.0f, 0.0f, 0U, 1080U, 5U, true);
        assert(h_exp > h_coll);

        fari_compose_layout base_coll =
            fari_layout_compose_recent(sk, 1.0f, 460.0f, (float)h_coll, false, 5U, false);
        fari_compose_layout base_exp =
            fari_layout_compose_recent(sk, 1.0f, 460.0f, (float)h_exp, false, 5U, true);
        float max_delta_text = fabsf(base_exp.text_area.h - base_coll.text_area.h);
        if (h_exp < 540U) {
            assert(max_delta_text <= 1.0f);
        } else {
            /* Liquid Glass hits the 540 px compose cap (wants 542 px), so the glide is at most 2 px. */
            assert(max_delta_text <= 2.0f);
        }

        /* Expand: 0% -> 100% */
        float prev_box_h = -1.0f;
        for (size_t fi = 0U; fi < sizeof fracs / sizeof fracs[0]; ++fi) {
            float p = fracs[fi];
            float cur_h = (float)h_coll + ((float)h_exp - (float)h_coll) * p;
            fari_rect clip = {0};
            bool draw_exp = false;
            fari_compose_layout L = fari_layout_compose_recent_morph(
                sk, 1.0f, 460.0f, cur_h, false, 5U, (float)h_coll, false, (float)h_exp, true, (float)h_exp, p, &clip,
                &draw_exp);

            float exp_th = base_coll.text_area.h + (base_exp.text_area.h - base_coll.text_area.h) * p;
            float exp_rp_y = base_coll.route_picker.y + (base_exp.route_picker.y - base_coll.route_picker.y) * p;
            float exp_btn_y = base_coll.btn_speak.y + (base_exp.btn_speak.y - base_coll.btn_speak.y) * p;
            float exp_ry = base_coll.recent_box.y + (base_exp.recent_box.y - base_coll.recent_box.y) * p;
            assert(fabsf(L.text_area.y - base_coll.text_area.y) <= 0.01f);
            assert(fabsf(L.text_area.h - exp_th) <= 0.01f);
            assert(fabsf(L.route_picker.y - exp_rp_y) <= 0.01f);
            assert(fabsf(L.btn_speak.y - exp_btn_y) <= 0.01f);
            assert(L.recent_visible);
            assert(fabsf(L.recent_box.y - exp_ry) <= 0.01f);
            if (h_exp < 540U) {
                assert(fabsf(L.text_area.h - base_coll.text_area.h) <= 1.0f);
                assert(fabsf(L.route_picker.y - base_coll.route_picker.y) <= 1.0f);
                assert(fabsf(L.btn_speak.y - base_coll.btn_speak.y) <= 1.0f);
                assert(fabsf(L.recent_box.y - base_coll.recent_box.y) <= 1.0f);
            }
            assert(L.recent_box.h <= cur_h - sk->metrics.pad_bottom - L.recent_box.y + 0.01f);
            if (prev_box_h >= 0.0f) {
                assert(L.recent_box.h + 0.01f >= prev_box_h);
            }
            prev_box_h = L.recent_box.h;

            if (p == 0.0f) {
                assert(!draw_exp && !L.recent_expanded);
            } else if (p == 1.0f) {
                assert(draw_exp && L.recent_expanded && L.recent_shown == 5U);
            }
            if (draw_exp) {
                assert(L.recent_expanded && L.recent_shown == 5U);
                assert(fabsf(clip.x - L.recent_box.x) <= 0.01f);
                assert(fabsf(clip.y - L.recent_box.y) <= 0.01f);
                assert(fabsf(clip.w - L.recent_box.w) <= 0.01f);
                assert(fabsf(clip.h - L.recent_box.h) <= 0.01f);
            }
        }

        /* Collapse: 0% -> 100% (no text_area explosion on frame 1 or anywhere mid-morph). */
        prev_box_h = 1e9f;
        for (size_t fi = 0U; fi < sizeof fracs / sizeof fracs[0]; ++fi) {
            float p = fracs[fi];
            float cur_h = (float)h_exp + ((float)h_coll - (float)h_exp) * p;
            fari_rect clip = {0};
            bool draw_exp = false;
            fari_compose_layout L = fari_layout_compose_recent_morph(
                sk, 1.0f, 460.0f, cur_h, false, 5U, (float)h_exp, true, (float)h_coll, false, (float)h_exp, p, &clip,
                &draw_exp);

            float exp_th = base_exp.text_area.h + (base_coll.text_area.h - base_exp.text_area.h) * p;
            float exp_rp_y = base_exp.route_picker.y + (base_coll.route_picker.y - base_exp.route_picker.y) * p;
            float exp_btn_y = base_exp.btn_speak.y + (base_coll.btn_speak.y - base_exp.btn_speak.y) * p;
            float exp_ry = base_exp.recent_box.y + (base_coll.recent_box.y - base_exp.recent_box.y) * p;
            assert(fabsf(L.text_area.y - base_coll.text_area.y) <= 0.01f);
            assert(fabsf(L.text_area.h - exp_th) <= 0.01f);
            assert(fabsf(L.route_picker.y - exp_rp_y) <= 0.01f);
            assert(fabsf(L.btn_speak.y - exp_btn_y) <= 0.01f);
            assert(L.recent_visible);
            assert(fabsf(L.recent_box.y - exp_ry) <= 0.01f);
            if (h_exp < 540U) {
                assert(fabsf(L.text_area.h - base_coll.text_area.h) <= 1.0f);
                assert(fabsf(L.route_picker.y - base_coll.route_picker.y) <= 1.0f);
                assert(fabsf(L.btn_speak.y - base_coll.btn_speak.y) <= 1.0f);
                assert(fabsf(L.recent_box.y - base_coll.recent_box.y) <= 1.0f);
            }
            assert(L.recent_box.h <= cur_h - sk->metrics.pad_bottom - L.recent_box.y + 0.01f);
            assert(L.recent_box.h <= prev_box_h + 0.01f);
            prev_box_h = L.recent_box.h;

            if (p == 0.0f) {
                assert(draw_exp && L.recent_expanded && L.recent_shown == 5U);
            } else if (p == 1.0f) {
                assert(!draw_exp && !L.recent_expanded);
            }
        }

        /* Manual floor height case: smooth glide with zero jump on mid-morph reversal. */
        uint32_t floor_h = h_coll + 60U;
        if (floor_h < h_exp) {
            float p_fwd = 0.4f;
            float mid_h = (float)floor_h + ((float)h_exp - (float)floor_h) * p_fwd;
            fari_compose_layout L_fwd = fari_layout_compose_recent_morph(
                sk, 1.0f, 460.0f, mid_h, false, 5U, (float)floor_h, false, (float)h_exp, true, (float)h_exp, p_fwd,
                NULL, NULL);
            fari_compose_layout L_rev = fari_layout_compose_recent_morph(
                sk, 1.0f, 460.0f, mid_h, false, 5U, (float)h_exp, true, (float)floor_h, false, (float)h_exp,
                1.0f - p_fwd, NULL, NULL);
            assert(fabsf(L_fwd.text_area.h - L_rev.text_area.h) <= 0.01f);
            assert(fabsf(L_fwd.btn_speak.y - L_rev.btn_speak.y) <= 0.01f);
            assert(fabsf(L_fwd.recent_box.y - L_rev.recent_box.y) <= 0.01f);
            assert(fabsf(L_fwd.recent_box.h - L_rev.recent_box.h) <= 0.01f);
        }
    }
}

static void test_cost_refusal_layout_bypass_and_compose_estimate(void) {
    /* 1. Status event cost field parsing and bounded one-off ceiling rounding. */
    fari_status_event ev = {0};
    assert(fari_status_parse_line(
        "{\"schema\":\"fari/status-1\",\"event\":\"refused\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\","
        "\"error_class\":\"CostLimitError\",\"reason\":\"estimated cost exceeds ceiling\","
        "\"estimated_synth_usd\":0.26,\"estimated_prep_usd\":0.0,\"estimated_total_usd\":0.26,"
        "\"required_ceiling_usd\":0.3827,\"max_cost_usd\":0.25,\"retry_headroom\":1.5}\n",
        &ev));
    assert(ev.kind == FARI_STATUS_REFUSED);
    assert(ev.cost.has_details);
    assert(fabs(ev.cost.estimated_synth_usd - 0.26) < 1e-9);
    assert(fabs(ev.cost.estimated_prep_usd - 0.0) < 1e-9);
    assert(fabs(ev.cost.estimated_total_usd - 0.26) < 1e-9);
    assert(fabs(ev.cost.required_ceiling_usd - 0.3827) < 1e-9);
    assert(fabs(ev.cost.max_cost_usd - 0.25) < 1e-9);
    assert(fabs(ev.cost.retry_headroom - 1.5) < 1e-9);
    assert(fari_job_error_is_cost_bypassable(FARI_JOB_REFUSED, ev.error_class, ev.cost.has_details,
                                             ev.cost.required_ceiling_usd));
    assert(fabs(fari_cost_bypass_ceiling(0.3827) - 0.40) < 1e-9);
    assert(fabs(fari_cost_bypass_ceiling(0.3800) - 0.39) < 1e-9);
    assert(fabs(fari_cost_bypass_ceiling(0.001) - 0.02) < 1e-9);
    assert(fari_cost_bypass_ceiling(0.0) == 0.0);

    fari_status_event ev_legacy = {0};
    assert(fari_status_parse_line(
        "{\"event\":\"refused\",\"error_class\":\"CostLimitError\",\"reason\":\"exceeds ceiling\"}\n", &ev_legacy));
    assert(!ev_legacy.cost.has_details);
    assert(!fari_job_error_is_cost_bypassable(FARI_JOB_REFUSED, ev_legacy.error_class, ev_legacy.cost.has_details,
                                              ev_legacy.cost.required_ceiling_usd));

    /* 2. Friendly headers and body formatting. */
    char hdr[64] = "";
    char body[256] = "";
    fari_job_error_format_header(FARI_JOB_REFUSED, "CostLimitError", false, hdr, sizeof hdr);
    assert(strcmp(hdr, "Cost limit reached") == 0);
    fari_job_error_format_header(FARI_JOB_REFUSED, "CostLimitError", true, hdr, sizeof hdr);
    assert(strcmp(hdr, "cost limit reached") == 0);
    fari_job_error_format_header(FARI_JOB_REFUSED, "PrepayExhaustedError", false, hdr, sizeof hdr);
    assert(strcmp(hdr, "Balance exhausted") == 0);
    fari_job_error_format_header(FARI_JOB_REFUSED, "PolicyError", false, hdr, sizeof hdr);
    assert(strcmp(hdr, "Refused: PolicyError") == 0);

    fari_cost_refusal_info c_no_prep = {
        .has_details = true,
        .estimated_synth_usd = 0.255,
        .estimated_prep_usd = 0.0,
        .estimated_total_usd = 0.255,
        .required_ceiling_usd = 0.3825,
        .max_cost_usd = 0.25,
        .retry_headroom = 1.5,
    };
    fari_job_error_format_body(FARI_JOB_REFUSED, "CostLimitError", &c_no_prep, "Gemini 3.8 Flash Lite", "raw", body,
                               sizeof body);
    assert(strcmp(body, "Est. $0.26 ($0.38 w/ retry) exceeds $0.25 limit for Gemini 3.8 Flash Lite.") == 0);

    fari_cost_refusal_info c_with_prep = {
        .has_details = true,
        .estimated_synth_usd = 0.25,
        .estimated_prep_usd = 0.02,
        .estimated_total_usd = 0.27,
        .required_ceiling_usd = 0.405,
        .max_cost_usd = 0.25,
        .retry_headroom = 1.5,
    };
    fari_job_error_format_body(FARI_JOB_REFUSED, "CostLimitError", &c_with_prep, "Gemini 3.8 Flash Lite", "raw", body,
                               sizeof body);
    assert(strcmp(body, "Est. $0.27 (TTS $0.25, prep $0.02; $0.41 w/ retry) exceeds $0.25 limit.") == 0);

    /* 3. Speak anyway | Back | Limit | X button geometry and hit routing across all 5 skins. */
    for (int si = 0; si < (int)FARI_SKIN_COUNT; ++si) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)si);
        uint32_t h3 = fari_job_error_height(sk, 1.0f, 3);
        fari_job_layout L = fari_layout_job_status_full(sk, 1.0f, 460.0f, (float)h3, FARI_JOB_REFUSED,
                                                        "CostLimitError", true);
        assert(L.show_bypass_cost && L.show_privacy && L.show_limit_label);
        assert(L.btn_retry.w >= 98.0f);
        assert(L.btn_retry.x >= 0.0f);
        assert(L.btn_retry.x + L.btn_retry.w < L.btn_back.x);
        assert(L.btn_back.x + L.btn_back.w < L.btn_privacy.x);
        assert(L.btn_privacy.x + L.btn_privacy.w < L.btn_close.x);
        assert(L.btn_close.x + L.btn_close.w <= 460.0f);
        assert(L.btn_retry.y >= L.message_area.y + L.message_area.h);
        assert(L.btn_retry.y + L.btn_retry.h <= (float)h3);

        fari_hit_ctx ctx = {
            .mode = FARI_MODE_PLAYBACK,
            .skin = sk,
            .scale = 1.0f,
            .width = 460.0f,
            .height = (float)h3,
            .job_state = FARI_JOB_REFUSED,
            .job_error_class = "CostLimitError",
            .job_cost_bypassable = true,
        };
        assert(fari_hit_test(&ctx, L.btn_retry.x + 10.0f, L.btn_retry.y + 8.0f).kind == FARI_HIT_BTN_BYPASS_COST);
        assert(fari_hit_test(&ctx, L.btn_back.x + 10.0f, L.btn_back.y + 8.0f).kind == FARI_HIT_BTN_BACK_COMPOSE);
        assert(fari_hit_test(&ctx, L.btn_privacy.x + 10.0f, L.btn_privacy.y + 8.0f).kind ==
               FARI_HIT_BTN_ERROR_PRIVACY);
        assert(fari_hit_test(&ctx, L.btn_close.x + 8.0f, L.btn_close.y + 8.0f).kind == FARI_HIT_BTN_CLOSE);

        /* Non-bypassable refusals never expose FARI_HIT_BTN_BYPASS_COST. */
        fari_job_layout L_prepay = fari_layout_job_status_full(sk, 1.0f, 460.0f, (float)h3, FARI_JOB_REFUSED,
                                                               "PrepayExhaustedError", true);
        assert(!L_prepay.show_bypass_cost && L_prepay.show_privacy && !L_prepay.show_limit_label);
        ctx.job_error_class = "PrepayExhaustedError";
        ctx.job_cost_bypassable = false;
        assert(fari_hit_test(&ctx, L_prepay.btn_retry.x + 10.0f, L_prepay.btn_retry.y + 8.0f).kind ==
               FARI_HIT_BTN_RETRY);

        fari_job_layout L_pol =
            fari_layout_job_status_full(sk, 1.0f, 460.0f, (float)h3, FARI_JOB_REFUSED, "PolicyError", false);
        assert(!L_pol.show_bypass_cost && L_pol.show_privacy && !L_pol.show_limit_label);
    }

    /* 4. Catalog pricing parse + UTF-8 counting + live compose cost estimate formatting. */
    assert(fari_utf8_char_count("", 0U) == 0U);
    const char *utf8_sample = "caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E";
    assert(strlen(utf8_sample) == 15U);
    assert(fari_utf8_char_count(utf8_sample, strlen(utf8_sample)) == 8U);

    const char *cat_json =
        "{\"default_route\":\"local:kokoro\",\"retry_headroom\":1.5,"
        "\"settings\":{\"routing.max_cost_usd\":{\"value\":0.25,\"origin\":\"default\",\"config_value\":0.25}},"
        "\"prep_items\":["
        "{\"backend\":\"antigravity\",\"name\":\"AGY\",\"short\":\"AGY\",\"available\":true,\"model\":\"gem\","
        "\"usd_per_1k\":0.0,\"models\":[{\"id\":\"gem\",\"name\":\"Gem\",\"short\":\"Gem\",\"usd_per_1k\":0.0}]},"
        "{\"backend\":\"gemini\",\"name\":\"Gemini\",\"short\":\"Gem\",\"available\":true,\"model\":\"flash\","
        "\"usd_per_1k\":0.01,\"models\":[{\"id\":\"flash\",\"name\":\"Flash\",\"short\":\"Flash\",\"usd_per_1k\":0.01}]},"
        "{\"backend\":\"openrouter\",\"name\":\"OpenRouter\",\"short\":\"OR\",\"available\":true,\"model\":\"m:free\","
        "\"usd_per_1k\":0.0,\"models\":[{\"id\":\"m:free\",\"name\":\"Free\",\"short\":\"Free\",\"usd_per_1k\":0.0}]}"
        "],"
        "\"items\":["
        "{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"badge\":\"local\","
        "\"price_per_1k\":0.0,\"effective_usd_per_1k\":0.0,\"is_local\":true,\"cost_basis\":\"local\"},"
        "{\"kind\":\"route\",\"id\":\"gemini:free-tts\",\"route\":\"gemini:free-tts\",\"badge\":\"cloud\","
        "\"price_per_1k\":0.04,\"effective_usd_per_1k\":0.0,\"is_local\":false,\"cost_basis\":\"free\"},"
        "{\"kind\":\"route\",\"id\":\"gemini:paid-tts\",\"route\":\"gemini:paid-tts\",\"badge\":\"cloud\","
        "\"price_per_1k\":0.04,\"effective_usd_per_1k\":0.04,\"is_local\":false,\"cost_basis\":\"metered\"},"
        "{\"kind\":\"route\",\"id\":\"gemini:hi-tts\",\"route\":\"gemini:hi-tts\",\"badge\":\"cloud\","
        "\"price_per_1k\":0.26,\"effective_usd_per_1k\":0.26,\"is_local\":false,\"cost_basis\":\"metered\"}"
        "]}";
    fari_route_catalog *cat = calloc(1U, sizeof *cat);
    assert(cat != NULL);
    assert(fari_catalog_parse_json(cat_json, cat));
    assert(fabs(cat->retry_headroom - 1.5) < 1e-9);
    assert(cat->items[0].is_local && cat->items[0].has_effective_price);
    assert(!cat->items[1].is_local && cat->items[1].effective_usd_per_1k == 0.0);
    assert(fabs(cat->items[2].effective_usd_per_1k - 0.04) < 1e-9);

    char est[96] = "";
    bool over = false;
    assert(!fari_compose_cost_estimate(cat, 0U, true, "antigravity", "gem", 0U, false, est, sizeof est, &over));
    assert(est[0] == '\0' && !over);

    assert(fari_compose_cost_estimate(cat, 0U, true, "antigravity", "gem", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Free (on device)") == 0 && !over);
    assert(fari_compose_cost_estimate(cat, 0U, true, "antigravity", "gem", 1000U, true, est, sizeof est, &over));
    assert(strcmp(est, "free (on device)") == 0 && !over);
    assert(fari_compose_cost_estimate(cat, 0U, true, "openrouter", "m:free", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Free (on device)") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 1U, false, "none", "", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. free") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 2U, false, "none", "", 50U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. <$0.01") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 2U, false, "none", "", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. $0.04") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 2U, true, "gemini", "flash", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. $0.05 (TTS $0.04, prep $0.01)") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 2U, true, "gemini", "flash", 250U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. $0.01 (+prep)") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 0U, true, "gemini", "flash", 200U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. <$0.01 (prep)") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 0U, true, "gemini", "flash", 2000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. $0.02 (prep)") == 0 && !over);

    assert(fari_compose_cost_estimate(cat, 3U, false, "none", "", 1000U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. $0.26 (over $0.25 limit)") == 0 && over);

    cat->settings.routing_max_cost_usd.value = 0.001;
    assert(fari_compose_cost_estimate(cat, 2U, false, "none", "", 50U, false, est, sizeof est, &over));
    assert(strcmp(est, "Est. <$0.01 (over limit)") == 0 && over);
    free(cat);
}

static void test_live_cost_refusal_settings_back_and_bypass(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    char cat_path[128];
    char fake_fari[128];
    char argv_log[128];
    char dump_path[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/fari-ui-cost-%d.sock", (int)getpid());
    snprintf(cat_path, sizeof cat_path, "/tmp/fari-ui-cost-cat-%d.json", (int)getpid());
    snprintf(fake_fari, sizeof fake_fari, "/tmp/fari-fake-cost-%d.sh", (int)getpid());
    snprintf(argv_log, sizeof argv_log, "/tmp/fari-fake-cost-argv-%d.log", (int)getpid());
    snprintf(dump_path, sizeof dump_path, "/tmp/fari-ui-cost-dump-%d.png", (int)getpid());
    unlink(sock_path);
    unlink(argv_log);
    unlink(dump_path);

    FILE *cf = fopen(cat_path, "w");
    assert(cf != NULL);
    fputs("{\"default_route\":\"gemini:gemini-3.8-flash-lite-tts\",\"default_prep\":\"none\","
          "\"retry_headroom\":1.5,"
          "\"settings\":{\"routing.max_cost_usd\":{\"value\":0.25,\"origin\":\"default\",\"config_value\":0.25}},"
          "\"items\":[{\"kind\":\"route\",\"id\":\"gemini:gemini-3.8-flash-lite-tts\","
          "\"name\":\"Gemini 3.8 Flash Lite\",\"label\":\"Gemini 3.8 Flash Lite\","
          "\"route\":\"gemini:gemini-3.8-flash-lite-tts\",\"badge\":\"cloud\","
          "\"price_per_1k\":0.25,\"effective_usd_per_1k\":0.25,\"is_local\":false,\"cost_basis\":\"metered\"}]}\n",
          cf);
    fclose(cf);

    FILE *ff = fopen(fake_fari, "w");
    assert(ff != NULL);
    fprintf(ff,
            "#!/bin/sh\n"
            "printf '%%s\\n' \"$*\" >> '%s'\n"
            "SFD=\"\"\n"
            "HAS_MAX=0\n"
            "while [ $# -gt 0 ]; do\n"
            "  if [ \"$1\" = \"--status-fd\" ]; then SFD=\"$2\"; shift 2; continue; fi\n"
            "  if [ \"$1\" = \"--max-cost\" ]; then HAS_MAX=1; shift 2; continue; fi\n"
            "  shift\n"
            "done\n"
            "if [ \"$HAS_MAX\" = \"1\" ]; then\n"
            "  if [ -n \"$SFD\" ]; then\n"
            "    printf '{\"event\":\"complete\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\"}\\n' >&$SFD\n"
            "  fi\n"
            "  exit 0\n"
            "fi\n"
            "if [ -n \"$SFD\" ]; then\n"
            "  printf '{\"event\":\"refused\",\"route\":\"gemini:gemini-3.8-flash-lite-tts\","
            "\"error_class\":\"CostLimitError\",\"reason\":\"exceeds ceiling\","
            "\"estimated_synth_usd\":0.26,\"estimated_prep_usd\":0.0,\"estimated_total_usd\":0.26,"
            "\"required_ceiling_usd\":0.3827,\"max_cost_usd\":0.25,\"retry_headroom\":1.5}\\n' >&$SFD\n"
            "fi\n"
            "exit 6\n",
            argv_log);
    fclose(ff);
    assert(chmod(fake_fari, 0755) == 0);

    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        setenv("FARI_BIN", fake_fari, 1);
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            if (dn > 2) {
                close(dn);
            }
        }
        execl(bin, bin, "--mode", "open", "--offscreen", "540x520", "--skin", "liquid", "--theme", "light",
              "--audio-device", "null", "--control-socket", sock_path, "--catalog-json", cat_path, (char *)NULL);
        _exit(127);
    }

    char resp[4096] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(send_ipc(sock_path, "{\"verb\": \"speak\", \"text\": \"hello cost world\"}\n", resp, sizeof resp));

    bool saw_refused = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp) &&
            strstr(resp, "\"job_state\": \"refused\"") != NULL) {
            saw_refused = true;
            break;
        }
        sleep_ms(20);
    }
    assert(saw_refused);
    assert(strstr(resp, "\"cost_bypassable\": true") != NULL);
    char dump_req[256];
    snprintf(dump_req, sizeof dump_req, "{\"verb\": \"dump\", \"path\": \"%s\", \"settle\": \"true\"}\n", dump_path);
    assert(send_ipc(sock_path, dump_req, resp, sizeof resp));
    assert(strstr(resp, "\"ok\":true") != NULL || strstr(resp, "\"ok\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    const char *hp = strstr(resp, "\"height\": ");
    assert(hp != NULL);
    long h_refused = strtol(hp + 10, NULL, 10);
    assert(h_refused >= 100L);

    /* Open Settings -> Privacy and press < Back: refusal card height must be preserved. */
    assert(send_ipc(sock_path, "{\"verb\": \"settings\", \"arg\": \"privacy\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"settings\"") != NULL);
    assert(send_ipc(sock_path, dump_req, resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"settings_back\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"mode\": \"playback\"") != NULL);
    assert(strstr(resp, "\"job_state\": \"refused\"") != NULL);
    assert(send_ipc(sock_path, dump_req, resp, sizeof resp));
    assert(send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp));
    const char *hp2 = strstr(resp, "\"height\": ");
    assert(hp2 != NULL);
    long h_after_back = strtol(hp2 + 10, NULL, 10);
    assert(h_after_back == h_refused);

    /* Trigger Speak anyway bypass and assert child received --max-cost 0.40. */
    assert(send_ipc(sock_path, "{\"verb\": \"bypass_cost\"}\n", resp, sizeof resp));
    bool saw_override = false;
    for (int i = 0; i < 100; ++i) {
        FILE *lf = fopen(argv_log, "r");
        if (lf != NULL) {
            char buf[1024] = "";
            size_t n = fread(buf, 1U, sizeof buf - 1U, lf);
            buf[n] = '\0';
            fclose(lf);
            if (strstr(buf, "--max-cost 0.40") != NULL) {
                saw_override = true;
                break;
            }
        }
        sleep_ms(20);
    }
    assert(saw_override);

    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));
    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
    unlink(cat_path);
    unlink(fake_fari);
    unlink(argv_log);
    unlink(dump_path);
}

static unsigned settle_forget(fari_forget *f, const char *bin, uint64_t now_ms) {
    unsigned news = FARI_FORGET_QUIET;
    for (int i = 0; i < 500 && (news & (unsigned)FARI_FORGET_SETTLED) == 0U; ++i) {
        news |= fari_forget_poll(f, bin, now_ms);
        struct timespec ts = {.tv_nsec = 2000000L};
        nanosleep(&ts, NULL);
    }
    assert((news & (unsigned)FARI_FORGET_SETTLED) != 0U && f->count == 0U);
    return news;
}

static void test_forget_queue_and_undo(void) {
    char dir[] = "/tmp/fari-forget-XXXXXX";
    assert(mkdtemp(dir) != NULL);
    char bin[128];
    char log[128];
    snprintf(bin, sizeof bin, "%s/fari", dir);
    snprintf(log, sizeof log, "%s/log", dir);
    FILE *fp = fopen(bin, "w");
    assert(fp != NULL);
    fprintf(fp, "#!/bin/sh\necho \"$*\" >> %s\ncase \"$*\" in *bad*) exit 1;; esac\n", log);
    fclose(fp);
    assert(chmod(bin, 0700) == 0);

    fari_recent_reading one = {.id = "one", .title = "One"};
    fari_recent_reading two = {.id = "two", .title = "Two"};
    fari_recent_reading bad = {.id = "bad", .title = "Bad"};
    fari_recent_reading out = {0};
    int32_t row = 0;
    fari_forget f = {0};
    assert(fari_forget_timeout_ms(&f, 0U) == -1);
    assert(!fari_forget_undo(&f, &out, &row));

    /* A deletion taken back before its command started never runs. */
    assert(fari_forget_delete(&f, &one, 3, 1000U) && f.offered && fari_forget_hides(&f, "one"));
    assert(fari_forget_undo(&f, &out, &row) && row == 3 && strcmp(out.id, "one") == 0 && f.count == 0U);

    /* A second deletion ends the first offer, and undo then restores only the second. */
    assert(fari_forget_delete(&f, &one, 0, 1000U));
    (void)settle_forget(&f, bin, 1000U);
    assert(fari_forget_timeout_ms(&f, 1000U) == FARI_FORGET_UNDO_MS);
    assert(fari_forget_delete(&f, &two, 1, 2000U));
    (void)settle_forget(&f, bin, 2000U);
    assert(fari_forget_undo(&f, &out, &row) && strcmp(out.id, "two") == 0);
    assert(!fari_forget_hides(&f, "two"));
    (void)settle_forget(&f, bin, 2000U);

    /* An offer left alone ends in erasing; a failed deletion withdraws its offer and says so. */
    assert(fari_forget_delete(&f, &one, 0, 3000U));
    (void)settle_forget(&f, bin, 3000U);
    unsigned news = settle_forget(&f, bin, 3000U + (uint64_t)FARI_FORGET_UNDO_MS);
    assert((news & (unsigned)FARI_FORGET_OFFER_OVER) != 0U && !f.offered);
    assert(fari_forget_delete(&f, &bad, 0, 20000U));
    news = settle_forget(&f, bin, 20000U);
    assert((news & (unsigned)FARI_FORGET_FAILED) != 0U && !f.offered && fari_forget_failed_active(&f, 20001U));

    /* Shutting down finishes the job. */
    assert(fari_forget_delete(&f, &two, 0, 40000U));
    fari_forget_finish(&f, bin);
    assert(f.count == 0U && !f.offered);

    char got[1024] = "";
    fp = fopen(log, "r");
    assert(fp != NULL);
    size_t n = fread(got, 1U, sizeof got - 1U, fp);
    fclose(fp);
    got[n] = '\0';
    assert(strcmp(got, "library delete one --set-aside\nlibrary delete one\nlibrary delete two --set-aside\n"
                       "library restore two\nlibrary delete one --set-aside\nlibrary delete one\n"
                       "library delete bad --set-aside\nlibrary delete two --set-aside\nlibrary delete two\n") == 0);
    unlink(bin);
    unlink(log);
    rmdir(dir);

    fari_status_event ev = {0};
    assert(fari_status_parse_line("{\"event\":\"playing\",\"reading_id\":\"reading_x\",\"keep\":\"text\"}", &ev));
    assert(strcmp(ev.reading_id, "reading_x") == 0 && !ev.unkept);
    assert(fari_status_parse_line("{\"event\":\"playing\",\"keep\":\"nothing\"}", &ev));
    assert(ev.reading_id[0] == '\0' && ev.unkept);
}

static void test_reading_accents_facts_and_instruction_text(void) {
    fari_accent_list list = {0};
    assert(fari_accents_parse_json("{\"ok\":true,\"result\":{\"route\":\"local:kokoro\",\"accents\":["
                                   "{\"id\":\"british\",\"label\":\"British\",\"support\":\"native\"},"
                                   "{\"id\":\"indian\",\"label\":\"Indian\",\"support\":\"unverified\"},"
                                   "{\"id\":\"irish\",\"label\":\"Irish\",\"support\":\"unavailable\"}]}}",
                                   &list));
    assert(list.count == 3U && fari_accent_find(&list, "indian") == &list.items[1]);
    assert(!fari_accents_parse_json("not json", &list));
    assert(fari_accents_parse_json("{\"ok\":true,\"result\":{\"accents\":["
                                   "{\"id\":\"british\",\"label\":\"British\",\"support\":\"native\"},"
                                   "{\"id\":\"indian\",\"label\":\"Indian\",\"support\":\"unverified\"},"
                                   "{\"id\":\"irish\",\"label\":\"Irish\",\"support\":\"unavailable\"}]}}",
                                   &list));

    /* Stepping visits every choice once and comes back to unset, both ways. */
    static const char *const order[] = {"natural", "british", "indian", "irish", ""};
    char cur[40] = "";
    for (size_t i = 0U; i < 5U; ++i) {
        fari_accent_step(&list, cur, 1, true, cur, sizeof cur);
        assert(strcmp(cur, order[i]) == 0);
    }
    fari_accent_step(&list, "", -1, false, cur, sizeof cur);
    assert(strcmp(cur, "irish") == 0);
    fari_accent_step(&list, "gone", 1, false, cur, sizeof cur);
    assert(strcmp(cur, "british") == 0);

    char note[96];
    char other[96];
    assert(!fari_accent_warning(&list, "british", note, sizeof note));
    assert(!fari_accent_warning(&list, "", note, sizeof note));
    assert(fari_accent_warning(&list, "indian", note, sizeof note) && strstr(note, "Indian") != NULL);
    assert(fari_accent_warning(&list, "irish", other, sizeof other) && strstr(other, "Irish") != NULL);

    /* The offered accents start with keeping the saved one, put sure ones first, and leave out what the route
     * cannot speak unless it is the one already chosen. */
    fari_accent_choices offer;
    fari_accent_choices_build(&list, "", &offer);
    assert(offer.count == 4U && offer.items[0].id[0] == '\0');
    assert(strcmp(offer.items[1].id, FARI_ACCENT_NATURAL) == 0 && strcmp(offer.items[2].id, "british") == 0);
    assert(strcmp(offer.items[3].id, "indian") == 0);
    fari_accent_choices_build(&list, "irish", &offer);
    assert(fari_accent_choices_find(&offer, "irish") < offer.count);
    char named[64];
    fari_reading_voice_label(&list, "british", "female", false, "Usual", named, sizeof named);
    assert(strstr(named, "British") != NULL && strstr(named, "female") != NULL);
    fari_reading_voice_label(&list, "", "", false, "Usual", named, sizeof named);
    assert(strcmp(named, "Usual") == 0);

    /* Whoever reads is named by the best there is: a description, a label, then the plain voice. */
    fari_fact_voice heard = {.voice = "id-7", .label = "Winchester 7", .about = "81-year-old sailor from Hull", .drawn = true};
    char by[200];
    fari_read_by_line(&heard, "id-7", false, by, sizeof by);
    assert(strcmp(by, "Read by an 81-year-old sailor from Hull") == 0);
    fari_read_by_line(&heard, "id-7", true, by, sizeof by);
    assert(strcmp(by, "An 81-year-old sailor from Hull") == 0);
    heard.about[0] = '\0';
    fari_read_by_line(&heard, "id-7", false, by, sizeof by);
    assert(strstr(by, "Winchester 7") != NULL);
    heard.label[0] = '\0';
    fari_read_by_line(&heard, "id-7", false, by, sizeof by);
    assert(strstr(by, "id-7") != NULL);

    assert(fari_route_in_family("local:kokoro", "kokoro"));
    assert(!fari_route_in_family("local:kokoro", "gemini"));

    char clean[32];
    const char *raw = "  slower\n\tplease \x01 ";
    assert(fari_steer_clean(raw, strlen(raw), clean, sizeof clean) == strlen(clean));
    assert(strncmp(clean, "slower", 6U) == 0 && strpbrk(clean, "\n\t\x01") == NULL);
    assert(clean[strlen(clean) - 1U] == 'e');
    assert(fari_steer_clean(" \n ", 3U, clean, sizeof clean) == 0U);
    /* A cut never leaves half a character behind. */
    char tiny[4];
    assert(fari_steer_clean("ab\xC3\xA9", 4U, tiny, sizeof tiny) == 2U && strcmp(tiny, "ab") == 0);

    fari_status_event ev = {0};
    assert(fari_status_parse_line("{\"event\":\"accepted\",\"speed\":0.8}", &ev));
    assert(fabs(ev.speed - 0.8) < 1e-9 && !ev.facts.has_altered && !ev.facts.has_cast);
    assert(fari_status_parse_line("{\"event\":\"playing\",\"altered\":true,\"change_summary\":\"Shorter\","
                                  "\"cast\":[{\"speaker\":\"Ana\",\"voice\":\"bf_emma\",\"accent\":\"british\"},"
                                  "{\"speaker\":\"Tom\",\"voice\":\"am_fenrir\"}]}",
                                  &ev));
    assert(ev.speed <= 0.0);
    fari_reading_facts facts = {0};
    fari_reading_facts_merge(&facts, &ev.facts);
    assert(facts.altered && strcmp(facts.change_summary, "Shorter") == 0 && facts.cast_count == 2U);
    assert(strcmp(facts.cast[0].accent, "british") == 0 && facts.cast[1].accent[0] == '\0');
    /* An event that says nothing about them leaves the facts standing. */
    assert(fari_status_parse_line("{\"event\":\"complete\"}", &ev));
    fari_reading_facts_merge(&facts, &ev.facts);
    assert(facts.altered && facts.cast_count == 2U);
    assert(fari_status_parse_line("{\"event\":\"playing\",\"language\":\"pt\"}", &ev));
    fari_reading_facts_merge(&facts, &ev.facts);
    assert(fari_status_parse_line("{\"event\":\"complete\"}", &ev));
    fari_reading_facts_merge(&facts, &ev.facts);
    assert(strcmp(facts.language, "pt") == 0);
}

static bool rects_meet(fari_rect a, fari_rect b) {
    return a.w > 0.0f && a.h > 0.0f && b.w > 0.0f && b.h > 0.0f && a.x + 0.01f < b.x + b.w &&
           b.x + 0.01f < a.x + a.w && a.y + 0.01f < b.y + b.h && b.y + 0.01f < a.y + a.h;
}

static fari_hit_kind hit_centre(const fari_hit_ctx *ctx, fari_rect r) {
    return fari_hit_test(ctx, r.x + r.w * 0.5f, r.y + r.h * 0.5f).kind;
}

static void test_instruction_line_and_reading_facts_layout(void) {
    for (int k = 0; k < FARI_SKIN_COUNT; ++k) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)k);
        static const float widths[] = {360.0f, 440.0f};
        for (size_t wi = 0U; wi < 2U; ++wi) {
            float w = widths[wi];
            fari_steer_slot slot = {.text_h = 18.0f, .has_text = true};
            uint32_t closed_h = fari_compose_auto_height(sk, 1.0f, 60.0f, 18.0f, 0U, 1080U);
            uint32_t open_h =
                fari_compose_auto_height_steer(sk, 1.0f, 60.0f, 18.0f, 0U, 1080U, 0U, false, slot);
            assert(open_h > closed_h);
            fari_compose_layout was = fari_layout_compose(sk, 1.0f, w, (float)closed_h, false);
            assert(was.steer_box.h <= 0.0f && was.btn_text_steer.w > 0.0f);
            fari_compose_layout now =
                fari_layout_compose_steer(sk, 1.0f, w, (float)open_h, false, 0U, false, slot);
            /* The card grows by the line alone: the text above keeps its room. */
            assert(fabsf(now.text_area.h - was.text_area.h) <= 1.5f);
            const fari_rect others[] = {now.text_area, now.btn_speak, now.btn_region, now.route_picker,
                                        now.prep_toggle};
            for (size_t i = 0U; i < sizeof others / sizeof others[0]; ++i) {
                assert(!rects_meet(now.steer_box, others[i]));
            }
            assert(!rects_meet(now.steer_inner, now.btn_steer_voice));
            assert(!rects_meet(now.btn_steer_voice, now.btn_steer_clear));
            assert(!rects_meet(now.steer_inner, now.btn_steer_clear) && !rects_meet(now.steer_inner, now.steer_icon));
            assert(now.steer_box.x >= 0.0f && now.steer_box.x + now.steer_box.w <= w);
            assert(now.steer_inner.w > 100.0f);

            fari_hit_ctx ctx = {0};
            ctx.mode = FARI_MODE_COMPOSE;
            ctx.skin = sk;
            ctx.scale = 1.0f;
            ctx.width = w;
            ctx.height = (float)open_h;
            ctx.steer = slot;
            assert(hit_centre(&ctx, now.btn_text_steer) == FARI_HIT_BTN_TEXT_STEER);
            assert(hit_centre(&ctx, now.steer_inner) == FARI_HIT_STEER_TEXT);
            assert(hit_centre(&ctx, now.btn_steer_voice) == FARI_HIT_STEER_VOICE);
            assert(hit_centre(&ctx, now.btn_steer_clear) == FARI_HIT_STEER_CLEAR);

            /* The open choice grows the same box, and each of its parts answers for itself. */
            slot.tray = true;
            uint32_t tray_h = fari_compose_auto_height_steer(sk, 1.0f, 60.0f, 18.0f, 0U, 1080U, 0U, false, slot);
            assert(tray_h > open_h);
            fari_compose_layout tray =
                fari_layout_compose_steer(sk, 1.0f, w, (float)tray_h, false, 0U, false, slot);
            assert(fabsf(tray.text_area.h - was.text_area.h) <= 1.5f);
            fari_accent_choices offer;
            fari_accent_choices_build(NULL, "british", &offer);
            fari_rect pills[FARI_MAX_ACCENTS + 3];
            (void)fari_layout_accent_strip(sk, 1.0f, tray.steer_accents, &offer, 0.0f, pills);
            ctx.steer = slot;
            ctx.height = (float)tray_h;
            ctx.accent_choices = &offer;
            for (int i = 0; i < FARI_STEER_VOICES; ++i) {
                fari_rect c = tray.steer_who[i];
                fari_hit_result hit = fari_hit_test(&ctx, c.x + c.w * 0.5f, c.y + c.h * 0.5f);
                assert(hit.kind == FARI_HIT_STEER_WHO && hit.item_index == i);
            }
            assert(hit_centre(&ctx, pills[1]) == FARI_HIT_STEER_ACCENT);
            assert(hit_centre(&ctx, tray.steer_note) == FARI_HIT_STEER_TRAY);
            assert(tray.steer_note.y + tray.steer_note.h <= tray.steer_box.y + tray.steer_box.h);
        }

        /* However short the card, the open choice stays below the text and above the controls, and leaves at
         * least a whole line of text. */
        for (uint32_t out_h = 400U; out_h <= 1080U; out_h += 40U) {
            for (int rows = 1; rows <= 3; ++rows) {
                fari_steer_slot open = {.text_h = 18.0f * (float)rows, .has_text = true, .tray = true};
                uint32_t card = fari_compose_auto_height_steer(sk, 1.0f, 60.0f, 18.0f, 0U, out_h, 0U, false, open);
                assert(card <= out_h);
                /* Only the open choice may use the last of a short output. */
                open.tray = false;
                assert(fari_compose_auto_height_steer(sk, 1.0f, 900.0f, 18.0f, 0U, out_h, 5U, true, open) <=
                       (out_h * 6U / 10U > 340U ? out_h * 6U / 10U : 340U));
                open.tray = true;
                fari_compose_layout o = fari_layout_compose_steer(sk, 1.0f, 440.0f, (float)card, false, 0U, false, open);
                assert(!rects_meet(o.steer_box, o.text_area) && !rects_meet(o.steer_box, o.route_picker));
                assert(o.btn_speak.y + o.btn_speak.h <= (float)card && o.text_inner.h >= 18.0f);
                assert(o.steer_who[0].h > 0.0f);
                float bottom = o.steer_box.y + o.steer_box.h;
                const fari_rect parts[] = {o.steer_inner, o.steer_who[0], o.steer_accents, o.steer_note};
                float shown = 0.0f;
                for (size_t i = 0U; i < 4U; ++i) {
                    assert(parts[i].h <= 0.0f || parts[i].y + parts[i].h <= bottom + 0.5f);
                    shown = (parts[i].h > 0.0f) ? parts[i].y + parts[i].h : shown;
                    assert(i == 0U || !rects_meet(parts[i], parts[i - 1U]));
                }
                /* A choice cut short keeps no empty room for the rows it leaves out. */
                assert(bottom - shown <= 14.0f);
            }
        }

        /* On an output too short for everything, the card stays inside it and the buttons stay whole. */
        fari_steer_slot tall = {.text_h = 54.0f};
        uint32_t small = fari_compose_auto_height_steer(sk, 1.0f, 900.0f, 18.0f, 0U, 420U, 0U, false, tall);
        assert(small <= 420U);
        fari_compose_layout sl = fari_layout_compose_steer(sk, 1.0f, 440.0f, (float)small, false, 0U, false, tall);
        assert(sl.btn_speak.y + sl.btn_speak.h <= (float)small);
        assert(!rects_meet(sl.steer_box, sl.text_area) && !rects_meet(sl.steer_box, sl.route_picker));
        assert(sl.text_inner.h >= 18.0f);

        fari_nowplaying_layout plain = fari_layout_nowplaying(sk, 1.0f, 440.0f, 360.0f, false);
        fari_reading_facts facts = {.has_altered = true, .has_cast = true, .cast_count = 1U};
        fari_nowplaying_layout none = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &facts);
        assert(memcmp(&plain, &none, sizeof plain) == 0);
        facts.altered = true;
        facts.cast_count = 12U;
        for (size_t i = 0U; i < 12U; ++i) {
            snprintf(facts.cast[i].speaker, sizeof facts.cast[i].speaker, "Person %zu", i);
            snprintf(facts.cast[i].voice, sizeof facts.cast[i].voice, "af_heart");
        }
        snprintf(facts.change_summary, sizeof facts.change_summary, "Short");
        fari_nowplaying_layout both = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &facts);
        assert(both.altered.h > 0.0f && both.cast_lines == 2 && both.body.y >= both.cast.y + both.cast.h);
        assert(!rects_meet(both.altered, both.cast) && !rects_meet(both.body, both.progress));
        memset(facts.change_summary, 'a', 200U);
        facts.change_summary[200] = '\0';
        fari_nowplaying_layout longer = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &facts);
        assert(longer.altered.h > both.altered.h && longer.cast.y >= longer.altered.y + longer.altered.h);
        /* A drawn voice is named with its two actions, and nothing takes room without one. */
        fari_reading_facts one = {.has_cast = true, .cast_count = 1U};
        snprintf(one.cast[0].voice, sizeof one.cast[0].voice, "bf_emma");
        one.cast[0].drawn = true;
        fari_nowplaying_layout who = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &one);
        assert(who.who.h > 0.0f && who.cast.h <= 0.0f && who.body.y >= who.who.y + who.who.h);
        assert(!rects_meet(who.btn_keep, who.btn_avoid));
        fari_hit_ctx pc = {0};
        pc.mode = FARI_MODE_NOWPLAYING;
        pc.skin = sk;
        pc.scale = 1.0f;
        pc.width = 440.0f;
        pc.height = 360.0f;
        pc.facts = &one;
        assert(hit_centre(&pc, who.btn_keep) == FARI_HIT_VOICE_KEEP);
        assert(hit_centre(&pc, who.btn_avoid) == FARI_HIT_VOICE_AVOID);
        pc.voice_acted = true;
        assert(hit_centre(&pc, who.btn_undo) == FARI_HIT_VOICE_UNDO);
        /* Another language is named where the voice is, without the actions of a drawn voice. English is not. */
        fari_reading_facts spoken = {.has_cast = true, .cast_count = 1U, .language = "en"};
        fari_nowplaying_layout said = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &spoken);
        assert(memcmp(&plain, &said, sizeof plain) == 0);
        snprintf(spoken.language, sizeof spoken.language, "pt");
        said = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 360.0f, false, &spoken);
        assert(said.who.h > 0.0f && said.btn_keep.w <= 0.0f && said.btn_avoid.w <= 0.0f && said.btn_undo.w <= 0.0f);
        assert(said.body.y >= said.who.y + said.who.h);
        /* A long summary shortens before the names of several speakers go. */
        fari_reading_facts talk = facts;
        talk.cast_count = 3U;
        talk.cast[0].drawn = true;
        fari_nowplaying_layout tight = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 336.0f, false, &talk);
        assert(tight.cast_lines > 0 && tight.who.y >= tight.cast.y + tight.cast.h);
        assert(!rects_meet(tight.who, tight.body));
        /* A short player gives up the voices before the words. */
        fari_nowplaying_layout low = fari_layout_nowplaying_facts(sk, 1.0f, 440.0f, 190.0f, false, &facts);
        assert(low.cast_lines == 0 && low.cast.h <= 0.0f && low.who.h <= 0.0f);
    }
}

static const char VOICE_PREFS_SNAPSHOT[] =
    "{\"schema\":\"fari/ui-catalog-1\",\"default_route\":\"local:kokoro\",\"settings\":{"
    "\"speech.accent\":{\"value\":\"british\",\"origin\":\"settings\",\"config_value\":\"\"},"
    "\"speech.accents\":{\"value\":{\"gemini\":\"irish\"},\"origin\":\"settings\",\"config_value\":{}},"
    "\"speech.voices\":{\"value\":{\"kokoro\":\"bf_emma\",\"local:kokoro\":\"bf_emma\",\"gemini:gemini-3.8-flash-tts-preview\":\"Kore\"},\"origin\":\"settings\",\"config_value\":{}},"
    "\"speech.voice_gender\":{\"value\":\"female\",\"origin\":\"settings\",\"config_value\":\"\"},"
    "\"speech.voices_avoided\":{\"value\":{\"gemini\":[],\"kokoro\":[\"am_adam\"]},\"origin\":\"settings\",\"config_value\":{}},"
    "\"speech.voice_variety\":{\"value\":\"off\",\"origin\":\"default\",\"config_value\":\"off\"}},"
    "\"cast\":{\"families\":["
    "{\"id\":\"kokoro\",\"label\":\"Kokoro\",\"active\":true,\"voices\":["
    "{\"id\":\"af_heart\",\"label\":\"Heart\",\"gender\":\"female\",\"accent\":\"american\"},"
    "{\"id\":\"bf_emma\",\"label\":\"Emma\",\"gender\":\"female\",\"accent\":\"british\"},"
    "{\"id\":\"am_adam\",\"label\":\"Adam\",\"gender\":\"male\",\"accent\":\"american\"},"
    "{\"id\":\"bm_lewis\",\"label\":\"Lewis\",\"gender\":\"male\",\"accent\":\"british\"}]},"
    "{\"id\":\"gemini\",\"label\":\"Gemini\",\"active\":true,\"voices\":[{\"id\":\"Kore\",\"label\":\"Kore\"}]}],"
    "\"pins\":{},\"summary\":{},\"expression_hints\":{}},"
    "\"items\":[{\"kind\":\"route\",\"id\":\"local:kokoro\",\"route\":\"local:kokoro\",\"name\":\"Kokoro\"}]}\n";

static void test_voice_preferences_layout_and_hits(void) {
    static fari_route_catalog cat;
    static fari_route_catalog bare;
    assert(fari_catalog_parse_json(VOICE_PREFS_SNAPSHOT, &cat));
    const fari_voice_prefs *vp = &cat.voice_prefs;
    assert(vp->accent.present && strcmp(vp->accent.value, "british") == 0 && vp->variety.present);
    assert(strcmp(fari_voice_pref_find(vp->accents, vp->accent_count, "gemini"), "irish") == 0);
    assert(fari_voice_pref_find(vp->accents, vp->accent_count, "kokoro") == NULL);
    assert(strcmp(fari_voice_pref_find(vp->voices, vp->voice_count, "kokoro"), "bf_emma") == 0);

    /* A voice chosen for the family wins over drawing one, and unset means matching. */
    assert(strcmp(vp->gender.value, "female") == 0 && vp->avoided_count == 1U);
    fari_voice_prefs mine = *vp;
    snprintf(mine.variety.value, sizeof mine.variety.value, "any");
    assert(fari_voice_choice_for(&mine, NULL, "kokoro") == FARI_VOICE_SAME);
    /* An exact route entry decides for that route alone. */
    assert(strcmp(fari_saved_voice(vp, "gemini:gemini-3.8-flash-tts-preview", "gemini"), "Kore") == 0);
    assert(fari_voice_choice_for(&mine, "gemini:gemini-3.8-flash-tts-preview", "gemini") == FARI_VOICE_SAME);
    assert(fari_saved_voice(vp, "gemini:other", "gemini") == NULL);
    assert(fari_voice_choice_for(&mine, NULL, "gemini") == FARI_VOICE_SURPRISE);
    snprintf(mine.variety.value, sizeof mine.variety.value, "rotate");
    assert(fari_voice_choice_for(&mine, NULL, "gemini") == FARI_VOICE_MATCHING);
    mine.variety.value[0] = '\0';
    assert(fari_voice_choice_for(&mine, NULL, "gemini") == FARI_VOICE_MATCHING);

    /* The count follows accent, gender and the voices never wanted again. */
    const fari_cast_family *kokoro = fari_cast_active_family(&cat, 0);
    size_t match = 0U;
    assert(fari_voice_match_count(kokoro, NULL, vp, "", "", &match) && match == 3U);
    assert(fari_voice_match_count(kokoro, NULL, vp, "british", "", &match) && match == 2U);
    assert(fari_voice_match_count(kokoro, NULL, vp, "british", "male", &match) && match == 1U);
    assert(fari_voice_match_count(kokoro, NULL, vp, "american", "male", &match) && match == 0U);
    fari_voice_avoid_put(&mine, "kokoro", "am_adam", false);
    assert(!fari_voice_avoided(&mine, "kokoro", "am_adam") && fari_voice_avoided(vp, "kokoro", "am_adam"));
    assert(fari_voice_match_count(kokoro, NULL, &mine, "american", "male", &match) && match == 1U);
    fari_voice_avoid_put(&mine, "gemini", "am_adam", true);
    assert(!fari_voice_avoided(&mine, "kokoro", "am_adam"));

    char key[160];
    assert(fari_cast_pin_key(FARI_DEFAULT_VOICE_SPEAKER, "kokoro", key, sizeof key));
    assert(strcmp(key, "speech.voices.kokoro") == 0);

    assert(fari_catalog_parse_json(VOICE_PREFS_SNAPSHOT, &bare));
    memset(&bare.voice_prefs, 0, sizeof bare.voice_prefs);
    for (int k = 0; k < FARI_SKIN_COUNT; ++k) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)k);
        fari_rect body = {16.0f, 60.0f, 400.0f, 900.0f};
        fari_speech_view view = {.home = 1, .family = 0, .per_model = true, .avoided = true};
        fari_settings_speech_layout with = fari_layout_settings_speech_view(sk, 1.0f, body, &cat, view);
        fari_settings_speech_layout without = fari_layout_settings_speech_view(sk, 1.0f, body, &bare, view);
        /* Settings the application does not report take no room. */
        assert(without.voices.group.h <= 0.0f && without.voices.choice_segs[0].h <= 0.0f);
        assert(with.content_h > without.content_h);
        const fari_settings_voices_layout *V = &with.voices;
        assert(V->home == 1 && V->family == 0 && V->fam_count == 2U && V->avoided_shown == 1U);
        /* Gemini has no voice of its own and never varies: the same voice, with its picker and no accent to match. */
        assert(V->choice == FARI_VOICE_SAME && V->home_voice_row.h > 0.0f && V->gender_row.h <= 0.0f);
        const fari_rect rows[] = {V->choice_segs[0], V->choice_hint, V->home_voice_row, V->avoided_row,
                                  V->avoided_rows[0], V->per_model_row, V->fam_segs[0], V->voice_row,
                                  V->fam_accent_row};
        for (size_t i = 0U; i + 1U < sizeof rows / sizeof rows[0]; ++i) {
            assert(rows[i].h > 0.0f && rows[i + 1U].y >= rows[i].y + rows[i].h);
        }
        view.per_model = false;
        view.avoided = false;
        fari_settings_speech_layout shut = fari_layout_settings_speech_view(sk, 1.0f, body, &cat, view);
        assert(shut.voices.per_model_row.h > 0.0f && shut.voices.fam_segs[0].h <= 0.0f);
        assert(shut.voices.avoided_row.h > 0.0f && shut.voices.avoided_shown == 0U);

        snprintf(cat.voice_prefs.variety.value, sizeof cat.voice_prefs.variety.value, "random");
        with = fari_layout_settings_speech_view(sk, 1.0f, body, &cat, view);
        assert(V->choice == FARI_VOICE_MATCHING && V->home_voice_row.h <= 0.0f);
        assert(V->accent_row.h > 0.0f && V->gender_row.y >= V->accent_row.y + V->accent_row.h);
        assert(V->match_note.y >= V->gender_row.y + V->gender_row.h);
        assert(V->accent_dec.x + V->accent_dec.w <= V->accent_val.x && V->accent_val.x > body.x + 90.0f);
        assert(V->accent_val.x + V->accent_val.w <= V->accent_inc.x);
        snprintf(cat.voice_prefs.variety.value, sizeof cat.voice_prefs.variety.value, "any");
        with = fari_layout_settings_speech_view(sk, 1.0f, body, &cat, view);
        assert(V->choice == FARI_VOICE_SURPRISE && V->accent_row.h <= 0.0f && V->home_voice_row.h <= 0.0f);
        snprintf(cat.voice_prefs.variety.value, sizeof cat.voice_prefs.variety.value, "off");
    }
    fari_catalog_deinit(&cat);
    fari_catalog_deinit(&bare);
}

typedef struct one_reading_rig {
    char dir[64];
    char sock[96];
    char log[96];
    pid_t pid;
    char resp[8192];
} one_reading_rig;

static void rig_path(const one_reading_rig *r, const char *name, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s", r->dir, name);
}

static void rig_file(const one_reading_rig *r, const char *name, const char *body) {
    char path[128];
    char part[136];
    rig_path(r, name, path, sizeof path);
    snprintf(part, sizeof part, "%s.part", path);
    FILE *f = fopen(part, "w");
    assert(f != NULL);
    fputs(body, f);
    fclose(f);
    assert(rename(part, path) == 0);
}

static void rig_send(one_reading_rig *r, const char *req) {
    char line[512];
    snprintf(line, sizeof line, "%s\n", req);
    assert(send_ipc(r->sock, line, r->resp, sizeof r->resp));
}

static bool rig_status(one_reading_rig *r, const char *want) {
    for (int i = 0; i < 250; ++i) {
        rig_send(r, "{\"verb\":\"status\"}");
        if (strstr(r->resp, want) != NULL) {
            return true;
        }
        sleep_ms(20);
    }
    fprintf(stderr, "status never showed %s: %s\n", want, r->resp);
    return false;
}

static void rig_key(one_reading_rig *r, const char *key) {
    char req[96];
    snprintf(req, sizeof req, "{\"verb\":\"key\",\"arg\":\"%s\"}", key);
    rig_send(r, req);
}

/* Lines of the command log that hold WHAT. */
static size_t rig_count(const one_reading_rig *r, const char *what) {
    FILE *f = fopen(r->log, "r");
    size_t n = 0U;
    char line[2048];
    while (f != NULL && fgets(line, sizeof line, f) != NULL) {
        n += (strstr(line, what) != NULL) ? 1U : 0U;
    }
    if (f != NULL) {
        fclose(f);
    }
    return n;
}

/* A stand-in `fari` whose behaviour follows the file `mode`, and an overlay drawing offscreen. */
static void rig_start(one_reading_rig *r, const char *bin) {
    snprintf(r->dir, sizeof r->dir, "/tmp/fari-one-XXXXXX");
    assert(mkdtemp(r->dir) != NULL);
    rig_path(r, "s.sock", r->sock, sizeof r->sock);
    rig_path(r, "argv.log", r->log, sizeof r->log);
    rig_file(r, "cat.json", VOICE_PREFS_SNAPSHOT);
    rig_file(r, "accents.json",
             "{\"ok\":true,\"result\":{\"accents\":[{\"id\":\"british\",\"label\":\"British\",\"support\":\"native\"},"
             "{\"id\":\"irish\",\"label\":\"Irish\",\"support\":\"unavailable\"}]}}\n");
    rig_file(r, "mode", "play");
    char shim[128];
    rig_path(r, "fari-stub", shim, sizeof shim);
    FILE *sh = fopen(shim, "w");
    assert(sh != NULL);
    fprintf(sh, "#!/bin/bash\nD='%s'\n", r->dir);
    fputs("line=ARGV:; for a in \"$@\"; do line=\"$line<$a>\"; done; echo \"$line\" >> \"$D/argv.log\"\n"
          "case \"$1 $2\" in\n"
          "  'settings snapshot') cat \"$D/cat.json\"; exit;;\n"
          "  'readings --json') cat \"$D/recent.json\" 2>/dev/null; exit;;\n"
          "  'voices --route') cat \"$D/accents.json\"; exit;;\n"
          "  'voices '*) [ -e \"$D/refuse\" ] && exit 1; exit 0;;\n"
          "  'region reader') cat \"$D/reader.json\"; exit;;\n"
          "  speak*|region*) ;;\n"
          "  *) exit;;\n"
          "esac\n"
          "verb=$1; action=$2; known=; fin=; text=; held=; while [ $# -gt 0 ]; do case \"$1\" in\n"
          "  --to-text) text=1;; --capture) held=$2;; --geometry) known=$2;; --status-fd) S=$2;; --pcm-fd) P=$2;; --capture-ack-fd) A=$2;; esac; shift; done\n"
          "say() { printf '%s\\n' \"$1\" >&\"$S\"; }\n"
          "mode=$(cat \"$D/mode\")\n"
          "hand_over() { hold; [ \"$mode\" = empty ] && {\n"
          "    say '{\"event\":\"failed\",\"error_class\":\"EmptyOCR\",\"reason\":\"No text\"}'; exit 1; }\n"
          "  N=$(cat \"$D/capture\"); cp \"$D/text\" \"$D/$N.txt\"; : > \"$D/$N.png\"\n"
          "  say \"{\\\"event\\\":\\\"recognized\\\",\\\"capture\\\":\\\"$N\\\",\\\"text_path\\\":\\\"$D/$N.txt\\\","
          "\\\"picture_path\\\":\\\"$D/$N.png\\\"$(cat \"$D/extra\" 2>/dev/null)}\"; exit 0; }\n"
          "hold() { while [ ! -e \"$D/go\" ]; do sleep 0.02; done; rm \"$D/go\"; }\n"
          "G=5,5 ; [ -e \"$D/geometry\" ] && G=$(cat \"$D/geometry\")\n"
          "if [ $verb = region ] && [ -n \"$held\" ]; then echo \"$held\" > \"$D/capture\"\n"
          "  [ -n \"$text\" ] && { say '{\"event\":\"ocr\",\"mode\":\"single\"}'; hand_over; }\n"
          "  say '{\"event\":\"ocr\",\"mode\":\"single\",\"reading_id\":\"read-1\"}'; hold\n"
          "elif [ $verb = region ] && [ $action = read ]; then\n"
          "  [ \"$mode\" = refuse ] && { say '{\"event\":\"refused\",\"error_class\":\"PolicyError\"}'; exit 3; }\n"
          "  say '{\"event\":\"selecting\",\"mode\":\"single\"}'; hold\n"
          "  [ \"$mode\" = cancel ] && { say '{\"event\":\"cancelled\"}'; exit 130; }\n"
          "  [ \"$mode\" = quiet ] && exit 130\n"
          "  [ \"$mode\" = die ] && kill -9 $$\n"
          "  say \"{\\\"event\\\":\\\"capture_region\\\",\\\"mode\\\":\\\"single\\\",\\\"geometry\\\":\\\"$G\\\",\\\"scroll\\\":true}\"\n"
          "  read -r ok <&\"$A\"; [ \"$ok\" = covered ] && echo COVERED >> \"$D/argv.log\" || echo \"ACK:$ok\" >> \"$D/argv.log\"\n"
          "  [ \"$ok\" = covered ] && [ ! -e \"$D/excluded\" ] && {\n"
          "    say \"{\\\"event\\\":\\\"capture_region\\\",\\\"mode\\\":\\\"single\\\",\\\"geometry\\\":\\\"$G\\\",\\\"scroll\\\":true,\\\"clear\\\":true}\"\n"
          "    read -r ok <&\"$A\"; echo \"ACK:$ok\" >> \"$D/argv.log\"; }\n"
          "  say '{\"event\":\"capturing\",\"mode\":\"single\"}'\n"
          "  [ -n \"$text\" ] && { say '{\"event\":\"ocr\",\"mode\":\"single\"}'; hand_over; }\n"
          "  say '{\"event\":\"ocr\",\"mode\":\"single\",\"reading_id\":\"read-1\"}'; hold\n"
          "elif [ $verb = region ] && [ -n \"$known\" ]; then\n"
          "  trap 'fin=1' USR1\n"
          "  say \"{\\\"event\\\":\\\"capture_region\\\",\\\"mode\\\":\\\"scroll\\\",\\\"geometry\\\":\\\"$known\\\"}\"\n"
          "  read -r ok <&\"$A\"; [ \"$ok\" = covered ] && echo SCROLL-COVERED >> \"$D/argv.log\" || echo \"ACK:$ok\" >> \"$D/argv.log\"\n"
          "  [ \"$ok\" = covered ] && [ ! -e \"$D/excluded\" ] && {\n"
          "    say \"{\\\"event\\\":\\\"capture_region\\\",\\\"mode\\\":\\\"scroll\\\",\\\"geometry\\\":\\\"$known\\\",\\\"clear\\\":true}\"\n"
          "    read -r ok <&\"$A\"; echo \"ACK:$ok\" >> \"$D/argv.log\"; }\n"
          "  say '{\"event\":\"capturing\",\"mode\":\"scroll\"}'\n"
          "  while [ -z \"$fin\" ]; do sleep 0.02; done; say '{\"event\":\"ocr\",\"mode\":\"scroll\"}'\n"
          "  [ -n \"$text\" ] && hand_over\n"
          "fi\n",
          sh);
    fputs("if [ \"$mode\" = plain ]; then say '{\"event\":\"accepted\"}'; else\n"
          "  say '{\"event\":\"accepted\",\"speed\":0.8}'; fi\n"
          "if [ $verb = region ] && [ $action != read ] && [ -z \"$known\" ]; then\n"
          "  say '{\"event\":\"selecting\",\"mode\":\"single\"}'\n"
          "  while [ ! -e \"$D/go\" ]; do sleep 0.02; done\n"
          "  if [ \"$mode\" = cancel ]; then say '{\"event\":\"cancelled\"}'; exit 130; fi\n"
          "  say '{\"event\":\"capture_region\",\"geometry\":\"5,5 40x40\",\"mode\":\"single\"}'\n"
          "  head -c 1 <&\"$A\" >/dev/null; say '{\"event\":\"ocr\"}'\n"
          "fi\n"
          "if [ \"$mode\" = fail ]; then\n"
          "  say '{\"event\":\"error\",\"error_class\":\"SynthesisError\",\"message\":\"broken\"}'; exit 1; fi\n"
          "if [ \"$mode\" = wait ]; then exec sleep 20; fi\n"
          "F='\"altered\":true,\"change_summary\":\"Shorter\",\"cast\":[{\"speaker\":\"Ana\",\"voice\":\"bf_emma\"},"
          "{\"speaker\":\"Tom\",\"voice\":\"af_heart\"}]'\n"
          "[ \"$mode\" = drawn ] && F='\"cast\":[{\"speaker\":\"Ana\",\"voice\":\"bf_emma\",\"about\":\"sailor\","
          "\"drawn\":true},{\"speaker\":\"Tom\",\"voice\":\"bm_lewis\",\"drawn\":true},"
          "{\"speaker\":\"Kit\",\"voice\":\"af_heart\"}]'\n"
          "[ \"$mode\" = plain ] && F='\"altered\":false'\n"
          "say \"{\\\"event\\\":\\\"text\\\",\\\"text\\\":\\\"Hello there.\\\",\\\"start_seconds\\\":0.0,$F}\"\n"
          "say '{\"event\":\"first_audio\"}'\n"
          "{ printf 'FARIPCM1\\300\\135\\0\\0\\1\\0\\2\\0\\0\\0\\0\\0\\0\\167\\1\\0'; head -c 96000 /dev/zero;"
          " printf '\\0\\0\\0\\0'; } >&\"$P\"\n"
          "say '{\"event\":\"complete\"}'\n",
          sh);
    fclose(sh);
    assert(chmod(shim, 0700) == 0);
    char open_shim[128];
    rig_path(r, "xdg-open", open_shim, sizeof open_shim);
    sh = fopen(open_shim, "w");
    assert(sh != NULL);
    fprintf(sh, "#!/bin/bash\necho \"OPEN:$1\" >> '%s'\n", r->log);
    fclose(sh);
    assert(chmod(open_shim, 0700) == 0);
    rig_path(r, "rotulus", open_shim, sizeof open_shim);
    sh = fopen(open_shim, "w");
    assert(sh != NULL);
    fprintf(sh, "#!/bin/bash\necho \"ROTULUS:$*\" >> '%s'\n", r->log);
    fclose(sh);
    assert(chmod(open_shim, 0700) == 0);

    r->pid = fork();
    assert(r->pid >= 0);
    if (r->pid == 0) {
        static const char *const homes[] = {"XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME",
                                            "XDG_RUNTIME_DIR"};
        (void)prctl(PR_SET_PDEATHSIG, SIGKILL);
        unsetenv("WAYLAND_DISPLAY");
        unsetenv("FARI_REGION_CAPTURE_BIN");
        for (size_t i = 0U; i < sizeof homes / sizeof homes[0]; ++i) {
            setenv(homes[i], r->dir, 1);
        }
        char cat[128];
        rig_path(r, "cat.json", cat, sizeof cat);
        setenv("FARI_UI_CATALOG_JSON", cat, 1);
        setenv("FARI_BIN", shim, 1);
        char path[4096];
        snprintf(path, sizeof path, "%s:%s", r->dir, getenv("PATH"));
        setenv("PATH", path, 1);
        int dn = open("/dev/null", O_RDWR);
        if (dn >= 0) {
            dup2(dn, STDIN_FILENO);
            dup2(dn, STDOUT_FILENO);
            dup2(dn, STDERR_FILENO);
        }
        execl(bin, bin, "--offscreen", "640x560", "--mode", "open", "--audio-device", "null", "--linger", "30",
              "--control-socket", r->sock, (char *)NULL);
        _exit(127);
    }
    g_test_child_pid = (sig_atomic_t)r->pid;
    bool up = false;
    for (int i = 0; i < 250 && !up; ++i) {
        up = send_ipc(r->sock, "{\"verb\":\"status\"}\n", r->resp, sizeof r->resp);
        sleep_ms(up ? 0 : 20);
    }
    assert(up);
}

static void rig_stop(one_reading_rig *r) {
    rig_send(r, "{\"verb\":\"stop\"}");
    int st = 0;
    assert(waitpid(r->pid, &st, 0) == r->pid);
    g_test_child_pid = 0;
    assert(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    char cmd[96];
    assert(strncmp(r->dir, "/tmp/fari-one-", 14U) == 0);
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", r->dir);
    assert(system(cmd) == 0);
}

#define ONE_READING_ARGS "<--steer><Three points><--accent><irish>"

static void rig_fill(one_reading_rig *r) {
    rig_send(r, "{\"verb\":\"open\"}");
    rig_send(r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_send(r, "{\"verb\":\"steer\",\"arg\":\"open\",\"text\":\"Three points\"}");
    rig_send(r, "{\"verb\":\"reading_accent\",\"arg\":\"irish\"}");
}

static void test_offscreen_instruction_belongs_to_one_reading(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);

    /* Nothing asks for the accents until a control that shows them is open. */
    rig_send(&r, "{\"verb\":\"open\"}");
    sleep_ms(150);
    assert(rig_count(&r, "<voices><--route>") == 0U);

    /* Keyboard: open, leave for the text and come back, hide without losing the words. */
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_key(&r, "ctrl+i");
    assert(rig_status(&r, "\"steer_focused\": true"));
    assert(rig_status(&r, "\"accents_known\": 2"));
    assert(rig_count(&r, "<voices><--route><local:kokoro>") == 1U);
    rig_send(&r, "{\"verb\":\"steer\",\"text\":\"Three points\"}");
    rig_key(&r, "tab");
    assert(rig_status(&r, "\"steer_focused\": false") && strstr(r.resp, "\"steer_open\": true") != NULL);
    rig_key(&r, "tab");
    rig_key(&r, "alt+down");
    assert(rig_status(&r, "\"steer_focused\": true") && strstr(r.resp, "\"reading_accent\": \"\"") == NULL);
    rig_key(&r, "escape");
    assert(rig_status(&r, "\"steer_open\": false") && strstr(r.resp, "\"steer_len\": 12") != NULL);
    assert(strstr(r.resp, "\"mode\": \"compose\"") != NULL);

    /* A failure hands everything back, and trying again sends it all again. */
    rig_file(&r, "mode", "fail");
    rig_fill(&r);
    rig_send(&r, "{\"verb\":\"speak\"}");
    assert(rig_status(&r, "\"job_state\": \"failed\""));
    assert(strstr(r.resp, "\"steer_len\": 12") != NULL && strstr(r.resp, "\"reading_accent\": \"irish\"") != NULL);
    assert(strstr(r.resp, "\"compose_len\": 12") != NULL);
    assert(rig_count(&r, ONE_READING_ARGS) == 1U);
    rig_file(&r, "mode", "play");
    rig_send(&r, "{\"verb\":\"retry\"}");
    assert(rig_status(&r, "\"altered\": true"));
    assert(strstr(r.resp, "\"cast_count\": 2") != NULL);
    assert(rig_count(&r, ONE_READING_ARGS) == 2U);
    assert(strstr(r.resp, "\"steer_len\": 0") != NULL && strstr(r.resp, "\"reading_accent\": \"\"") != NULL);
    assert(rig_status(&r, "\"speed\": 0.8"));

    /* The next reading carries neither the instruction, nor the pace, nor what the last one reported. */
    rig_file(&r, "mode", "plain");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Plain.\"}");
    size_t speaks = rig_count(&r, "ARGV:<speak>");
    rig_send(&r, "{\"verb\":\"speak\"}");
    for (int i = 0; i < 250 && rig_count(&r, "ARGV:<speak>") == speaks; ++i) {
        sleep_ms(20);
    }
    assert(rig_count(&r, "ARGV:<speak>") == speaks + 1U && rig_count(&r, "<--steer>") == 2U);
    assert(rig_count(&r, "<--accent>") == 2U);
    assert(rig_status(&r, "\"has_audio\": true") && rig_status(&r, "\"spoken_chars\": 12"));
    assert(strstr(r.resp, "\"speed\": 1.0") != NULL && strstr(r.resp, "\"altered\": false") != NULL);
    assert(strstr(r.resp, "\"cast_count\": 0") != NULL);
    /* An accent for one reading is never saved. */
    assert(rig_count(&r, "<settings><set>") == 0U);

    /* Stopping before any sound keeps the draft and the instruction. */
    rig_file(&r, "mode", "wait");
    rig_fill(&r);
    rig_send(&r, "{\"verb\":\"speak\"}");
    assert(rig_status(&r, "\"steer_len\": 0"));
    rig_send(&r, "{\"verb\":\"back\"}");
    assert(rig_status(&r, "\"steer_len\": 12") && strstr(r.resp, "\"compose_len\": 12") != NULL);
    rig_stop(&r);
}

static void test_offscreen_region_keeps_instruction_until_captured(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    char go[96];
    rig_path(&r, "go", go, sizeof go);

    rig_file(&r, "mode", "cancel");
    rig_fill(&r);
    rig_send(&r, "{\"verb\":\"capture_single\"}");
    assert(rig_status(&r, "\"job_running\": true"));
    for (int i = 0; i < 250 && rig_count(&r, "ARGV:<region>") == 0U; ++i) {
        sleep_ms(20);
    }
    assert(rig_count(&r, ONE_READING_ARGS) == 1U);
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(strstr(r.resp, "\"steer_len\": 12") != NULL);
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"job_running\": false"));
    assert(strstr(r.resp, "\"steer_len\": 12") != NULL && strstr(r.resp, "\"compose_len\": 12") != NULL);
    assert(strstr(r.resp, "\"reading_accent\": \"irish\"") != NULL);

    unlink(go);
    rig_file(&r, "mode", "wait");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"reading_voice\",\"arg\":\"female\"}");
    rig_send(&r, "{\"verb\":\"capture_single\"}");
    assert(rig_status(&r, "\"job_running\": true") && strstr(r.resp, "\"steer_len\": 12") != NULL);
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"steer_len\": 0"));
    assert(rig_count(&r, "ARGV:<region>") == 2U && rig_count(&r, "<--voice-gender><female>") == 1U);
    rig_stop(&r);
}

static void rig_wait_log(const one_reading_rig *r, const char *what, size_t n) {
    for (int i = 0; i < 250 && rig_count(r, what) < n; ++i) {
        sleep_ms(20);
    }
    assert(rig_count(r, what) == n);
}

static int32_t rig_int(const one_reading_rig *r, const char *key) {
    int32_t v = 0;
    assert(extract_test_json_int(r->resp, key, &v));
    return v;
}

static void rig_click(one_reading_rig *r, fari_rect at) {
    char req[96];
    snprintf(req, sizeof req, "{\"verb\":\"click\",\"arg\":\"%.1f,%.1f\"}", (double)(at.x + at.w * 0.5f),
             (double)(at.y + at.h * 0.5f));
    rig_send(r, req);
}

/* A region run up to the reading of its text, with the button beside it. */
static void rig_read_region(one_reading_rig *r, const char *verb) {
    char go[96];
    rig_path(r, "go", go, sizeof go);
    unlink(go);
    size_t acks = rig_count(r, "ACK:");
    rig_send(r, verb);
    assert(strstr(r->resp, "\"capture_hidden\": false") != NULL && strstr(r->resp, "\"card_blank\": false") != NULL);
    assert(strstr(r->resp, "\"mode\": \"playback\"") != NULL);
    rig_file(r, "go", "");
    rig_wait_log(r, "ACK:", acks + 1U);
    assert(rig_status(r, "\"scroll_offered\": true") && rig_status(r, "\"card_blank\": false"));
    assert(strstr(r->resp, "\"capture_hidden\": false") != NULL);
    assert(rig_status(r, "\"reading_id\": \"read-1\""));
}

/* A scroll that replaces a listed reading hides its row until the run is over. */
static void rig_scroll_hides_replaced(one_reading_rig *r) {
    rig_send(r, "{\"verb\":\"open\"}");
    assert(rig_status(r, "\"recent_count\": 2"));
    rig_file(r, "mode", "wait");
    rig_read_region(r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    rig_send(r, "{\"verb\":\"scroll_float\",\"arg\":\"click\"}");
    assert(rig_status(r, "\"job_state\": \"capturing\"") && strstr(r->resp, "\"recent_count\": 2") != NULL);
    rig_send(r, "{\"verb\":\"finish_capture\"}");
    assert(rig_status(r, "\"recent_count\": 1"));
    rig_send(r, "{\"verb\":\"back\"}");
    assert(rig_status(r, "\"recent_count\": 2"));
}

static void test_offscreen_region_goes_on_to_scroll(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    char go[96];
    rig_path(&r, "go", go, sizeof go);

    /* Every ending without a picture brings compose back where it was, with its wishes. */
    rig_fill(&r);
    rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    int32_t top = rig_int(&r, "margin_top");
    int32_t left = rig_int(&r, "margin_left");
    static const char *const endings[] = {"cancel", "quiet", "die", "refuse"};
    for (size_t i = 0U; i < sizeof endings / sizeof endings[0]; ++i) {
        unlink(go);
        rig_file(&r, "mode", endings[i]);
        rig_send(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
        if (i < 3U) {
            rig_wait_log(&r, "ARGV:<region><read><--surface>", i + 1U);
            assert(strstr(r.resp, "\"capture_hidden\": false") != NULL);
            rig_file(&r, "go", "");
        }
        assert(rig_status(&r, (i < 2U) ? "\"mode\": \"compose\"" : "\"mode\": \"playback\""));
        assert(strstr(r.resp, "\"scroll_offered\": false") != NULL && strstr(r.resp, "\"steer_len\": 12") != NULL);
        rig_send(&r, "{\"verb\":\"open\"}");
        rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
        rig_send(&r, "{\"verb\":\"status\"}");
        assert(rig_int(&r, "margin_top") == top && rig_int(&r, "margin_left") == left);
    }

    /* The button beside the region goes on with the same wishes and names the reading it replaces. */
    rig_file(&r, "mode", "play");
    rig_file(&r, "geometry", "100,60 400x200");
    rig_send(&r, "{\"verb\":\"reading_voice\",\"arg\":\"female\"}");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    assert(rig_count(&r, "ARGV:<region><read><--surface>") == 5U);
    assert(strstr(r.resp, "\"scroll_float\": true") != NULL && strstr(r.resp, "\"steer_len\": 0") != NULL);
    fari_area button = {rig_int(&r, "scroll_float_x"), rig_int(&r, "scroll_float_y"), 90, 36};
    fari_area card = {rig_int(&r, "margin_left"), rig_int(&r, "margin_top"), rig_int(&r, "width"),
                      rig_int(&r, "height")};
    fari_area region = {100, 60, 400, 200};
    assert(areas_apart(button, region) && areas_apart(button, card) && areas_apart(card, region));
    rig_file(&r, "mode", "fail");
    rig_send(&r, "{\"verb\":\"scroll_float\",\"arg\":\"click\"}");
#define SCROLL_ON "<region><scroll><--geometry><100,60 400x200><--replaces><read-1><--surface><overlay>"
#define SCROLL_WISHES "<--steer><Three points><--accent><irish><--voice-gender><female>"
    rig_wait_log(&r, SCROLL_ON, 1U);
    assert(rig_count(&r, SCROLL_WISHES) == 2U);
    assert(rig_status(&r, "\"job_state\": \"capturing\""));
    assert(strstr(r.resp, "\"scroll_offered\": false") != NULL && strstr(r.resp, "\"scroll_float\": false") != NULL);

    /* While the scroll may set the short reading aside, its row is not offered. */
    rig_file(&r, "recent.json",
             "{\"ok\":true,\"result\":[{\"id\":\"read-1\",\"title\":\"Short\"},{\"id\":\"old-1\",\"title\":\"Old\"}]}\n");

    /* A failed scroll is tried again on the same region, and the same key that starts a capture ends it. */
    rig_send(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    assert(rig_status(&r, "\"job_state\": \"failed\""));
    rig_file(&r, "mode", "play");
    rig_send(&r, "{\"verb\":\"retry\"}");
    rig_wait_log(&r, SCROLL_ON, 2U);
    assert(rig_count(&r, SCROLL_WISHES) == 3U);
    assert(rig_status(&r, "\"job_state\": \"capturing\""));
    rig_send(&r, "{\"verb\":\"finish_capture\"}");
    assert(rig_status(&r, "\"has_audio\": true") && strstr(r.resp, "\"scroll_offered\": false") != NULL);
    assert(rig_status(&r, "\"job_running\": false") && rig_status(&r, "\"recent_count\": 2"));
    assert(rig_int(&r, "margin_top") == top);
    rig_scroll_hides_replaced(&r);
    rig_file(&r, "mode", "play");

    /* The card offers it while loading, and the expanded player while it reads. */
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    const fari_skin *sk = NULL;
    for (int i = 0; i < (int)FARI_SKIN_COUNT; ++i) {
        char pat[64];
        snprintf(pat, sizeof pat, "\"skin\": \"%s\"", fari_skin_id_name((fari_skin_id)i));
        sk = (strstr(r.resp, pat) != NULL) ? fari_skin_get((fari_skin_id)i) : sk;
    }
    assert(sk != NULL);
    rig_click(&r, fari_layout_job_offer(sk, 1.0f, (float)rig_int(&r, "width"), (float)rig_int(&r, "height"),
                                        FARI_JOB_LOADING, true).btn_scroll);
    rig_wait_log(&r, SCROLL_ON, 4U);
    rig_send(&r, "{\"verb\":\"back\"}");
    assert(rig_status(&r, "\"mode\": \"compose\""));

    rig_file(&r, "mode", "plain");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"has_audio\": true") && rig_status(&r, "\"job_running\": false"));
    assert(strstr(r.resp, "\"scroll_offered\": true") != NULL);
    rig_send(&r, "{\"verb\":\"expand\"}");
    assert(rig_status(&r, "\"mode\": \"nowplaying\""));
    rig_key(&r, "s");
    rig_wait_log(&r, SCROLL_ON, 5U);

    /* Another reading ends the offer, and `s` does nothing for it. */
    rig_send(&r, "{\"verb\":\"back\"}");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Plain.\"}");
    rig_send(&r, "{\"verb\":\"speak\"}");
    assert(strstr(r.resp, "\"scroll_offered\": false") != NULL && strstr(r.resp, "\"scroll_float\": false") != NULL);
    assert(rig_status(&r, "\"has_audio\": true"));
    rig_send(&r, "{\"verb\":\"expand\"}");
    rig_key(&r, "s");
    sleep_ms(120);
    assert(rig_count(&r, "<region><scroll>") == 5U);
    rig_stop(&r);
}

static void test_offscreen_scroll_button_leaves(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "geometry", "100,60 400x200");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    assert(strstr(r.resp, "\"scroll_float\": true") != NULL);

    /* The pointer stops the clock. */
    rig_send(&r, "{\"verb\":\"scroll_float\",\"arg\":\"over\"}");
    int32_t held = rig_int(&r, "scroll_float_left_ms");
    assert(held > 2000 && held <= 5000);
    sleep_ms(400);
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(rig_int(&r, "scroll_float_left_ms") == held);
    rig_send(&r, "{\"verb\":\"scroll_float\",\"arg\":\"away\"}");
    sleep_ms(400);
    rig_send(&r, "{\"verb\":\"status\"}");
    int32_t later = rig_int(&r, "scroll_float_left_ms");
    assert(later <= held - 200 && later > 0);

    /* It leaves by itself, while the card keeps offering the scroll. */
    sleep_ms((unsigned)later + 300U);
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(strstr(r.resp, "\"scroll_float\": false") != NULL && strstr(r.resp, "\"scroll_offered\": true") != NULL);

    /* The whole output leaves no place for it, and the card still comes back. */
    rig_send(&r, "{\"verb\":\"back\"}");
    rig_file(&r, "geometry", "0,0 640x560");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    assert(strstr(r.resp, "\"scroll_float\": false") != NULL && strstr(r.resp, "\"scroll_offered\": true") != NULL);
    rig_stop(&r);
}

/* Runs a capture for its text up to the end, and returns when the box has taken it. */
static void rig_capture_text(one_reading_rig *r, const char *id, const char *text) {
    char go[96];
    rig_path(r, "go", go, sizeof go);
    unlink(go);
    rig_file(r, "capture", id);
    rig_file(r, "text", text);
    size_t acks = rig_count(r, "ACK:");
    rig_send(r, "{\"verb\":\"capture\"}");
    assert(strstr(r->resp, "\"mode\": \"compose\"") != NULL);
    assert(rig_status(r, "\"capture_step\": \"selecting\""));
    rig_file(r, "go", "");
    rig_wait_log(r, "ACK:", acks + 1U);
    assert(rig_status(r, "\"capture_step\": \"reading\"") && strstr(r->resp, "\"mode\": \"compose\"") != NULL);
    for (int i = 0; i < 250 && access(go, F_OK) == 0; ++i) {
        sleep_ms(20);
    }
    rig_file(r, "go", "");
    assert(rig_status(r, "\"capture_step\": \"none\""));
}

static bool rig_len(one_reading_rig *r, int32_t len) {
    char want[48];
    snprintf(want, sizeof want, "\"compose_len\": %d,", (int)len);
    return rig_status(r, want);
}

static void rig_scroll_text(one_reading_rig *r, const char *id, const char *text) {
    size_t scrolls = rig_count(r, "ARGV:<region><scroll>");
    rig_send(r, "{\"verb\":\"scroll_float\",\"arg\":\"click\"}");
    rig_wait_log(r, "ARGV:<region><scroll><--geometry><20,20 60x40><--to-text>", scrolls + 1U);
    assert(rig_status(r, "\"capture_step\": \"scrolling\"") && strstr(r->resp, "\"mode\": \"compose\"") != NULL);
    rig_file(r, "capture", id);
    rig_file(r, "text", text);
    rig_send(r, "{\"verb\":\"capture\"}"); /* the key that starts a capture also finishes it */
    rig_file(r, "go", "");
    assert(rig_status(r, "\"capture_step\": \"none\""));
}

static void test_offscreen_capture_goes_to_the_box(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    static const char first[] = "The harbour was quiet before the light came.";
    static const char page[] = "The harbour was quiet before the light came.\n\nLater the market opened along the quay.";
    static const char other[] = "Snow lay on every roof of the small town.";
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "geometry", "20,20 60x40");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"steer\",\"arg\":\"open\",\"text\":\"Three points\"}");

    /* The text waits in the box with what was wished for it, and nothing is read. */
    rig_capture_text(&r, "cap-1", first);
    assert(rig_len(&r, (int32_t)strlen(first)) && rig_int(&r, "compose_caret") == (int32_t)strlen(first));
    assert(strstr(r.resp, "\"picture\": true") != NULL && strstr(r.resp, "\"steer_len\": 12") != NULL);
    assert(strstr(r.resp, "\"scroll_offered\": true") != NULL && strstr(r.resp, "\"job_running\": false") != NULL);
    assert(rig_count(&r, "ARGV:<region><read><--to-text><--surface><overlay>") == 1U);
    assert(rig_count(&r, "ARGV:<speak>") == 0U && rig_count(&r, "<region><read><--to-text>") == 1U);

    /* The next one is added below it, the one after below both, and every undo takes back one of them. */
    int32_t two = (int32_t)(strlen(first) + 2U + strlen(other));
    int32_t three = two + 2 + (int32_t)strlen("Third words of all.");
    rig_capture_text(&r, "cap-2", other);
    assert(rig_len(&r, two) && strstr(r.resp, "\"box_captures\": 2") != NULL);
    assert(strstr(r.resp, "\"capture_note\": \"Added below\"") != NULL);
    rig_capture_text(&r, "cap-2b", "Third words of all.");
    assert(rig_len(&r, three) && strstr(r.resp, "\"box_captures\": 3") != NULL);
    rig_key(&r, "ctrl+z");
    assert(rig_len(&r, two) && strstr(r.resp, "\"box_captures\": 2") != NULL);
    rig_key(&r, "ctrl+z");
    assert(rig_len(&r, (int32_t)strlen(first)) && strstr(r.resp, "\"box_captures\": 1") != NULL);

    /* An edited one stays, and the next follows as its own paragraph. */
    rig_key(&r, "right");
    rig_key(&r, "!");
    rig_capture_text(&r, "cap-3", other);
    int32_t both = (int32_t)(strlen(first) + 1U + 2U + strlen(other));
    assert(rig_len(&r, both) && rig_int(&r, "compose_caret") == both);
    assert(strstr(r.resp, "\"box_captures\": 2") != NULL);
    rig_key(&r, "ctrl+z");
    assert(rig_len(&r, (int32_t)strlen(first) + 1) && strstr(r.resp, "\"box_captures\": 1") != NULL);
    rig_capture_text(&r, "cap-3b", other);
    assert(rig_len(&r, both));

    /* Going on replaces what the short capture put in and nothing before it. */
    rig_scroll_text(&r, "cap-4", page);
    assert(rig_len(&r, (int32_t)(strlen(first) + 1U + 2U + strlen(page))));
    assert(strstr(r.resp, "\"scroll_offered\": false") != NULL);

    /* Speaking names what the text still comes from. */
    rig_send(&r, "{\"verb\":\"speak\"}");
    rig_wait_log(&r, "ARGV:<speak>", 1U);
    assert(rig_count(&r, "<--capture><cap-4>") == 1U && rig_count(&r, "<--capture><cap-3") == 0U);
    assert(rig_status(&r, "\"has_audio\": true") && strstr(r.resp, "\"picture\": true") != NULL);

    /* What was read makes room, and one undo brings it back. */
    int32_t read = rig_int(&r, "compose_len");
    rig_capture_text(&r, "cap-5", other);
    assert(rig_len(&r, (int32_t)strlen(other)));
    rig_key(&r, "ctrl+z");
    assert(rig_len(&r, read));

    /* Other words come without a picture. */
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Something else entirely.\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(strstr(r.resp, "\"picture\": false") != NULL);
    rig_send(&r, "{\"verb\":\"speak\"}");
    rig_wait_log(&r, "ARGV:<speak>", 2U);
    assert(rig_count(&r, "<--capture>") == 1U);
    rig_stop(&r);
}

static void test_offscreen_next_capture_can_replace(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    static const char first[] = "The harbour was quiet before the light came.";
    static const char other[] = "Snow lay on every roof of the small town.";
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "geometry", "20,20 60x40");
    /* What the stand-in says after the write must not be taken up. */
    rig_send(&r, "{\"verb\":\"settings_tab\",\"arg\":\"speech\"}");
    assert(rig_status(&r, "\"accents_known\": 2"));
    rig_file(&r, "cat.json", "not json");
    rig_send(&r, "{\"verb\":\"settings_tab\",\"arg\":\"output\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    double w = 0.0;
    double h = 0.0;
    assert(extract_json_num_field(r.resp, "width", &w) && extract_json_num_field(r.resp, "height", &h));
    const fari_skin *sk = fari_skin_get(FARI_SKIN_LIQUID);
    fari_rect body =
        fari_layout_settings_header(sk, 1.0f, (float)w, (float)h, FARI_SETTINGS_TAB_OUTPUT, true, false).body;
    rig_click(&r, fari_layout_capture_choice(sk, 1.0f, body, NULL).next_segs[1]);
    assert(wait_log_contains(r.log, "<settings><set><region.next><replace>"));

    rig_send(&r, "{\"verb\":\"open\"}");
    rig_capture_text(&r, "cap-1", first);
    rig_capture_text(&r, "cap-2", other);
    assert(rig_len(&r, (int32_t)strlen(other)) && strstr(r.resp, "\"box_captures\": 1") != NULL);
    assert(strstr(r.resp, "\"capture_note\": \"\"") != NULL);
    rig_key(&r, "ctrl+z");
    assert(rig_len(&r, (int32_t)strlen(first)) && strstr(r.resp, "\"box_captures\": 1") != NULL);
    rig_stop(&r);
}

/* A card that grows for added text shows the text before it as well. */
static void test_offscreen_added_capture_leaves_the_first_in_sight(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    static const char first[] =
        "The harbour was quiet before the light came. Small boats turned slowly against the rope.";
    static const char other[] =
        "Snow lay on every roof of the small town, and nobody had crossed the square yet.";
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "geometry", "20,20 60x40");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_capture_text(&r, "cap-1", first);
    assert(rig_len(&r, (int32_t)strlen(first)));
    rig_capture_text(&r, "cap-2", other);
    assert(rig_len(&r, (int32_t)(strlen(first) + 2U + strlen(other))));
    assert(strstr(r.resp, "\"compose_scroll\": 0.0") != NULL);

    /* A text whose reading was asked for is done with, before the first sound of it. */
    rig_file(&r, "mode", "wait");
    rig_send(&r, "{\"verb\":\"speak\"}");
    rig_wait_log(&r, "ARGV:<speak>", 1U);
    rig_file(&r, "mode", "play");
    rig_capture_text(&r, "cap-3", first);
    assert(rig_len(&r, (int32_t)strlen(first)) && strstr(r.resp, "\"box_captures\": 1") != NULL);
    rig_stop(&r);
}

/* Waits until the stand-in has taken the last `go`, and lets it on once more. */
static void rig_go(one_reading_rig *r) {
    char go[96];
    rig_path(r, "go", go, sizeof go);
    for (int i = 0; i < 250 && access(go, F_OK) == 0; ++i) {
        sleep_ms(20);
    }
    rig_file(r, "go", "");
}

static void test_offscreen_opened_picture_reads_like_a_capture(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "geometry", "20,20 60x40");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_capture_text(&r, "cap-1", "A region.");
    assert(strstr(r.resp, "\"scroll_offered\": true") != NULL);

    /* The button says at once how far it is, and there is no region to scroll. */
    rig_file(&r, "text", "A picture.");
    rig_send(&r, "{\"verb\":\"open_picture\",\"arg\":\"pic-1\"}");
    assert(strcmp(r.resp, "{\"ok\": true, \"capture\": \"pic-1\"}\n") == 0);
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(strstr(r.resp, "\"capture_step\": \"reading\"") != NULL && strstr(r.resp, "\"mode\": \"compose\"") != NULL);
    assert(strstr(r.resp, "\"scroll_offered\": false") != NULL);
    /* One that comes meanwhile waits for its turn. */
    rig_send(&r, "{\"verb\":\"open_picture\",\"arg\":\"pic-2\"}");
    assert(strstr(r.resp, "\"ok\": true") != NULL);
    sleep_ms(100);
    assert(rig_count(&r, "<--capture><pic-2>") == 0U);
    rig_go(&r);
    rig_wait_log(&r, "ARGV:<region><read><--capture><pic-2><--to-text><--surface><overlay>", 1U);
    rig_go(&r);
    assert(rig_status(&r, "\"capture_step\": \"none\"") && rig_len(&r, 9 + 2 + 10 + 2 + 10));
    assert(strstr(r.resp, "\"box_captures\": 3") != NULL && strstr(r.resp, "\"scroll_offered\": false") != NULL);
    assert(strstr(r.resp, "\"picture\": true") != NULL);
    rig_send(&r, "{\"verb\":\"speak\"}");
    rig_wait_log(&r, "<--capture><cap-1><--capture><pic-1><--capture><pic-2>", 1U);

    /* A selection that is going on is finished first, and giving it up does not lose the picture. */
    char go[96];
    rig_path(&r, "go", go, sizeof go);
    unlink(go);
    rig_send(&r, "{\"verb\":\"capture\"}");
    assert(rig_status(&r, "\"capture_step\": \"selecting\""));
    rig_send(&r, "{\"verb\":\"open_picture\",\"arg\":\"pic-3\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    assert(strstr(r.resp, "\"capture_step\": \"selecting\"") != NULL);
    rig_key(&r, "escape");
    rig_wait_log(&r, "<region><read><--capture><pic-3><--to-text>", 1U);
    rig_go(&r);
    assert(rig_status(&r, "\"capture_step\": \"none\"") && rig_len(&r, 10));

    static const char *const wrong[] = {"", "../x", "a b", "x\\\"y"};
    for (size_t i = 0U; i < sizeof wrong / sizeof wrong[0]; ++i) {
        char req[96];
        snprintf(req, sizeof req, "{\"verb\":\"open_picture\",\"arg\":\"%s\"}", wrong[i]);
        rig_send(&r, req);
        assert(strstr(r.resp, "\"ok\": false") != NULL);
    }
    rig_stop(&r);
}

static void test_offscreen_opened_picture_can_be_read_at_once(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_send(&r, "{\"verb\":\"settings_tab\",\"arg\":\"speech\"}");
    assert(rig_status(&r, "\"accents_known\": 2"));
    rig_file(&r, "cat.json", "not json");
    rig_send(&r, "{\"verb\":\"settings_set\",\"arg\":\"region.then\",\"value\":\"read\"}");
    rig_send(&r, "{\"verb\":\"open_picture\",\"arg\":\"pic-1\"}");
    rig_send(&r, "{\"verb\":\"open_picture\",\"arg\":\"pic-2\"}");
    assert(rig_status(&r, "\"mode\": \"playback\"") && strstr(r.resp, "\"scroll_offered\": false") != NULL);
    rig_wait_log(&r, "ARGV:<region><read><--capture><pic-1><--surface><overlay>", 1U);
    rig_go(&r);
    assert(rig_status(&r, "\"has_audio\": true"));
    /* The first is heard before the second starts. */
    sleep_ms(200);
    assert(rig_count(&r, "<--capture><pic-2>") == 0U);
    rig_send(&r, "{\"verb\":\"stop_playback\"}");
    rig_wait_log(&r, "ARGV:<region><read><--capture><pic-2><--surface><overlay>", 1U);
    assert(rig_count(&r, "<--to-text>") == 0U);
    rig_stop(&r);
}

static void test_offscreen_capture_leaves_the_reading_alone(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "text", "Words.");
    rig_file(&r, "capture", "cap-1");
    char go[96];
    rig_path(&r, "go", go, sizeof go);
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_send(&r, "{\"verb\":\"speak\"}");
    assert(rig_status(&r, "\"has_audio\": true") && rig_status(&r, "\"job_running\": false"));
    rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    int32_t top = rig_int(&r, "margin_top");

    /* However a capture ends without text, the reading, the draft and the card are what they were. */
    static const char *const endings[] = {"cancel", "quiet", "die"};
    for (size_t i = 0U; i < sizeof endings / sizeof endings[0]; ++i) {
        unlink(go);
        rig_file(&r, "mode", endings[i]);
        rig_send(&r, "{\"verb\":\"capture\"}");
        rig_wait_log(&r, "<--to-text>", i + 1U);
        rig_file(&r, "go", "");
        assert(rig_status(&r, "\"capture_step\": \"none\"") && rig_status(&r, "\"mode\": \"playback\""));
        assert(strstr(r.resp, "\"has_audio\": true") != NULL && strstr(r.resp, "\"compose_len\": 12,") != NULL);
        assert((strstr(r.resp, "\"capture_note\": \"\"") == NULL) == (i == 2U));
        rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
        rig_send(&r, "{\"verb\":\"status\"}");
        assert(rig_int(&r, "margin_top") == top);
    }

    /* Escape gives a capture up, and a page without text says so. */
    unlink(go);
    rig_file(&r, "mode", "play");
    rig_send(&r, "{\"verb\":\"capture\"}");
    assert(rig_status(&r, "\"capture_step\": \"selecting\""));
    rig_key(&r, "escape");
    assert(rig_status(&r, "\"capture_step\": \"none\"") && strstr(r.resp, "\"capture_note\": \"\"") != NULL);
    rig_file(&r, "mode", "empty");
    rig_file(&r, "geometry", "0,0 640x560");
    rig_send(&r, "{\"verb\":\"capture\"}");
    rig_file(&r, "go", "");
    rig_wait_log(&r, "COVERED", 1U);
    /* The card is in this picture and has nowhere to go, so it is taken again without it. */
    rig_wait_log(&r, "ACK:retake", 1U);
    assert(rig_status(&r, "\"card_blank\": false") && strstr(r.resp, "\"capture_hidden\": false") != NULL);
    for (int i = 0; i < 250 && access(go, F_OK) == 0; ++i) {
        sleep_ms(20);
    }
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"capture_note\": \"No text found there\""));
    assert(strstr(r.resp, "\"compose_len\": 12,") != NULL && strstr(r.resp, "\"has_audio\": true") != NULL);
    rig_stop(&r);
}

static void test_offscreen_covered_region_keeps_the_card(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "text", "Words.");
    rig_file(&r, "capture", "cap-1");
    rig_file(&r, "excluded", "");
    rig_file(&r, "extra", ",\"warnings\":[\"Read with Tesseract. The other one failed.\"]");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    int32_t left = rig_int(&r, "margin_left");
    int32_t top = rig_int(&r, "margin_top");
    char place[64];
    /* The upper edge of the card crosses it, which leaves room for the button above. */
    snprintf(place, sizeof place, "%d,%d 60x60", left + 40, top - 30);
    rig_file(&r, "geometry", place);
    rig_send(&r, "{\"verb\":\"capture\"}");
    rig_file(&r, "go", "");
    rig_wait_log(&r, "COVERED", 1U);
    for (int i = 0; i < 10; ++i) {
        rig_send(&r, "{\"verb\":\"status\"}");
        assert(rig_int(&r, "margin_left") == left && rig_int(&r, "margin_top") == top);
        assert(strstr(r.resp, "\"card_blank\": false") != NULL && strstr(r.resp, "\"capture_hidden\": false") != NULL);
        sleep_ms(20);
    }
    assert(rig_status(&r, "\"scroll_offered\": true"));
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"capture_note\": \"Read with Tesseract\"") && rig_int(&r, "margin_top") == top);
    assert(strstr(r.resp, "\"compose_len\": 6,") != NULL && rig_count(&r, "ACK:") == 0U);

    /* A scroll that leaves overlays out runs beneath the card, which can finish it. */
    rig_send(&r, "{\"verb\":\"scroll_float\",\"arg\":\"click\"}");
    rig_wait_log(&r, "SCROLL-COVERED", 1U);
    assert(rig_status(&r, "\"capture_step\": \"scrolling\"") && rig_count(&r, "ACK:") == 0U);
    assert(rig_int(&r, "margin_left") == left && rig_int(&r, "margin_top") == top);
    assert(strstr(r.resp, "\"card_blank\": false") != NULL && strstr(r.resp, "\"mode\": \"compose\"") != NULL);
    rig_file(&r, "text", "Words and more.");
    rig_send(&r, "{\"verb\":\"finish_capture\"}");
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"compose_len\": 15,") && rig_int(&r, "margin_top") == top);

    /* One that cannot leave them out asks once more, and the card stands clear of it. */
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"\"}");
    rig_send(&r, "{\"verb\":\"capture\"}");
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"scroll_offered\": true"));
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"capture_step\": \"none\""));
    char excluded[96];
    rig_path(&r, "excluded", excluded, sizeof excluded);
    unlink(excluded);
    rig_send(&r, "{\"verb\":\"scroll_float\",\"arg\":\"click\"}");
    rig_wait_log(&r, "ACK:ok", 1U);
    assert(rig_count(&r, "SCROLL-COVERED") == 2U && rig_status(&r, "\"capture_step\": \"scrolling\""));
    fari_area card = {rig_int(&r, "margin_left"), rig_int(&r, "margin_top"), rig_int(&r, "width"),
                      rig_int(&r, "height")};
    assert(areas_apart(card, (fari_area){left + 40, top - 30, 60, 60}));
    rig_send(&r, "{\"verb\":\"finish_capture\"}");
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"capture_step\": \"none\""));
    rig_stop(&r);
}

static void test_offscreen_text_reader_row(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "reader.json",
             "{\"ok\":true,\"result\":{\"rotulus\":true,\"settings\":true,\"reader\":\"ppocr/small\","
             "\"label\":\"PP-OCR small\",\"state\":\"ready\",\"suggested\":null}}");
    rig_send(&r, "{\"verb\":\"open\"}");
    assert(rig_count(&r, "<region><reader>") == 0U);
    rig_send(&r, "{\"verb\":\"settings\",\"arg\":\"output\"}");
    assert(rig_status(&r, "\"text_reader\": \"PP-OCR small\"") && strstr(r.resp, "\"settings_tab\": \"output\"") != NULL);
    assert(rig_count(&r, "ARGV:<region><reader><--json>") == 1U);
    rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    const fari_skin *sk = fari_skin_get(FARI_SKIN_LIQUID);
    fari_settings_header_layout H =
        fari_layout_settings_header(sk, 1.0f, (float)rig_int(&r, "width"), (float)rig_int(&r, "height"),
                                    FARI_SETTINGS_TAB_OUTPUT, true, false);
    rig_click(&r, fari_layout_capture_choice(sk, 1.0f, H.body, NULL).reader_btn);
    rig_wait_log(&r, "ROTULUS:settings", 1U);
    /* Opening Settings asks anew, and an older rotulus has nothing to open. */
    rig_file(&r, "reader.json",
             "{\"ok\":true,\"result\":{\"rotulus\":true,\"settings\":false,\"reader\":\"tesseract\","
             "\"label\":\"Tesseract\",\"state\":\"ready\",\"suggested\":null}}");
    rig_send(&r, "{\"verb\":\"back\"}");
    rig_send(&r, "{\"verb\":\"settings\",\"arg\":\"output\"}");
    assert(rig_status(&r, "\"text_reader\": \"Tesseract\"") && strstr(r.resp, "\"text_reader_button\": false") != NULL);
    rig_click(&r, fari_layout_capture_choice(sk, 1.0f, H.body, NULL).reader_btn);
    sleep_ms(100);
    assert(rig_count(&r, "ROTULUS:") == 1U);
    rig_stop(&r);
}

static void test_offscreen_region_picture(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    char cmd[256];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s/fari/library/readings/read-1/attachments'", r.dir);
    assert(system(cmd) == 0);
    rig_file(&r, "geometry", "20,20 60x40");
    rig_file(&r, "fari/library/readings/read-1/attachments/capture.jxl", "x");
    rig_file(&r, "fari/library/readings/read-1/attachments/capture.json",
             "{\"strips\":[{\"path\":\"strips/1.png\"}],\"path\":\"capture.jxl\"}");
    rig_file(&r, "mode", "plain");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_read_region(&r, "{\"verb\":\"capture\",\"arg\":\"other\"}");
    rig_file(&r, "go", "");
    assert(rig_status(&r, "\"has_audio\": true"));
    rig_send(&r, "{\"verb\":\"expand\"}");
    assert(rig_status(&r, "\"picture\": true"));
    rig_send(&r, "{\"verb\":\"dump\",\"arg\":\"/dev/null\"}");
    rig_send(&r, "{\"verb\":\"status\"}");
    fari_nowplaying_layout np = fari_layout_nowplaying_offer(fari_skin_get(FARI_SKIN_LIQUID), 1.0f,
                                                             (float)rig_int(&r, "width"), (float)rig_int(&r, "height"),
                                                             true, NULL, true);
    fari_nowplaying_add_picture(&np, 1.0f);
    rig_click(&r, np.btn_picture);
    rig_wait_log(&r, "/attachments/capture.jxl", 1U);
    assert(rig_count(&r, "OPEN:") == 1U);
    rig_stop(&r);
}

static void test_capture_offers_keep_controls_in_place(void) {
    for (int i = 0; i < (int)FARI_SKIN_COUNT; ++i) {
        const fari_skin *sk = fari_skin_get((fari_skin_id)i);
        fari_compose_layout was = fari_layout_compose(sk, 1.0f, 460.0f, 260.0f, true);
        fari_compose_layout L = was;
        fari_compose_add_capture(sk, 1.0f, true, true, &L);
        assert(memcmp(&was.btn_text_steer, &L.btn_text_steer, sizeof L.btn_text_steer) == 0);
        assert(memcmp(&was.btn_text_clear, &L.btn_text_clear, sizeof L.btn_text_clear) == 0);
        assert(memcmp(&was.btn_region, &L.btn_region, sizeof L.btn_region) == 0);
        assert(L.btn_text_scroll.w > 0.0f && L.btn_text_scroll.x >= L.text_action_pill.x);
        assert(L.btn_text_scroll.x + L.btn_text_scroll.w <= L.btn_text_picture.x);
        assert(L.btn_text_picture.x + L.btn_text_picture.w <= L.btn_text_steer.x);
        assert(L.text_action_hint.x + L.text_action_hint.w <= L.text_action_pill.x && L.text_action_hint.w > 40.0f);
        fari_compose_layout one = was;
        fari_compose_add_capture(sk, 1.0f, false, true, &one);
        assert(one.btn_text_scroll.w <= 0.0f &&
               memcmp(&one.btn_text_picture, &L.btn_text_picture, sizeof L.btn_text_picture) == 0);

        fari_nowplaying_layout np = fari_layout_nowplaying_offer(sk, 1.0f, 470.0f, 300.0f, true, NULL, false);
        fari_rect forget = np.btn_forget;
        fari_nowplaying_add_picture(&np, 1.0f);
        assert(np.btn_forget.x == forget.x && np.btn_picture.x + np.btn_picture.w < forget.x);
        assert(np.btn_speed.x + np.btn_speed.w < np.btn_picture.x);
        assert(np.progress.x + np.progress.w < np.time_label.x && np.time_label.x + np.time_label.w < np.btn_speed.x);
        fari_hit_ctx c = {.mode = FARI_MODE_COMPOSE, .skin = sk, .scale = 1.0f, .width = 460.0f, .height = 260.0f,
                          .has_audio = true, .scroll_offered = true, .picture_shown = true};
        assert(fari_hit_test(&c, L.btn_text_picture.x + 4.0f, L.btn_text_picture.y + 4.0f).kind == FARI_HIT_BTN_PICTURE);
        assert(fari_hit_test(&c, L.btn_text_scroll.x + 4.0f, L.btn_text_scroll.y + 4.0f).kind == FARI_HIT_BTN_SCROLL);
        c.scroll_offered = false;
        assert(fari_hit_test(&c, L.btn_text_scroll.x + 4.0f, L.btn_text_scroll.y + 4.0f).kind != FARI_HIT_BTN_SCROLL);
    }
}

/* Takes TEXT into the box BOX holds, which is replaced by the result. */
static size_t take_text(fari_capture_box *cb, char *box, size_t cap, const char *id, const char *text,
                        const char *continues, bool replace) {
    fari_box_text now = {0};
    assert(fari_capture_box_take(cb, box, strlen(box), id, "/p", text, strlen(text), continues, replace, &now));
    assert(now.len < cap && strlen(now.text) == now.len);
    memcpy(box, now.text, now.len + 1U);
    free(now.text);
    return now.caret;
}

static void test_capture_box_places_text(void) {
    fari_capture_box cb = {0};
    char box[512] = " \n";
    assert(take_text(&cb, box, sizeof box, "a", "\n One two three four five. \r\n", NULL, true) == 24U);
    assert(strcmp(box, "One two three four five.") == 0);
    (void)take_text(&cb, box, sizeof box, "b", "Six seven eight nine ten.", NULL, true);
    assert(strcmp(box, "Six seven eight nine ten.") == 0);

    /* A draft before or after the capture is never lost, and the caret stands behind the new words. */
    snprintf(box, sizeof box, "My note.\n\nSix seven eight nine ten.\n\nMore of mine.");
    size_t caret = take_text(&cb, box, sizeof box, "c", "Six seven eight nine ten.\n\nAnd the rest.", "b", true);
    assert(strcmp(box, "My note.\n\nSix seven eight nine ten.\n\nAnd the rest.\n\nMore of mine.") == 0);
    assert(strcmp(box + caret, "\n\nMore of mine.") == 0);
    (void)take_text(&cb, box, sizeof box, "d", "New.", NULL, true);
    assert(strstr(box, "My note.") == box && strcmp(box + strlen(box) - 21U, "\n\nMore of mine.\n\nNew.") == 0);

    /* The scroll of an edited capture is added, and heard text makes room. */
    snprintf(box, sizeof box, "Six seven, eight nine ten.");
    (void)take_text(&cb, box, sizeof box, "e", "Whole page.", "b", true);
    assert(strcmp(box, "Six seven, eight nine ten.\n\nWhole page.") == 0);
    fari_capture_box_heard(&cb, box, strlen(box));
    (void)take_text(&cb, box, sizeof box, "f", "Fresh.", NULL, true);
    assert(strcmp(box, "Fresh.") == 0);

    fari_box_text none = {0};
    assert(!fari_capture_box_take(&cb, box, strlen(box), "g", "", " \n", 2U, NULL, true, &none) && none.text == NULL);
    for (int i = 0; i < 2 * (int)FARI_BOX_CAPTURES; ++i) {
        char id[16];
        snprintf(id, sizeof id, "n%d", i);
        (void)take_text(&cb, box, sizeof box, id, "Again and again.", NULL, true);
    }
    assert(cb.count == (size_t)FARI_BOX_CAPTURES);
    fari_capture_box_clear(&cb);
}

static void test_capture_box_knows_what_it_holds(void) {
    static const char shorter[] = "The harbour was quiet before the light came.";
    static const char longer[] = "The harbour was quiet before the light came. Later the market opened along the quay.";
    fari_capture_box cb = {0};
    const fari_box_capture *held[FARI_BOX_CAPTURES];
    char box[512] = "";
    (void)take_text(&cb, box, sizeof box, "short", shorter, NULL, true);
    (void)take_text(&cb, box, sizeof box, "page", longer, "short", true);
    assert(fari_capture_box_held(&cb, box, strlen(box), held) == 1U && strcmp(held[0]->id, "page") == 0);
    /* Undoing the scroll leaves the short capture. */
    assert(fari_capture_box_held(&cb, shorter, strlen(shorter), held) == 1U && strcmp(held[0]->id, "short") == 0);
    static const char edited[] = "Well! Later the market opened along the old quay.";
    assert(fari_capture_box_held(&cb, edited, strlen(edited), held) == 1U && strcmp(held[0]->id, "page") == 0);
    assert(fari_capture_box_held(&cb, "", 0U, held) == 0U);
    static const char pasted[] = "Nothing in here was ever on the screen.";
    assert(fari_capture_box_held(&cb, pasted, strlen(pasted), held) == 0U);
    /* A capture of a word or two counts as well. */
    (void)take_text(&cb, box, sizeof box, "tiny", "Two words", NULL, true);
    assert(fari_capture_box_held(&cb, "Two words, more", 9U, held) == 1U && strcmp(held[0]->id, "tiny") == 0);
    fari_capture_box_clear(&cb);
}

static void test_capture_box_collects_captures(void) {
    static const char one[] = "The harbour was quiet before the light came.";
    static const char two[] = "Snow lay on every roof of the small town.";
    static const char page[] = "The harbour was quiet before the light came. Later the market opened along the quay.";
    fari_capture_box cb = {0};
    const fari_box_capture *held[FARI_BOX_CAPTURES];
    fari_box_text now = {0};
    char box[4096] = "";
    char want[512];
    (void)take_text(&cb, box, sizeof box, "one", one, NULL, false);
    assert(fari_capture_box_take(&cb, box, strlen(box), "two", "", two, strlen(two), NULL, false, &now) && now.below);
    snprintf(want, sizeof want, "%s\n\n%s", one, two);
    assert(strcmp(now.text, want) == 0 && now.caret == strlen(want));
    snprintf(box, sizeof box, "%s", now.text);
    free(now.text);
    assert(fari_capture_box_held(&cb, box, strlen(box), held) == 2U);
    assert(strcmp(held[0]->id, "one") == 0 && strcmp(held[1]->id, "two") == 0);

    /* The scroll of a region takes only the place of the short text of that region, wherever it stands. */
    assert(fari_capture_box_take(&cb, box, strlen(box), "page", "", page, strlen(page), "one", false, &now));
    snprintf(want, sizeof want, "%s\n\n%s", page, two);
    assert(strcmp(now.text, want) == 0 && now.caret == strlen(page) && !now.below);
    snprintf(box, sizeof box, "%s", now.text);
    free(now.text);
    assert(fari_capture_box_held(&cb, box, strlen(box), held) == 2U);
    assert(strcmp(held[0]->id, "two") == 0 && strcmp(held[1]->id, "page") == 0);

    /* A text captured again after an undo counts once, and twice where it stands twice. */
    (void)take_text(&cb, box, sizeof box, "again", two, NULL, false);
    assert(fari_capture_box_held(&cb, box, strlen(box), held) == 3U && strcmp(held[2]->id, "again") == 0);
    assert(fari_capture_box_held(&cb, two, strlen(two), held) == 1U && strcmp(held[0]->id, "again") == 0);

    /* Everything in a box that was read is done with, also for the scroll of a part of it. */
    fari_capture_box_heard(&cb, box, strlen(box));
    (void)take_text(&cb, box, sizeof box, "more", one, "two", false);
    assert(strcmp(box, one) == 0);
    /* The same words captured once more belong to the new capture. */
    fari_capture_box_heard(&cb, box, strlen(box));
    (void)take_text(&cb, box, sizeof box, "same", one, NULL, false);
    assert(strcmp(box, one) == 0 && fari_capture_box_held(&cb, box, strlen(box), held) == 1U);
    assert(strcmp(held[0]->id, "same") == 0);
    /* An edit after the reading makes it a draft again. */
    fari_capture_box_heard(&cb, box, strlen(box));
    snprintf(box, sizeof box, "%s And mine.", one);
    (void)take_text(&cb, box, sizeof box, "last", two, NULL, false);
    snprintf(want, sizeof want, "%s And mine.\n\n%s", one, two);
    assert(strcmp(box, want) == 0);
    fari_capture_box_clear(&cb);

    /* When there are too many, one whose words are gone is forgotten first. */
    box[0] = '\0';
    (void)take_text(&cb, box, sizeof box, "kept", one, NULL, false);
    (void)take_text(&cb, box, sizeof box, "gone", two, NULL, false);
    snprintf(box, sizeof box, "%s", one);
    for (int i = 0; i < (int)FARI_BOX_CAPTURES - 1; ++i) {
        char id[16];
        char text[80];
        snprintf(id, sizeof id, "n%d", i);
        snprintf(text, sizeof text, "Page%d word%d line%d end%d.", i, i, i, i);
        (void)take_text(&cb, box, sizeof box, id, text, NULL, false);
    }
    assert(fari_capture_box_held(&cb, box, strlen(box), held) == (size_t)FARI_BOX_CAPTURES);
    assert(strcmp(held[0]->id, "kept") == 0 && strcmp(held[1]->id, "n0") == 0);
    fari_capture_box_clear(&cb);
}

/* Clicks the middle of a control in the scrolled Speech settings, found in the layout for CAT and VIEW. */
static void rig_click_speech(one_reading_rig *r, const fari_route_catalog *cat, fari_speech_view view,
                             size_t rect_offset) {
    char req[256];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s/settled.png\"}", r->dir);
    rig_send(r, req);
    rig_send(r, "{\"verb\":\"status\"}");
    double w = 0.0;
    double h = 0.0;
    assert(extract_json_num_field(r->resp, "width", &w) && extract_json_num_field(r->resp, "height", &h));
    const fari_skin *sk = fari_skin_get(FARI_SKIN_LIQUID);
    fari_rect body =
        fari_layout_settings_header(sk, 1.0f, (float)w, (float)h, FARI_SETTINGS_TAB_SPEECH, true, false).body;
    fari_settings_speech_layout S = fari_layout_settings_speech_view(sk, 1.0f, body, cat, view);
    fari_rect t;
    memcpy(&t, (const char *)&S.voices + rect_offset, sizeof t);
    assert(t.h > 0.0f);
    float cy = t.y + t.h * 0.5f;
    float scroll = fminf(fmaxf(0.0f, S.content_h - body.h), fmaxf(0.0f, cy - body.y - body.h * 0.5f));
    snprintf(req, sizeof req, "{\"verb\":\"settings_scroll\",\"arg\":\"%.1f\"}", (double)scroll);
    rig_send(r, req);
    snprintf(req, sizeof req, "{\"verb\":\"click\",\"arg\":\"%.1f,%.1f\"}", (double)(t.x + t.w * 0.5f),
             (double)(cy - scroll));
    rig_send(r, req);
}

#define VOICES_AT(field) offsetof(fari_settings_voices_layout, field)

static void test_offscreen_voice_preferences_write_settings(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_send(&r, "{\"verb\":\"settings_tab\",\"arg\":\"speech\"}");
    assert(rig_status(&r, "\"accents_known\": 2"));
    static fari_route_catalog cat;
    assert(fari_catalog_parse_json(VOICE_PREFS_SNAPSHOT, &cat));
    fari_voice_prefs *vp = &cat.voice_prefs;
    fari_speech_view view = {0};

    /* The stand-in never reports what was written, so what it says after a write must not be taken up. */
    rig_file(&r, "cat.json", "not json");

    /* Matching lets go of the family's own voice, since that one would always win. */
    rig_click_speech(&r, &cat, view, VOICES_AT(choice_segs) + sizeof(fari_rect));
    assert(wait_log_contains(r.log, "<settings><unset><speech.voices.kokoro>"));
    assert(wait_log_contains(r.log, "<settings><unset><speech.voices.local:kokoro>"));
    assert(wait_log_contains(r.log, "<settings><set><speech.voice_variety><random>"));
    fari_voice_pref_put(vp->voices, &vp->voice_count, "kokoro", NULL);
    fari_voice_pref_put(vp->voices, &vp->voice_count, "local:kokoro", NULL);
    snprintf(vp->variety.value, sizeof vp->variety.value, "random");
    rig_click_speech(&r, &cat, view, VOICES_AT(accent_inc));
    assert(wait_log_contains(r.log, "<settings><set><speech.accent><irish>"));
    rig_click_speech(&r, &cat, view, VOICES_AT(gender_inc));
    assert(wait_log_contains(r.log, "<settings><set><speech.voice_gender><male>"));

    /* A voice never wanted again is listed and can come back. */
    rig_click_speech(&r, &cat, view, VOICES_AT(avoided_row));
    view.avoided = true;
    rig_click_speech(&r, &cat, view, VOICES_AT(allow_btns));
    assert(wait_log_contains(r.log, "ARGV:<voices><allow><am_adam><--route><local:kokoro>"));
    view.avoided = false;
    fari_voice_avoid_put(vp, "kokoro", "am_adam", false);

    /* Overrides per model stay behind one row. */
    rig_click_speech(&r, &cat, view, VOICES_AT(per_model_row));
    view.per_model = true;
    rig_click_speech(&r, &cat, view, VOICES_AT(fam_accent_dec));
    assert(wait_log_contains(r.log, "<settings><set><speech.accents.kokoro><"));
    rig_click_speech(&r, &cat, view, VOICES_AT(per_model_row));
    view.per_model = false;

    /* Surprise asks for anyone, and Same voice brings back the voice Matching let go of. */
    rig_click_speech(&r, &cat, view, VOICES_AT(choice_segs) + 2U * sizeof(fari_rect));
    assert(wait_log_contains(r.log, "<settings><set><speech.voice_variety><any>"));
    snprintf(vp->variety.value, sizeof vp->variety.value, "any");
    rig_click_speech(&r, &cat, view, VOICES_AT(choice_segs));
    assert(wait_log_contains(r.log, "<settings><set><speech.voices.kokoro><bf_emma>"));
    assert(wait_log_contains(r.log, "<settings><set><speech.voice_variety><off>"));
    fari_catalog_deinit(&cat);

    rig_send(&r, "{\"verb\":\"settings_cast_speaker\",\"arg\":\"" FARI_DEFAULT_VOICE_SPEAKER "\"}");
    assert(strstr(r.resp, "\"settings_sub\": \"voice\"") != NULL);
    rig_send(&r, "{\"verb\":\"settings_cast_pick\",\"arg\":\"af_heart\"}");
    assert(wait_log_contains(r.log, "ARGV:<settings><set><speech.voices.kokoro><af_heart>\n"));
    rig_stop(&r);
}

static void rig_speak(one_reading_rig *r) {
    size_t before = rig_count(r, "ARGV:<speak>");
    rig_send(r, "{\"verb\":\"speak\"}");
    for (int i = 0; i < 250 && rig_count(r, "ARGV:<speak>") == before; ++i) {
        sleep_ms(20);
    }
    assert(rig_count(r, "ARGV:<speak>") == before + 1U);
}

static void test_offscreen_voice_of_one_reading(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "mode", "plain");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_key(&r, "ctrl+i");
    assert(rig_status(&r, "\"accents_known\": 2"));

    /* Down from the instruction enters the choice, arrows work it, and Escape closes it alone. */
    rig_key(&r, "down");
    assert(rig_status(&r, "\"voice_choice_open\": true"));
    rig_key(&r, "right");
    assert(rig_status(&r, "\"reading_gender\": \"female\""));
    rig_key(&r, "down");
    rig_key(&r, "right");
    assert(rig_status(&r, "\"reading_accent\": \"natural\""));
    rig_key(&r, "escape");
    assert(rig_status(&r, "\"voice_choice_open\": false") && strstr(r.resp, "\"steer_open\": true") != NULL);

    /* A gender needs a draw to act on, because the usual voice here is a fixed one. */
    rig_speak(&r);
    assert(rig_count(&r, "<--accent><natural><--voice-gender><female><--voice-variety><random>") == 1U);
    assert(rig_status(&r, "\"reading_gender\": \"\""));

    /* A surprise is for anyone, so it carries neither accent nor gender. */
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_send(&r, "{\"verb\":\"steer\",\"arg\":\"open\"}");
    rig_send(&r, "{\"verb\":\"reading_accent\",\"arg\":\"british\"}");
    rig_send(&r, "{\"verb\":\"reading_voice\",\"arg\":\"surprise\"}");
    rig_speak(&r);
    assert(rig_count(&r, "<--voice-variety><any>") == 1U && rig_count(&r, "<--accent>") == 1U);
    assert(rig_count(&r, "<--voice-gender>") == 1U);

    /* The next one is ordinary again, and none of it was saved. */
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_speak(&r);
    assert(rig_count(&r, "<--voice-variety>") == 2U && rig_count(&r, "<settings><set>") == 0U);
    rig_stop(&r);
}

static void test_offscreen_drawn_voice_is_kept_or_refused(void) {
    const char *bin = getenv("FARI_UI_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    one_reading_rig r = {0};
    rig_start(&r, bin);
    rig_file(&r, "mode", "drawn");
    rig_send(&r, "{\"verb\":\"open\"}");
    rig_send(&r, "{\"verb\":\"set_text\",\"text\":\"Hello there.\"}");
    rig_speak(&r);
    assert(rig_status(&r, "\"cast_count\": 3") && rig_status(&r, "\"has_audio\": true"));
    rig_send(&r, "{\"verb\":\"expand\"}");
    char req[160];
    snprintf(req, sizeof req, "{\"verb\":\"dump\",\"arg\":\"%s/settled.png\"}", r.dir);
    rig_send(&r, req);
    size_t speaks = rig_count(&r, "ARGV:<speak>");
    /* The stand-in never reports what was written, so what it says after a write must not be taken up. */
    rig_file(&r, "cat.json", "not json");

    /* Not again answers at once, and undo takes it back. */
    rig_key(&r, "x");
    assert(strstr(r.resp, "\"ok\": false") == NULL);
    assert(rig_status(&r, "\"voice_heard\": \"avoided\""));
    /* It is also the saved voice, which refusing does not change, so it is never claimed to be gone. */
    assert(strstr(r.resp, "\"voice_saved\": true") != NULL);
    assert(wait_log_contains(r.log, "ARGV:<voices><avoid><bf_emma><--route><local:kokoro><--json>"));
    rig_key(&r, "u");
    assert(rig_status(&r, "\"voice_heard\": \"open\""));
    assert(wait_log_contains(r.log, "ARGV:<voices><allow><bf_emma>"));

    /* Each speaker has an own decision, reached with Tab. */
    rig_key(&r, "tab");
    assert(rig_status(&r, "\"cast_focus\": 1"));
    rig_key(&r, "k");
    assert(rig_status(&r, "\"voice_heard\": \"kept\""));
    assert(wait_log_contains(r.log, "ARGV:<voices><keep><bm_lewis>"));
    assert(strstr(r.resp, "\"voice_saved\": true") != NULL);
    /* Undoing a keep restores the voices the family and the exact route had. */
    rig_key(&r, "u");
    assert(wait_log_contains(r.log, "<settings><set><speech.voices.local:kokoro><bf_emma>"));
    assert(wait_log_contains(r.log, "<settings><set><speech.voices.kokoro><bf_emma>"));

    /* A write that fails is not left looking done. */
    rig_file(&r, "refuse", "");
    rig_key(&r, "x");
    assert(rig_status(&r, "\"voice_heard\": \"failed\""));

    /* None of it touched the reading. */
    assert(strstr(r.resp, "\"has_audio\": true") != NULL && rig_count(&r, "ARGV:<speak>") == speaks);
    rig_stop(&r);
}

int main(void) {
    atexit(cleanup_tracked_child);
    signal(SIGABRT, on_test_fatal_signal);
    signal(SIGTERM, on_test_fatal_signal);
    signal(SIGINT, on_test_fatal_signal);
    setenv("FARI_DAEMON_ENABLED", "0", 1);
    test_pcm_stream_growable_peaks_cap_seek_and_cancel_wakeup();
    test_viewport_clamping_and_taste_bounds();
    test_hit_testing_and_cursor_routing();
    test_compose_text_quick_actions();
    test_prep_picker_catalog_rows_and_hits();
    test_truncation_sweep_all_skins();
    test_highlight_envelope_alignment();
    test_sentence_stepper_and_scroll_snapping();
    test_glass_light_band();
    test_liquid_light_in_its_glass();
    test_forget_queue_and_undo();
    test_reading_accents_facts_and_instruction_text();
    test_text_reader_line();
    test_instruction_line_and_reading_facts_layout();
    test_voice_preferences_layout_and_hits();
    test_offscreen_instruction_belongs_to_one_reading();
    test_offscreen_region_keeps_instruction_until_captured();
    test_offscreen_region_goes_on_to_scroll();
    test_offscreen_scroll_button_leaves();
    test_offscreen_capture_goes_to_the_box();
    test_offscreen_next_capture_can_replace();
    test_offscreen_added_capture_leaves_the_first_in_sight();
    test_offscreen_opened_picture_reads_like_a_capture();
    test_offscreen_opened_picture_can_be_read_at_once();
    test_offscreen_capture_leaves_the_reading_alone();
    test_offscreen_covered_region_keeps_the_card();
    test_offscreen_text_reader_row();
    test_offscreen_region_picture();
    test_offscreen_voice_preferences_write_settings();
    test_offscreen_voice_of_one_reading();
    test_offscreen_drawn_voice_is_kept_or_refused();
    test_cross_monitor_drag_transfer();
    test_mode_state_catalog_and_persistence();
    test_status_parser_and_job_layout_hits();
    test_capture_region_dodge();
    test_scroll_button_place();
    test_scroll_offer_on_cards();
    test_capture_offers_keep_controls_in_place();
    test_capture_box_places_text();
    test_capture_box_collects_captures();
    test_capture_box_knows_what_it_holds();
    test_offscreen_capture_ux_lifecycle();
    test_live_libmpv_fari_ui_ipc_roundtrip();
    test_live_fast_scroll_seek_burst_highlight();
    test_live_sentence_step_burst_and_fallback();
    test_live_sentence_step_crosses_unvisited_chunks();
    test_live_compose_mode_lazy_mpv_and_ipc_morph();
    test_live_supervised_job_failure_and_back_restore();
    test_cost_refusal_layout_bypass_and_compose_estimate();
    test_live_cost_refusal_settings_back_and_bypass();
    test_catalog_cache_load_without_python();
    test_resident_wake_and_stale_socket_recovery();
    test_resident_hidden_startup_does_not_wake_existing();
    test_resident_socket_guard_overlong_and_dead_lock();
    test_liquid_glass_follows_skin_and_scale();
    test_liquid_rim_bends_the_light_inside();
    test_widgets_render_and_settle();
    test_replay_glyph_choice_and_render();
    test_live_replay_at_eof_toggle_and_resume();
    test_offscreen_one_shot_driven_and_no_wayland();
    test_widened_chip_gap_hit_testing();
    test_live_picker_bounds_catalog_shrink_and_reset();
    test_prep_choice_invokes_settings_cli_and_ignores_ui_state();
    test_ipc_open_prep_override_survives_refresh_and_does_not_persist();
    test_run_notice_format_replace_clear_and_expiry();
    test_offscreen_run_notices_and_clear_on_new_run();
    test_settings_snapshot_prep_entries_providers_and_cost_step();
    test_settings_prep_inline_error_banner();
    test_settings_view_layouts_and_hit_testing();
    test_settings_privacy_keys_parsing_and_layout();
    test_settings_storage_helpers_layout_and_state_machine();
    test_recent_readings_parsing_formatting_layout_and_persistence();
    test_offscreen_recent_readings_fetch_toggle_and_activation();
    test_offscreen_speech_sound_effects_row_and_ipc();
    test_offscreen_speech_rendering_steppers_and_ipc();
    test_settings_expression_cast_and_voice_picker();
    test_zdr_blocked_and_ui_anim_step();
    test_top_anchored_geometry_and_recent_morph_layout();
    test_offscreen_cast_ipc_and_cli_argv();
    test_voice_list_reaches_filters_and_keeps_geometry();
    test_cli_args_grow_and_never_truncate();
    test_offscreen_voice_list_preview_and_reload();
    test_offscreen_route_list_surface_follows_reload();
    test_offscreen_settings_ipc_writes_resets_and_provider_pins();
    puts("test_gui: OK");
    return 0;
}
