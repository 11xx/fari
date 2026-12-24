#include "skin.h"

#include <math.h>
#include <string.h>

/* 0xRRGGBB with an alpha in [0, 1]; O() is opaque. */
#define A(hex, a) ((((uint32_t)(hex)) << 8U) | (uint32_t)((a) * 255.0 + 0.5))
#define O(hex) ((((uint32_t)(hex)) << 8U) | 0xFFU)
#define NONE 0x00000000U
#define F(r, w, s) {.role = (r), .weight = (w), .size = (s)}

static const fari_skin SKINS[FARI_SKIN_COUNT] = {
    [FARI_SKIN_STUDIO] = {
        .id = "studio",
        .name = "Studio",
        .short_name = "Studio",
        .speak_label = "Speak",
        .title = "fari",
        .metrics = {
            .card_radius = 12.0f, .pad_x = 14.0f, .pad_top = 14.0f, .pad_bottom = 14.0f,
            .header_h = 24.0f, .header_gap = 10.0f, .hbtn_pad_x = 9.0f, .hbtn_radius = 6.0f,
            .field_radius = 8.0f, .field_pad_x = 12.0f, .field_pad_y = 11.0f, .field_gap = 10.0f,
            .chip_h = 31.0f, .chip_radius = 8.0f, .chip_pad_x = 11.0f, .row_gap = 10.0f,
            .btn_h = 38.0f, .btn_radius = 8.0f,
            .menu_radius = 12.0f, .menu_pad = 8.0f, .menu_gap = 8.0f,
            .search_h = 33.0f, .search_radius = 7.0f, .search_gap = 6.0f,
            .group_h = 26.0f, .group_gap = 0.0f, .row_h = 47.0f, .row_radius = 7.0f, .row_pad_x = 10.0f, .row_lead = 0.0f,
            .tag_radius = 4.0f, .tag_pad_x = 7.0f, .tag_h = 19.0f,
            .pill_w = 470.0f, .pill_h = 66.0f, .pill_radius = 12.0f, .pill_pad_x = 14.0f, .pill_pad_y = 12.0f,
            .pbtn_h = 30.0f, .border_w = 1.0f, .shadow_y = 4.0f, .shadow_blur = 12.0f,
            .header = FARI_HEADER_WORDMARK, .field = FARI_FIELD_BOX, .select = FARI_SELECT_TALLY,
            .tag = FARI_TAG_OUTLINE, .toggle = FARI_SWITCH_PILL, .player = FARI_PLAYER_STUDIO,
            .kbd_hints = true,
        },
        .type = {
            .wordmark = F(FARI_FONT_DISPLAY, 800, 15.0f), .hbtn = F(FARI_FONT_COND, 500, 12.0f),
            .editor = F(FARI_FONT_UI, 400, 14.0f), .chip_name = F(FARI_FONT_COND, 600, 13.0f),
            .chip_sub = F(FARI_FONT_COND, 400, 12.0f), .button = F(FARI_FONT_COND, 600, 13.0f),
            .button_pri = F(FARI_FONT_UI, 700, 13.0f), .kbd = F(FARI_FONT_UI, 400, 11.0f),
            .search = F(FARI_FONT_UI, 400, 13.0f), .group = F(FARI_FONT_COND, 700, 12.0f),
            .group_note = F(FARI_FONT_UI, 400, 11.0f), .row_name = F(FARI_FONT_UI, 600, 14.0f),
            .row_sub = F(FARI_FONT_COND, 400, 12.0f), .row_time = F(FARI_FONT_COND, 500, 12.0f),
            .tag = F(FARI_FONT_COND, 600, 11.0f), .pill_label = F(FARI_FONT_UI, 500, 13.0f),
            .pill_time = F(FARI_FONT_UI, 600, 13.0f), .pill_small = F(FARI_FONT_COND, 600, 12.0f),
            .pill_reading = F(FARI_FONT_UI, 400, 13.0f), .title = F(FARI_FONT_DISPLAY, 800, 15.0f),
            .label = F(FARI_FONT_COND, 500, 12.0f),
        },
        .dark = {
            .card_top = O(0x232527), .card_bottom = O(0x232527), .card_border = O(0x393c40),
            .card_hi = A(0xFFFFFF, 0.05), .card_lo = NONE, .shadow = A(0x000000, 0.45), .rim = NONE,
            .text = O(0xECE8E0), .text2 = O(0x9A968D), .text3 = O(0x7f7b73),
            .wordmark = O(0xECE8E0), .wordmark2 = O(0x7f7b73),
            .hbtn_fill = NONE, .hbtn_border = O(0x3d4044), .hbtn_text = O(0xA6A299),
            .field_fill = O(0x1A1B1D), .field_border = O(0x34373a), .field_text = O(0xD9D4CA),
            .placeholder = O(0x7f7b73), .caret = O(0xF2B53B), .selection = A(0xF2B53B, 0.30),
            .chip_fill = O(0x2B2E31), .chip_border = O(0x3d4044), .chip_open_border = O(0xF2B53B),
            .chip_open_ring = O(0xF2B53B), .chip_open_fill = O(0x2B2E31), .chip_name = O(0xECE8E0),
            .chip_sub = O(0x9A968D), .chevron = O(0xF2B53B),
            .sw_track = O(0x45484c), .sw_knob = O(0x8c8880), .sw_on = O(0xF2B53B),
            .btn_fill = O(0x2B2E31), .btn_border = O(0x3d4044), .btn_text = O(0xD9D4CA), .btn_hi = NONE,
            .pri_top = O(0xE9442F), .pri_bottom = O(0xE9442F), .pri_border = O(0xff6b55), .pri_text = O(0xFFFFFF),
            .pri_glow = NONE,
            .menu_fill = O(0x232527), .search_fill = O(0x1A1B1D), .search_border = O(0x34373a),
            .search_text = O(0x8d897f), .divider = O(0x34373a),
            .group = O(0xF2B53B), .group_note = O(0x7f7b73),
            .sel_top = O(0x36332c), .sel_bottom = O(0x2e2c27), .sel_border = A(0xF2B53B, 0.55),
            .sel_glow = A(0xF2B53B, 0.30), .sel_mark = O(0xF2B53B), .hover = O(0x2B2E31),
            .row_name = O(0xF1EDE5), .row_sub = O(0x97938a), .row_time = O(0xBDB8AE),
            .tag_fill = NONE, .tag_border = O(0x4a4d51), .tag_text = O(0xBDB8AE),
            .free_fill = NONE, .free_border = O(0x4f8a5c), .free_text = O(0x8fd49c),
            .tier_fill = NONE, .tier_border = O(0x6c7f45), .tier_text = O(0xc4d78b),
            .paid_fill = NONE, .paid_border = O(0x6d5d41), .paid_text = O(0xc9b38a),
            .accent = O(0xF2B53B), .on_accent = O(0x1E1C18),
            .meter_off = O(0x34373a), .meter_on_top = O(0x7be08f), .meter_on_bottom = O(0x4fb866),
            .meter_hot = O(0x3d3430), .track = O(0x34373a), .wave_off = O(0x34373a), .wave_on = O(0x7be08f),
            .mark = A(0xF2B53B, 0.30), .mark_text = O(0xFFFFFF), .done_text = O(0x7f7b73),
            .tally = O(0xE9442F), .tally_text = O(0xFFFFFF), .tally_glow = A(0xE9442F, 0.60),
            .error = O(0xF07178), .warning = O(0xF5B971), .art_top = O(0xE9442F), .art_bottom = O(0xb53322),
            .storage_lib = O(0x7FB4FF), .storage_audio = O(0xC2A3FF), .storage_prep = O(0xF2B53B),
        },
        .light = {
            .card_top = O(0xEEEFF1), .card_bottom = O(0xEEEFF1), .card_border = O(0xC9CDD2),
            .card_hi = O(0xFFFFFF), .card_lo = NONE, .shadow = A(0x1E2328, 0.22), .rim = NONE,
            .text = O(0x1E2023), .text2 = O(0x6B6F75), .text3 = O(0x8a8e94),
            .wordmark = O(0x1E2023), .wordmark2 = O(0x8a8e94),
            .hbtn_fill = O(0xF6F7F8), .hbtn_border = O(0xC9CDD2), .hbtn_text = O(0x5A5E64),
            .field_fill = O(0xFBFBFC), .field_border = O(0xD3D6DA), .field_text = O(0x2A2D31),
            .placeholder = O(0x8a8e94), .caret = O(0xC98A12), .selection = A(0xE0A31F, 0.30),
            .chip_fill = O(0xF6F7F8), .chip_border = O(0xC9CDD2), .chip_open_border = O(0xC98A12),
            .chip_open_ring = O(0xC98A12), .chip_open_fill = O(0xF6F7F8), .chip_name = O(0x1E2023),
            .chip_sub = O(0x6B6F75), .chevron = O(0xB07A10),
            .sw_track = O(0xC9CDD2), .sw_knob = O(0xFFFFFF), .sw_on = O(0xC98A12),
            .btn_fill = O(0xF6F7F8), .btn_border = O(0xC9CDD2), .btn_text = O(0x2A2D31), .btn_hi = NONE,
            .pri_top = O(0xE5402B), .pri_bottom = O(0xE5402B), .pri_border = O(0xc93421), .pri_text = O(0xFFFFFF),
            .pri_glow = NONE,
            .menu_fill = O(0xEEEFF1), .search_fill = O(0xFBFBFC), .search_border = O(0xD3D6DA),
            .search_text = O(0x7B7F85), .divider = O(0xD3D6DA),
            .group = O(0xA86F06), .group_note = O(0x6B6F75),
            .sel_top = O(0xFFFFFF), .sel_bottom = O(0xf6f4ef), .sel_border = A(0xC98A12, 0.60),
            .sel_glow = A(0xC98A12, 0.35), .sel_mark = O(0xE0A31F), .hover = O(0xF6F7F8),
            .row_name = O(0x1E2023), .row_sub = O(0x6B6F75), .row_time = O(0x4A4E54),
            .tag_fill = NONE, .tag_border = O(0xC9CDD2), .tag_text = O(0x4A4E54),
            .free_fill = NONE, .free_border = O(0x7fb48a), .free_text = O(0x23733a),
            .tier_fill = NONE, .tier_border = O(0xa6b56f), .tier_text = O(0x56661a),
            .paid_fill = NONE, .paid_border = O(0xcdb688), .paid_text = O(0x8a6a2e),
            .accent = O(0xC98A12), .on_accent = O(0xFFFFFF),
            .meter_off = O(0xD5D8DC), .meter_on_top = O(0x56c46d), .meter_on_bottom = O(0x33a04d),
            .meter_hot = O(0xe6d6d0), .track = O(0xD5D8DC), .wave_off = O(0xD5D8DC), .wave_on = O(0x33a04d),
            .mark = A(0xE0A31F, 0.30), .mark_text = O(0x1E2023), .done_text = O(0x8a8e94),
            .tally = O(0xE5402B), .tally_text = O(0xFFFFFF), .tally_glow = A(0xE5402B, 0.45),
            .error = O(0xC93748), .warning = O(0xB4690E), .art_top = O(0xE5402B), .art_bottom = O(0xb53322),
            .storage_lib = O(0x2453B8), .storage_audio = O(0x673AB7), .storage_prep = O(0x996500),
        },
        .faces = {
            {"Archivo-Regular400.ttf", FARI_FONT_UI, 400}, {"Archivo-Regular500.ttf", FARI_FONT_UI, 500},
            {"Archivo-Regular600.ttf", FARI_FONT_UI, 600}, {"Archivo-Regular700.ttf", FARI_FONT_UI, 700},
            {"Archivo-Condensed400.ttf", FARI_FONT_COND, 400}, {"Archivo-Condensed500.ttf", FARI_FONT_COND, 500},
            {"Archivo-Condensed600.ttf", FARI_FONT_COND, 600}, {"Archivo-Condensed700.ttf", FARI_FONT_COND, 700},
            {"Archivo-Expanded800.ttf", FARI_FONT_DISPLAY, 800},
        },
    },
    [FARI_SKIN_READER] = {
        .id = "reader",
        .name = "Reader",
        .short_name = "Reader",
        .speak_label = "Read aloud",
        .title = "fari",
        .metrics = {
            .card_radius = 16.0f, .pad_x = 18.0f, .pad_top = 16.0f, .pad_bottom = 16.0f,
            .header_h = 26.0f, .header_gap = 6.0f, .hbtn_pad_x = 8.0f, .hbtn_radius = 8.0f,
            .field_radius = 0.0f, .field_pad_x = 0.0f, .field_pad_y = 4.0f, .field_gap = 12.0f,
            .chip_h = 34.0f, .chip_radius = 10.0f, .chip_pad_x = 12.0f, .row_gap = 12.0f,
            .btn_h = 40.0f, .btn_radius = 10.0f,
            .menu_radius = 16.0f, .menu_pad = 8.0f, .menu_gap = 8.0f,
            .search_h = 34.0f, .search_radius = 0.0f, .search_gap = 4.0f,
            .group_h = 32.0f, .group_gap = 0.0f, .row_h = 51.0f, .row_radius = 10.0f, .row_pad_x = 12.0f, .row_lead = 0.0f,
            .tag_radius = -1.0f, .tag_pad_x = 8.0f, .tag_h = 20.0f,
            .pill_w = 470.0f, .pill_h = 66.0f, .pill_radius = 16.0f, .pill_pad_x = 18.0f, .pill_pad_y = 13.0f,
            .pbtn_h = 30.0f, .border_w = 1.0f, .shadow_y = 5.0f, .shadow_blur = 12.0f,
            .header = FARI_HEADER_WORDMARK, .field = FARI_FIELD_RULE, .select = FARI_SELECT_TINT,
            .tag = FARI_TAG_PILL, .toggle = FARI_SWITCH_PILL, .player = FARI_PLAYER_READER,
            .kbd_hints = true,
        },
        .type = {
            .wordmark = F(FARI_FONT_DISPLAY, 500, 19.0f), .hbtn = F(FARI_FONT_UI, 500, 12.0f),
            .editor = F(FARI_FONT_TEXT, 400, 16.5f), .chip_name = F(FARI_FONT_UI, 600, 13.5f),
            .chip_sub = F(FARI_FONT_UI, 400, 12.5f), .button = F(FARI_FONT_UI, 600, 13.5f),
            .button_pri = F(FARI_FONT_UI, 600, 13.5f), .kbd = F(FARI_FONT_UI, 400, 11.5f),
            .search = F(FARI_FONT_UI, 400, 13.5f), .group = F(FARI_FONT_DISPLAY, 500, 15.0f),
            .group_note = F(FARI_FONT_UI, 400, 12.0f), .row_name = F(FARI_FONT_UI, 600, 14.5f),
            .row_sub = F(FARI_FONT_UI, 400, 12.5f), .row_time = F(FARI_FONT_UI, 500, 12.5f),
            .tag = F(FARI_FONT_UI, 500, 11.5f), .pill_label = F(FARI_FONT_UI, 500, 12.5f),
            .pill_time = F(FARI_FONT_UI, 500, 12.5f), .pill_small = F(FARI_FONT_UI, 600, 12.5f),
            .pill_reading = F(FARI_FONT_TEXT, 400, 16.0f), .title = F(FARI_FONT_DISPLAY, 500, 19.0f),
            .label = F(FARI_FONT_UI, 500, 12.5f),
        },
        .light = {
            .card_top = O(0xF7F8FA), .card_bottom = O(0xF7F8FA), .card_border = O(0xDCE1E8),
            .card_hi = O(0xFFFFFF), .card_lo = NONE, .shadow = A(0x1C2436, 0.30), .rim = NONE,
            .text = O(0x1C2436), .text2 = O(0x6A7385), .text3 = O(0x8790A0),
            .wordmark = O(0x1C2436), .wordmark2 = O(0x8790A0),
            .hbtn_fill = NONE, .hbtn_border = NONE, .hbtn_text = O(0x5D6678),
            .field_fill = NONE, .field_border = O(0xDCE1E8), .field_text = O(0x1C2436),
            .placeholder = O(0x8A93A3), .caret = O(0x2D4BD8), .selection = A(0x2D4BD8, 0.18),
            .chip_fill = O(0xFFFFFF), .chip_border = O(0xDCE1E8), .chip_open_border = O(0x2D4BD8),
            .chip_open_ring = A(0x2D4BD8, 0.14), .chip_open_fill = O(0xFFFFFF), .chip_name = O(0x1C2436),
            .chip_sub = O(0x6A7385), .chevron = O(0x2D4BD8),
            .sw_track = O(0xCBD2DC), .sw_knob = O(0xFFFFFF), .sw_on = O(0x2D4BD8),
            .btn_fill = O(0xFFFFFF), .btn_border = O(0xDCE1E8), .btn_text = O(0x1C2436), .btn_hi = NONE,
            .pri_top = O(0x2D4BD8), .pri_bottom = O(0x2D4BD8), .pri_border = O(0x2D4BD8), .pri_text = O(0xFFFFFF),
            .pri_glow = NONE,
            .menu_fill = O(0xFFFFFF), .search_fill = NONE, .search_border = NONE,
            .search_text = O(0x8790A0), .divider = O(0xE6EAF0),
            .group = O(0x1C2436), .group_note = O(0x8790A0),
            .sel_top = O(0xEEF1FD), .sel_bottom = O(0xEEF1FD), .sel_border = NONE,
            .sel_glow = NONE, .sel_mark = O(0x2D4BD8), .hover = O(0xF4F6FC),
            .row_name = O(0x1C2436), .row_sub = O(0x6A7385), .row_time = O(0x4A5366),
            .tag_fill = O(0xF0F2F5), .tag_border = NONE, .tag_text = O(0x4A5366),
            .free_fill = O(0xE3F4EA), .free_border = NONE, .free_text = O(0x1D6B43),
            .tier_fill = O(0xEEF3DC), .tier_border = NONE, .tier_text = O(0x55661B),
            .paid_fill = O(0xF0F2F5), .paid_border = NONE, .paid_text = O(0x4A5366),
            .accent = O(0x2D4BD8), .on_accent = O(0xFFFFFF),
            .meter_off = O(0xDCE1E8), .meter_on_top = O(0x2D4BD8), .meter_on_bottom = O(0x2D4BD8),
            .meter_hot = O(0xDCE1E8), .track = O(0xDCE1E8), .wave_off = O(0xDCE1E8), .wave_on = O(0x2D4BD8),
            .mark = O(0xFFE27A), .mark_text = O(0x1C2436), .done_text = O(0x8A93A3),
            .tally = O(0x2D4BD8), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xC93748), .warning = O(0xB4690E), .art_top = O(0x2D4BD8), .art_bottom = O(0x1f37a8),
            .storage_lib = O(0x2544C4), .storage_audio = O(0x6A3AB8), .storage_prep = O(0x966100),
        },
        .dark = {
            .card_top = O(0x171D28), .card_bottom = O(0x171D28), .card_border = O(0x2A3242),
            .card_hi = A(0xFFFFFF, 0.04), .card_lo = NONE, .shadow = A(0x000000, 0.55), .rim = NONE,
            .text = O(0xDCE2EC), .text2 = O(0x8B95A7), .text3 = O(0x6F7A8E),
            .wordmark = O(0xDCE2EC), .wordmark2 = O(0x6F7A8E),
            .hbtn_fill = NONE, .hbtn_border = NONE, .hbtn_text = O(0x98A2B4),
            .field_fill = NONE, .field_border = O(0x2A3242), .field_text = O(0xE3E8F0),
            .placeholder = O(0x6F7A8E), .caret = O(0x7D97FF), .selection = A(0x7D97FF, 0.25),
            .chip_fill = O(0x1F2635), .chip_border = O(0x2F3849), .chip_open_border = O(0x7D97FF),
            .chip_open_ring = A(0x7D97FF, 0.18), .chip_open_fill = O(0x1F2635), .chip_name = O(0xDCE2EC),
            .chip_sub = O(0x8B95A7), .chevron = O(0x7D97FF),
            .sw_track = O(0x3A4458), .sw_knob = O(0xC9D1DE), .sw_on = O(0x7D97FF),
            .btn_fill = O(0x1F2635), .btn_border = O(0x2F3849), .btn_text = O(0xDCE2EC), .btn_hi = NONE,
            .pri_top = O(0x7D97FF), .pri_bottom = O(0x7D97FF), .pri_border = O(0x7D97FF), .pri_text = O(0x0F1420),
            .pri_glow = NONE,
            .menu_fill = O(0x1A2130), .search_fill = NONE, .search_border = NONE,
            .search_text = O(0x8B95A7), .divider = O(0x2A3242),
            .group = O(0xE3E8F0), .group_note = O(0x8B95A7),
            .sel_top = O(0x232C40), .sel_bottom = O(0x232C40), .sel_border = NONE,
            .sel_glow = NONE, .sel_mark = O(0x7D97FF), .hover = O(0x1F2738),
            .row_name = O(0xDCE2EC), .row_sub = O(0x8B95A7), .row_time = O(0xAEB7C7),
            .tag_fill = O(0x232A38), .tag_border = NONE, .tag_text = O(0xAEB7C7),
            .free_fill = O(0x173327), .free_border = NONE, .free_text = O(0x7FD3A4),
            .tier_fill = O(0x2a3318), .tier_border = NONE, .tier_text = O(0xC3D88A),
            .paid_fill = O(0x232A38), .paid_border = NONE, .paid_text = O(0xAEB7C7),
            .accent = O(0x7D97FF), .on_accent = O(0x0F1420),
            .meter_off = O(0x2A3242), .meter_on_top = O(0x7D97FF), .meter_on_bottom = O(0x7D97FF),
            .meter_hot = O(0x2A3242), .track = O(0x2A3242), .wave_off = O(0x2A3242), .wave_on = O(0x7D97FF),
            .mark = A(0xFFD666, 0.30), .mark_text = O(0xFFF1C9), .done_text = O(0x6F7A8E),
            .tally = O(0x7D97FF), .tally_text = O(0x0F1420), .tally_glow = NONE,
            .error = O(0xF07178), .warning = O(0xF5B971), .art_top = O(0x7D97FF), .art_bottom = O(0x4d63c9),
            .storage_lib = O(0x7D97FF), .storage_audio = O(0xC69EFF), .storage_prep = O(0xF2BE54),
        },
        .faces = {
            {"InstrumentSans-400.ttf", FARI_FONT_UI, 400}, {"InstrumentSans-500.ttf", FARI_FONT_UI, 500},
            {"InstrumentSans-600.ttf", FARI_FONT_UI, 600}, {"Newsreader-Text400.ttf", FARI_FONT_TEXT, 400},
            {"Newsreader-Italic500.ttf", FARI_FONT_DISPLAY, 500},
        },
    },
    [FARI_SKIN_GLASS] = {
        .id = "glass",
        .name = "Glass",
        .short_name = "Glass",
        .speak_label = "Speak",
        .title = "fari",
        .metrics = {
            .card_radius = 22.0f, .pad_x = 16.0f, .pad_top = 16.0f, .pad_bottom = 16.0f,
            .header_h = 28.0f, .header_gap = 10.0f, .hbtn_pad_x = 11.0f, .hbtn_radius = -1.0f,
            .field_radius = 14.0f, .field_pad_x = 14.0f, .field_pad_y = 12.0f, .field_gap = 10.0f,
            .chip_h = 36.0f, .chip_radius = 14.0f, .chip_pad_x = 12.0f, .row_gap = 10.0f,
            .btn_h = 42.0f, .btn_radius = 14.0f,
            .menu_radius = 22.0f, .menu_pad = 8.0f, .menu_gap = 8.0f,
            .search_h = 34.0f, .search_radius = 14.0f, .search_gap = 4.0f,
            .group_h = 28.0f, .group_gap = 0.0f, .row_h = 51.0f, .row_radius = 14.0f, .row_pad_x = 12.0f, .row_lead = 0.0f,
            .tag_radius = -1.0f, .tag_pad_x = 9.0f, .tag_h = 22.0f,
            .pill_w = 470.0f, .pill_h = 66.0f, .pill_radius = 22.0f, .pill_pad_x = 14.0f, .pill_pad_y = 12.0f,
            .pbtn_h = 28.0f, .border_w = 1.0f, .shadow_y = 6.0f, .shadow_blur = 14.0f,
            .header = FARI_HEADER_WORDMARK, .field = FARI_FIELD_BOX, .select = FARI_SELECT_RAISED,
            .tag = FARI_TAG_PILL, .toggle = FARI_SWITCH_PILL, .player = FARI_PLAYER_GLASS,
            .kbd_hints = true, .translucent = true,
        },
        .type = {
            .wordmark = F(FARI_FONT_UI, 700, 18.0f), .hbtn = F(FARI_FONT_UI, 500, 12.0f),
            .editor = F(FARI_FONT_UI, 400, 14.5f), .chip_name = F(FARI_FONT_UI, 600, 13.5f),
            .chip_sub = F(FARI_FONT_UI, 400, 12.5f), .button = F(FARI_FONT_UI, 600, 14.0f),
            .button_pri = F(FARI_FONT_UI, 600, 14.0f), .kbd = F(FARI_FONT_UI, 400, 11.5f),
            .search = F(FARI_FONT_UI, 400, 13.5f), .group = F(FARI_FONT_UI, 700, 13.0f),
            .group_note = F(FARI_FONT_UI, 400, 12.0f), .row_name = F(FARI_FONT_UI, 600, 14.5f),
            .row_sub = F(FARI_FONT_UI, 400, 12.5f), .row_time = F(FARI_FONT_UI, 500, 12.5f),
            .tag = F(FARI_FONT_UI, 600, 11.5f), .pill_label = F(FARI_FONT_UI, 500, 12.5f),
            .pill_time = F(FARI_FONT_UI, 600, 13.0f), .pill_small = F(FARI_FONT_UI, 600, 12.5f),
            .pill_reading = F(FARI_FONT_UI, 400, 14.0f), .title = F(FARI_FONT_UI, 700, 18.0f),
            .label = F(FARI_FONT_UI, 500, 12.5f),
        },
        .light = {
            .card_top = A(0xFFFFFF, 0.52), .card_bottom = A(0xFFFFFF, 0.52), .card_border = A(0xFFFFFF, 0.75),
            .card_hi = A(0xFFFFFF, 0.90), .card_lo = A(0xFFFFFF, 0.25), .shadow = A(0x28285A, 0.30), .rim = NONE,
            .text = O(0x15171C), .text2 = O(0x4b4f5c), .text3 = O(0x5b5f6c),
            .wordmark = O(0x15171C), .wordmark2 = O(0x5b5f6c),
            .hbtn_fill = A(0xFFFFFF, 0.55), .hbtn_border = A(0xFFFFFF, 0.80), .hbtn_text = O(0x15171C),
            .field_fill = A(0xFFFFFF, 0.45), .field_border = A(0xFFFFFF, 0.60), .field_text = O(0x15171C),
            .placeholder = O(0x5b5f6c), .caret = O(0x5B4CFF), .selection = A(0x5B4CFF, 0.22),
            .chip_fill = A(0xFFFFFF, 0.55), .chip_border = A(0xFFFFFF, 0.85), .chip_open_border = A(0x5B4CFF, 0.55),
            .chip_open_ring = A(0x5B4CFF, 0.55), .chip_open_fill = A(0xFFFFFF, 0.55), .chip_name = O(0x15171C),
            .chip_sub = O(0x4b4f5c), .chevron = O(0x5B4CFF),
            .sw_track = A(0x141428, 0.15), .sw_knob = O(0xFFFFFF), .sw_on = O(0x5B4CFF),
            .btn_fill = A(0xFFFFFF, 0.55), .btn_border = A(0xFFFFFF, 0.85), .btn_text = O(0x15171C),
            .btn_hi = A(0xFFFFFF, 0.45),
            .pri_top = O(0x6d60ff), .pri_bottom = O(0x4b3df0), .pri_border = A(0xFFFFFF, 0.50), .pri_text = O(0xFFFFFF),
            .pri_glow = A(0x4b3df0, 0.55),
            .menu_fill = A(0xFFFFFF, 0.52), .search_fill = A(0xFFFFFF, 0.55), .search_border = NONE,
            .search_text = O(0x5b5f6c), .divider = A(0xFFFFFF, 0.60),
            .group = O(0x15171C), .group_note = O(0x5b5f6c),
            .sel_top = A(0xFFFFFF, 0.75), .sel_bottom = A(0xFFFFFF, 0.75), .sel_border = A(0xFFFFFF, 0.95),
            .sel_glow = A(0x28285A, 0.22), .sel_mark = O(0x5B4CFF), .hover = A(0xFFFFFF, 0.38),
            .row_name = O(0x15171C), .row_sub = O(0x4b4f5c), .row_time = O(0x3a3e4a),
            .tag_fill = A(0xFFFFFF, 0.60), .tag_border = NONE, .tag_text = O(0x3a3e4a),
            .free_fill = A(0x40BE82, 0.22), .free_border = NONE, .free_text = O(0x0f6a41),
            .tier_fill = A(0x8CBE28, 0.22), .tier_border = NONE, .tier_text = O(0x4c6510),
            .paid_fill = A(0xFFFFFF, 0.60), .paid_border = NONE, .paid_text = O(0x3a3e4a),
            .accent = O(0x5B4CFF), .on_accent = O(0xFFFFFF),
            .meter_off = A(0x141432, 0.18), .meter_on_top = O(0x4b3df0), .meter_on_bottom = O(0x4b3df0),
            .meter_hot = A(0x141432, 0.18), .track = A(0x141432, 0.18), .wave_off = A(0x141432, 0.18),
            .wave_on = O(0x4b3df0),
            .mark = A(0x5B4CFF, 0.18), .mark_text = O(0x15171C), .done_text = O(0x5b5f6c),
            .tally = O(0x5B4CFF), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xC93748), .warning = O(0xB4690E), .art_top = O(0x6d60ff), .art_bottom = O(0x4b3df0),
            .storage_lib = O(0x234EC2), .storage_audio = O(0x5B4CFF), .storage_prep = O(0x945F00),
        },
        .dark = {
            .card_top = A(0x1C1E2C, 0.55), .card_bottom = A(0x1C1E2C, 0.55), .card_border = A(0xFFFFFF, 0.16),
            .card_hi = A(0xFFFFFF, 0.18), .card_lo = NONE, .shadow = A(0x000000, 0.55), .rim = NONE,
            .text = O(0xF1F2F6), .text2 = O(0xb3b6c4), .text3 = O(0xb3b6c4),
            .wordmark = O(0xF1F2F6), .wordmark2 = O(0xb3b6c4),
            .hbtn_fill = A(0xFFFFFF, 0.08), .hbtn_border = A(0xFFFFFF, 0.14), .hbtn_text = O(0xF1F2F6),
            .field_fill = A(0x000000, 0.22), .field_border = A(0xFFFFFF, 0.10), .field_text = O(0xF1F2F6),
            .placeholder = O(0xb3b6c4), .caret = O(0x8a80ff), .selection = A(0x8a80ff, 0.30),
            .chip_fill = A(0xFFFFFF, 0.08), .chip_border = A(0xFFFFFF, 0.14), .chip_open_border = A(0x8a80ff, 0.60),
            .chip_open_ring = A(0x8a80ff, 0.60), .chip_open_fill = A(0xFFFFFF, 0.08), .chip_name = O(0xF1F2F6),
            .chip_sub = O(0xb3b6c4), .chevron = O(0x8a80ff),
            .sw_track = A(0xFFFFFF, 0.18), .sw_knob = O(0xFFFFFF), .sw_on = O(0x6d60ff),
            .btn_fill = A(0xFFFFFF, 0.08), .btn_border = A(0xFFFFFF, 0.14), .btn_text = O(0xF1F2F6),
            .btn_hi = A(0xFFFFFF, 0.45),
            .pri_top = O(0x6d60ff), .pri_bottom = O(0x4b3df0), .pri_border = A(0xFFFFFF, 0.30), .pri_text = O(0xFFFFFF),
            .pri_glow = A(0x4b3df0, 0.55),
            .menu_fill = A(0x1C1E2C, 0.55), .search_fill = A(0x000000, 0.22), .search_border = NONE,
            .search_text = O(0xb3b6c4), .divider = A(0xFFFFFF, 0.10),
            .group = O(0xF1F2F6), .group_note = O(0xb3b6c4),
            .sel_top = A(0xFFFFFF, 0.12), .sel_bottom = A(0xFFFFFF, 0.12), .sel_border = A(0xFFFFFF, 0.18),
            .sel_glow = NONE, .sel_mark = O(0x8a80ff), .hover = A(0xFFFFFF, 0.07),
            .row_name = O(0xF1F2F6), .row_sub = O(0xb3b6c4), .row_time = O(0xd3d5de),
            .tag_fill = A(0xFFFFFF, 0.10), .tag_border = NONE, .tag_text = O(0xd3d5de),
            .free_fill = A(0x40BE82, 0.20), .free_border = NONE, .free_text = O(0x7fe0ad),
            .tier_fill = A(0xA0C83C, 0.18), .tier_border = NONE, .tier_text = O(0xcfe48a),
            .paid_fill = A(0xFFFFFF, 0.10), .paid_border = NONE, .paid_text = O(0xd3d5de),
            .accent = O(0x8a80ff), .on_accent = O(0xFFFFFF),
            .meter_off = A(0xFFFFFF, 0.18), .meter_on_top = O(0x8a80ff), .meter_on_bottom = O(0x8a80ff),
            .meter_hot = A(0xFFFFFF, 0.18), .track = A(0xFFFFFF, 0.18), .wave_off = A(0xFFFFFF, 0.18),
            .wave_on = O(0x8a80ff),
            .mark = A(0x8a80ff, 0.25), .mark_text = O(0xFFFFFF), .done_text = O(0xb3b6c4),
            .tally = O(0x6d60ff), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xF07178), .warning = O(0xF5B971), .art_top = O(0x6d60ff), .art_bottom = O(0x4b3df0),
            .storage_lib = O(0x88B8FF), .storage_audio = O(0xC5A8FF), .storage_prep = O(0xFFCB66),
        },
        .faces = {
            {"BricolageGrotesque-400.ttf", FARI_FONT_UI, 400}, {"BricolageGrotesque-500.ttf", FARI_FONT_UI, 500},
            {"BricolageGrotesque-600.ttf", FARI_FONT_UI, 600}, {"BricolageGrotesque-700.ttf", FARI_FONT_UI, 700},
        },
    },
    [FARI_SKIN_LIQUID] = {
        .id = "liquid",
        .name = "Liquid Glass",
        .short_name = "Liquid",
        .speak_label = "Speak",
        .title = "Read aloud",
        .metrics = {
            .card_radius = 34.0f, .pad_x = 10.0f, .pad_top = 10.0f, .pad_bottom = 10.0f,
            .header_h = 40.0f, .header_gap = 10.0f, .hbtn_pad_x = 0.0f, .hbtn_radius = -1.0f,
            .field_radius = 24.0f, .field_pad_x = 16.0f, .field_pad_y = 13.0f, .field_gap = 10.0f,
            .chip_h = 42.0f, .chip_radius = -1.0f, .chip_pad_x = 16.0f, .row_gap = 10.0f,
            .btn_h = 48.0f, .btn_radius = -1.0f,
            .menu_radius = 30.0f, .menu_pad = 8.0f, .menu_gap = 8.0f,
            .search_h = 37.0f, .search_radius = -1.0f, .search_gap = 6.0f,
            .group_h = 30.0f, .group_gap = 7.0f, .row_h = 52.0f, .row_radius = 18.0f, .row_pad_x = 14.0f, .row_lead = 24.0f,
            .tag_radius = 0.0f, .tag_pad_x = 0.0f, .tag_h = 15.0f,
            .pill_w = 470.0f, .pill_h = 66.0f, .pill_radius = -1.0f, .pill_pad_x = 8.0f, .pill_pad_y = 8.0f,
            .pbtn_h = 36.0f, .border_w = 1.0f, .shadow_y = 4.0f, .shadow_blur = 9.0f,
            .rim_w = 1.0f, .rim_angle = 50.0f, .rim_tail = 0.72f,
            .header = FARI_HEADER_SHEET, .field = FARI_FIELD_BOX, .select = FARI_SELECT_CHECK,
            .tag = FARI_TAG_TEXT, .toggle = FARI_SWITCH_IOS, .player = FARI_PLAYER_LIQUID,
            .icons = true, .group_rules = true, .translucent = true,
        },
        .type = {
            .wordmark = F(FARI_FONT_UI, 600, 16.0f), .hbtn = F(FARI_FONT_UI, 600, 15.0f),
            .editor = F(FARI_FONT_UI, 400, 15.0f), .chip_name = F(FARI_FONT_UI, 600, 14.5f),
            .chip_sub = F(FARI_FONT_UI, 400, 14.0f), .button = F(FARI_FONT_UI, 600, 15.0f),
            .button_pri = F(FARI_FONT_UI, 600, 15.0f), .kbd = F(FARI_FONT_UI, 400, 12.0f),
            .search = F(FARI_FONT_UI, 400, 15.0f), .group = F(FARI_FONT_UI, 600, 13.0f),
            .group_note = F(FARI_FONT_UI, 400, 13.0f), .row_name = F(FARI_FONT_UI, 500, 15.5f),
            .row_sub = F(FARI_FONT_UI, 400, 13.0f), .row_time = F(FARI_FONT_UI, 400, 14.0f),
            .tag = F(FARI_FONT_UI, 400, 12.5f), .pill_label = F(FARI_FONT_UI, 600, 14.5f),
            .pill_time = F(FARI_FONT_UI, 400, 13.0f), .pill_small = F(FARI_FONT_UI, 600, 13.5f),
            .pill_reading = F(FARI_FONT_UI, 400, 15.0f), .title = F(FARI_FONT_UI, 600, 16.0f),
            .label = F(FARI_FONT_UI, 400, 15.0f),
        },
        .light = {
            .card_top = A(0xFFFFFF, 0.72), .card_bottom = A(0xF4F6FA, 0.52), .card_border = A(0xFFFFFF, 0.90),
            .card_hi = A(0xFFFFFF, 0.55), .card_lo = NONE, .shadow = A(0x000000, 0.24), .rim = O(0xFFFFFF),
            .text = O(0x000000), .text2 = A(0x2C2C33, 0.74), .text3 = A(0x2C2C33, 0.56),
            .wordmark = O(0x000000), .wordmark2 = A(0x2C2C33, 0.74),
            .hbtn_fill = A(0xFFFFFF, 0.50), .hbtn_border = A(0xFFFFFF, 0.95), .hbtn_text = O(0x000000),
            .field_fill = A(0xFFFFFF, 0.46), .field_border = NONE, .field_text = O(0x000000),
            .placeholder = A(0x2C2C33, 0.56), .caret = O(0x0088FF), .selection = A(0x0088FF, 0.22),
            .chip_fill = A(0xFFFFFF, 0.50), .chip_border = A(0xFFFFFF, 0.95), .chip_open_border = A(0xFFFFFF, 0.95),
            .chip_open_ring = NONE, .chip_open_fill = A(0xFFFFFF, 0.80), .chip_name = O(0x000000),
            .chip_sub = A(0x2C2C33, 0.74), .chevron = A(0x2C2C33, 0.74),
            .sw_track = A(0x787880, 0.24), .sw_knob = O(0xFFFFFF), .sw_on = O(0x34C759),
            .btn_fill = A(0xFFFFFF, 0.50), .btn_border = A(0xFFFFFF, 0.95), .btn_text = O(0x000000),
            .btn_hi = NONE,
            .pri_top = O(0x1F98FF), .pri_bottom = O(0x007DF0), .pri_border = A(0xFFFFFF, 0.60), .pri_text = O(0xFFFFFF),
            .pri_glow = A(0x0078FF, 0.28),
            .menu_fill = A(0xFFFFFF, 0.56), .search_fill = A(0x787880, 0.16), .search_border = NONE,
            .search_text = A(0x2C2C33, 0.74), .divider = A(0x3C3C43, 0.18),
            .group = A(0x2C2C33, 0.74), .group_note = A(0x2C2C33, 0.56),
            .sel_top = A(0x787880, 0.10), .sel_bottom = A(0x787880, 0.10), .sel_border = NONE,
            .sel_glow = NONE, .sel_mark = O(0x000000), .hover = A(0x787880, 0.10),
            .row_name = O(0x000000), .row_sub = A(0x2C2C33, 0.74), .row_time = A(0x2C2C33, 0.74),
            .tag_fill = NONE, .tag_border = NONE, .tag_text = A(0x2C2C33, 0.56),
            .free_fill = NONE, .free_border = NONE, .free_text = O(0x1f9d55),
            .tier_fill = NONE, .tier_border = NONE, .tier_text = A(0x2C2C33, 0.56),
            .paid_fill = NONE, .paid_border = NONE, .paid_text = A(0x2C2C33, 0.56),
            .accent = O(0x0088FF), .on_accent = O(0xFFFFFF),
            .meter_off = A(0x787880, 0.16), .meter_on_top = O(0x0088FF), .meter_on_bottom = O(0x0088FF),
            .meter_hot = A(0x787880, 0.16), .track = A(0x787880, 0.16), .wave_off = A(0x787880, 0.16),
            .wave_on = O(0x0088FF),
            .mark = A(0x0088FF, 0.16), .mark_text = O(0x000000), .done_text = A(0x2C2C33, 0.74),
            .tally = O(0x0088FF), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xFF3B30), .warning = O(0xB25E00), .art_top = O(0x3aa0ff), .art_bottom = O(0x7a5cff),
            .storage_lib = O(0x0066CC), .storage_audio = O(0x6B42C6), .storage_prep = O(0x9E6000),
        },
        .dark = {
            .card_top = A(0x0C0C0E, 0.78), .card_bottom = A(0x1E1E22, 0.56), .card_border = A(0xFFFFFF, 0.40),
            .card_hi = A(0xFFFFFF, 0.15), .card_lo = NONE, .shadow = A(0x000000, 0.42), .rim = A(0xFFFFFF, 0.70),
            .text = O(0xFFFFFF), .text2 = A(0xEBEBF5, 0.70), .text3 = A(0xEBEBF5, 0.50),
            .wordmark = O(0xFFFFFF), .wordmark2 = A(0xEBEBF5, 0.70),
            .hbtn_fill = A(0xFFFFFF, 0.10), .hbtn_border = A(0xFFFFFF, 0.26), .hbtn_text = O(0xFFFFFF),
            .field_fill = A(0xFFFFFF, 0.06), .field_border = NONE, .field_text = O(0xFFFFFF),
            .placeholder = A(0xEBEBF5, 0.50), .caret = O(0x0091FF), .selection = A(0x0091FF, 0.30),
            .chip_fill = A(0xFFFFFF, 0.10), .chip_border = A(0xFFFFFF, 0.26), .chip_open_border = A(0xFFFFFF, 0.26),
            .chip_open_ring = NONE, .chip_open_fill = A(0xFFFFFF, 0.20), .chip_name = O(0xFFFFFF),
            .chip_sub = A(0xEBEBF5, 0.70), .chevron = A(0xEBEBF5, 0.70),
            .sw_track = A(0x787880, 0.36), .sw_knob = O(0xFFFFFF), .sw_on = O(0x30D158),
            .btn_fill = A(0xFFFFFF, 0.10), .btn_border = A(0xFFFFFF, 0.26), .btn_text = O(0xFFFFFF),
            .btn_hi = NONE,
            .pri_top = O(0x2AA2FF), .pri_bottom = O(0x007FF2), .pri_border = A(0xFFFFFF, 0.55), .pri_text = O(0xFFFFFF),
            .pri_glow = A(0x0078FF, 0.30),
            .menu_fill = A(0x222226, 0.62), .search_fill = A(0x787880, 0.30), .search_border = NONE,
            .search_text = A(0xEBEBF5, 0.70), .divider = A(0xFFFFFF, 0.12),
            .group = A(0xEBEBF5, 0.70), .group_note = A(0xEBEBF5, 0.50),
            .sel_top = A(0x787880, 0.24), .sel_bottom = A(0x787880, 0.24), .sel_border = NONE,
            .sel_glow = NONE, .sel_mark = O(0xFFFFFF), .hover = A(0x787880, 0.24),
            .row_name = O(0xFFFFFF), .row_sub = A(0xEBEBF5, 0.70), .row_time = A(0xEBEBF5, 0.70),
            .tag_fill = NONE, .tag_border = NONE, .tag_text = A(0xEBEBF5, 0.50),
            .free_fill = NONE, .free_border = NONE, .free_text = O(0x30d158),
            .tier_fill = NONE, .tier_border = NONE, .tier_text = A(0xEBEBF5, 0.50),
            .paid_fill = NONE, .paid_border = NONE, .paid_text = A(0xEBEBF5, 0.50),
            .accent = O(0x0091FF), .on_accent = O(0xFFFFFF),
            .meter_off = A(0x787880, 0.30), .meter_on_top = O(0x0091FF), .meter_on_bottom = O(0x0091FF),
            .meter_hot = A(0x787880, 0.30), .track = A(0x787880, 0.30), .wave_off = A(0x787880, 0.30),
            .wave_on = O(0x0091FF),
            .mark = A(0x0091FF, 0.22), .mark_text = O(0xFFFFFF), .done_text = A(0xEBEBF5, 0.70),
            .tally = O(0x0091FF), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xFF453A), .warning = O(0xFF9F0A), .art_top = O(0x3aa0ff), .art_bottom = O(0x7a5cff),
            .storage_lib = O(0x7FB4FF), .storage_audio = O(0xB89EFF), .storage_prep = O(0xFFCF6E),
        },
        .faces = {
            {"Inter-400.ttf", FARI_FONT_UI, 400}, {"Inter-500.ttf", FARI_FONT_UI, 500},
            {"Inter-600.ttf", FARI_FONT_UI, 600},
        },
    },
    [FARI_SKIN_CONSOLE] = {
        .id = "console",
        .name = "Console",
        .short_name = "Console",
        .speak_label = "speak",
        .title = "fari",
        .metrics = {
            .card_radius = 6.0f, .pad_x = 12.0f, .pad_top = 10.0f, .pad_bottom = 10.0f,
            .header_h = 20.0f, .header_gap = 15.0f, .hbtn_pad_x = 6.0f, .hbtn_radius = 3.0f,
            .field_radius = 3.0f, .field_pad_x = 10.0f, .field_pad_y = 8.0f, .field_gap = 8.0f,
            .chip_h = 26.0f, .chip_radius = 3.0f, .chip_pad_x = 8.0f, .row_gap = 8.0f,
            .btn_h = 30.0f, .btn_radius = 3.0f,
            .menu_radius = 6.0f, .menu_pad = 6.0f, .menu_gap = 8.0f,
            .search_h = 27.0f, .search_radius = 0.0f, .search_gap = 2.0f,
            .group_h = 23.0f, .group_gap = 0.0f, .row_h = 41.0f, .row_radius = 2.0f, .row_pad_x = 8.0f, .row_lead = 0.0f,
            .tag_radius = 0.0f, .tag_pad_x = 0.0f, .tag_h = 14.0f,
            .pill_w = 470.0f, .pill_h = 66.0f, .pill_radius = 6.0f, .pill_pad_x = 12.0f, .pill_pad_y = 9.0f,
            .pbtn_h = 18.0f, .border_w = 1.0f, .shadow_y = 3.0f, .shadow_blur = 10.0f,
            .header = FARI_HEADER_PROMPT, .field = FARI_FIELD_BOX, .select = FARI_SELECT_POINTER,
            .tag = FARI_TAG_BRACKET, .toggle = FARI_SWITCH_BOX, .player = FARI_PLAYER_CONSOLE,
            .lowercase = true, .kbd_hints = true,
        },
        .type = {
            .wordmark = F(FARI_FONT_UI, 600, 12.0f), .hbtn = F(FARI_FONT_UI, 400, 11.0f),
            .editor = F(FARI_FONT_UI, 400, 12.5f), .chip_name = F(FARI_FONT_UI, 600, 12.0f),
            .chip_sub = F(FARI_FONT_UI, 400, 11.0f), .button = F(FARI_FONT_UI, 500, 12.0f),
            .button_pri = F(FARI_FONT_UI, 700, 12.0f), .kbd = F(FARI_FONT_UI, 400, 10.5f),
            .search = F(FARI_FONT_UI, 400, 12.0f), .group = F(FARI_FONT_UI, 600, 11.5f),
            .group_note = F(FARI_FONT_UI, 400, 10.5f), .row_name = F(FARI_FONT_UI, 500, 12.5f),
            .row_sub = F(FARI_FONT_UI, 400, 11.0f), .row_time = F(FARI_FONT_UI, 400, 11.0f),
            .tag = F(FARI_FONT_UI, 400, 10.5f), .pill_label = F(FARI_FONT_UI, 500, 12.0f),
            .pill_time = F(FARI_FONT_UI, 500, 12.0f), .pill_small = F(FARI_FONT_UI, 400, 10.5f),
            .pill_reading = F(FARI_FONT_UI, 400, 12.0f), .title = F(FARI_FONT_UI, 600, 12.0f),
            .label = F(FARI_FONT_UI, 400, 11.0f),
        },
        .dark = {
            .card_top = O(0x1A1F2B), .card_bottom = O(0x1A1F2B), .card_border = O(0x39435A),
            .card_hi = NONE, .card_lo = NONE, .shadow = A(0x000000, 0.40), .rim = NONE,
            .text = O(0xC9D1E0), .text2 = O(0x6f7a90), .text3 = O(0x5d6880),
            .wordmark = O(0x7CC7FF), .wordmark2 = O(0x5d6880),
            .hbtn_fill = NONE, .hbtn_border = O(0x2B3345), .hbtn_text = O(0x7d879c),
            .field_fill = O(0x151a24), .field_border = O(0x2B3345), .field_text = O(0xC9D1E0),
            .placeholder = O(0x5d6880), .caret = O(0x7CC7FF), .selection = A(0x7CC7FF, 0.25),
            .chip_fill = O(0x151a24), .chip_border = O(0x2B3345), .chip_open_border = O(0x7CC7FF),
            .chip_open_ring = NONE, .chip_open_fill = O(0x151a24), .chip_name = O(0xE7ECF5),
            .chip_sub = O(0x6f7a90), .chevron = O(0x7CC7FF),
            .sw_track = O(0x6f7a90), .sw_knob = O(0x6f7a90), .sw_on = O(0x7CC7FF),
            .btn_fill = O(0x151a24), .btn_border = O(0x2B3345), .btn_text = O(0xC9D1E0), .btn_hi = NONE,
            .pri_top = O(0x7CC7FF), .pri_bottom = O(0x7CC7FF), .pri_border = O(0x7CC7FF), .pri_text = O(0x0f1622),
            .pri_glow = NONE,
            .menu_fill = O(0x1A1F2B), .search_fill = NONE, .search_border = NONE,
            .search_text = O(0x6f7a90), .divider = O(0x2B3345),
            .group = O(0xE8B86A), .group_note = O(0x5d6880),
            .sel_top = A(0x7CC7FF, 0.12), .sel_bottom = A(0x7CC7FF, 0.12), .sel_border = A(0x7CC7FF, 0.55),
            .sel_glow = NONE, .sel_mark = O(0x7CC7FF), .hover = A(0x7CC7FF, 0.06),
            .row_name = O(0xE7ECF5), .row_sub = O(0x6f7a90), .row_time = O(0x9aa5bb),
            .tag_fill = NONE, .tag_border = NONE, .tag_text = O(0x9aa5bb),
            .free_fill = NONE, .free_border = NONE, .free_text = O(0x8BD5A0),
            .tier_fill = NONE, .tier_border = NONE, .tier_text = O(0xC7D88B),
            .paid_fill = NONE, .paid_border = NONE, .paid_text = O(0xE8B86A),
            .accent = O(0x7CC7FF), .on_accent = O(0x0f1622),
            .meter_off = O(0x2f3a50), .meter_on_top = O(0x7CC7FF), .meter_on_bottom = O(0x7CC7FF),
            .meter_hot = O(0x2f3a50), .track = O(0x2f3a50), .wave_off = O(0x2f3a50), .wave_on = O(0x7CC7FF),
            .mark = A(0x7CC7FF, 0.20), .mark_text = O(0xE7ECF5), .done_text = O(0x6f7a90),
            .tally = O(0x8BD5A0), .tally_text = O(0x0f1622), .tally_glow = NONE,
            .error = O(0xF07178), .warning = O(0xE8B86A), .art_top = O(0x7CC7FF), .art_bottom = O(0x7CC7FF),
            .storage_lib = O(0x7CC7FF), .storage_audio = O(0xC7A6FF), .storage_prep = O(0xE8B86A),
        },
        .light = {
            .card_top = O(0xF5F7FA), .card_bottom = O(0xF5F7FA), .card_border = O(0xC3CBD8),
            .card_hi = NONE, .card_lo = NONE, .shadow = A(0x1E283C, 0.18), .rim = NONE,
            .text = O(0x1E2633), .text2 = O(0x6B7588), .text3 = O(0x7A8496),
            .wordmark = O(0x0B63C1), .wordmark2 = O(0x7A8496),
            .hbtn_fill = NONE, .hbtn_border = O(0xD0D7E2), .hbtn_text = O(0x5F6A7D),
            .field_fill = O(0xFFFFFF), .field_border = O(0xD0D7E2), .field_text = O(0x1E2633),
            .placeholder = O(0x7A8496), .caret = O(0x0B63C1), .selection = A(0x0B63C1, 0.18),
            .chip_fill = O(0xFFFFFF), .chip_border = O(0xD0D7E2), .chip_open_border = O(0x0B63C1),
            .chip_open_ring = NONE, .chip_open_fill = O(0xFFFFFF), .chip_name = O(0x141B26),
            .chip_sub = O(0x6B7588), .chevron = O(0x0B63C1),
            .sw_track = O(0x6B7588), .sw_knob = O(0x6B7588), .sw_on = O(0x0B63C1),
            .btn_fill = O(0xFFFFFF), .btn_border = O(0xD0D7E2), .btn_text = O(0x1E2633), .btn_hi = NONE,
            .pri_top = O(0x0B63C1), .pri_bottom = O(0x0B63C1), .pri_border = O(0x0B63C1), .pri_text = O(0xFFFFFF),
            .pri_glow = NONE,
            .menu_fill = O(0xF5F7FA), .search_fill = NONE, .search_border = NONE,
            .search_text = O(0x6B7588), .divider = O(0xD8DEE8),
            .group = O(0x9A6400), .group_note = O(0x7A8496),
            .sel_top = A(0x0B63C1, 0.08), .sel_bottom = A(0x0B63C1, 0.08), .sel_border = A(0x0B63C1, 0.50),
            .sel_glow = NONE, .sel_mark = O(0x0B63C1), .hover = A(0x0B63C1, 0.05),
            .row_name = O(0x141B26), .row_sub = O(0x6B7588), .row_time = O(0x4E596B),
            .tag_fill = NONE, .tag_border = NONE, .tag_text = O(0x4E596B),
            .free_fill = NONE, .free_border = NONE, .free_text = O(0x1F7A4A),
            .tier_fill = NONE, .tier_border = NONE, .tier_text = O(0x5E6E14),
            .paid_fill = NONE, .paid_border = NONE, .paid_text = O(0x9A6400),
            .accent = O(0x0B63C1), .on_accent = O(0xFFFFFF),
            .meter_off = O(0xD0D7E2), .meter_on_top = O(0x0B63C1), .meter_on_bottom = O(0x0B63C1),
            .meter_hot = O(0xD0D7E2), .track = O(0xD0D7E2), .wave_off = O(0xD0D7E2), .wave_on = O(0x0B63C1),
            .mark = A(0x0B63C1, 0.12), .mark_text = O(0x141B26), .done_text = O(0x6B7588),
            .tally = O(0x1F7A4A), .tally_text = O(0xFFFFFF), .tally_glow = NONE,
            .error = O(0xC93748), .warning = O(0x9A6400), .art_top = O(0x0B63C1), .art_bottom = O(0x0B63C1),
            .storage_lib = O(0x0B56A8), .storage_audio = O(0x6538B5), .storage_prep = O(0x8F5B00),
        },
        .faces = {
            {"MartianMono-Narrow400.ttf", FARI_FONT_UI, 400}, {"MartianMono-Narrow500.ttf", FARI_FONT_UI, 500},
            {"MartianMono-Narrow600.ttf", FARI_FONT_UI, 600}, {"MartianMono-Narrow700.ttf", FARI_FONT_UI, 700},
        },
    },
};

const fari_skin *fari_skin_get(fari_skin_id id) {
    return &SKINS[((uint32_t)id < (uint32_t)FARI_SKIN_COUNT) ? id : FARI_SKIN_STUDIO];
}

const char *fari_skin_id_name(fari_skin_id id) {
    return fari_skin_get(id)->id;
}

bool fari_skin_from_name(const char *name, fari_skin_id *out) {
    if (name == NULL || out == NULL) {
        return false;
    }
    for (uint32_t i = 0U; i < (uint32_t)FARI_SKIN_COUNT; ++i) {
        if (strcmp(name, SKINS[i].id) == 0) {
            *out = (fari_skin_id)i;
            return true;
        }
    }
    return false;
}

uint32_t fari_rgba(uint32_t c) {
    uint32_t r = (c >> 24U) & 0xFFU;
    uint32_t g = (c >> 16U) & 0xFFU;
    uint32_t b = (c >> 8U) & 0xFFU;
    uint32_t a = c & 0xFFU;
    return r | (g << 8U) | (b << 16U) | (a << 24U);
}

static uint32_t scale_alpha(uint32_t rgba, float k) {
    float a = (float)(rgba >> 24U) * k;
    if (a > 255.0f) {
        a = 255.0f;
    }
    if (a < 0.0f) {
        a = 0.0f;
    }
    return (rgba & 0x00FFFFFFU) | ((uint32_t)lroundf(a) << 24U);
}

static uint32_t on_colour_for(uint32_t rgba) {
    float r = (float)(rgba & 0xFFU) / 255.0f;
    float g = (float)((rgba >> 8U) & 0xFFU) / 255.0f;
    float b = (float)((rgba >> 16U) & 0xFFU) / 255.0f;
    float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    return (luma > 0.55f) ? 0xFF1C1814U : 0xFFFFFFFFU;
}

void fari_skin_resolve_palette(const fari_skin *skin, bool dark, float opacity, uint32_t accent_override,
                               fari_palette *out) {
    if (out == NULL) {
        return;
    }
    if (skin == NULL) {
        skin = fari_skin_get(FARI_SKIN_STUDIO);
    }
    *out = dark ? skin->dark : skin->light;
    uint32_t *slots = &out->card_top;
    size_t n = sizeof *out / sizeof(uint32_t);
    for (size_t i = 0U; i < n; ++i) {
        slots[i] = fari_rgba(slots[i]);
    }
    float k = (opacity > 0.1f && opacity <= 1.0f) ? opacity : 1.0f;
    out->card_top = scale_alpha(out->card_top, k);
    out->card_bottom = scale_alpha(out->card_bottom, k);
    out->menu_fill = scale_alpha(out->menu_fill, k);
    if (accent_override != 0U) {
        uint32_t acc = accent_override;
        out->accent = acc;
        out->on_accent = on_colour_for(acc);
        out->pri_top = acc;
        out->pri_bottom = acc;
        out->pri_border = acc;
        out->pri_text = out->on_accent;
        out->caret = acc;
        out->chevron = acc;
        out->sw_on = acc;
        out->chip_open_border = acc;
        out->wave_on = acc;
        out->meter_on_top = acc;
        out->meter_on_bottom = acc;
        out->sel_mark = acc;
        out->selection = scale_alpha(acc, 0.30f);
        if (out->pri_glow != 0U) {
            out->pri_glow = scale_alpha(acc, 0.45f);
        }
    }
}

fari_skin_metrics fari_skin_metrics_scaled(const fari_skin_metrics *m, float s) {
    fari_skin_metrics r = *m;
    if (!(s > 0.0f) || !isfinite(s) || fabsf(s - 1.0f) < 0.001f) {
        return r;
    }
    float *lengths[] = {
        &r.card_radius, &r.pad_x, &r.pad_top, &r.pad_bottom, &r.header_h, &r.header_gap, &r.hbtn_pad_x,
        &r.field_radius, &r.field_pad_x, &r.field_pad_y, &r.field_gap, &r.chip_h, &r.chip_radius, &r.chip_pad_x,
        &r.row_gap, &r.btn_h, &r.btn_radius, &r.menu_radius, &r.menu_pad, &r.menu_gap, &r.search_h,
        &r.search_radius, &r.search_gap, &r.group_h, &r.group_gap, &r.row_h, &r.row_radius, &r.row_pad_x,
        &r.row_lead, &r.tag_radius, &r.tag_pad_x, &r.tag_h, &r.pill_w, &r.pill_h, &r.pill_radius, &r.pill_pad_x,
        &r.pill_pad_y, &r.pbtn_h,
    };
    for (size_t i = 0U; i < sizeof lengths / sizeof lengths[0]; ++i) {
        if (*lengths[i] > 0.0f) {
            *lengths[i] *= s;
        }
    }
    r.hbtn_radius = (r.hbtn_radius > 0.0f) ? r.hbtn_radius * s : r.hbtn_radius;
    return r;
}

static void unpack_umber_rgba_f4(uint32_t rgba, float out[4]) {
    out[0] = (float)(rgba & 0xFFU) / 255.0f;
    out[1] = (float)((rgba >> 8U) & 0xFFU) / 255.0f;
    out[2] = (float)((rgba >> 16U) & 0xFFU) / 255.0f;
    out[3] = (float)((rgba >> 24U) & 0xFFU) / 255.0f;
}

void fari_liquid_glass_material(const fari_palette *pal, const fari_skin_metrics *scaled_metrics, uint32_t tint_rgba,
                                float text_scale, bool compact_capsule, uint32_t material_index,
                                umber_material *out_mat, umber_material_placement *out_pl) {
    float ts = (text_scale > 0.0f && isfinite(text_scale)) ? text_scale : 1.0f;
    umber_material mat = umber_default_material();
    mat.transmission = 1.0f;
    mat.frost_space = UMBER_FROST_EXACT;
    mat.light_anchor = UMBER_ANCHOR_ELEMENT;
    mat.flags = UMBER_MATERIAL_FLAG_EXACT | UMBER_MATERIAL_FLAG_ANCHOR_ELEMENT;
    /* Calm diffused interior so text stays effortlessly legible, paired with a crisp refracting rim
     * that bends the captured desktop background inward around the rounded capsule/sheet edge. */
    mat.frost = (compact_capsule ? 6.0f : 8.5f) * ts;
    mat.refraction = (compact_capsule ? 20.0f : 22.0f) * ts;
    mat.rim_band = (compact_capsule ? 14.0f : 15.0f) * ts;
    mat.rim_curve = 0.35f;
    mat.edge_gain = 0.45f;
    mat.rim_scatter = 0.0f;
    mat.rim_softness = 0.0f;
    mat.vivid = 0.50f;
    mat.studio_gain = 0.0f;
    unpack_umber_rgba_f4(tint_rgba, mat.tint);
    if (pal != NULL && scaled_metrics != NULL && scaled_metrics->rim_w > 0.0f && (pal->rim >> 24U) > 0U) {
        unpack_umber_rgba_f4(pal->rim, mat.rim_light_colour);
        unpack_umber_rgba_f4(pal->rim & 0x00FFFFFFU, mat.rim_light_colour2);
        mat.rim_light_width = fmaxf(1.0f, scaled_metrics->rim_w * ts);
        mat.rim_light_angle = scaled_metrics->rim_angle;
        mat.rim_light_tail = scaled_metrics->rim_tail;
    }

    umber_material_placement pl = umber_default_placement(material_index);
    pl.backdrop = UMBER_BACKDROP_SCREEN;
    pl.opacity = 1.0f;

    if (out_mat != NULL) {
        *out_mat = mat;
    }
    if (out_pl != NULL) {
        *out_pl = pl;
    }
}

void fari_liquid_glass_lens(uint32_t tint_rgba, float text_scale, bool compact_capsule, umber_lens *out_lens) {
    if (out_lens == NULL) {
        return;
    }
    float ts = (text_scale > 0.0f && isfinite(text_scale)) ? text_scale : 1.0f;
    umber_lens lens = {
        .deviation = (compact_capsule ? 6.0f : 8.5f) * ts,
        .reach = -(compact_capsule ? 20.0f : 22.0f) * ts,
        .band = (compact_capsule ? 14.0f : 15.0f) * ts,
        .scatter = 0.0f,
        .vivid = 0.50f,
        .opacity = 1.0f,
        .backdrop = UMBER_BACKDROP_SCREEN,
        .rim_curve = 0.35f,
    };
    unpack_umber_rgba_f4(tint_rgba, lens.tint);
    *out_lens = lens;
}

bool fari_liquid_backdrop_covers(int32_t bd_x, int32_t bd_y, uint32_t bd_w, uint32_t bd_h, float panel_x,
                                 float panel_y, float panel_w, float panel_h) {
    if (bd_w == 0U || bd_h == 0U || !(panel_w > 0.0f) || !(panel_h > 0.0f) || !isfinite(panel_x) ||
        !isfinite(panel_y) || !isfinite(panel_w) || !isfinite(panel_h)) {
        return false;
    }
    double x0 = (double)bd_x - 1.0;
    double y0 = (double)bd_y - 1.0;
    double x1 = (double)bd_x + (double)bd_w + 1.0;
    double y1 = (double)bd_y + (double)bd_h + 1.0;
    return (double)panel_x >= x0 && (double)panel_y >= y0 && ((double)panel_x + (double)panel_w) <= x1 &&
           ((double)panel_y + (double)panel_h) <= y1;
}
