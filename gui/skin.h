#ifndef FARI_GUI_SKIN_H
#define FARI_GUI_SKIN_H

/* Compiled-in overlay skins. Each skin is one table entry in skin.c: metrics and type that hold in both
 * modes, plus a light and a dark palette. Colours are written 0xRRGGBBAA and converted to umber's packed
 * RGBA (red in the low byte) when a palette is resolved. */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <umber.h>

typedef enum fari_skin_id {
    FARI_SKIN_STUDIO = 0,
    FARI_SKIN_READER,
    FARI_SKIN_GLASS,
    FARI_SKIN_LIQUID,
    FARI_SKIN_CONSOLE,
    FARI_SKIN_COUNT,
} fari_skin_id;

/* Font roles map to umber font families; system faces keep families below FARI_FAMILY_BASE. */
typedef enum fari_font_role {
    FARI_FONT_UI = 0,
    FARI_FONT_DISPLAY,
    FARI_FONT_TEXT,
    FARI_FONT_COND,
    FARI_FONT_ROLE_COUNT,
} fari_font_role;

enum {
    FARI_FAMILY_BASE = 20,
    FARI_SKIN_MAX_FACES = 12,
};

typedef struct fari_font {
    uint8_t role;
    uint16_t weight;
    float size;
} fari_font;

typedef struct fari_skin_face {
    const char *file;
    uint8_t role;
    uint16_t weight;
} fari_skin_face;

typedef enum fari_header_style {
    FARI_HEADER_WORDMARK = 0, /* wordmark left, text buttons right */
    FARI_HEADER_SHEET,        /* circular close left, centred title, circular action right */
    FARI_HEADER_PROMPT,       /* "fari ~ view" prompt with a hairline under the header */
} fari_header_style;

typedef enum fari_field_style {
    FARI_FIELD_BOX = 0,  /* filled, bordered well */
    FARI_FIELD_RULE,     /* unfilled, a rule underneath */
} fari_field_style;

typedef enum fari_select_style {
    FARI_SELECT_TALLY = 0, /* raised amber-rimmed row, lit dot after the name */
    FARI_SELECT_TINT,      /* tinted row, accent checkmark before the name */
    FARI_SELECT_RAISED,    /* raised translucent row */
    FARI_SELECT_CHECK,     /* leading checkmark column, pressed-row fill for the cursor */
    FARI_SELECT_POINTER,   /* outlined row with a ">" pointer column */
} fari_select_style;

typedef enum fari_tag_style {
    FARI_TAG_OUTLINE = 0,
    FARI_TAG_PILL,
    FARI_TAG_TEXT,
    FARI_TAG_BRACKET,
} fari_tag_style;

typedef enum fari_switch_style {
    FARI_SWITCH_PILL = 0, /* small knob track before the label */
    FARI_SWITCH_IOS,      /* large track after the label */
    FARI_SWITCH_BOX,      /* square checkbox before the label */
} fari_switch_style;

typedef enum fari_player_style {
    FARI_PLAYER_STUDIO = 0, /* tally, LED meter, button row */
    FARI_PLAYER_READER,     /* highlighted sentence, play disc, thin bar */
    FARI_PLAYER_GLASS,      /* play disc, waveform, capsule controls */
    FARI_PLAYER_LIQUID,     /* now-playing capsule with a progress ring */
    FARI_PLAYER_CONSOLE,    /* status line and a key legend */
} fari_player_style;

typedef struct fari_skin_metrics {
    float card_radius;
    float pad_x, pad_top, pad_bottom;
    float header_h, header_gap;
    float hbtn_pad_x, hbtn_radius; /* hbtn_radius < 0 draws capsules */
    float field_radius, field_pad_x, field_pad_y, field_gap;
    float chip_h, chip_radius, chip_pad_x, row_gap;
    float btn_h, btn_radius;
    float menu_radius, menu_pad, menu_gap;
    float search_h, search_radius, search_gap;
    float group_h, group_gap, row_h, row_radius, row_pad_x, row_lead;
    float tag_radius, tag_pad_x, tag_h;
    float pill_w, pill_h, pill_radius, pill_pad_x, pill_pad_y;
    float pbtn_h;
    float border_w;
    float shadow_y, shadow_blur;
    float rim_w;          /* specular rim width; 0 disables */
    float rim_angle;      /* umber degrees */
    float rim_tail;
    uint8_t header;       /* fari_header_style */
    uint8_t field;        /* fari_field_style */
    uint8_t select;       /* fari_select_style */
    uint8_t tag;          /* fari_tag_style */
    uint8_t toggle;       /* fari_switch_style */
    uint8_t player;       /* fari_player_style */
    bool lowercase;       /* control labels in lower case */
    bool kbd_hints;       /* keyboard hints on primary controls */
    bool icons;           /* icon glyphs beside button labels */
    bool group_rules;     /* hairline between provider groups */
    bool translucent;     /* surfaces rely on what is behind the overlay */
} fari_skin_metrics;

typedef struct fari_skin_type {
    fari_font wordmark, hbtn, editor, chip_name, chip_sub, button, button_pri, kbd;
    fari_font search, group, group_note, row_name, row_sub, row_time, tag;
    fari_font pill_label, pill_time, pill_small, pill_reading, title, label;
} fari_skin_type;

/* Every colour a skin draws with, for one mode. */
typedef struct fari_palette {
    uint32_t card_top, card_bottom, card_border, card_hi, card_lo, shadow, rim;
    uint32_t text, text2, text3;
    uint32_t wordmark, wordmark2;
    uint32_t hbtn_fill, hbtn_border, hbtn_text;
    uint32_t field_fill, field_border, field_text, placeholder, caret, selection;
    uint32_t chip_fill, chip_border, chip_open_border, chip_open_ring, chip_open_fill, chip_name, chip_sub, chevron;
    uint32_t sw_track, sw_knob, sw_on;
    uint32_t btn_fill, btn_border, btn_text, btn_hi;
    uint32_t pri_top, pri_bottom, pri_border, pri_text, pri_glow;
    uint32_t menu_fill, search_fill, search_border, search_text, divider;
    uint32_t group, group_note;
    uint32_t sel_top, sel_bottom, sel_border, sel_glow, sel_mark, hover;
    uint32_t row_name, row_sub, row_time;
    uint32_t tag_fill, tag_border, tag_text;
    uint32_t free_fill, free_border, free_text;
    uint32_t tier_fill, tier_border, tier_text;
    uint32_t paid_fill, paid_border, paid_text;
    uint32_t accent, on_accent;
    uint32_t meter_off, meter_on_top, meter_on_bottom, meter_hot;
    uint32_t track, wave_off, wave_on;
    uint32_t mark, mark_text, done_text;
    uint32_t tally, tally_text, tally_glow;
    uint32_t error, warning;
    uint32_t art_top, art_bottom;
    uint32_t storage_lib, storage_audio, storage_prep;
} fari_palette;

typedef struct fari_skin {
    const char *id;
    const char *name;
    const char *short_name;
    const char *speak_label;
    const char *title;
    fari_skin_metrics metrics;
    fari_skin_type type;
    fari_palette light;
    fari_palette dark;
    fari_skin_face faces[FARI_SKIN_MAX_FACES];
} fari_skin;

const fari_skin *fari_skin_get(fari_skin_id id);
const char *fari_skin_id_name(fari_skin_id id);
bool fari_skin_from_name(const char *name, fari_skin_id *out);

/* Resolves the palette for MODE with colours packed for umber, OPACITY scaling every surface alpha and an
 * optional ACCENT override (0 keeps the skin's own primary). */
void fari_skin_resolve_palette(const fari_skin *skin, bool dark, float opacity, uint32_t accent_override,
                               fari_palette *out);
/* Scales every length in METRICS by S (font sizes live in fari_skin_type and scale at draw time). */
fari_skin_metrics fari_skin_metrics_scaled(const fari_skin_metrics *m, float s);
/* Packs 0xRRGGBBAA into umber's red-low RGBA. */
uint32_t fari_rgba(uint32_t rrggbbaa);

/* Builds a transmissive UMBER_MATERIAL + UMBER_BACKDROP_SCREEN placement for Liquid Glass panels. */
void fari_liquid_glass_material(const fari_palette *pal, const fari_skin_metrics *scaled_metrics, uint32_t tint_rgba,
                                float text_scale, bool compact_capsule, uint32_t material_index,
                                umber_material *out_mat, umber_material_placement *out_pl);

/* Builds an optically equivalent UMBER_LENS referencing UMBER_BACKDROP_SCREEN for fast CPU glass shading. */
void fari_liquid_glass_lens(uint32_t tint_rgba, float text_scale, bool compact_capsule, umber_lens *out_lens);

/* Returns true iff output-local logical rect [panel_x, panel_y, panel_w, panel_h] fits within the
 * captured backdrop rect [bd_x, bd_y, bd_w, bd_h] (within 1 logical pixel rounding tolerance). */
bool fari_liquid_backdrop_covers(int32_t bd_x, int32_t bd_y, uint32_t bd_w, uint32_t bd_h, float panel_x,
                                 float panel_y, float panel_w, float panel_h);

#endif
