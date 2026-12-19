#ifndef FARI_GUI_WIDGETS_H
#define FARI_GUI_WIDGETS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Sound-reactive player widgets, rendered on the CPU into a small straight-alpha RGBA8 image that the
 * overlay hands to umber as an image command. Each skin draws its own widget with no container. */

enum {
    FARI_SIGNAL_BANDS = 3,
    FARI_SIGNAL_SPECTRUM = 8,
};

typedef enum fari_widget_kind {
    FARI_WIDGET_SPECTRAL = 0, /* white light dispersed through glass: Liquid Glass */
    FARI_WIDGET_VIBRANCY,     /* same optics with an indigo and rose light source: Glass */
    FARI_WIDGET_VU,           /* VU meter with a peak LED: Studio */
    FARI_WIDGET_INK,          /* ink stroke with fading echoes: Reader */
    FARI_WIDGET_BLOCKS,       /* eight-band block spectrum: Console */
} fari_widget_kind;

/* Smoothed audio drive shared by every widget. Inputs are raw 20 ms envelope peaks. */
typedef struct fari_signal {
    float level;                           /* 0..1 after gain riding and sqrt shaping */
    float bands[FARI_SIGNAL_BANDS];        /* low, mid, high, 0..1 */
    float spectrum[FARI_SIGNAL_SPECTRUM];  /* derived eight-band view for block meters */
    float band_open_hi;                    /* smoothed upper (warm) opening amplitude, 0..1 */
    float band_open_lo;                    /* smoothed lower (cool) opening amplitude, 0..1 */
    float band_square;                     /* smoothed superellipse fullness, 0..1 */
    float band_shift_hi;                   /* smoothed upper centre lean, -1..1 */
    float band_shift_lo;                   /* smoothed lower centre lean, -1..1 */
    bool band_ready;                       /* true when band_* fields have been stepped by fari_signal_step */
    float vu;                              /* VU ballistics (300 ms) */
    float peak_hold;                       /* seconds the peak LED stays lit */
    float gain_ref;                        /* slowly decaying reference peak for gain riding */
    float band_ref[FARI_SIGNAL_BANDS];
} fari_signal;

/* Advances the drive by DT seconds toward RAW_LEVEL/RAW_BANDS (attack 45 ms, release 140 ms).
 * Pass active=false while paused or silent to let everything settle back to rest. */
void fari_signal_step(fari_signal *sig, float raw_level, const float raw_bands[FARI_SIGNAL_BANDS], bool active,
                      double t, float dt);
/* True while any drive value is still moving away from rest. */
bool fari_signal_moving(const fari_signal *sig);

typedef struct fari_widget_style {
    uint32_t accent; /* 0xAABBGGRR, as umber colours */
    uint32_t text;
    uint32_t muted;
    uint32_t alert;
    bool dark;       /* false selects the high-exposure light-surface rendering of the light band */
} fari_widget_style;

/* Reusable float scratch for the light-band renderer; grows on demand. */
typedef struct fari_widget_scratch {
    float *buf;
    size_t cap;
} fari_widget_scratch;

void fari_widget_scratch_free(fari_widget_scratch *scratch);

/* Light-band framing (thickness as a fraction of line length; reach and bend in thicknesses) and
 * finish (glare weight, AgX inset). Defaults reproduce a path-traced prism
 * render of the same scene at the widget's framing. */
extern float fari_widget_band_thickness;
extern float fari_widget_band_reach;
extern float fari_widget_band_bend;
extern float fari_widget_band_glow;
extern float fari_widget_band_inset;
extern float fari_widget_band_magnify;
extern float fari_widget_band_exposure;

/* Renders KIND into OUT (W*H straight RGBA8, tightly packed). T is seconds for idle motion. */
bool fari_widget_render(fari_widget_kind kind, const fari_widget_style *style, const fari_signal *sig, double t,
                        int w, int h, fari_widget_scratch *scratch, uint8_t *out);

#endif
