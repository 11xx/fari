#ifndef FARI_GUI_LIGHT_H
#define FARI_GUI_LIGHT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "widgets.h"

/* The Liquid skin's light: three braided contours between two fixed ends, with two translucent sheets
 * hanging between them, lit inside a rounded glass body. The body's rim is a lens drawn over this light.
 * All lengths are device pixels in the glass body's own frame, origin at its top left. */

typedef struct fari_glass_body {
    float width, height, radius;
    float seam_x, seam_y; /* middle of the seam */
    float seam_half;      /* half the distance between the seam's fixed ends */
    float density;        /* device pixels per logical pixel */
    bool dark;
} fari_glass_body;

typedef struct fari_pixel_box {
    int x, y, width, height;
} fari_pixel_box;

typedef struct fari_light_cache fari_light_cache;

typedef struct fari_light {
    fari_glass_body body;
    fari_pixel_box box; /* extent of the linear light in PIXELS */
    float *pixels;      /* box.width * box.height * 3 */
    size_t capacity;    /* floats behind PIXELS */
    float amp;
    fari_light_cache *cache;
} fari_light;

void fari_light_deinit(fari_light *light);

/* Computes the light SIG drives inside BODY. False when the body is degenerate or memory runs out. */
bool fari_light_solve(fari_light *light, const fari_glass_body *body, const fari_signal *sig);

/* The part of the body that changes with the light: the seam, its glow, and the rim that can see them. */
fari_pixel_box fari_light_paint_box(const fari_light *light);

/* Paints that box into OUT as tightly packed straight RGBA8. */
void fari_light_paint(const fari_light *light, uint8_t *out);

#endif
