#ifndef FARI_GUI_LIGHT_H
#define FARI_GUI_LIGHT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "widgets.h"

/* The Liquid skin's light: three braided contours between two fixed ends, with two translucent sheets
 * hanging between them, lit inside a rounded glass body whose rim bends that light back along its edge.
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

enum {
    FARI_LIGHT_EMITTERS = 4,
};

/* One slice of the seam as seen from far away. */
typedef struct fari_light_emitter {
    float x;
    float y[3]; /* each channel sits at its own height */
    float rgb[3];
} fari_light_emitter;

typedef struct fari_light {
    fari_glass_body body;
    fari_pixel_box box; /* extent of the linear light in PIXELS */
    float *pixels;      /* box.width * box.height * 3 */
    float *soft;        /* the same light averaged over soft_step square pixels, for the rim to look at */
    int soft_width, soft_height, soft_step;
    size_t capacity; /* floats behind PIXELS and SOFT together */
    fari_light_emitter emitters[FARI_LIGHT_EMITTERS];
    float amp;
} fari_light;

void fari_light_deinit(fari_light *light);

/* Computes the light SIG drives inside BODY. False when the body is degenerate or memory runs out. */
bool fari_light_solve(fari_light *light, const fari_glass_body *body, const fari_signal *sig);

/* The part of the body the light reaches directly: the seam, its glow and the rim around both. */
fari_pixel_box fari_light_near_box(const fari_light *light);
/* The end of the body farthest from the seam, where only light carried along the glass arrives. */
fari_pixel_box fari_light_far_box(const fari_light *light);

/* Paints BOX of the solved light into OUT as tightly packed straight RGBA8. */
void fari_light_paint(const fari_light *light, fari_pixel_box box, uint8_t *out);

#endif
