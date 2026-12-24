#include "light.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    CHANNELS = 3,
    SHEETS = 2,
};

static const float WAVE_NUMBER = 2.35f;
static const float SHEET_FLOOR = 0.022f; /* a folded sheet keeps a filament's thickness */
static const float SHEET_SPREAD = 0.085f;
static const float LIGHT_GAIN = 2.9f;

static float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static float mix(float a, float b, float t) {
    return a + (b - a) * t;
}

static float smooth(float lo, float hi, float x) {
    float t = clamp01((x - lo) / (hi - lo));
    return t * t * (3.0f - 2.0f * t);
}

/* exp(x) for x <= 0 within 0.1 percent, about four times faster than expf. */
static float decay(float x) {
    if (x < -20.0f) {
        return 0.0f;
    }
    float t = x * 1.44269504f + 32.0f;
    int32_t whole = (int32_t)t;
    float f = t - (float)whole;
    float mantissa = 1.0f + f * (0.695139f + f * (0.227645f + f * 0.077216f));
    uint32_t bits = (uint32_t)(whole - 32 + 127) << 23U;
    float power = 0.0f;
    memcpy(&power, &bits, sizeof power);
    return mantissa * power;
}

/* 0 to 1 across an edge at 0, equal to (1 + tanh(x)) / 2. */
static float edge_step(float x) {
    return x > 0.0f ? 1.0f / (1.0f + decay(-2.0f * x)) : 1.0f - 1.0f / (1.0f + decay(2.0f * x));
}

static float envelope(float x, float power) {
    float c = cosf(fminf(fabsf(x), 1.0f) * 1.57079633f);
    return c > 0.0f ? powf(c, power) : 0.0f;
}

/* One translucent sheet where it crosses a pixel column, in seam units with y up. */
typedef struct sheet_slice {
    float from, gap;       /* contour the sheet hangs from, and the signed way to the next one */
    float low, high;       /* sorted edges, never closer than a filament */
    float low_soft, high_soft;
    float flux;            /* brightness of the sheet body, already divided by its width */
    float glow, haze;      /* halo strengths around the midline */
    float middle, glow_reach;
    float open;            /* 0 folded shut, 1 clearly parted */
    bool lit_from_start;
} sheet_slice;

typedef struct column_slice {
    float lift; /* vertical dispersion of this channel */
    sheet_slice sheets[SHEETS];
    float crease_top, crease_bottom, crease_gain;
} column_slice;

typedef struct seam_drive {
    const fari_signal *sig;
    float x;
    float end_fade, end_fade_steep, reach_fade;
    float pixel; /* one device pixel in seam units */
} seam_drive;

static float contour(const seam_drive *in, int index, float phase) {
    return in->reach_fade * in->sig->light_reach[index] *
           sinf(WAVE_NUMBER * in->x + in->sig->light_phase + (float)index * in->sig->light_spread + phase);
}

static sheet_slice slice_sheet(const seam_drive *in, int index, float hue, float fringe, float split) {
    const float amp = in->sig->light_amp;
    const float spread = in->sig->light_spread;
    float phase = hue * fringe * (index == 0 ? 1.0f : -1.0f);
    float a = contour(in, index, phase);
    float b = contour(in, index + 1, phase);
    float gap = b - a;
    float open = smooth(0.0f, 0.05f, fabsf(gap));

    /* One highlight slides over the sheet. Its colours land at slightly different places, and their
     * order swaps as the sheet turns over. */
    float turn = in->sig->light_phase + ((float)index + 0.5f) * spread;
    float at = 0.26f * sinf(turn * 0.5f + (float)index * 2.2f) * amp + hue * split * cosf(turn);
    float off = (in->x - at) / 0.38f;
    float highlight = decay(-off * off);
    float power = (0.034f + 0.030f * amp) * in->end_fade +
                  (0.018f * (1.0f - amp) + 0.50f * highlight * (0.16f + 0.90f * amp)) * in->end_fade_steep;

    float crisp = fmaxf(in->pixel * 0.75f, 0.0035f + 0.004f * in->end_fade);
    float soft = fmaxf(in->pixel * 1.1f, 0.006f + 0.017f * in->end_fade);
    float even = 0.5f * (crisp + soft);
    crisp = mix(even, crisp, open);
    soft = mix(even, soft, open);

    float middle = 0.5f * (a + b);
    float half = 0.5f * sqrtf(gap * gap + SHEET_FLOOR * SHEET_FLOOR);
    bool rising = gap > 0.0f;
    return (sheet_slice){
        .from = a,
        .gap = gap + (rising ? 1e-4f : -1e-4f),
        .low = middle - half,
        .high = middle + half,
        .low_soft = 1.0f / (rising ? crisp : soft),
        .high_soft = 1.0f / (rising ? soft : crisp),
        .flux = power / (2.0f * half + SHEET_SPREAD),
        .glow = 0.34f * power,
        .haze = 0.055f * power,
        .middle = middle,
        .glow_reach = 1.0f / (0.045f + 0.45f * fabsf(gap)),
        .open = open,
        .lit_from_start = index == 0,
    };
}

static column_slice slice_column(const seam_drive *in, int channel) {
    const float amp = in->sig->light_amp;
    float hue = 1.0f - (float)channel; /* +1 red, 0 green, -1 blue */
    float fringe = mix(0.13f, 0.17f, amp) * 1.5f;
    float split = mix(0.05f, 0.27f, amp);
    column_slice col = {
        .lift = hue * 0.007f * in->end_fade,
        .crease_top = contour(in, 0, hue * fringe * 0.3f),
        .crease_bottom = contour(in, 2, -hue * fringe * 0.3f),
        .crease_gain = 0.16f * in->end_fade_steep * (0.25f + amp),
    };
    for (int s = 0; s < SHEETS; ++s) {
        col.sheets[s] = slice_sheet(in, s, hue, fringe, split);
    }
    return col;
}

/* One channel of one pixel column. Row R sits at y = TOP - R * STEP in seam units. */
typedef struct lane {
    float *pixels;
    size_t stride;
    int rows;
    float top, step;
} lane;

/* Adds GAIN * exp(-|y - CENTRE| * SHARPNESS). Rows are evenly spaced, so each side is a geometric run. */
static void add_falloff(const lane *l, float centre, float sharpness, float gain) {
    const float faint = 2e-4f;
    if (gain <= faint) {
        return;
    }
    float at = (l->top - centre) / l->step; /* fractional row of the centre */
    int below = at < 0.0f ? 0 : (int)ceilf(at);
    float ratio = decay(-l->step * sharpness);
    float value = gain * decay(-((float)below - at) * l->step * sharpness);
    for (int row = below; row < l->rows && value > faint; ++row, value *= ratio) {
        l->pixels[(size_t)row * l->stride] += value;
    }
    int above = below - 1 < l->rows ? below - 1 : l->rows - 1;
    value = gain * decay(-(at - (float)above) * l->step * sharpness);
    for (int row = above; row >= 0 && value > faint; --row, value *= ratio) {
        l->pixels[(size_t)row * l->stride] += value;
    }
}

static void add_sheet(const lane *l, const sheet_slice *s, float lift) {
    add_falloff(l, s->middle + lift, s->glow_reach, s->glow);
    add_falloff(l, s->middle + lift, 1.0f / 0.22f, s->haze);
    const float tail = 4.0f; /* edge widths until an edge is fully dark */
    float first = (l->top - lift - s->high - tail / s->high_soft) / l->step;
    float last = (l->top - lift - s->low + tail / s->low_soft) / l->step;
    int from = first > 0.0f ? (int)first : 0;
    int to = last < (float)l->rows ? (int)last : l->rows - 1;
    for (int row = from; row <= to; ++row) {
        float y = l->top - lift - (float)row * l->step;
        float body = edge_step((y - s->low) * s->low_soft) - edge_step((y - s->high) * s->high_soft);
        float v = clamp01((y - s->from) / s->gap);
        if (s->lit_from_start) {
            v = 1.0f - v;
        }
        float ramp = v * (0.52f + v * (0.72f - 0.24f * v)); /* v to the 1.3 */
        float lit = mix(0.95f, mix(0.30f, 1.45f, ramp), s->open);
        l->pixels[(size_t)row * l->stride] += fmaxf(body, 0.0f) * s->flux * lit;
    }
}

static bool reserve(fari_light *light, size_t floats) {
    if (floats <= light->capacity) {
        return true;
    }
    float *grown = realloc(light->pixels, floats * sizeof *grown);
    if (grown == NULL) {
        return false;
    }
    light->pixels = grown;
    light->capacity = floats;
    return true;
}

void fari_light_deinit(fari_light *light) {
    if (light != NULL) {
        free(light->pixels);
        *light = (fari_light){0};
    }
}

static fari_pixel_box clip_to_body(const fari_glass_body *body, float x0, float y0, float x1, float y1) {
    int left = (int)floorf(fmaxf(x0, 0.0f));
    int top = (int)floorf(fmaxf(y0, 0.0f));
    int right = (int)ceilf(fminf(x1, body->width));
    int bottom = (int)ceilf(fminf(y1, body->height));
    return (fari_pixel_box){
        .x = left,
        .y = top,
        .width = right > left ? right - left : 0,
        .height = bottom > top ? bottom - top : 0,
    };
}

static void solve_column(fari_light *light, const fari_signal *sig, int column) {
    const fari_glass_body *body = &light->body;
    const fari_pixel_box box = light->box;
    float x = ((float)(box.x + column) + 0.5f - body->seam_x) / body->seam_half;
    seam_drive in = {
        .sig = sig,
        .x = x,
        .end_fade = envelope(x, 0.8f),
        .end_fade_steep = envelope(x, 1.5f),
        .reach_fade = envelope(x, 1.55f),
        .pixel = 1.0f / body->seam_half,
    };
    float crease_sharp = 1.0f / fmaxf(0.004f, in.pixel * 0.6f);
    float thread_sharp = 1.0f / fmaxf(0.005f, in.pixel * 0.7f);
    float thread_gain = 0.09f * smooth(1.16f, 0.75f, fabsf(x)) * smooth(0.35f, 0.95f, fabsf(x));
    for (int c = 0; c < CHANNELS; ++c) {
        column_slice col = slice_column(&in, c);
        lane l = {
            .pixels = light->pixels + (size_t)column * CHANNELS + (size_t)c,
            .stride = (size_t)box.width * CHANNELS,
            .rows = box.height,
            .top = (body->seam_y - ((float)box.y + 0.5f)) * in.pixel,
            .step = in.pixel,
        };
        for (int s = 0; s < SHEETS; ++s) {
            add_sheet(&l, &col.sheets[s], col.lift);
        }
        add_falloff(&l, col.crease_top + col.lift, crease_sharp, col.crease_gain);
        add_falloff(&l, col.crease_bottom + col.lift, crease_sharp, 0.6f * col.crease_gain);
        add_falloff(&l, 0.0f, thread_sharp, thread_gain * (c == 2 ? 1.17f : 1.0f));
    }
}

bool fari_light_solve(fari_light *light, const fari_glass_body *body, const fari_signal *sig) {
    if (light == NULL || body == NULL || sig == NULL || !(body->width >= 8.0f) || !(body->height >= 8.0f) ||
        !(body->seam_half >= 4.0f) || !(body->density > 0.0f)) {
        return false;
    }
    light->body = *body;
    light->amp = sig->light_amp;
    float reach_x = 1.2f * body->seam_half;
    float reach_y = 1.05f * body->seam_half;
    light->box = clip_to_body(body, body->seam_x - reach_x, body->seam_y - reach_y, body->seam_x + reach_x,
                              body->seam_y + reach_y);
    if (light->box.width <= 0 || light->box.height <= 0) {
        return false;
    }
    size_t floats = (size_t)light->box.width * (size_t)light->box.height * CHANNELS;
    if (!reserve(light, floats)) {
        return false;
    }
    memset(light->pixels, 0, floats * sizeof *light->pixels);
    for (int column = 0; column < light->box.width; ++column) {
        solve_column(light, sig, column);
    }
    for (size_t i = 0; i < floats; ++i) {
        light->pixels[i] *= LIGHT_GAIN;
    }
    return true;
}

fari_pixel_box fari_light_paint_box(const fari_light *light) {
    const fari_glass_body *b = &light->body;
    return clip_to_body(b, 0.0f, 0.0f, b->seam_x + 3.2f * b->seam_half, b->seam_y + 2.4f * b->seam_half);
}

/* Distance inside the outline, negative outside. */
static float depth_at(const fari_glass_body *b, float x, float y) {
    float r = fminf(b->radius, 0.5f * fminf(b->width, b->height));
    float qx = fabsf(x - 0.5f * b->width) - (0.5f * b->width - r);
    float qy = fabsf(y - 0.5f * b->height) - (0.5f * b->height - r);
    if (qx > 0.0f && qy > 0.0f) {
        return r - sqrtf(qx * qx + qy * qy);
    }
    return r - fmaxf(qx, qy);
}

static void shade(const fari_light *light, float x, float y, float rgb[CHANNELS]) {
    const fari_glass_body *b = &light->body;
    int col = (int)floorf(x) - light->box.x;
    int row = (int)floorf(y) - light->box.y;
    if (col >= 0 && row >= 0 && col < light->box.width && row < light->box.height) {
        const float *px = light->pixels + ((size_t)row * (size_t)light->box.width + (size_t)col) * CHANNELS;
        memcpy(rgb, px, CHANNELS * sizeof *rgb);
    }
    /* Light pools on the lower wall of the glass, so a body whose wall is far away shows no pool. */
    float wall = smooth(1.8f, 1.1f, (b->height - b->seam_y) / b->seam_half);
    if (wall <= 0.0f) {
        return;
    }
    float down = (y - b->seam_y) / b->seam_half;
    float across = (x - b->seam_x) / b->seam_half;
    float fall = (down - 0.70f) / 0.34f;
    float spill = 0.42f * wall * (0.10f + 0.34f * light->amp) * decay(-fall * fall - across * across / 0.60f);
    rgb[0] += 0.93f * spill;
    rgb[1] += 0.90f * spill;
    rgb[2] += spill;
}

/* White light has nothing to stand out against on a pale body, so its colour carries it. Light never
 * darkens what it falls on: colours are lifted to the body's own brightness as they fade. */
static float tone_for_pale_body(float rgb[CHANNELS]) {
    float peak = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
    if (peak <= 0.06f) {
        return 0.0f;
    }
    float mean = (rgb[0] + rgb[1] + rgb[2]) / (3.0f * peak);
    for (int c = 0; c < CHANNELS; ++c) {
        rgb[c] = clamp01(mean + 1.35f * (rgb[c] / peak - mean));
    }
    float strength = smooth(0.06f, 0.55f, peak);
    float luma = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
    float floor_luma = mix(0.86f, 0.52f, strength);
    if (luma < floor_luma) {
        float lift = (floor_luma - luma) / (1.0f - luma);
        for (int c = 0; c < CHANNELS; ++c) {
            rgb[c] = mix(rgb[c], 1.0f, lift);
        }
    }
    return powf(peak, 0.8f) * strength;
}

static uint8_t to_byte(float v) {
    return (uint8_t)(clamp01(v) * 255.0f + 0.5f);
}

/* Fades the box edges that cut through the body, so the painted region leaves no seam. */
static float window(const fari_glass_body *b, fari_pixel_box box, float x, float y) {
    const float fade = 28.0f * b->density;
    float k = 1.0f;
    if (box.x > 0) {
        k *= smooth(0.0f, fade, x - (float)box.x);
    }
    if ((float)(box.x + box.width) < b->width) {
        k *= smooth(0.0f, fade, (float)(box.x + box.width) - x);
    }
    if ((float)(box.y + box.height) < b->height) {
        k *= smooth(0.0f, fade, (float)(box.y + box.height) - y);
    }
    return k;
}

void fari_light_paint(const fari_light *light, uint8_t *out) {
    const fari_glass_body *b = &light->body;
    const fari_pixel_box box = fari_light_paint_box(light);
    const float exposure = b->dark ? 1.0f : 1.25f;
    const float lit_x0 = b->seam_x - 1.8f * b->seam_half; /* the spill's reach, wider than the seam */
    const float lit_x1 = b->seam_x + 1.8f * b->seam_half;
    for (int row = 0; row < box.height; ++row) {
        float y = (float)(box.y + row) + 0.5f;
        for (int column = 0; column < box.width; ++column, out += 4) {
            float x = (float)(box.x + column) + 0.5f;
            memset(out, 0, 4U);
            if (x < lit_x0 || x > lit_x1) {
                continue;
            }
            float depth = depth_at(b, x, y);
            if (depth <= -0.5f) {
                continue;
            }
            float rgb[CHANNELS] = {0.0f, 0.0f, 0.0f};
            shade(light, x, y, rgb);
            for (int c = 0; c < CHANNELS; ++c) {
                rgb[c] = 1.0f - decay(-rgb[c] * exposure);
            }
            float alpha = 0.0f;
            if (b->dark) {
                alpha = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
                for (int c = 0; c < CHANNELS && alpha > 0.0f; ++c) {
                    rgb[c] /= alpha;
                }
            } else {
                alpha = tone_for_pale_body(rgb);
            }
            uint8_t a = to_byte(alpha * clamp01(depth + 0.5f) * window(b, box, x, y));
            if (a == 0U) {
                continue;
            }
            out[0] = to_byte(rgb[0]);
            out[1] = to_byte(rgb[1]);
            out[2] = to_byte(rgb[2]);
            out[3] = a;
        }
    }
}
