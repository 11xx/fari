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

/* What a column of the seam needs in every frame, whatever the signal does. */
typedef struct light_col_geom {
    float x;
    float end_fade;
    float end_fade_steep;
    float reach_fade;
    float sin_wx;
    float cos_wx;
    float thread_gain;
} light_col_geom;

/* Everything that depends on the glass body alone. It is rebuilt when any part of KEY but the theme changes. */
struct fari_light_cache {
    fari_glass_body key;
    fari_pixel_box paint_box;
    light_col_geom *cols;
    float *col_buf;     /* scratch: one column of each channel */
    float *mask;        /* how much of each painted pixel shows */
    int *row_x0;        /* first and one past the last pixel MASK shows in each row */
    int *row_x1;
    float *spill_x;     /* the pool of light on the lower wall, as a product of both */
    float *spill_y;
    float *thread_prof; /* the resting filament across the rows */
    float crease_ratio;
    float haze_ratio;
    float crease_sharp;
    bool has_spill;
    bool valid;
};

static inline float minf(float a, float b) {
    return a < b ? a : b;
}

static inline float maxf(float a, float b) {
    return a > b ? a : b;
}

static inline float clamp01(float v) {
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
    if (x >= 6.0f) {
        return 1.0f;
    }
    if (x <= -6.0f) {
        return 0.0f;
    }
    return x > 0.0f ? 1.0f / (1.0f + decay(-2.0f * x)) : 1.0f - 1.0f / (1.0f + decay(2.0f * x));
}

static float envelope(float x, float power) {
    float c = cosf(fminf(fabsf(x), 1.0f) * 1.57079633f);
    return c > 0.0f ? powf(c, power) : 0.0f;
}

/* A phase, ready for the angle sum with a column's own. */
typedef struct phase_trig {
    float s;
    float c;
} phase_trig;

/* What the signal sets for a whole frame, for each channel and sheet. */
typedef struct frame_drive {
    const fari_signal *sig;
    float pixel;
    float top;
    float crease_gain_base;
    float sheet_at[CHANNELS][SHEETS];
    phase_trig sheet_a[CHANNELS][SHEETS];
    phase_trig sheet_b[CHANNELS][SHEETS];
    phase_trig crease_top[CHANNELS];
    phase_trig crease_bot[CHANNELS];
} frame_drive;

/* One translucent sheet where it crosses a pixel column, in seam units with y up. */
typedef struct sheet_slice {
    float from, gap; /* contour the sheet hangs from, and the signed way to the next one */
    float low, high; /* sorted edges, never closer than a filament */
    float low_soft, high_soft;
    float flux; /* brightness of the sheet body, already divided by its width */
    float glow, haze; /* halo strengths around the midline */
    float middle, glow_reach;
    float open; /* 0 folded shut, 1 clearly parted */
    bool lit_from_start;
} sheet_slice;

static phase_trig trig_of(float angle) {
    return (phase_trig){.s = sinf(angle), .c = cosf(angle)};
}

static float contour_fast(const light_col_geom *g, float reach, phase_trig p) {
    return g->reach_fade * reach * (g->sin_wx * p.c + g->cos_wx * p.s);
}

/* The highlight slides over each sheet. Its colours land at slightly different places, and their order swaps
 * as the sheet turns over. */
static void init_frame_drive(frame_drive *fd, const fari_glass_body *body, fari_pixel_box box, const fari_signal *sig) {
    const float amp = sig->light_amp;
    const float spread = sig->light_spread;
    float fringe = mix(0.13f, 0.17f, amp) * 1.5f;
    float split = mix(0.05f, 0.27f, amp);
    fd->sig = sig;
    fd->pixel = 1.0f / body->seam_half;
    fd->top = (body->seam_y - ((float)box.y + 0.5f)) * fd->pixel;
    fd->crease_gain_base = 0.16f * (0.25f + amp);
    for (int c = 0; c < CHANNELS; ++c) {
        float hue = 1.0f - (float)c; /* +1 red, 0 green, -1 blue */
        fd->crease_top[c] = trig_of(sig->light_phase + hue * fringe * 0.3f);
        fd->crease_bot[c] = trig_of(sig->light_phase + 2.0f * spread - hue * fringe * 0.3f);
        for (int s = 0; s < SHEETS; ++s) {
            float phase = hue * fringe * (s == 0 ? 1.0f : -1.0f);
            float base = sig->light_phase + (float)s * spread + phase;
            fd->sheet_a[c][s] = trig_of(base);
            fd->sheet_b[c][s] = trig_of(base + spread);
            float turn = sig->light_phase + ((float)s + 0.5f) * spread;
            fd->sheet_at[c][s] = 0.26f * sinf(turn * 0.5f + (float)s * 2.2f) * amp + hue * split * cosf(turn);
        }
    }
}

static sheet_slice slice_sheet(const frame_drive *fd, const light_col_geom *g, int c, int s) {
    const float amp = fd->sig->light_amp;
    float a = contour_fast(g, fd->sig->light_reach[s], fd->sheet_a[c][s]);
    float b = contour_fast(g, fd->sig->light_reach[s + 1], fd->sheet_b[c][s]);
    float gap = b - a;
    float open = smooth(0.0f, 0.05f, fabsf(gap));

    float off = (g->x - fd->sheet_at[c][s]) * (1.0f / 0.38f);
    float highlight = decay(-off * off);
    float power = (0.034f + 0.030f * amp) * g->end_fade +
                  (0.018f * (1.0f - amp) + 0.50f * highlight * (0.16f + 0.90f * amp)) * g->end_fade_steep;

    float crisp = maxf(fd->pixel * 0.75f, 0.0035f + 0.004f * g->end_fade);
    float soft = maxf(fd->pixel * 1.1f, 0.006f + 0.017f * g->end_fade);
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
        .lit_from_start = s == 0,
    };
}

/* Adds VALUE, VALUE * RATIO, ... to DST until it is too faint to see. Four at a time, because a chain of
 * single products would make every row wait for the one before. */
static void add_run(float *dst, int count, int direction, float value, float ratio) {
    const float faint = 2e-4f;
    const float r2 = ratio * ratio;
    const float r4 = r2 * r2;
    float v[4] = {value, value * ratio, value * r2, value * ratio * r2};
    for (; count >= 4 && v[0] > faint; count -= 4, dst += 4 * direction) {
        for (int k = 0; k < 4; ++k) {
            dst[k * direction] += v[k];
            v[k] *= r4;
        }
    }
    for (int k = 0; k < count && k < 4 && v[k] > faint; ++k) {
        dst[k * direction] += v[k];
    }
}

/* Adds GAIN * exp(-|y - CENTRE| * SHARPNESS). Rows are evenly spaced, so each side is a geometric run of
 * RATIO = exp(-step * SHARPNESS). */
static void add_falloff(float *dst, int rows, float top, float step, float centre, float sharpness, float ratio,
                        float gain) {
    if (gain <= 2e-4f) {
        return;
    }
    float at = (top - centre) / step; /* fractional row of the centre */
    int below = at < 0.0f ? 0 : (int)ceilf(at);
    if (below < rows) {
        add_run(dst + below, rows - below, 1, gain * decay(-((float)below - at) * step * sharpness), ratio);
    }
    int above = below - 1 < rows ? below - 1 : rows - 1;
    if (above >= 0) {
        add_run(dst + above, above + 1, -1, gain * decay(-(at - (float)above) * step * sharpness), ratio);
    }
}

static void add_sheet(float *dst, int rows, float top, float step, const sheet_slice *s, float lift, float haze_ratio) {
    add_falloff(dst, rows, top, step, s->middle + lift, s->glow_reach, decay(-step * s->glow_reach), s->glow);
    add_falloff(dst, rows, top, step, s->middle + lift, 1.0f / 0.22f, haze_ratio, s->haze);
    const float tail = 4.0f; /* edge widths until an edge is fully dark */
    float base_y = top - lift;
    float first = (base_y - s->high - tail / s->high_soft) / step;
    float last = (base_y - s->low + tail / s->low_soft) / step;
    int from = first > 0.0f ? (int)first : 0;
    int to = last < (float)rows ? (int)last : rows - 1;
    float inv_gap = 1.0f / s->gap;
    for (int row = from; row <= to; ++row) {
        float y = base_y - (float)row * step;
        float body = edge_step((y - s->low) * s->low_soft) - edge_step((y - s->high) * s->high_soft);
        if (body <= 0.0f) {
            continue;
        }
        float v = clamp01((y - s->from) * inv_gap);
        if (s->lit_from_start) {
            v = 1.0f - v;
        }
        float ramp = v * (0.52f + v * (0.72f - 0.24f * v)); /* v to the 1.3 */
        float lit = mix(0.95f, mix(0.30f, 1.45f, ramp), s->open);
        dst[row] += body * s->flux * lit;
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

static void free_cache(fari_light_cache *cache) {
    if (cache == NULL) {
        return;
    }
    free(cache->cols);
    free(cache->col_buf);
    free(cache->mask);
    free(cache->row_x0);
    free(cache->row_x1);
    free(cache->spill_x);
    free(cache->spill_y);
    free(cache->thread_prof);
    free(cache);
}

void fari_light_deinit(fari_light *light) {
    if (light != NULL) {
        free(light->pixels);
        free_cache(light->cache);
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

static bool geom_matches(const fari_glass_body *a, const fari_glass_body *b) {
    return a->width == b->width && a->height == b->height && a->radius == b->radius && a->seam_x == b->seam_x &&
           a->seam_y == b->seam_y && a->seam_half == b->seam_half && a->density == b->density;
}

static fari_pixel_box compute_paint_box(const fari_glass_body *b) {
    return clip_to_body(b, 0.0f, 0.0f, b->seam_x + 3.2f * b->seam_half, b->seam_y + 2.4f * b->seam_half);
}

static bool ensure_cache(fari_light *light, const fari_glass_body *body, fari_pixel_box solve_box) {
    if (light->cache != NULL && light->cache->valid && geom_matches(&light->cache->key, body)) {
        return true;
    }
    fari_light_cache *c = calloc(1U, sizeof *c);
    if (c == NULL) {
        return false;
    }
    c->key = *body;
    c->paint_box = compute_paint_box(body);
    if (c->paint_box.width <= 0 || c->paint_box.height <= 0) {
        free_cache(c);
        return false;
    }
    size_t sw = (size_t)solve_box.width;
    size_t sh = (size_t)solve_box.height;
    size_t pw = (size_t)c->paint_box.width;
    size_t ph = (size_t)c->paint_box.height;
    c->cols = malloc(sw * sizeof *c->cols);
    c->col_buf = malloc(sh * CHANNELS * sizeof *c->col_buf);
    c->mask = calloc(pw * ph, sizeof *c->mask);
    c->row_x0 = malloc(ph * sizeof *c->row_x0);
    c->row_x1 = malloc(ph * sizeof *c->row_x1);
    c->spill_x = malloc(pw * sizeof *c->spill_x);
    c->spill_y = malloc(ph * sizeof *c->spill_y);
    c->thread_prof = malloc(sh * sizeof *c->thread_prof);
    if (c->cols == NULL || c->col_buf == NULL || c->mask == NULL || c->row_x0 == NULL || c->row_x1 == NULL ||
        c->spill_x == NULL || c->spill_y == NULL || c->thread_prof == NULL) {
        free_cache(c);
        return false;
    }
    float pixel = 1.0f / body->seam_half;
    c->crease_sharp = 1.0f / maxf(0.004f, pixel * 0.6f);
    float thread_sharp = 1.0f / maxf(0.005f, pixel * 0.7f);
    c->crease_ratio = decay(-pixel * c->crease_sharp);
    c->haze_ratio = decay(-pixel * (1.0f / 0.22f));
    float top = (body->seam_y - ((float)solve_box.y + 0.5f)) * pixel;
    for (int row = 0; row < solve_box.height; ++row) {
        float y = top - (float)row * pixel;
        c->thread_prof[row] = decay(-fabsf(y) * thread_sharp);
    }
    for (int col = 0; col < solve_box.width; ++col) {
        float x = ((float)(solve_box.x + col) + 0.5f - body->seam_x) * pixel;
        float ax = fabsf(x);
        c->cols[col] = (light_col_geom){
            .x = x,
            .end_fade = envelope(x, 0.8f),
            .end_fade_steep = envelope(x, 1.5f),
            .reach_fade = envelope(x, 1.55f),
            .sin_wx = sinf(WAVE_NUMBER * x),
            .cos_wx = cosf(WAVE_NUMBER * x),
            .thread_gain = 0.09f * smooth(1.16f, 0.75f, ax) * smooth(0.35f, 0.95f, ax),
        };
    }
    /* Light pools on the lower wall of the glass, so a body whose wall is far away shows no pool. */
    float wall = smooth(1.8f, 1.1f, (body->height - body->seam_y) * pixel);
    c->has_spill = wall > 0.0f;
    for (int col = 0; col < c->paint_box.width; ++col) {
        float x = (float)(c->paint_box.x + col) + 0.5f;
        float across = (x - body->seam_x) * pixel;
        c->spill_x[col] = c->has_spill ? decay(-across * across / 0.60f) : 0.0f;
    }
    for (int row = 0; row < c->paint_box.height; ++row) {
        float y = (float)(c->paint_box.y + row) + 0.5f;
        float down = (y - body->seam_y) * pixel;
        float fall = (down - 0.70f) / 0.34f;
        c->spill_y[row] = c->has_spill ? 0.42f * wall * decay(-fall * fall) : 0.0f;
    }
    /* The spill reaches wider than the seam. */
    const float lit_x0 = body->seam_x - 1.8f * body->seam_half;
    const float lit_x1 = body->seam_x + 1.8f * body->seam_half;
    for (int row = 0; row < c->paint_box.height; ++row) {
        float y = (float)(c->paint_box.y + row) + 0.5f;
        int first = c->paint_box.width;
        int last = 0;
        float *mrow = c->mask + (size_t)row * pw;
        for (int col = 0; col < c->paint_box.width; ++col) {
            float x = (float)(c->paint_box.x + col) + 0.5f;
            if (x < lit_x0 || x > lit_x1) {
                continue;
            }
            float depth = depth_at(body, x, y);
            if (depth <= -0.5f) {
                continue;
            }
            float m = clamp01(depth + 0.5f) * window(body, c->paint_box, x, y);
            if (m <= 0.0f) {
                continue;
            }
            mrow[col] = m;
            if (col < first) {
                first = col;
            }
            last = col + 1;
        }
        c->row_x0[row] = first;
        c->row_x1[row] = last;
    }
    c->valid = true;
    free_cache(light->cache);
    light->cache = c;
    return true;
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
    if (!reserve(light, floats) || !ensure_cache(light, body, light->box)) {
        return false;
    }
    const fari_light_cache *cache = light->cache;
    frame_drive fd;
    init_frame_drive(&fd, body, light->box, sig);
    const int rows = light->box.height;
    const size_t stride = (size_t)light->box.width * CHANNELS;
    float *c0 = cache->col_buf;
    float *c1 = c0 + rows;
    float *c2 = c1 + rows;
    float *lanes[CHANNELS] = {c0, c1, c2};
    for (int col = 0; col < light->box.width; ++col) {
        const light_col_geom *g = &cache->cols[col];
        float crease_gain = fd.crease_gain_base * g->end_fade_steep;
        memset(c0, 0, (size_t)rows * CHANNELS * sizeof *c0);
        for (int c = 0; c < CHANNELS; ++c) {
            float hue = 1.0f - (float)c;
            float lift = hue * 0.007f * g->end_fade;
            float *dst = lanes[c];
            for (int s = 0; s < SHEETS; ++s) {
                sheet_slice sh = slice_sheet(&fd, g, c, s);
                add_sheet(dst, rows, fd.top, fd.pixel, &sh, lift, cache->haze_ratio);
            }
            float ct = contour_fast(g, sig->light_reach[0], fd.crease_top[c]);
            float cb = contour_fast(g, sig->light_reach[2], fd.crease_bot[c]);
            add_falloff(dst, rows, fd.top, fd.pixel, ct + lift, cache->crease_sharp, cache->crease_ratio, crease_gain);
            add_falloff(dst, rows, fd.top, fd.pixel, cb + lift, cache->crease_sharp, cache->crease_ratio,
                        0.6f * crease_gain);
        }
        float tg = g->thread_gain;
        if (tg > 2e-4f) {
            float tg2 = tg * 1.17f;
            const float *tp = cache->thread_prof;
            for (int row = 0; row < rows; ++row) {
                float p = tp[row];
                c0[row] += tg * p;
                c1[row] += tg * p;
                c2[row] += tg2 * p;
            }
        }
        float *out = light->pixels + (size_t)col * CHANNELS;
        for (int row = 0; row < rows; ++row, out += stride) {
            out[0] = c0[row] * LIGHT_GAIN;
            out[1] = c1[row] * LIGHT_GAIN;
            out[2] = c2[row] * LIGHT_GAIN;
        }
    }
    return true;
}

fari_pixel_box fari_light_paint_box(const fari_light *light) {
    if (light->cache != NULL && light->cache->valid && geom_matches(&light->cache->key, &light->body)) {
        return light->cache->paint_box;
    }
    return compute_paint_box(&light->body);
}

/* White light has nothing to stand out against on a pale body, so its colour carries it. Light never
 * darkens what it falls on: colours are lifted to the body's own brightness as they fade. */
static float tone_for_pale_body(float rgb[CHANNELS]) {
    float peak = maxf(rgb[0], maxf(rgb[1], rgb[2]));
    if (peak <= 0.06f) {
        return 0.0f;
    }
    float inv_peak = 1.0f / peak;
    float mean = (rgb[0] + rgb[1] + rgb[2]) * ((1.0f / 3.0f) * inv_peak);
    for (int c = 0; c < CHANNELS; ++c) {
        rgb[c] = clamp01(mean + 1.35f * (rgb[c] * inv_peak - mean));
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

static inline uint8_t to_byte(float v) {
    return (uint8_t)(clamp01(v) * 255.0f + 0.5f);
}

static inline void expose_rgb(float rgb[CHANNELS], float neg_exposure) {
    rgb[0] = 1.0f - decay(rgb[0] * neg_exposure);
    rgb[1] = 1.0f - decay(rgb[1] * neg_exposure);
    rgb[2] = 1.0f - decay(rgb[2] * neg_exposure);
}

void fari_light_paint(const fari_light *light, uint8_t *out) {
    const fari_glass_body *b = &light->body;
    const fari_light_cache *cache = light->cache;
    const fari_pixel_box box = fari_light_paint_box(light);
    if (box.width <= 0 || box.height <= 0 || cache == NULL || !cache->valid) {
        return;
    }
    memset(out, 0, (size_t)box.width * (size_t)box.height * 4U);
    const bool dark = b->dark;
    const float neg_exp = dark ? -1.0f : -1.25f;
    const float min_raw = dark ? 1e-3f : 0.049f; /* fainter light rounds to nothing */
    const float amp_scale = 0.10f + 0.34f * light->amp;
    const int lx0 = light->box.x - box.x;
    const int lx1 = lx0 + light->box.width;
    const int ly0 = light->box.y - box.y;
    const int ly1 = ly0 + light->box.height;
    const size_t pw = (size_t)box.width;
    for (int row = 0; row < box.height; ++row) {
        int c0 = cache->row_x0[row];
        int c1 = cache->row_x1[row];
        if (c0 >= c1) {
            continue;
        }
        const float *mrow = cache->mask + (size_t)row * pw;
        const float *lrow =
            (row >= ly0 && row < ly1) ? light->pixels + (size_t)(row - ly0) * (size_t)light->box.width * CHANNELS : NULL;
        float sy = cache->has_spill ? cache->spill_y[row] * amp_scale : 0.0f;
        uint8_t *dst = out + ((size_t)row * pw + (size_t)c0) * 4U;
        for (int col = c0; col < c1; ++col, dst += 4) {
            float m = mrow[col];
            if (m <= 0.0f) {
                continue;
            }
            float rgb[CHANNELS] = {0.0f, 0.0f, 0.0f};
            if (lrow != NULL && col >= lx0 && col < lx1) {
                const float *px = lrow + (size_t)(col - lx0) * CHANNELS;
                rgb[0] = px[0];
                rgb[1] = px[1];
                rgb[2] = px[2];
            }
            if (sy > 0.0f) {
                float sp = sy * cache->spill_x[col];
                rgb[0] += 0.93f * sp;
                rgb[1] += 0.90f * sp;
                rgb[2] += sp;
            }
            float raw_peak = maxf(rgb[0], maxf(rgb[1], rgb[2]));
            if (raw_peak <= min_raw) {
                continue;
            }
            expose_rgb(rgb, neg_exp);
            float alpha = dark ? maxf(rgb[0], maxf(rgb[1], rgb[2])) : tone_for_pale_body(rgb);
            uint8_t a = to_byte(alpha * m);
            if (a == 0U) {
                continue;
            }
            if (dark) {
                float scale_rgb = 255.0f / alpha;
                dst[0] = (uint8_t)(minf(rgb[0] * scale_rgb, 255.0f) + 0.5f);
                dst[1] = (uint8_t)(minf(rgb[1] * scale_rgb, 255.0f) + 0.5f);
                dst[2] = (uint8_t)(minf(rgb[2] * scale_rgb, 255.0f) + 0.5f);
            } else {
                dst[0] = to_byte(rgb[0]);
                dst[1] = to_byte(rgb[1]);
                dst[2] = to_byte(rgb[2]);
            }
            dst[3] = a;
        }
    }
}
