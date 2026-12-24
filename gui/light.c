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
static const float BEVEL = 9.0f; /* logical pixels of rim that bend light */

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

static void average_down(fari_light *light) {
    const fari_pixel_box box = light->box;
    const int step = light->soft_step;
    memset(light->soft, 0, (size_t)light->soft_width * (size_t)light->soft_height * CHANNELS * sizeof *light->soft);
    const float *px = light->pixels;
    for (int row = 0; row < box.height; ++row) {
        float *line = light->soft + (size_t)(row / step) * (size_t)light->soft_width * CHANNELS;
        for (int column = 0; column < box.width; ++column) {
            float *cell = line + (size_t)(column / step) * CHANNELS;
            for (int c = 0; c < CHANNELS; ++c) {
                cell[c] += *px++;
            }
        }
    }
    const float share = 1.0f / (float)(step * step);
    for (size_t i = 0; i < (size_t)light->soft_width * (size_t)light->soft_height * CHANNELS; ++i) {
        light->soft[i] *= share;
    }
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

static void gather_emitters(fari_light *light) {
    const fari_pixel_box box = light->box;
    const float area = 1.0f / (light->body.seam_half * light->body.seam_half);
    for (int e = 0; e < FARI_LIGHT_EMITTERS; ++e) {
        int x0 = box.width * e / FARI_LIGHT_EMITTERS;
        int x1 = box.width * (e + 1) / FARI_LIGHT_EMITTERS;
        fari_light_emitter out = {.x = (float)box.x + 0.5f * (float)(x0 + x1)};
        for (int c = 0; c < CHANNELS; ++c) {
            float flux = 0.0f;
            float moment = 0.0f;
            for (int row = 0; row < box.height; ++row) {
                const float *px = light->pixels + ((size_t)row * (size_t)box.width + (size_t)x0) * CHANNELS + c;
                for (int x = x0; x < x1; ++x, px += CHANNELS) {
                    flux += *px;
                    moment += *px * ((float)(box.y + row) + 0.5f);
                }
            }
            out.rgb[c] = flux * area;
            out.y[c] = flux > 0.0f ? moment / flux : light->body.seam_y;
        }
        light->emitters[e] = out;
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
    light->soft_step = (int)lroundf(fmaxf(2.0f, 3.0f * body->density));
    light->soft_width = (light->box.width + light->soft_step - 1) / light->soft_step;
    light->soft_height = (light->box.height + light->soft_step - 1) / light->soft_step;
    size_t sharp = (size_t)light->box.width * (size_t)light->box.height * CHANNELS;
    size_t soft = (size_t)light->soft_width * (size_t)light->soft_height * CHANNELS;
    if (!reserve(light, sharp + soft)) {
        return false;
    }
    light->soft = light->pixels + sharp;
    memset(light->pixels, 0, sharp * sizeof *light->pixels);
    for (int column = 0; column < light->box.width; ++column) {
        solve_column(light, sig, column);
    }
    for (size_t i = 0; i < sharp; ++i) {
        light->pixels[i] *= LIGHT_GAIN;
    }
    average_down(light);
    gather_emitters(light);
    return true;
}

fari_pixel_box fari_light_near_box(const fari_light *light) {
    const fari_glass_body *b = &light->body;
    return clip_to_body(b, 0.0f, 0.0f, b->seam_x + 4.6f * b->seam_half, b->seam_y + 2.4f * b->seam_half);
}

fari_pixel_box fari_light_far_box(const fari_light *light) {
    const fari_glass_body *b = &light->body;
    float width = fminf(b->radius, 40.0f * b->density);
    bool capsule = b->height <= 2.0f * b->radius + b->density;
    float near_end = b->seam_x + 4.6f * b->seam_half;
    if (!capsule || b->width - width <= near_end) {
        return (fari_pixel_box){0};
    }
    return clip_to_body(b, b->width - width, 0.0f, b->width, b->height);
}

typedef struct rim_point {
    float depth;    /* distance inside the outline; negative outside */
    float nx, ny;   /* outward normal */
} rim_point;

static rim_point locate(const fari_glass_body *b, float x, float y) {
    float r = fminf(b->radius, 0.5f * fminf(b->width, b->height));
    float cx = 0.5f * b->width;
    float cy = 0.5f * b->height;
    float qx = fabsf(x - cx) - (cx - r);
    float qy = fabsf(y - cy) - (cy - r);
    float sx = x < cx ? -1.0f : 1.0f;
    float sy = y < cy ? -1.0f : 1.0f;
    if (qx > 0.0f && qy > 0.0f) {
        float len = sqrtf(qx * qx + qy * qy);
        return (rim_point){.depth = r - len, .nx = sx * qx / len, .ny = sy * qy / len};
    }
    if (qx > qy) {
        return (rim_point){.depth = r - qx, .nx = sx};
    }
    return (rim_point){.depth = r - qy, .ny = sy};
}

/* The averaged light at a point of the body, nothing outside the solved box. */
static void sample_soft(const fari_light *light, float x, float y, int c, float *out) {
    const float inv = 1.0f / (float)light->soft_step;
    float u = (x - (float)light->box.x) * inv + 0.5f; /* one cell of margin keeps the index positive */
    float v = (y - (float)light->box.y) * inv + 0.5f;
    if (u < 0.0f || v < 0.0f) {
        return;
    }
    int col = (int)u;
    int row = (int)v;
    float fu = u - (float)col;
    float fv = v - (float)row;
    float weights[2][2] = {{(1.0f - fu) * (1.0f - fv), fu * (1.0f - fv)}, {(1.0f - fu) * fv, fu * fv}};
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int sx = col + dx - 1;
            int sy = row + dy - 1;
            if (sx >= 0 && sy >= 0 && sx < light->soft_width && sy < light->soft_height) {
                size_t at = (size_t)sy * (size_t)light->soft_width + (size_t)sx;
                *out += weights[dy][dx] * light->soft[at * CHANNELS + (size_t)c];
            }
        }
    }
}

/* Light reaching the rim from the whole seam, strongest where the outline faces it. */
static void add_rim_glow(const fari_light *light, float x, float y, rim_point at, float gain, float rgb[CHANNELS]) {
    const float inv = 1.0f / light->body.seam_half;
    for (int e = 0; e < FARI_LIGHT_EMITTERS; ++e) {
        const fari_light_emitter *src = &light->emitters[e];
        float dx = (x - src->x) * inv;
        for (int c = 0; c < CHANNELS; ++c) {
            float dy = (y - src->y[c]) * inv;
            float d2 = dx * dx + dy * dy + 0.02f;
            float facing = dx * at.nx + dy * at.ny;
            if (facing > 0.0f) {
                rgb[c] += gain * src->rgb[c] * facing / (sqrtf(d2) * (0.45f + 0.75f * d2));
            }
        }
    }
}

/* Glass carries a little light to its far end, where the curve turns it back out. */
static void add_carried_light(const fari_light *light, rim_point at, float gain, float rgb[CHANNELS]) {
    if (at.nx <= 0.0f) {
        return;
    }
    for (int c = 0; c < CHANNELS; ++c) {
        float flux = 0.0f;
        float moment = 0.0f;
        for (int e = 0; e < FARI_LIGHT_EMITTERS; ++e) {
            flux += light->emitters[e].rgb[c];
            moment += light->emitters[e].rgb[c] * (light->emitters[e].y[c] - light->body.seam_y);
        }
        float lean = flux > 0.0f ? moment / (flux * light->body.seam_half) : 0.0f;
        rgb[c] += gain * flux * at.nx * at.nx * fmaxf(0.0f, 1.0f + 5.0f * lean * at.ny);
    }
}

static void shade(const fari_light *light, float x, float y, rim_point at, bool far_end, float rgb[CHANNELS]) {
    const fari_glass_body *b = &light->body;
    const float bevel = BEVEL * b->density;
    float bend = at.depth < bevel ? 1.0f - fmaxf(at.depth, 0.0f) / bevel : 0.0f;
    bend *= bend;
    float straight = 1.0f - smooth(0.0f, 0.7f, bend);
    int col = (int)floorf(x) - light->box.x;
    int row = (int)floorf(y) - light->box.y;
    if (col >= 0 && row >= 0 && col < light->box.width && row < light->box.height) {
        const float *px = light->pixels + ((size_t)row * (size_t)light->box.width + (size_t)col) * CHANNELS;
        for (int c = 0; c < CHANNELS; ++c) {
            rgb[c] = px[c] * straight;
        }
    }
    if (bend > 0.0f) {
        /* The rim looks past the pixel beneath it, toward the seam, a little further for red. */
        float throw_px = 1.06f * b->seam_half * bend;
        for (int c = 0; c < CHANNELS; ++c) {
            float reach = throw_px * (1.0f + 0.07f * (1.0f - (float)c));
            float seen = 0.0f;
            sample_soft(light, x - at.nx * reach, y - at.ny * reach, c, &seen);
            rgb[c] += 0.45f * (1.0f - straight) * seen;
        }
        if (bend > 0.15f) {
            add_rim_glow(light, x, y, at, 0.40f * bend * bend, rgb);
        }
        if (far_end) {
            add_carried_light(light, at, 0.10f * bend, rgb);
        }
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

void fari_light_paint(const fari_light *light, fari_pixel_box box, uint8_t *out) {
    const fari_glass_body *b = &light->body;
    const bool far_end = (float)box.x > b->seam_x;
    const float exposure = b->dark ? 1.0f : 1.25f;
    const float bevel = BEVEL * b->density;
    const float lit_x0 = b->seam_x - 1.8f * b->seam_half; /* the spill's reach, wider than the seam */
    const float lit_x1 = b->seam_x + 1.8f * b->seam_half;
    for (int row = 0; row < box.height; ++row) {
        float y = (float)(box.y + row) + 0.5f;
        const bool level_row = y >= b->radius && y <= b->height - b->radius;
        const bool rim_row = y < bevel || y > b->height - bevel;
        for (int column = 0; column < box.width; ++column, out += 4) {
            float x = (float)(box.x + column) + 0.5f;
            memset(out, 0, 4U);
            float inset = level_row ? bevel : fmaxf(bevel, b->radius);
            if (!rim_row && x > lit_x1 && x > inset && x < b->width - inset) {
                continue;
            }
            rim_point at = locate(b, x, y);
            if (at.depth <= -0.5f) {
                continue;
            }
            if (at.depth >= bevel && (x < lit_x0 || x > lit_x1)) {
                continue;
            }
            float rgb[CHANNELS] = {0.0f, 0.0f, 0.0f};
            shade(light, x, y, at, far_end, rgb);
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
            uint8_t a = to_byte(alpha * clamp01(at.depth + 0.5f) * window(b, box, x, y));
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
