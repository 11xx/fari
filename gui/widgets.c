#include "widgets.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------- signal ---------- */

static float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static float smoothstep01(float edge0, float edge1, float x) {
    float t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

static float clamp_sym(float v) {
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

static float approach_ar(float cur, float target, float dt, float tau_atk, float tau_rel) {
    float tau = target > cur ? tau_atk : tau_rel;
    return cur + (target - cur) * (1.0f - expf(-dt / tau));
}

static float approach_sym(float cur, float target, float dt, float tau) {
    return cur + (target - cur) * (1.0f - expf(-dt / tau));
}

static float approach(float cur, float target, float dt) {
    return approach_ar(cur, target, dt, 0.045f, 0.14f);
}

void fari_signal_step(fari_signal *sig, float raw_level, const float raw_bands[FARI_SIGNAL_BANDS], bool active,
                      double t, float dt) {
    if (sig == NULL) {
        return;
    }
    if (!(dt > 0.0f) || dt > 0.25f) {
        dt = (dt > 0.25f) ? 0.25f : 0.0f;
    }
    float lv = active ? fmaxf(0.0f, raw_level) : 0.0f;
    /* Gain riding: speech peaks vary by voice and route, so drive is relative to a reference peak
     * that follows rises at once and decays over a few seconds. */
    sig->gain_ref = fmaxf(fmaxf(lv, 0.08f), sig->gain_ref * expf(-dt / 3.0f));
    float lv_norm = active ? clamp01(lv / sig->gain_ref) : 0.0f;
    float target = active ? sqrtf(lv_norm) : 0.0f;
    sig->level = approach(sig->level, target, dt);
    float bn[FARI_SIGNAL_BANDS] = {0.0f, 0.0f, 0.0f};
    float braw[FARI_SIGNAL_BANDS] = {0.0f, 0.0f, 0.0f};
    float bsum = 1e-5f;
    for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
        float b = (active && raw_bands != NULL) ? fmaxf(0.0f, raw_bands[k]) : 0.0f;
        braw[k] = b;
        bsum += b;
        sig->band_ref[k] = fmaxf(fmaxf(b, 0.04f), sig->band_ref[k] * expf(-dt / 3.0f));
        bn[k] = active ? clamp01(b / sig->band_ref[k]) : 0.0f;
        float bt = active ? sqrtf(bn[k]) * target : 0.0f;
        sig->bands[k] = approach(sig->bands[k], bt, dt);
    }
    /* Single continuous opening drive: amplitudes respond promptly to syllables while shape
     * fullness (superellipse exponent) and horizontal centre lean evolve on 180-280 ms time constants. */
    float dyn = active ? powf(clamp01((lv_norm - 0.02f) / 0.98f), 0.65f) : 0.0f;
    float p0 = braw[0] / bsum;
    float p1 = braw[1] / bsum;
    float p2 = braw[2] / bsum;
    float flatness = active ? clamp01(3.0f * cbrtf(fmaxf(0.0f, p0 * p1 * p2))) : 0.0f;
    float lm_bn = 0.55f * fmaxf(0.90f * bn[0], 0.90f * bn[1]) + 0.45f * (0.55f * bn[0] + 0.45f * bn[1]);
    float lm_sh = clamp01((p0 + p1) * 1.40f);
    float hi_sh = clamp01((0.18f * p1 + p2) * 2.10f);
    float open_hi_t = active ? dyn * clamp01(lm_bn * (0.24f + 0.88f * lm_sh)) : 0.0f;
    float open_lo_t = active ? dyn * clamp01((0.15f * bn[1] + 0.85f * bn[2]) * (0.22f + 0.92f * hi_sh)) : 0.0f;
    float square_t = active ? clamp01(powf(dyn, 1.35f) * (0.35f + 0.70f * flatness)) : 0.0f;
    float shift_hi_t = active ? clamp_sym((p1 - p0) / (p0 + p1 + 0.08f)) * dyn : 0.0f;
    float shift_lo_t = active ? clamp_sym((p2 - p0) / (p0 + p2 + 0.08f)) * dyn : 0.0f;
    sig->band_open_hi = approach_ar(sig->band_open_hi, open_hi_t, dt, 0.055f, 0.190f);
    sig->band_open_lo = approach_ar(sig->band_open_lo, open_lo_t, dt, 0.045f, 0.170f);
    sig->band_square = approach_ar(sig->band_square, square_t, dt, 0.180f, 0.280f);
    sig->band_shift_hi = approach_sym(sig->band_shift_hi, shift_hi_t, dt, 0.210f);
    sig->band_shift_lo = approach_sym(sig->band_shift_lo, shift_lo_t, dt, 0.230f);
    sig->band_ready = true;
    for (int i = 0; i < FARI_SIGNAL_SPECTRUM; ++i) {
        float pos = (float)i / (float)(FARI_SIGNAL_SPECTRUM - 1) * 2.0f;
        int lo = (int)pos;
        if (lo > 1) {
            lo = 1;
        }
        float f = pos - (float)lo;
        float base = sig->bands[lo] * (1.0f - f) + sig->bands[lo + 1] * f;
        float shimmer = 0.55f + 0.45f * sinf((float)t * (1.3f + 0.61f * (float)i) + 1.9f * (float)i);
        sig->spectrum[i] = approach(sig->spectrum[i], active ? base * shimmer : 0.0f, dt);
    }
    sig->vu += (sig->level * 0.95f - sig->vu) * (1.0f - expf(-dt / 0.3f));
    if (active && sig->level > 0.8f) {
        sig->peak_hold = 0.6f;
    }
    sig->peak_hold = fmaxf(0.0f, sig->peak_hold - dt);
    if (!active) {
        if (sig->level < 0.003f) {
            sig->level = 0.0f;
        }
        for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
            if (sig->bands[k] < 0.003f) {
                sig->bands[k] = 0.0f;
            }
        }
        if (sig->band_open_hi < 0.003f) {
            sig->band_open_hi = 0.0f;
        }
        if (sig->band_open_lo < 0.003f) {
            sig->band_open_lo = 0.0f;
        }
        if (sig->band_square < 0.003f) {
            sig->band_square = 0.0f;
        }
        if (fabsf(sig->band_shift_hi) < 0.003f) {
            sig->band_shift_hi = 0.0f;
        }
        if (fabsf(sig->band_shift_lo) < 0.003f) {
            sig->band_shift_lo = 0.0f;
        }
        for (int i = 0; i < FARI_SIGNAL_SPECTRUM; ++i) {
            if (sig->spectrum[i] < 0.003f) {
                sig->spectrum[i] = 0.0f;
            }
        }
        if (sig->vu < 0.004f) {
            sig->vu = 0.0f;
        }
    }
}

bool fari_signal_moving(const fari_signal *sig) {
    if (sig == NULL) {
        return false;
    }
    float mx = fmaxf(sig->level, fmaxf(sig->vu, sig->peak_hold));
    mx = fmaxf(mx, fmaxf(sig->band_open_hi, sig->band_open_lo));
    for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
        mx = fmaxf(mx, sig->bands[k]);
    }
    for (int i = 0; i < FARI_SIGNAL_SPECTRUM; ++i) {
        mx = fmaxf(mx, sig->spectrum[i]);
    }
    return mx > 0.003f;
}

void fari_widget_scratch_free(fari_widget_scratch *scratch) {
    if (scratch != NULL) {
        free(scratch->buf);
        scratch->buf = NULL;
        scratch->cap = 0U;
    }
}

static float *scratch_get(fari_widget_scratch *scratch, size_t n) {
    if (scratch->cap < n) {
        float *grown = realloc(scratch->buf, n * sizeof *grown);
        if (grown == NULL) {
            return NULL;
        }
        scratch->buf = grown;
        scratch->cap = n;
    }
    return scratch->buf;
}

static void unpack_rgb(uint32_t c, float out[3]) {
    out[0] = (float)(c & 0xFFU) / 255.0f;
    out[1] = (float)((c >> 8U) & 0xFFU) / 255.0f;
    out[2] = (float)((c >> 16U) & 0xFFU) / 255.0f;
}

static uint8_t to_u8(float v) {
    return (uint8_t)lroundf(clamp01(v) * 255.0f);
}

/* ---------- light band: colour science and optics ---------- */

enum {
    SPEC_BINS = 16,  /* 400..700 nm in 20 nm steps */
    DEEP_BINS = 6,   /* 375/385/395 nm and 690/715/740 nm */
};

typedef struct band_tables {
    bool ready;
    float rgb[SPEC_BINS][3];      /* CIE-integrated, normalised so the coincident sum is white */
    float vib_rgb[SPEC_BINS][3];  /* indigo and rose light source */
    float dn[SPEC_BINS];          /* dispersion, 0 at 550 nm, 1 at 400 nm */
    float deep_rgb[DEEP_BINS][3];
    float deep_dn[DEEP_BINS];
    bool extreme[SPEC_BINS];      /* bins >= 620 nm or <= 450 nm */
} band_tables;

static band_tables g_tables;

static double lobe(double l, double mu, double s1, double s2) {
    double t = (l - mu) / (l < mu ? s1 : s2);
    return exp(-0.5 * t * t);
}

/* CIE 1931 2 degree colour matching, multi-lobe fit by Wyman, Sloan and Shirley (2013), in linear sRGB. */
static void spectral_rgb(double l, double out[3]) {
    double X = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) -
               0.065 * lobe(l, 501.1, 20.4, 26.2);
    double Y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
    double Z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
    out[0] = 3.2406 * X - 1.5372 * Y - 0.4986 * Z;
    out[1] = -0.9689 * X + 1.8758 * Y + 0.0415 * Z;
    out[2] = 0.0557 * X - 0.2040 * Y + 1.0570 * Z;
}

/* Dense flint against a crown wedge cancelling at 550 nm (a direct-vision pair), with balanced
 * dispersion on both sides of 550 nm so amber (590-610 nm) and cyan-blue (470-495 nm) separate
 * cleanly between the white core and the red/violet outer fringes. */
static double flint_n(double l) {
    double n0 = 1.70 + 260000.0 / (l * l);
    double span = (1.70 + 260000.0 / (400.0 * 400.0)) - (1.70 + 260000.0 / (700.0 * 700.0));
    double warm = fmax(0.0, (l - 550.0) / 150.0);
    double cool_mid = fmax(0.0, (550.0 - l) / 150.0);
    double cool_end = fmax(0.0, (455.0 - l) / 55.0);
    return n0 + 0.24 * span * pow(cool_mid, 1.25) + 0.22 * span * pow(cool_end, 1.50) -
           0.84 * span * pow(warm, 1.32);
}

static double crown_n(double l) {
    return 1.50 + 4000.0 / (l * l);
}

static double deviation(double l) {
    double k = (flint_n(550.0) - 1.0) / (crown_n(550.0) - 1.0);
    return (flint_n(l) - 1.0) - k * (crown_n(l) - 1.0);
}

static void build_tables(void) {
    if (g_tables.ready) {
        return;
    }
    double sum[3] = {0.0, 0.0, 0.0};
    double vsum[3] = {0.0, 0.0, 0.0};
    double raw[SPEC_BINS][3];
    double lw[SPEC_BINS];
    double vw[SPEC_BINS];
    double d400 = deviation(400.0);
    for (int b = 0; b < SPEC_BINS; ++b) {
        double c = 400.0 + 20.0 * (double)b;
        double acc[3] = {0.0, 0.0, 0.0};
        for (double l = c - 10.0; l <= c + 10.0 + 1e-6; l += 2.5) {
            double rgb[3];
            spectral_rgb(l, rgb);
            for (int k = 0; k < 3; ++k) {
                acc[k] += rgb[k];
            }
        }
        /* Spectral power shaping: Liquid trims the pure 540 nm green spike so its green energy
         * rides with cyan-cerulean (476 nm) and warm amber-coral (598 nm), staying neutral white
         * when coincident while fanning into red, amber, white, cyan and violet when dispersed.
         * Glass keeps its indigo/rose source free of green mud with cerulean and coral shoulders. */
        lw[b] = 0.06 + 2.35 * lobe(c, 476.0, 20.0, 15.0) + 2.25 * lobe(c, 598.0, 16.0, 22.0) +
                0.85 * lobe(c, 418.0, 20.0, 20.0) + 0.90 * lobe(c, 652.0, 24.0, 28.0);
        vw[b] = 0.02 + 1.05 * lobe(c, 434.0, 16.0, 18.0) + 0.68 * lobe(c, 476.0, 16.0, 14.0) +
                0.60 * lobe(c, 596.0, 14.0, 18.0) + 0.68 * lobe(c, 640.0, 22.0, 28.0);
        for (int k = 0; k < 3; ++k) {
            raw[b][k] = fmax(0.0, acc[k]);
            sum[k] += raw[b][k] * lw[b];
            vsum[k] += raw[b][k] * vw[b];
        }
        g_tables.dn[b] = (float)(deviation(c) / d400);
        g_tables.extreme[b] = (c >= 620.0) || (c <= 450.0);
    }
    double vmax = fmax(vsum[0], fmax(vsum[1], vsum[2]));
    for (int b = 0; b < SPEC_BINS; ++b) {
        for (int k = 0; k < 3; ++k) {
            g_tables.rgb[b][k] = (float)(raw[b][k] * lw[b] / sum[k]);
            g_tables.vib_rgb[b][k] = (float)(raw[b][k] * vw[b] / vmax);
        }
    }
    static const double deep_l[DEEP_BINS] = {375.0, 385.0, 395.0, 690.0, 715.0, 740.0};
    static const float deep_c[DEEP_BINS][3] = {
        {0.45f * 0.45f, 0.0f, 0.45f}, {0.45f * 0.7f, 0.0f, 0.7f}, {0.45f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f},           {0.7f, 0.0f, 0.0f},         {0.45f, 0.0f, 0.0f},
    };
    for (int i = 0; i < DEEP_BINS; ++i) {
        memcpy(g_tables.deep_rgb[i], deep_c[i], sizeof deep_c[i]);
        g_tables.deep_dn[i] = (float)(deviation(deep_l[i]) / d400);
    }
    g_tables.ready = true;
}

/* AgX view transform (Blender's default), polynomial fit after Benjamin Wrensch. */
static float agx_curve(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

static void agx(const float in[3], bool punchy, float out[3]) {
    static const float m[3][3] = {
        {0.842479062253094f, 0.0784335999999992f, 0.0792237451477643f},
        {0.0423282422610123f, 0.878468636469772f, 0.0791661274605434f},
        {0.0423756549057051f, 0.0784336f, 0.879142973793104f},
    };
    static const float mi[3][3] = {
        {1.19687900512017f, -0.0980208811401368f, -0.0990297440797205f},
        {-0.0528968517574562f, 1.15190312990417f, -0.0989611768448433f},
        {-0.0529716355144438f, -0.0980434501171241f, 1.15107367264116f},
    };
    const float min_ev = -12.47393f;
    const float max_ev = 4.026069f;
    float v[3];
    for (int r = 0; r < 3; ++r) {
        float x = m[r][0] * in[0] + m[r][1] * in[1] + m[r][2] * in[2];
        float ev = log2f(fmaxf(x, 1e-10f));
        ev = fminf(fmaxf(ev, min_ev), max_ev);
        v[r] = agx_curve((ev - min_ev) / (max_ev - min_ev));
    }
    if (punchy) {
        for (int r = 0; r < 3; ++r) {
            v[r] = powf(fmaxf(v[r], 0.0f), 1.35f);
        }
        float luma = 0.2126f * v[0] + 0.7152f * v[1] + 0.0722f * v[2];
        for (int r = 0; r < 3; ++r) {
            v[r] = luma + 1.4f * (v[r] - luma);
        }
    }
    for (int r = 0; r < 3; ++r) {
        out[r] = clamp01(mi[r][0] * v[0] + mi[r][1] * v[1] + mi[r][2] * v[2]);
    }
}

/* Separable Gaussian along one axis of an interleaved 3-channel image. */
static void blur3(float *img, int w, int h, float sigma, bool vertical, float *tmp) {
    if (!(sigma > 0.25f)) {
        return;
    }
    int r = (int)ceilf(2.5f * sigma);
    if (r > 48) {
        r = 48;
    }
    float k[97];
    float ks = 0.0f;
    for (int i = -r; i <= r; ++i) {
        k[i + r] = expf(-0.5f * ((float)i / sigma) * ((float)i / sigma));
        ks += k[i + r];
    }
    for (int i = 0; i <= 2 * r; ++i) {
        k[i] /= ks;
    }
    int lines = vertical ? w : h;
    int len = vertical ? h : w;
    for (int line = 0; line < lines; ++line) {
        for (int i = 0; i < len; ++i) {
            size_t p = vertical ? ((size_t)i * (size_t)w + (size_t)line) : ((size_t)line * (size_t)w + (size_t)i);
            memcpy(tmp + (size_t)i * 3U, img + p * 3U, 3U * sizeof *tmp);
        }
        for (int i = 0; i < len; ++i) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int j = -r; j <= r; ++j) {
                int q = i + j;
                if (q < 0 || q >= len) {
                    continue;
                }
                for (int c = 0; c < 3; ++c) {
                    acc[c] += tmp[(size_t)q * 3U + (size_t)c] * k[j + r];
                }
            }
            size_t p = vertical ? ((size_t)i * (size_t)w + (size_t)line) : ((size_t)line * (size_t)w + (size_t)i);
            memcpy(img + p * 3U, acc, sizeof acc);
        }
    }
}

static void splat_profile(float *img, int w, int h, int x, float y0, float r, const float rgb[3], float gain) {
    if (!(gain > 0.0f) || !(r > 0.0f)) {
        return;
    }
    int ya = (int)floorf(y0 - r);
    int yb = (int)ceilf(y0 + r);
    if (ya < 0) {
        ya = 0;
    }
    if (yb > h - 1) {
        yb = h - 1;
    }
    float inv = 1.0f / r;
    for (int y = ya; y <= yb; ++y) {
        float d = ((float)y + 0.5f - y0) * inv;
        float q = 1.0f - d * d;
        if (q <= 0.0f) {
            continue;
        }
        /* Cross-section of a softly emitting tube: brightest on its axis, fading to the silhouette. */
        float p = gain * powf(q, 1.25f);
        float *px = img + ((size_t)y * (size_t)w + (size_t)x) * 3U;
        px[0] += rgb[0] * p;
        px[1] += rgb[1] * p;
        px[2] += rgb[2] * p;
    }
}

/* Light-band framing and finish; the overlay uses the defaults, calibration harnesses may adjust. */
float fari_widget_band_thickness = 0.065f;
float fari_widget_band_reach = 3.2f;
float fari_widget_band_bend = 2.5f;
float fari_widget_band_glow = 0.025f;
float fari_widget_band_inset = 0.04f;
float fari_widget_band_exposure = -0.6f;
float fari_widget_band_magnify = 0.5f;

/* End-anchored superellipse lobe: strictly unimodal and concave on (0, 1) for n >= 2 and 0 < p <= 1,
 * with no internal dips. A power warp shifts the single peak smoothly to 0.5 + shift while holding
 * both endpoints fixed at 0. */
static float superellipse_lobe(float u, float n, float p, float shift) {
    if (u <= 0.0f || u >= 1.0f) {
        return 0.0f;
    }
    float center = 0.5f + shift;
    float gamma = -0.69314718f / logf(center);
    float w = powf(u, gamma);
    float s = fabsf(2.0f * w - 1.0f);
    if (s >= 1.0f) {
        return 0.0f;
    }
    return powf(fmaxf(0.0f, 1.0f - powf(s, n)), p);
}

static bool render_light_band(bool vibrancy, const fari_widget_style *style, const fari_signal *sig, double t, int w,
                              int h, fari_widget_scratch *scratch, uint8_t *out) {
    (void)t;
    build_tables();
    size_t n = (size_t)w * (size_t)h;
    size_t tmp_len = (size_t)(w > h ? w : h) * 3U;
    float *base = scratch_get(scratch, n * 9U + tmp_len);
    if (base == NULL) {
        return false;
    }
    float *T = base;          /* all light */
    float *X = base + n * 3U; /* extreme-band light (>= 620 nm or <= 450 nm) */
    float *Q = base + n * 6U; /* deep-end light (Liquid) */
    float *tmp = base + n * 9U;
    memset(base, 0, n * 9U * sizeof *base);

    const float strength = vibrancy ? 1.6f : 9.0f;
    const float margin = 0.05f * (float)w;
    const float len = (float)w - 2.0f * margin;
    const float R = fari_widget_band_thickness * len; /* idle thickness at the widget's framing */
    const float magnify = fari_widget_band_magnify + 0.30f;
    /* Keep peak reactive bloom (white core + coloured fringes) inside the widget box without clipping. */
    const float max_reach = fmaxf(R, 0.44f * (float)h - (1.0f + magnify) * R);
    const float G = fminf(fari_widget_band_reach * R * 1.25f, max_reach);
    const float cy = 0.5f * (float)h;

    float open_hi = 0.0f;
    float open_lo = 0.0f;
    float square = 0.0f;
    float shift_hi = 0.0f;
    float shift_lo = 0.0f;
    if (sig != NULL) {
        if (sig->band_ready) {
            open_hi = sig->band_open_hi;
            open_lo = sig->band_open_lo;
            square = sig->band_square;
            shift_hi = sig->band_shift_hi;
            shift_lo = sig->band_shift_lo;
        } else {
            float lv = sig->level;
            float b0 = sig->bands[0];
            float b1 = sig->bands[1];
            float b2 = sig->bands[2];
            float bsum = b0 + b1 + b2 + 1e-5f;
            float flatness = clamp01(3.0f * cbrtf(fmaxf(0.0f, (b0 / bsum) * (b1 / bsum) * (b2 / bsum))));
            float lm = 0.55f * fmaxf(0.90f * b0, 0.90f * b1) + 0.45f * (0.55f * b0 + 0.45f * b1);
            open_hi = lv * clamp01(0.08f + 1.05f * lm);
            open_lo = lv * clamp01(0.08f + 1.05f * (0.15f * b1 + 0.85f * b2));
            square = clamp01(powf(lv, 1.35f) * (0.35f + 0.70f * flatness));
            shift_hi = clamp_sym((b1 - b0) / (b0 + b1 + 0.08f)) * lv;
            shift_lo = clamp_sym((b2 - b0) / (b0 + b2 + 0.08f)) * lv;
        }
    }
    const float sq = clamp01(square);
    const float exp_n = 2.0f + 2.6f * sq;
    const float exp_p = 0.70f - 0.22f * sq;
    const float u_shift_hi = 0.085f * clamp_sym(shift_hi);
    const float u_shift_lo = 0.085f * clamp_sym(shift_lo);

    for (int x = 0; x < w; ++x) {
        float u = ((float)x + 0.5f - margin) / len;
        if (u <= -0.01f || u >= 1.01f) {
            continue;
        }
        float uc = clamp01(u);
        float env = powf(fmaxf(0.0f, sinf(3.14159265f * uc)), 1.2f);
        float r_base = R * (0.35f + 0.65f * sqrtf(env));
        if (u < 0.0f || u > 1.0f) {
            r_base *= 0.6f;
        }
        float sa_red = open_hi * superellipse_lobe(uc, exp_n, exp_p, u_shift_hi);
        float sa_vio = open_lo * superellipse_lobe(uc, exp_n, exp_p, u_shift_lo);
        float sa_core = 0.5f * (sa_red + sa_vio);
        /* Flux spread during dispersion lowers flank radiance into AgX's chroma-preserving midrange
         * while keeping the idle seam (sa=0) unchanged. */
        float flux_scale = 1.0f / (1.0f + (vibrancy ? 0.05f : 0.48f) * sa_core);
        float(*cols)[3] = vibrancy ? g_tables.vib_rgb : g_tables.rgb;
        for (int b = 0; b < SPEC_BINS; ++b) {
            float dn = g_tables.dn[b];
            float sa = (dn < 0.0f) ? sa_red : sa_vio;
            float sa_thick = 0.55f * sa + 0.45f * sa_core;
            float r = r_base * (1.0f + magnify * sa_thick);
            float y0 = cy + G * sa * dn;
            float g = strength * flux_scale;
            splat_profile(T, w, h, x, y0, r, cols[b], g);
            if (g_tables.extreme[b]) {
                splat_profile(X, w, h, x, y0, r, cols[b], g);
            }
        }
        if (!vibrancy) {
            for (int b = 0; b < DEEP_BINS; ++b) {
                float dn = g_tables.deep_dn[b];
                float sa = (dn < 0.0f) ? sa_red : sa_vio;
                float sa_thick = 0.55f * sa + 0.45f * sa_core;
                float r = r_base * (1.0f + magnify * sa_thick);
                splat_profile(Q, w, h, x, cy + G * sa * dn, r, g_tables.deep_rgb[b], strength * flux_scale);
            }
        }
    }

    /* Art direction: boost the extreme colours only where they have separated from the white body,
     * then let them dissipate into the dark instead of ending on a hard edge. */
    const float boost = vibrancy ? 1.8f : 0.024f;
    for (size_t i = 0; i < n; ++i) {
        float lt = T[i * 3U] + T[i * 3U + 1U] + T[i * 3U + 2U] + 1e-6f;
        float le = X[i * 3U] + X[i * 3U + 1U] + X[i * 3U + 2U];
        float m = clamp01((le / lt - 0.35f) / 0.4f);
        m = m * m * (3.0f - 2.0f * m);
        float *src = vibrancy ? X : Q;
        for (int c = 0; c < 3; ++c) {
            Q[i * 3U + (size_t)c] = boost * m * src[i * 3U + (size_t)c];
        }
    }
    float soft = 0.3f * R;
    blur3(Q, w, h, soft, true, tmp);
    blur3(Q, w, h, soft * 0.6f, false, tmp);
    for (size_t i = 0; i < n * 3U; ++i) {
        T[i] -= 0.45f * X[i];
    }
    blur3(X, w, h, soft * 0.6f, true, tmp);
    blur3(X, w, h, soft * 0.4f, false, tmp);
    for (size_t i = 0; i < n * 3U; ++i) {
        T[i] += 0.45f * X[i] + Q[i];
    }
    /* Veiling glare: a faint wide halo of the same light. */
    memcpy(X, T, n * 3U * sizeof *X);
    blur3(X, w, h, 1.1f * R, true, tmp);
    blur3(X, w, h, 1.1f * R, false, tmp);
    float exposure = powf(2.0f, vibrancy ? -0.35f : fari_widget_band_exposure);
    const bool light_mode = (style != NULL && !style->dark);
    const float disp_gate = light_mode ? smoothstep01(0.01f, 0.14f, fmaxf(open_hi, open_lo)) : 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float raw[3];
        float lin[3];
        for (int c = 0; c < 3; ++c) {
            raw[c] = (T[i * 3U + (size_t)c] + fari_widget_band_glow * X[i * 3U + (size_t)c]) * exposure;
            lin[c] = raw[c];
        }
        /* Inset toward neutral before the curve, as Blender's AgX does, so bright light whitens. */
        float mean = (lin[0] + lin[1] + lin[2]) / 3.0f;
        float inset = vibrancy ? 0.32f : fari_widget_band_inset;
        for (int c = 0; c < 3; ++c) {
            lin[c] += inset * (mean - lin[c]);
        }
        float d[3];
        agx(lin, vibrancy, d);
        /* AgX maps zero light to a faint floor; treat that floor as transparent. */
        for (int c = 0; c < 3; ++c) {
            d[c] = clamp01((d[c] - 0.012f) / 0.988f);
        }
        if (light_mode) {
            /* High-exposure light on a light surface: keep maximum value near 1.0 with vivid
             * pre-AgX spectral chromaticity so dispersed red, amber, cyan and violet stay
             * luminous rather than darkening into ochre or slate ink. */
            float cover = fmaxf(fmaxf(d[0], d[1]), d[2]);
            if (cover <= 0.0f) {
                memset(out + i * 4U, 0, 4U);
                continue;
            }
            float rmax = fmaxf(fmaxf(raw[0], raw[1]), raw[2]);
            float u[3] = {1.0f, 1.0f, 1.0f};
            if (rmax > 1e-8f) {
                for (int c = 0; c < 3; ++c) {
                    u[c] = powf(clamp01(raw[c] / rmax), 1.0f / 2.2f);
                }
            }
            float umn = fminf(fminf(u[0], u[1]), u[2]);
            float sat = 1.0f - umn;
            /* Gate Liquid chroma by dispersion amplitude so the undispersed idle seam stays pure
             * neutral white, and suppress the tiny green crossover on the active white core. */
            float sat_eff = vibrancy ? sat : (sat * disp_gate);
            if (!vibrancy) {
                float rb_max = fmaxf(u[0], u[2]);
                float g_excess = clamp01((u[1] - rb_max) / 0.14f);
                float rb_overlap = smoothstep01(0.45f, 0.80f, fminf(u[0], u[2]) / fmaxf(rb_max, 1e-5f));
                float green_core = fmaxf(g_excess, rb_overlap * smoothstep01(0.55f, 0.92f, u[1]));
                /* Suppress the extreme-blur magenta bleed (R >= B > G) at undispersed tips. */
                float rb_min = fminf(u[0], u[2]);
                float mag_bleed = smoothstep01(0.75f, 0.92f, u[0] / fmaxf(u[2], 1e-5f)) *
                                  smoothstep01(0.02f, 0.12f, rb_min - u[1]);
                sat_eff *= (1.0f - 0.85f * green_core) * (1.0f - mag_bleed);
            }
            float sat_lo = vibrancy ? 0.06f : 0.24f;
            float sat_hi = vibrancy ? 0.62f : 0.64f;
            float s_norm = clamp01((sat_eff - sat_lo) / (sat_hi - sat_lo));
            float sat_out = s_norm * s_norm * (3.0f - 2.0f * s_norm);
            if (vibrancy) {
                sat_out = 0.72f * sat + 0.28f * sat_out;
                float core_glow = smoothstep01(0.76f, 0.96f, cover) * (1.0f - 0.50f * disp_gate);
                sat_out *= (1.0f - 0.24f * core_glow);
            }
            float rgb[3];
            if (sat > 1e-5f) {
                float scale = sat_out / sat;
                for (int c = 0; c < 3; ++c) {
                    rgb[c] = clamp01(1.0f - (1.0f - u[c]) * scale);
                }
            } else {
                rgb[0] = rgb[1] = rgb[2] = 1.0f;
            }
            /* Perceptual luminance floor keeps low-luminance blue/violet and outer red glowing
             * at the same high exposure as amber and cyan without shifting hue. */
            const float min_luma = 0.32f;
            float luma = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
            if (luma < min_luma && luma < 0.999f) {
                float lift = (min_luma - luma) / (1.0f - luma);
                for (int c = 0; c < 3; ++c) {
                    rgb[c] = rgb[c] + (1.0f - rgb[c]) * lift;
                }
            }
            /* Liquid white core and idle seam: keep the filament axis pure white and frame only
             * the outer achromatic skirt with a delicate cool-silver optical edge so the seam
             * reads cleanly against white cards while vanishing once rainbow flanks open. */
            if (!vibrancy) {
                float achrom = (1.0f - sat_out) * (1.0f - sat_out);
                float skirt = smoothstep01(0.03f, 0.38f, cover) * (1.0f - smoothstep01(0.54f, 0.87f, cover));
                float rim = achrom * skirt * 0.68f;
                rgb[0] = rgb[0] * (1.0f - rim) + 0.45f * rim;
                rgb[1] = rgb[1] * (1.0f - rim) + 0.50f * rim;
                rgb[2] = rgb[2] * (1.0f - rim) + 0.58f * rim;
            }
            /* High-exposure coverage boosts mid-band opacity over light surfaces while leaving
             * faint outer tails soft and unclipped at the widget box edges. */
            float tail_guard = smoothstep01(0.05f, 0.28f, cover);
            float boosted = powf(cover, 0.64f);
            float a = cover + tail_guard * (boosted - cover);
            a = clamp01(a * (1.0f + 0.08f * sat_out * tail_guard));
            out[i * 4U + 0U] = to_u8(rgb[0]);
            out[i * 4U + 1U] = to_u8(rgb[1]);
            out[i * 4U + 2U] = to_u8(rgb[2]);
            out[i * 4U + 3U] = to_u8(a);
            continue;
        }
        float a = fmaxf(fmaxf(d[0], d[1]), d[2]);
        if (a <= 0.0f) {
            memset(out + i * 4U, 0, 4U);
            continue;
        }
        out[i * 4U + 0U] = to_u8(d[0] / a);
        out[i * 4U + 1U] = to_u8(d[1] / a);
        out[i * 4U + 2U] = to_u8(d[2] / a);
        out[i * 4U + 3U] = to_u8(a);
    }
    return true;
}

/* ---------- vector widgets: a tiny premultiplied rasterizer ---------- */

typedef struct canvas {
    float *px; /* premultiplied RGBA */
    int w;
    int h;
} canvas;

static void blend(canvas *cv, int x, int y, const float rgb[3], float a) {
    if (x < 0 || y < 0 || x >= cv->w || y >= cv->h || !(a > 0.0f)) {
        return;
    }
    a = clamp01(a);
    float *p = cv->px + ((size_t)y * (size_t)cv->w + (size_t)x) * 4U;
    for (int c = 0; c < 3; ++c) {
        p[c] = rgb[c] * a + p[c] * (1.0f - a);
    }
    p[3] = a + p[3] * (1.0f - a);
}

static float seg_dist(float px, float py, float ax, float ay, float bx, float by) {
    float vx = bx - ax;
    float vy = by - ay;
    float wx = px - ax;
    float wy = py - ay;
    float l2 = vx * vx + vy * vy;
    float tt = l2 > 0.0f ? clamp01((wx * vx + wy * vy) / l2) : 0.0f;
    float dx = wx - vx * tt;
    float dy = wy - vy * tt;
    return sqrtf(dx * dx + dy * dy);
}

static void stroke_segment(canvas *cv, float ax, float ay, float bx, float by, float width, const float rgb[3],
                           float alpha) {
    float hw = 0.5f * width;
    int x0 = (int)floorf(fminf(ax, bx) - hw - 1.0f);
    int x1 = (int)ceilf(fmaxf(ax, bx) + hw + 1.0f);
    int y0 = (int)floorf(fminf(ay, by) - hw - 1.0f);
    int y1 = (int)ceilf(fmaxf(ay, by) + hw + 1.0f);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            float d = seg_dist((float)x + 0.5f, (float)y + 0.5f, ax, ay, bx, by);
            blend(cv, x, y, rgb, alpha * clamp01(hw + 0.5f - d));
        }
    }
}

static void fill_circle(canvas *cv, float cx, float cy, float r, const float rgb[3], float alpha) {
    for (int y = (int)floorf(cy - r - 1.0f); y <= (int)ceilf(cy + r + 1.0f); ++y) {
        for (int x = (int)floorf(cx - r - 1.0f); x <= (int)ceilf(cx + r + 1.0f); ++x) {
            float dx = (float)x + 0.5f - cx;
            float dy = (float)y + 0.5f - cy;
            blend(cv, x, y, rgb, alpha * clamp01(r + 0.5f - sqrtf(dx * dx + dy * dy)));
        }
    }
}

static void fill_rect(canvas *cv, float x0, float y0, float x1, float y1, const float rgb[3], float alpha) {
    for (int y = (int)floorf(y0); y < (int)ceilf(y1); ++y) {
        float cyv = clamp01(fminf((float)y + 1.0f, y1) - fmaxf((float)y, y0));
        for (int x = (int)floorf(x0); x < (int)ceilf(x1); ++x) {
            float cxv = clamp01(fminf((float)x + 1.0f, x1) - fmaxf((float)x, x0));
            blend(cv, x, y, rgb, alpha * cxv * cyv);
        }
    }
}

static void render_vu(canvas *cv, const fari_widget_style *st, const fari_signal *sig) {
    float acc[3];
    float muted[3];
    float alert[3];
    unpack_rgb(st->accent, acc);
    unpack_rgb(st->muted, muted);
    unpack_rgb(st->alert, alert);
    float s = (float)cv->h / 44.0f;
    float cx = 0.5f * (float)cv->w;
    float cy = (float)cv->h * 0.88f;
    float R = fminf((float)cv->w * 0.48f, (float)cv->h * 0.78f);
    const float a0 = -3.14159265f * 0.80f;
    const float a1 = -3.14159265f * 0.20f;
    for (int i = 0; i <= 10; ++i) {
        float a = a0 + (a1 - a0) * (float)i / 10.0f;
        float r0 = R * ((i % 5 == 0) ? 0.78f : 0.85f);
        stroke_segment(cv, cx + cosf(a) * r0, cy + sinf(a) * r0, cx + cosf(a) * R * 0.95f, cy + sinf(a) * R * 0.95f,
                       (i % 5 == 0 ? 1.3f : 0.9f) * s, i >= 8 ? alert : muted, 0.9f);
    }
    /* Amber scale arc. */
    for (int i = 0; i < 24; ++i) {
        float ta = a0 + (a1 - a0) * (float)i / 24.0f;
        float tb = a0 + (a1 - a0) * (float)(i + 1) / 24.0f;
        float rr = R * 0.70f;
        stroke_segment(cv, cx + cosf(ta) * rr, cy + sinf(ta) * rr, cx + cosf(tb) * rr, cy + sinf(tb) * rr, 1.6f * s,
                       acc, 0.35f);
    }
    float v = sig != NULL ? clamp01(sig->vu * 1.15f) : 0.0f;
    float an = a0 + (a1 - a0) * v;
    stroke_segment(cv, cx, cy, cx + cosf(an) * R * 0.93f, cy + sinf(an) * R * 0.93f, 1.3f * s, acc, 1.0f);
    fill_circle(cv, cx, cy, 2.6f * s, muted, 0.9f);
    bool lit = sig != NULL && sig->peak_hold > 0.0f;
    fill_circle(cv, (float)cv->w - 5.0f * s, 5.0f * s, 2.0f * s, alert, lit ? 1.0f : 0.25f);
}

static void render_ink(canvas *cv, const fari_widget_style *st, const fari_signal *sig, double t) {
    float acc[3];
    unpack_rgb(st->accent, acc);
    float s = (float)cv->h / 44.0f;
    float lv = sig != NULL ? sig->level : 0.0f;
    float b2 = sig != NULL ? sig->bands[1] : 0.0f;
    static const float alphas[3] = {1.0f, 0.35f, 0.18f};
    static const float widths[3] = {1.7f, 1.2f, 1.0f};
    for (int k = 2; k >= 0; --k) {
        float px = 0.0f;
        float py = 0.0f;
        for (int i = 0; i <= 24; ++i) {
            float u = (float)i / 24.0f;
            float x = 4.0f * s + u * ((float)cv->w - 8.0f * s);
            float env = sinf(3.14159265f * u);
            float amp = (float)cv->h * 0.30f * lv * (1.0f - (float)k * 0.25f) * env;
            float y = 0.5f * (float)cv->h +
                      amp * sinf(u * 3.14159265f * (2.2f + b2 * 2.0f) + (float)t * 3.0f - (float)k * 0.6f) *
                          (0.7f + 0.3f * sinf(u * 9.0f + (float)t));
            if (i > 0) {
                stroke_segment(cv, px, py, x, y, widths[k] * s, acc, alphas[k]);
            }
            px = x;
            py = y;
        }
    }
}

static void render_blocks(canvas *cv, const fari_widget_style *st, const fari_signal *sig) {
    float acc[3];
    float txt[3];
    unpack_rgb(st->accent, acc);
    unpack_rgb(st->text, txt);
    float s = (float)cv->h / 44.0f;
    float pad = 4.0f * s;
    float bw = ((float)cv->w - 2.0f * pad) / (float)FARI_SIGNAL_SPECTRUM;
    float floor_y = (float)cv->h - 5.0f * s;
    float max_h = (float)cv->h - 12.0f * s;
    for (int i = 0; i < FARI_SIGNAL_SPECTRUM; ++i) {
        float v = sig != NULL ? clamp01(sig->spectrum[i] * 1.6f) : 0.0f;
        float hgt = fmaxf(2.0f * s, v * max_h);
        float x0 = pad + (float)i * bw;
        for (float y = 0.0f; y < hgt; y += 3.0f * s) {
            float a = 0.35f + 0.65f * (y / fmaxf(hgt, 1.0f));
            fill_rect(cv, x0, floor_y - y - 2.0f * s, x0 + bw - 1.5f * s, floor_y - y, i == FARI_SIGNAL_SPECTRUM - 1 ? txt : acc,
                      a);
        }
    }
}

bool fari_widget_render(fari_widget_kind kind, const fari_widget_style *style, const fari_signal *sig, double t,
                        int w, int h, fari_widget_scratch *scratch, uint8_t *out) {
    if (style == NULL || scratch == NULL || out == NULL || w <= 0 || h <= 0 || w > 1024 || h > 1024) {
        return false;
    }
    if (kind == FARI_WIDGET_SPECTRAL || kind == FARI_WIDGET_VIBRANCY) {
        return render_light_band(kind == FARI_WIDGET_VIBRANCY, style, sig, t, w, h, scratch, out);
    }
    size_t n = (size_t)w * (size_t)h;
    float *px = scratch_get(scratch, n * 4U);
    if (px == NULL) {
        return false;
    }
    memset(px, 0, n * 4U * sizeof *px);
    canvas cv = {.px = px, .w = w, .h = h};
    switch (kind) {
    case FARI_WIDGET_VU:
        render_vu(&cv, style, sig);
        break;
    case FARI_WIDGET_INK:
        render_ink(&cv, style, sig, t);
        break;
    case FARI_WIDGET_BLOCKS:
    default:
        render_blocks(&cv, style, sig);
        break;
    }
    for (size_t i = 0; i < n; ++i) {
        float a = px[i * 4U + 3U];
        if (a <= 0.0f) {
            memset(out + i * 4U, 0, 4U);
            continue;
        }
        out[i * 4U + 0U] = to_u8(px[i * 4U + 0U] / a);
        out[i * 4U + 1U] = to_u8(px[i * 4U + 1U] / a);
        out[i * 4U + 2U] = to_u8(px[i * 4U + 2U] / a);
        out[i * 4U + 3U] = to_u8(a);
    }
    return true;
}

/* ---------- transport replay glyph ---------- */

fari_play_glyph fari_play_button_glyph(bool has_audio, bool paused, bool eof_reached, bool stream_complete) {
    if (!has_audio) {
        return FARI_PLAY_GLYPH_PLAY;
    }
    if (eof_reached && stream_complete) {
        return FARI_PLAY_GLYPH_REPLAY;
    }
    return paused ? FARI_PLAY_GLYPH_PLAY : FARI_PLAY_GLYPH_PAUSE;
}

typedef struct replay_geom {
    float radius;
    float half_thick;
    float a_mid;
    float half_span;
    float e0x, e0y;
    float e1x, e1y;
    float v0x, v0y;
    float v1x, v1y;
    float v2x, v2y;
    float e01x, e01y, e01_inv;
    float e12x, e12y, e12_inv;
    float e20x, e20y, e20_inv;
    float tri_sign;
} replay_geom;

static float sd_replay_shape(const replay_geom *g, float x, float y) {
    static const float k_pi = 3.14159265358979323846f;
    static const float k_tau = 6.28318530717958647692f;

    /* Signed distance to circular arc with round end caps. */
    float ang = atan2f(y, x);
    float da = ang - g->a_mid;
    while (da > k_pi) {
        da -= k_tau;
    }
    while (da < -k_pi) {
        da += k_tau;
    }
    float d_arc = 0.0f;
    if (fabsf(da) <= g->half_span) {
        d_arc = fabsf(hypotf(x, y) - g->radius) - g->half_thick;
    } else {
        float d0 = hypotf(x - g->e0x, y - g->e0y);
        float d1 = hypotf(x - g->e1x, y - g->e1y);
        d_arc = fminf(d0, d1) - g->half_thick;
    }

    /* Exact signed distance to the clockwise arrowhead triangle. */
    float p0x = x - g->v0x;
    float p0y = y - g->v0y;
    float p1x = x - g->v1x;
    float p1y = y - g->v1y;
    float p2x = x - g->v2x;
    float p2y = y - g->v2y;

    float t0 = clamp01((p0x * g->e01x + p0y * g->e01y) * g->e01_inv);
    float t1 = clamp01((p1x * g->e12x + p1y * g->e12y) * g->e12_inv);
    float t2 = clamp01((p2x * g->e20x + p2y * g->e20y) * g->e20_inv);

    float q0x = p0x - g->e01x * t0;
    float q0y = p0y - g->e01y * t0;
    float q1x = p1x - g->e12x * t1;
    float q1y = p1y - g->e12y * t1;
    float q2x = p2x - g->e20x * t2;
    float q2y = p2y - g->e20y * t2;

    float dist_sq = fminf(q0x * q0x + q0y * q0y, fminf(q1x * q1x + q1y * q1y, q2x * q2x + q2y * q2y));
    float s0 = g->tri_sign * (p0x * g->e01y - p0y * g->e01x);
    float s1 = g->tri_sign * (p1x * g->e12y - p1y * g->e12x);
    float s2 = g->tri_sign * (p2x * g->e20y - p2y * g->e20x);
    float d_tri = (fminf(s0, fminf(s1, s2)) >= 0.0f) ? -sqrtf(dist_sq) : sqrtf(dist_sq);

    return fminf(d_arc, d_tri);
}

uint32_t fari_emit_replay_glyph(umber_command *cmds, uint32_t count, uint32_t cap, float cx, float cy,
                                float scale_x, float scale_y, float s, uint32_t colour, uint16_t clip) {
    static const float k_deg = 0.01745329251994329577f;
    static const float k_sub[4] = {-0.375f, -0.125f, 0.125f, 0.375f};

    uint8_t base_a = (uint8_t)((colour >> 24U) & 0xFFU);
    if (cmds == NULL || count >= cap || base_a == 0U || s <= 0.0f || scale_x <= 0.0f || scale_y <= 0.0f) {
        return count;
    }

    float dcx = cx * scale_x;
    float dcy = cy * scale_y;
    float px = 0.5f * (scale_x + scale_y) * s;

    /* Clockwise ~300-degree open circle (tail at +24 deg, head at +315 deg = -45 deg) with an
     * axis-aligned right-isosceles arrowhead pointing down-right (+45 deg) into the gap. */
    float a0 = 24.0f * k_deg;
    float a1 = 315.0f * k_deg;
    float r = 5.65f * px;
    float hw = 0.875f * px;

    float ax = r * cosf(a1);
    float ay = r * sinf(a1);
    float leg = 4.6f * px;
    /* Anchor the hypotenuse midpoint slightly back along the arc end so arc and head join seamlessly. */
    float mx = ax - 0.35f * px;
    float my = ay - 0.35f * px;

    replay_geom g = {0};
    g.radius = r;
    g.half_thick = hw;
    g.a_mid = 0.5f * (a0 + a1);
    g.half_span = 0.5f * (a1 - a0);
    g.e0x = r * cosf(a0);
    g.e0y = r * sinf(a0);
    g.e1x = ax;
    g.e1y = ay;

    /* Tip points down-right; vertical outer edge up and horizontal inner edge left stay razor-sharp. */
    g.v0x = mx + 0.5f * leg;
    g.v0y = my + 0.5f * leg;
    g.v1x = g.v0x;
    g.v1y = g.v0y - leg;
    g.v2x = g.v0x - leg;
    g.v2y = g.v0y;

    g.e01x = g.v1x - g.v0x;
    g.e01y = g.v1y - g.v0y;
    g.e12x = g.v2x - g.v1x;
    g.e12y = g.v2y - g.v1y;
    g.e20x = g.v0x - g.v2x;
    g.e20y = g.v0y - g.v2y;
    float d01 = g.e01x * g.e01x + g.e01y * g.e01y;
    float d12 = g.e12x * g.e12x + g.e12y * g.e12y;
    float d20 = g.e20x * g.e20x + g.e20y * g.e20y;
    g.e01_inv = (d01 > 1e-6f) ? (1.0f / d01) : 0.0f;
    g.e12_inv = (d12 > 1e-6f) ? (1.0f / d12) : 0.0f;
    g.e20_inv = (d20 > 1e-6f) ? (1.0f / d20) : 0.0f;
    g.tri_sign = ((g.e01x * g.e20y - g.e01y * g.e20x) >= 0.0f) ? 1.0f : -1.0f;

    float min_x = fminf(-(r + hw), fminf(g.v0x, fminf(g.v1x, g.v2x)));
    float max_x = fmaxf(r + hw, fmaxf(g.v0x, fmaxf(g.v1x, g.v2x)));
    float min_y = fminf(-(r + hw), fminf(g.v0y, fminf(g.v1y, g.v2y)));
    float max_y = fmaxf(r + hw, fmaxf(g.v0y, fmaxf(g.v1y, g.v2y)));

    int ix0 = (int)floorf(dcx + min_x - 1.0f);
    int ix1 = (int)ceilf(dcx + max_x + 1.0f);
    int iy0 = (int)floorf(dcy + min_y - 1.0f);
    int iy1 = (int)ceilf(dcy + max_y + 1.0f);

    uint32_t rgb = colour & 0x00FFFFFFU;
    for (int iy = iy0; iy < iy1 && count < cap; ++iy) {
        float py_c = (float)iy + 0.5f - dcy;
        int run_start = ix0;
        uint8_t run_alpha = 0U;

        for (int ix = ix0; ix <= ix1; ++ix) {
            uint8_t alpha = 0U;
            if (ix < ix1) {
                float px_c = (float)ix + 0.5f - dcx;
                float dc = sd_replay_shape(&g, px_c, py_c);
                float cov = 0.0f;
                if (dc <= -0.85f) {
                    cov = 1.0f;
                } else if (dc < 0.85f) {
                    float sum = 0.0f;
                    for (int sy = 0; sy < 4; ++sy) {
                        float yy = py_c + k_sub[sy];
                        for (int sx = 0; sx < 4; ++sx) {
                            float ds = sd_replay_shape(&g, px_c + k_sub[sx], yy);
                            sum += clamp01(0.5f - ds * 4.0f);
                        }
                    }
                    cov = sum * (1.0f / 16.0f);
                }
                long al = lroundf((float)base_a * cov);
                if (al > 0L) {
                    alpha = (al >= 255L) ? 255U : (uint8_t)al;
                }
            }

            if (alpha != run_alpha) {
                if (run_alpha > 0U && count < cap) {
                    cmds[count++] = (umber_command){
                        .kind = UMBER_FILL,
                        .clip = clip,
                        .x = (float)run_start,
                        .y = (float)iy,
                        .w = (float)(ix - run_start),
                        .h = 1.0f,
                        .radii = {0.0f, 0.0f, 0.0f, 0.0f},
                        .colour = rgb | ((uint32_t)run_alpha << 24U),
                    };
                }
                run_start = ix;
                run_alpha = alpha;
            }
        }
    }
    return count;
}
