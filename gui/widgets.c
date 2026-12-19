#include "widgets.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------- signal ---------- */

static float clamp01(float v) {
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

static float approach_ar(float cur, float target, float dt, float tau_atk, float tau_rel) {
    float tau = target > cur ? tau_atk : tau_rel;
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
    float tr[FARI_SIGNAL_BANDS] = {0.0f, 0.0f, 0.0f};
    float bsum = 1e-5f;
    for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
        float b = (active && raw_bands != NULL) ? fmaxf(0.0f, raw_bands[k]) : 0.0f;
        braw[k] = b;
        bsum += b;
        sig->band_ref[k] = fmaxf(fmaxf(b, 0.04f), sig->band_ref[k] * expf(-dt / 3.0f));
        bn[k] = active ? clamp01(b / sig->band_ref[k]) : 0.0f;
        float bt = active ? sqrtf(bn[k]) * target : 0.0f;
        sig->bands[k] = approach(sig->bands[k], bt, dt);
        tr[k] = active ? clamp01((bn[k] - sig->band_slow[k]) * 2.4f) : 0.0f;
        sig->band_slow[k] = approach_ar(sig->band_slow[k], bn[k], dt, 0.14f, 0.22f);
    }
    /* Spectral share keeps dominant frequency bands distinct instead of flattening all lobes together. */
    float sh[FARI_SIGNAL_BANDS];
    for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
        sh[k] = active ? clamp01((braw[k] / bsum) * 2.2f) : 0.0f;
    }
    /* Six fixed light-band lobes (upper L/M/R, lower L/M/R), each with its own band/sub-band
     * mix and smoothing so openings shift organically across positions without mirror symmetry. */
    float dyn = active ? powf(clamp01((lv_norm - 0.03f) / 0.97f), 0.70f) : 0.0f;
    float dom0 = bn[0] * (0.18f + 0.82f * sh[0]);
    float dom1 = bn[1] * (0.18f + 0.82f * sh[1]);
    float dom2 = bn[2] * (0.18f + 0.82f * sh[2]);
    const float lobe_targets[FARI_SIGNAL_LOBES] = {
        dyn * clamp01(1.30f * dom0),
        dyn * clamp01(0.06f + 0.95f * (0.55f * bn[0] + 0.45f * bn[1]) * (0.35f + 0.65f * fmaxf(sh[0], sh[1]))),
        dyn * clamp01(1.25f * dom1 + 0.45f * tr[1] * sh[1]),
        dyn * clamp01(1.15f * bn[2] * (0.30f + 0.70f * fmaxf(sh[1], 0.5f * sh[2]))),
        dyn * clamp01(0.06f + 0.90f * dom2),
        dyn * clamp01(1.25f * dom2 + 0.65f * tr[2]),
    };
    static const float lobe_atk[FARI_SIGNAL_LOBES] = {0.026f, 0.022f, 0.014f, 0.042f, 0.022f, 0.010f};
    static const float lobe_rel[FARI_SIGNAL_LOBES] = {0.190f, 0.135f, 0.095f, 0.215f, 0.130f, 0.075f};
    for (int i = 0; i < FARI_SIGNAL_LOBES; ++i) {
        sig->lobes[i] = approach_ar(sig->lobes[i], lobe_targets[i], dt, lobe_atk[i], lobe_rel[i]);
    }
    sig->lobes_ready = true;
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
            if (sig->band_slow[k] < 0.003f) {
                sig->band_slow[k] = 0.0f;
            }
        }
        for (int i = 0; i < FARI_SIGNAL_LOBES; ++i) {
            if (sig->lobes[i] < 0.003f) {
                sig->lobes[i] = 0.0f;
            }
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
    for (int k = 0; k < FARI_SIGNAL_BANDS; ++k) {
        mx = fmaxf(mx, sig->bands[k]);
    }
    for (int i = 0; i < FARI_SIGNAL_LOBES; ++i) {
        mx = fmaxf(mx, sig->lobes[i]);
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

/* Dense flint against a crown wedge cancelling at 550 nm (a direct-vision pair), with an artistic
 * steepening of the curve past 450 nm and 610 nm so the extreme colours travel further. */
static double flint_n(double l) {
    double n0 = 1.70 + 260000.0 / (l * l);
    double span = (1.70 + 260000.0 / (400.0 * 400.0)) - (1.70 + 260000.0 / (700.0 * 700.0));
    double ends = pow(fmax(0.0, (450.0 - l) / 50.0), 1.5) - pow(fmax(0.0, (l - 610.0) / 90.0), 1.5);
    return n0 + 0.35 * span * ends;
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
        vw[b] = 0.04 + lobe(c, 445.0, 16.0, 20.0) + 0.55 * lobe(c, 625.0, 22.0, 30.0);
        for (int k = 0; k < 3; ++k) {
            raw[b][k] = fmax(0.0, acc[k]);
            sum[k] += raw[b][k];
            vsum[k] += raw[b][k] * vw[b];
        }
        g_tables.dn[b] = (float)(deviation(c) / d400);
        g_tables.extreme[b] = (c >= 620.0) || (c <= 450.0);
    }
    double vmax = fmax(vsum[0], fmax(vsum[1], vsum[2]));
    for (int b = 0; b < SPEC_BINS; ++b) {
        for (int k = 0; k < 3; ++k) {
            g_tables.rgb[b][k] = (float)(raw[b][k] / sum[k]);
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
float fari_widget_band_inset = 0.12f;
float fari_widget_band_exposure = -0.6f;
float fari_widget_band_magnify = 0.5f;

static float gauss_lobe(float u, float center, float sigma) {
    float d = (u - center) / sigma;
    return expf(-0.5f * d * d);
}

static float smooth01(float x) {
    float t = clamp01(x);
    return t * t * (3.0f - 2.0f * t);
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
    const float magnify = fari_widget_band_magnify + 0.90f;
    /* Keep peak reactive bloom (white core + coloured fringes) inside the widget box without clipping. */
    const float max_reach = fmaxf(R, 0.43f * (float)h - (1.0f + magnify) * R);
    const float G = fminf(fari_widget_band_reach * R * 1.15f, max_reach);
    const float cy = 0.5f * (float)h;

    float uL = 0.0f;
    float uM = 0.0f;
    float uR = 0.0f;
    float lL = 0.0f;
    float lM = 0.0f;
    float lR = 0.0f;
    if (sig != NULL) {
        if (sig->lobes_ready) {
            uL = sig->lobes[0];
            uM = sig->lobes[1];
            uR = sig->lobes[2];
            lL = sig->lobes[3];
            lM = sig->lobes[4];
            lR = sig->lobes[5];
        } else {
            float lv = sig->level;
            float b0 = sig->bands[0];
            float b1 = sig->bands[1];
            float b2 = sig->bands[2];
            uL = lv * clamp01(0.12f + 1.10f * b0);
            uM = lv * clamp01(0.10f + 1.05f * (0.55f * b0 + 0.45f * b1));
            uR = lv * clamp01(0.08f + 1.10f * b1);
            lL = lv * clamp01(0.08f + 1.05f * b2);
            lM = lv * clamp01(0.10f + 1.05f * b2);
            lR = lv * clamp01(0.06f + 1.15f * b2);
        }
    }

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
        /* Fixed asymmetric lobes anchored at both ends: flat-topped end taper lets side lobes
         * bloom cleanly without forcing a single symmetric middle bulge; silence returns to the seam. */
        float end_taper = smooth01(uc / 0.15f) * smooth01((1.0f - uc) / 0.15f);
        float raw_red = 0.95f * uL * gauss_lobe(uc, 0.23f, 0.125f) + 0.65f * uM * gauss_lobe(uc, 0.50f, 0.145f) +
                        0.95f * uR * gauss_lobe(uc, 0.77f, 0.125f);
        float raw_vio = 0.92f * lL * gauss_lobe(uc, 0.28f, 0.130f) + 0.62f * lM * gauss_lobe(uc, 0.50f, 0.145f) +
                        0.95f * lR * gauss_lobe(uc, 0.74f, 0.125f);
        float sa_red = end_taper * (raw_red / (0.85f + 0.35f * raw_red));
        float sa_vio = end_taper * (raw_vio / (0.85f + 0.35f * raw_vio));
        float sa_core = 0.5f * (sa_red + sa_vio);
        float(*cols)[3] = vibrancy ? g_tables.vib_rgb : g_tables.rgb;
        for (int b = 0; b < SPEC_BINS; ++b) {
            float dn = g_tables.dn[b];
            float sa = (dn < 0.0f) ? sa_red : sa_vio;
            float sa_thick = 0.65f * sa + 0.35f * sa_core;
            /* A steep wedge stretches the image of the tube (anamorphic prism magnification); radiance is
             * conserved, so the stretched band stays as bright. */
            float r = r_base * (1.0f + magnify * sa_thick);
            float y0 = cy + G * sa * dn;
            splat_profile(T, w, h, x, y0, r, cols[b], strength);
            if (g_tables.extreme[b]) {
                splat_profile(X, w, h, x, y0, r, cols[b], strength);
            }
        }
        if (!vibrancy) {
            for (int b = 0; b < DEEP_BINS; ++b) {
                float dn = g_tables.deep_dn[b];
                float sa = (dn < 0.0f) ? sa_red : sa_vio;
                float sa_thick = 0.65f * sa + 0.35f * sa_core;
                float r = r_base * (1.0f + magnify * sa_thick);
                splat_profile(Q, w, h, x, cy + G * sa * dn, r, g_tables.deep_rgb[b], strength);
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
    for (size_t i = 0; i < n; ++i) {
        float lin[3];
        for (int c = 0; c < 3; ++c) {
            lin[c] = (T[i * 3U + (size_t)c] + fari_widget_band_glow * X[i * 3U + (size_t)c]) * exposure;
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
        if (style != NULL && !style->dark) {
            /* Ink on a light surface: coverage follows the light, while the white body reads as
             * graphite and the fringes keep their hue. */
            float cover = fmaxf(fmaxf(d[0], d[1]), d[2]);
            float mn = fminf(d[0], fminf(d[1], d[2]));
            float k = cover > 0.0f ? (1.0f - 0.82f * mn / cover) : 1.0f;
            out[i * 4U + 0U] = to_u8(cover > 0.0f ? d[0] / cover * k : 0.0f);
            out[i * 4U + 1U] = to_u8(cover > 0.0f ? d[1] / cover * k : 0.0f);
            out[i * 4U + 2U] = to_u8(cover > 0.0f ? d[2] / cover * k : 0.0f);
            out[i * 4U + 3U] = to_u8(cover);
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
