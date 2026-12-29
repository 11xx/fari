#define _GNU_SOURCE
#include "capture_box.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Words in a row that tell one text from another. */
enum { RUN_WORDS = 4 };

static size_t word_count(const char *s, size_t len) {
    size_t n = 0U;
    bool in = false;
    for (size_t i = 0U; i < len; ++i) {
        bool space = isspace((unsigned char)s[i]) != 0;
        n += (!space && !in) ? 1U : 0U;
        in = !space;
    }
    return n;
}

static bool blank(const char *s, size_t len) {
    return word_count(s, len) == 0U;
}

/* Every run of RUN words of a text, as an open-addressed set of hashes. Zero marks a free slot. */
typedef struct run_set {
    uint64_t *slots;
    size_t mask;
} run_set;

static uint64_t *run_slot(const run_set *set, uint64_t key) {
    size_t i = (size_t)(key ^ (key >> 29U)) & set->mask;
    while (set->slots[i] != 0U && set->slots[i] != key) {
        i = (i + 1U) & set->mask;
    }
    return &set->slots[i];
}

typedef struct run_reader {
    const char *at;
    const char *end;
    uint64_t words[RUN_WORDS];
    size_t run;
    size_t read;
} run_reader;

static bool next_word(run_reader *r, uint64_t *out) {
    while (r->at < r->end && isspace((unsigned char)*r->at)) {
        ++r->at;
    }
    if (r->at == r->end) {
        return false;
    }
    uint64_t h = 14695981039346656037ULL;
    while (r->at < r->end && !isspace((unsigned char)*r->at)) {
        h = (h ^ (unsigned char)*r->at) * 1099511628211ULL;
        ++r->at;
    }
    *out = h;
    return true;
}

static bool next_run(run_reader *r, uint64_t *out) {
    uint64_t word = 0U;
    while (next_word(r, &word)) {
        memmove(&r->words[0], &r->words[1], (r->run - 1U) * sizeof r->words[0]);
        r->words[r->run - 1U] = word;
        r->read += 1U;
        if (r->read >= r->run) {
            uint64_t h = 0x9E3779B97F4A7C15ULL;
            for (size_t i = 0U; i < r->run; ++i) {
                h = (h ^ r->words[i]) * 0xBF58476D1CE4E5B9ULL;
                h ^= h >> 31U;
            }
            *out = (h != 0U) ? h : 1U;
            return true;
        }
    }
    return false;
}

static bool runs_of(const char *s, size_t len, size_t run, run_set *set) {
    size_t cap = 16U;
    size_t want = 2U * word_count(s, len) + 1U;
    while (cap < want) {
        cap *= 2U;
    }
    set->slots = calloc(cap, sizeof *set->slots);
    set->mask = cap - 1U;
    if (set->slots == NULL) {
        return false;
    }
    run_reader r = {.at = s, .end = s + len, .run = run};
    uint64_t key = 0U;
    while (next_run(&r, &key)) {
        *run_slot(set, key) = key;
    }
    return true;
}

/* True when some run of TEXT stands in BOX, leaving out the runs of BUT when it is given. */
static bool shares_words(const char *text, const char *but, const char *box, size_t box_len) {
    size_t len = strlen(text);
    size_t run = (size_t)RUN_WORDS;
    size_t in_text = word_count(text, len);
    size_t in_box = word_count(box, box_len);
    run = (in_text < run) ? in_text : run;
    run = (in_box < run) ? in_box : run;
    if (run == 0U) {
        return false;
    }
    run_set there = {0};
    run_set not = {0};
    bool found = false;
    if (runs_of(box, box_len, run, &there) && (but == NULL || runs_of(but, strlen(but), run, &not))) {
        run_reader r = {.at = text, .end = text + len, .run = run};
        uint64_t key = 0U;
        while (!found && next_run(&r, &key)) {
            found = *run_slot(&there, key) == key && (but == NULL || *run_slot(&not, key) != key);
        }
    }
    free(there.slots);
    free(not.slots);
    return found;
}

static size_t places(const char *box, size_t box_len, const char *text, size_t len) {
    size_t n = 0U;
    const char *from = box;
    while (len > 0U && (from = memmem(from, box_len - (size_t)(from - box), text, len)) != NULL) {
        from += len;
        ++n;
    }
    return n;
}

/* Of captures with the same text, as many count as the box has places for them, and the latest ones first. */
static bool repeated(const fari_capture_box *cb, size_t at, const char *box, size_t box_len) {
    const char *text = cb->items[at].text;
    size_t later = 0U;
    for (size_t i = at + 1U; i < cb->count; ++i) {
        later += (strcmp(cb->items[i].text, text) == 0) ? 1U : 0U;
    }
    size_t room = (later > 0U) ? places(box, box_len, text, strlen(text)) : 0U;
    return later > 0U && later >= ((room > 0U) ? room : 1U);
}

size_t fari_capture_box_held(const fari_capture_box *cb, const char *box, size_t box_len,
                             const fari_box_capture *out[FARI_BOX_CAPTURES]) {
    size_t n = 0U;
    for (size_t i = 0U; i < cb->count; ++i) {
        const fari_box_capture *c = &cb->items[i];
        bool held = shares_words(c->text, NULL, box, box_len) && !repeated(cb, i, box, box_len);
        for (size_t j = 0U; held && j < cb->count; ++j) {
            const fari_box_capture *o = &cb->items[j];
            if (j != i && strcmp(c->set_aside_by, o->id) == 0) {
                /* The later capture covers this one, unless undoing it left only what they have in common. */
                held = !shares_words(o->text, c->text, box, box_len);
            } else if (j != i && strcmp(o->set_aside_by, c->id) == 0 && strcmp(o->text, c->text) != 0 &&
                       shares_words(o->text, NULL, box, box_len)) {
                held = shares_words(c->text, o->text, box, box_len);
            }
        }
        if (held) {
            out[n++] = c;
        }
    }
    return n;
}

static void drop_at(fari_capture_box *cb, size_t at) {
    free(cb->items[at].text);
    cb->count -= 1U;
    memmove(&cb->items[at], &cb->items[at + 1U], (cb->count - at) * sizeof cb->items[0]);
    cb->items[cb->count] = (fari_box_capture){0};
}

void fari_capture_box_clear(fari_capture_box *cb) {
    while (cb->count > 0U) {
        drop_at(cb, cb->count - 1U);
    }
    free(cb->spoken);
    *cb = (fari_capture_box){0};
}

void fari_capture_box_heard(fari_capture_box *cb, const char *box, size_t box_len) {
    char *copy = malloc(box_len + 1U);
    if (copy == NULL) {
        return;
    }
    memcpy(copy, box, box_len);
    copy[box_len] = '\0';
    free(cb->spoken);
    cb->spoken = copy;
    cb->spoken_len = box_len;
}

static bool same_text(const char *a, size_t a_len, const char *b, size_t b_len) {
    return a_len == b_len && memcmp(a, b, a_len) == 0;
}

/* TEXT as an editor keeps it: plain line breaks, no control characters, nothing blank around it. */
static char *clean_text(const char *text, size_t len, size_t *out_len) {
    char *out = malloc(len + 1U);
    if (out == NULL) {
        return NULL;
    }
    size_t n = 0U;
    for (size_t i = 0U; i < len; ++i) {
        unsigned char c = (unsigned char)text[i];
        if ((c >= 0x20U && c != 0x7FU) || c == '\n' || c == '\t') {
            if (n > 0U || !isspace(c)) {
                out[n++] = (char)c;
            }
        }
    }
    while (n > 0U && isspace((unsigned char)out[n - 1U])) {
        --n;
    }
    out[n] = '\0';
    *out_len = n;
    return out;
}

/* The last place where TEXT stands in BOX, or BOX_LEN. */
static size_t last_place(const char *box, size_t box_len, const char *text, size_t len) {
    size_t at = box_len;
    const char *from = box;
    const char *hit = NULL;
    while (len > 0U && (hit = memmem(from, box_len - (size_t)(from - box), text, len)) != NULL) {
        at = (size_t)(hit - box);
        from = hit + 1;
    }
    return at;
}

bool fari_capture_box_take(fari_capture_box *cb, const char *box, size_t box_len, const char *id, const char *picture,
                           const char *text, size_t text_len, const char *continues, bool replace, fari_box_text *out) {
    size_t len = 0U;
    char *clean = clean_text(text, text_len, &len);
    if (clean == NULL || len == 0U) {
        free(clean);
        return false;
    }
    size_t from = box_len; /* the part of the box the new text takes the place of */
    size_t to = box_len;
    const char *gap = "";
    fari_box_capture *aside = NULL;
    bool whole = blank(box, box_len) || (cb->spoken != NULL && same_text(box, box_len, cb->spoken, cb->spoken_len));
    for (size_t i = 0U; !whole && continues != NULL && continues[0] != '\0' && i < cb->count; ++i) {
        fari_box_capture *c = &cb->items[i];
        size_t at = (strcmp(c->id, continues) == 0) ? last_place(box, box_len, c->text, strlen(c->text)) : box_len;
        if (at < box_len) {
            aside = c;
            from = at;
            to = at + strlen(c->text);
        }
    }
    for (size_t i = 0U; replace && aside == NULL && !whole && i < cb->count; ++i) {
        whole = same_text(box, box_len, cb->items[i].text, strlen(cb->items[i].text));
    }
    const fari_box_capture *held[FARI_BOX_CAPTURES];
    size_t held_count = 0U;
    if (aside == NULL && whole) {
        from = 0U;
        held_count = fari_capture_box_held(cb, box, box_len, held);
    } else if (aside == NULL) {
        while (from > 0U && isspace((unsigned char)box[from - 1U])) {
            --from;
        }
        gap = "\n\n";
    }

    size_t gap_len = strlen(gap);
    size_t total = from + gap_len + len + (box_len - to);
    char *all = malloc(total + 1U);
    if (all == NULL) {
        free(clean);
        return false;
    }
    memcpy(all, box, from);
    memcpy(all + from, gap, gap_len);
    memcpy(all + from + gap_len, clean, len);
    memcpy(all + from + gap_len + len, box + to, box_len - to);
    all[total] = '\0';

    if (aside != NULL) {
        snprintf(aside->set_aside_by, sizeof aside->set_aside_by, "%s", id);
    }
    for (size_t i = 0U; i < held_count; ++i) {
        fari_box_capture *c = &cb->items[held[i] - cb->items];
        snprintf(c->set_aside_by, sizeof c->set_aside_by, "%s", id);
    }
    if (cb->count == (size_t)FARI_BOX_CAPTURES) {
        /* The oldest one whose words are gone, before any that the box still holds. */
        size_t spare = 0U;
        while (spare < cb->count && shares_words(cb->items[spare].text, NULL, all, total)) {
            ++spare;
        }
        drop_at(cb, (spare < cb->count) ? spare : 0U);
    }
    fari_box_capture *c = &cb->items[cb->count++];
    *c = (fari_box_capture){.text = clean};
    snprintf(c->id, sizeof c->id, "%s", id);
    snprintf(c->picture, sizeof c->picture, "%s", (picture != NULL) ? picture : "");
    *out = (fari_box_text){.text = all, .len = total, .caret = from + gap_len + len, .below = gap_len > 0U};
    return true;
}
