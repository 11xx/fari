#ifndef FARI_GUI_READING_H
#define FARI_GUI_READING_H

#include <stdbool.h>
#include <stddef.h>
#include <sys/types.h>

/* What belongs to one reading: the accents its route offers, and what the reading reports about itself. */

enum {
    FARI_MAX_ACCENTS = 32,
    FARI_MAX_FACT_VOICES = 24,
    FARI_STEER_MAX_BYTES = 1000, /* within the 1000 characters a request accepts */
    FARI_STEER_MAX_LINES = 3,
};

/* The accent value that asks for no accent, as opposed to an unset preference. */
#define FARI_ACCENT_NATURAL "natural"

typedef struct fari_accent {
    char id[40];
    char label[40];
    char support[16]; /* native, directed, unverified, unavailable; empty when unreported */
} fari_accent;

typedef struct fari_accent_list {
    char route[96];
    fari_accent items[FARI_MAX_ACCENTS];
    size_t count;
} fari_accent_list;

typedef struct fari_fact_voice {
    char speaker[64];
    char voice[64];
    char accent[40];
} fari_fact_voice;

/* Lasting facts about a reading, as opposed to its passing notices. */
typedef struct fari_reading_facts {
    bool has_altered;
    bool altered;
    char change_summary[256];
    bool has_cast;
    fari_fact_voice cast[FARI_MAX_FACT_VOICES];
    size_t cast_count;
} fari_reading_facts;

/* Reads `accents` from a `fari voices --json` envelope. A route that reports none gives an empty list. */
bool fari_accents_parse_json(const char *json, fari_accent_list *out);
const fari_accent *fari_accent_find(const fari_accent_list *list, const char *id);
/* The choice DIR steps from CURRENT: unset, then "natural" when WITH_NATURAL, then each accent, wrapping.
 * A value the route does not list counts as unset. OUT is empty for unset. */
void fari_accent_step(const fari_accent_list *list, const char *current, int dir, bool with_natural, char *out,
                      size_t cap);
/* Display name of ID, or UNSET when it is empty. */
void fari_accent_label(const fari_accent_list *list, const char *id, const char *unset, char *out, size_t cap);
/* A short warning when the route may not follow the accent ID. False when there is nothing to warn about. */
bool fari_accent_warning(const fari_accent_list *list, const char *id, char *out, size_t cap);

/* Whether ROUTE speaks with voices of FAMILY, by the same names as catalog.route_family in Python. */
bool fari_route_in_family(const char *route, const char *family);

/* Takes over the facts EV carries and keeps those it leaves out. */
void fari_reading_facts_merge(fari_reading_facts *facts, const fari_reading_facts *ev);

/* One-line text for a command argument: line breaks and control bytes become spaces, ends trimmed.
 * Returns the length written, zero when nothing remains. */
size_t fari_steer_clean(const char *text, size_t len, char *out, size_t cap);

/* A child process whose standard output is collected without blocking. */
typedef struct fari_capture {
    pid_t pid; /* zero or less when idle */
    int fd;    /* meaningful only while pid is positive */
    char *buf;
    size_t len;
    size_t cap;
} fari_capture;

typedef enum fari_capture_state {
    FARI_CAPTURE_IDLE = 0,
    FARI_CAPTURE_RUNNING,
    FARI_CAPTURE_DONE,
    FARI_CAPTURE_FAILED,
} fari_capture_state;

bool fari_capture_start(fari_capture *c, char *const argv[]);
/* DONE and FAILED are reported once; buf stays readable until the next start or stop. */
fari_capture_state fari_capture_poll(fari_capture *c);
void fari_capture_stop(fari_capture *c);

#endif
