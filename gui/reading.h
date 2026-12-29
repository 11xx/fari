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

/* What one reading, or every reading, does about its voice. */
typedef enum fari_voice_choice {
    FARI_VOICE_SAME = 0, /* one voice for everything */
    FARI_VOICE_MATCHING, /* a drawn voice with the preferred accent and gender */
    FARI_VOICE_SURPRISE, /* any voice at all */
} fari_voice_choice;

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
    char label[64];  /* display name, empty when unreported */
    char about[128]; /* who the voice sounds like, empty when unreported */
    bool drawn;      /* chance picked it */
} fari_fact_voice;

/* The accents one reading can be given, in the order they are offered. */
typedef struct fari_accent_choice {
    char id[40]; /* empty keeps the saved accent */
    char label[40];
} fari_accent_choice;

typedef struct fari_accent_choices {
    fari_accent_choice items[FARI_MAX_ACCENTS + 3];
    size_t count;
} fari_accent_choices;

/* Lasting facts about a reading, as opposed to its passing notices. */
typedef struct fari_reading_facts {
    bool has_altered;
    bool altered;
    char change_summary[256];
    bool has_cast;
    fari_fact_voice cast[FARI_MAX_FACT_VOICES];
    size_t cast_count;
    char language[24]; /* BCP 47 tag of the text, empty when unknown */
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

/* The saved accent first, then none, then every accent LIST can speak, surest first. CURRENT is always among
 * them, so a choice made for another route stays visible. */
void fari_accent_choices_build(const fari_accent_list *list, const char *current, fari_accent_choices *out);
size_t fari_accent_choices_find(const fari_accent_choices *choices, const char *id);
/* "British, female", "Surprise me", or UNSET when nothing is chosen. */
void fari_reading_voice_label(const fari_accent_list *list, const char *accent, const char *gender, bool surprise,
                              const char *unset, char *out, size_t cap);
/* One line naming who speaks: "Read by a 49-year-old radio host from Winchester". NAME stands in for a voice
 * that reports neither a description nor a label. BARE leaves "Read by" out, where the speaker is already named. */
void fari_read_by_line(const fari_fact_voice *v, const char *name, bool bare, char *out, size_t cap);

/* Whether ROUTE speaks with voices of FAMILY, by the same names as catalog.route_family in Python. */
bool fari_route_in_family(const char *route, const char *family);

/* English name of the language a reading is in, NULL for English and for a text whose language is unknown.
 * A tag without a listed name stands for itself. */
const char *fari_reading_language(const char *tag);

/* Which reader recognizes the text of captures, as `fari region reader` tells it. */
typedef struct fari_text_reader {
    bool known;    /* a report was read */
    bool rotulus;  /* installed */
    bool settings; /* it has a settings card to open */
    char reader[96];
    char label[64];
    char state[24]; /* ready, not-enabled, damaged, unavailable, unchecked */
    char network[64]; /* where pictures are sent, empty when they stay here */
    char suggested[64]; /* name of a preferred reader that only misses its download */
    double suggested_bytes;
} fari_text_reader;

/* Reads a `fari region reader --json` envelope. OUT is untouched when it returns false. */
bool fari_text_reader_parse_json(const char *json, fari_text_reader *out);
/* One line for a settings row: "Tesseract. PP-OCR small can be added, 39 MB". */
void fari_text_reader_line(const fari_text_reader *r, char *out, size_t cap);

/* The first sentence of TEXT without its full stop, for a line that is short. */
void fari_first_sentence(const char *text, char *out, size_t cap);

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
