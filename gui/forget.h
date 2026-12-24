/* Deleting readings from the overlay: one offer to undo, and the fari commands that carry it out. */
#ifndef FARI_FORGET_H
#define FARI_FORGET_H

#include "ui_layout.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

enum {
    FARI_FORGET_MAX_STEPS = 16,
    FARI_FORGET_UNDO_MS = 10000,
    FARI_FORGET_FAILED_MS = 5000,
};

typedef enum fari_forget_verb {
    FARI_FORGET_SET_ASIDE = 0, /* hide the reading, restorable */
    FARI_FORGET_RESTORE,
    FARI_FORGET_ERASE,
} fari_forget_verb;

typedef struct fari_forget_step {
    fari_forget_verb verb;
    char id[64];
} fari_forget_step;

/* What fari_forget_poll observed since the last call. */
typedef enum fari_forget_news {
    FARI_FORGET_QUIET = 0,
    FARI_FORGET_SETTLED = 1U << 0U,    /* every command has finished: the readings list is worth refetching */
    FARI_FORGET_FAILED = 1U << 1U,     /* a command failed; fari_forget_failed_active reports it for a while */
    FARI_FORGET_OFFER_OVER = 1U << 2U, /* the undo offer or the failure message ran out */
} fari_forget_news;

/* STEPS[0] is running while PID is positive. Commands run one at a time, in order. */
typedef struct fari_forget {
    fari_forget_step steps[FARI_FORGET_MAX_STEPS];
    size_t count;
    pid_t pid;
    bool offered;
    fari_recent_reading item;
    int32_t row; /* where ITEM stood in the recent list, -1 when it was not listed */
    uint64_t offered_until_ms;
    uint64_t failed_until_ms;
} fari_forget;

/* Sets ITEM aside and offers to undo it. A reading still on offer is erased. False when nothing was queued. */
bool fari_forget_delete(fari_forget *f, const fari_recent_reading *item, int32_t row, uint64_t now_ms);

/* Takes the offer back: hands out the reading and its row, and restores it. False when nothing is on offer. */
bool fari_forget_undo(fari_forget *f, fari_recent_reading *item, int32_t *row);

/* Reaps and starts commands and ends the offer on time. Returns a set of fari_forget_news. */
unsigned fari_forget_poll(fari_forget *f, const char *cli_bin, uint64_t now_ms);

/* True for a reading that is being deleted while a listing may still show it. */
bool fari_forget_hides(const fari_forget *f, const char *id);

bool fari_forget_failed_active(const fari_forget *f, uint64_t now_ms);

/* Milliseconds until fari_forget_poll has something to do, or -1. */
int fari_forget_timeout_ms(const fari_forget *f, uint64_t now_ms);

/* Runs whatever is left, including the erasing of a reading on offer, and waits for it. */
void fari_forget_finish(fari_forget *f, const char *cli_bin);

#endif
