#ifndef FARI_CAPTURE_BOX_H
#define FARI_CAPTURE_BOX_H

#include <stdbool.h>
#include <stddef.h>

/* What the compose box holds of screen captures: where the text of a new one goes, and which captures the text in the
 * box still comes from. Everything is decided from the text itself, so undo, redo and any kind of editing agree with
 * it without being followed. */

enum {
    FARI_BOX_CAPTURES = 20, /* as many as `fari` holds */
    FARI_CAPTURE_ID_BYTES = 64,
    FARI_CAPTURE_PATH_BYTES = 512,
};

typedef struct fari_box_capture {
    char id[FARI_CAPTURE_ID_BYTES];
    char picture[FARI_CAPTURE_PATH_BYTES]; /* empty without one */
    char *text;
    char set_aside_by[FARI_CAPTURE_ID_BYTES]; /* the capture whose text took the place of this one's */
} fari_box_capture;

typedef struct fari_capture_box {
    fari_box_capture items[FARI_BOX_CAPTURES]; /* oldest first */
    size_t count;
    char *spoken; /* the text that was last heard */
    size_t spoken_len;
} fari_capture_box;

typedef struct fari_box_text {
    char *text; /* owned by the caller */
    size_t len;
    size_t caret; /* the end of the new text */
    bool below;   /* the new text follows what the box held */
} fari_box_text;

/* Takes the capture ID with TEXT into a box that holds BOX, and gives what the box holds then. The new text replaces an
 * empty box and one that is done with. It replaces the text of the capture CONTINUES wherever that still stands as it
 * came. After any other text it becomes a new paragraph, except that with REPLACE it also takes the place of a capture
 * that has the box for itself, as it came. False leaves BOX as it is. */
bool fari_capture_box_take(fari_capture_box *cb, const char *box, size_t box_len, const char *id, const char *picture,
                           const char *text, size_t text_len, const char *continues, bool replace, fari_box_text *out);

/* The captures BOX still holds words of, oldest first. */
size_t fari_capture_box_held(const fari_capture_box *cb, const char *box, size_t box_len,
                             const fari_box_capture *out[FARI_BOX_CAPTURES]);

/* BOX was heard or is being read, so it is done with while it stands unchanged. */
void fari_capture_box_heard(fari_capture_box *cb, const char *box, size_t box_len);

void fari_capture_box_clear(fari_capture_box *cb);

#endif
