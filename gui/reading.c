#define _GNU_SOURCE
#include "reading.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum { CAPTURE_MAX_BYTES = 256 * 1024 };

const fari_accent *fari_accent_find(const fari_accent_list *list, const char *id) {
    if (list == NULL || id == NULL || id[0] == '\0') {
        return NULL;
    }
    for (size_t i = 0U; i < list->count; ++i) {
        if (strcasecmp(list->items[i].id, id) == 0) {
            return &list->items[i];
        }
    }
    return NULL;
}

void fari_accent_step(const fari_accent_list *list, const char *current, int dir, bool with_natural, char *out,
                      size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    size_t lead = with_natural ? 2U : 1U;
    size_t total = lead + ((list != NULL) ? list->count : 0U);
    size_t at = 0U;
    const fari_accent *cur = fari_accent_find(list, current);
    if (cur != NULL) {
        at = lead + (size_t)(cur - list->items);
    } else if (with_natural && current != NULL && strcmp(current, FARI_ACCENT_NATURAL) == 0) {
        at = 1U;
    }
    at = (dir > 0) ? (at + 1U) % total : (at + total - 1U) % total;
    char next[40] = "";
    if (at >= lead) {
        snprintf(next, sizeof next, "%s", list->items[at - lead].id);
    } else if (at == 1U) {
        snprintf(next, sizeof next, "%s", FARI_ACCENT_NATURAL);
    }
    snprintf(out, cap, "%s", next);
}

void fari_accent_label(const fari_accent_list *list, const char *id, const char *unset, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return;
    }
    if (id == NULL || id[0] == '\0') {
        snprintf(out, cap, "%s", (unset != NULL) ? unset : "");
        return;
    }
    const fari_accent *a = fari_accent_find(list, id);
    if (a != NULL && a->label[0] != '\0') {
        snprintf(out, cap, "%s", a->label);
        return;
    }
    snprintf(out, cap, "%s", id);
    out[0] = (char)toupper((unsigned char)out[0]);
}

bool fari_accent_warning(const fari_accent_list *list, const char *id, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return false;
    }
    out[0] = '\0';
    if (list == NULL || list->count == 0U || id == NULL || id[0] == '\0' || strcmp(id, FARI_ACCENT_NATURAL) == 0) {
        return false;
    }
    const fari_accent *a = fari_accent_find(list, id);
    const char *support = (a != NULL) ? a->support : "unverified";
    char label[40];
    fari_accent_label(list, id, "", label, sizeof label);
    if (strcmp(support, "unverified") == 0) {
        snprintf(out, cap, "%s may not hold", label);
        return true;
    }
    if (strcmp(support, "unavailable") == 0) {
        snprintf(out, cap, "No %s on this voice", label);
        return true;
    }
    return false;
}

static void choice_add(fari_accent_choices *c, const char *id, const char *label) {
    if (c->count < sizeof c->items / sizeof c->items[0]) {
        fari_accent_choice *slot = &c->items[c->count++];
        snprintf(slot->id, sizeof slot->id, "%s", id);
        snprintf(slot->label, sizeof slot->label, "%s", label);
    }
}

size_t fari_accent_choices_find(const fari_accent_choices *choices, const char *id) {
    for (size_t i = 0U; choices != NULL && id != NULL && i < choices->count; ++i) {
        if (strcasecmp(choices->items[i].id, id) == 0) {
            return i;
        }
    }
    return SIZE_MAX;
}

void fari_accent_choices_build(const fari_accent_list *list, const char *current, fari_accent_choices *out) {
    static const char *const order[] = {"native", "directed", "", "unverified"};
    *out = (fari_accent_choices){0};
    choice_add(out, "", "Usual");
    choice_add(out, FARI_ACCENT_NATURAL, "Natural");
    for (size_t k = 0U; list != NULL && k < sizeof order / sizeof order[0]; ++k) {
        for (size_t i = 0U; i < list->count; ++i) {
            if (strcmp(list->items[i].support, order[k]) == 0) {
                char label[40];
                fari_accent_label(list, list->items[i].id, "", label, sizeof label);
                choice_add(out, list->items[i].id, label);
            }
        }
    }
    if (current != NULL && fari_accent_choices_find(out, current) == SIZE_MAX) {
        char label[40];
        fari_accent_label(list, current, "", label, sizeof label);
        choice_add(out, current, label);
    }
}

void fari_reading_voice_label(const fari_accent_list *list, const char *accent, const char *gender, bool surprise,
                              const char *unset, char *out, size_t cap) {
    if (surprise) {
        snprintf(out, cap, "Surprise me");
        return;
    }
    char who[16];
    snprintf(who, sizeof who, "%s", (gender != NULL) ? gender : "");
    if (accent == NULL || accent[0] == '\0') {
        who[0] = (char)toupper((unsigned char)who[0]);
        snprintf(out, cap, "%s", (who[0] != '\0') ? who : unset);
        return;
    }
    char label[40];
    fari_accent_label(list, accent, "", label, sizeof label);
    snprintf(out, cap, "%s%s%s", label, (who[0] != '\0') ? ", " : "", who);
}

/* The article a description still needs, empty when it brings its own. */
static const char *missing_article(const char *about) {
    if (strncasecmp(about, "a ", 2U) == 0 || strncasecmp(about, "an ", 3U) == 0 || strncasecmp(about, "the ", 4U) == 0) {
        return "";
    }
    size_t digits = strspn(about, "0123456789");
    if (digits > 0U) {
        bool vowel = about[0] == '8' || (digits == 2U && (strncmp(about, "11", 2U) == 0 || strncmp(about, "18", 2U) == 0));
        return vowel ? "an " : "a ";
    }
    return (strchr("aeiouAEIOU", about[0]) != NULL) ? "an " : "a ";
}

void fari_read_by_line(const fari_fact_voice *v, const char *name, bool bare, char *out, size_t cap) {
    const char *article = (v->about[0] != '\0') ? missing_article(v->about) : "";
    const char *who = (v->about[0] != '\0') ? v->about : ((v->label[0] != '\0') ? v->label : name);
    snprintf(out, cap, "%s%s%s", bare ? "" : "Read by ", article, who);
    out[0] = (char)toupper((unsigned char)out[0]);
}

bool fari_route_in_family(const char *route, const char *family) {
    if (route == NULL || family == NULL || route[0] == '\0' || family[0] == '\0') {
        return false;
    }
    if (strcasestr(route, "kokoro") != NULL) {
        return strcmp(family, "kokoro") == 0;
    }
    if (strcasestr(route, "gemini") != NULL) {
        return strcmp(family, "gemini") == 0;
    }
    if (strcasestr(route, "eleven") != NULL) {
        return strcmp(family, "elevenlabs") == 0;
    }
    if (strncasecmp(route, "openai:", 7U) == 0) {
        return strcmp(family, "openai") == 0;
    }
    if (strncasecmp(route, "openrouter:", 11U) != 0 || strncmp(family, "openrouter", 10U) != 0) {
        return false;
    }
    if (strcasestr(route, "qwen3") != NULL) {
        return strcmp(family, "openrouter-qwen3") == 0;
    }
    const char *slug = route + 11;
    const char *slash = strchr(slug, '/');
    slug = (slash != NULL) ? slash + 1 : slug;
    const char *tail = (family[10] == '-') ? family + 11 : family + 10;
    for (; *slug != '\0' && *tail != '\0'; ++slug, ++tail) {
        char c = (*slug == '_') ? '-' : (char)tolower((unsigned char)*slug);
        if (c != *tail) {
            return false;
        }
    }
    return *slug == *tail;
}

const char *fari_reading_language(const char *tag) {
    static const struct {
        char tag[3];
        const char *name;
    } NAMES[] = {
        {"ar", "Arabic"},    {"bg", "Bulgarian"},  {"bn", "Bengali"},    {"ca", "Catalan"},   {"cs", "Czech"},
        {"da", "Danish"},    {"de", "German"},     {"el", "Greek"},      {"es", "Spanish"},   {"fa", "Persian"},
        {"fi", "Finnish"},   {"fr", "French"},     {"gl", "Galician"},   {"gu", "Gujarati"},  {"he", "Hebrew"},
        {"hi", "Hindi"},     {"hu", "Hungarian"},  {"hy", "Armenian"},   {"id", "Indonesian"}, {"it", "Italian"},
        {"ja", "Japanese"},  {"ka", "Georgian"},   {"kn", "Kannada"},    {"ko", "Korean"},    {"ml", "Malayalam"},
        {"mr", "Marathi"},   {"nb", "Norwegian"},  {"ne", "Nepali"},     {"nl", "Dutch"},     {"pa", "Punjabi"},
        {"pl", "Polish"},    {"pt", "Portuguese"}, {"ro", "Romanian"},   {"ru", "Russian"},   {"sr", "Serbian"},
        {"sv", "Swedish"},   {"ta", "Tamil"},      {"te", "Telugu"},     {"th", "Thai"},      {"tr", "Turkish"},
        {"uk", "Ukrainian"}, {"ur", "Urdu"},       {"vi", "Vietnamese"}, {"zh", "Chinese"},
    };
    size_t len = (tag != NULL) ? strcspn(tag, "-_") : 0U;
    if (len == 0U || strcasecmp(tag, "auto") == 0 || (len == 2U && strncasecmp(tag, "en", 2U) == 0)) {
        return NULL;
    }
    for (size_t i = 0U; len == 2U && i < sizeof NAMES / sizeof NAMES[0]; ++i) {
        if (strncasecmp(tag, NAMES[i].tag, 2U) == 0) {
            return NAMES[i].name;
        }
    }
    return tag;
}

void fari_text_reader_line(const fari_text_reader *r, char *out, size_t cap) {
    bool ready = strcmp(r->state, "ready") == 0 || strcmp(r->state, "unchecked") == 0;
    bool direct = strcmp(r->reader, "tesseract") == 0;
    if (!r->rotulus) {
        if (ready && r->label[0] != '\0') {
            snprintf(out, cap, "%s. Rotulus is not installed", r->label);
        } else {
            snprintf(out, cap, "%s", direct ? "Rotulus and Tesseract are not installed" : "Rotulus is not installed");
        }
        return;
    }
    const char *state = "";
    if (!ready) {
        state = (direct || strcmp(r->state, "not-enabled") == 0) ? ", not installed"
                : (strcmp(r->state, "damaged") == 0)             ? ", damaged"
                                                                 : ", not available";
    }
    int n = (r->label[0] != '\0') ? snprintf(out, cap, "%s%s", r->label, state)
                                  : snprintf(out, cap, "No text reader is ready");
    if (n < 0 || (size_t)n >= cap) {
        return;
    }
    size_t at = (size_t)n;
    if (r->network[0] != '\0') {
        snprintf(out + at, cap - at, ", sends pictures to %s", r->network);
    } else if (r->suggested[0] != '\0') {
        n = snprintf(out + at, cap - at, ". %s can be added", r->suggested);
        at += (n > 0) ? (size_t)n : 0U;
        if (r->suggested_bytes > 0.0 && at < cap) {
            snprintf(out + at, cap - at, ", %.0f MB", fmax(1.0, round(r->suggested_bytes / 1e6)));
        }
    }
}

void fari_first_sentence(const char *text, char *out, size_t cap) {
    const char *stop = strstr(text, ". ");
    size_t len = (stop != NULL) ? (size_t)(stop - text) : strlen(text);
    if (stop == NULL && len > 0U && text[len - 1U] == '.') {
        --len;
    }
    (void)fari_steer_clean(text, len, out, cap);
}

void fari_reading_facts_merge(fari_reading_facts *facts, const fari_reading_facts *ev) {
    if (facts == NULL || ev == NULL) {
        return;
    }
    if (ev->has_altered) {
        facts->has_altered = true;
        facts->altered = ev->altered;
        if (!ev->altered) {
            facts->change_summary[0] = '\0';
        }
    }
    if (ev->change_summary[0] != '\0') {
        memcpy(facts->change_summary, ev->change_summary, sizeof facts->change_summary);
    }
    if (ev->has_cast) {
        facts->has_cast = true;
        memcpy(facts->cast, ev->cast, sizeof facts->cast);
        facts->cast_count = ev->cast_count;
    }
    if (ev->language[0] != '\0') {
        memcpy(facts->language, ev->language, sizeof facts->language);
    }
}

size_t fari_steer_clean(const char *text, size_t len, char *out, size_t cap) {
    if (out == NULL || cap == 0U) {
        return 0U;
    }
    size_t n = 0U;
    size_t i = 0U;
    for (; text != NULL && i < len && n + 1U < cap; ++i) {
        unsigned char c = (unsigned char)text[i];
        if (c < 0x20U || c == 0x7FU) {
            c = ' ';
        }
        if (c == ' ' && (n == 0U || out[n - 1U] == ' ')) {
            continue;
        }
        out[n++] = (char)c;
    }
    /* A cut never leaves part of a character behind. */
    if (text != NULL && i < len && ((unsigned char)text[i] & 0xC0U) == 0x80U) {
        while (n > 0U && ((unsigned char)out[n - 1U] & 0xC0U) == 0x80U) {
            --n;
        }
        n -= (n > 0U) ? 1U : 0U;
    }
    while (n > 0U && out[n - 1U] == ' ') {
        --n;
    }
    out[n] = '\0';
    return n;
}

static void capture_close(fari_capture *c) {
    if (c->pid > 0 && c->fd >= 0) {
        close(c->fd);
    }
    c->fd = -1;
}

void fari_capture_stop(fari_capture *c) {
    if (c->pid > 0) {
        capture_close(c);
        (void)kill(c->pid, SIGKILL);
        while (waitpid(c->pid, NULL, 0) < 0 && errno == EINTR) {
        }
    }
    free(c->buf);
    *c = (fari_capture){.fd = -1};
}

bool fari_capture_start(fari_capture *c, char *const argv[]) {
    fari_capture_stop(c);
    int out[2];
    if (pipe2(out, O_CLOEXEC) != 0) {
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(out[0]);
        close(out[1]);
        return false;
    }
    if (pid == 0) {
        int null_fd = open("/dev/null", O_RDWR | O_CLOEXEC);
        if (null_fd >= 0) {
            (void)dup2(null_fd, STDIN_FILENO);
            (void)dup2(null_fd, STDERR_FILENO);
        }
        (void)dup2(out[1], STDOUT_FILENO);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(out[1]);
    (void)fcntl(out[0], F_SETFL, O_NONBLOCK);
    c->pid = pid;
    c->fd = out[0];
    return true;
}

fari_capture_state fari_capture_poll(fari_capture *c) {
    if (c->pid <= 0) {
        return FARI_CAPTURE_IDLE;
    }
    while (c->fd >= 0) {
        if (c->len + 4096U > c->cap) {
            size_t cap = (c->cap == 0U) ? 8192U : 2U * c->cap;
            char *grown = (cap <= (size_t)CAPTURE_MAX_BYTES) ? realloc(c->buf, cap) : NULL;
            if (grown == NULL) {
                fari_capture_stop(c);
                return FARI_CAPTURE_FAILED;
            }
            c->buf = grown;
            c->cap = cap;
        }
        ssize_t r = read(c->fd, c->buf + c->len, c->cap - c->len - 1U);
        if (r > 0) {
            c->len += (size_t)r;
            c->buf[c->len] = '\0';
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else if (r < 0 && errno == EAGAIN) {
            return FARI_CAPTURE_RUNNING;
        } else {
            capture_close(c);
        }
    }
    int st = 0;
    pid_t r = waitpid(c->pid, &st, WNOHANG);
    if (r == 0 || (r < 0 && errno == EINTR)) {
        return FARI_CAPTURE_RUNNING;
    }
    c->pid = 0;
    return (r > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 0 && c->len > 0U) ? FARI_CAPTURE_DONE : FARI_CAPTURE_FAILED;
}
