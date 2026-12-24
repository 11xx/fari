#include "forget.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static bool push_step(fari_forget *f, fari_forget_verb verb, const char *id) {
    if (f->count >= (size_t)FARI_FORGET_MAX_STEPS) {
        return false;
    }
    fari_forget_step *step = &f->steps[f->count];
    *step = (fari_forget_step){.verb = verb};
    snprintf(step->id, sizeof step->id, "%s", id);
    f->count += 1U;
    return true;
}

bool fari_forget_delete(fari_forget *f, const fari_recent_reading *item, int32_t row, uint64_t now_ms) {
    /* Room for this command, for erasing the reading on offer, and for whatever ends this offer. */
    if (item->id[0] == '\0' || f->count + 3U > (size_t)FARI_FORGET_MAX_STEPS) {
        return false;
    }
    if (f->offered) {
        (void)push_step(f, FARI_FORGET_ERASE, f->item.id);
    }
    (void)push_step(f, FARI_FORGET_SET_ASIDE, item->id);
    f->offered = true;
    f->item = *item;
    f->row = row;
    f->offered_until_ms = now_ms + (uint64_t)FARI_FORGET_UNDO_MS;
    f->failed_until_ms = 0U;
    return true;
}

bool fari_forget_undo(fari_forget *f, fari_recent_reading *item, int32_t *row) {
    if (!f->offered) {
        return false;
    }
    f->offered = false;
    *item = f->item;
    *row = f->row;
    const fari_forget_step *last = (f->count > 0U) ? &f->steps[f->count - 1U] : NULL;
    bool running = f->pid > 0 && f->count == 1U;
    if (last != NULL && !running && last->verb == FARI_FORGET_SET_ASIDE && strcmp(last->id, item->id) == 0) {
        f->count -= 1U; /* the deletion never started */
        return true;
    }
    return push_step(f, FARI_FORGET_RESTORE, item->id);
}

static pid_t start_step(const fari_forget_step *step, const char *cli_bin) {
    pid_t pid = fork();
    if (pid != 0) {
        return pid;
    }
    int null_fd = open("/dev/null", O_RDWR);
    if (null_fd >= 0) {
        (void)dup2(null_fd, STDIN_FILENO);
        (void)dup2(null_fd, STDOUT_FILENO);
        if (null_fd > STDERR_FILENO) {
            close(null_fd);
        }
    }
    const char *verb = (step->verb == FARI_FORGET_RESTORE) ? "restore" : "delete";
    const char *aside = (step->verb == FARI_FORGET_SET_ASIDE) ? "--set-aside" : NULL;
    execlp(cli_bin, cli_bin, "library", verb, step->id, aside, (char *)NULL);
    _exit(127);
}

static void drop_first_step(fari_forget *f) {
    f->pid = 0;
    f->count -= 1U;
    memmove(&f->steps[0], &f->steps[1], f->count * sizeof f->steps[0]);
}

unsigned fari_forget_poll(fari_forget *f, const char *cli_bin, uint64_t now_ms) {
    unsigned news = FARI_FORGET_QUIET;
    if (f->offered && now_ms >= f->offered_until_ms && push_step(f, FARI_FORGET_ERASE, f->item.id)) {
        f->offered = false;
        news |= FARI_FORGET_OFFER_OVER;
    }
    if (f->failed_until_ms != 0U && now_ms >= f->failed_until_ms) {
        f->failed_until_ms = 0U;
        news |= FARI_FORGET_OFFER_OVER;
    }
    if (f->pid > 0) {
        int status = 0;
        pid_t reaped = waitpid(f->pid, &status, WNOHANG);
        if (reaped == 0 || (reaped < 0 && errno == EINTR)) {
            return news;
        }
        bool ok = reaped > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
        fari_forget_step done = f->steps[0];
        drop_first_step(f);
        if (!ok) {
            news |= FARI_FORGET_FAILED;
            f->failed_until_ms = now_ms + (uint64_t)FARI_FORGET_FAILED_MS;
            f->offered = f->offered && strcmp(f->item.id, done.id) != 0;
        }
        if (f->count == 0U) {
            news |= FARI_FORGET_SETTLED;
        }
    }
    if (f->count > 0U) {
        f->pid = start_step(&f->steps[0], cli_bin);
        if (f->pid < 0) {
            drop_first_step(f);
            f->failed_until_ms = now_ms + (uint64_t)FARI_FORGET_FAILED_MS;
            news |= FARI_FORGET_FAILED | (f->count == 0U ? FARI_FORGET_SETTLED : 0U);
        }
    }
    return news;
}

bool fari_forget_hides(const fari_forget *f, const char *id) {
    bool hidden = false;
    for (size_t i = 0U; i < f->count; ++i) {
        if (strcmp(f->steps[i].id, id) == 0) {
            hidden = f->steps[i].verb != FARI_FORGET_RESTORE;
        }
    }
    return hidden;
}

bool fari_forget_failed_active(const fari_forget *f, uint64_t now_ms) {
    return f->failed_until_ms > now_ms;
}

int fari_forget_timeout_ms(const fari_forget *f, uint64_t now_ms) {
    if (f->pid > 0) {
        return 50;
    }
    if (f->count > 0U) {
        return 0;
    }
    uint64_t due = f->offered ? f->offered_until_ms : 0U;
    if (f->failed_until_ms != 0U && (due == 0U || f->failed_until_ms < due)) {
        due = f->failed_until_ms;
    }
    if (due == 0U) {
        return -1;
    }
    return (due > now_ms) ? (int)(due - now_ms) : 0;
}

void fari_forget_finish(fari_forget *f, const char *cli_bin) {
    if (f->offered && push_step(f, FARI_FORGET_ERASE, f->item.id)) {
        f->offered = false;
    }
    while (f->count > 0U) {
        pid_t pid = (f->pid > 0) ? f->pid : start_step(&f->steps[0], cli_bin);
        while (pid > 0 && waitpid(pid, NULL, 0) < 0 && errno == EINTR) {
        }
        drop_first_step(f);
    }
}
