#define _POSIX_C_SOURCE 200809L

#include "pcm_stream.h"

#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void sleep_ms(long ms) {
    struct timespec ts = {.tv_sec = ms / 1000L, .tv_nsec = (ms % 1000L) * 1000000L};
    nanosleep(&ts, NULL);
}

static void write_u32_le(uint8_t p[4], uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
    p[2] = (uint8_t)((v >> 16U) & 0xFFU);
    p[3] = (uint8_t)((v >> 24U) & 0xFFU);
}

static void write_u16_le(uint8_t p[2], uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8U) & 0xFFU);
}

static void *cancel_soon_thread(void *arg) {
    pcm_stream *s = arg;
    sleep_ms(50);
    pcm_stream_cancel(s);
    return NULL;
}

static void test_pcm_stream_growable_peaks_cap_seek_and_cancel_wakeup(void) {
    pcm_stream s = {0};
    assert(pcm_stream_init(&s, 24000U, 1U, 2U, 48000U)); /* 1.0 s RAM cap */

    /* Append 0.1 s (2400 samples = 4800 bytes) -> 5 peak bins of 20 ms each. */
    uint8_t chunk[4800];
    for (size_t i = 0; i < 2400U; ++i) {
        int16_t sv = (i % 2U == 0U) ? 16384 : -16384;
        memcpy(chunk + i * 2U, &sv, 2U);
    }
    assert(pcm_stream_append(&s, chunk, sizeof chunk));
    assert(fabs(pcm_stream_buffered_seconds(&s) - 0.1) < 0.001);

    float peaks[16];
    size_t bins = pcm_stream_copy_peaks(&s, peaks, 16U);
    assert(bins == 5U);
    assert(fabsf(peaks[0] - 0.5f) < 0.02f);

    /* Seeking within written extent succeeds; seeking past written extent fails cleanly. */
    assert(pcm_stream_seek(&s, 2400) == 2400);
    assert(pcm_stream_seek(&s, 9600) == -1);

    /* Reading at offset >= len blocks until cancel wakes it cleanly (no deadlock). */
    pthread_t killer;
    assert(pthread_create(&killer, NULL, cancel_soon_thread, &s) == 0);
    uint8_t out[64];
    int64_t r = pcm_stream_read(&s, 4800U, out, sizeof out);
    assert(r == -1);
    pthread_join(killer, NULL);
    pcm_stream_deinit(&s);

    /* Explicit cap refuses append cleanly without corrupting buffer. */
    assert(pcm_stream_init(&s, 24000U, 1U, 2U, 6000U));
    assert(pcm_stream_append(&s, chunk, sizeof chunk));
    assert(!pcm_stream_append(&s, chunk, sizeof chunk));
    pcm_stream_deinit(&s);
}

static void test_speed_and_appearance_persistence(void) {
    char tmpdir[] = "/tmp/tts-gui-test-XXXXXX";
    assert(mkdtemp(tmpdir) != NULL);
    setenv("XDG_STATE_HOME", tmpdir, 1);
    setenv("XDG_CONFIG_HOME", tmpdir, 1);

    assert(fabs(player_load_saved_speed(1.0) - 1.0) < 0.001);
    assert(player_save_speed(1.35));
    assert(fabs(player_load_saved_speed(1.0) - 1.35) < 0.001);

    player_appearance cfg = player_appearance_default();
    cfg.width = 520U;
    cfg.bottom_margin = 44;
    cfg.accent_rgba = 0xFFD8CF9CU;
    assert(player_appearance_save(&cfg));

    player_appearance loaded = {0};
    assert(player_appearance_load(&loaded));
    assert(loaded.width == 520U);
    assert(loaded.bottom_margin == 44);
    assert(loaded.accent_rgba == 0xFFD8CF9CU);
}

static bool send_ipc(const char *sock_path, const char *req, char *resp, size_t cap) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    struct sockaddr_un addr = {0};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
        close(fd);
        return false;
    }
    ssize_t w = write(fd, req, strlen(req));
    ssize_t r = (w > 0) ? read(fd, resp, cap - 1U) : -1;
    close(fd);
    if (r <= 0) {
        return false;
    }
    resp[r] = '\0';
    return true;
}

static void test_live_libmpv_tts_player_ipc_roundtrip(void) {
    const char *bin = getenv("TTS_PLAYER_BIN");
    if (bin == NULL || access(bin, X_OK) != 0) {
        return;
    }
    char sock_path[128];
    snprintf(sock_path, sizeof sock_path, "/tmp/tts-player-test-%d.sock", (int)getpid());
    unlink(sock_path);

    int pipefd[2];
    assert(pipe(pipefd) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        dup2(pipefd[0], STDIN_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);
        execl(bin, bin, "--no-window", "--audio-device", "null", "--linger", "10", "--control-socket", sock_path,
              "--route", "fixture:tone", (char *)NULL);
        _exit(127);
    }
    close(pipefd[0]);

    /* Write TTSPCM01 header + 1.0s of 24 kHz PCM + clean EOF frame. */
    uint8_t hdr[20] = {0};
    memcpy(hdr, TTS_PCM_MAGIC, 8U);
    write_u32_le(hdr + 8, 24000U);
    write_u16_le(hdr + 12, 1U);
    write_u16_le(hdr + 14, 2U);
    write_u32_le(hdr + 16, 0U);
    assert(write(pipefd[1], hdr, sizeof hdr) == (ssize_t)sizeof hdr);

    uint8_t flen[4];
    size_t pcm_bytes = 24000U * 2U;
    uint8_t *pcm = calloc(1, pcm_bytes);
    assert(pcm != NULL);
    write_u32_le(flen, (uint32_t)pcm_bytes);
    assert(write(pipefd[1], flen, 4U) == 4);
    assert(write(pipefd[1], pcm, pcm_bytes) == (ssize_t)pcm_bytes);
    free(pcm);
    write_u32_le(flen, 0U);
    assert(write(pipefd[1], flen, 4U) == 4);
    close(pipefd[1]);

    /* Wait up to 2s for IPC socket to appear and verify pause/speed/replay/stop verbs. */
    char resp[512] = "";
    bool ready = false;
    for (int i = 0; i < 100; ++i) {
        if (send_ipc(sock_path, "{\"verb\": \"status\"}\n", resp, sizeof resp)) {
            ready = true;
            break;
        }
        sleep_ms(20);
    }
    assert(ready);
    assert(strstr(resp, "\"ok\": true") != NULL);

    assert(send_ipc(sock_path, "{\"verb\": \"pause\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": true") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"speed\", \"arg\": \"1.5\"}\n", resp, sizeof resp));
    assert(strstr(resp, "1.500") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"replay\"}\n", resp, sizeof resp));
    assert(strstr(resp, "\"paused\": false") != NULL);
    assert(send_ipc(sock_path, "{\"verb\": \"stop\"}\n", resp, sizeof resp));

    int wstatus = 0;
    assert(waitpid(pid, &wstatus, 0) == pid);
    assert(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    unlink(sock_path);
}

int main(void) {
    test_pcm_stream_growable_peaks_cap_seek_and_cancel_wakeup();
    test_speed_and_appearance_persistence();
    test_live_libmpv_tts_player_ipc_roundtrip();
    puts("test_gui: OK");
    return 0;
}
