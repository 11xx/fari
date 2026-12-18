# Playback Contracts

This document specifies the four published playback interfaces between the `fari` pipeline and any player frontend (`fari-ui`, the plain `mpv` fallback, or external controllers).

## 1. Framed PCM Stream Header

`fari-ui` receives both live synthesis and `fari replay` audio over standard input using a fixed framed PCM wire format:

- **20-byte stream header (little-endian):**
  - Bytes `0..7`: ASCII magic `FARIPCM1`
  - Bytes `8..11`: `uint32` `sample_rate` (fixed within a run; e.g. `24000` or `48000`)
  - Bytes `12..13`: `uint16` `channels` (`1` mono)
  - Bytes `14..15`: `uint16` `sample_width` (`2` bytes signed 16-bit little-endian PCM)
  - Bytes `16..19`: `uint32` `flags` (`0`) — total 20 bytes (`<8sIHHI`)
- **Framed chunks:** repeated `<I` (`uint32` little-endian payload byte length) followed by exact PCM bytes.
- **Clean EOF:** `<I` length `0`.

Non-Opus sample rates (such as `44100` Hz) are resampled to an Opus-valid rate (`48000` Hz) when encoding retained Opus artifacts. Plain `mpv` fallback receives raw `s16le` PCM with `--demuxer-rawaudio-rate=<sample_rate>`.

## 2. Runtime Session File (`$XDG_RUNTIME_DIR/fari/session.json`)

While a player is active, `fari` atomically publishes `$XDG_RUNTIME_DIR/fari/session.json`:

```json
{
  "schema": "fari/session-1",
  "pid": 12345,
  "player_kind": "mpv",
  "route": "local:kokoro",
  "setup": "",
  "run_path": "/path/to/run",
  "sample_rate": 24000,
  "control_socket": "/run/user/1000/fari/player-12345.sock",
  "timeline_path": "/path/to/run/timeline.jsonl",
  "linger_seconds": 600.0,
  "started_at": "2026-12-18T13:00:00+00:00"
}
```

Stale session files whose PID is no longer alive are reclaimed automatically on read. Starting a new player preempts any live player recorded in `session.json`.

## 3. Control Socket Verbs (`fari control <verb> [arg]`)

Players expose a Unix domain socket named in `session.json`'s `control_socket` supporting eight verbs:

- `pause`, `resume`, `toggle`
- `seek <delta_or_pos>` (clamped to buffered/seekable extent; returns actual post-seek `time_pos`)
- `speed <float>`
- `replay` (seeks to `0` and unpauses)
- `stop` (terminates the player)
- `status` (returns `time_pos`, `paused`, `speed`, `eof_reached`, `seekable_ranges`)

`fari-ui` speaks JSON lines (`{"verb": "...", "arg": "..."}`) directly on `control_socket` and also handles `open` and `customize` mode-morph verbs from `fari open` / `fari customize` so an active overlay morphs in place rather than stacking a second surface. The plain `mpv` fallback translates the eight playback verbs over `mpv`'s `--input-ipc-server` socket.

## 4. Lifecycle: `speech.wait`, `speech.linger`, Horizon, and Player Selection

- `speech.player`: `auto` (default: `fari-ui` when available for windowed runs, else `mpv`), `fari-ui`, `mpv`, or a custom command string.
- `speech.linger`: `0` (exit at EOF), `<seconds>` (default `600`), or `never`. Windowed runs keep the player open after EOF (`--keep-open=yes` on `mpv`) in its own session until `linger` expires or the user closes it; `--no-window` runs exit at EOF.
- `speech.wait`: waits for playback EOF over IPC rather than process exit, returning promptly when speech finishes while a lingering window remains open for replay or scrubbing.
- `speech.horizon_seconds` (default `90.0`): for metered cloud routes with an active IPC player, synthesis pauses once `synthesized_seconds - playhead_seconds > horizon_seconds`, preventing a paused cloud run from synthesizing an entire document.
- Plain `mpv` runs with `--config-dir=$XDG_CONFIG_HOME/fari/mpv` and explicit 256 MiB cache sizing (`--cache=yes --demuxer-max-bytes=256MiB --demuxer-max-back-bytes=256MiB`).
