# Synthesis latency

The first speech request can spend more time loading Kokoro and pronunciation
data than producing its first audio frame. The client starts the daemon while
it splits the input, sets up files and prepares the opening chunk. The model,
voice and pronunciation cache stay in memory between requests from clients
sharing the same runtime directory, including programs embedding the speech
pipeline.

The default idle period is two minutes (120 seconds). A longer period keeps
memory allocated between readings and avoids more reloads. The client that
starts the daemon sets its idle period. To change it for subsequent launches,
set `daemon.idle_timeout` in the configuration file or export
`FARI_DAEMON_IDLE_TIMEOUT`. For example, to keep the model resident for five
minutes of inactivity, use the following setting.

```toml
[daemon]
idle_timeout = 300.0
```

Use `fari status` to find the socket and log. A listening socket accepts
requests while the model is loading. The log reports readiness or load errors.
Use `fari stop` to release the resident model and let the next client
start it with the desired settings. Use `fari start` ahead of a reading
to start the resident overlay hidden and warm the synthesizer.

For separate processes per chunk, use `fari speak --no-daemon`,
`FARI_DAEMON_ENABLED=0`, `daemon.enabled = false` or a zero idle timeout.
Opting out leaves an existing shared daemon alone. If a launch fails, the
pipeline uses one-shot synthesis for the run and reports the fallback. A model
load error from a connected server reaches the caller directly.

## Offline measurement

Run from the project root with the pinned synthesis environment, model,
tokenizer and `af_heart` voice already present. The Linux network namespace
keeps dependencies offline. The benchmark reads only a fixed synthetic
passage, uses no preparation service or player, and keeps PCM in memory.
It starts its own workers without contacting the resident daemon.

```sh
python="${XDG_DATA_HOME:-$HOME/.local/share}/fari/synth/bin/python"
ORT_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  unshare --map-current-user --net "$python" benchmarks/synthesis.py --repeats 3 --warm 2
```

Each repeat times a fresh process and then the specified number of warm
requests in that process. Disk caches can be warm throughout. First audio
is the first complete PCM frame received by the parent. Total time ends at
the completion message. Throughput is audio seconds per elapsed second,
including startup for cold requests. A value above one exceeds real time.
The JSON includes per-request results, medians, asset hashes, runtime
providers and host load. Compare runs at similar host load. For the full
pipeline including preparation and artifact costs, the corresponding
`fari speak --json` field is `first_audio_seconds`.

CPU is the reference. Add `--cuda` only with an available GPU reserved for the
test. The benchmark requires CUDA as the active provider and disables CPU
fallback. Missing providers are reported as unavailable. An explicitly
requested CUDA run that cannot be measured returns a nonzero exit status.

An interpreter with the same synthesis dependencies plus OpenVINO also runs
a separate OpenVINO CPU worker. It compiles the same ONNX graph with an FP32
precision hint, using the same phonemes, token IDs, voice and speed. An absent
runtime is reported as unavailable. An unsupported graph or a provider error
is reported as a failed trial. These experimental settings apply only inside
the benchmark workers.

Each PCM result is compared with the first CPU result by digest, sample-count
difference and, for equal lengths, root mean square error relative to full
scale. Silence and incomplete samples fail the trial. Numerical agreement on
one passage cannot establish perceptual quality across voices or languages.

## Request scheduling model

`benchmarks/request_schedule.py` replays preparation times, first-byte times
and synthesis rates in simulated time, without a network or a player. It
reports first audio, the least headroom when a later request begins, and the
silences heard at 1x, 1.5x and 2x playback for several source chunk sizes.
Equal inputs give equal results.

```sh
uv run python benchmarks/request_schedule.py --prep 1.5,3 --first-byte 2 --rate 3,5
```

Preparation time does not depend on chunk size in the model, so pass longer
`--prep` values when judging a large opening chunk.
