# Machine and Provider Contracts

Status: **stable (version 1)**. The machine interface defined in this document
is version 1 (`fari.api.API_STATUS == "stable"`, `fari.api.API_VERSION == 1`).

JSON Schema reference documents live under `src/fari/schemas/`:

- `result-1.json`: CLI `--json` envelope (`fari.result/1`)
- `speak-request-1.json`: speak request document (`fari.speak-request/1`)
- `speak-result-1.json`: speak result payload

## Compatibility

The contract is versioned, not held back. Breaking changes are allowed when
they improve fari; each one is marked by a version bump instead of a
transition period.

Additive changes keep the current version:

- new optional request fields with defaults that preserve existing behavior;
- new result keys;
- new error `scope` values or optional error fields;
- new error codes that map to an existing exit status.

Consumers must ignore unknown keys.

A removal, rename, type change, change in meaning, new required request field,
change to an existing error code's exit status, or removal of a `fari.api`
name listed in this document bumps the affected schema to the next version
(`/2`) and raises `fari.api.API_VERSION`. The previous version is dropped in
the same change unless that change documents a reason to keep accepting it.
The change that bumps a version states what a caller must change.

The freeze guard test pins the current version's surface, so a breaking edit
fails until the guard, the schema identifiers and `API_VERSION` are updated
together.

## Scope

Covered by the v1 contract:

- the `fari.result/1` CLI envelope (shape, one compact UTF-8 JSON line on stdout, and error object fields);
- error codes and their exit statuses;
- `fari.speak-request/1` and the speak result payload;
- request digests and caller/operation-key replay semantics, including the concurrency guarantee;
- the Python API `fari.api` (the names listed under Python API below);
- the export result payload and the `fari.stems/1`, `fari.chapters/1`, and `fari.clips/1` manifests;
- the `fari.manifest/1` per-take handoff manifest and `fari handoff` CLI (additive);
- the duration-fit result payload (`fari.fit/1`) and `fari fit` CLI (additive);
- provider dubbing job records (`fari.dub/1`) and `fari dub` CLI (additive);
- per-line variation metadata (`fari.variations/1`) and `fari script vary` / `fari script pick` CLIs (additive);
- the `fari.lipsync/1` lip-sync payload and `fari lipsync` CLI (additive);
- the subtitles result payload and the `fari.subtitles/1` document;
- `fari readings --caller NAME` and the `caller` and `tags` fields of `fari readings --json` entries.

Not covered by the v1 contract:

- result payloads of other `--json` commands that this document does not describe (they still use the `fari.result/1` envelope, while their payload fields carry no compatibility promise);
- hidden or internal flags (for example `fari replay --status-fd`/`--pcm-fd` and `fari start --synth-only`);
- the `fari-ui` binary and its socket;
- on-disk library manifests and the SQLite index, including the manifest fields and index tables that Caller Tags and Operation-Key Replay names to explain the mechanism;
- names in `fari.api.__all__` that the Python API section does not list (embedding conveniences such as `load_config` or `synth_socket_path`);
- the `fari-script/1` editing text format.

## CLI Result Envelope (`fari.result/1`)

Every CLI subcommand invoked with `--json` writes exactly one compact UTF-8
JSON line to stdout.

On success:

```json
{"schema":"fari.result/1","ok":true,"result":{}}
```

On failure:

```json
{"schema":"fari.result/1","ok":false,"error":{"code":"invalid_request","message":"...","retryable":false,"scope":"run"}}
```

The `error` object always carries `code`, `message`, `retryable` (boolean),
and `scope` (`"run"` or `"item"`). Depending on the failure, it may also carry
optional fields:

- `resume`: resumption hint or identifier when applicable
- `operation`: operation key associated with the failure
- `take_id`: bound or partial take TypeID
- `detail`: machine-readable sub-code (for example `"in_progress"` on a concurrent operation conflict)

Without `--json`, human output and stderr messages remain human-readable, and
process exit status still follows the exit status table below. Streaming
side-channel outputs that are not one JSON value (such as `fari speak --status-fd`)
are unaffected.

## Error Codes and Exit Status

`fari.errors.FariError` and centralized exception mapping define every exit
code:

| Exit | Codes | Covered conditions |
| --- | --- | --- |
| 0 | (success) | Command succeeded |
| 2 | `invalid_request`, `invalid_configuration`, `unsupported_schema` | Argument or request validation errors, config/settings/policy/library root errors, unknown document schema versions |
| 3 | `authentication`, `throttled` | Missing or rejected API keys, missing scoped permissions, HTTP 401/403, rate limits (HTTP 429) or quota exhaustion |
| 4 | `provider_failed`, `partial` | Provider or HTTP errors after fallbacks, synthesis or plausibility failures, failures after partial audio was already produced |
| 5 | `idempotency_conflict` | Operation-key digest mismatch or concurrent in-progress duplicate |
| 6 | `dependency`, `storage`, `cost_limit` | Missing external binary, interpreter, or runtime asset; filesystem errors; spend ceiling or prepay balance exhaustion |
| 130 | `cancelled` | SIGINT/SIGTERM/SIGHUP or cooperative cancellation |
| 1 | `internal` | Any unmapped error (single-line message only; traceback only with `--debug`) |

`retryable` is `true` for:

- `throttled`
- transient `provider_failed` or `partial` errors (timeouts, 5xx, network errors)
- `storage` errors with an `ENOSPC` or `EDQUOT` cause
- `idempotency_conflict` with `detail: "in_progress"`

## Speak Requests (`fari.speak-request/1`)

`fari speak --request FILE` (or `--request -` for stdin) reads a single JSON
object declaring `"schema": "fari.speak-request/1"`.

Accepted fields:

- `schema` (required): `"fari.speak-request/1"`. Any other string fails with `unsupported_schema`.
- `text`, `text_file`, `capture`, `capture_file`, `script`, or `script_file` (required, mutually exclusive): non-empty inline text, a UTF-8 file path, an inline `rotulus/capture-1` JSON object, a path to a `rotulus/capture-1` JSON file, an inline structured script (`fari/script-2` JSON object or `fari-script/1` plain-text string), or a UTF-8 file path containing either a `fari/script-2` JSON document or a `fari-script/1` plain-text script. Structured script requests bypass LLM preparation while preserving segment `speaker`, `style`, `cues`, `kind`, `group`, `group_title`, `line_id`, and `alias`, and honoring project/configured cast pins, `route`, `voice`, `expression`, `keep`, `caller`, `tags`, `operation_key`, and project `no_pack` settings.
- `caller` (optional): string matching `^[a-z0-9][a-z0-9._-]{0,63}$`. Required when `operation_key` is set.
- `operation_key` (optional): 1 to 128 printable single-line characters.
- `tags` (optional): object mapping string keys matching `^[a-z0-9_.-]{1,64}$` to strings up to 256 characters, at most 32 entries. Default `{}`.
- `root` (optional): library root path.
- `keep` (optional): `"everything"`, `"text"`, or `"nothing"`. `"nothing"` is refused when `operation_key` is set (whether explicitly requested or resolved from project/user configuration).
- `route` (optional): synthesis route identifier.
- `voice` (optional): voice identifier for the selected route.
- `setup` (optional): named `[setups.<name>]` bundle.
- `expression` (optional): `"clean"`, `"speakers"`, or `"directed"`.
- `speed` (optional): positive finite playback speed multiplier.
- `prep` (optional): object with optional boolean `enabled` and string `entry`.
- `steer` (optional): one free-form instruction for this reading, at most 1000 characters. Blank is the same as omitted. Delivery (tone, pace, accent) is read locally, without a model call: tone becomes the baseline style under each segment's own delivery, accent overrides the configured accent for this reading, and pace sets the playback speed. A request for different content ("summarize", "skip the part on Venice", "translate to Spanish") runs once over the whole text through the configured preparation entry before anything is spoken, and the changed text is what is prepared, validated and read. `speed` wins over a pace in `steer`. Wording that could mean either is read as delivery and reported in `notices`. With `script` or `script_file` only delivery is accepted.
- `language` (optional): language of the text, as `"auto"`, a BCP 47 tag (`"pt"`, `"pt-BR"`) or an English name (`"Portuguese"`). Omitted means `speech.language`, whose default `"auto"` tells the language from the text, offline, when it is sure. A text known not to be English is read with a voice that speaks its language, without accents of English. `voice` wins over that choice. A route that cannot speak the language is refused with `invalid_configuration` before anything is synthesized, and the message names routes that can.
- `clip` (optional): duration or character bound (for example `"60s"`, `"800c"`).
- `play` (optional): boolean, default `false`.

Validation refuses unknown fields, duplicate JSON keys at any object depth,
wrong types, and unknown enum values with `invalid_request` (exit 2).

`--request` is mutually exclusive with positional text, `-i` / `--input` /
`--file`, `--source`, and all speech, preparation, routing, privacy, playback,
retention, and daemon flags. Mixing `--request` with any of them fails with
`invalid_request` naming the conflicting options.

## Speak Result

Both `fari speak --json` (with or without `--request`) and
`fari.api.speak_request()` return the same result object:

- `reading_id`, `take_id`, `script_id`: TypeIDs, or `null` when nothing is persisted (`keep: "nothing"`).
- `root`: resolved library root path, or `null`.
- `take_path`: directory of the take, or `null`.
- `audio_path`: path to the retained audio file, or `null` when no audio is kept.
- `audio_seconds`: rounded audio duration in seconds.
- `outcome`: `"complete"` or `"stopped"`.
- `route`: synthesis route identifier used for the run.
- `fallbacks`: list of structured speech or preparation fallback records.
- `notices`: list of human-readable notice strings.
- `usage`: `{"synth_usd", "prep_usd", "total_usd", "chars"}`.
- `cached_segments`: integer count of segments served from the audio cache.
- `keep`: effective retention level (`"everything"`, `"text"`, or `"nothing"`).
- `caller`: caller string or `null`.
- `operation_key`: operation key string or `null`.
- `tags`: string-to-string tag map.
- `request_digest`: canonical request digest (`"sha256:<hex>"`) for request-driven runs, or `null` for plain CLI runs.
- `replayed`: boolean, `true` when returned from an existing operation-key receipt.
- `altered` (present only when the spoken text differs from the source because `steer` asked for it): `true`.
- `change_summary` (present only with `altered`): one short sentence saying what changed.
- `language` (present only when it is known): BCP 47 tag of the language the text is in, whether stated or told from the text.

### Changed content

A change to the text needs preparation to be enabled. It is refused with
`invalid_request` before anything is spent when no preparation model is usable
or the text is longer than one call can take. An empty, incomplete or failed
answer from every configured entry fails with `provider_failed`
(`retryable: true`) and nothing is read: the original is never substituted.
The call counts toward `usage.prep_usd` and the spend ceiling.

`source.txt` keeps the original. The changed text is kept as `changed.txt`
beside `script.json`, under the same retention level. `script.json`, every
status event after the reading is identified, `fari.provenance/1` and the replay
of the reading carry the same `altered` and `change_summary`, omitted when the
text was not changed. A script edited from a changed one stays marked.

Status events after the reading is identified, `take.json`, `brief.json`,
`fari.provenance/1` and the replay of the reading carry the same `language`,
omitted when it is not known. A line rendered again from a stored script keeps
the language in its `brief.json`.

Once a speaker's voice is decided, status events carry `cast`: a list of
`{"speaker", "voice"[, "accent"][, "label"][, "about"][, "drawn"]}` that grows as
further speakers are heard. `label` is the voice's display name, `about` says in
a few words who the provider's listing describes ("33-year-old therapist from
Winchester") and is omitted where it does not say, and `drawn` is `true` when
chance picked the voice. A replay carries the cast of the take.

## Request Digests

A request digest is `"sha256:"` followed by the lowercase hex SHA-256 of the
canonical JSON (UTF-8, sorted keys, compact `","` and `":"` separators) of the
validated normalized request with:

- `text_file` replaced by `"text"` containing the file's UTF-8 contents (or `capture_file` replaced by `"capture"` containing the validated capture record with resolved image paths; or `script` / `script_file` replaced by `"script"` containing the normalized canonical `fari/script-2` object without minting random `line_` IDs);
- schema defaults filled in;
- `play` and `tags` excluded (they do not change synthesized output);
- `steer` present only when the request has a non-blank one, and `language` only when the request has it.

## Caller Tags and Operation-Key Replay

`caller` and `tags` are stored in both `reading.json` and `take.json`.
`fari readings --caller NAME` filters readings by caller, and `fari readings --json`
includes `caller` and `tags` on every reading entry.

When `operation_key` is set on a speak request:

- The take manifest records `operation: {"caller", "key", "request_digest"}` when the take is created, and records `receipt` (the speak result) when the take reaches `complete` or `stopped`.
- The expendable SQLite index (`library.sqlite3`) maintains `operations(caller, key, request_digest, take_id, PRIMARY KEY(caller, key))`, rebuilt from manifests whenever the index is missing, outdated, or corrupt. Manifests remain authoritative.
- Replay lookup runs only when `operation_key` is present, keeping the plain first-audio path free of lock and index overhead.

When a request arrives with an existing `(caller, operation_key)`:

1. **Different request digest:** fails with `idempotency_conflict` (exit 5, `retryable: false`), naming the bound `take_id`.
2. **Same digest, bound take `complete` or `stopped`:** returns the take's stored `receipt` with `replayed: true`. No synthesis, playback (even if `play: true`), or usage receipt write occurs.
3. **Same digest, bound take `failed`, `interrupted`, or `abandoned`:** runs again as a new take inside the same reading and moves the `(caller, operation_key)` binding to the new take.
4. **Same digest, bound take in progress (`created` or `speaking` with live PID):** fails with `idempotency_conflict` (exit 5, `retryable: true`, `detail: "in_progress"`), naming the active `take_id`.

### Concurrency

Operation-key lookup and initial take reservation run under an exclusive
`fcntl.flock` lock on `<root>/fari.lock`. Because the operation binding is
written inside that lock when the take is created, two concurrent identical
requests cannot both synthesize: the first reserves and synthesizes the take,
while the second observes the in-progress take and receives an `in_progress`
conflict.

## Python API (`fari.api`)

`fari.api` exports `API_STATUS = "stable"` and `API_VERSION = 1` along with:

- `validate_speak_request(request) -> dict`: validates a request mapping and returns the normalized dict.
- `speak_request(request, *, config=None) -> dict`: executes a speak request with the same validation, digest, replay, and result shape as `fari speak --request`, raising `fari.api.FariError` on failure.
- `FariError` and the error code constants (`INVALID_REQUEST`, `INVALID_CONFIGURATION`, `UNSUPPORTED_SCHEMA`, `AUTHENTICATION`, `THROTTLED`, `PROVIDER_FAILED`, `PARTIAL`, `IDEMPOTENCY_CONFLICT`, `DEPENDENCY`, `STORAGE`, `COST_LIMIT`, `CANCELLED`, `INTERNAL`, `ERROR_CODES`, `EXIT_CODES`).
- `speak`: direct `pipeline.speak` re-export for embedding callers.

## Export Result

`fari export [REF] [--format opus|wav|flac] [--out PATH] [--stems] [--bitrate KBPS] [--loudness PRESET|LUFS] [--true-peak DBTP] [--sample-rate HZ] [--bit-depth 16|24] [--trim-silence] [--pad-ms MS] [--fade-ms MS] [--chapters] [--chapters-out PATH] [--split sections|lines] [--strict-cuts] [--embed-provenance] [--force] [--json]`
returns the following object inside the `fari.result/1` envelope `result`:

- `take_id`: exported take TypeID.
- `reading_id`: parent reading TypeID.
- `format`: output audio format (`"flac"`, `"wav"`, or `"opus"`).
- `path`: absolute path to the exported audio file.
- `source`: `"lossless-cache"` when assembled from complete cached synthesis batches at the take's sample rate, or `"take-audio"` when decoded or copied from the take's retained audio file.
- `seconds`: rounded duration of the exported audio in seconds.
- `bytes`: size of the exported audio file in bytes.
- `notices`: list of human-readable notice strings (for example when falling back to saved Opus for WAV/FLAC, or when stem extents are estimated from packed batches).
- `mastering`: additive mastering metadata object:
  - `sample_rate`: output sample rate in Hz.
  - `bit_depth`: output PCM bit depth (`16` or `24`) for WAV/FLAC, or `null` for Opus.
  - `loudness_target_lufs`: target integrated loudness in LUFS, or `null` when loudness normalization is off.
  - `true_peak_dbtp`: true-peak ceiling in dBTP, or `null` when loudness normalization is off.
  - `measured_input_lufs`: pass-1 integrated loudness measured on the assembled (and trimmed) master mix, or `null` when unmeasured or non-finite.
  - `measured_input_tp`: pass-1 true peak measured on the master mix in dBTP, or `null` when unmeasured or non-finite.
  - `applied`: `true` when programme-wide loudness gain was applied to the master (and every stem), `false` otherwise.
  - `reason`: `"silent"` when loudness normalization was requested but skipped because the master mix was silent or below the gating floor, otherwise `null`.
  - `applied_gain_db`: uniform linear gain in dB applied across master and stems (`0.0` when not applied).
  - `trim_silence`: boolean indicating whether leading/trailing silence trimming ran.
  - `pad_ms`: head and tail padding in milliseconds retained around detected speech when trimming.
  - `fade_ms`: raised-cosine micro-fade duration in milliseconds applied at trimmed boundaries (or explicit fade edges).
  - `trimmed_head_samples`: head samples removed, expressed in the output `sample_rate`.
  - `trimmed_tail_samples`: tail samples removed, expressed in the output `sample_rate`.
- `stems` (present only when `--stems` is requested): the `fari.stems/1` manifest object described below plus `directory` (absolute path to `<out stem>.stems`).
- `chapters` (present only when `--chapters`, `--chapters-out`, or `--split sections` is requested): the `fari.chapters/1` marker sidecar object described below plus `path` (absolute path to the written JSON sidecar) and `embedded` (boolean indicating whether chapter metadata was embedded in the audio container).
- `clips` (present only when `--split sections|lines` is requested): the `fari.clips/1` manifest object described below plus `directory` (absolute path to `<out stem>.sections` or `<out stem>.lines`).
- `provenance_embedded` (present only when `--embed-provenance` is requested): `true`.
- `provenance_sha256` (present only when `--embed-provenance` is requested): canonical SHA-256 digest (`"sha256:<hex>"`) of the take's `fari.provenance/1` record.

When `--embed-provenance` is set, export writes flat metadata tags (`comment`,
`copyright`, `encoder`, `ai_generated`, `fari_take_id`, `fari_provider`,
`fari_model`, `fari_voice`, `fari_usage_rights`, `fari_provenance_sha256`)
via `ffmpeg -metadata` (remuxing copied Opus without re-encoding). FLAC stores
these tags in Vorbis format tags, Opus stores them in the OggOpus audio stream
tags, and WAV RIFF INFO retains the standard INFO subset (`comment`,
`copyright`, `encoder`).

Named `--loudness` presets (case-insensitive) are `streaming` / `video`
(`-14.0` LUFS), `podcast` (`-16.0` LUFS), and `broadcast` (`-23.0` LUFS), each
defaulting to a `-1.0` dBTP true-peak ceiling. Loudness normalization is off by
default. When enabled, pass 1 measures the full assembled master mix and applies
the same uniform gain and true-peak limiter to the master and every stem so
relative speaker dynamics stay intact.

If neither complete cache entries nor a retained audio file exist (such as a
`keep = "text"` take after cache eviction), export fails with `invalid_request`
(exit 2). Invalid mastering values (out-of-range LUFS or true peak, invalid
sample rate for Opus, or `--bit-depth` on Opus) fail with `invalid_request`
(exit 2). Missing `ffmpeg` when encoding FLAC/Opus, decoding Opus, measuring
loudness, or resampling fails with `dependency` (exit 6). Refused overwrites
(without `--force`) fail with `invalid_request` (exit 2).

## Stems Manifest (`fari.stems/1`)

When `--stems` is requested, `fari export` writes one sample-aligned file per
speaker under `<out stem>.stems/<speaker-slug>.<ext>` along with
`<out stem>.stems/stems.json`:

```json
{
  "schema": "fari.stems/1",
  "take_id": "take_...",
  "sample_rate": 24000,
  "total_samples": 48000,
  "source": "lossless-cache",
  "mastering": {
    "sample_rate": 24000,
    "bit_depth": 16,
    "loudness_target_lufs": null,
    "true_peak_dbtp": null,
    "measured_input_lufs": null,
    "measured_input_tp": null,
    "applied": false,
    "reason": null,
    "applied_gain_db": 0.0,
    "trim_silence": false,
    "pad_ms": 0.0,
    "fade_ms": 0.0,
    "trimmed_head_samples": 0,
    "trimmed_tail_samples": 0
  },
  "speakers": [
    {
      "speaker": "narrator",
      "file": "narrator.flac",
      "segments": 2,
      "estimated": false
    }
  ]
}
```

- `schema`: `"fari.stems/1"`.
- `take_id`: exported take TypeID.
- `sample_rate`: output sample rate in Hz.
- `total_samples`: exact sample count shared by the full export and every stem file.
- `source`: `"lossless-cache"` or `"take-audio"`.
- `mastering`: additive mastering metadata matching the export result's `mastering` object. When `--trim-silence` is used with `--stems`, every stem is trimmed using the shared master trim bounds so all stems remain sample-aligned.
- `speakers`: ordered list of speaker entries, each carrying:
  - `speaker`: canonical speaker label (segments with no speaker map to `"narrator"`).
  - `file`: filename relative to `<out stem>.stems` (`<slug>.<ext>`, lowercase ASCII with `-`, deduplicated with `-2`, `-3`, ...).
  - `segments`: number of timeline segments assigned to this speaker.
  - `estimated`: `true` when any of the speaker's extents came from an `extent: "estimated"` packed batch entry, `false` otherwise.

## Lip-Sync Data (`fari.lipsync/1`)

`fari lipsync [REF] [--out PATH] [--viseme-set rhubarb|preston-blair] [--fps FPS] [--min-rest-ms MS] [--recompute-timing] [--timing-method METHOD] [--force] [--json]`
derives per-line IPA phoneme timings, coalesced viseme mouth cues, and
non-speech animation triggers from the take's `fari.timing/1` cues (auto-computing
`timing.jsonl` when missing or when `--recompute-timing` or a non-`auto`
`--timing-method` is supplied).

When `--out PATH` is passed, the raw `fari.lipsync/1` JSON document is written
atomically to `PATH` (or `PATH/lipsync.json` when `PATH` is a directory or ends
with `/`), refusing to overwrite without `--force` (`invalid_request`, exit 2).
Without `--out`, plain invocations print raw `fari.lipsync/1` JSON to stdout.
With `--json`, stdout carries a single-line `fari.result/1` envelope whose
`result` is the `fari.lipsync/1` document (plus `path` when `--out` was used).

Top-level fields:

- `schema`: `"fari.lipsync/1"`.
- `take_id`: parent take TypeID.
- `reading_id`: parent reading TypeID.
- `sample_rate`: authoritative PCM sample rate in Hz.
- `total_samples`: authoritative take sample length.
- `viseme_set`: `"rhubarb"` (default) or `"preston-blair"`. Both emit the
  canonical 9-shape set (`A`..`H` plus `X` rest):
  - `X`: silence or closed rest mouth (inserted for gaps at least `min_rest_ms`,
    leading and trailing silence, and `{pause}` / `{long_pause}` spans)
  - `A`: closed bilabial (`p`, `b`, `m`)
  - `B`: clenched or neutral consonants and close front vowels (`k`, `g`, `s`,
    `z`, `t`, `d`, `n`, `ŋ`, `tʃ`, `dʒ`, `ʃ`, `ʒ`, `h`, `j`, `ɪ`, `i`, `ɨ`)
  - `C`: open-mid vowels (`ɛ`, `æ`, `e`, `ə`, `ʌ`, `ɜ`, `a`)
  - `D`: wide-open vowels (`ɑ`, `aː`, `aɪ`, `aʊ`)
  - `E`: rounded mid vowels (`o`, `ɔ`, `oʊ`, `ɔɪ`, `ɒ`)
  - `F`: puckered lips (`u`, `ʊ`, `w`, `y`, `ju`)
  - `G`: upper teeth on lower lip (`f`, `v`)
  - `H`: tongue tip, liquids, and dental fricatives (`l`, `r`, `ɹ`, `ɾ`, `θ`, `ð`)
- `fps`: frame-quantization rate in frames per second, or `null` when unquantized.
- `estimated`: `true` if any underlying timing cue was estimated or any word
  used orthographic fallback G2P instead of `espeak-ng`.
- `lines`: chronologically ordered per-`segment_id` entries, each carrying
  `segment_id`, `speaker`, `start_sample`, `end_sample`, `start_seconds`,
  `end_seconds`, `text`, `estimated`, `phonemes` (un-coalesced per-phoneme
  records with `phoneme`, `viseme`, integer sample bounds, seconds, `word`,
  `spoken`, `g2p`, and `estimated`), `visemes` (coalesced mouth-shape cues
  with `start`, `end`, `start_sample`, `end_sample`, `value`, and `phonemes`),
  and `cues` (non-speech cues in that segment).
- `non_speech_cues`: flat take-level list of non-speech cue triggers
  (`{cue, display, start_sample, end_sample, start_seconds, end_seconds, segment_id, speaker}`).
- `mouth_cues`: flat take-level Rhubarb-compatible cue list
  (`{start, end, start_sample, end_sample, value, speaker, segment_id}`).
  Leading, trailing, and inter-segment `X` rest cues set `speaker` and
  `segment_id` to `null`.

## Subtitles Result and Schema (`fari.subtitles/1`)

`fari subtitles [REF] [--format srt|vtt|ass|json] [--style phrase|word|karaoke] [--out PATH] [--max-chars N] [--max-lines N] [--min-duration SEC] [--max-duration SEC] [--min-gap SEC] [--words-per-cue N] [--speakers] [--include-cues] [--fps FPS] [--recompute-timing] [--timing-method METHOD] [--force] [--json]`
exports subtitles derived from a take's `timing.jsonl` (`fari.timing/1`),
computing timings automatically when absent. When `--format` is omitted, the
format is inferred from the `--out` file extension (`srt`, `vtt`, `ass`, or
`json`), defaulting to `srt`.

Visible cue text always comes from `TimingCue.display` (clean text from
`Segment.text`), never from lexicon-respelled or dialect-escaped
`TimingCue.spoken`. Non-speech point cues (`{laugh}`, `{sigh}`, `{pause}`,
`{long_pause}`) are omitted from visible captions by default; `--include-cues`
includes non-pause SDH cues as `[laugh]`, `[sigh]`, and similar labels while
still omitting `{pause}` and `{long_pause}`. All timed non-speech cues remain
preserved in `non_speech_cues` inside `fari.subtitles/1` JSON output.

With `--speakers`, non-`narrator` speakers are prefixed as `Speaker: ` in SRT,
ASS, and JSON text/lines, and wrapped as `<v Speaker>...</v>` in WebVTT. ASS
`Dialogue` lines always populate the `Name` field with the cue speaker.

With `--style karaoke`, ASS uses `{\kf<cs>}` / `{\k<cs>}` centisecond tags,
WebVTT uses monotonic inline `<HH:MM:SS.mmm>` word timestamps, JSON carries
both cue bounds and per-word bounds in `words[]`, and SRT renders clean phrase
cues alongside a notice explaining that SRT lacks inline karaoke tags. A
`words[]` entry that follows the one before it without a space, as Japanese and
Chinese words do, has the optional field `joined: true`.

With `--fps FPS` (positive integer, float, or `N/D` fraction; `23.976`,
`29.97`, and `59.94` map to exact NTSC rationals `24000/1001`, `30000/1001`,
and `60000/1001`), cue boundaries are quantized to frame boundaries while
preserving monotonicity and non-overlap.

When invoked with `--json` and `--out PATH` (other than `-`), the
`fari.result/1` envelope `result` contains:

- `schema`: `"fari.subtitles/1"`.
- `take_id`, `reading_id`: TypeIDs for the exported take and parent reading.
- `path`: absolute path to the written subtitle file.
- `format`: `"srt"`, `"vtt"`, `"ass"`, or `"json"`.
- `style`: `"phrase"`, `"word"`, or `"karaoke"`.
- `fps`: quantized frame rate as a number, or `null`.
- `cue_count`: number of visible subtitle cues emitted.
- `estimated`: `true` if any emitted cue contains an estimated timing record.
- `sources`: map of timing source name to token count.
- `notices`: list of human-readable notice strings.
- `bytes`: size of the written file in bytes.

When invoked with `--json` and without `--out` (or with `--out -`), `result`
is the full `fari.subtitles/1` object below plus `format` and `content` (the
formatted subtitle text):

```json
{
  "schema": "fari.subtitles/1",
  "take_id": "take_...",
  "reading_id": "reading_...",
  "sample_rate": 24000,
  "style": "phrase",
  "fps": null,
  "estimated": false,
  "sources": {
    "provider": 2
  },
  "notices": [],
  "non_speech_cues": [],
  "cues": [
    {
      "index": 1,
      "start_sample": 0,
      "end_sample": 24000,
      "start_seconds": 0.0,
      "end_seconds": 1.0,
      "text": "Hello world.",
      "lines": ["Hello world."],
      "speaker": "narrator",
      "segment_id": "seg-0001",
      "estimated": false,
      "sources": ["provider"],
      "words": [
        {
          "display": "Hello",
          "start_sample": 0,
          "end_sample": 10800,
          "start_seconds": 0.0,
          "end_seconds": 0.45,
          "source": "provider",
          "estimated": false
        },
        {
          "display": "world.",
          "start_sample": 12000,
          "end_sample": 24000,
          "start_seconds": 0.5,
          "end_seconds": 1.0,
          "source": "provider",
          "estimated": false
        }
      ]
    }
  ]
}
```

Validation errors (unsupported format/style, invalid limits or `--fps`, or
existing `--out` without `--force`) fail with `invalid_request` (exit 2).

## Chapters Sidecar (`fari.chapters/1`)

Sections are derived from ordered contiguous runs of `group` in
`timeline.jsonl` (enriched from `script.json` when present). Each chapter
title uses the group's explicit `group_title` (from `--- Section Title` in
`fari-script/1`), then the first `kind: "heading"` segment text in that group,
then `"Section N"`.

When `--chapters` is passed, FLAC and Opus exports embed chapter metadata via
`ffmpeg` FFMETADATA Xiph `CHAPTERNNN`/`CHAPTERNNNNAME` tags (`-map_metadata 1`)
and write `<out stem>.chapters.json` (or `--chapters-out PATH`). WAV exports
write the sidecar and emit a notice because WAV does not carry standard embedded
chapter metadata. When `--split sections` is used without `--chapters-out`,
the sidecar is written to `<out stem>.sections/chapters.json`.

```json
{
  "schema": "fari.chapters/1",
  "take_id": "take_...",
  "sample_rate": 48000,
  "total_samples": 192000,
  "chapters": [
    {
      "index": 1,
      "group": 1,
      "title": "Opening",
      "start_sample": 0,
      "end_sample": 96000,
      "start_seconds": 0.0,
      "end_seconds": 2.0,
      "duration_seconds": 2.0,
      "start_timecode": "00:00:00.000",
      "end_timecode": "00:00:02.000",
      "segment_ids": ["seg-0001"],
      "line_ids": ["line_..."],
      "aliases": ["narrator-01"],
      "speakers": ["narrator"],
      "estimated": false
    }
  ]
}
```

## Split Clips Manifest (`fari.clips/1`)

When `--split sections` or `--split lines` is requested, `fari export` writes
one mastered clip per section or per line under `<out stem>.sections/` or
`<out stem>.lines/` together with `clips.json`:

- Section filenames follow `<NNN>-<title-slug>.<ext>`.
- Line filenames follow `<NNN>-<alias-or-speaker-slug>-<line_id>.<ext>` (using
  the segment ID when legacy takes lack a `line_` TypeID).
- Pass-1 programme loudness is measured once on the master mix and the same
  linear gain and true-peak limiter are applied to every clip.
- When `--trim-silence` is enabled, each split clip is trimmed independently
  with `--pad-ms` and `--fade-ms`, and `timeline_start_sample`,
  `timeline_end_sample`, `trimmed_head_samples`, `trimmed_tail_samples`,
  `placement_start_sample`, and `output_samples` record exact coordinates in
  the output `sample_rate` so editors preserve timeline sync.
- On packed multi-speaker batches carrying `extent: "estimated"`, `--split lines`
  checks `timing.jsonl` (computing it via `timing.compute_take_timing` if absent)
  and cuts at aligned non-estimated word boundaries when present. If aligned
  timings are unavailable or still marked `estimated: true`, export emits a
  notice (or fails with `invalid_request` when `--strict-cuts` is set). Callers
  generating dialogue clips for animation may pass `--no-pack` to
  `fari speak` or `fari script render` to disable multi-speaker batch packing.

```json
{
  "schema": "fari.clips/1",
  "mode": "lines",
  "take_id": "take_...",
  "sample_rate": 48000,
  "total_samples": 192000,
  "source": "lossless-cache",
  "mastering": {
    "sample_rate": 48000,
    "bit_depth": 16,
    "loudness_target_lufs": -14.0,
    "true_peak_dbtp": -1.0,
    "measured_input_lufs": -18.2,
    "measured_input_tp": -4.1,
    "applied": true,
    "reason": null,
    "applied_gain_db": 4.2,
    "trim_silence": false,
    "pad_ms": 0.0,
    "fade_ms": 0.0,
    "trimmed_head_samples": 0,
    "trimmed_tail_samples": 0
  },
  "clips": [
    {
      "index": 1,
      "segment_id": "seg-0001",
      "line_id": "line_...",
      "alias": "alice-01",
      "speaker": "Alice",
      "kind": "dialogue",
      "group": 1,
      "group_title": "Opening",
      "text": "Are you awake?",
      "file": "001-alice-01-line_....wav",
      "timeline_start_sample": 0,
      "timeline_end_sample": 48000,
      "trimmed_head_samples": 0,
      "trimmed_tail_samples": 0,
      "placement_start_sample": 0,
      "output_samples": 48000,
      "start_seconds": 0.0,
      "end_seconds": 1.0,
      "duration_seconds": 1.0,
      "boundary_source": "timeline",
      "estimated": false
    }
  ]
}
```

## Project Settings and Lossless Retention

Initialized project roots (`fari init`) store a `settings` object in `fari.json`
defaulting to `{"lossless": true}`. When `lossless` is true and a project take
retains audio (`keep: "everything"`), synthesis writes lossless `audio.flac`
alongside `audio.opus` and records `artifacts.lossless_audio: "audio.flac"` in
`take.json`. Export and timing decode from `audio.flac` whenever the audio
cache does not hold complete batches, avoiding lossy Opus fallback.

The default library root keeps `settings.lossless: false` (24 kbps `audio.opus`
plus the LRU audio cache). Project roots can override settings with
`fari init --no-lossless` or `fari project set <key> <value>` (for example
`lossless false` or `no_pack true`).

## Region Readings

`fari region [read]` selects a region, takes its picture and reads it at once.
Without `--geometry`, and with a live scroll capture, it finishes that capture
instead. `fari region single|scroll|cancel|status` are the separate steps.

Over a status descriptor, a `read` emits in order:

1. `selecting` with `mode: "single"`. The selection opens at once.
2. `capture_region` with `mode: "single"`, `geometry` and `scroll`, once the
   picture is taken. `scroll: true` means a scroll capture of this geometry may
   be offered. The supervising process writes one line to the acknowledgement
   descriptor within half a second: `ok` keeps the picture, and so does silence.
   `retake` says that its windows were in the picture and are out of the way
   now, so the same geometry is taken again. If that fails, the first is used.
   `covered` says that they were in the picture and still are. The geometry is
   then taken again without overlays (`rotulus shot --layers exclude`), and if
   the capture record says `excluded`, that is the picture and nothing has to
   move. Otherwise `capture_region` follows once more with `clear: true`, and
   waits for `ok` or `retake` as before.
3. `capturing` with `mode: "single"` and `geometry`: no more pictures are taken,
   and the windows may come back.
4. `ocr` with `mode`, `geometry` and `reading_id`, which is omitted when nothing
   is kept, followed by the events of any reading.

A selection that is given up ends with `cancelled` and exit status 130. A `read`
that finished a live scroll capture ends with `cancelled` and exit status 0,
without `selecting`.

A supervised `scroll` emits `capture_region` with `mode: "scroll"` before it
starts, and `capturing` with the first view. `ok`, and silence, start it at once.
`covered` says that the windows of the supervising process are in the region and
stay there. The scroll then starts without overlays (`rotulus scroll --layers
exclude`). If rotulus says that they are in the first view all the same, or does
not know the option, that scroll is given up and nothing of it is kept.
`capture_region` follows once more with `clear: true`, and the scroll starts
again after the answer.

`fari region scroll --geometry G --replaces READING_ID` sets the named reading
aside once the page's text is recognized, as `fari library delete --set-aside`
does. It must be a kept single-region reading of the same geometry with at least
80 % of its lines on the page. Otherwise, or when the scroll is cancelled, fails
or is not kept, both stay.

`fari region read|scroll --to-text` hands over the recognized text and neither
speaks nor keeps a reading. The events are the same through `ocr`, which names
no reading, and end with `recognized` and exit status 0. It carries `mode`,
`capture` (the capture's identifier), `text_path`, `picture_path`, `geometry`,
`width`, `height` and `chars`, and how the text was read: `reader`, `languages`
(the BCP 47 tags that were asked for, empty when the reader chose), `warnings`
(sentences for people), and `layers` (`included` or `excluded`) if the capture
record has it. The text has its paragraphs put together. The files are in `$XDG_RUNTIME_DIR/fari/captures/<capture>/`, which is private,
lives in memory and holds the newest 20 captures. A picture without text ends
with `failed` and `EmptyOCR`, and is not held. Without a status descriptor the
text goes to standard output, and a scroll stays in the foreground until it is
finished.

`fari speak --capture ID`, which may be repeated, keeps that capture with the
reading: `kind` is `region`, and `attachments/` has the picture, strips,
`capture.json` and `ocr.txt` of any region reading. A second capture goes to
`attachments/capture-2/`, and so on. The words spoken are the submitted ones.
Nothing is copied when the reading is not kept. A capture that is not held any
more is reported as a notice.

`fari region open FILE [--json]` hands a picture file to the overlay, for other
programs that have one. The file is copied into a held capture at once and may be
gone when the command returns. It has to be a regular file with a PNG or JPEG XL
picture of at most 128 MB, and a PNG of at most 400 million pixels. The command
starts the overlay if it is away, and exits 0 once the overlay has the picture.
It exits 2 for a file that is not taken, and 6 when there is no overlay, when it
does not answer, or when there is no room for the copy. No message repeats the
path. It needs no terminal, working directory or open standard stream. The result
has `capture`, `overlay` (`running` or `started`), `format` (`png` or `jxl`),
`width` and `height` (null for JPEG XL). What goes wrong later, like a picture
without text, is shown by the overlay, which reads pictures in the order they
came, each after the capture that is under way.

`fari region read --capture ID` reads such a held picture in place of a new one,
with or without `--to-text`. Its events start with `ocr` and carry no geometry.
A reading that was made has the picture and lets go of the held one. After a
failure it stays among the newest 20 captures for another try.

`make install-gui` writes `share/rotulus/actions/fari-read-aloud.json`
(`rotulus/action-1`) below its prefix, with which rotulus can offer "Read aloud"
for its pictures. It is up to the person to switch that on in rotulus.
`fari region doctor` says whether it is on.

`region.ocr` chooses what recognizes the text. `auto` gives the whole page to
`rotulus text`, which uses the first of its readers that is ready, and reads
with Tesseract itself when rotulus cannot; a warning then says why. It never
sends a picture off the machine, unless `region.reader` names a reader that
does. `rotulus` fails instead of using Tesseract, `tesseract` calls it directly,
and `luna` sends the picture through the Codex CLI. A reader that sends pictures
away needs the permission that `luna` needs (`--allow-subscription-ocr`).
`region.reader` (`ID/VARIANT`) and `region.languages` (BCP 47 tags) are passed to
rotulus, and empty ones leave the choice to it. If only `region.language`,
Tesseract's own code, is set, rotulus is asked for the same language.

Tesseract drops the accents of languages it was not asked for. While no setting
of fari names any, a page it read that is surely in another language is read
once more in that one, and `languages` then starts with it. Warnings of a region
that is read at once are among the reading's `notices`.

`reader` is `ID/VARIANT` for a reader of rotulus, and `tesseract` or `luna` when
fari called that itself. Captures and region readings keep it with `languages`
and `warnings` in `recognition.json` (`fari.recognition/1`) beside `ocr.txt`,
which has the lines as they were recognized. Where the reader reports the places
of lines, paragraphs come from them, and a region that is read at once is spoken
in these paragraphs.

`fari region reader [--json]` tells which reader the next capture gets. It reads
no picture, downloads nothing and succeeds whatever is installed. The result has
`ocr`, `rotulus` (installed), `settings` (whether `rotulus settings` exists),
`reader`, `label` (a name for people), `state` (`ready`, `not-enabled`,
`damaged`, `unavailable`, `unchecked`), `languages`, `suggested` (null, or a
reader that rotulus prefers and that only misses its download: `reader`,
`label`, `download_bytes`, `license`), and where they apply `reason` and
`network` (where pictures are sent).

The setting `region.then` tells the overlay what to do with captured text:
`text` puts it in the text box, `read` reads it at once. It does not change the
command line, where `fari region` reads at once unless `--to-text` is given.
`region.next` tells it where the text of a further capture goes: `add` puts it
in a new paragraph below the text in the box, `replace` puts it in the place of
a capture that has the box for itself, unedited. Either way a text that was read
makes room for the next capture, and the scroll of a region takes the place of
the short text of the same region.

## Cost and Time Estimate (`fari.estimate/1`)

`fari estimate [TEXT | -i FILE | --ref REF] [--route ROUTE] [--prep BACKEND] [--max-cost USD] [--zdr|--no-zdr] [--batch] [--root DIR] [--json]`
performs a dry-run estimate without contacting synthesis providers or spending
funds, returning inside the `fari.result/1` envelope:

- `schema`: `"fari.estimate/1"`.
- `route`: resolved synthesis route identifier.
- `prep_backend`: canonical preparation backend name or `"none"`.
- `prep_enabled`: boolean indicating whether preparation is active in the estimate.
- `chars`, `words`, `segments`, `chunks`: input size counts.
- `requests`: optional predicted number of synthesis requests under the route's grouping limits. With preparation enabled it assumes one segment per paragraph or labelled turn.
- `estimated_audio_seconds`: estimated spoken duration derived from `chars` and the route's `chars_per_second`.
- `estimated_wall_seconds`: rough wall-clock estimate accounting for local vs cloud throughput, chunk concurrency, and preparation when enabled.
- `estimated_synth_usd`, `estimated_prep_usd`, `estimated_total_usd`: estimated USD spend components and sum.
- `estimated_change_usd` (present only when `--steer` asks for different content): the part of `estimated_prep_usd` spent changing the text. The other figures are based on the original text.
- `cost_basis`: `"local"`, `"free"`, `"metered"`, or `"subscription"`.
- `max_cost_usd`: effective spend ceiling.
- `within_budget`: boolean (`false` when retry-inclusive preflight spend exceeds `max_cost_usd` or known prepay balance).
- `warnings`: list of warning strings (over budget, privacy/ZDR refusal preview, stale claims/pricing, expired promotions, missing credentials, or unsupported batch routes).

## Handoff Manifest (`fari.manifest/1`)

`fari handoff [REF] [--out DIR] [--format wav|flac|opus] [--bitrate KBPS] [--stems] [--split lines|sections|none] [--strict-cuts] [--chapters/--no-chapters] [--subtitles FORMATS] [--subtitle-style phrase|word|karaoke] [--speakers] [--include-cues] [--lipsync/--no-lipsync] [--viseme-set rhubarb|preston-blair] [--timing/--no-timing] [--recompute-timing] [--timing-method METHOD] [--loudness PRESET|LUFS] [--true-peak DBTP] [--sample-rate HZ] [--bit-depth 16|24] [--trim-silence] [--pad-ms MS] [--fade-ms MS] [--fps FPS] [--embed-provenance] [--include-text] [--manifest-only] [--force] [--root DIR] [--json]`
writes a self-contained bundle per take (default directory `<cwd>/<take_id>-handoff`)
containing:

- `master.<ext>` (default `flac`, preserving the take's source sample rate unless `--sample-rate` is set);
- optional `stems/` (when `--stems`, with speaker stems and `stems.json`);
- optional `lines/` or `sections/` (default `--split lines` when a timeline exists; `--split none` skips splitting);
- optional `chapters.json` (default on when sections exist; embedded in FLAC/Opus masters);
- optional `timing.json` (default on: `fari.timing/1` JSON copy of word and cue timings);
- optional `subtitles.<fmt>` (default `--subtitles srt`; accepts comma-separated formats from `srt`, `vtt`, `ass`, `json`, or `none`);
- optional `lipsync.json` (when `--lipsync`: `fari.lipsync/1` output);
- `manifest.json` written atomically last with `"schema": "fari.manifest/1"`.

All paths inside `manifest.json` are POSIX relative paths from the bundle
directory. Existing outputs are refused unless `--force` is passed
(`invalid_request`, exit 2). With `--json`, stdout emits a `fari.result/1`
envelope carrying the `fari.manifest/1` fields plus absolute `directory` and
`manifest_path` paths.

Top-level `fari.manifest/1` fields:

- `schema`: `"fari.manifest/1"`.
- `take_id`, `reading_id`, `script_id`: TypeIDs identifying the take and its parents.
- `created_at`: UTC ISO timestamp.
- `sample_rate`, `total_samples`, `duration_seconds`: output master sample rate, total sample count, and duration in seconds.
- `fps`: frame rate number or `null`.
- `master`: `{file, format, bytes, sample_rate, bit_depth, total_samples, duration_seconds, source, mastering}`.
- `speakers`: ordered unique speaker summaries `{speaker, family, voice, accent, stem_file, line_count, estimated}`.
- `sections`: section/chapter entries with `index`, `group`, `title`, sample/second/timecode bounds, `segment_ids`, `line_ids`, `aliases`, `speakers`, `file` (when `--split sections`), and `estimated`.
- `clips`: ordered per-line entries with `index`, `segment_id`, `line_id`, `alias`, `speaker`, `kind`, `group`, `group_title`, `text`, `file` (when `--split lines`), untrimmed/trimmed/placement sample bounds, `start_seconds`, `end_seconds`, `duration_seconds`, `boundary_source`, `estimated`, inline `words` scaled to output `sample_rate` (and adjusted for master head trim when `--trim-silence` is used), and inline non-speech `cues`.
- `artifacts`: `{stems_manifest, clips_manifest, chapters, timing, lipsync, subtitles}` where `subtitles` lists `{format, style, file, cue_count}`.
- `provenance`: summary built from `fari.provenance/1` plus `sha256` digest, including `ai_generated`, `disclosure`, `synthesizer`, `preparation`, `cast`, `source` (text omitted unless `--include-text`), `privacy`, `usage`, `usage_rights`, and `timing`.
- `notices`: aggregated notices from export, timing, subtitles, and lip-sync.

With `--manifest-only`, no audio, stem, clip, chapter, subtitle, timing, or
lip-sync files are exported; `manifest.json` is written only when `--out` is
provided, otherwise the document is emitted to stdout.

## Take Provenance (`fari.provenance/1`)

`fari provenance [REF] [--write] [--include-text] [--root DIR] [--json]`
builds (and with `--write` persists atomically as `provenance.json` inside the
take directory) a full provenance record modeled after immutable run records:

- `schema`: `"fari.provenance/1"`.
- `take_id`, `reading_id`, `script_id`: TypeIDs identifying the take and its parents.
- `created_at`, `recorded_at`: UTC ISO timestamps (`recorded_at` prefers `completed_at` when present).
- `fari_version`: package version string.
- `ai_generated`: `true` (explicit AI-generated speech disclosure flag).
- `disclosure`: human-readable AI-generated speech disclosure string.
- `altered`, `change_summary` (present only when the text was changed on request): `true` and one short sentence saying what changed.
- `synthesizer`: `route`, `provider`, `engine`, `model`, `revision`, `voice`, `sample_rate`, `routes_used` (all primary, timeline, and fallback routes), and `fallbacks`.
- `preparation`: `enabled`, `backend`, `model`, `entry`, `expression`, and `fallback_used`.
- `cast`: resolved per-speaker map (`speaker -> {family, voice[, accent]}`).
- `source`: `source_kind`, `source_sha256`, `source_chars`, `segment_count`, and `audio_seconds`, plus `changed_sha256` and `changed_chars` when the text was changed (private source text is omitted unless `--include-text` is requested).
- `privacy`: `zdr`, `training_policy`, `retention_claim`, and `training_claim`.
- `usage`: `synth_usd`, `prep_usd`, `total_usd`, `cost_basis`, `chars_rendered`, and `chars_cached`.
- `usage_rights`: provider license/terms URL, attribution flag, and usage-rights note.
- `timing`: `timing_sources` (counts per timing source from `timing.jsonl`), `cue_count`, and `estimated_count`.

## Duration Fitting (`fari.fit/1`)

`fari fit [REF] [--target SEC | --targets FILE | --from-script] [--out PATH] [--format wav|flac|opus] [--split lines] [--engine auto|rubberband|atempo] [--min-ratio R] [--max-ratio R] [--tolerance-ms MS] [--misfit clamp|skip|fail] [--strict] [--force] [--root DIR] [--json]`
fits a retained take or individual script lines to target durations strictly in
audio post-processing using `ffmpeg` `rubberband` (pitch-preserving, preferred
when compiled into local `ffmpeg`) or chained `atempo` stages within
`[0.5, 2.0]` per stage. Synthesis model speed parameters are never modified,
and `Segment.target_seconds` does not affect `script.render_key`.

- Exactly one of `--target SEC`, `--targets FILE` (JSON object mapping
  `line_id`, `alias`, or `segment_id` to target seconds), or `--from-script`
  (reading `target_seconds` from `script.json`) must be supplied.
- Safety bounds default to `min_ratio = 0.75` and `max_ratio = 1.35` (validated
  against `0.25 <= min_ratio <= 1.0 <= max_ratio <= 4.0`). Tolerance defaults
  to `25.0` ms (`status: "unchanged"` when `|original - target| <= tolerance`).
- When a required ratio (`original_seconds / target_seconds`) falls outside
  `[min_ratio, max_ratio]`, `fari fit` never stretches past the bound. It
  clamps to the bound (`--misfit clamp`, default), leaves the span untouched
  (`--misfit skip`), or fails with `invalid_request` before writing files
  (`--misfit fail` or `--strict`). Every out-of-bounds span produces a
  structured entry in `misfits` with `reason` set to
  `"too_long_for_max_ratio"` or `"too_short_for_min_ratio"`.
- Top-level result fields: `schema` (`"fari.fit/1"`), `take_id`,
  `reading_id`, `source`, `engine`, `format`, `sample_rate`, `min_ratio`,
  `max_ratio`, `tolerance_ms`, `misfit_mode`, `path`, `original_seconds`,
  `achieved_seconds`, `bytes`, `clips` (per-span status, sample offsets,
  `original_seconds`, `target_seconds`, `required_ratio`, `applied_ratio`,
  `achieved_seconds`, `delta_seconds`, and optional `file` when `--split lines`
  is set), `misfits`, `ok` (`len(misfits) == 0`), optional `target_seconds`,
  and optional `clips_directory`.

## Provider Dubbing (`fari.dub/1`)

`fari dub` exposes ElevenLabs `/v1/dubbing` jobs with catalog, credential, and
privacy policy checks, persisting lightweight job metadata under
`<root>/dubs/<dubbing_id>.json`.

- `fari dub create (FILE | --url URL) --target-lang CODE [--source-lang CODE] [--speakers N] [--watermark] [--start-time SEC] [--end-time SEC] [--highest-resolution] [--drop-background] [--name NAME] [--wait] [--poll-interval SEC] [--timeout SEC] [--out PATH] [--transcript srt|webvtt] [--force] [--route ROUTE] [--zdr|--no-zdr] [--allow-training] [--root DIR] [--json]`
- `fari dub status DUBBING_ID [--route ROUTE] [--root DIR] [--json]`
- `fari dub download DUBBING_ID --lang CODE [--out PATH] [--transcript srt|webvtt] [--force] [--route ROUTE] [--root DIR] [--json]`
- `fari dub delete DUBBING_ID [--route ROUTE] [--root DIR] [--json]`

When the resolved ElevenLabs credential declares `zdr_enterprise` and `zdr` is
enabled, `POST /v1/dubbing` sends `enable_logging=false`. Audio and transcript
downloads are written atomically and refuse to overwrite without `--force`.

## Project Chapters, Lexicon, and Export Defaults

A chapter is an ordinary reading listed, in order, under `chapters` in
`fari.json` (`source`, `reading_id`, `prepared_script`). Wherever a command
accepts `REF` for a reading or take, a chapter's file name with or without its
suffix is accepted too, except in `fari replay`.

- `fari project prepare [FILE...] [--force] [speech options] [--json]` returns
  `chapters` (`source`, `reading_id`, `changed`, `lines`, and for changed
  chapters `picks_kept` and `picks_dropped`) and `notices`. Later chapters are
  prepared with the cast and pronunciations of earlier ones. Lines whose text did not change keep
  their identity, pick, variations, target duration and manual edits. When any
  chapter cannot be prepared, nothing is saved. The first preparation sets
  `no_pack = true` unless the project already has that setting. It also draws the
  narrator by the voice preferences, unless one is chosen. Every preparation adds
  the voices it finds to `cast.toml` and leaves those already there alone.
- `fari project render [CHAPTER...] [--dry-run] [speech options] [--json]`
  returns `chapters` with `up_to_date`, `lines`, `render` (lines without
  reusable audio), `changed`, `changed_joins`, `picks`, `chars` and
  `estimated_usd`. A render adds `take_id` and `joins`. The cost ceiling applies
  to the estimate of the whole command as well as to each chapter.
- `fari project check [CHAPTER...] [--json]` returns `joins` per chapter:
  `before`, `after`, `at_seconds`, `measured`, `silence_ms`, `level_jump_db`,
  and `issues` from `too_little_silence`, `too_much_silence`, `clipped_start`,
  `clipped_end` and `level_jump`. Lines sharing one request have
  `measured: false`.
- `fari cast list --evidence` and
  `fari cast audition SPEAKER [--voice V]... [--count N] [--accent A] [--line REF] [--out-dir DIR] [--play]`
  leave scripts and `cast.toml` unchanged. Without `--voice` the candidates have
  the character's accent and gender, and none is an avoided voice.
- `fari voices keep|avoid|allow VOICE [--route ROUTE] [--json]` returns `action`,
  `route`, `family`, `voice`, `saved_voice` (empty when none is saved) and
  `avoided` (the family's list after the change).
- `fari lexicon list|set WORD RESPELLING|unset WORD [--json]` edits `lexicon.toml` and returns
  `words` and `from_preparation`.
- `fari batch submit --ref REF [--script SCRIPT_ID]` submits prepared lines
  that have no reusable audio. The job record gains `script_id` and `lexicon`,
  and its segments gain `voice`, `line_id`, `alias`, `group`, `group_title` and
  `seed`.
- `fari export` takes `format`, `loudness`, `sample_rate`, `stems` and
  `subtitles` from the project settings when the matching flag is absent.
  `--loudness off`, `--no-stems` and `--subtitles none` override them. Written
  subtitles add `subtitles` (`path`, `format`) to the result.

## Per-Line Variations (`fari.variations/1`) and Picks

Scripts support optional per-line `target_seconds`, `variant` (`0` = default
original take; positive integers identify alternate variations), and
`variations` (recorded `LineVariation` entries carrying `variant`,
`render_key`, `seed`, `audio_seconds`, and `created_at`). In `fari-script/1`
headers, `variant=N` (when `N > 0`) and `target=Xs` (when set) round-trip
after `@alias` and `#line_...`. When `variant == 0` and `seed is None`,
`script.render_key` omits both fields so existing render keys remain unchanged.

- `fari script vary [REF] --line LINE_REF --count N [--script SCRIPT_ID] [--out-dir DIR] [--play] [speech options] [--root DIR] [--json]`
  resolves `LINE_REF` by `line_id`, `alias`, or `segment_id`, synthesizes `N`
  new single-line variations with deterministic seeds, caches each in the audio
  cache under its unique `render_key`, saves them on a new script revision
  without modifying other lines, and returns `fari.variations/1` with
  `schema`, `reading_id`, `script_id`, `parent_script_id`, `line_id`,
  `segment_id`, `alias`, `route`, `sample_rate`, and `variations` (each entry
  carries `variant`, `render_key`, `seed`, `audio_seconds`, `cache_key`,
  `cache_path`, and optional preview WAV `path`).
- `fari script pick [REF] --line LINE_REF --variant N [--script SCRIPT_ID] [--render] [--no-pack] [speech options] [--root DIR] [--json]`
  records `variant = N` (`0` for original, or a recorded variation) on the line
  in a new script revision, returning `reading_id`, `script_id`,
  `parent_script_id`, `line_id`, `segment_id`, `alias`, `picked_variant`, and
  `render_key`. With `--render`, it immediately renders a new take from the
  updated script (reusing cached audio for the picked single-line variation;
  segments with `variant > 0` are not packed into multi-speaker batches).
