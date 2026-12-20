# Plain-Text Script Format (`fari-script/1`) and Script Commands

Readings store immutable performance script versions under
`readings/<reading_id>/scripts/<script_id>/{script.json, brief.json}`. Each
segment in `script.json` (`fari/script-2`) carries an integer `group` holding
the preparation chunk index it came from, and synthesis batches never span a
group boundary. Editing a script therefore invalidates only the batches in the
groups touched by the edit; unchanged groups are served from the audio cache
when re-rendered.

## Plain-Text Format (`fari-script/1`)

```text
# fari-script/1  reading_01...  script_01...
# Comment lines start with "#". A line "[Speaker]" or "[Speaker | delivery]" starts a segment;
# the text below it, up to the next header or "---", is that segment. "---" or "--- Title" starts a new section.
# Optional "@alias" and "#line_..." tags after "]" preserve stable line aliases and TypeIDs across edits.
# Cues sit inline as {pause}, {laugh}, ... (known: pause, long_pause, sigh, gasp, laugh, chuckle, cough, breath).
# A heading or other non-prose segment adds "kind=<kind>": "[Narrator | kind=heading]".
# Write "{{" and "}}" for literal braces.

--- Opening

[Narrator] @narrator-01 #line_01jg...
It was late.

[Alice | whispering] @alice-02 #line_01jg...
Are you awake? {pause} I heard something.

--- Chapter Two

[Narrator | kind=heading] @narrator-03 #line_01jg...
Chapter Two
```

### Grammar and Rules

- **Comments:** Any line whose first non-whitespace character is `#` is ignored.
- **Segment headers:** A line alone on its line matching
  `[speaker]`, `[speaker | delivery]`, `[speaker | kind=<kind>]`, or
  `[speaker | delivery | kind=<kind>]`, optionally followed by `@<alias>`
  and/or `#line_<suffix>` metadata tags.
  - `@<alias>` carries a short human-readable identifier (lowercase letters,
    digits, `.`, `_`, or `-`, up to 64 characters) and `#line_<suffix>` carries
    the segment's stable UUIDv7 TypeID.
  - Valid kinds are `prose` (default, omitted on prose segments unless needed to
    disambiguate a delivery starting with `kind=`), `dialogue`, `heading`,
    `verse`, `footnote`, and `code`.
  - Inside header fields, `\`, `|`, `[`, and `]` are escaped with a leading
    backslash (`\\`, `\|`, `\[`, `\]`).
- **Segment text:** All lines after a header up to the next header or `---` are
  joined with single newlines. Leading and trailing blank lines are trimmed;
  internal blank lines are preserved as paragraph breaks. Every segment must
  contain non-empty spoken text.
- **Groups and section titles:** A line containing `---` or `--- Section Title`
  separates groups (numbered starting at 1). A titled `--- Section Title` line
  before the first segment names group 1. Leading bare `---`, trailing
  separators, and consecutive separators with no segment in between are parse
  errors. When a group has no explicit `--- Title`, chapter export falls back
  to the first `kind=heading` segment text in that group, then `"Section N"`.
- **Inline point cues and literal braces:**
  - Known cues are `pause`, `long_pause`, `sigh`, `gasp`, `laugh`, `chuckle`,
    `cough`, and `breath`.
  - `{cue}` becomes a `PointCue(at=<offset>, cue)` anchored to its character
    offset in the cue-free text. Unknown cues, empty `{}` cues, unclosed `{`,
    and stray `}` are parse errors.
  - Literal braces are written as `{{` and `}}`.
- **Parse errors:** Every parse error reports a 1-based line number and a short
  reason (`line N: reason`).

## Commands

### `fari script show [REF] [--script SCRIPT_ID] [--json]`

Prints the `fari-script/1` text of a reading's current script (the script used
by its newest take, or the specific version selected with `--script`). `REF`
accepts `latest`, a reading or take TypeID, a unique prefix of its random part,
or a path to a reading or take directory.

With `--json`, emits a `fari.result/1` envelope whose `result` is:

```json
{"reading_id":"reading_...","script_id":"script_...","text":"..."}
```

### `fari script edit [REF] [--script SCRIPT_ID] [--render] [--no-play] [speech options] [--json]`

Writes the script's plain-text form to
`$XDG_RUNTIME_DIR/fari/edit/<script_id>.txt` (directory mode `0700`, file mode
`0600`) and launches `$VISUAL`, else `$EDITOR`, else `vi` (split with `shlex`,
with the file path appended and the TTY inherited). The temporary file is
removed after success, abort, or error.

- A nonzero editor exit, an emptied file, or an unchanged save prints
  `no changes` and exits 0 without creating a new script version.
- On a parse error in an interactive TTY, the file is reopened with
  `# error: line N: reason` prepended at the top until it parses or the user
  empties the file or aborts. Without a TTY, a parse error exits with status 2
  and reports the error instead of reopening.
- On success, an immutable new version (`script_...`, `parent` set to the edited
  script id) is appended to `reading.json`:
  - `script.json` receives fresh segment ids (`seg-0001`, ...), `group` and
    `group_title` values from the edited text, and empty render keys (computed
    at render time for the active route). Surviving lines carrying `#line_...`
    and `@alias` keep their exact TypeID and alias across text edits and
    reordering; newly inserted or duplicated lines receive fresh `line_` TypeIDs
    and deduplicated aliases.
  - `brief.json` is copied from the parent version: speakers that no longer
    appear remain in the brief, and newly introduced speakers are added with an
    empty `voice_hint`.
- Prints the new script id. With `--render`, immediately renders the new version
  into a new take as in `fari script render`.

### `fari script render [REF] [--script SCRIPT_ID] [--no-play] [--keep LEVEL] [speech options] [--json]`

Creates a new take in the same reading from the reading's newest script version
(or an earlier version selected with `--script`).

- Preparation does not run; segments go straight to speaker casting, dialect cue
  filtering, delivery linting, and synthesis on the active route.
- Render keys are computed per segment for the route, and the take freezes the
  resolved cast and merged lexicon as usual with `script_id` pointing at the
  rendered version.
- Unchanged groups hit the audio cache.
- Plays by default like `fari speak`; `--no-play` synthesizes without playing.
- With `--json`, returns the standard speak result shape inside a
  `fari.result/1` envelope.
