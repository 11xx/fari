"""The preparation prompt: every sentence sent to a backend, composed in one place.

``prompt_identity`` digests what is actually composed, so editing any piece here
invalidates cached preparation without a version to maintain.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from . import dialects

if TYPE_CHECKING:
    from . import script

HARNESS_SYSTEM_PROMPT = "You are a text transformation script. Output only the requested result."
OPENING_EXCERPT_CHARS = 2000

EXPRESSIVE_BASE_INSTRUCTION = (
    "Prepare the text supplied for text-to-speech. Repair unambiguous "
    "transcription damage (such as a standalone | where grammar requires the "
    "pronoun I) and leave clean, natural spoken prose free of leftover markup. "
    "Preserve every name, unusual word, archaic or nonstandard spelling, "
    "number, capitalization choice, and punctuation mark. Keep every passage in "
    "the language it is written in; never translate it. Never paraphrase, "
    "summarize, add, remove, censor, or modernize content. Reproduce the "
    "entire text; never omit or deduplicate repeated passages. Preserve "
    "paragraph boundaries."
)
INSTRUCTION = f"{EXPRESSIVE_BASE_INSTRUCTION} Return only the result."

# JSON-mode backends also name the passage, so a player can show a title instead of the
# opening words. Harness backends and Codex's strict schema return the text alone.
TITLE_INSTRUCTION = (
    " Also give the passage a short title of two to six words, in the passage's own "
    "language, as \"title\"."
)
JSON_SHAPE = f'{INSTRUCTION}{TITLE_INSTRUCTION} Return JSON of the form {{"text": ..., "title": ...}}.'

SEGMENT_RULES = (
    "Split CHUNK into ordered JSON segments. A first-person narrator who also speaks is "
    'one speaker (use their canonical name, not narrator plus character); otherwise use '
    '"narrator" for narration. Attribute every quoted speech to the right speaker. Put '
    'songs or poetry in their own segment with kind "verse" and preserve line breaks. '
    "Keep attribution words in the narration. For example, in 'Go, said Elena', "
    "Elena speaks 'Go' and the narrator reads 'said Elena'. Only a transcript's leading "
    '"Name:" label may be left out. Reuse the cast\'s exact names. '
    "When narration and quoted speech share one segment, keep their quotation marks. "
    "Put only pure spoken text in text, never markup or stage directions."
)

# What to put in each segment's delivery and cues, by expression level.
DIRECTION_RULES = {
    "speakers": 'Leave delivery as "" and cues as [].',
    "directed": (
        "Split a speaker's turn into consecutive segments when the mood or pace shifts. "
        "Set delivery to 2 to 5 plain words of tone or pace (no persona, voice, or accent), "
        "or empty string for ordinary narration. A quiet scene does not make narration quiet: "
        "direct whispering only in dialogue the text says is whispered. "
        'Put allowed point cues only in cues as {"at": <char offset into text>, "cue": "<name>"}.'
    ),
}

_SEGMENT_SHAPE = (
    '"segments": [{"speaker": "...", "delivery": "...", '
    '"kind": "prose|dialogue|heading|verse|footnote|code", "text": "...", "cues": []}]'
)
FIRST_CHUNK_SHAPE = (
    'Return JSON only: {"title": "<2-6 words>", '
    '"brief": {"kind": "...", "register": "...", "narrator": "<narrator name>", '
    '"cast": [{"name": "...", "voice_hint": "short phrase like female, warm"}], '
    '"lexicon": [{"word": "...", "respelling": "..."}]}, '
    f"{_SEGMENT_SHAPE}}}."
)
LATER_CHUNK_SHAPE = (
    'Return JSON only: {"brief": {"cast": [{"name": "...", "voice_hint": "..."}], '
    f'"lexicon": []}}, {_SEGMENT_SHAPE}}}. '
    "Keep canonical speaker names from the document brief, use the "
    "brief's narrator name for narration, and include in brief only newly introduced "
    "speakers or lexicon terms."
)

EXCERPT_HEADER = "OPENING EXCERPT (read-only context for the document brief; segment only CHUNK below):"
BRIEF_HEADER = "DOCUMENT BRIEF (read-only context; keep canonical speaker names):"
KNOWN_HEADER = (
    "KNOWN CAST AND PRONUNCIATIONS (read-only context from earlier chapters; keep canonical speaker names):"
)

TEXT_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
    "additionalProperties": False,
}

EXPRESSIVE_GEMINI_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "brief": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "register": {"type": "string"},
                "narrator": {"type": "string"},
                "cast": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "voice_hint": {"type": "string"},
                        },
                        "required": ["name"],
                    },
                },
                "lexicon": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "word": {"type": "string"},
                            "respelling": {"type": "string"},
                        },
                        "required": ["word", "respelling"],
                    },
                },
            },
        },
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "delivery": {"type": "string"},
                    "kind": {"type": "string"},
                    "text": {"type": "string"},
                    "cues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "at": {"type": "integer"},
                                "cue": {"type": "string"},
                            },
                            "required": ["at", "cue"],
                        },
                    },
                },
                "required": ["speaker", "delivery", "kind", "text", "cues"],
            },
        },
    },
    "required": ["segments"],
}

EXPRESSIVE_CODEX_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "brief": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "register": {"type": "string"},
                "narrator": {"type": "string"},
                "cast": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "voice_hint": {"type": "string"},
                        },
                        "required": ["name", "voice_hint"],
                        "additionalProperties": False,
                    },
                },
                "lexicon": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "word": {"type": "string"},
                            "respelling": {"type": "string"},
                        },
                        "required": ["word", "respelling"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["kind", "register", "narrator", "cast", "lexicon"],
            "additionalProperties": False,
        },
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string"},
                    "delivery": {"type": "string"},
                    "kind": {"type": "string"},
                    "text": {"type": "string"},
                    "cues": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "at": {"type": "integer"},
                                "cue": {"type": "string"},
                            },
                            "required": ["at", "cue"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["speaker", "delivery", "kind", "text", "cues"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "brief", "segments"],
    "additionalProperties": False,
}


def build_expressive_instruction(
    expression: str,
    dialect: dialects.DialectProfile,
    *,
    is_first: bool = True,
) -> str:
    """Compose the system instruction for one expressive chunk."""
    return "\n\n".join(
        (
            EXPRESSIVE_BASE_INSTRUCTION,
            SEGMENT_RULES,
            DIRECTION_RULES[expression],
            dialect.prompt_block(expression),
            FIRST_CHUNK_SHAPE if is_first else LATER_CHUNK_SHAPE,
        )
    )


def build_expressive_user_text(
    chunk: str,
    *,
    opening_excerpt: str | None = None,
    brief_context: script.DocumentBrief | None = None,
) -> str:
    """Format the user message for one expressive chunk with its optional context."""
    context = ""
    if brief_context is not None:
        header = KNOWN_HEADER if opening_excerpt else BRIEF_HEADER
        brief_json = json.dumps(brief_context.prompt_context(), ensure_ascii=False)
        context = f"{header}\n{brief_json}\n\n"
    if opening_excerpt:
        context += f"{EXCERPT_HEADER}\n{opening_excerpt[:OPENING_EXCERPT_CHARS].strip()}\n\n"
    return f"{context}CHUNK:\n{chunk}"


def prompt_identity(
    expression: str = "clean",
    dialect: dialects.DialectProfile | None = None,
    *,
    is_first: bool = True,
) -> str:
    """Digest everything fixed in the request for one kind of chunk."""
    pieces: list[object] = [HARNESS_SYSTEM_PROMPT]
    if dialect is None or expression not in DIRECTION_RULES:
        pieces += [INSTRUCTION, TITLE_INSTRUCTION, JSON_SHAPE, TEXT_SCHEMA]
    else:
        pieces += [
            build_expressive_instruction(expression, dialect, is_first=is_first),
            build_expressive_user_text("", opening_excerpt="-") if is_first else BRIEF_HEADER,
            EXPRESSIVE_GEMINI_SCHEMA,
            EXPRESSIVE_CODEX_SCHEMA,
        ]
    encoded = json.dumps(pieces, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()
