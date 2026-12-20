"""Direct ElevenLabs v4 streaming speech, dialogue, subscription, and sound-effects adapter."""

from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import os
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from .. import casting, credentials, dialects
from ..catalog import RouteSpec
from ..credentials import ResolvedCredential
from ..protocol import SAMPLE_WIDTH
from . import http_transport
from .contract import CancelToken, SynthesisRequest
from .http_transport import (
    DEFAULT_MAX_RETRIES,
    HttpRequestError,
    MissingPermissionError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    RateLimitError,
    _notify_retry,
    is_transient_transport_error,
    retry_backoff_seconds,
)

DEFAULT_BASE_URL = "https://api.elevenlabs.io/v1"
DEFAULT_AUTH_HOST = "api.elevenlabs.io"
DIALOGUE_MAX_SPEAKERS = 10
DIALOGUE_CONTEXT_MAX_CHARS = 100
SFX_MIN_SECONDS = 0.5
SFX_MAX_SECONDS = 30.0


def _build_multipart_form_data(
    fields: Sequence[tuple[str, str]],
    files: Sequence[tuple[str, str, str, bytes]] = (),
) -> tuple[bytes, str]:
    """Encode multipart/form-data fields and file uploads using stdlib only."""
    boundary = f"fari-{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for name, value in fields:
        safe_name = str(name).replace("\r", "").replace("\n", "").replace('"', '\\"')
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{safe_name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )
    for field_name, filename, content_type, data in files:
        safe_field = str(field_name).replace("\r", "").replace("\n", "").replace('"', '\\"')
        safe_file = str(filename).replace("\r", "").replace("\n", "").replace('"', '\\"')
        safe_type = str(content_type or "application/octet-stream").replace("\r", "").replace("\n", "")
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{safe_field}"; filename="{safe_file}"\r\n'
            f"Content-Type: {safe_type}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _trim_tail(text: str, limit: int) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[-limit:].lstrip()


def _trim_head(text: str, limit: int) -> str:
    cleaned = _collapse_ws(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip()


def _merge_alignment_track(
    target: dict[str, list[Any]],
    track: Mapping[str, Any],
) -> None:
    chars = track.get("characters")
    starts = track.get("character_start_times_seconds")
    ends = track.get("character_end_times_seconds")
    if not (isinstance(chars, list) and isinstance(starts, list) and isinstance(ends, list)):
        return
    n = min(len(chars), len(starts), len(ends))
    if n <= 0:
        return
    target["characters"].extend(str(chars[i]) for i in range(n))
    target["character_start_times_seconds"].extend(float(starts[i]) for i in range(n))
    target["character_end_times_seconds"].extend(float(ends[i]) for i in range(n))


def _append_alignment_chunk(
    chunk: Mapping[str, Any],
    alignment_acc: dict[str, list[Any]],
    normalized_acc: dict[str, list[Any]],
    voice_segments_acc: list[dict[str, Any]],
    seen_voice_keys: set[tuple[Any, ...]],
) -> bytes:
    raw_audio = chunk.get("audio_base64")
    pcm = b""
    if isinstance(raw_audio, str) and raw_audio:
        pcm = base64.b64decode(raw_audio)
    raw_align = chunk.get("alignment")
    if isinstance(raw_align, Mapping):
        _merge_alignment_track(alignment_acc, raw_align)
    raw_norm = chunk.get("normalized_alignment")
    if isinstance(raw_norm, Mapping):
        _merge_alignment_track(normalized_acc, raw_norm)
    raw_vs = chunk.get("voice_segments")
    if isinstance(raw_vs, list):
        for seg in raw_vs:
            if not isinstance(seg, Mapping):
                continue
            key = (
                seg.get("dialogue_input_index"),
                seg.get("character_start_index"),
                seg.get("character_end_index"),
            )
            if key in seen_voice_keys:
                continue
            seen_voice_keys.add(key)
            voice_segments_acc.append(dict(seg))
    return pcm


def _finalize_alignment(
    alignment_acc: dict[str, list[Any]],
    normalized_acc: dict[str, list[Any]],
    voice_segments_acc: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if (
        not alignment_acc["characters"]
        and not normalized_acc["characters"]
        and not voice_segments_acc
    ):
        return None
    out: dict[str, Any] = {}
    if alignment_acc["characters"]:
        out["alignment"] = alignment_acc
    if normalized_acc["characters"]:
        out["normalized_alignment"] = normalized_acc
    if voice_segments_acc:
        voice_segments_acc.sort(
            key=lambda item: (
                float(item.get("start_time_seconds", 0.0)),
                int(item.get("character_start_index", 0)),
            )
        )
        out["voice_segments"] = voice_segments_acc
    return out


def parse_alignment_stream(raw_lines: Iterable[str | bytes]) -> tuple[bytes, dict[str, Any] | None]:
    """Parse an ElevenLabs ``with-timestamps`` JSON or NDJSON response stream.

    Returns ``(pcm_bytes, merged_alignment_dict_or_none)``. Handles both single
    JSON responses and streaming newline-delimited JSON chunks.
    """
    alignment_acc: dict[str, list[Any]] = {
        "characters": [],
        "character_start_times_seconds": [],
        "character_end_times_seconds": [],
    }
    normalized_acc: dict[str, list[Any]] = {
        "characters": [],
        "character_start_times_seconds": [],
        "character_end_times_seconds": [],
    }
    voice_segments_acc: list[dict[str, Any]] = []
    seen_voice_keys: set[tuple[Any, ...]] = set()
    pcm_parts: list[bytes] = []

    for raw in raw_lines:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        stripped = text.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if not isinstance(parsed, Mapping):
            continue
        pcm = _append_alignment_chunk(
            parsed, alignment_acc, normalized_acc, voice_segments_acc, seen_voice_keys
        )
        if pcm:
            pcm_parts.append(pcm)
    return b"".join(pcm_parts), _finalize_alignment(
        alignment_acc, normalized_acc, voice_segments_acc
    )


class ElevenLabsAdapter:
    """Streaming 24 kHz PCM adapter for direct ElevenLabs v4 and v4 Turbo routes."""

    def __init__(
        self,
        spec: RouteSpec,
        credential: ResolvedCredential,
        *,
        zdr: bool = True,
        voice: str = "",
        style: str = "",
        cast: Mapping[str, Mapping[str, Any]] | None = None,
        voice_settings: Mapping[str, Any] | None = None,
        timeout: float = 60.0,
        client: PersistentHttpsClient | None = None,
        caps_path: Path | None = None,
        environ: Mapping[str, str] | None = None,
        on_notice: Callable[[str], None] | None = None,
        with_timestamps: bool = False,
    ) -> None:
        self.spec = spec
        self.credential = credential
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.source = "cloud:elevenlabs"
        self.use_daemon = False
        self.zdr = zdr
        self.voice = voice or spec.default_voice or "Sarah"
        self.style = style
        self.cast = dict(cast or {})
        self.voice_settings = dict(voice_settings) if voice_settings else None
        self.with_timestamps = bool(with_timestamps)
        self._client = client or PersistentHttpsClient(
            spec.base_url or DEFAULT_BASE_URL, timeout=timeout
        )
        self._caps_path = caps_path
        self._environ = environ
        self._on_notice = on_notice
        self.on_retry: Callable[[BaseException], None] | None = None
        self._tls = threading.local()
        self._last_usage: dict[str, Any] = {}
        self._last_cost_usd: float | None = None
        self._last_alignment: dict[str, Any] | None = None
        self.last_notices: list[str] = []

    @property
    def last_usage(self) -> dict[str, Any]:
        return getattr(self._tls, "last_usage", self._last_usage)

    @last_usage.setter
    def last_usage(self, value: dict[str, Any]) -> None:
        self._tls.last_usage = value
        self._last_usage = value

    @property
    def last_cost_usd(self) -> float | None:
        return getattr(self._tls, "last_cost_usd", self._last_cost_usd)

    @last_cost_usd.setter
    def last_cost_usd(self, value: float | None) -> None:
        self._tls.last_cost_usd = value
        self._last_cost_usd = value

    @property
    def last_alignment(self) -> dict[str, Any] | None:
        return getattr(self._tls, "last_alignment", self._last_alignment)

    @last_alignment.setter
    def last_alignment(self, value: dict[str, Any] | None) -> None:
        self._tls.last_alignment = value
        self._last_alignment = value

    def close(self) -> None:
        self._client.close()

    def preconnect(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> bool:
        return self._client.preconnect(cancel=cancel, timeout=timeout)

    def identity(self) -> dict[str, Any]:
        model_str = (
            f"{self.spec.model}@{self.spec.model_revision}"
            if self.spec.model_revision
            else self.spec.model
        )
        return {
            "engine": self.spec.adapter,
            "provider": self.spec.provider,
            "model": model_str,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def privacy_claims(self) -> dict[str, Any]:
        base = self.spec.privacy_for_tier(self.credential.declared_tier).as_dict()
        if self.credential.declared_tier == "zdr_enterprise" and self.zdr:
            base["retention"] = "zero"
        return base

    def declared_tier(self) -> str:
        return self.credential.declared_tier

    def key_fingerprint(self) -> str:
        return self.credential.fingerprint

    def credential_source(self) -> str:
        return self.credential.source

    def cost_basis(self) -> str:
        if not self.spec.is_metered:
            return "local"
        if self.credential.declared_tier == "free":
            return "free-tier"
        return "metered"

    def render_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "output": f"pcm_{self.sample_rate}",
            "model_id": self.spec.model,
        }
        if self.voice_settings:
            params["voice_settings"] = dict(self.voice_settings)
        return params

    def ping(self) -> bool:
        return True

    def _query_string(self) -> str:
        params: dict[str, str] = {"output_format": f"pcm_{self.sample_rate}"}
        if self.credential.declared_tier == "zdr_enterprise" and self.zdr:
            params["enable_logging"] = "false"
        return urlencode(params)

    def _voice_for_speaker(
        self,
        speaker: str,
        default_voice: str,
        assigned: dict[str, str],
        speaker_voices: Mapping[str, str] | None = None,
    ) -> str:
        if speaker in assigned:
            return assigned[speaker]
        if speaker_voices:
            direct = speaker_voices.get(speaker)
            if not direct:
                low = speaker.strip().lower()
                for sp_name, sp_voice in speaker_voices.items():
                    if sp_name.strip().lower() == low:
                        direct = sp_voice
                        break
            if direct:
                assigned[speaker] = direct
                return direct
        pinned = casting.cast_pin_for(self.cast, speaker, "elevenlabs")
        if pinned:
            assigned[speaker] = pinned
            return pinned
        voice_map = self.spec.voice_id_map()
        lowered = speaker.strip().lower()
        for name, vid in voice_map.items():
            if name.lower() == lowered or vid == speaker.strip():
                assigned[speaker] = name
                return name
        used_ids = {self.spec.resolve_voice_id(v) for v in assigned.values()}
        if not assigned:
            assigned[speaker] = default_voice
            return default_voice
        for candidate in self.spec.voices:
            if self.spec.resolve_voice_id(candidate) not in used_ids:
                assigned[speaker] = candidate
                return candidate
        assigned[speaker] = default_voice
        return default_voice

    def build_request(
        self,
        request: SynthesisRequest,
        *,
        with_timestamps: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """Build ``(path_with_query, json_body)`` for speech or dialogue synthesis.

        Escapes literal ``<...>``, ``[...]``, and ``|...|`` in source text
        before inserting ElevenLabs square-bracket delivery and cue tags.
        Requests with two or more distinct speakers use ``/text-to-dialogue/stream``
        with ``inputs: [{text, voice_id}]`` and 100-character-capped ``previous_text``
        and ``future_text`` fields. Single-speaker requests use
        ``/text-to-speech/{voice_id}/stream`` with 100-character-capped
        ``previous_text`` and ``next_text``. When ``with_timestamps`` is true,
        targets the ``/with-timestamps`` JSON-stream endpoints. Request ids are
        never chained.
        """
        ts_suffix = "/with-timestamps" if with_timestamps else ""
        dialect = dialects.dialect_for_route(self.route, self.spec)
        non_empty = [seg for seg in request.segments if seg.text and seg.text.strip()]
        speakers: list[str] = []
        for seg in non_empty:
            sp = (seg.speaker or "").strip()
            if sp and sp not in speakers:
                speakers.append(sp)

        speaker_voices = {sp: v for sp, v in request.speaker_voices if sp and v}
        query = self._query_string()
        default_voice = (request.voice or self.voice).strip() or self.spec.default_voice or "Sarah"

        if len(speakers) >= 2 and "multi_speaker_10" in self.spec.capabilities:
            if len(speakers) > DIALOGUE_MAX_SPEAKERS:
                raise ValueError(
                    f"ElevenLabs text-to-dialogue supports at most {DIALOGUE_MAX_SPEAKERS} "
                    f"distinct speakers per request, got {len(speakers)}"
                )
            assigned: dict[str, str] = {}
            inputs: list[dict[str, str]] = []
            for seg in non_empty:
                sp = (seg.speaker or "narrator").strip()
                voice_name = self._voice_for_speaker(sp, default_voice, assigned, speaker_voices)
                voice_id = self.spec.resolve_voice_id(voice_name)
                rendered = dialects.render_segment_text(seg, dialect)
                inputs.append({"text": rendered, "voice_id": voice_id})
            payload: dict[str, Any] = {
                "inputs": inputs,
                "model_id": self.spec.model,
            }
            if request.seed is not None:
                payload["seed"] = int(request.seed)
            if request.previous_text.strip():
                payload["previous_text"] = _trim_tail(
                    request.previous_text, DIALOGUE_CONTEXT_MAX_CHARS
                )
            if request.next_text.strip():
                payload["future_text"] = _trim_head(
                    request.next_text, DIALOGUE_CONTEXT_MAX_CHARS
                )
            return f"/text-to-dialogue/stream{ts_suffix}?{query}", payload

        voice_name = default_voice
        if len(speakers) == 1 and not request.voice:
            assigned_one: dict[str, str] = {}
            voice_name = self._voice_for_speaker(speakers[0], default_voice, assigned_one, speaker_voices)
        voice_id = self.spec.resolve_voice_id(voice_name)
        rendered_text = "\n\n".join(dialects.render_segment_text(seg, dialect) for seg in non_empty)
        payload = {
            "text": rendered_text,
            "model_id": self.spec.model,
        }
        if request.seed is not None:
            payload["seed"] = int(request.seed)
        if self.voice_settings:
            payload["voice_settings"] = dict(self.voice_settings)
        if request.previous_text.strip():
            payload["previous_text"] = _trim_tail(
                request.previous_text, DIALOGUE_CONTEXT_MAX_CHARS
            )
        if request.next_text.strip():
            payload["next_text"] = _trim_head(
                request.next_text, DIALOGUE_CONTEXT_MAX_CHARS
            )
        return f"/text-to-speech/{quote(voice_id, safe='')}/stream{ts_suffix}?{query}", payload

    def _record_and_emit_missing_permission(self, err: MissingPermissionError) -> None:
        newly, notice = credentials.record_missing_permission(
            self.credential.fingerprint,
            err.permission,
            host=self.spec.auth_host or DEFAULT_AUTH_HOST,
            feature=err.feature,
            message=err.reason,
            path=self._caps_path,
            environ=self._environ,
        )
        if newly:
            self.last_notices.append(notice)
            if self._on_notice is not None:
                try:
                    self._on_notice(notice)
                except Exception:
                    pass

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        if not request.text.strip():
            yield iter(())
            return

        disabled_reason = credentials.feature_disabled_reason(
            self.credential.fingerprint,
            "tts",
            declared_capabilities=self.credential.declared_capabilities,
            require_declared=False,
            path=self._caps_path,
            environ=self._environ,
        )
        if disabled_reason is not None:
            raise MissingPermissionError(
                disabled_reason,
                permission="text_to_speech",
                feature="tts",
                route=self.route,
                reason=disabled_reason,
                already_recorded=True,
            )

        use_ts = self.with_timestamps
        path, payload = self.build_request(request, with_timestamps=use_ts)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "xi-api-key": self.credential.secret,
            "Content-Type": "application/json",
            "Accept": "application/json" if use_ts else "application/octet-stream",
        }
        self.last_usage = {}
        self.last_cost_usd = None
        self.last_alignment = None

        def _stream() -> Iterator[bytes]:
            retry_attempt = 0
            self._client.on_retry = self.on_retry
            while True:
                in_body = False
                emitted_audio = False
                total_bytes = 0
                carry = b""
                alignment_acc: dict[str, list[Any]] = {
                    "characters": [],
                    "character_start_times_seconds": [],
                    "character_end_times_seconds": [],
                }
                normalized_acc: dict[str, list[Any]] = {
                    "characters": [],
                    "character_start_times_seconds": [],
                    "character_end_times_seconds": [],
                }
                voice_segments_acc: list[dict[str, Any]] = []
                seen_voice_keys: set[tuple[Any, ...]] = set()
                try:
                    with self._client.request_stream(
                        "POST",
                        path,
                        headers=headers,
                        body=body,
                        cancel=cancel,
                        max_retries=max(0, DEFAULT_MAX_RETRIES - retry_attempt),
                    ) as (_, resp):
                        in_body = True
                        if use_ts:
                            line_buf = b""
                            while True:
                                if cancel is not None and cancel.is_cancelled:
                                    break
                                chunk = resp.read(4096)
                                if not chunk:
                                    if cancel is None or not cancel.is_cancelled:
                                        http_transport.raise_if_truncated_response(resp)
                                    break
                                line_buf += chunk
                                while b"\n" in line_buf:
                                    raw_line, line_buf = line_buf.split(b"\n", 1)
                                    stripped = raw_line.strip()
                                    if not stripped:
                                        continue
                                    parsed = json.loads(stripped.decode("utf-8"))
                                    if not isinstance(parsed, Mapping):
                                        continue
                                    pcm = _append_alignment_chunk(
                                        parsed,
                                        alignment_acc,
                                        normalized_acc,
                                        voice_segments_acc,
                                        seen_voice_keys,
                                    )
                                    data = carry + pcm
                                    rem = len(data) % SAMPLE_WIDTH
                                    if rem:
                                        carry = data[-rem:]
                                        data = data[:-rem]
                                    else:
                                        carry = b""
                                    if data:
                                        emitted_audio = True
                                        total_bytes += len(data)
                                        yield data
                            if line_buf.strip() and not (cancel is not None and cancel.is_cancelled):
                                parsed = json.loads(line_buf.decode("utf-8"))
                                if isinstance(parsed, Mapping):
                                    pcm = _append_alignment_chunk(
                                        parsed,
                                        alignment_acc,
                                        normalized_acc,
                                        voice_segments_acc,
                                        seen_voice_keys,
                                    )
                                    data = carry + pcm
                                    rem = len(data) % SAMPLE_WIDTH
                                    if rem:
                                        carry = data[-rem:]
                                        data = data[:-rem]
                                    else:
                                        carry = b""
                                    if data:
                                        emitted_audio = True
                                        total_bytes += len(data)
                                        yield data
                            self.last_alignment = _finalize_alignment(
                                alignment_acc, normalized_acc, voice_segments_acc
                            )
                        else:
                            while True:
                                if cancel is not None and cancel.is_cancelled:
                                    break
                                chunk = resp.read(4096)
                                if not chunk:
                                    if cancel is None or not cancel.is_cancelled:
                                        http_transport.raise_if_truncated_response(resp)
                                    break
                                data = carry + chunk
                                rem = len(data) % SAMPLE_WIDTH
                                if rem:
                                    carry = data[-rem:]
                                    data = data[:-rem]
                                else:
                                    carry = b""
                                if data:
                                    emitted_audio = True
                                    total_bytes += len(data)
                                    yield data
                    break
                except InterruptedError:
                    raise
                except MissingPermissionError as err:
                    if not err.route:
                        err.route = self.route
                    self._record_and_emit_missing_permission(err)
                    raise
                except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
                    if not err.route:
                        err.route = self.route
                    raise
                except (http.client.HTTPException, OSError) as err:
                    if cancel is not None and cancel.is_cancelled:
                        raise InterruptedError("HTTP stream cancelled") from None
                    if (
                        not in_body
                        or emitted_audio
                        or retry_attempt >= DEFAULT_MAX_RETRIES
                        or not is_transient_transport_error(err)
                    ):
                        raise
                    retry_attempt += 1
                    _notify_retry(self.on_retry, err)
                    http_transport._sleep_cancellable(retry_backoff_seconds(retry_attempt), cancel)

            audio_seconds = total_bytes / (self.sample_rate * SAMPLE_WIDTH)
            self.last_usage = {
                "chars": len(request.text),
                "audio_seconds": round(audio_seconds, 3),
            }
            if self.credential.declared_tier == "free":
                self.last_cost_usd = 0.0
            else:
                self.last_cost_usd = self.spec.actual_usd(
                    chars=len(request.text),
                    audio_seconds=audio_seconds,
                )

        yield _stream()

    @contextmanager
    def frames_with_timestamps(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        """Stream PCM from ElevenLabs ``/with-timestamps`` and store ``last_alignment``."""
        prev = self.with_timestamps
        self.with_timestamps = True
        try:
            with self.frames(request, cancel=cancel) as stream:
                yield stream
        finally:
            self.with_timestamps = prev

    def _dubbing_query(self) -> str:
        if self.credential.declared_tier == "zdr_enterprise" and self.zdr:
            return "?" + urlencode({"enable_logging": "false"})
        return ""

    def create_dubbing(
        self,
        *,
        file_path: Path | None = None,
        source_url: str | None = None,
        target_lang: str,
        source_lang: str | None = None,
        num_speakers: int = 0,
        watermark: bool = False,
        start_time: int | None = None,
        end_time: int | None = None,
        highest_resolution: bool = False,
        drop_background_audio: bool = False,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Submit a dubbing job via ``POST /v1/dubbing``."""
        has_file = file_path is not None
        has_url = bool(source_url and str(source_url).strip())
        if has_file == has_url:
            raise ValueError("create_dubbing requires exactly one of file_path or source_url")
        cleaned_target = str(target_lang or "").strip()
        if not cleaned_target:
            raise ValueError("target_lang cannot be empty")
        if isinstance(num_speakers, bool) or not isinstance(num_speakers, int) or num_speakers < 0:
            raise ValueError(f"num_speakers must be a non-negative int, got {num_speakers!r}")
        if start_time is not None and (isinstance(start_time, bool) or not isinstance(start_time, int) or start_time < 0):
            raise ValueError(f"start_time must be a non-negative int, got {start_time!r}")
        if end_time is not None and (isinstance(end_time, bool) or not isinstance(end_time, int) or end_time <= 0):
            raise ValueError(f"end_time must be a positive int, got {end_time!r}")
        if start_time is not None and end_time is not None and end_time <= start_time:
            raise ValueError(f"end_time ({end_time}) must be greater than start_time ({start_time})")

        fields: list[tuple[str, str]] = [
            ("target_lang", cleaned_target),
            ("num_speakers", str(num_speakers)),
            ("watermark", "true" if watermark else "false"),
            ("highest_resolution", "true" if highest_resolution else "false"),
            ("drop_background_audio", "true" if drop_background_audio else "false"),
        ]
        if source_lang and str(source_lang).strip():
            fields.append(("source_lang", str(source_lang).strip()))
        if has_url:
            fields.append(("source_url", str(source_url).strip()))
        if start_time is not None:
            fields.append(("start_time", str(start_time)))
        if end_time is not None:
            fields.append(("end_time", str(end_time)))
        if name and str(name).strip():
            fields.append(("name", str(name).strip()))

        files: list[tuple[str, str, str, bytes]] = []
        if file_path is not None:
            src = Path(file_path)
            if not src.is_file():
                raise FileNotFoundError(f"dubbing source file not found: {src}")
            content_type = mimetypes.guess_type(src.name)[0] or "application/octet-stream"
            files.append(("file", src.name, content_type, src.read_bytes()))

        body, content_type_hdr = _build_multipart_form_data(fields, files)
        headers = {
            "xi-api-key": self.credential.secret,
            "Content-Type": content_type_hdr,
            "Accept": "application/json",
        }
        path = f"/dubbing{self._dubbing_query()}"
        try:
            with self._client.request_stream(
                "POST",
                path,
                headers=headers,
                body=body,
                max_retries=DEFAULT_MAX_RETRIES,
            ) as (_, resp):
                parsed = json.loads(resp.read().decode("utf-8"))
        except MissingPermissionError as err:
            if not err.route:
                err.route = self.route
            self._record_and_emit_missing_permission(err)
            raise
        except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
            if not err.route:
                err.route = self.route
            raise
        if not isinstance(parsed, dict) or not str(parsed.get("dubbing_id") or "").strip():
            raise HttpRequestError(
                502,
                "ElevenLabs /v1/dubbing response missing dubbing_id",
                retriable=False,
                route=self.route,
            )
        return parsed

    def dubbing_status(self, dubbing_id: str) -> dict[str, Any]:
        """Inspect a dubbing job via ``GET /v1/dubbing/{dubbing_id}``."""
        did = str(dubbing_id or "").strip()
        if not did:
            raise ValueError("dubbing_id cannot be empty")
        headers = {
            "xi-api-key": self.credential.secret,
            "Accept": "application/json",
        }
        path = f"/dubbing/{quote(did, safe='')}"
        try:
            with self._client.request_stream(
                "GET",
                path,
                headers=headers,
                max_retries=DEFAULT_MAX_RETRIES,
            ) as (_, resp):
                parsed = json.loads(resp.read().decode("utf-8"))
        except MissingPermissionError as err:
            if not err.route:
                err.route = self.route
            self._record_and_emit_missing_permission(err)
            raise
        except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
            if not err.route:
                err.route = self.route
            raise
        if not isinstance(parsed, dict):
            raise HttpRequestError(
                502,
                "ElevenLabs dubbing status response must be a JSON object",
                retriable=False,
                route=self.route,
            )
        return parsed

    def download_dubbed_audio(
        self, dubbing_id: str, language_code: str, out_path: Path
    ) -> Path:
        """Download dubbed audio via ``GET /v1/dubbing/{id}/audio/{lang}`` atomically."""
        did = str(dubbing_id or "").strip()
        lang = str(language_code or "").strip()
        if not did:
            raise ValueError("dubbing_id cannot be empty")
        if not lang:
            raise ValueError("language_code cannot be empty")
        headers = {
            "xi-api-key": self.credential.secret,
            "Accept": "application/octet-stream",
        }
        path = f"/dubbing/{quote(did, safe='')}/audio/{quote(lang, safe='')}"
        try:
            with self._client.request_stream(
                "GET",
                path,
                headers=headers,
                max_retries=DEFAULT_MAX_RETRIES,
            ) as (_, resp):
                data = resp.read()
        except MissingPermissionError as err:
            if not err.route:
                err.route = self.route
            self._record_and_emit_missing_permission(err)
            raise
        except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
            if not err.route:
                err.route = self.route
            raise

        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(data)
                handle.flush()
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return target

    def download_dubbed_transcript(
        self, dubbing_id: str, language_code: str, fmt: str = "srt"
    ) -> str:
        """Download a dubbed transcript via ``GET /v1/dubbing/{id}/transcript/{lang}``."""
        did = str(dubbing_id or "").strip()
        lang = str(language_code or "").strip()
        fmt_norm = str(fmt or "").strip().lower()
        if not did:
            raise ValueError("dubbing_id cannot be empty")
        if not lang:
            raise ValueError("language_code cannot be empty")
        if fmt_norm not in {"srt", "webvtt"}:
            raise ValueError(f"unsupported transcript format {fmt!r}; expected 'srt' or 'webvtt'")
        headers = {
            "xi-api-key": self.credential.secret,
            "Accept": "text/plain",
        }
        query = urlencode({"format_type": fmt_norm})
        path = f"/dubbing/{quote(did, safe='')}/transcript/{quote(lang, safe='')}?{query}"
        try:
            with self._client.request_stream(
                "GET",
                path,
                headers=headers,
                max_retries=DEFAULT_MAX_RETRIES,
            ) as (_, resp):
                raw = resp.read()
        except MissingPermissionError as err:
            if not err.route:
                err.route = self.route
            self._record_and_emit_missing_permission(err)
            raise
        except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
            if not err.route:
                err.route = self.route
            raise
        return raw.decode("utf-8", errors="replace")

    def delete_dubbing(self, dubbing_id: str) -> dict[str, Any]:
        """Delete a dubbing job via ``DELETE /v1/dubbing/{dubbing_id}``."""
        did = str(dubbing_id or "").strip()
        if not did:
            raise ValueError("dubbing_id cannot be empty")
        headers = {
            "xi-api-key": self.credential.secret,
            "Accept": "application/json",
        }
        path = f"/dubbing/{quote(did, safe='')}"
        try:
            with self._client.request_stream(
                "DELETE",
                path,
                headers=headers,
                max_retries=DEFAULT_MAX_RETRIES,
            ) as (_, resp):
                raw = resp.read()
        except MissingPermissionError as err:
            if not err.route:
                err.route = self.route
            self._record_and_emit_missing_permission(err)
            raise
        except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
            if not err.route:
                err.route = self.route
            raise
        if not raw or not raw.strip():
            return {"status": "deleted", "dubbing_id": did}
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {"status": "deleted", "dubbing_id": did}


def fetch_subscription(
    credential: ResolvedCredential,
    *,
    base_url: str | None = None,
    timeout: float = 15.0,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Query ``GET /v1/user/subscription`` for ElevenLabs character allowance.

    Returns ``(allowance_dict_or_none, one_time_notice_or_none)``. If ``user_read``
    was already observed missing for this key fingerprint, skips the HTTP call
    and returns ``(None, None)``.
    """
    disabled = credentials.feature_disabled_reason(
        credential.fingerprint,
        "user_read",
        path=caps_path,
        environ=environ,
    )
    if disabled is not None:
        return None, None

    resolved_url = DEFAULT_BASE_URL if base_url is None else base_url
    owned = client is None
    http_client = PersistentHttpsClient(resolved_url, timeout=timeout) if owned else client
    assert http_client is not None
    headers = {
        "xi-api-key": credential.secret,
        "Accept": "application/json",
    }
    try:
        with http_client.request_stream(
            "GET",
            "/user/subscription",
            headers=headers,
            max_retries=0,
        ) as (_, resp):
            parsed = json.loads(resp.read().decode("utf-8"))
    except MissingPermissionError as err:
        newly, notice = credentials.record_missing_permission(
            credential.fingerprint,
            err.permission,
            host=DEFAULT_AUTH_HOST,
            feature=err.feature,
            message=err.reason,
            path=caps_path,
            environ=environ,
        )
        return None, (notice if newly else None)
    finally:
        if owned:
            http_client.close()

    if not isinstance(parsed, dict):
        return None, None
    count = int(parsed.get("character_count") or 0)
    limit = int(parsed.get("character_limit") or 0)
    tier = str(parsed.get("tier") or "")
    allowance = credentials.record_key_allowance(
        credential.fingerprint,
        host=DEFAULT_AUTH_HOST,
        character_count=count,
        character_limit=limit,
        tier=tier,
        path=caps_path,
        environ=environ,
    )
    return allowance, None


def build_sound_effect_request(
    prompt: str,
    *,
    duration_seconds: float | None = None,
    output_format: str = "pcm_24000",
) -> tuple[str, dict[str, Any]]:
    """Build ``(path_with_query, json_body)`` for ``POST /v1/sound-generation``."""
    text = prompt.strip()
    if not text:
        raise ValueError("sound effect prompt cannot be empty")
    payload: dict[str, Any] = {"text": text}
    if duration_seconds is not None:
        dur = float(duration_seconds)
        if dur < SFX_MIN_SECONDS or dur > SFX_MAX_SECONDS:
            raise ValueError(
                f"--seconds must be between {SFX_MIN_SECONDS} and {SFX_MAX_SECONDS}, got {dur}"
            )
        payload["duration_seconds"] = dur
    query = urlencode({"output_format": output_format})
    return f"/sound-generation?{query}", payload


def generate_sound_effect(
    prompt: str,
    credential: ResolvedCredential,
    *,
    duration_seconds: float | None = None,
    output_format: str = "pcm_24000",
    base_url: str | None = None,
    timeout: float = 60.0,
    client: PersistentHttpsClient | None = None,
    caps_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[bytes, str | None]:
    """Generate one sound effect via ``POST /v1/sound-generation``.

    Requires the active key to declare the ``sfx`` capability and not have
    ``sound_generation`` / ``sfx`` recorded as missing. Returns
    ``(audio_bytes, notice)`` or raises on refusal/error.
    """
    declared = credentials._normalize_capabilities(credential.declared_capabilities)
    if "sfx" not in declared:
        raise PermissionError(
            'ElevenLabs key does not declare the "sfx" capability; '
            'add capabilities = ["tts", "sfx"] under [keys."api.elevenlabs.io"]'
        )
    observed_disabled = credentials.feature_disabled_reason(
        credential.fingerprint,
        "sfx",
        declared_capabilities=credential.declared_capabilities,
        require_declared=False,
        path=caps_path,
        environ=environ,
    )
    if observed_disabled is not None:
        raise MissingPermissionError(
            observed_disabled,
            permission="sound_generation",
            feature="sfx",
            route="elevenlabs:sound-generation",
            reason=observed_disabled,
            already_recorded=True,
        )

    path, payload = build_sound_effect_request(
        prompt,
        duration_seconds=duration_seconds,
        output_format=output_format,
    )
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "xi-api-key": credential.secret,
        "Content-Type": "application/json",
        "Accept": "application/octet-stream",
    }

    resolved_url = DEFAULT_BASE_URL if base_url is None else base_url
    owned = client is None
    http_client = PersistentHttpsClient(resolved_url, timeout=timeout) if owned else client
    assert http_client is not None
    try:
        with http_client.request_stream(
            "POST",
            path,
            headers=headers,
            body=body,
            max_retries=1,
        ) as (_, resp):
            data = resp.read()
    except MissingPermissionError as err:
        newly, notice = credentials.record_missing_permission(
            credential.fingerprint,
            err.permission,
            host=DEFAULT_AUTH_HOST,
            feature=err.feature,
            message=err.reason,
            path=caps_path,
            environ=environ,
        )
        err.route = "elevenlabs:sound-generation"
        err.already_recorded = not newly
        setattr(err, "notice", notice if newly else None)
        raise
    finally:
        if owned:
            http_client.close()

    return data, None
