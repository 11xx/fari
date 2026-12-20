"""Direct Gemini Developer API TTS adapter (v1beta generateContent)."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .. import casting
from ..catalog import RouteSpec
from ..credentials import ResolvedCredential
from ..protocol import SAMPLE_WIDTH
from .contract import CancelToken, SynthesisRequest
from .http_transport import HttpRequestError, PersistentHttpsClient, QuotaExhaustedError, RateLimitError


class GeminiTTSAdapter:
    """Stdlib-only direct Gemini 3.8 Flash / Flash-Lite TTS adapter."""

    def __init__(
        self,
        spec: RouteSpec,
        credential: ResolvedCredential,
        *,
        voice: str = "",
        style: str = "",
        cast: dict[str, dict[str, Any]] | None = None,
        timeout: float = 60.0,
        client: PersistentHttpsClient | None = None,
    ) -> None:
        self.spec = spec
        self.credential = credential
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.source = "cloud:gemini"
        self.use_daemon = False
        self.voice = voice or spec.default_voice or "Kore"
        self.style = style
        self.cast = cast or {}
        self._client = client or PersistentHttpsClient(spec.base_url, timeout=timeout)
        self.on_retry: Callable[[BaseException], None] | None = None
        self._tls = threading.local()
        self._last_usage: dict[str, Any] = {}
        self._last_cost_usd: float | None = None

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

    def close(self) -> None:
        self._client.close()

    def identity(self) -> dict[str, Any]:
        model_str = f"{self.spec.model}@{self.spec.model_revision}" if self.spec.model_revision else self.spec.model
        return {
            "engine": self.spec.adapter,
            "provider": self.spec.provider,
            "model": model_str,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def privacy_claims(self) -> dict[str, Any]:
        return self.spec.privacy_for_tier(self.credential.declared_tier).as_dict()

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
        return {
            "provider": self.spec.provider,
            "output": self.spec.output,
            "style": self.style,
        }

    def ping(self) -> bool:
        return True

    def build_payload(self, request: SynthesisRequest) -> dict[str, Any]:
        """Build a Gemini 3.8 TTS request.

        Gemini 3.8 reads every ``text`` part as a verbatim transcript, so
        speaker names, style and cues travel only in ``speechMetadata``.
        Two distinct speakers on a route declaring ``multi_speaker_2`` yield
        one part per segment tagged with its speaker; anything else is one
        single-voice part.
        """
        speakers: list[str] = []
        for seg in request.segments:
            if seg.speaker and seg.speaker not in speakers:
                speakers.append(seg.speaker)

        base_style = (request.style or self.style).strip()
        if len(speakers) == 2 and "multi_speaker_2" in self.spec.capabilities:
            parts: list[dict[str, Any]] = []
            for seg in request.segments:
                if not seg.text:
                    continue
                metadata: dict[str, str] = {"speaker": seg.speaker}
                style = _compose_style(base_style, [seg.style])
                if style:
                    metadata["style"] = style
                parts.append({"text": seg.text, "speechMetadata": metadata})
            speaker_configs = []
            for sp in speakers:
                sp_voice = casting.cast_pin_for(self.cast, sp, "gemini") or request.voice or self.voice
                speaker_configs.append({"speaker": sp, "voiceConfig": {"voice": sp_voice}})
            speech_config: dict[str, Any] = {
                "multiSpeakerVoiceConfig": {"speakerVoiceConfigs": speaker_configs}
            }
        else:
            part: dict[str, Any] = {"text": request.text}
            style = _compose_style(base_style, [seg.style for seg in request.segments])
            if style:
                part["speechMetadata"] = {"style": style}
            parts = [part]
            speech_config = {"voiceConfig": {"voice": request.voice or self.voice}}

        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": speech_config,
            },
        }

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        if not request.text.strip():
            yield iter(())
            return

        payload = self.build_payload(request)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "x-goog-api-key": self.credential.secret,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        path = f"/models/{self.spec.model}:generateContent"
        self.last_usage = {}
        self.last_cost_usd = None

        def _stream() -> Iterator[bytes]:
            self._client.on_retry = self.on_retry
            try:
                with self._client.request_stream(
                    "POST",
                    path,
                    headers=headers,
                    body=body,
                    cancel=cancel,
                    max_retries=1,
                ) as (_, resp):
                    raw = resp.read()
            except (HttpRequestError, RateLimitError, QuotaExhaustedError) as err:
                if not err.route:
                    err.route = self.route
                raise

            parsed = json.loads(raw.decode("utf-8"))
            usage_meta = parsed.get("usageMetadata", {}) if isinstance(parsed, dict) else {}
            in_tokens = int(usage_meta.get("promptTokenCount") or 0)
            out_tokens = int(usage_meta.get("candidatesTokenCount") or 0)

            total_bytes = 0
            candidates = parsed.get("candidates", []) if isinstance(parsed, dict) else []
            for candidate in candidates:
                content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
                for part in content.get("parts", []):
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData") or part.get("inline_data")
                    if not isinstance(inline, dict):
                        continue
                    encoded = inline.get("data")
                    if not isinstance(encoded, str) or not encoded:
                        continue
                    pcm = inline_pcm(base64.b64decode(encoded), str(inline.get("mimeType") or ""))
                    rem = len(pcm) % SAMPLE_WIDTH
                    if rem:
                        pcm = pcm[:-rem]
                    if pcm:
                        total_bytes += len(pcm)
                        for offset in range(0, len(pcm), 4096):
                            if cancel is not None and cancel.is_cancelled:
                                break
                            yield pcm[offset : offset + 4096]

            audio_seconds = total_bytes / (self.sample_rate * SAMPLE_WIDTH)
            self.last_usage = {
                "chars": len(request.text),
                "audio_seconds": round(audio_seconds, 3),
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            }
            if self.credential.declared_tier == "free":
                self.last_cost_usd = 0.0
            else:
                self.last_cost_usd = self.spec.actual_usd(
                    chars=len(request.text),
                    audio_seconds=audio_seconds,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                )

        yield _stream()


def _compose_style(base: str, styles: Any) -> str:
    """Join a route style and segment delivery directions into one style string."""
    pieces = [base] if base else []
    pieces.extend(dict.fromkeys(str(item).strip() for item in styles if str(item).strip()))
    return "; ".join(dict.fromkeys(pieces))


def inline_pcm(data: bytes, mime_type: str = "") -> bytes:
    """Return raw 16-bit PCM from a Gemini ``inlineData`` payload.

    Unary Gemini 3.8 responses carry a complete WAV file (``audio/wav``);
    raw ``audio/L16`` payloads pass through unchanged. A WAV payload must be
    16-bit mono, and only its ``data`` chunk is returned so no header bytes
    reach playback.
    """
    if not (mime_type.lower().startswith(("audio/wav", "audio/x-wav", "audio/wave")) or data[:4] == b"RIFF"):
        return data
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Gemini returned a malformed WAV payload")
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        size = int.from_bytes(data[offset + 4 : offset + 8], "little")
        body_start = offset + 8
        if chunk_id == b"fmt ":
            fmt = data[body_start : body_start + size]
            channels = int.from_bytes(fmt[2:4], "little")
            bits = int.from_bytes(fmt[14:16], "little")
            if channels != 1 or bits != SAMPLE_WIDTH * 8:
                raise ValueError(f"Gemini WAV is {channels}ch {bits}-bit; expected mono 16-bit")
        elif chunk_id == b"data":
            return data[body_start : min(body_start + size, len(data))]
        offset = body_start + size + (size & 1)
    raise ValueError("Gemini WAV payload has no data chunk")
