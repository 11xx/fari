"""Direct Gemini Developer API TTS adapter (v1beta generateContent)."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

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
        self.last_usage: dict[str, Any] = {}
        self.last_cost_usd: float | None = None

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
        speakers: list[str] = []
        for seg in request.segments:
            if seg.speaker and seg.speaker not in speakers:
                speakers.append(seg.speaker)

        style_text = request.style or self.style
        cue_tokens = [cue for seg in request.segments for cue in seg.cues if cue]
        if len(speakers) == 2 and "multi_speaker_2" in self.spec.capabilities:
            lines = [f"{seg.speaker}: {seg.text}" for seg in request.segments if seg.text]
            prompt = "\n".join(lines)
            speaker_configs = []
            for sp in speakers:
                sp_voice = str(self.cast.get(sp, {}).get("voice") or request.voice or self.voice)
                speaker_configs.append(
                    {
                        "speaker": sp,
                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": sp_voice}},
                    }
                )
            speech_config: dict[str, Any] = {
                "multiSpeakerVoiceConfig": {"speakerVoiceConfigs": speaker_configs}
            }
        else:
            prompt = request.text
            speech_config = {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": request.voice or self.voice}
                }
            }

        directions: list[str] = []
        if style_text:
            directions.append(style_text.strip())
        if cue_tokens:
            directions.append("Cues: " + ", ".join(dict.fromkeys(cue_tokens)))
        if directions:
            prompt = f"[Delivery: {'; '.join(directions)}]\n{prompt}"

        return {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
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
                    pcm = base64.b64decode(encoded)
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
