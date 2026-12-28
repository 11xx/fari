"""OpenAI-compatible & OpenRouter /audio/speech streaming PCM adapter."""

from __future__ import annotations

import http.client
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .. import dialects, direction
from ..catalog import RouteSpec
from ..credentials import ResolvedCredential
from ..policy import PolicyError
from ..protocol import SAMPLE_WIDTH
from . import http_transport
from .contract import CancelToken, SynthesisRequest
from .http_transport import (
    DEFAULT_MAX_RETRIES,
    HttpRequestError,
    PersistentHttpsClient,
    QuotaExhaustedError,
    RateLimitError,
    _notify_retry,
    fetch_json,
    is_transient_transport_error,
    retry_backoff_seconds,
)

_ZDR_CACHE: dict[str, tuple[float, set[str]]] = {}
_ZDR_CACHE_TTL = 300.0


def _is_openrouter_free_model(model: str) -> bool:
    norm = model.strip().lower()
    return norm == "openrouter/free" or norm.endswith(":free")


def fetch_openrouter_zdr_models(
    base_url: str = "https://openrouter.ai/api/v1",
    *,
    fetcher: Callable[[str, str, dict[str, str] | None], Any] | None = None,
    api_key: str | None = None,
) -> set[str]:
    """Return model slugs currently listed on OpenRouter's live ZDR endpoints."""
    now = time.monotonic()
    if fetcher is None:
        cached = _ZDR_CACHE.get(base_url)
        if cached is not None and now - cached[0] < _ZDR_CACHE_TTL:
            return cached[1]
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    if fetcher is not None:
        payload = fetcher(base_url, "/endpoints/zdr", headers)
    else:
        payload = fetch_json(base_url, "/endpoints/zdr", headers=headers)
    models: set[str] = set()
    for item in payload.get("data", []) if isinstance(payload, dict) else []:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("model_id") or item.get("id") or "").strip()
        if model_id:
            models.add(model_id)
    if fetcher is None:
        _ZDR_CACHE[base_url] = (now, models)
    return models


def list_openrouter_speech_models(
    base_url: str = "https://openrouter.ai/api/v1",
    *,
    api_key: str | None = None,
    fetcher: Callable[[str, str, dict[str, str] | None], Any] | None = None,
) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    if fetcher is not None:
        payload = fetcher(base_url, "/audio/speech/models", headers)
    else:
        payload = fetch_json(base_url, "/audio/speech/models", headers=headers)
    data = payload.get("data", []) if isinstance(payload, dict) else []
    return [item for item in data if isinstance(item, dict)]


class OpenAISpeechAdapter:
    """Streaming 24 kHz PCM adapter for OpenRouter and OpenAI-compatible speech APIs."""

    def __init__(
        self,
        spec: RouteSpec,
        credential: ResolvedCredential,
        *,
        zdr: bool = True,
        allow_training: bool = False,
        voice: str = "",
        style: str = "",
        timeout: float = 60.0,
        client: PersistentHttpsClient | None = None,
        zdr_fetcher: Callable[[str, str, dict[str, str] | None], Any] | None = None,
    ) -> None:
        self.spec = spec
        self.credential = credential
        self.route = spec.route
        self.sample_rate = spec.sample_rate
        self.source = f"cloud:{spec.provider}"
        self.use_daemon = False
        self.zdr = zdr
        self.allow_training = allow_training
        self.voice = voice or spec.default_voice or "alloy"
        self.style = style
        self._client = client or PersistentHttpsClient(spec.base_url, timeout=timeout)
        self._zdr_fetcher = zdr_fetcher
        self._zdr_verified = False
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

    def preconnect(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> bool:
        return self._client.preconnect(cancel=cancel, timeout=timeout)

    def identity(self) -> dict[str, Any]:
        model_str = f"{self.spec.model}@{self.spec.model_revision}" if self.spec.model_revision else self.spec.model
        return {
            "engine": self.spec.adapter,
            "provider": self.spec.provider,
            "model": model_str,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
        }

    def _effective_openrouter_zdr(self) -> bool:
        if self.spec.provider != "openrouter":
            return self.zdr
        if self.zdr:
            return True
        return not self.allow_training and not _is_openrouter_free_model(self.spec.model)

    def privacy_claims(self) -> dict[str, Any]:
        base = self.spec.privacy_for_tier(self.credential.declared_tier).as_dict()
        if self.spec.provider == "openrouter" and not self._effective_openrouter_zdr():
            # Without provider.zdr=true, OpenRouter may route to non-ZDR endpoints.
            base["retention"] = "limited"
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
        return {
            "output": self.spec.output,
            "style": self.style,
        }

    def ping(self) -> bool:
        return True

    def verify_live_zdr(self) -> None:
        if not self.zdr or self.spec.provider != "openrouter" or self._zdr_verified:
            return
        zdr_models = fetch_openrouter_zdr_models(
            self.spec.base_url,
            fetcher=self._zdr_fetcher,
            api_key=self.credential.secret,
        )
        if self.spec.model not in zdr_models:
            raise PolicyError(
                f"OpenRouter model {self.spec.model!r} is not currently listed on OpenRouter's "
                "live /endpoints/zdr list; refusing ZDR request"
            )
        self._zdr_verified = True

    def build_payload(self, request: SynthesisRequest) -> dict[str, Any]:
        dialect = dialects.dialect_for_route(self.route, self.spec)
        non_empty = [seg for seg in request.segments if seg.text]
        rendered_input = "\n\n".join(
            dialects.render_segment_text(seg, dialect) for seg in non_empty
        )
        payload: dict[str, Any] = {
            "model": self.spec.model,
            "input": rendered_input,
            "voice": request.voice or self.voice,
            "response_format": "pcm",
        }
        if "style" in self.spec.capabilities and dialect.delivery_channel == "instructions":
            base_style = (request.style or self.style).strip()
            pieces: list[str] = [base_style] if base_style else []
            pieces.extend(seg.style.strip() for seg in non_empty if seg.style.strip())
            if dialect.id == "gemini" and request.lexicon:
                lex_guide = dialects.lexicon_guide_for_text(request.text, request.lexicon)
                if lex_guide:
                    pieces.append(lex_guide)
            instructions = direction.join(pieces)
            if instructions:
                payload["instructions"] = instructions
        if self.spec.provider == "openrouter":
            if self._effective_openrouter_zdr():
                payload["provider"] = {"zdr": True, "data_collection": "deny"}
            elif not self.allow_training:
                payload["provider"] = {"data_collection": "deny"}
        return payload

    @contextmanager
    def frames(
        self,
        request: SynthesisRequest,
        cancel: CancelToken | None = None,
    ) -> Iterator[Iterator[bytes]]:
        if not request.text.strip():
            yield iter(())
            return
        self.verify_live_zdr()
        payload = self.build_payload(request)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.credential.secret}",
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }
        if self.spec.provider == "openrouter":
            headers["X-Title"] = "fari"

        self.last_usage = {}
        self.last_cost_usd = None

        def _stream() -> Iterator[bytes]:
            retry_attempt = 0
            self._client.on_retry = self.on_retry
            while True:
                in_body = False
                emitted_audio = False
                total_bytes = 0
                carry = b""
                stream_cost: float | None = None
                try:
                    with self._client.request_stream(
                        "POST",
                        "/audio/speech",
                        headers=headers,
                        body=body,
                        cancel=cancel,
                        max_retries=max(0, DEFAULT_MAX_RETRIES - retry_attempt),
                    ) as (head, resp):
                        in_body = True
                        cost_hdr = head.headers.get("x-openrouter-cost") or head.headers.get("x-usage-cost")
                        if cost_hdr:
                            try:
                                stream_cost = float(cost_hdr)
                            except ValueError:
                                pass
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
            elif stream_cost is not None:
                self.last_cost_usd = stream_cost
            else:
                self.last_cost_usd = self.spec.actual_usd(
                    chars=len(request.text),
                    audio_seconds=audio_seconds,
                )

        yield _stream()
