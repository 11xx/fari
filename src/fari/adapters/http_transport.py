"""Stdlib-only persistent HTTPS transport with socket-shutdown cancellation."""

from __future__ import annotations

import http.client
import json
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from ..credentials import permission_to_feature
from ..policy import PrepayExhaustedError
from .contract import CancelToken


class RateLimitError(RuntimeError):
    """HTTP 429 that may succeed after a short backoff."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        route: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.route = route


class QuotaExhaustedError(RuntimeError):
    """HTTP 429 indicating hard quota exhaustion; do not retry."""

    def __init__(self, message: str, *, route: str | None = None) -> None:
        super().__init__(message)
        self.route = route


class HttpRequestError(RuntimeError):
    """Non-2xx HTTP response from a cloud synthesis provider."""

    def __init__(
        self,
        status: int,
        message: str,
        *,
        retriable: bool = False,
        route: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retriable = retriable
        self.route = route
        self.reason = reason or message


class MissingPermissionError(HttpRequestError):
    """HTTP 401 reporting a missing scoped API key permission."""

    def __init__(
        self,
        message: str,
        *,
        permission: str,
        feature: str | None = None,
        route: str | None = None,
        reason: str | None = None,
        already_recorded: bool = False,
    ) -> None:
        super().__init__(401, message, retriable=False, route=route, reason=reason or message)
        self.permission = permission
        self.feature = feature or permission
        self.already_recorded = already_recorded


_MISSING_PERM_PATTERNS = (
    re.compile(r"missing the permission\s+([A-Za-z0-9_.:-]+)", re.IGNORECASE),
    re.compile(r"missing the\s+\[?([A-Za-z0-9_.:-]+)\]?\s+permission", re.IGNORECASE),
    re.compile(r"requires?\s+(?:the\s+)?\[?([A-Za-z0-9_.:-]+)\]?\s+permission", re.IGNORECASE),
)


def _extract_missing_permission(detail: Any, message: str) -> str:
    if isinstance(detail, dict):
        for field in ("permission", "missing_permission"):
            val = detail.get(field)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    for pattern in _MISSING_PERM_PATTERNS:
        match = pattern.search(message)
        if match:
            return match.group(1).strip().lower()
    return "unknown"


def format_http_error(error: BaseException, route: str | None = None) -> str:
    """Format a cloud HTTP error as one line naming the route and provider reason."""
    effective_route = route or getattr(error, "route", None)
    reason = " ".join(str(error).split())
    if effective_route and effective_route not in reason:
        return f"{effective_route}: {reason}"
    return reason


@dataclass(frozen=True)
class HttpResponseHead:
    status: int
    headers: dict[str, str]


def classify_error(status: int, body_bytes: bytes, headers: dict[str, str]) -> Exception:
    """Classify HTTP errors, distinguishing 402 Prepay and 429 rate vs. quota."""
    text = body_bytes.decode("utf-8", errors="replace").strip()
    parsed: dict[str, Any] = {}
    if text.startswith("{"):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                parsed = loaded
        except json.JSONDecodeError:
            parsed = {}

    err_obj = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
    detail = parsed.get("detail")
    raw_message = ""
    if err_obj.get("message"):
        raw_message = str(err_obj.get("message"))
    elif isinstance(detail, dict) and detail.get("message"):
        raw_message = str(detail.get("message"))
    elif isinstance(detail, str) and detail.strip():
        raw_message = detail
    elif text:
        raw_message = text
    else:
        raw_message = f"HTTP {status}"
    meta = err_obj.get("metadata")
    if isinstance(meta, dict) and meta.get("raw"):
        upstream = str(meta["raw"]).strip()
        if upstream.startswith("{"):
            try:
                up_parsed = json.loads(upstream)
                if isinstance(up_parsed, dict):
                    up_err = up_parsed.get("error") if isinstance(up_parsed.get("error"), dict) else up_parsed
                    upstream = str(up_err.get("message") or upstream)
            except json.JSONDecodeError:
                pass
        if upstream and upstream not in raw_message:
            raw_message = f"{raw_message} ({upstream})"
    message = " ".join(raw_message.split())
    err_status = str(err_obj.get("status") or "").upper()
    err_code = str(err_obj.get("code") or "").upper()
    detail_status = (
        str(detail.get("status") or "").strip().lower() if isinstance(detail, dict) else ""
    )
    details = err_obj.get("details") if isinstance(err_obj.get("details"), list) else []

    if status == 401 and (
        detail_status == "missing_permissions" or err_status == "MISSING_PERMISSIONS"
    ):
        perm = _extract_missing_permission(detail, message)
        return MissingPermissionError(
            f"HTTP 401 missing_permissions ({perm}): {message}",
            permission=perm,
            feature=permission_to_feature(perm),
            reason=message,
        )

    if status in (400, 401, 402, 429) and (
        detail_status == "quota_exceeded" or err_status == "QUOTA_EXCEEDED"
    ):
        return QuotaExhaustedError(f"HTTP {status} quota exceeded: {message}")

    if status == 402:
        return PrepayExhaustedError(f"HTTP 402 payment required / prepay exhausted: {message}")

    if status == 429:
        lower = message.lower()
        detail_blob = json.dumps(details).lower()
        retry_after = _parse_retry_after(headers.get("retry-after"))
        quota_markers = (
            "quota",
            "billing",
            "daily",
            "monthly",
            "limit_exceeded",
            "insufficient_quota",
            "free_tier",
            "exhausted your",
        )
        rate_markers = (
            "rate limit",
            "rate_limit",
            "too many requests",
            "per minute",
            "rpm",
            "tpm",
            "slow down",
            "try again",
        )
        # Gemini returns status RESOURCE_EXHAUSTED for both RPM spikes and hard quota.
        has_rate_marker = any(m in lower or m in detail_blob for m in rate_markers)
        has_quota_marker = any(m in lower or m in detail_blob for m in quota_markers)
        if has_quota_marker and not has_rate_marker:
            return QuotaExhaustedError(f"HTTP 429 quota exhausted ({err_status or err_code or '429'}): {message}")
        return RateLimitError(f"HTTP 429 rate limited: {message}", retry_after=retry_after)

    retriable = status in {408, 500, 502, 503, 504}
    return HttpRequestError(status, f"HTTP {status}: {message}", retriable=retriable, reason=message)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
        return max(0.0, min(parsed, 30.0))
    except ValueError:
        return None


class PersistentHttpsClient:
    """Keep-alive HTTPS connection pool per host with CancelToken socket shutdown."""

    def __init__(self, base_url: str, *, timeout: float = 60.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError(f"invalid base_url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self.on_retry: Callable[[BaseException], None] | None = None
        self._lock = threading.Lock()
        self._idle: list[http.client.HTTPConnection] = []
        self._active: set[http.client.HTTPConnection] = set()

    def _borrow(self) -> http.client.HTTPConnection:
        with self._lock:
            if self._idle:
                conn = self._idle.pop()
            elif self.scheme == "https":
                ctx = ssl.create_default_context()
                conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout, context=ctx
                )
            else:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._active.add(conn)
            return conn

    def _release(self, conn: http.client.HTTPConnection, *, reusable: bool) -> None:
        with self._lock:
            self._active.discard(conn)
            if reusable and len(self._idle) < 2:
                self._idle.append(conn)
                return
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            conns = list(self._idle) + list(self._active)
            self._idle.clear()
            self._active.clear()
        for conn in conns:
            self._shutdown_conn(conn)

    @staticmethod
    def _shutdown_conn(conn: http.client.HTTPConnection) -> None:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        try:
            conn.close()
        except Exception:
            pass

    @contextmanager
    def request_stream(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: bytes | None = None,
        cancel: CancelToken | None = None,
        max_retries: int = 1,
        on_retry: Callable[[BaseException], None] | None = None,
    ) -> Iterator[tuple[HttpResponseHead, http.client.HTTPResponse]]:
        full_path = f"{self.base_path}{path}" if path.startswith("/") else f"{self.base_path}/{path}"
        retry_hook = on_retry if on_retry is not None else self.on_retry
        attempt = 0
        conn: http.client.HTTPConnection | None = None
        response: http.client.HTTPResponse | None = None
        resp_headers: dict[str, str] = {}
        closer = None

        while True:
            if cancel is not None and cancel.is_cancelled:
                raise InterruptedError("cancelled before HTTP request")
            attempt += 1
            conn = self._borrow()
            closer = lambda c=conn: self._shutdown_conn(c)
            if cancel is not None:
                cancel.register_closer(closer)
                if cancel.is_cancelled:
                    cancel.unregister_closer(closer)
                    self._release(conn, reusable=False)
                    raise InterruptedError("cancelled before HTTP request")
            try:
                conn.request(method, full_path, body=body, headers=headers)
                response = conn.getresponse()
                resp_headers = {k.lower(): v for k, v in response.getheaders()}
                if response.status >= 400:
                    err_body = response.read()
                    err = classify_error(response.status, err_body, resp_headers)
                    if cancel is not None:
                        cancel.unregister_closer(closer)
                    self._release(conn, reusable=False)
                    conn = None
                    if isinstance(err, (PrepayExhaustedError, QuotaExhaustedError)):
                        raise err
                    if attempt <= max_retries and (
                        isinstance(err, RateLimitError)
                        or (isinstance(err, HttpRequestError) and err.retriable)
                    ):
                        if retry_hook is not None:
                            try:
                                retry_hook(err)
                            except Exception:
                                pass
                        delay = (
                            err.retry_after
                            if isinstance(err, RateLimitError) and err.retry_after
                            else 0.5 * attempt
                        )
                        _sleep_cancellable(delay, cancel)
                        continue
                    raise err
                break
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                ConnectionResetError,
                BrokenPipeError,
            ) as err:
                if cancel is not None and closer is not None:
                    cancel.unregister_closer(closer)
                if conn is not None:
                    self._release(conn, reusable=False)
                    conn = None
                if cancel is not None and cancel.is_cancelled:
                    raise InterruptedError("HTTP request cancelled") from None
                if attempt <= max_retries:
                    if retry_hook is not None:
                        try:
                            retry_hook(err)
                        except Exception:
                            pass
                    continue
                raise
            except OSError:
                if cancel is not None and closer is not None:
                    cancel.unregister_closer(closer)
                if conn is not None:
                    self._release(conn, reusable=False)
                    conn = None
                if cancel is not None and cancel.is_cancelled:
                    raise InterruptedError("HTTP request cancelled") from None
                raise

        assert conn is not None and response is not None
        reusable = False
        try:
            yield HttpResponseHead(status=response.status, headers=resp_headers), response
            reusable = (
                resp_headers.get("connection", "").lower() != "close"
                and (cancel is None or not cancel.is_cancelled)
            )
        except OSError:
            if cancel is not None and cancel.is_cancelled:
                raise InterruptedError("HTTP stream cancelled") from None
            raise
        finally:
            if cancel is not None and closer is not None:
                cancel.unregister_closer(closer)
            self._release(conn, reusable=reusable)


def _sleep_cancellable(seconds: float, cancel: CancelToken | None) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if cancel is not None and cancel.is_cancelled:
            raise InterruptedError("cancelled during retry backoff")
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def fetch_json(
    base_url: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> Any:
    client = PersistentHttpsClient(base_url, timeout=timeout)
    req_headers = {"Accept": "application/json", **(headers or {})}
    try:
        with client.request_stream("GET", path, headers=req_headers, max_retries=0) as (_, resp):
            return json.loads(resp.read().decode("utf-8"))
    finally:
        client.close()
