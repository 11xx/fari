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


DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 0.4

_NON_TRANSIENT_OS_ERRORS = (
    FileNotFoundError,
    PermissionError,
    IsADirectoryError,
    NotADirectoryError,
)


def is_transient_transport_error(error: BaseException) -> bool:
    """Return True for transient network, TLS, timeout, or HTTP framing errors."""
    if isinstance(error, (KeyboardInterrupt, InterruptedError, ssl.SSLCertVerificationError)):
        return False
    if isinstance(
        error,
        (
            http.client.HTTPException,
            ConnectionError,
            TimeoutError,
            ssl.SSLError,
            socket.gaierror,
            socket.herror,
        ),
    ):
        return True
    if isinstance(error, OSError) and not isinstance(error, _NON_TRANSIENT_OS_ERRORS):
        return True
    return False


def retry_backoff_seconds(attempt: int) -> float:
    """Return bounded linear backoff delay in seconds for a 1-based retry attempt."""
    return DEFAULT_RETRY_BACKOFF_SECONDS * max(1, int(attempt))


def raise_if_truncated_response(resp: Any, partial: bytes = b"") -> None:
    """Raise IncompleteRead when a Content-Length response ended before all bytes arrived."""
    remaining = getattr(resp, "length", None)
    if isinstance(remaining, int) and remaining > 0:
        raise http.client.IncompleteRead(partial, expected=remaining)


def _notify_retry(hook: Callable[[BaseException], None] | None, err: BaseException) -> None:
    if hook is None:
        return
    try:
        hook(err)
    except Exception:
        pass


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


class _OriginPool:
    """Thread-safe keep-alive connection pool for one (scheme, host, port)."""

    def __init__(
        self,
        scheme: str,
        host: str,
        port: int,
        *,
        timeout: float = 60.0,
        max_idle: int = 8,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.scheme = scheme
        self.host = host
        self.port = port
        self.timeout = timeout
        self._max_idle = max(1, int(max_idle))
        self._ssl_context = ssl_context
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._idle: list[http.client.HTTPConnection] = []
        self._active: set[http.client.HTTPConnection] = set()
        self._closed = False
        self._preconnecting = False
        self._preconnect_claimed = False
        self._preconnect_conn: http.client.HTTPConnection | None = None

    @property
    def origin(self) -> tuple[str, str, int]:
        return (self.scheme, self.host, self.port)

    @property
    def is_closed(self) -> bool:
        with self._cond:
            return self._closed

    def _new_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            ctx = (
                self._ssl_context
                if self._ssl_context is not None
                else ssl.create_default_context()
            )
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout, context=ctx
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    @staticmethod
    def _apply_timeout(conn: http.client.HTTPConnection, timeout: float) -> None:
        conn.timeout = timeout
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.settimeout(timeout)
            except OSError:
                pass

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

    def preconnect(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> bool:
        """Open at most one connection ahead of the first request.

        Returns True if an idle/active/in-flight connection already exists or the
        new handshake succeeds; returns False silently on failure or cancellation.
        """
        effective_timeout = self.timeout if timeout is None else timeout
        with self._cond:
            if self._closed or (cancel is not None and cancel.is_cancelled):
                return False
            if self._idle or self._active or self._preconnecting:
                return True
            self._preconnecting = True
            self._preconnect_claimed = False
            conn = self._new_connection(effective_timeout)
            self._preconnect_conn = conn

        def _cancel_preconnect() -> None:
            self._shutdown_conn(conn)
            with self._cond:
                self._cond.notify_all()

        registered = False
        if cancel is not None:
            cancel.register_closer(_cancel_preconnect)
            registered = True
            if cancel.is_cancelled:
                cancel.unregister_closer(_cancel_preconnect)
                self._shutdown_conn(conn)
                with self._cond:
                    self._preconnecting = False
                    self._preconnect_claimed = False
                    self._preconnect_conn = None
                    self._cond.notify_all()
                return False

        connected = False
        try:
            conn.connect()
            connected = True
        except Exception:
            self._shutdown_conn(conn)
            return False
        except BaseException:
            self._shutdown_conn(conn)
            raise
        finally:
            if registered and cancel is not None:
                cancel.unregister_closer(_cancel_preconnect)
            discard = False
            with self._cond:
                self._preconnecting = False
                self._preconnect_claimed = False
                self._preconnect_conn = None
                if connected:
                    if (
                        self._closed
                        or (cancel is not None and cancel.is_cancelled)
                        or len(self._idle) >= self._max_idle
                    ):
                        discard = True
                    else:
                        self._idle.append(conn)
                self._cond.notify_all()
            if discard:
                self._shutdown_conn(conn)
        return not discard

    def borrow(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> tuple[http.client.HTTPConnection, bool]:
        effective_timeout = self.timeout if timeout is None else timeout
        wait_for_preconnect = False
        with self._cond:
            if self._idle:
                conn = self._idle.pop()
                self._apply_timeout(conn, effective_timeout)
                self._active.add(conn)
                return conn, True
            if self._preconnecting and not self._preconnect_claimed and not self._closed:
                self._preconnect_claimed = True
                wait_for_preconnect = True
            else:
                conn = self._new_connection(effective_timeout)
                self._active.add(conn)
                return conn, False

        assert wait_for_preconnect

        def _wake() -> None:
            with self._cond:
                self._cond.notify_all()

        registered = False
        if cancel is not None:
            cancel.register_closer(_wake)
            registered = True
        try:
            with self._cond:
                while (
                    self._preconnecting
                    and not self._closed
                    and (cancel is None or not cancel.is_cancelled)
                ):
                    self._cond.wait()
                if cancel is not None and cancel.is_cancelled:
                    if self._preconnecting:
                        self._preconnect_claimed = False
                    raise InterruptedError("cancelled before HTTP request")
                if self._idle:
                    conn = self._idle.pop()
                    self._apply_timeout(conn, effective_timeout)
                    self._active.add(conn)
                    return conn, True
                conn = self._new_connection(effective_timeout)
                self._active.add(conn)
                return conn, False
        finally:
            if registered and cancel is not None:
                cancel.unregister_closer(_wake)

    def release(self, conn: http.client.HTTPConnection, *, reusable: bool) -> None:
        with self._cond:
            self._active.discard(conn)
            if reusable and not self._closed and len(self._idle) < self._max_idle:
                self._idle.append(conn)
                return
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        with self._cond:
            self._closed = True
            conns = list(self._idle) + list(self._active)
            if self._preconnect_conn is not None:
                conns.append(self._preconnect_conn)
            self._idle.clear()
            self._active.clear()
            self._cond.notify_all()
        for conn in conns:
            self._shutdown_conn(conn)


class PersistentHttpsClient:
    """Keep-alive HTTPS connection pool per host with CancelToken socket shutdown."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        max_idle: int = 8,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError(f"invalid base_url: {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout
        self.on_retry: Callable[[BaseException], None] | None = None
        self._pool = _OriginPool(
            self.scheme,
            self.host,
            self.port,
            timeout=timeout,
            max_idle=max_idle,
            ssl_context=ssl_context,
        )
        self._owns_pool = True

    @property
    def origin(self) -> tuple[str, str, int]:
        return self._pool.origin

    @property
    def is_closed(self) -> bool:
        return self._pool.is_closed

    def share_pool_from(self, other: PersistentHttpsClient) -> bool:
        """Share another client's connection pool when both target the same origin."""
        if self.origin != other.origin:
            return False
        if self._pool is other._pool:
            return True
        old_pool = self._pool
        old_owned = self._owns_pool
        self._pool = other._pool
        self._owns_pool = False
        if old_owned:
            old_pool.close()
        return True

    def preconnect(
        self,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> bool:
        return self._pool.preconnect(cancel=cancel, timeout=timeout)

    def close(self) -> None:
        if self._owns_pool:
            self._pool.close()

    @staticmethod
    def _shutdown_conn(conn: http.client.HTTPConnection) -> None:
        _OriginPool._shutdown_conn(conn)

    @contextmanager
    def request_stream(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str],
        body: bytes | None = None,
        cancel: CancelToken | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        on_retry: Callable[[BaseException], None] | None = None,
        timeout: float | None = None,
        raise_for_status: bool = True,
    ) -> Iterator[tuple[HttpResponseHead, http.client.HTTPResponse]]:
        full_path = f"{self.base_path}{path}" if path.startswith("/") else f"{self.base_path}/{path}"
        retry_hook = on_retry if on_retry is not None else self.on_retry
        attempt = 0
        stale_retries = 0
        conn: http.client.HTTPConnection | None = None
        response: http.client.HTTPResponse | None = None
        resp_headers: dict[str, str] = {}
        closer = None

        while True:
            if cancel is not None and cancel.is_cancelled:
                raise InterruptedError("cancelled before HTTP request")
            attempt += 1
            conn, was_idle = self._pool.borrow(cancel=cancel, timeout=timeout)
            closer = lambda c=conn: self._shutdown_conn(c)
            if cancel is not None:
                cancel.register_closer(closer)
                if cancel.is_cancelled:
                    cancel.unregister_closer(closer)
                    self._pool.release(conn, reusable=False)
                    raise InterruptedError("cancelled before HTTP request")
            try:
                conn.request(method, full_path, body=body, headers=headers)
                response = conn.getresponse()
                resp_headers = {k.lower(): v for k, v in response.getheaders()}
                if raise_for_status and response.status >= 400:
                    try:
                        err_body = response.read()
                    except http.client.IncompleteRead as read_err:
                        if cancel is not None and cancel.is_cancelled:
                            cancel.unregister_closer(closer)
                            self._pool.release(conn, reusable=False)
                            raise InterruptedError("HTTP request cancelled") from None
                        err_body = read_err.partial
                    except OSError:
                        if cancel is not None and cancel.is_cancelled:
                            cancel.unregister_closer(closer)
                            self._pool.release(conn, reusable=False)
                            raise InterruptedError("HTTP request cancelled") from None
                        err_body = b""
                    err = classify_error(response.status, err_body, resp_headers)
                    if cancel is not None:
                        cancel.unregister_closer(closer)
                    self._pool.release(conn, reusable=False)
                    conn = None
                    if isinstance(err, (PrepayExhaustedError, QuotaExhaustedError)):
                        raise err
                    if attempt <= max_retries and (
                        isinstance(err, RateLimitError)
                        or (isinstance(err, HttpRequestError) and err.retriable)
                    ):
                        _notify_retry(retry_hook, err)
                        delay = (
                            err.retry_after
                            if isinstance(err, RateLimitError) and err.retry_after
                            else retry_backoff_seconds(attempt)
                        )
                        _sleep_cancellable(delay, cancel)
                        continue
                    raise err
                break
            except InterruptedError:
                if cancel is not None and closer is not None:
                    cancel.unregister_closer(closer)
                if conn is not None:
                    self._pool.release(conn, reusable=False)
                    conn = None
                raise
            except (http.client.HTTPException, OSError) as err:
                if cancel is not None and closer is not None:
                    cancel.unregister_closer(closer)
                if conn is not None:
                    self._pool.release(conn, reusable=False)
                    conn = None
                if cancel is not None and cancel.is_cancelled:
                    raise InterruptedError("HTTP request cancelled") from None
                if (
                    was_idle
                    and stale_retries == 0
                    and isinstance(
                        err,
                        (
                            http.client.RemoteDisconnected,
                            http.client.BadStatusLine,
                            ConnectionResetError,
                            BrokenPipeError,
                        ),
                    )
                ):
                    stale_retries += 1
                    attempt -= 1
                    continue
                if attempt <= max_retries and is_transient_transport_error(err):
                    _notify_retry(retry_hook, err)
                    _sleep_cancellable(retry_backoff_seconds(attempt), cancel)
                    continue
                raise

        assert conn is not None and response is not None
        reusable = False
        try:
            yield HttpResponseHead(status=response.status, headers=resp_headers), response
            is_closed_fn = getattr(response, "isclosed", None)
            drained = bool(is_closed_fn()) if callable(is_closed_fn) else True
            reusable = (
                response.status < 400
                and drained
                and not getattr(response, "will_close", False)
                and resp_headers.get("connection", "").lower() != "close"
                and (cancel is None or not cancel.is_cancelled)
            )
        except OSError:
            if cancel is not None and cancel.is_cancelled:
                raise InterruptedError("HTTP stream cancelled") from None
            raise
        finally:
            if cancel is not None and closer is not None:
                cancel.unregister_closer(closer)
            self._pool.release(conn, reusable=reusable)


class PersistentHttpPool:
    """Thread-safe pool of PersistentHttpsClient instances keyed by origin."""

    def __init__(
        self,
        *,
        timeout: float = 60.0,
        max_idle_per_host: int = 8,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self._timeout = timeout
        self._max_idle_per_host = max(1, int(max_idle_per_host))
        self._ssl_context = ssl_context
        self._lock = threading.Lock()
        self._clients: dict[tuple[str, str, int], PersistentHttpsClient] = {}

    @staticmethod
    def origin_for(url: str) -> tuple[str, str, int]:
        parsed = urlparse(url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError(f"invalid url: {url!r}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return (parsed.scheme, parsed.hostname, port)

    def client_for(self, url: str) -> PersistentHttpsClient:
        scheme, host, port = self.origin_for(url)
        key = (scheme, host, port)
        with self._lock:
            client = self._clients.get(key)
            if client is None or client.is_closed:
                base_url = f"{scheme}://{host}:{port}"
                client = PersistentHttpsClient(
                    base_url,
                    timeout=self._timeout,
                    max_idle=self._max_idle_per_host,
                    ssl_context=self._ssl_context,
                )
                self._clients[key] = client
            return client

    def preconnect(
        self,
        url: str,
        *,
        cancel: CancelToken | None = None,
        timeout: float | None = None,
    ) -> bool:
        try:
            client = self.client_for(url)
        except ValueError:
            return False
        return client.preconnect(cancel=cancel, timeout=timeout)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            client.close()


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
