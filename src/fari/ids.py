"""TypeIDs encoding UUIDv7 identifiers for fari library entities.

Each identifier follows the TypeID specification: ``<prefix>_<26 base32 chars>``
with lowercase Crockford base32 encoding a 128-bit UUIDv7. The first character
of the suffix is bounded to ``0``-``7`` so 26 5-bit digits encode 128 bits
without overflow.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

PREFIXES: frozenset[str] = frozenset({"capture", "line", "project", "reading", "script", "take"})

ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
_DECODE_MAP: dict[str, int] = {ch: idx for idx, ch in enumerate(ALPHABET)}
_PREFIX_RE = re.compile(r"^[a-z](?:[a-z_]{0,61}[a-z])?$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_TS_MS = (1 << 48) - 1

_MONOTONIC_LOCK = threading.Lock()
_LAST_MS = -1
_LAST_SEQ = 0


def _timestamp_ms(at: datetime) -> int:
    moment = at.replace(tzinfo=UTC) if at.tzinfo is None else at.astimezone(UTC)
    delta = moment - _EPOCH
    ms = (delta.days * 86_400 + delta.seconds) * 1000 + delta.microseconds // 1000
    if ms < 0 or ms > _MAX_TS_MS:
        raise ValueError(f"timestamp out of UUIDv7 48-bit millisecond range: {at!r}")
    return ms


def _uuid7_int(*, at: datetime | None = None) -> int:
    global _LAST_MS, _LAST_SEQ
    if at is not None:
        ts_ms = _timestamp_ms(at)
        rand_a = secrets.randbits(12)
    else:
        now_ms = time.time_ns() // 1_000_000
        with _MONOTONIC_LOCK:
            if now_ms > _LAST_MS:
                _LAST_MS = now_ms
                _LAST_SEQ = secrets.randbits(10)
            else:
                _LAST_SEQ += 1
                if _LAST_SEQ > 0xFFF:
                    _LAST_MS += 1
                    _LAST_SEQ = secrets.randbits(10)
            ts_ms = _LAST_MS
            rand_a = _LAST_SEQ
    rand_b = secrets.randbits(62)
    return (ts_ms << 80) | (0x7 << 76) | (rand_a << 64) | (0x2 << 62) | rand_b


def encode_uuid(value: uuid.UUID) -> str:
    """Encode a 128-bit UUID as 26 lowercase Crockford base32 characters."""
    raw = value.int
    chars = [""] * 26
    for pos in range(25, -1, -1):
        chars[pos] = ALPHABET[raw & 0x1F]
        raw >>= 5
    return "".join(chars)


def decode_suffix(suffix: str) -> uuid.UUID:
    """Decode a 26-character lowercase Crockford base32 TypeID suffix to UUID."""
    if not isinstance(suffix, str) or len(suffix) != 26:
        raise ValueError(f"TypeID suffix must be 26 characters, got {suffix!r}")
    first = _DECODE_MAP.get(suffix[0])
    if first is None or first > 7:
        raise ValueError(f"TypeID suffix overflows 128 bits or uses invalid character: {suffix!r}")
    acc = first
    for ch in suffix[1:]:
        digit = _DECODE_MAP.get(ch)
        if digit is None:
            raise ValueError(f"invalid character {ch!r} in TypeID suffix {suffix!r}")
        acc = (acc << 5) | digit
    return uuid.UUID(int=acc)


def new_id(prefix: str, *, at: datetime | None = None) -> str:
    """Generate a new TypeID with one of the fari entity prefixes."""
    if prefix not in PREFIXES:
        allowed = ", ".join(sorted(PREFIXES))
        raise ValueError(f"unknown fari TypeID prefix {prefix!r}; expected one of: {allowed}")
    uid = uuid.UUID(int=_uuid7_int(at=at))
    return f"{prefix}_{encode_uuid(uid)}"


def split_id(value: str) -> tuple[str, str]:
    """Split and validate a TypeID string into ``(prefix, suffix)``."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"TypeID must be a non-empty string, got {value!r}")
    if "_" in value:
        raw_prefix, suffix = value.rsplit("_", 1)
        if not raw_prefix:
            raise ValueError(f"TypeID separator requires a non-empty prefix: {value!r}")
        if not _PREFIX_RE.fullmatch(raw_prefix):
            raise ValueError(f"invalid TypeID prefix {raw_prefix!r} in {value!r}")
    else:
        raw_prefix, suffix = "", value
    return raw_prefix, suffix


def parse_id(value: str, prefix: str | None = None) -> uuid.UUID:
    """Parse a TypeID string into its UUID, optionally enforcing an expected prefix."""
    raw_prefix, suffix = split_id(value)
    if prefix is not None and raw_prefix != prefix:
        raise ValueError(f"expected TypeID prefix {prefix!r}, got {raw_prefix!r} in {value!r}")
    return decode_suffix(suffix)


def id_time(value: str) -> datetime:
    """Extract the UTC creation timestamp embedded in a UUIDv7 TypeID."""
    uid = parse_id(value)
    if uid.version != 7:
        raise ValueError(f"TypeID {value!r} does not encode a UUIDv7 (version={uid.version})")
    ts_ms = uid.int >> 80
    return _EPOCH + timedelta(milliseconds=ts_ms)
