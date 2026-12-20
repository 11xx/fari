"""Tests for UUIDv7-backed TypeIDs in ``fari.ids``."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from fari import ids


def test_new_id_round_trips_and_preserves_millisecond_timestamp():
    moment = datetime(2026, 12, 20, 4, 15, 30, 456_789, tzinfo=UTC)
    expected_ms = datetime(2026, 12, 20, 4, 15, 30, 456_000, tzinfo=UTC)
    for prefix in sorted(ids.PREFIXES):
        tid = ids.new_id(prefix, at=moment)
        assert tid.startswith(f"{prefix}_")
        raw_prefix, suffix = tid.split("_", 1)
        assert raw_prefix == prefix
        assert len(suffix) == 26
        assert suffix[0] in "01234567"
        assert all(ch in ids.ALPHABET for ch in suffix)

        parsed = ids.parse_id(tid, prefix=prefix)
        assert parsed.version == 7
        assert parsed.variant == uuid.RFC_4122
        assert ids.encode_uuid(parsed) == suffix
        assert ids.parse_id(tid) == parsed
        assert ids.id_time(tid) == expected_ms


def test_sort_order_matches_creation_time_across_and_within_milliseconds():
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
    stamped = [ids.new_id("reading", at=base + timedelta(milliseconds=step * 50)) for step in range(10)]
    assert stamped == sorted(stamped)

    rapid = [ids.new_id("take") for _ in range(250)]
    assert rapid == sorted(rapid)
    assert len(set(rapid)) == len(rapid)


# Published valid vectors from the official TypeID specification (v0.3.0).
VALID_SPEC_VECTORS = [
    ("nil", "00000000000000000000000000", "00000000-0000-0000-0000-000000000000", ""),
    ("one", "00000000000000000000000001", "00000000-0000-0000-0000-000000000001", ""),
    ("ten", "0000000000000000000000000a", "00000000-0000-0000-0000-00000000000a", ""),
    ("sixteen", "0000000000000000000000000g", "00000000-0000-0000-0000-000000000010", ""),
    ("thirty-two", "00000000000000000000000010", "00000000-0000-0000-0000-000000000020", ""),
    ("max-valid", "7zzzzzzzzzzzzzzzzzzzzzzzzz", "ffffffff-ffff-ffff-ffff-ffffffffffff", ""),
    ("valid", "prefix_01h455vb4pex5vsknk084sn02q", "01890a5d-ac96-774b-bcce-b302099a8057", "prefix"),
    ("single-char-prefix", "a_01h455vb4pex5vsknk084sn02q", "01890a5d-ac96-774b-bcce-b302099a8057", "a"),
    ("underscore-prefix", "a_b_01h455vb4pex5vsknk084sn02q", "01890a5d-ac96-774b-bcce-b302099a8057", "a_b"),
    ("alphabet-test", "prefix_0123456789abcdefghjkmnpqrs", "0110c853-1d09-52d8-d73e-1194e95b5f19", "prefix"),
]


@pytest.mark.parametrize("name,typeid,expected_uuid,expected_prefix", VALID_SPEC_VECTORS)
def test_typeid_spec_valid_vectors(name, typeid, expected_uuid, expected_prefix):
    uid = ids.parse_id(typeid, prefix=expected_prefix)
    assert str(uid) == expected_uuid
    assert ids.encode_uuid(uid) == (typeid.rsplit("_", 1)[1] if "_" in typeid else typeid)


def test_typeid_spec_v7_vector_timestamp():
    # 01890a5d-ac96-774b-bcce-b302099a8057 -> 0x01890a5dac96 (1688096058518 ms since epoch).
    ts = ids.id_time("prefix_01h455vb4pex5vsknk084sn02q")
    assert ts == datetime(2023, 6, 30, 3, 34, 18, 518_000, tzinfo=UTC)


# Published invalid vectors from the official TypeID specification (v0.3.0).
INVALID_SPEC_VECTORS = [
    ("prefix-uppercase", "PREFIX_00000000000000000000000000"),
    ("prefix-numeric", "12345_00000000000000000000000000"),
    ("prefix-hyphen", "pre-fix_00000000000000000000000000"),
    ("prefix-spaces", "  prefix_00000000000000000000000000"),
    ("prefix-leading-underscore", "_prefix_00000000000000000000000000"),
    ("prefix-trailing-underscore", "prefix__00000000000000000000000000"),
    ("prefix-too-long", f"{'a' * 64}_00000000000000000000000000"),
    ("separator-empty-prefix", "_00000000000000000000000000"),
    ("suffix-short", "prefix_0123456789abcdefghjkmnpqr"),
    ("suffix-long", "prefix_0123456789abcdefghjkmnpqrstv"),
    ("suffix-uppercase", "prefix_0123456789ABCDEFGHJKMNPQRS"),
    ("suffix-ambiguous-i", "prefix_0123456789abcdefghijkmnopq"),
    ("suffix-ambiguous-l", "prefix_0123456789abcdefghljkmnpqr"),
    ("suffix-ambiguous-o", "prefix_0123456789abcdefghojkmnpqr"),
    ("suffix-ambiguous-u", "prefix_0123456789abcdefghujkmnpqr"),
    ("suffix-overflow-8", "prefix_80000000000000000000000000"),
    ("suffix-overflow-z", "prefix_zzzzzzzzzzzzzzzzzzzzzzzzzz"),
    ("empty", ""),
]


@pytest.mark.parametrize("name,bad_value", INVALID_SPEC_VECTORS)
def test_typeid_spec_invalid_vectors_raise_value_error(name, bad_value):
    with pytest.raises(ValueError):
        ids.parse_id(bad_value)


def test_parse_id_rejects_wrong_prefix_and_unknown_new_id_prefix():
    tid = ids.new_id("reading")
    with pytest.raises(ValueError, match="prefix"):
        ids.parse_id(tid, prefix="take")
    with pytest.raises(ValueError, match="unknown fari TypeID prefix"):
        ids.new_id("other")
    with pytest.raises(ValueError, match="UUIDv7"):
        ids.id_time("00000000000000000000000000")
