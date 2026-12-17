from __future__ import annotations

from greasoner_baseline.common import is_available_by, make_sample_id


def test_sample_id_is_deterministic() -> None:
    left = make_sample_id("Alphabet", "FY2025_Q1", "What will revenue be?")
    right = make_sample_id("Alphabet", "FY2025_Q1", "  what  will revenue be? ")
    assert left == right


def test_timestamp_cutoff() -> None:
    assert is_available_by("2025-04-25T00:00:00Z", "2025-04-25T23:59:59Z")
    assert not is_available_by("2025-04-26T00:00:00Z", "2025-04-25T23:59:59Z")

