"""Patch drift: classification, state transitions, page warning (DECISIONS D24)."""

from dotawise.patch import apply, classify, major, model_warning

V = [
    {"id": 191, "name": "7.42", "asOfDateTime": 1794960000},
    {"id": 192, "name": "7.42a", "asOfDateTime": 1795478400},
]


def test_major():
    assert major("7.42a") == "7.42" and major("7.43") == "7.43" and major(None) is None


def test_no_change():
    assert classify(V, [191, 192])["kind"] == "none"
    s = apply(V, {})
    assert s["patch_ids"] == [191, 192] and "refresh" not in s


def test_letter_patch_extends_ids_without_refresh():
    s = apply([*V, {"id": 193, "name": "7.42b", "asOfDateTime": 1796000000}], {})
    assert s["patch_ids"] == [191, 192, 193]
    assert s["last_change"] == "letter" and "refresh" not in s
    assert model_warning({"patch_ids": [191, 192]}, s) is None


def test_major_patch_switches_ids_and_requests_refresh():
    s = apply([*V, {"id": 194, "name": "7.43", "asOfDateTime": 1797000000}], {})
    assert s["patch_ids"] == [194] and s["previous_patch_ids"] == [191, 192]
    assert s["patch_start_ts"] == 1797000000
    assert s["refresh"]["status"] == "needed"
    w = model_warning({"patch_ids": [191, 192]}, s)
    assert w and "7.43" in w and "previous patch" in w
    assert model_warning({"patch_ids": [194]}, s) is None  # retrained model: no warning


def test_old_model_meta_without_patch_ids_counts_as_742():
    assert model_warning({}, apply(V, {})) is None
