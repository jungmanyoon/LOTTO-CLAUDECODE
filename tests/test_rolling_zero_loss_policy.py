"""Recent-window recounting with complete prior reference and exact-run context."""

import copy
import operator

import numpy as np
import pytest

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.automatic_thresholds import sample_candidates
from src.core.rolling_zero_loss_policy import _predicate, _prior_run_arrays, calibrate_windows
from src.core.zero_loss_filter_policy import select_zero_loss


@pytest.fixture(scope="module")
def history():
    odd = [1, 3, 5, 7, 9, 11]
    even = [2, 4, 6, 8, 10, 12]
    return [(i + 1, odd if value else even) for i, value in enumerate([1, 1, 1, 0, 0, 1, 1, 0])]


@pytest.fixture(scope="module")
def catalog(history):
    return catalog_api.build_catalog(history)


def find(catalog, feature, op, value, context=None):
    return next(
        row
        for row in catalog["conditions"]
        if (row["feature"], row["op"], row["value"], row["context"]) == (feature, op, value, context)
    )


def scalar_counts(row, values, known, rounds, window):
    denominator, numerator = 0, 0
    operations = {"eq": operator.eq, "le": operator.le, "ge": operator.ge, "lt": operator.lt, "gt": operator.gt}
    for index in range(len(rounds) - window, len(rounds)):
        if not known[index]:
            continue
        context = row.get("context")
        if context:
            if index == 0 or not known[index - 1] or rounds[index] != rounds[index - 1] + 1:
                continue
            previous_value = values[index - 1]
            length, cursor = 1, index - 2
            while cursor >= 0:
                if not known[cursor] or rounds[cursor + 1] != rounds[cursor] + 1 or values[cursor] != previous_value:
                    break
                length += 1
                cursor -= 1
            if previous_value != context["value"] or length != context["length"]:
                continue
        denominator += 1
        if row["op"] == "not_in":
            numerator += values[index] not in row["value"]
        else:
            numerator += operations[row["op"]](values[index], row["value"])
    return int(numerator), denominator


def test_every_condition_matches_independent_window_and_backward_context_oracle(history, catalog):
    before = copy.deepcopy(catalog)
    results = calibrate_windows(catalog, history, (1, 3, 5, 8))
    parsed = [(number, np.asarray(ticket)) for number, ticket in history]
    values, known, _, _ = catalog_api._history_features(parsed)
    for window, calibrated in results.items():
        assert calibrated["calibration_window"] == {"start": 9 - window, "end": 8, "draws": window}
        assert calibrated["history_count"] == window
        assert calibrated["reference_history_count"] == 8
        assert calibrated["history_sha256"] == catalog["history_sha256"]
        assert calibrated["reference_history_sha256"] == catalog["history_sha256"]
        assert calibrated["train_until"] == 8 and calibrated["round_num"] == 9
        assert calibrated["counts"] == catalog["counts"]
        assert calibrated["aliases"] == catalog["aliases"]
        assert calibrated["family_ledger"] == catalog["family_ledger"]
        for row, original in zip(calibrated["conditions"], catalog["conditions"]):
            numerator, denominator = scalar_counts(
                original, values[row["feature"]], known[row["feature"]], list(range(1, 9)), window
            )
            assert (row["historical_count"], row["opportunities"]) == (numerator, denominator), row["id"]
            assert row["percent"] == (100 * numerator / denominator if denominator else None)
            assert row["evidence"] == ("observed_history" if denominator else "unknown_opportunity")
            assert row["reference_historical_count"] == original["historical_count"]
            assert row["reference_opportunities"] == original["opportunities"]
            assert row["reference_percent"] == original["percent"]
            assert row["history_count"] == window and row["history_sha256"] == catalog["history_sha256"]
        select_zero_loss(calibrated)
    assert catalog == before
    results[1]["conditions"][0]["aliases"].append("changed")
    assert results[3]["conditions"][0]["aliases"] == catalog["conditions"][0]["aliases"]


def test_context_just_before_window_is_counted_and_earlier_occurrence_may_be_excluded(history, catalog):
    results = calibrate_windows(catalog, history, (3, 5))
    # Round 4 begins the five-draw window, after three odd-only draws outside it.
    length_three = {"kind": "exact_run", "value": 6, "length": 3}
    boundary = find(results[5], "odd_count", "eq", 6, length_three)
    assert (boundary["historical_count"], boundary["opportunities"]) == (0, 1)
    # Extending exactly two odd-only draws succeeded at round 3, before the
    # three-draw window; it failed at round 8, within the recent window.
    length_two = {"kind": "exact_run", "value": 6, "length": 2}
    recent = find(results[3], "odd_count", "eq", 6, length_two)
    assert recent["reference_historical_count"] == 1 and recent["reference_opportunities"] == 2
    assert (recent["historical_count"], recent["opportunities"]) == (0, 1)
    assert recent["id"] in select_zero_loss(results[3])["condition_ids"]
    assert recent["id"] not in select_zero_loss(catalog)["condition_ids"]


def test_unobserved_recent_context_remains_unknown_not_zero_evidence(history, catalog):
    calibrated = calibrate_windows(catalog, history, (1,))[1]
    context = {"kind": "exact_run", "value": 6, "length": 4}
    row = find(calibrated, "odd_count", "eq", 6, context)
    assert (row["historical_count"], row["opportunities"], row["percent"]) == (0, 0, None)
    assert row["id"] not in select_zero_loss(calibrated)["condition_ids"]


def test_match_and_recent_frequency_keep_reference_draws_outside_window(history, catalog):
    calibrated = calibrate_windows(catalog, history, (1,))[1]
    matched = find(calibrated, "history_max_match", "eq", 6)
    assert (matched["historical_count"], matched["opportunities"]) == (1, 1)
    assert matched["id"] not in select_zero_loss(calibrated)["condition_ids"]
    frequency = [row for row in calibrated["conditions"] if row["feature"] == "recent5_occurrence_sum"]
    assert frequency and all(row["opportunities"] == 1 for row in frequency)
    assert any(row["historical_count"] == 1 for row in frequency)
    # These numbers never cover all 45 values, so exact ages remain unavailable.
    ages = [row for row in calibrated["conditions"] if row["feature"].startswith("number_age_")]
    assert not ages or all(row["opportunities"] == 0 for row in ages)


def test_default_five_windows_share_one_full_feature_extraction(monkeypatch):
    rows = [(index + 1, ticket.tolist()) for index, ticket in enumerate(sample_candidates(761, 221, 220))]
    source = catalog_api.build_catalog(rows)
    original = catalog_api._history_features
    calls = []

    def counted(parsed):
        calls.append((len(parsed), parsed[0][0], parsed[-1][0]))
        return original(parsed)

    monkeypatch.setattr(catalog_api, "_history_features", counted)
    calibrated = calibrate_windows(source, rows)
    assert list(calibrated) == [30, 60, 90, 120, 200]
    assert calls == [(220, 1, 220)]
    assert all(select_zero_loss(row)["train_until"] == 220 for row in calibrated.values())


def test_gap_resets_context_and_window_draw_count_does_not_invent_missing_draws(history):
    rows = [(number if number < 4 else number + 1, ticket) for number, ticket in history]
    source = catalog_api.build_catalog(rows)
    calibrated = calibrate_windows(source, rows, (8,))[8]
    context = {"kind": "exact_run", "value": 6, "length": 3}
    row = find(calibrated, "odd_count", "eq", 6, context)
    assert row["opportunities"] == 0
    assert calibrated["calibration_window"] == {"start": 1, "end": 9, "draws": 8}


def test_unknown_and_gap_resets_do_not_carry_run_length_forward():
    values = np.asarray([2, 2, 2, 2, 2, 2])
    known = np.asarray([True, False, True, True, True, True])
    previous, lengths = _prior_run_arrays(values, known, [1, 2, 3, 4, 6, 7])
    assert lengths.tolist() == [0, 0, 0, 1, 0, 1]
    assert np.isnan(previous[[0, 1, 2, 4]]).all()
    assert previous[[3, 5]].tolist() == [2, 2]


@pytest.mark.parametrize("windows", [(), [], [0], [-1], [9], [True], [1.5], [3, 3], "3", None])
def test_invalid_or_insufficient_windows_rejected(history, catalog, windows):
    with pytest.raises(ValueError):
        calibrate_windows(catalog, history, windows)


def test_numpy_integer_window_is_normalized(history, catalog):
    result = calibrate_windows(catalog, history, [np.int64(3)])
    assert list(result) == [3]


@pytest.mark.parametrize("change", ["numbers", "missing_row", "different_digest", "recalibration"])
def test_reference_history_must_match_catalogue_before_feature_extraction(monkeypatch, history, catalog, change):
    source, rows = copy.deepcopy(catalog), copy.deepcopy(history)
    if change == "numbers":
        rows[0] = (1, [13, 15, 17, 19, 21, 23])
    elif change == "missing_row":
        rows = rows[1:]
    elif change == "different_digest":
        source["history_sha256"] = "b" * 64
        for row in source["conditions"]:
            row["history_sha256"] = "b" * 64
    else:
        source["calibration_window"] = {"start": 1, "end": 8, "draws": 8}

    def forbidden(_rows):
        raise AssertionError("Mismatched input must fail before extraction")

    monkeypatch.setattr(catalog_api, "_history_features", forbidden)
    with pytest.raises(ValueError):
        calibrate_windows(source, rows, (3,))


def test_future_round_identifier_rejected_before_reading_number_payload(history, catalog):
    class Poison:
        def __iter__(self):
            raise AssertionError("Future numbers must never be read")

    with pytest.raises(ValueError, match="target or future"):
        calibrate_windows(catalog, [*history, (9, Poison())], (3,))


def test_caller_cannot_supply_future_clause_cutoff(history, catalog):
    source = copy.deepcopy(catalog)
    source["conditions"][0]["train_until"] = 9
    with pytest.raises(ValueError, match="evidence differs"):
        calibrate_windows(source, history, (3,))


def test_unsupported_predicate_rejected():
    with pytest.raises(ValueError):
        _predicate(np.asarray([1]), "unknown", 1)
