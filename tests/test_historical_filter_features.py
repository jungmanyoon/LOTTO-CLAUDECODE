"""Independent pattern oracles and temporal isolation for rarity features."""

from collections import Counter
from itertools import combinations
import math

import numpy as np
import pytest

from src.core import historical_filter_features as features


pytestmark = pytest.mark.unit


def _reference(ticket):
    """Small scalar definition, deliberately independent of vector algorithms."""
    numbers = sorted(ticket)
    present = set(numbers)
    arithmetic = 2
    consecutive = 1
    for start in numbers:
        length = 1
        while start + length in present:
            length += 1
        consecutive = max(consecutive, length)
        for step in range(1, 45):
            length = 1
            while start + step * length in present:
                length += 1
            arithmetic = max(arithmetic, length)
    mean = sum(numbers) / 6
    return {
        "sum": sum(numbers),
        "odd_count": sum(n % 2 for n in numbers),
        "max_gap": max(b - a for a, b in zip(numbers, numbers[1:])),
        "range": numbers[-1] - numbers[0],
        "std_x10": round(10 * math.sqrt(sum((n - mean) ** 2 for n in numbers) / 6)),
        "ac_value": len({b - a for a, b in combinations(numbers, 2)}) - 5,
        "prime_count": sum(n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1)) for n in numbers),
        "distinct_last_digits": len({n % 10 for n in numbers}),
        "max_consecutive": consecutive,
        "max_same_last_digit": max(Counter(n % 10 for n in numbers).values()),
        "max_section_occupancy": max(Counter((n - 1) // 10 for n in numbers).values()),
        "digit_sum": sum(int(digit) for n in numbers for digit in str(n)),
        "low_count": sum(n <= 22 for n in numbers),
        "max_multiple_count": max(sum(n % d == 0 for n in numbers) for d in range(3, 8)),
        "max_arithmetic_length": arithmetic,
        "geometric_triples": sum(a * c == b * b for a, b, c in combinations(numbers, 3)),
        "previous_overlap": 0,
        "max_streak_extension": 1,
    }


def test_vector_features_match_independent_oracle_on_exhaustive_and_seeded_tickets():
    rng = np.random.default_rng(47261)
    tickets = list(combinations(range(1, 11), 6))
    tickets.extend(tuple(int(n) for n in rng.choice(np.arange(1, 46), 6, replace=False)) for _ in range(180))
    tickets.extend([(1, 2, 4, 8, 16, 32), (16, 24, 36, 37, 40, 45), (1, 3, 4, 7, 10, 22)])
    actual = features.compute_features(tickets)
    expected = [_reference(ticket) for ticket in tickets]
    assert tuple(actual) == features.FEATURE_NAMES
    for name, values in actual.items():
        assert values.dtype.kind in "iu"
        np.testing.assert_array_equal(values, [item[name] for item in expected], err_msg=name)


def test_sequence_features_distinguish_adjacent_arithmetic_and_geometric_patterns():
    output = features.compute_features(
        [
            [1, 2, 4, 8, 16, 32],
            [1, 3, 4, 7, 10, 22],
            [1, 2, 3, 4, 5, 6],
        ],
        names=["max_consecutive", "max_arithmetic_length", "geometric_triples"],
    )
    np.testing.assert_array_equal(output["max_consecutive"], [2, 2, 6])
    np.testing.assert_array_equal(output["max_arithmetic_length"], [2, 4, 6])
    np.testing.assert_array_equal(output["geometric_triples"], [6, 0, 1])


@pytest.fixture
def history():
    return [
        (1, "1,2,3,4,5,6", "2002-12-07"),
        (2, "1,2,7,8,9,10", "2002-12-14"),
        (3, "1,3,11,12,13,14", "2002-12-21"),
        (5, "1,2,3,4,5,6", "2003-01-04"),
        (6, "1,2,3,7,8,9", "2003-01-11"),
    ]


def test_history_is_sorted_uses_only_prior_draws_and_resets_at_gaps(history):
    output = features.history_features(list(reversed(history)))
    np.testing.assert_array_equal(output["previous_overlap"], [0, 2, 1, 0, 3])
    np.testing.assert_array_equal(output["max_streak_extension"], [1, 2, 3, 1, 2])
    extended = features.history_features(history + [(7, "1,2,3,7,8,9", None)])
    for name, original in output.items():
        np.testing.assert_array_equal(extended[name][: len(history)], original)
    # Future data changes only the future's result, never past feature vectors.
    changed_future = features.history_features(history + [(7, "30,31,32,33,34,35", None)])
    for name, original in output.items():
        np.testing.assert_array_equal(changed_future[name][: len(history)], original)


def test_latest_context_gives_next_draw_features_without_mutating_streaks(history):
    context = features.latest_context(history)
    assert context["last_round"] == 6
    assert context["previous_numbers"] == (1, 2, 3, 7, 8, 9)
    assert context["streaks"][1] == 2  # Gap at round 4 broke the earlier streak.
    assert context["streaks"][11] == 0
    before = context["streaks"].copy()
    output = features.compute_features([[1, 4, 10, 15, 20, 25]], context=context)
    assert output["previous_overlap"][0] == 1
    assert output["max_streak_extension"][0] == 3
    assert output["max_consecutive"][0] == 1
    np.testing.assert_array_equal(context["streaks"], before)


def test_continuation_uses_observed_conditional_opportunities_not_all_draws(history):
    report = features.streak_continuation_report(history)
    assert [r["length"] for r in report] == [1, 2]
    assert report[0]["opportunities"] == 16
    assert report[0]["successes"] == 5
    assert report[0]["rate"] == 5 / 16
    assert report[1]["opportunities"] == 2
    assert report[1]["successes"] == 1
    assert all(row["wilson_upper"] > row["rate"] and not row["supported"] for row in report)
    # The final draw and the missing fourth draw provide no known next outcome.
    assert sum(r["opportunities"] for r in report) == 3 * 6


def test_streak_screen_requires_minimum_observations_and_wilson_bound():
    no_repeats = [(i + 1, "1,2,3,4,5,6" if i % 2 == 0 else "7,8,9,10,11,12", None) for i in range(6)]
    short = features.streak_continuation_report(no_repeats[:5])[0]
    sufficient = features.streak_continuation_report(no_repeats)[0]
    assert short["opportunities"] == 24 and short["supported"] is False
    assert sufficient["opportunities"] == 30 and sufficient["successes"] == 0
    assert sufficient["wilson_upper"] == pytest.approx(0.11351339317396876)
    assert sufficient["supported"] is True
    repeated = [(i + 1, "1,2,3,4,5,6", None) for i in range(9)]
    assert all(not row["supported"] for row in features.streak_continuation_report(repeated))


def test_requested_subset_skips_expensive_unused_features(monkeypatch):
    def must_not_run(*args):
        raise AssertionError("Unused arithmetic feature was evaluated")

    monkeypatch.setattr(features, "_arithmetic_lengths", must_not_run)
    output = features.compute_features([[1, 2, 3, 4, 5, 6]], names=["odd_count", "sum"])
    assert tuple(output) == ("odd_count", "sum")
    assert output["sum"][0] == 21
    assert features.compute_features([[1, 2, 3, 4, 5, 6]], names=[]) == {}


def test_feature_registry_documents_redundancy_and_legacy_semantic_differences():
    assert len(features.FEATURE_NAMES) == 18
    assert set(features.FEATURE_DESCRIPTIONS) == set(features.FEATURE_NAMES)
    assert len(features.LEGACY_FILTER_MAPPING) == 16
    assert features.LEGACY_FILTER_MAPPING["average"] == features.LEGACY_FILTER_MAPPING["sum_range"] == ("sum",)
    assert set(features.LEGACY_FILTER_MAPPING) == set(features.LEGACY_FILTER_NOTES)
    assert all(name in features.FEATURE_NAMES for values in features.LEGACY_FILTER_MAPPING.values() for name in values)


def test_empty_history_and_readonly_ticket_arrays():
    empty = features.history_features([])
    assert all(values.shape == (0,) and values.dtype.kind in "iu" for values in empty.values())
    context = features.latest_context([])
    assert context["last_round"] is None and context["previous_numbers"] == ()
    assert np.all(context["streaks"] == 0)
    assert features.streak_continuation_report([]) == []
    original = np.array([[6, 5, 4, 3, 2, 1]], dtype=np.int8)
    original.setflags(write=False)
    features.compute_features(original)
    np.testing.assert_array_equal(original, [[6, 5, 4, 3, 2, 1]])


@pytest.mark.parametrize(
    "tickets",
    [
        [1, 2, 3, 4, 5, 6],
        [[1, 2, 3, 4, 5]],
        [[1, 2, 3, 4, 5, 46]],
        [[1, 1, 2, 3, 4, 5]],
        [[0, 1, 2, 3, 4, 5]],
        [[True, 2, 3, 4, 5, 6]],
        [[1.0, 2, 3, 4, 5, 6]],
        [[math.nan, 2, 3, 4, 5, 6]],
        ["1,2,3,4,5,bad"],
        np.full((1, 6), 2**63, dtype=np.uint64),
        np.zeros((0, 5), dtype=int),
    ],
)
def test_invalid_ticket_inputs_are_rejected(tickets):
    with pytest.raises(ValueError):
        features.compute_features(tickets)


@pytest.mark.parametrize("names", ["sum", ["missing"], ["sum", "sum"]])
def test_invalid_feature_names_are_rejected(names):
    with pytest.raises(ValueError):
        features.compute_features([[1, 2, 3, 4, 5, 6]], names=names)


@pytest.mark.parametrize(
    "context",
    [
        {"streaks": [0] * 45},
        {"streaks": [1] * 46},
        {"streaks": [0] + [-1] * 45},
        {"streaks": [0.0] * 46},
        {"previous_numbers": [1, 2]},
        {"previous_numbers": None},
    ],
)
def test_invalid_dynamic_context_is_rejected(context):
    with pytest.raises(ValueError):
        features.compute_features([[1, 2, 3, 4, 5, 6]], context=context, names=["max_streak_extension"])


@pytest.mark.parametrize(
    "rows",
    [
        [(1, "1,2,3,4,5,6", None)] * 2,
        [(True, "1,2,3,4,5,6", None)],
        [(0, "1,2,3,4,5,6", None)],
        [(1, "1,2,3,4,5,6")],
        [(1, "1,1,3,4,5,6", None)],
    ],
)
def test_invalid_history_rows_are_rejected_consistently(rows):
    for function in (features.history_features, features.latest_context, features.streak_continuation_report):
        with pytest.raises(ValueError):
            function(rows)
