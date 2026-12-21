"""Check legacy features against the original filter predicates and scalar helpers."""

import logging

import numpy as np
import pytest

from src.core.historical_match import HistoricalMatchIndex
from src.core.legacy_occurrence_patterns import (
    LEGACY_FAMILIES,
    LEGACY_FEATURE_DESCRIPTIONS,
    LEGACY_FEATURE_KINDS,
    LEGACY_NAMES,
    LEGACY_SEMANTIC_NOTES,
    legacy_history_values,
    legacy_pattern_values,
)
from src.filters.ac_value_filter import ACValueFilter
from src.filters.arithmetic_sequence_filter import ArithmeticSequenceFilter
from src.filters.average_filter import AverageFilter
from src.filters.balanced_quadrant_filter import BalancedQuadrantFilter
from src.filters.consecutive_filter import ConsecutiveFilter
from src.filters.digit_sum_filter import DigitSumFilter
from src.filters.dispersion_filter import DispersionFilter
from src.filters.fixed_step_filter import FixedStepFilter
from src.filters.geometric_sequence_filter import GeometricSequenceFilter
from src.filters.last_digit_filter import LastDigitFilter
from src.filters.match_filter import MatchFilter
from src.filters.max_gap_filter import MaxGapFilter
from src.filters.multiple_filter import MultipleFilter
from src.filters.odd_even_filter import OddEvenFilter
from src.filters.outlier_detection_filter import OutlierDetectionFilter
from src.filters.prime_composite_filter import PrimeCompositeFilter
from src.filters.section_filter import SectionFilter
from src.filters.sum_range_filter import SumRangeFilter
from src.filters.ten_section_filter import TenSectionFilter


@pytest.fixture(scope="module")
def samples():
    crafted = [
        [1, 2, 3, 4, 5, 6],
        [40, 41, 42, 43, 44, 45],
        [1, 2, 3, 4, 5, 45],
        [1, 3, 5, 7, 9, 11],
        [2, 4, 6, 8, 10, 12],
        [1, 2, 4, 8, 16, 32],
        [3, 6, 12, 24, 25, 45],
        [8, 12, 18, 27, 35, 43],
        [7, 11, 13, 17, 19, 38],
        [1, 11, 21, 31, 41, 45],
        [1, 2, 4, 6, 8, 10],
        [1, 15, 16, 30, 31, 45],
        [1, 11, 12, 22, 23, 34],
    ]
    rng = np.random.RandomState(9107)
    rows = np.asarray(crafted + [sorted(rng.choice(np.arange(1, 46), 6, replace=False)) for _ in range(512)])
    strings = [",".join(map(str, row)) for row in rows]
    return rows, strings, legacy_pattern_values(rows, [])


@pytest.fixture(autouse=True)
def no_hidden_filter_exception(caplog):
    yield
    assert not [record for record in caplog.get_records("call") if record.levelno >= logging.ERROR]


def kept(strings, mask):
    return [ticket for ticket, passed in zip(strings, mask) if passed]


def test_metadata_covers_all_19_registered_families():
    assert len(LEGACY_FAMILIES) == 19
    assert len(LEGACY_NAMES) == len(set(LEGACY_NAMES)) == 75
    assert set(LEGACY_NAMES) == set(LEGACY_FEATURE_DESCRIPTIONS) == set(LEGACY_FEATURE_KINDS)
    assert set(LEGACY_FEATURE_KINDS.values()) == {"categorical", "tail"}
    assert LEGACY_FEATURE_KINDS["legacy_average"] == "tail"
    assert LEGACY_FEATURE_KINDS["legacy_std_dev"] == "tail"
    assert "unconditional rejection" in LEGACY_SEMANTIC_NOTES["section"]


@pytest.mark.parametrize("excluded", [[0], [2], [6], [0, 6], [1, 5]])
def test_odd_even_original_tests_both_counts(samples, excluded):
    _, strings, values = samples
    mask = ~np.isin(values["legacy_odd_count"], excluded) & ~np.isin(values["legacy_even_count"], excluded)
    assert OddEvenFilter._process_chunk(strings, excluded) == kept(strings, mask)


@pytest.mark.parametrize("limit,gap", [(2, 1), (3, 1), (6, 1), (6, 2), (6, 5)])
def test_consecutive_and_min_gap_match_original(samples, limit, gap):
    _, strings, values = samples
    mask = (values["legacy_consecutive_max"] < limit) & (values["legacy_min_gap"] >= gap)
    assert ConsecutiveFilter._process_chunk(strings, limit, gap) == kept(strings, mask)


@pytest.mark.parametrize("bounds", [(21, 255), (45, 235), (100, 150), (121, 121)])
def test_sum_and_average_intervals_match_original(samples, bounds):
    _, strings, values = samples
    lo, hi = bounds
    mask = (values["legacy_sum"] >= lo) & (values["legacy_sum"] <= hi)
    assert SumRangeFilter._process_chunk(strings, lo, hi) == kept(strings, mask)
    mean = values["legacy_average"]
    assert mean.dtype == np.float32
    mask = (mean >= lo / 6) & (mean <= hi / 6)
    assert AverageFilter._process_chunk(strings, lo / 6, hi / 6) == kept(strings, mask)


@pytest.mark.parametrize("threshold", [1, 2, 3, 4, 5, 6, 7])
def test_last_digit_threshold_matches_original(samples, threshold):
    _, strings, values = samples
    assert LastDigitFilter._process_chunk(strings, threshold) == kept(
        strings, values["legacy_same_last_digit_max"] < threshold
    )


@pytest.mark.parametrize("threshold", [1, 3, 10, 20, 30, 44])
def test_max_gap_threshold_matches_original(samples, threshold):
    _, strings, values = samples
    assert MaxGapFilter._process_chunk(strings, threshold) == kept(strings, values["legacy_max_gap"] <= threshold)


@pytest.mark.parametrize("threshold", [0, 1, 2, 3, 4, 5, 6])
def test_section_value_and_original_unconditional_six_guard(samples, threshold):
    _, strings, values = samples
    maximum = values["legacy_section_max"]
    assert maximum[0] == 6
    assert SectionFilter._process_chunk(strings, threshold) == kept(strings, (maximum < 6) & (maximum <= threshold))


@pytest.mark.parametrize("base", [2, 3, 4, 5])
def test_multiple_counts_match_original(samples, base):
    _, strings, values = samples
    for count in range(7):
        assert MultipleFilter._process_chunk(strings, {base: [count, count]}) == kept(
            strings, values[f"legacy_multiple_{base}"] == count
        )


@pytest.mark.parametrize("section", range(1, 6))
def test_ten_section_individual_counts_match_original(samples, section):
    _, strings, values = samples
    for count in range(7):
        limits = {f"section{index}": [] for index in range(1, 6)}
        limits[f"section{section}"] = [count]
        assert TenSectionFilter._process_chunk(strings, limits) == kept(
            strings, values[f"legacy_ten_section_{section}"] != count
        )


def test_arithmetic_and_integer_geometric_values_match_independent_scalar_helpers(samples):
    rows, strings, values = samples
    assert values["legacy_arithmetic_max"].tolist() == [
        ArithmeticSequenceFilter._find_arithmetic_sequence_static(row.tolist()) for row in rows
    ]
    assert values["legacy_geometric_max"].tolist() == [
        GeometricSequenceFilter._find_geometric_sequence_static(row.tolist()) for row in rows
    ]
    assert values["legacy_geometric_max"][5] == 6
    assert values["legacy_geometric_max"][7] == 0  # Noninteger ratio 3/2 is not the original feature.
    assert values["legacy_geometric_max"][8] == 2  # The final pair (19, 38) also counts.
    for cls, name in [
        (ArithmeticSequenceFilter, "legacy_arithmetic_max"),
        (GeometricSequenceFilter, "legacy_geometric_max"),
    ]:
        for limit in (3, 4, 5, 6, 7):
            excluded = [2, 4]
            mask = (values[name] < limit) & ~np.isin(values[name], excluded)
            assert cls._process_chunk(strings, min_sequence=limit, exclude_lengths=excluded) == kept(strings, mask)


@pytest.mark.parametrize("step", range(2, 45))
def test_fixed_step_all_valid_gaps_match_original_predicate(samples, step):
    rows, _, values = samples
    original = object.__new__(FixedStepFilter)
    for required in range(2, 7):
        expected = [
            original._has_fixed_step_pattern_vectorized(row.astype(np.int8), [step], required) for row in rows[:100]
        ]
        assert (values[f"legacy_fixed_step_{step}"][:100] >= required).tolist() == expected


def test_prime_count_matches_original_union_predicate(samples):
    _, strings, values = samples
    primes = {number for number in range(2, 46) if all(number % divisor for divisor in range(2, number))}
    for allowed, lo, hi in [([0, 6], 2, 3), ([], 0, 6), ([3], 3, 3), ([2], 5, 6)]:
        mask = np.isin(values["legacy_prime_count"], allowed) | (
            (values["legacy_prime_count"] >= lo) & (values["legacy_prime_count"] <= hi)
        )
        assert PrimeCompositeFilter._process_chunk(strings, allowed, lo, hi, primes) == kept(strings, mask)


@pytest.mark.parametrize("limits", [(9, 60, 0, 17), (25, 40, 3, 8), (0, 100, 0, 0)])
def test_digit_sum_and_per_number_digit_range_match_original(samples, limits):
    _, strings, values = samples
    lo, hi, rlo, rhi = limits
    mask = (
        (values["legacy_digit_sum"] >= lo)
        & (values["legacy_digit_sum"] <= hi)
        & (values["legacy_digit_sum_range"] >= rlo)
        & (values["legacy_digit_sum_range"] <= rhi)
    )
    assert DigitSumFilter._process_chunk(strings, *limits) == kept(strings, mask)


@pytest.mark.parametrize(
    "feature,key,lo,hi",
    [
        ("legacy_std_dev", "std_dev", 7.0, 14.0),
        ("legacy_variance", "variance", 70.0, 200.0),
        ("legacy_dispersion_min_gap", "min_gap", 2, 5),
        ("legacy_dispersion_max_gap", "max_gap", 7, 17),
        ("legacy_avg_gap", "avg_gap", 3.0, 7.0),
    ],
)
def test_dispersion_all_optional_bounds_match_original(samples, feature, key, lo, hi):
    _, strings, values = samples
    criteria = {f"min_{key}": lo, f"max_{key}": hi}
    mask = (values[feature] >= lo) & (values[feature] <= hi)
    assert DispersionFilter._process_chunk(strings, criteria) == kept(strings, mask)
    assert DispersionFilter._process_chunk(strings, {}) == strings


@pytest.mark.parametrize("multiplier", [0.5, 1.0, 1.5, 2.0])
def test_outlier_values_follow_explicit_iqr_multiplier(samples, multiplier):
    rows, strings, _ = samples
    values = legacy_pattern_values(rows, [], ["legacy_outlier_count"], iqr_multiplier=multiplier)
    for allowed in range(4):
        assert OutlierDetectionFilter._process_chunk(strings, allowed, multiplier) == kept(
            strings, values["legacy_outlier_count"] <= allowed
        )


def test_quadrant_and_ac_values_match_original(samples):
    rows, strings, values = samples
    for maximum in range(7):
        assert BalancedQuadrantFilter._process_chunk_vectorized(strings, maximum) == kept(
            strings, values["legacy_quadrant_max"] <= maximum
        )
    assert values["legacy_ac_value"].tolist() == [ACValueFilter.calculate_ac_value(row.tolist()) for row in rows]


def test_match_uses_supplied_prior_only_and_original_threshold_predicate(samples):
    rows, strings, _ = samples
    prior = rows[50:100]
    expected = np.asarray([max(len(set(ticket) & set(draw)) for draw in prior) for ticket in rows])
    values = legacy_pattern_values(rows, prior, ["legacy_match_max"])["legacy_match_max"]
    np.testing.assert_array_equal(values, expected)
    index = HistoricalMatchIndex(prior)
    np.testing.assert_array_equal(
        legacy_pattern_values(rows, (), ["legacy_match_max"], match_index=index)["legacy_match_max"], expected
    )
    for limit in range(3, 7):
        assert MatchFilter._process_chunk(strings, prior, limit) == kept(strings, expected < limit)


def test_history_sorts_actual_rounds_and_never_compares_with_itself_or_future(samples):
    rows, _, _ = samples
    raw = [(10, rows[0]), (30, rows[1]), (20, rows[2]), (40, rows[0])]
    parsed, values, known = legacy_history_values(raw, ["legacy_match_max", "legacy_sum"])
    assert [round_num for round_num, _ in parsed] == [10, 20, 30, 40]
    expected = [-1] + [max(len(set(parsed[i][1]) & set(parsed[j][1])) for j in range(i)) for i in range(1, 4)]
    assert values["legacy_match_max"].tolist() == expected
    assert known["legacy_match_max"].tolist() == [False, True, True, True]
    assert known["legacy_sum"].all()
    assert values["legacy_match_max"][-1] == 6
    for stop in range(1, 5):
        _, prefix, _ = legacy_history_values(parsed[:stop], ["legacy_match_max"])
        assert prefix["legacy_match_max"].tolist() == expected[:stop]


def test_unseen_history_is_unknown_and_empty_shapes_are_stable():
    values = legacy_pattern_values([[1, 2, 3, 4, 5, 6]], [])
    assert values["legacy_match_max"].tolist() == [-1]
    assert all(value.shape == (0,) for value in legacy_pattern_values([], []).values())
    parsed, values, known = legacy_history_values([])
    assert parsed == []
    assert all(value.shape == (0,) for value in values.values())
    assert all(value.shape == (0,) for value in known.values())


def test_plain_ticket_history_and_requested_names_do_not_mutate_input(samples):
    rows, strings, _ = samples
    input_rows = rows[:5, ::-1].copy()
    before = input_rows.copy()
    names = ["legacy_average", "legacy_sum", "legacy_arithmetic_max"]
    parsed, values, _ = legacy_history_values(input_rows, names)
    assert list(values) == names
    assert [rnd for rnd, _ in parsed] == [1, 2, 3, 4, 5]
    np.testing.assert_array_equal(input_rows, before)
    text_values = legacy_pattern_values(strings[:5], (), names)
    for name in names:
        np.testing.assert_array_equal(values[name], text_values[name])


@pytest.mark.parametrize("names", ["legacy_sum", ["sum"], ["legacy_sum", "legacy_sum"]])
def test_invalid_feature_names_raise(names):
    with pytest.raises(ValueError):
        legacy_pattern_values([[1, 2, 3, 4, 5, 6]], [], names)


@pytest.mark.parametrize(
    "rows",
    [[(1, [1, 2, 3, 4, 5, 6]), (1, [2, 3, 4, 5, 6, 7])], [(True, [1, 2, 3, 4, 5, 6])], [(0, [1, 2, 3, 4, 5, 6])]],
)
def test_invalid_history_rounds_raise(rows):
    with pytest.raises(ValueError):
        legacy_history_values(rows)


@pytest.mark.parametrize("multiplier", [True, 0, -1, float("nan"), float("inf"), "1"])
def test_invalid_iqr_multiplier_raises(multiplier):
    with pytest.raises(ValueError):
        legacy_pattern_values([[1, 2, 3, 4, 5, 6]], [], iqr_multiplier=multiplier)


@pytest.mark.parametrize(
    "ticket", [[True, 2, 3, 4, 5, 6], [1, 1, 3, 4, 5, 6], [0, 2, 3, 4, 5, 6], [1.0, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 46]]
)
def test_invalid_ticket_raises(ticket):
    with pytest.raises(ValueError):
        legacy_pattern_values([ticket], [])
