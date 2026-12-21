"""Independent set oracles for chronological Match statistics and candidate masks."""

from collections import Counter
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.adaptive_probability_filter import AdaptiveProbabilityFilter
from src.core.historical_match import (
    HistoricalMatchIndex,
    analyze_historical_matches,
    cumulative_match_percentages,
    log_match_analysis,
    normalize_tickets,
    select_match_threshold,
)
from src.core.integrated_filter_manager import IntegratedFilterManager
from src.filters.match_filter import MatchFilter
from src.utils.constants import LottoConstants
from src.utils.validators import LottoValidator


pytestmark = pytest.mark.unit


def sample_tickets(seed, size):
    rng = np.random.default_rng(seed)
    return np.asarray([rng.choice(np.arange(1, 46), 6, replace=False) for _ in range(size)], dtype=np.int16)


def set_maximum(candidates, history):
    earlier = [set(row) for row in history]
    return np.asarray([max((len(set(ticket) & row) for row in earlier), default=0) for ticket in candidates])


def engine_without_runtime(db=None):
    engine = object.__new__(AdaptiveProbabilityFilter)
    engine.db_manager = db
    engine.probability_threshold = 1.0
    engine.pattern_statistics = {}
    engine.patterns = {}
    return engine


def test_chronological_counts_equal_independent_set_oracle():
    tickets = np.vstack([sample_tickets(719, 125), [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 5, 6]])
    summary = analyze_historical_matches(tickets)
    maxima, pairs, any_exact = [], Counter(), Counter()
    for index, ticket in enumerate(tickets):
        matches = [len(set(ticket) & set(older)) for older in tickets[:index]]
        maxima.append(max(matches, default=-1))
        pairs.update(matches)
        any_exact.update(set(matches))
    np.testing.assert_array_equal(summary.max_matches, maxima)
    assert summary.pair_counts == {k: pairs[k] for k in range(7)}
    assert summary.exact_any_counts == {k: any_exact[k] for k in range(7)}
    assert summary.at_least_counts == {k: sum(value >= k for value in maxima) for k in range(7)}
    assert summary.exact_max_counts == {k: maxima.count(k) for k in range(7)}
    assert summary.total_draws == len(tickets)
    assert summary.comparable_draws == len(tickets) - 1
    assert sum(summary.exact_max_counts.values()) == len(tickets) - 1


def test_pair_count_is_not_later_draw_count_and_first_draw_has_no_event():
    tickets = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 5, 8]]
    summary = analyze_historical_matches(tickets, round_ids=[4, 258, 440])
    assert summary.pair_counts[5] == 3
    assert summary.exact_any_counts[5] == 2
    assert summary.max_matches.tolist() == [-1, 5, 5]
    assert summary.percentages("at_least", "all")[5] == pytest.approx(200 / 3)
    assert summary.percentages("at_least", "comparable")[5] == 100
    assert summary.matching_pairs[5][0].earlier_round == 4
    assert summary.matching_pairs[5][0].later_round == 258
    assert summary.matching_pairs[5][0].shared_numbers == (1, 2, 3, 4, 5)


def test_exact_any_maximum_and_cumulative_are_distinct_with_repeated_draw():
    summary = analyze_historical_matches([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 5, 6]])
    assert summary.exact_any_counts[5] == 2
    assert summary.exact_max_counts[5] == 1
    assert summary.at_least_counts[5] == 2
    assert summary.exact_max_counts[6] == 1
    assert len(summary.matching_pairs[6]) == 1


def test_real_round_ids_sort_history_and_appending_future_does_not_change_prefix():
    tickets = [[8, 5, 4, 3, 2, 1], [6, 5, 4, 3, 2, 1], [7, 5, 4, 3, 2, 1]]
    summary = analyze_historical_matches(tickets, [440, 4, 258])
    assert summary.round_ids == (4, 258, 440)
    assert summary.has_explicit_round_ids
    assert summary.max_matches.tolist() == [-1, 5, 5]
    short = analyze_historical_matches(tickets[1:], [4, 258])
    np.testing.assert_array_equal(summary.max_matches[:2], short.max_matches)
    assert summary.numbers.tolist()[0] == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("tickets", [[], [[1, 2, 3, 4, 5, 6]]])
def test_no_comparison_does_not_become_a_six_match_exclusion(tickets):
    summary = analyze_historical_matches(tickets)
    assert summary.comparable_draws == 0
    assert summary.exact_max_counts == dict.fromkeys(range(7), 0)
    assert summary.percentages("exact_max", "comparable") == dict.fromkeys(range(7), 0.0)
    assert select_match_threshold(summary.percentages("exact_max"), 1.0) == 7


@pytest.mark.parametrize("round_ids", [[4], [4, 4], [4, 0], [4, True], [4, "258"]])
def test_invalid_round_ids_are_rejected(round_ids):
    with pytest.raises(ValueError):
        analyze_historical_matches([[1, 2, 3, 4, 5, 6]] * 2, round_ids)


@pytest.mark.parametrize(
    "tickets",
    [
        [[1, 2, 3, 4, 5]],
        [[1, 2, 3, 4, 5, 46]],
        [[0, 2, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5, 5]],
        [[1.0, 2, 3, 4, 5, 6]],
        [[True] * 6],
        [[True, 2, 3, 4, 5, 6]],
        [[np.bool_(True), 2, 3, 4, 5, 6]],
        [1, 2, 3, 4, 5, 6],
        None,
        ["1,2,3,4,5,x"],
        ["1,2,3,4,5,6", [1, 2, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5, 6], [1, 2]],
    ],
)
def test_invalid_ticket_inputs_are_rejected(tickets):
    with pytest.raises(ValueError):
        normalize_tickets(tickets)


def test_string_tickets_are_sorted_and_empty_array_is_supported():
    assert normalize_tickets(["6, 5,4,3,2,1"]).tolist() == [[1, 2, 3, 4, 5, 6]]
    assert normalize_tickets(np.empty((0, 6), dtype=int)).shape == (0, 6)


@pytest.mark.parametrize("minimum", [1, 3, 6])
def test_candidate_lookup_equals_set_oracle_in_small_batches(minimum):
    history = sample_tickets(20260905, 43)
    candidates = np.vstack([sample_tickets(20260906, 513), history[:5], [1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45]])
    index = HistoricalMatchIndex(history)
    expected = np.maximum(minimum - 1, set_maximum(candidates, history))
    np.testing.assert_array_equal(index.maximum_matches(candidates, minimum, batch_size=31), expected)
    assert index.lookup_bytes < 10_000_000


def test_candidate_pass_masks_and_disabled_rule_equal_set_oracle():
    history = sample_tickets(124, 12)
    candidates = np.vstack([history, sample_tickets(120, 90)])
    index = HistoricalMatchIndex(history)
    expected = set_maximum(candidates, history)
    for cutoff in range(3, 8):
        np.testing.assert_array_equal(index.passes(candidates, cutoff), expected < cutoff)
    assert index.passes([], 7).size == 0


def test_incremental_index_includes_draw_only_after_add_draw():
    history = sample_tickets(572, 8)
    candidates = np.vstack([history, sample_tickets(732, 30)])
    index = HistoricalMatchIndex([])
    for end in range(len(history) + 1):
        expected = set_maximum(candidates, history[:end])
        np.testing.assert_array_equal(index.maximum_matches(candidates, minimum=1), expected)
        assert index.history_count == end
        if end < len(history):
            ticket = history[end] if end % 2 else ",".join(map(str, history[end]))
            index.add_draw(ticket)


@pytest.mark.parametrize(
    "kwargs",
    [{"minimum": 0}, {"minimum": 7}, {"minimum": True}, {"batch_size": 0}, {"batch_size": 1.5}, {"batch_size": True}],
)
def test_lookup_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        HistoricalMatchIndex([]).maximum_matches([], **kwargs)


@pytest.mark.parametrize("cutoff", [2, 8, 5.5, True])
def test_passes_rejects_invalid_threshold(cutoff):
    with pytest.raises(ValueError):
        HistoricalMatchIndex([]).passes([], cutoff)


def test_cumulative_cutoff_does_not_select_an_individually_rare_but_broad_event():
    exact = {0: 0, 1: 0, 2: 0, 3: 98.6, 4: 0, 5: 0.7, 6: 0.7}
    cumulative = cumulative_match_percentages(exact)
    assert cumulative[5] == pytest.approx(1.4)
    assert select_match_threshold(exact, 1.0) == 6
    assert select_match_threshold(exact, 0.5) == 7
    assert select_match_threshold({"3": 98, "6": 2}, 1.0) == 7
    assert select_match_threshold({3: 100}, 0) == 4


@pytest.mark.parametrize(
    "distribution",
    [
        {7: 1},
        {"bad": 1},
        {True: 1},
        {3.5: 1},
        {3: -1},
        {3: float("nan")},
        {3: float("inf")},
        {3: 101},
        {3: True},
        {3: 1, "3": 1},
    ],
)
def test_invalid_distributions_are_rejected(distribution):
    with pytest.raises(ValueError):
        cumulative_match_percentages(distribution)


@pytest.mark.parametrize("cutoff", [-1, 101, float("nan"), float("inf"), True, "1"])
def test_invalid_occurrence_cutoffs_are_rejected(cutoff):
    with pytest.raises(ValueError):
        select_match_threshold({3: 100}, cutoff)


def test_summary_rejects_unknown_percentage_modes():
    summary = analyze_historical_matches([])
    with pytest.raises(ValueError):
        summary.percentages("pairs")
    with pytest.raises(ValueError):
        summary.percentages(denominator="random1000")


def test_log_records_actual_matching_rounds_and_both_denominators(caplog):
    summary = analyze_historical_matches(["6,5,4,3,2,1", "7,5,4,3,2,1"], [4, 258])
    with caplog.at_level(logging.INFO):
        log_match_analysis(summary)
    assert "4회차 ↔ 258회차" in caplog.text
    assert "공통 번호: 1, 2, 3, 4, 5" in caplog.text
    assert "전체 2회, 과거 비교 가능 1회" in caplog.text
    assert "전체 회차 대비 50.000000%, 비교 가능 회차 대비 100.000000%" in caplog.text
    assert "후행 회차 1회, 비교 쌍 1쌍" in caplog.text
    assert "랜덤" not in caplog.text


def test_string_only_adaptive_caller_reports_positions_without_fabricating_rounds(caplog):
    engine = engine_without_runtime()
    with caplog.at_level(logging.INFO):
        distribution = engine._analyze_match(["1,2,3,4,5,6", "1,2,3,4,5,7"])
    assert distribution[5] == 50
    assert "실제 회차 ID 미제공" in caplog.text
    assert "입력 1번 ↔ 입력 2번" in caplog.text
    assert "1회차 ↔ 2회차" not in caplog.text


def test_adaptive_criterion_uses_cumulative_rate_and_allows_no_exclusion():
    engine = engine_without_runtime()
    engine.analyze_patterns(["1,2,3,4,5,6", "1,2,3,4,5,7"], round_ids=[4, 258])
    engine.pattern_statistics["match"] = {3: 98.6, 5: 0.7, 6: 0.7}
    criterion = engine.generate_dynamic_criteria()["match"]
    assert criterion["max_match"] == 6
    assert criterion["cumulative_distribution"][5] == pytest.approx(1.4)
    assert criterion["occurrence_basis"] == "chronological_maximum_all_draws"
    engine.probability_threshold = 0.5
    assert engine.generate_dynamic_criteria()["match"]["max_match"] == 7
    with pytest.raises(ValueError):
        engine.analyze_patterns([])


def test_disabled_match_passes_exact_previous_winner_without_reading_database():
    class NoReads:
        def __getattr__(self, name):
            raise AssertionError("Disabled Match must not read history")

    tickets = ["1,2,3,4,5,6", "2,3,4,5,6,7"]
    match = MatchFilter(NoReads(), {"max_match": 7})
    assert match.apply_filter(tickets, 200) == tickets
    assert LottoValidator.validate_filter_criteria({"max_match": 7}, LottoConstants.FilterTypes.MATCH)
    exact_match = MatchFilter(SimpleNamespace(get_winning_numbers_before=lambda _: tickets[:1]), {"max_match": 6})
    assert exact_match.apply_filter(tickets, 200) == tickets[1:]
    np.testing.assert_array_equal(MatchFilter._process_chunk(tickets, np.array([[1, 2, 3, 4, 5, 6]]), 7), tickets)


@pytest.mark.parametrize("cutoff", [True, -1, 8, 1.5])
def test_legacy_match_validation_rejects_invalid_thresholds(cutoff):
    with pytest.raises(ValueError):
        MatchFilter(None, {"max_match": cutoff})
    with pytest.raises(ValueError):
        LottoValidator.validate_filter_criteria({"max_match": cutoff}, LottoConstants.FilterTypes.MATCH)


def test_history_reader_preserves_real_ids_and_excludes_future_rows():
    records = [(440, "1,2,3,4,5,8", ""), (4, "1,2,3,4,5,6", ""), (258, "1,2,3,4,5,7", "")]
    engine = engine_without_runtime(SimpleNamespace(get_all_numbers=lambda: records))
    numbers, identifiers = engine.get_history_for_analysis(258)
    assert identifiers == [4, 258]
    assert numbers == [records[1][1], records[2][1]]


def test_history_reader_fallback_does_not_invent_round_ids_or_ignore_cutoff():
    tickets = ["1,2,3,4,5,6"]
    engine = engine_without_runtime(SimpleNamespace(get_all_winning_numbers=lambda: tickets))
    assert engine.get_history_for_analysis() == (tickets, None)
    with pytest.raises(ValueError):
        engine.get_history_for_analysis(10)
    calls = []
    engine.db_manager = SimpleNamespace(get_winning_numbers_before=lambda cutoff: calls.append(cutoff) or tickets)
    assert engine.get_history_for_analysis(10) == (tickets, None)
    assert calls == [11]


def test_integrated_probability_analysis_passes_real_round_ids(caplog):
    records = [(440, "1,2,3,4,5,8", ""), (4, "1,2,3,4,5,6", ""), (258, "1,2,3,4,5,7", "")]
    engine = engine_without_runtime(SimpleNamespace(get_all_numbers=lambda: records))
    engine.probability_threshold = 0
    manager = object.__new__(IntegratedFilterManager)
    manager.adaptive_filter = engine
    with caplog.at_level(logging.INFO):
        assert manager._apply_probability_filter(258)
    assert engine.match_analysis.round_ids == (4, 258)
    assert "4회차 ↔ 258회차" in caplog.text
    assert "440회차" not in caplog.text


def test_integrated_match_log_labels_follow_actual_cumulative_criterion(caplog):
    manager = object.__new__(IntegratedFilterManager)
    manager.probability_threshold = 1.0
    with caplog.at_level(logging.INFO):
        manager._log_pattern_statistics({"match": {3: 98.6, 5: 0.7, 6: 0.7}})
    assert "최대 5개: 0.700000% [유지]" in caplog.text
    assert "최대 6개: 0.700000% [제외]" in caplog.text
