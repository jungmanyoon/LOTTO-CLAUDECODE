"""Regression tests for sampled selection and exact issued-ticket exclusion."""
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.diversity_selector import DiversitySelector
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor


pytestmark = pytest.mark.unit


def disjoint_pool():
    return [tuple(range(start, start + 6)) for start in range(1, 37, 6)]


def test_sampling_reads_only_candidates_and_preserves_existing_selection():
    rng = np.random.RandomState(104)
    rows = np.array([np.sort(rng.choice(np.arange(1, 46), 6, replace=False)) for _ in range(80)])

    class CountingPool:
        def __init__(self):
            self.reads = []

        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            self.reads.append(index)
            return rows[index]

    pool = CountingPool()
    selected = DiversitySelector(number_weights=np.linspace(0.6, 1.4, 45)).select(
        pool, quality=np.linspace(-3, 2, len(rows)), candidate_sample=45, seed=42, local_search_iters=20
    )
    # Captured from the previous selector on this deterministic, unique pool.
    assert selected == [
        (16, 24, 33, 41, 42, 43),
        (2, 29, 31, 37, 38, 45),
        (15, 18, 19, 27, 28, 40),
        (10, 14, 29, 30, 35, 36),
        (2, 5, 20, 25, 26, 34),
    ]
    assert len(pool.reads) == len(set(pool.reads)) == 45


def test_saturated_triples_do_not_allow_issued_tickets():
    pool = disjoint_pool()
    saturated = {(a - 1) * 2025 + (b - 1) * 45 + c - 1 for a, b, c in combinations(range(1, 46), 3)}
    selector = DiversitySelector()
    previous = selector.select(pool, prior_triples=saturated)
    selected = selector.select(pool, prior_triples=saturated, excluded_tickets=previous)
    assert len(previous) == 5
    assert selected == [pool[-1]]
    assert not set(previous).intersection(selected)


def test_duplicate_rows_and_reordered_tickets_are_selected_only_once():
    first, second = disjoint_pool()[:2]
    pool = [first, tuple(reversed(first)), ",".join(map(str, first)), second, second]
    assert DiversitySelector().select(pool, num_tickets=5) == [first, second]
    assert DiversitySelector().select(pool, excluded_tickets=[tuple(reversed(first))]) == [second]


def test_excluded_sample_is_refilled_from_remaining_pool():
    pool = disjoint_pool()
    sampled = np.random.RandomState(42).choice(len(pool), 2, replace=False)
    excluded = [pool[index] for index in sampled]
    selected = DiversitySelector().select(pool, num_tickets=3, candidate_sample=2, excluded_tickets=excluded)
    assert len(selected) == len(set(selected)) == 3
    assert not set(selected).intersection(excluded)
    assert set(selected).issubset(pool)


def test_exhausted_pool_returns_empty():
    pool = disjoint_pool()
    assert DiversitySelector().select(pool, excluded_tickets=pool, candidate_sample=2) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_tickets": -1},
        {"num_tickets": 1.5},
        {"num_tickets": True},
        {"candidate_sample": 0},
        {"local_search_iters": -1},
        {"quality": [1.0]},
        {"quality": [np.nan] * 6},
    ],
)
def test_invalid_selection_sizes_and_quality_raise(kwargs):
    with pytest.raises(ValueError):
        DiversitySelector().select(disjoint_pool(), **kwargs)


@pytest.mark.parametrize("weights", [np.ones(44), np.ones((45, 1)), np.full(45, np.inf)])
def test_invalid_number_weights_raise(weights):
    with pytest.raises(ValueError, match="45 finite"):
        DiversitySelector(number_weights=weights)


@pytest.mark.parametrize("ticket", [(1, 2, 3), (1, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 46)])
def test_invalid_ticket_shape_or_numbers_raise(ticket):
    with pytest.raises(ValueError, match="six distinct"):
        DiversitySelector().select([ticket])


@pytest.mark.parametrize("global_cover", ["0", "1"])
def test_predictor_excludes_prior_tickets_even_when_global_cover_is_disabled(monkeypatch, global_cover):
    monkeypatch.setenv("LOTTO_GLOBAL_COVER", global_cover)
    pool = disjoint_pool()
    predictor = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: []), target_K=len(pool))
    predictor._pool_combos = np.asarray(pool, dtype=np.uint8)
    predictor._pool_quality = np.zeros(len(pool), dtype=np.float32)
    # Corrupt historical records must not remove the valid issued-ticket guard.
    prior = pool[:5] + [(1, 2), None]
    predictions = predictor.predict(prior_tickets=prior)
    assert [tuple(prediction["numbers"]) for prediction in predictions] == [pool[-1]]


def test_predictor_zero_tickets_does_not_build_pool():
    predictor = ExtremenessPoolPredictor(None, target_K=6)
    assert predictor.predict(num_sets=0) == []
    with pytest.raises(ValueError, match="num_sets"):
        predictor.predict(num_sets=-1)


def weighted_overlap_pool():
    """Weighted number coverage favors a shared number despite a disjoint alternative."""
    pool = [
        (1, 2, 3, 4, 5, 6),
        (1, 7, 8, 9, 10, 11),
        (12, 13, 14, 15, 16, 17),
        (18, 19, 20, 21, 22, 23),
        (24, 25, 26, 27, 28, 29),
        (30, 31, 32, 33, 34, 35),
    ]
    weights = np.full(45, 0.51)
    weights[:11] = 1.49
    return pool, weights


def test_exact_prize_objective_replaces_lower_chance_weighted_portfolio():
    from src.core.prize_probability import portfolio_probability

    pool, weights = weighted_overlap_pool()
    selector = DiversitySelector(number_weights=weights)
    previous = selector.select(pool, seed=42)
    assert len({number for ticket in previous for number in ticket}) == 29

    tickets, summary = selector.select_prize_portfolio(pool, seed=42)
    assert len(tickets) == len(previous) == 5
    assert len({number for ticket in tickets for number in ticket}) == 30
    assert set(tickets).issubset(pool)
    assert summary["winning_draw_count"] > portfolio_probability(previous)["winning_draw_count"]
    assert summary["probability"] > summary["previous_probability"]
    assert summary["improvement_vs_previous"] > 0
    assert summary["scope"] == "current_batch"
    assert summary["four_plus"]["probability"] == summary["four_plus"]["union_upper_bound"]


def test_already_disjoint_prize_selection_does_not_repeat_search(monkeypatch):
    calls = []
    original = DiversitySelector.select

    def record_call(self, *args, **kwargs):
        calls.append(kwargs.get("num_tickets"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DiversitySelector, "select", record_call)
    tickets, summary = DiversitySelector().select_prize_portfolio(disjoint_pool())
    assert len(tickets) == 5
    assert calls == [5]
    assert summary["improvement_vs_previous"] == 0
    assert summary["selection"] == "existing_weighted_selection"


def test_impossible_disjoint_alternative_keeps_original_budget_and_probability():
    from src.core.prize_probability import portfolio_probability

    pool, weights = weighted_overlap_pool()
    excluded = [pool[-1]]
    selector = DiversitySelector(number_weights=weights)
    previous = selector.select(pool, excluded_tickets=excluded)
    tickets, summary = selector.select_prize_portfolio(pool, excluded_tickets=excluded)
    assert tickets == previous
    assert len(tickets) == 5
    assert not set(tickets).intersection(excluded)
    assert summary["probability"] == portfolio_probability(previous)["probability"]
    assert summary["improvement_vs_previous"] == 0


def test_large_batches_keep_existing_selection_without_exact_metadata():
    pool, weights = weighted_overlap_pool()
    selector = DiversitySelector(number_weights=weights)
    previous = selector.select(pool, num_tickets=8)
    tickets, summary = selector.select_prize_portfolio(pool, num_tickets=8)
    assert tickets == previous
    assert summary is None


def test_predictor_reports_exact_current_batch_chance_separately_from_typicality():
    from src.core.prize_probability import portfolio_probability

    pool = disjoint_pool()
    predictor = ExtremenessPoolPredictor(SimpleNamespace(get_all_numbers=lambda: []), target_K=len(pool))
    predictor._pool_combos = np.asarray(pool, dtype=np.uint8)
    predictor._pool_quality = np.zeros(len(pool), dtype=np.float32)
    predictions = predictor.predict(num_sets=5)
    summary = predictions[0]["portfolio_probability"]
    assert summary["ticket_count"] == 5
    expected = portfolio_probability([pred["numbers"] for pred in predictions])
    assert summary["probability"] == expected["probability"]
    assert summary["random_distinct_probability"] < summary["probability"] <= summary["union_upper_bound"]
    assert all(pred["confidence"] == 0.5 for pred in predictions)
