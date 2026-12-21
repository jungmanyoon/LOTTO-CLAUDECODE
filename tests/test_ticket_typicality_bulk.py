"""Bulk typicality must exactly preserve the former equality-scan percentiles."""

from itertools import combinations, islice
from math import comb

import numpy as np
import pytest

from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor, TOTAL_COMBINATIONS


def old_typicality(pool, quality, tickets):
    """Pre-optimization behavior, deliberately independent of rank lookup."""
    if pool is None or quality is None:
        return [0.5] * len(tickets)
    sorted_quality = np.sort(quality)
    result = []
    for ticket in tickets:
        query = np.array(sorted(int(number) for number in ticket), dtype=pool.dtype)
        matches = np.where((pool == query).all(axis=1))[0]
        result.append(
            float(np.searchsorted(sorted_quality, quality[matches[0]]) / max(len(sorted_quality), 1))
            if len(matches)
            else 0.5
        )
    return result


def predictor(pool, quality):
    model = ExtremenessPoolPredictor.__new__(ExtremenessPoolPredictor)
    model._pool_combos = pool
    model._pool_quality = quality
    return model


def prefix_count_rank(ticket):
    """Enumerate each smaller possible prefix, then count its legal completions."""
    result, previous = 0, 0
    for position, number in enumerate(ticket):
        for smaller in range(previous + 1, int(number)):
            result += comb(45 - smaller, 5 - position)
        previous = int(number)
    return result


def test_lexicographic_ranks_match_enumerated_first_ten_thousand_combinations():
    tickets = np.array(list(islice(combinations(range(1, 46), 6), 10000)), dtype=np.int8)
    actual = ExtremenessPoolPredictor._lexicographic_ticket_ranks(tickets)
    assert actual.dtype == np.int32
    np.testing.assert_array_equal(actual, np.arange(len(tickets)))


def test_ranks_match_independent_prefix_count_oracle_across_the_full_range():
    rng = np.random.default_rng(57189)
    tickets = np.array([sorted(rng.choice(np.arange(1, 46), size=6, replace=False)) for _ in range(1000)])
    tickets = np.vstack(([1, 2, 3, 4, 5, 6], tickets, [40, 41, 42, 43, 44, 45]))
    actual = ExtremenessPoolPredictor._lexicographic_ticket_ranks(tickets)
    np.testing.assert_array_equal(actual, [prefix_count_rank(ticket) for ticket in tickets])
    assert actual[0] == 0 and actual[-1] == TOTAL_COMBINATIONS - 1


@pytest.mark.parametrize(
    "invalid",
    [
        [[0, 2, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5, 46]],
        [[1, 2, 3, 4, 5, 5]],
        [[2, 1, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5]],
    ],
)
def test_noncanonical_pool_does_not_use_rank_lookup(invalid):
    assert ExtremenessPoolPredictor._lexicographic_ticket_ranks(np.asarray(invalid)) is None


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint8])
def test_thousand_queries_exactly_match_old_scanner_with_duplicates_ties_and_missing_tickets(shuffle, dtype):
    rng = np.random.default_rng(69827)
    all_tickets = np.array(list(combinations(range(1, 13), 6)), dtype=dtype)
    pool = np.concatenate((all_tickets[::3], all_tickets[::9], [[40, 41, 42, 43, 44, 45]]))
    pool = pool.astype(dtype)
    if shuffle:
        rng.shuffle(pool)
    quality = rng.integers(-5, 6, size=len(pool)).astype(np.float32)
    selected = rng.integers(0, len(all_tickets), size=1000)
    queries = [all_tickets[index, ::-1].tolist() for index in selected]
    queries[0] = [45, 44, 43, 42, 41, 40]
    queries[1] = [34, 35, 36, 37, 38, 39]
    actual = predictor(pool, quality)._ticket_typicality(queries)
    assert actual == old_typicality(pool, quality, queries)


def test_stable_lookup_uses_first_duplicate_quality_in_the_original_pool():
    low = [1, 2, 3, 4, 5, 6]
    high = [40, 41, 42, 43, 44, 45]
    pool = np.array([high, low, high, low], dtype=np.int8)
    quality = np.array([0.8, -1.2, -5.0, 3.0], dtype=np.float32)
    queries = [high, low] * 8
    actual = predictor(pool, quality)._ticket_typicality(queries)
    assert actual == old_typicality(pool, quality, queries)
    assert actual[:2] == [0.5, 0.25]


@pytest.mark.parametrize("dtype", [np.int16, np.float32])
def test_noncanonical_pool_preserves_equality_matching_fallback(dtype):
    pool = np.array([[1, 1, 2, 3, 4, 5], [6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]], dtype=dtype)
    quality = np.array([0.25, -1.0, 1.0], dtype=np.float32)
    queries = [[5, 4, 3, 2, 1, 1], [1, 2, 3, 4, 5, 6], [1]] * 4
    assert predictor(pool, quality)._ticket_typicality(queries) == old_typicality(pool, quality, queries)


def test_sparse_invalid_queries_preserve_the_previous_membership_behavior():
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = np.linspace(-2, 2, len(pool), dtype=np.float32)
    queries = pool[:10].tolist() + [[0, 1, 2, 3, 4, 5], [1, 1, 2, 3, 4, 5], [1], [1, 2, 3, 4, 5, 46]]
    assert predictor(pool, quality)._ticket_typicality(queries) == old_typicality(pool, quality, queries)


def test_incompatible_query_shape_still_raises_instead_of_silently_coercing():
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = np.zeros(len(pool), dtype=np.float32)
    queries = pool[:8].tolist() + [[1, 2, 3]]
    with pytest.raises(ValueError):
        old_typicality(pool, quality, queries)
    with pytest.raises(ValueError):
        predictor(pool, quality)._ticket_typicality(queries)


def test_in_place_pool_and_quality_changes_are_not_hidden_by_cached_lookup():
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = np.arange(len(pool), dtype=np.float32)
    model = predictor(pool, quality)
    queries = pool[:20].tolist()
    assert model._ticket_typicality(queries) == old_typicality(pool, quality, queries)
    pool[[0, -1]] = pool[[-1, 0]]
    quality[:] = quality[::-1]
    assert model._ticket_typicality(queries) == old_typicality(pool, quality, queries)


def test_generator_queries_and_list_quality_remain_compatible():
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = list(range(len(pool)))
    queries = pool[:20].tolist()
    assert predictor(pool, quality)._ticket_typicality(iter(queries)) == old_typicality(pool, quality, queries)


def test_nan_and_infinite_quality_ordering_is_unchanged():
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = np.resize(np.array([float("-inf"), -1.0, 0.0, float("inf"), float("nan")]), len(pool))
    queries = pool[:20].tolist()
    assert predictor(pool, quality)._ticket_typicality(queries) == old_typicality(pool, quality, queries)


def test_small_batch_keeps_the_existing_scanner(monkeypatch):
    pool = np.array(list(combinations(range(1, 10), 6)), dtype=np.int8)
    quality = np.arange(len(pool), dtype=np.float32)
    model = predictor(pool, quality)

    def forbidden_ranking(*args):
        raise AssertionError("Small batches should preserve the scan path")

    monkeypatch.setattr(model, "_lexicographic_ticket_ranks", forbidden_ranking)
    assert model._ticket_typicality(pool[:5]) == old_typicality(pool, quality, pool[:5])


@pytest.mark.parametrize("pool,quality", [(None, None), (np.empty((0, 6), dtype=np.int8), np.array([]))])
def test_missing_or_empty_pool_returns_neutral_typicality(pool, quality):
    queries = [[1, 2, 3, 4, 5, 6]] * 10
    assert predictor(pool, quality)._ticket_typicality(queries) == [0.5] * len(queries)
