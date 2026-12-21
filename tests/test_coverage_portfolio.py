"""Independent set-based greedy oracle and portfolio validation tests."""

from itertools import combinations
import json

import numpy as np
import pytest

from src.core.coverage_portfolio import _triple_codes, select_portfolio


def make_candidates(count, seed):
    rng = np.random.RandomState(seed)
    result, seen = [], set()
    while len(result) < count:
        ticket = tuple(sorted(rng.choice(np.arange(1, 46), 6, replace=False).tolist()))
        if ticket not in seen:
            seen.add(ticket)
            result.append(ticket)
    return np.asarray(result, dtype=np.int16).reshape(-1, 6)


def scalar_greedy(candidates, order, budget):
    subsets = [set(combinations(sorted(map(int, ticket)), 3)) for ticket in candidates]
    remaining = list(map(int, order))
    selected, covered, gains = [], set(), []
    for _ in range(budget):
        best = max(remaining, key=lambda index: len(subsets[index] - covered))
        gains.append(len(subsets[best] - covered))
        covered.update(subsets[best])
        selected.append(best)
        remaining.remove(best)
    return selected, covered, gains


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("budget", [1, 5, 20, 60])
def test_same_ordered_choices_as_independent_scalar_greedy(seed, budget):
    candidates = make_candidates(60, seed)
    order = np.random.RandomState(seed + 100).permutation(len(candidates))
    expected, covered, gains = scalar_greedy(candidates, order, budget)
    actual, metadata = select_portfolio(candidates, order, budget=budget)
    assert actual.tolist() == expected
    assert metadata["unique_triples"] == len(covered)
    assert metadata["marginal_new_triples"] == gains


def test_heavily_overlapping_candidates_accumulate_multiple_triple_updates():
    candidates = np.asarray([(1, 2, 3, *tail) for tail in combinations(range(4, 13), 3)], dtype=np.uint8)
    order = np.arange(len(candidates))[::-1]
    expected, covered, gains = scalar_greedy(candidates, order, 50)
    actual, metadata = select_portfolio(candidates, order, budget=50)
    assert actual.tolist() == expected
    assert metadata["unique_triples"] == len(covered)
    assert metadata["marginal_new_triples"] == gains


def test_base_order_breaks_ties_and_controls_first_choice():
    candidates = np.asarray(list(combinations(range(1, 9), 6)), dtype=np.uint8)
    order = np.arange(len(candidates))[::-1]
    actual, metadata = select_portfolio(candidates, order, budget=len(candidates))
    expected, _, _ = scalar_greedy(candidates, order, len(candidates))
    assert actual[0] == order[0]
    assert actual.tolist() == expected
    assert metadata["marginal_new_triples"][-1] == 0
    assert len(set(actual)) == len(candidates)


def test_diagnostics_match_selected_rows_and_are_json_serializable():
    candidates = make_candidates(150, 819)
    order = np.random.RandomState(76).permutation(len(candidates))
    selected, metadata = select_portfolio(candidates, order, budget=40)
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
    counts = [sum(number in candidates[index] for index in selected) for number in range(1, 46)]
    baseline = {triple for index in order[:40] for triple in combinations(sorted(candidates[index]), 3)}
    assert metadata["number_exposure_counts"] == counts
    assert sum(counts) == 40 * 6
    assert metadata["minimum_number_exposure"] == min(counts)
    assert metadata["maximum_number_exposure"] == max(counts)
    assert metadata["rank_only_unique_triples"] == len(baseline)
    assert sum(metadata["marginal_new_triples"]) == metadata["unique_triples"]
    assert all(a >= b for a, b in zip(metadata["marginal_new_triples"], metadata["marginal_new_triples"][1:]))


def test_exact_budget_and_no_outside_or_duplicate_indices_for_thousand_tickets():
    candidates = make_candidates(1500, 670)
    order = np.random.RandomState(845).permutation(len(candidates))
    first, metadata = select_portfolio(candidates, order, budget=1000)
    second, second_metadata = select_portfolio(candidates, order, budget=1000)
    assert first.dtype == np.int32 and first.shape == (1000,)
    np.testing.assert_array_equal(first, second)
    assert metadata == second_metadata
    assert len(np.unique(first)) == 1000
    assert np.all((first >= 0) & (first < len(candidates)))


def test_unsorted_numbers_and_reordered_rows_preserve_original_index_mapping():
    candidates = make_candidates(80, 191)
    order = np.random.RandomState(745).permutation(80)
    first, metadata = select_portfolio(candidates[:, ::-1], order, budget=30)
    np.testing.assert_array_equal(first, select_portfolio(candidates, order, budget=30)[0])
    perm = np.random.RandomState(189).permutation(80)
    inverse = np.argsort(perm)
    second, _ = select_portfolio(candidates[perm], inverse[order], budget=30)
    np.testing.assert_array_equal(perm[second], first)
    assert metadata["selected_count"] == 30


def test_inputs_are_unchanged_and_readonly_arrays_work():
    candidates = make_candidates(60, 191)
    order = np.arange(60)[::-1]
    before_candidates, before_order = candidates.copy(), order.copy()
    candidates.flags.writeable = False
    order.flags.writeable = False
    select_portfolio(candidates, order, budget=20)
    np.testing.assert_array_equal(candidates, before_candidates)
    np.testing.assert_array_equal(order, before_order)


@pytest.mark.parametrize("candidates,order", [([], []), ([[1, 2, 3, 4, 5, 6]], [0])])
def test_zero_budget_is_explicit_empty_result(candidates, order):
    selected, metadata = select_portfolio(candidates, order, budget=0)
    assert selected.tolist() == []
    assert metadata["unique_triples"] == 0
    assert metadata["number_exposure_counts"] == [0] * 45
    assert metadata["mean_base_rank"] is None and metadata["worst_base_rank"] is None


@pytest.mark.parametrize("budget", [-1, True, 1.5, "1", np.bool_(False)])
def test_invalid_budget_rejected(budget):
    with pytest.raises(ValueError, match="budget"):
        select_portfolio([[1, 2, 3, 4, 5, 6]], [0], budget=budget)


def test_insufficient_candidates_raise_without_lowering_budget():
    with pytest.raises(ValueError, match="only 2 filtered candidates"):
        select_portfolio([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], [0, 1], budget=3)


@pytest.mark.parametrize("order", [[0, 0], [0], [0, 2], [-1, 0], [True, 0], [0.0, 1.0], [[0, 1]], None])
def test_invalid_base_order_rejected(order):
    with pytest.raises(ValueError, match="base_order"):
        select_portfolio([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], order, budget=1)


@pytest.mark.parametrize(
    "candidates",
    [
        [[1, 2, 3, 4, 5]],
        [[1, 2, 3, 4, 5, 46]],
        [[0, 2, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5, 5]],
        [[True, 2, 3, 4, 5, 6]],
        [[1.0, 2, 3, 4, 5, 6]],
        [["1", 2, 3, 4, 5, 6]],
        [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]],
        [[1, 2, 3], [4, 5, 6, 7]],
        None,
    ],
)
def test_invalid_candidates_rejected(candidates):
    with pytest.raises(ValueError):
        select_portfolio(candidates, [0], budget=1)


def test_triple_encoding_is_injective_and_matches_independent_subset_identity():
    candidates = np.asarray(list(combinations(range(1, 11), 6)), dtype=np.uint8)
    encoded = _triple_codes(candidates)
    correspondence = {}
    for ticket, codes in zip(candidates, encoded):
        for triple, code in zip(combinations(ticket, 3), codes):
            if int(code) in correspondence:
                assert correspondence[int(code)] == tuple(triple)
            correspondence[int(code)] = tuple(triple)
    assert len(correspondence) == len(list(combinations(range(1, 11), 3)))
    assert encoded.min() >= 0 and encoded.max() < 14190
