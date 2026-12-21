"""Deterministic triple coverage among candidates that already passed filters.

The greedy objective is the number of newly covered three-number subsets;
original rank breaks ties. Coverage is a portfolio distribution proxy, not an
expected-prize increase or a joint winning probability. No target labels,
historical draws, external models, or number-repeat caps enter this selector.
"""

from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np


_TRIPLE_POSITIONS = np.asarray(list(combinations(range(6), 3)), dtype=np.intp)
_CHOOSE_2 = np.asarray([comb(number, 2) for number in range(45)], dtype=np.int32)
_CHOOSE_3 = np.asarray([comb(number, 3) for number in range(45)], dtype=np.int32)
_TRIPLE_UNIVERSE = comb(45, 3)


def _validate(candidates, base_order, budget):
    if isinstance(budget, (bool, np.bool_)) or not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(candidates, np.ndarray):
        try:
            candidates = [list(row) for row in candidates]
        except TypeError as error:
            raise ValueError("Candidates must be an N by 6 integer array") from error
        if any(isinstance(number, (bool, np.bool_)) for row in candidates for number in row):
            raise ValueError("Candidate numbers must be integers, not booleans")
        if not candidates:
            candidates = np.empty((0, 6), dtype=np.uint8)
    try:
        array = np.asarray(candidates)
    except (TypeError, ValueError) as error:
        raise ValueError("Candidates must be an N by 6 integer array") from error
    if array.ndim != 2 or array.shape[1] != 6 or array.dtype.kind not in "iu":
        raise ValueError("Candidates must be an N by 6 integer array")
    if np.any((array < 1) | (array > 45)):
        raise ValueError("Candidate numbers must be within 1..45")
    numbers = np.ascontiguousarray(np.sort(array, axis=1), dtype=np.uint8)
    if np.any(numbers[:, 1:] == numbers[:, :-1]):
        raise ValueError("Each candidate must contain six distinct numbers")
    if len(np.unique(numbers.view(np.dtype((np.void, 6))).ravel())) != len(numbers):
        raise ValueError("Candidates must not contain duplicate combinations")
    if not isinstance(base_order, np.ndarray):
        try:
            base_order = list(base_order)
        except TypeError as error:
            raise ValueError("base_order must be a full candidate-index permutation") from error
        if any(isinstance(value, (bool, np.bool_)) for value in base_order):
            raise ValueError("base_order indices must be integers, not booleans")
        if not base_order:
            base_order = np.empty(0, dtype=np.int32)
    order = np.asarray(base_order)
    if order.shape != (len(numbers),) or order.dtype.kind not in "iu":
        raise ValueError("base_order must be a full candidate-index permutation")
    if not np.array_equal(np.sort(order), np.arange(len(numbers))):
        raise ValueError("base_order must be a full candidate-index permutation")
    if budget > len(numbers):
        raise ValueError(f"Requested {budget} tickets, but only {len(numbers)} filtered candidates are available")
    return numbers, order.astype(np.int32, copy=False), int(budget)


def _triple_codes(numbers):
    """Dense combinatorial IDs in 0..14189 for sorted triples from 1..45."""
    zero_based = numbers.astype(np.int16) - 1
    first = zero_based[:, _TRIPLE_POSITIONS[:, 0]]
    second = zero_based[:, _TRIPLE_POSITIONS[:, 1]]
    third = zero_based[:, _TRIPLE_POSITIONS[:, 2]]
    return (first + _CHOOSE_2[second] + _CHOOSE_3[third]).astype(np.uint16)


def select_portfolio(candidates, base_order, *, budget=1000):
    """Return original row indices and JSON-serializable coverage diagnostics.

    ``base_order`` is a permutation of all candidate row indices, best first.
    Every greedy step maximizes newly covered triples; equal gains prefer the
    earlier base rank. Inputs are not modified. Fewer candidates than ``budget``
    raises explicitly; budget zero returns an empty portfolio.

    An inverted triple index updates each candidate/triple incidence at most
    once. Selection scans N small integer gains per ticket, giving roughly
    O(20*N log(20*N) + N*budget) work and O(20*N) memory. The intended candidate
    reservoir is about 30,000 rows. The greedy result is not a global optimum.
    """
    numbers, order, budget = _validate(candidates, base_order, budget)
    count = len(numbers)
    triples = _triple_codes(numbers[order])
    flattened = triples.ravel()
    histogram = np.bincount(flattened, minlength=_TRIPLE_UNIVERSE)
    offsets = np.empty(_TRIPLE_UNIVERSE + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(histogram, out=offsets[1:])
    # Each inverted entry identifies the candidate's position in base_order.
    inverted = np.argsort(flattened, kind="stable").astype(np.int32) // 20
    gains = np.full(count, 20, dtype=np.int16)
    covered = np.zeros(_TRIPLE_UNIVERSE, dtype=bool)
    selected_ranks = np.empty(budget, dtype=np.int32)
    marginal_gains = np.empty(budget, dtype=np.int16)
    for position in range(budget):
        best = int(np.argmax(gains))
        fresh = triples[best][~covered[triples[best]]]
        marginal_gains[position] = len(fresh)
        selected_ranks[position] = best
        if len(fresh):
            affected = np.concatenate([inverted[slice(offsets[value], offsets[value + 1])] for value in fresh])
            # A candidate can share several newly covered triples; add.at must
            # accumulate repeated indices instead of subtracting only once.
            np.add.at(gains, affected, -1)
            covered[fresh] = True
        gains[best] = -1
    selected = order[selected_ranks].copy()
    exposures = np.bincount(numbers[selected].ravel(), minlength=46)[1:]
    unique_triples = int(covered.sum())
    rank_triples = int(len(np.unique(triples[:budget])))
    metadata = {
        "method": "greedy_unique_triples",
        "candidate_count": count,
        "requested_budget": budget,
        "selected_count": len(selected),
        "subset_size": 3,
        "possible_triples": _TRIPLE_UNIVERSE,
        "candidate_unique_triples": int(np.count_nonzero(histogram)),
        "unique_triples": unique_triples,
        "triple_coverage_fraction": unique_triples / _TRIPLE_UNIVERSE,
        "rank_only_unique_triples": rank_triples,
        "unique_triple_difference_from_rank_only": unique_triples - rank_triples,
        "marginal_new_triples": marginal_gains.astype(int).tolist(),
        "number_exposure_counts": exposures.astype(int).tolist(),
        "used_number_count": int(np.count_nonzero(exposures)),
        "minimum_number_exposure": int(exposures.min()),
        "maximum_number_exposure": int(exposures.max()),
        "mean_base_rank": float(selected_ranks.mean()) if budget else None,
        "worst_base_rank": int(selected_ranks.max()) if budget else None,
        "base_rank_indexing": "zero_based",
        "tie_break": "earliest_base_order_position",
        "interpretation": "Distinct triple coverage is a portfolio distribution proxy; "
        "not a winning probability, expected-prize increase, or global optimum.",
    }
    return selected, metadata
