"""Exact portfolio prize events, independent combinatorial reference checks."""

import math
from itertools import combinations

import numpy as np
import pytest

from src.core.prize_probability import (
    SINGLE_TICKET_WINNING_DRAW_COUNT,
    TOTAL_DRAW_COUNT,
    portfolio_probability,
    random_distinct_probability,
    single_ticket_prize_probability,
)


pytestmark = pytest.mark.unit


def disjoint_tickets(count):
    return [list(range(6 * index + 1, 6 * index + 7)) for index in range(count)]


def pair_joint_winning_count(shared, min_matches=3):
    """Independently sum draws from shared, exclusive, and outside numbers."""
    count = 0
    exclusive, outside = 6 - shared, 33 + shared
    for common in range(shared + 1):
        for first in range(exclusive + 1):
            for second in range(exclusive + 1):
                rest = 6 - common - first - second
                if common + first >= min_matches and common + second >= min_matches and 0 <= rest <= outside:
                    count += (
                        math.comb(shared, common)
                        * math.comb(exclusive, first)
                        * math.comb(exclusive, second)
                        * math.comb(outside, rest)
                    )
    return count


def test_single_ticket_and_empty_portfolio():
    assert TOTAL_DRAW_COUNT == 8_145_060
    assert SINGLE_TICKET_WINNING_DRAW_COUNT == 194_130
    result = portfolio_probability([[1, 2, 3, 4, 5, 6]])
    assert result["winning_draw_count"] == 194_130
    assert result["probability"] == single_ticket_prize_probability()
    assert result["random_distinct_probability"] == pytest.approx(result["probability"])
    empty = portfolio_probability([])
    assert empty["probability"] == empty["random_distinct_probability"] == empty["union_upper_bound"] == 0


@pytest.mark.parametrize("count", [2, 5, 7])
def test_disjoint_portfolio_exact_pair_correction(count):
    result = portfolio_probability(disjoint_tickets(count))
    expected = count * 194_130 - math.comb(count, 2) * 400
    assert result["winning_draw_count"] == expected
    assert result["probability"] == expected / TOTAL_DRAW_COUNT
    assert result["method"] == "disjoint_closed_form"
    assert result["random_distinct_probability"] < result["probability"] < result["union_upper_bound"]


@pytest.mark.parametrize("shared", range(1, 6))
def test_overlapping_pair_matches_independent_combinatorial_count(shared):
    first = [1, 2, 3, 4, 5, 6]
    second = list(range(1, shared + 1)) + list(range(7, 13 - shared))
    result = portfolio_probability([first, second])
    assert result["winning_draw_count"] == 2 * 194_130 - pair_joint_winning_count(shared)
    assert result["method"] == "membership_dynamic_programming"


def test_duplicates_share_one_event_but_baseline_keeps_purchase_budget():
    ticket = [1, 2, 3, 4, 5, 6]
    result = portfolio_probability([ticket, list(reversed(ticket)), ticket])
    assert result["ticket_count"] == 3
    assert result["unique_ticket_count"] == 1
    assert result["duplicate_count"] == 2
    assert result["probability"] == single_ticket_prize_probability()
    assert result["random_distinct_probability"] == random_distinct_probability(3)
    assert result["unique_ticket_union_upper_bound"] == result["probability"]


@pytest.mark.parametrize("count", [1, 2, 5, 7])
def test_disjoint_four_plus_attains_global_union_upper_bound(count):
    result = portfolio_probability(disjoint_tickets(count), min_matches=4)
    assert result["winning_draw_count"] == count * 11_350
    assert result["probability"] == pytest.approx(result["union_upper_bound"])
    assert result["probability"] == pytest.approx(count * single_ticket_prize_probability(4))
    assert result["random_distinct_probability"] == random_distinct_probability(count, 4)


@pytest.mark.parametrize("shared", range(1, 6))
def test_overlapping_pair_four_plus_matches_combinatorial_count(shared):
    first = [1, 2, 3, 4, 5, 6]
    second = list(range(1, shared + 1)) + list(range(7, 13 - shared))
    result = portfolio_probability([first, second], min_matches=4)
    assert result["winning_draw_count"] == 2 * 11_350 - pair_joint_winning_count(shared, 4)


def test_random_baseline_is_without_replacement():
    for count in [0, 1, 2, 5, 10]:
        # Python's integer combinations give an independent exact reference.
        numerator = math.comb(TOTAL_DRAW_COUNT, count) - math.comb(TOTAL_DRAW_COUNT - 194_130, count)
        expected = numerator / math.comb(TOTAL_DRAW_COUNT, count)
        assert random_distinct_probability(count) == pytest.approx(expected, rel=1e-13)
    assert random_distinct_probability(TOTAL_DRAW_COUNT) == 1
    assert random_distinct_probability(TOTAL_DRAW_COUNT - 194_130) == 1


def test_grouped_count_is_invariant_to_number_relabeling_and_ticket_order():
    tickets = [
        [1, 2, 3, 4, 5, 6],
        [1, 2, 7, 8, 9, 10],
        [3, 7, 11, 12, 13, 14],
        [4, 8, 11, 15, 16, 17],
        [5, 9, 12, 15, 18, 19],
    ]
    relabeled = [[46 - number for number in ticket] for ticket in reversed(tickets)]
    original = portfolio_probability(tickets)
    changed = portfolio_probability(relabeled)
    assert original["winning_draw_count"] == changed["winning_draw_count"]
    assert single_ticket_prize_probability() <= original["probability"] <= original["union_upper_bound"]


@pytest.mark.parametrize("min_matches", [3, 4])
def test_five_overlapping_tickets_match_direct_weighted_enumeration(min_matches):
    tickets = [set(range(1, 7)), set(range(4, 10)), set(range(7, 13)), {1, 3, 5, 7, 9, 11}, {2, 4, 6, 8, 10, 12}]
    # All ticket numbers lie in 1..12. Enumerate those drawn numbers directly;
    # choose any remaining drawn numbers from the 33 outside the portfolio.
    expected = 0
    for inside_count in range(7):
        for inside in combinations(range(1, 13), inside_count):
            if any(len(ticket.intersection(inside)) >= min_matches for ticket in tickets):
                expected += math.comb(33, 6 - inside_count)
    actual = portfolio_probability(tickets, min_matches=min_matches)
    assert actual["winning_draw_count"] == expected


@pytest.mark.parametrize(
    "ticket", [[1, 1, 2, 3, 4, 5], [0, 2, 3, 4, 5, 6], [1, 2, 3], [1.5, 2, 3, 4, 5, 6], [True, 2, 3, 4, 5, 6], "123456"]
)
def test_invalid_tickets_are_rejected(ticket):
    with pytest.raises(ValueError):
        portfolio_probability([ticket])


def test_numpy_integer_tickets_and_size_validation():
    assert portfolio_probability(np.array([[1, 2, 3, 4, 5, 6]], dtype=np.int16))["winning_draw_count"] == 194_130
    with pytest.raises(ValueError):
        portfolio_probability([[1, 2, 3, 4, 5, last] for last in range(6, 17)])
    for invalid in [True, -1, 1.5, TOTAL_DRAW_COUNT + 1]:
        with pytest.raises(ValueError):
            random_distinct_probability(invalid)
    for invalid in [True, 2, 5, 3.0]:
        with pytest.raises(ValueError):
            portfolio_probability([], min_matches=invalid)
