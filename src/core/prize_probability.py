"""Exact chance that a ticket portfolio reaches a 3+ or 4+ hit threshold in 6/45.

These are probabilities under a uniform winning draw, not learned forecasts.
They measure a portfolio's actual prize event, including overlap between tickets.
The calculation reads no historical draws and performs no Monte Carlo sampling.
"""

import math
from collections import Counter
from numbers import Integral
from typing import Iterable, Sequence

import numpy as np


TOTAL_DRAW_COUNT = math.comb(45, 6)
SINGLE_TICKET_WINNING_DRAW_COUNT = sum(math.comb(6, hits) * math.comb(39, 6 - hits) for hits in range(3, 7))
SINGLE_TICKET_FOUR_PLUS_DRAW_COUNT = sum(math.comb(6, hits) * math.comb(39, 6 - hits) for hits in range(4, 7))
MAX_DISTINCT_TICKETS = 10


def _single_ticket_draw_count(min_matches: int) -> int:
    if isinstance(min_matches, bool) or not isinstance(min_matches, Integral) or min_matches not in (3, 4):
        raise ValueError("min_matches must be either 3 or 4")
    return SINGLE_TICKET_WINNING_DRAW_COUNT if min_matches == 3 else SINGLE_TICKET_FOUR_PLUS_DRAW_COUNT


def single_ticket_prize_probability(min_matches: int = 3) -> float:
    """Probability of at least min_matches hits for one valid ticket."""
    return _single_ticket_draw_count(min_matches) / TOTAL_DRAW_COUNT


def random_distinct_probability(ticket_count: int, min_matches: int = 3) -> float:
    """Same-budget baseline for uniformly sampled, distinct ticket combinations.

    Exactly 1 - C(N-W, k) / C(N, k), evaluated as a stable floating-point
    product; N=C(45,6), and W counts tickets meeting the chosen hit threshold.
    This baseline averages over random portfolios, not independent ticket wins.
    """
    winning_count = _single_ticket_draw_count(min_matches)
    if isinstance(ticket_count, bool) or not isinstance(ticket_count, Integral):
        raise ValueError("ticket_count must be an integer")
    if not 0 <= ticket_count <= TOTAL_DRAW_COUNT:
        raise ValueError("ticket_count must be between zero and C(45, 6)")
    if ticket_count > TOTAL_DRAW_COUNT - winning_count:
        return 1.0
    log_no_prize = 0.0
    for index in range(int(ticket_count)):
        log_no_prize += math.log1p(-winning_count / (TOTAL_DRAW_COUNT - index))
        # At this point the complement rounds to one in double precision.
        if log_no_prize < -40.0:
            return 1.0
    return -math.expm1(log_no_prize) if ticket_count else 0.0


def _canonical_ticket(ticket: Sequence[int]) -> tuple:
    try:
        values = tuple(ticket)
    except TypeError as exc:
        raise ValueError("Each ticket must contain six distinct integers in 1..45") from exc
    if (
        len(values) != 6
        or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) for value in values)
        or any(not 1 <= value <= 45 for value in values)
        or len(set(values)) != 6
    ):
        raise ValueError("Each ticket must contain six distinct integers in 1..45")
    return tuple(sorted(int(value) for value in values))


def _count_nonwinning_draws(tickets: Sequence[tuple], min_matches: int) -> int:
    """Count six-number draws below the hit threshold on every unique ticket.

    Numbers in the same ticket-membership group are interchangeable. A state
    records total numbers drawn (0..6) and each ticket's hits (base min_matches).
    Choosing r numbers from a group contributes C(group_size,r) possibilities.
    Disallowing a hit count reaching the threshold counts the complement event.
    For five tickets this requires only 7 * 3**5 integer states, not 8M draws.
    """
    number_memberships = [0] * 45
    for ticket_index, ticket in enumerate(tickets):
        for number in ticket:
            number_memberships[number - 1] |= 1 << ticket_index
    groups = Counter(number_memberships)
    powers = [min_matches**index for index in range(len(tickets))]
    state_codes = np.arange(min_matches ** len(tickets), dtype=np.int64)
    dp = np.zeros((7, len(state_codes)), dtype=np.int64)
    dp[0, 0] = 1
    for membership, group_size in sorted(groups.items()):
        following = dp.copy()  # Choose no numbers from this group.
        if membership:
            member_powers = [power for index, power in enumerate(powers) if membership & (1 << index)]
            capacity = np.minimum.reduce(
                [min_matches - 1 - (state_codes // power) % min_matches for power in member_powers]
            )
            increment = sum(member_powers)
            max_picks = min(group_size, min_matches - 1)
        else:
            capacity = np.full(len(state_codes), 6, dtype=np.int64)
            increment = 0
            max_picks = min(group_size, 6)
        for picks in range(1, max_picks + 1):
            valid_codes = state_codes[capacity >= picks]
            target_codes = valid_codes + picks * increment
            following[picks:, target_codes] += dp[: 7 - picks, valid_codes] * math.comb(group_size, picks)
        dp = following
    return int(dp[6].sum())


def portfolio_probability(tickets: Iterable[Sequence[int]], min_matches: int = 3) -> dict:
    """Return exact P(at least one ticket meets the 3+ or 4+ hit threshold).

    Duplicate tickets have identical prize events and do not improve this chance.
    The random-distinct baseline and union upper bound use the original ticket
    count, keeping the spending budget equal even when duplicates are supplied.
    Up to ten distinct tickets are supported to bound memory and runtime.

    For disjoint tickets, at most two can win in the same six-number draw.
    Each pair wins together in C(6,3)**2=400 draws, making inclusion-exclusion
    terminate after pairs. For 4+ hits no pair of disjoint tickets can both win,
    so their probability reaches the global union upper bound for that budget.
    Disjointness is not claimed globally optimal for 3+ hits. Other portfolios
    use exact grouped-membership dynamic programming.
    """
    single_winning_count = _single_ticket_draw_count(min_matches)
    canonical = [_canonical_ticket(ticket) for ticket in tickets]
    unique = sorted(set(canonical))
    ticket_count, unique_count = len(canonical), len(unique)
    if unique_count > MAX_DISTINCT_TICKETS:
        raise ValueError(f"Exact evaluation supports at most {MAX_DISTINCT_TICKETS} distinct tickets")
    if ticket_count > TOTAL_DRAW_COUNT:
        raise ValueError("Ticket count exceeds the available distinct-ticket baseline")

    if not unique:
        winning_count, method = 0, "empty"
    elif len(set().union(*map(set, unique))) == 6 * unique_count:
        correction = math.comb(unique_count, 2) * 400 if min_matches == 3 else 0
        winning_count = unique_count * single_winning_count - correction
        method = "disjoint_closed_form"
    else:
        winning_count = TOTAL_DRAW_COUNT - _count_nonwinning_draws(unique, min_matches)
        method = "membership_dynamic_programming"
    probability = winning_count / TOTAL_DRAW_COUNT
    per_ticket = single_ticket_prize_probability(min_matches)
    return {
        "ticket_count": ticket_count,
        "min_matches": int(min_matches),
        "unique_ticket_count": unique_count,
        "duplicate_count": ticket_count - unique_count,
        "winning_draw_count": winning_count,
        "total_draw_count": TOTAL_DRAW_COUNT,
        "probability": probability,
        "per_ticket_probability": per_ticket,
        "random_distinct_probability": random_distinct_probability(ticket_count, min_matches),
        "union_upper_bound": min(ticket_count * single_winning_count / TOTAL_DRAW_COUNT, 1.0),
        "unique_ticket_union_upper_bound": min(unique_count * single_winning_count / TOTAL_DRAW_COUNT, 1.0),
        "method": method,
    }
