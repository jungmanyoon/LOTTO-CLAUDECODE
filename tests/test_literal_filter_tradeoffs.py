"""Exact-union and exhaustive Pareto checks on independently enumerated inputs."""

from itertools import combinations

import numpy as np
import pytest

from src.core.literal_filter_tradeoffs import (
    LiteralPolicy,
    enumerate_policies,
    frontier_representatives,
    pareto_frontier,
    pool_counts,
    rejected_mask,
    summarize_policies,
)


def longest(ticket):
    maximum = current = 1
    for left, right in zip(ticket, ticket[1:]):
        current = current + 1 if right == left + 1 else 1
        maximum = max(maximum, current)
    return maximum


def test_every_policy_matches_independent_ticket_enumeration():
    tickets = list(combinations(range(1, 10), 6))
    histories = [{1, 2, 3, 4, 5, 6}, {2, 3, 5, 6, 8, 9}]
    features = [
        (max(len(set(ticket) & past) for past in histories), longest(ticket), sum(x % 2 for x in ticket))
        for ticket in tickets
    ]
    hist = np.zeros((7, 7, 7), dtype=np.int64)
    for feature in features:
        hist[feature] += 1
    policies = enumerate_policies()
    assert len(policies) == len({policy.identifier for policy in policies}) == 2048
    actual = pool_counts(hist, policies)
    for policy, count in zip(policies, actual):
        expected = sum(
            (policy.match_ge is not None and match >= policy.match_ge)
            or (policy.run_ge is not None and run >= policy.run_ge)
            or odd in policy.odd_values
            for match, run, odd in features
        )
        assert count == expected


def test_union_does_not_double_count_and_off_means_no_hidden_baseline():
    hist = np.zeros((7, 7, 7), dtype=np.int64)
    hist[6, 6, 3], hist[5, 4, 6], hist[4, 2, 2] = 1, 3, 8
    policies = [LiteralPolicy(), LiteralPolicy(5), LiteralPolicy(None, 4), LiteralPolicy(5, 4)]
    assert pool_counts(hist, policies) == [0, 4, 4, 4]
    rows = [
        {"round": 1, "max_prior_match": -1, "longest_run": 6, "odd_count": 3},
        {"round": 2, "max_prior_match": 5, "longest_run": 4, "odd_count": 6},
    ]
    result = summarize_policies(hist, rows, policies)
    assert result[0]["winner_lost"] == 0
    assert result[1]["lost_rounds"] == [2]
    assert result[3]["lost_rounds"] == [1, 2]


def test_pareto_matches_quadratic_definition_and_preserves_ties():
    rng = np.random.default_rng(8123)
    rows = [
        {
            "id": str(index),
            "winner_lost": int(rng.integers(0, 10)),
            "candidate_removed": int(rng.integers(0, 20)),
            "eligible_nonempty_pool": index != 0,
            "condition_count": index % 3,
        }
        for index in range(150)
    ]
    eligible = [row for row in rows if row["eligible_nonempty_pool"]]
    expected = {
        row["id"]
        for row in eligible
        if not any(
            other["winner_lost"] <= row["winner_lost"]
            and other["candidate_removed"] >= row["candidate_removed"]
            and (other["winner_lost"] < row["winner_lost"] or other["candidate_removed"] > row["candidate_removed"])
            for other in eligible
        )
    }
    assert {row["id"] for row in pareto_frontier(rows)} == expected
    representatives = frontier_representatives(rows)
    assert len(representatives) == len(
        {(row["winner_lost"], row["candidate_removed"]) for row in pareto_frontier(rows)}
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"match_ge": True},
        {"match_ge": 3},
        {"run_ge": 4.0},
        {"run_ge": 7},
        {"odd_bits": -1},
        {"odd_bits": 128},
        {"odd_bits": True},
    ],
)
def test_policy_validation(kwargs):
    with pytest.raises(ValueError):
        LiteralPolicy(**kwargs)


@pytest.mark.parametrize(
    "arrays",
    [([1.0], [1], [1]), ([1], [1, 2], [1]), ([-2], [1], [1]), ([7], [1], [1]), ([1], [7], [1]), ([1], [1], [-1])],
)
def test_feature_validation(arrays):
    with pytest.raises(ValueError):
        rejected_mask(LiteralPolicy(), *arrays)


@pytest.mark.parametrize("hist", [np.zeros((6, 7, 7), dtype=int), np.zeros((7, 7, 7)), -np.ones((7, 7, 7), dtype=int)])
def test_histogram_validation(hist):
    with pytest.raises(ValueError):
        pool_counts(hist, [])


def test_historical_window_validation():
    hist = np.ones((7, 7, 7), dtype=np.int64)
    row = {"round": 1, "max_prior_match": -1, "longest_run": 1, "odd_count": 2}
    for rows in ([], [row, row]):
        with pytest.raises(ValueError):
            summarize_policies(hist, rows)
    with pytest.raises(ValueError):
        summarize_policies(hist * 0, [row])
    assert len(summarize_policies(hist, [row])) == 2048


@pytest.mark.parametrize(
    "field,value",
    [
        ("round", True),
        ("round", 0),
        ("round", 1.5),
        ("max_prior_match", 4.9),
        ("longest_run", 4.9),
        ("odd_count", False),
    ],
)
def test_historical_payload_is_not_silently_coerced(field, value):
    row = {"round": 1, "max_prior_match": -1, "longest_run": 1, "odd_count": 2}
    row[field] = value
    with pytest.raises(ValueError):
        summarize_policies(np.ones((7, 7, 7), dtype=np.int64), [row])
