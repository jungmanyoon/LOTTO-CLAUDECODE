"""Exact tradeoffs for literal match, consecutive-number and parity filters.

No other exclusion is implicit. Each of 2,048 policies is evaluated, and
Pareto selection uses candidate removal and the union of winning-draw losses.
Historical frequencies are measurements, never future probability estimates.
"""

from dataclasses import dataclass
from itertools import product
from numbers import Integral

import numpy as np


LIMITS = (None, 6, 5, 4)


@dataclass(frozen=True)
class LiteralPolicy:
    """Reject match/run >= limit, or any explicitly listed odd count."""

    match_ge: object = None
    run_ge: object = None
    odd_bits: int = 0

    def __post_init__(self):
        for value in (self.match_ge, self.run_ge):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, Integral) or value not in LIMITS
            ):
                raise ValueError("Match and run thresholds must be None, 6, 5 or 4")
        if isinstance(self.odd_bits, bool) or not isinstance(self.odd_bits, Integral) or not 0 <= self.odd_bits < 128:
            raise ValueError("odd_bits must encode a subset of counts 0..6")

    @property
    def identifier(self):
        return f"match_{self.match_ge or 'off'}__run_{self.run_ge or 'off'}__odd_{self.odd_bits}"

    @property
    def odd_values(self):
        return [value for value in range(7) if self.odd_bits & (1 << value)]

    @property
    def complexity(self):
        return int(self.match_ge is not None) + int(self.run_ge is not None) + len(self.odd_values)

    def to_dict(self):
        return {
            "id": self.identifier,
            "match_ge": self.match_ge,
            "run_ge": self.run_ge,
            "odd_values": self.odd_values,
            "odd_bits": int(self.odd_bits),
            "condition_count": self.complexity,
        }


def enumerate_policies():
    return [LiteralPolicy(match, run, bits) for match, run, bits in product(LIMITS, LIMITS, range(128))]


def rejected_mask(policy, matches, longest_runs, odd_counts):
    arrays = [np.asarray(values) for values in (matches, longest_runs, odd_counts)]
    if any(values.dtype.kind not in "iu" for values in arrays):
        raise ValueError("Feature arrays must contain integers")
    if len({values.shape for values in arrays}) != 1:
        raise ValueError("Feature arrays must have matching shapes")
    if np.any((arrays[0] < -1) | (arrays[0] > 6)):
        raise ValueError("Match counts must be -1 (no history) or 0..6")
    if np.any((arrays[1] < 0) | (arrays[1] > 6)) or np.any((arrays[2] < 0) | (arrays[2] > 6)):
        raise ValueError("Run and odd counts must be 0..6")
    result = ((1 << arrays[2].astype(np.int64)) & policy.odd_bits) != 0
    if policy.match_ge is not None:
        result |= arrays[0] >= policy.match_ge
    if policy.run_ge is not None:
        result |= arrays[1] >= policy.run_ge
    return result


def pool_counts(histogram, policies):
    """Count exact union removals using histogram[match][longest run][odd]."""
    histogram = np.asarray(histogram)
    if histogram.shape != (7, 7, 7) or histogram.dtype.kind not in "iu" or np.any(histogram < 0):
        raise ValueError("Expected a nonnegative integer 7x7x7 joint histogram")
    coordinates = np.indices(histogram.shape)
    return [int(histogram[rejected_mask(policy, *coordinates)].sum()) for policy in policies]


def summarize_policies(histogram, historical_rows, policies=None):
    """Evaluate a caller-supplied time window without choosing a loss ceiling."""
    policies = enumerate_policies() if policies is None else list(policies)
    historical_rows = list(historical_rows)
    if not historical_rows:
        raise ValueError("A nonempty explicit historical window is required")
    rounds = [row["round"] for row in historical_rows]
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in rounds):
        raise ValueError("Round IDs must be positive integers")
    if rounds != sorted(set(rounds)):
        raise ValueError("Historical rows must have unique increasing round IDs")
    for row in historical_rows:
        for name in ("max_prior_match", "longest_run", "odd_count"):
            value = row[name]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise ValueError("Historical feature values must be integers")
    matches = np.array([row["max_prior_match"] for row in historical_rows], dtype=np.int64)
    runs = np.array([row["longest_run"] for row in historical_rows], dtype=np.int64)
    odds = np.array([row["odd_count"] for row in historical_rows], dtype=np.int64)
    removed_counts = pool_counts(histogram, policies)
    total = int(np.asarray(histogram).sum())
    if total <= 0:
        raise ValueError("Candidate universe must be nonempty")
    result = []
    for policy, removed in zip(policies, removed_counts):
        lost = rejected_mask(policy, matches, runs, odds)
        result.append(
            {
                **policy.to_dict(),
                "candidate_total": total,
                "candidate_removed": removed,
                "candidate_remaining": total - removed,
                "candidate_removed_percent": 100 * removed / total,
                "history_start": rounds[0],
                "history_end": rounds[-1],
                "historical_draws": len(rounds),
                "winner_lost": int(lost.sum()),
                "winner_retained": int((~lost).sum()),
                "winner_lost_percent": 100 * float(lost.mean()),
                "lost_rounds": [rounds[index] for index in np.flatnonzero(lost)],
                "eligible_nonempty_pool": removed < total,
            }
        )
    return result


def pareto_frontier(rows):
    """All nondominated nonempty pools, preserving equally effective policies.

    A policy is dominated when another loses no more historical winners and
    removes no fewer candidates, with at least one strict improvement.
    """
    rows = [row for row in rows if row["eligible_nonempty_pool"]]
    ordered = sorted(rows, key=lambda row: (row["winner_lost"], -row["candidate_removed"], row["id"]))
    result, best_removed, previous_loss = [], -1, None
    for row in ordered:
        loss, removed = row["winner_lost"], row["candidate_removed"]
        if removed > best_removed:
            result.append(row)
            best_removed, previous_loss = removed, loss
        elif removed == best_removed and loss == previous_loss:
            result.append(row)
    return result


def frontier_representatives(rows):
    """One simplest reproducible representative for each distinct tradeoff."""
    groups = {}
    for row in pareto_frontier(rows):
        key = (row["winner_lost"], row["candidate_removed"])
        if key not in groups or (row["condition_count"], row["id"]) < (
            groups[key]["condition_count"],
            groups[key]["id"],
        ):
            groups[key] = row
    return list(groups.values())
