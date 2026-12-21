"""Screen context-conditioned loss before selecting a jointly feasible OR policy.

The empirical denominator is the number of observed opportunities for a clause,
not all draws in a window. Optional one-sided Wilson bounds screen limited
support in the largest window only. These are exploratory, per-clause heuristics;
neither their assumptions nor simultaneous/future coverage are guaranteed after
searching a large, dependent catalogue. Candidate removal has no percentage cap:
the separate issuance constraint reserves ``min_tickets`` supplied candidates.
"""

import math
from numbers import Real
from statistics import NormalDist

import numpy as np

from src.core.joint_preservation_policy import POPCOUNT, _integer, _validate
from src.core.joint_preservation_policy import select_policy as select_joint_policy


def _confidence(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("confidence_level must be None or a finite number strictly between 0.5 and 1")
    if not 0.5 < value < 1:
        raise ValueError("confidence_level must be strictly between 0.5 and 1")
    return float(value)


def _wilson_upper(losses, opportunities, level):
    """One-sided score upper bound, NaN for an unobserved opportunity count."""
    denominator = np.asarray(opportunities, dtype=np.float64)
    numerator = np.asarray(losses, dtype=np.float64)
    result = np.full(denominator.shape, np.nan, dtype=np.float64)
    observed = denominator > 0
    size = denominator[observed]
    rate = numerator[observed] / size
    z_squared = NormalDist().inv_cdf(level) ** 2
    center = rate + z_squared / (2 * size)
    radius = np.sqrt(z_squared * (rate * (1 - rate) / size + z_squared / (4 * size**2)))
    result[observed] = np.minimum(1.0, (center + radius) / (1 + z_squared / size))
    return result


def select_policy(
    candidate_masks,
    historical,
    target_percent=95,
    *,
    n_candidates,
    min_tickets=1000,
    min_opportunities=1,
    confidence_level=None,
):
    """Choose all eligible families' clauses with joint observed-loss budgets.

    Every declared window must have at least ``min_opportunities`` observations
    and satisfy ``losses * 100 <= opportunities * (100 - target_percent)``.
    A confidence level additionally bounds conditional loss in the largest
    window. Ineligible rows are masked without changing catalogue indices, then
    the existing deterministic joint greedy selector maximizes feasible marginal
    removal. Original inputs and evidence remain unchanged.
    """
    packed, winners, opportunities, losses, windows, target, count = _validate(
        candidate_masks, historical, target_percent, n_candidates
    )
    tickets = _integer(min_tickets, "min_tickets", 1)
    support = _integer(min_opportunities, "min_opportunities", 1)
    level = _confidence(confidence_level)
    if tickets > count:
        raise ValueError("min_tickets cannot exceed the supplied candidate count")
    removal_cap = count - tickets
    allowed = 100 - target
    observed = np.all(opportunities > 0, axis=1)
    supported = np.all(opportunities >= support, axis=1)
    rate_ok = np.all(losses * 100 <= opportunities.astype(np.int64) * allowed, axis=1)
    largest_index = int(np.argmax(windows))
    bounds = (
        _wilson_upper(losses[:, largest_index], opportunities[:, largest_index], level) if level is not None else None
    )
    confidence_ok = bounds <= allowed / 100 if bounds is not None else np.ones(len(packed), dtype=bool)
    guarded = observed & supported & rate_ok & confidence_ok
    guarded_masks = packed.copy()
    guarded_masks[~guarded] = 0
    result = select_joint_policy(
        guarded_masks, historical, target, n_candidates=count, candidate_removal_cap=removal_cap
    )
    selected, eligible = set(result["selected_indices"]), set(result["eligible_indices"])
    identifiers = historical.get("condition_ids")
    single_removed = POPCOUNT[packed].sum(axis=1, dtype=np.int64)
    caps = np.asarray(result["window_loss_caps"], dtype=np.int64)
    decisions, rejection_counts = [], {}
    for index in range(len(packed)):
        reasons = []
        if not observed[index]:
            reasons.append("unknown_opportunity_in_window")
        if not supported[index]:
            reasons.append("insufficient_opportunities_in_window")
        if not rate_ok[index]:
            reasons.append("conditional_loss_rate_above_limit")
        if not confidence_ok[index]:
            reasons.append("conditional_upper_bound_above_limit_or_unknown")
        if single_removed[index] == 0:
            reasons.append("no_current_candidate_removal")
        if single_removed[index] > removal_cap:
            reasons.append("single_candidate_budget")
        if np.any(losses[index] > caps):
            reasons.append("single_joint_history_budget")
        if index in eligible and index not in selected:
            gain = int(POPCOUNT[packed[index] & ~result["union_mask"]].sum(dtype=np.int64))
            joined = winners[index] | result["winner_union_mask"]
            if gain == 0:
                reasons.append("already_removed_by_selected_conditions")
            elif result["removed"] + gain > removal_cap:
                reasons.append("joint_candidate_budget")
            if any(np.count_nonzero(joined[-window:]) > cap for window, cap in zip(windows, caps)):
                reasons.append("joint_history_budget")
        for reason in reasons:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        decisions.append(
            {
                "condition_index": index,
                "condition_id": identifiers[index] if identifiers is not None else None,
                "window_losses": losses[index].astype(int).tolist(),
                "window_opportunities": opportunities[index].astype(int).tolist(),
                "window_conditional_loss_percent": [
                    100 * int(lost) / int(opportunity) if opportunity else None
                    for lost, opportunity in zip(losses[index], opportunities[index])
                ],
                "conditional_upper_bound": (
                    float(bounds[index]) if bounds is not None and np.isfinite(bounds[index]) else None
                ),
                "conditional_guard_passed": bool(guarded[index]),
                "standalone_removed": int(single_removed[index]),
                "eligible": index in eligible,
                "selected": index in selected,
                "rejection_reasons": reasons,
            }
        )
    result["joint_selector_rejection_counts"] = result["rejection_counts"]
    result["rejection_counts"] = rejection_counts
    result["condition_decisions"] = decisions
    result["conditional_guard"] = {
        "allowed_conditional_loss_percent": allowed,
        "empirical_windows": windows,
        "min_opportunities_each_window": support,
        "confidence_level": level,
        "confidence_window": windows[largest_index] if level is not None else None,
        "confidence_method": "one-sided Wilson score upper bound" if level is not None else None,
        "confidence_interpretation": (
            "Exploratory per-clause heuristic assuming binomial observations; overlapping windows, dependent clauses, "
            "and selection across the catalogue do not provide simultaneous or future-preservation guarantees"
        ),
        "conditional_eligible_indices": np.flatnonzero(guarded).astype(int).tolist(),
    }
    result["min_tickets"] = tickets
    result["maximality_scope"] = (
        "No remaining condition passing the empirical conditional-rate, support, and optional confidence guards "
        "can add removal within every joint observed-loss and issuance budget"
    )
    return result
