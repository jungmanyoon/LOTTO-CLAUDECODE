"""Choose exclusions under joint historical-loss and candidate-removal budgets.

Preservation targets set simultaneous budgets on observed OR unions. They do not
guarantee future retention, and a candidate sample is not the full combination
universe. The greedy search is maximal with respect to feasible single additions,
not a proof of globally maximum removal.
"""

from numbers import Integral

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.discrete_filter_conditions import _history_digest, _prior_history
from src.core.rolling_zero_loss_policy import _predicate, _prior_run_arrays, _windows
from src.core.zero_loss_filter_policy import select_zero_loss


POPCOUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def historical_masks(catalog, prior_rows, windows=(30, 60, 90, 120, 200)):
    """Extract full-reference features once, then return recent winner masks.

    Exact-run opportunities use the state immediately before each historical
    observation, including context preceding the left edge of every window.
    """
    select_zero_loss(catalog)  # Evidence and complete inventory validation only.
    parsed, target = _prior_history(prior_rows, catalog["round_num"])
    if (
        catalog["history_count"] != len(parsed)
        or catalog["history_sha256"] != _history_digest(parsed)
        or catalog["train_until"] != target - 1
        or "calibration_window" in catalog
    ):
        raise ValueError("Catalogue must use exactly this complete strictly prior reference history")
    selected_windows = _windows(windows, len(parsed))
    maximum = max(selected_windows)
    observations, known, _, _ = catalog_api._history_features(parsed)
    rounds = [number for number, _ in parsed]
    repeated = {row["feature"] for row in catalog["conditions"] if row.get("context") is not None}
    runs = {name: _prior_run_arrays(observations[name], known[name], rounds) for name in repeated}
    count = len(catalog["conditions"])
    winners = np.zeros((count, maximum), dtype=bool)
    opportunities = np.zeros((count, len(selected_windows)), dtype=np.int64)
    for index, condition in enumerate(catalog["conditions"]):
        feature = condition["feature"]
        available = np.asarray(known[feature], dtype=bool)
        context = condition.get("context")
        if context is not None:
            prior_values, prior_lengths = runs[feature]
            available = available & (prior_values == context["value"]) & (prior_lengths == context["length"])
        hits = available & _predicate(np.asarray(observations[feature]), condition["op"], condition["value"])
        winners[index] = hits[-maximum:]
        opportunities[index] = [int(np.count_nonzero(available[-window:])) for window in selected_windows]
    return {
        "winner_masks": winners,
        "opportunities": opportunities,
        "window_rounds": rounds[-maximum:],
        "windows": selected_windows,
        "condition_ids": [row["id"] for row in catalog["conditions"]],
        "train_until": target - 1,
        "round_num": target,
        "reference_history_count": len(parsed),
        "reference_history_sha256": catalog["history_sha256"],
        "interpretation": "Strictly prior historical condition events; no target or future draw used",
    }


def _validate(candidate_masks, historical, target_percent, n_candidates):
    count = _integer(n_candidates, "n_candidates", 1)
    target = _integer(target_percent, "target_percent", 1)
    if target > 100:
        raise ValueError("Preservation target must be an integer from 1 to 100")
    packed = np.asarray(candidate_masks)
    if packed.ndim != 2 or packed.dtype != np.uint8 or packed.shape[1] != (count + 7) // 8:
        raise ValueError("Candidate masks must be uint8 conditions-by-packed-candidates with the declared width")
    remainder = count % 8
    if remainder and np.any(packed[:, -1] & np.uint8(255 ^ ((1 << remainder) - 1))):
        raise ValueError("Candidate padding bits must be zero")
    if not isinstance(historical, dict):
        raise ValueError("Historical masks and metadata must be a dictionary")
    rounds = historical.get("window_rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Historical window round identifiers are required")
    rounds = [_integer(number, "historical round", 1) for number in rounds]
    if any(left >= right for left, right in zip(rounds, rounds[1:])):
        raise ValueError("Historical round identifiers must be strictly increasing")
    windows = _windows(historical.get("windows"), len(rounds))
    if max(windows) != len(rounds):
        raise ValueError("Winner-mask width must equal the largest declared observation window")
    if "train_until" in historical and _integer(historical["train_until"], "history cutoff", 1) != rounds[-1]:
        raise ValueError("Historical masks have an inconsistent evidence cutoff")
    if "round_num" in historical and _integer(historical["round_num"], "target round", 2) != rounds[-1] + 1:
        raise ValueError("Historical masks include target/future evidence")
    winners, opportunities = np.asarray(historical.get("winner_masks")), np.asarray(historical.get("opportunities"))
    if winners.dtype != np.bool_ or winners.shape != (len(packed), len(rounds)):
        raise ValueError("Winner masks must be boolean conditions-by-historical-observations")
    if opportunities.shape != (len(packed), len(windows)) or opportunities.dtype.kind not in "iu":
        raise ValueError("Opportunities must be integer conditions-by-windows")
    losses = np.asarray([winners[:, -window:].sum(axis=1) for window in windows], dtype=np.int64).T
    if np.any(opportunities < 0) or np.any(opportunities > np.asarray(windows)) or np.any(losses > opportunities):
        raise ValueError("Require 0 <= observed losses <= opportunities <= window size")
    identifiers = historical.get("condition_ids")
    if identifiers is not None and (
        not isinstance(identifiers, list)
        or len(identifiers) != len(packed)
        or any(not isinstance(item, str) or not item for item in identifiers)
        or len(set(identifiers)) != len(identifiers)
    ):
        raise ValueError("Historical condition IDs must uniquely align with candidate-mask rows")
    return packed, winners, opportunities, losses, windows, target, count


def select_policy(candidate_masks, historical, target_percent=95, *, n_candidates, candidate_removal_cap=None):
    """Greedily maximize additional removal while every joint budget holds.

    All conditions are considered. Eligibility requires a positive observed
    opportunity in every window and individually feasible nonempty removal.
    Ties use the lowest original condition index; no percentage grid, family
    quota, mandatory baseline or implicit exclusion is applied. By default a
    separate candidate-removal regularizer uses the target percentage. An
    explicit candidate cap replaces that regularizer without changing any
    historical preservation budget (for example N-1000 to reserve 1000 tickets).
    """
    packed, winners, opportunities, single_losses, windows, target, count = _validate(
        candidate_masks, historical, target_percent, n_candidates
    )
    if candidate_removal_cap is None:
        removal_cap = count * (100 - target) // 100
        cap_source = "target_regularizer"
    else:
        removal_cap = _integer(candidate_removal_cap, "candidate_removal_cap")
        if removal_cap >= count:
            raise ValueError("Explicit candidate removal cap must leave at least one candidate")
        cap_source = "explicit"
    loss_caps = np.asarray([window * (100 - target) // 100 for window in windows], dtype=np.int64)
    single_removed = POPCOUNT[packed].sum(axis=1, dtype=np.int64)
    known = np.all(opportunities > 0, axis=1)
    nonempty = single_removed > 0
    candidate_feasible = single_removed <= removal_cap
    history_feasible = np.all(single_losses <= loss_caps, axis=1)
    eligible = np.flatnonzero(known & nonempty & candidate_feasible & history_feasible)
    candidate_pool, winner_pool = packed[eligible], winners[eligible]
    joint = np.zeros(packed.shape[1], dtype=np.uint8)
    joint_winners = np.zeros(winners.shape[1], dtype=bool)
    removed, selected, steps = 0, [], []
    joint_losses = np.zeros(len(windows), dtype=np.int64)
    evaluations = 0
    while len(eligible):
        gains = POPCOUNT[candidate_pool & ~joint].sum(axis=1, dtype=np.int64)
        possible = np.flatnonzero((gains > 0) & (removed + gains <= removal_cap))
        if not len(possible):
            break
        joined_winners = winner_pool[possible] | joint_winners
        losses = np.asarray([joined_winners[:, -window:].sum(axis=1) for window in windows], dtype=np.int64).T
        evaluations += len(possible)
        feasible = np.flatnonzero(np.all(losses <= loss_caps, axis=1))
        if not len(feasible):
            break
        # eligible and possible preserve original catalogue order; argmax's
        # first tie is consequently deterministic even for duplicate masks.
        row = int(feasible[np.argmax(gains[possible[feasible]])])
        position = int(possible[row])
        index, gain = int(eligible[position]), int(gains[position])
        joint |= candidate_pool[position]
        joint_winners |= winner_pool[position]
        removed += gain
        joint_losses = losses[row]
        selected.append(index)
        steps.append(
            {
                "step": len(selected),
                "condition_index": index,
                "additional_removed": gain,
                "removed": removed,
                "window_losses": joint_losses.astype(int).tolist(),
            }
        )
    # Recompute from final ORs, independently of accumulated marginal counts.
    actual_removed = int(POPCOUNT[joint].sum(dtype=np.int64))
    actual_losses = np.asarray([np.count_nonzero(joint_winners[-window:]) for window in windows], dtype=np.int64)
    if actual_removed != removed or not np.array_equal(actual_losses, joint_losses):
        raise RuntimeError("Accumulated contribution counts differ from their final OR masks")
    if removed > removal_cap or np.any(actual_losses > loss_caps):
        raise RuntimeError("Final joint policy violates a declared preservation budget")
    return {
        "selected_indices": selected,
        "union_mask": joint,
        "winner_union_mask": joint_winners,
        "removed": removed,
        "remaining": count - removed,
        "removal_cap": removal_cap,
        "removal_cap_source": cap_source,
        "window_losses": actual_losses.astype(int).tolist(),
        "window_loss_caps": loss_caps.astype(int).tolist(),
        "windows": windows,
        "target_percent": target,
        "steps": steps,
        "eligible_indices": eligible.astype(int).tolist(),
        "condition_count": len(packed),
        "joint_feasibility_evaluations": evaluations,
        "rejection_counts": {
            "unknown_in_any_window": int(np.count_nonzero(~known)),
            "zero_removal_after_known": int(np.count_nonzero(known & ~nonempty)),
            "single_candidate_cap_after_known_nonempty": int(np.count_nonzero(known & nonempty & ~candidate_feasible)),
            "single_history_cap_after_candidate_eligibility": int(
                np.count_nonzero(known & nonempty & candidate_feasible & ~history_feasible)
            ),
        },
        "optimality": "greedy maximal feasible; not global optimum",
        "maximality_scope": "No remaining eligible condition can add candidate removal within every OR budget",
        "candidate_scope": "The supplied candidate set only; not an exact guarantee for the full combination universe",
        "future_preservation_guaranteed": False,
        "tie_break": "Maximum additional removal, then lowest original condition index",
        "bitorder": "little",
    }
