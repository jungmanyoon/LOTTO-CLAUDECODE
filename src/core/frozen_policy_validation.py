"""Confirm an already selected exclusion policy on a later prior-only window.

The confirmation window never supplies new conditions or changes individual
conditions. The caller can apply the entire policy after a pass or use no
exclusions after a failure. Observed confirmation is not a future guarantee.
"""

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.discrete_filter_conditions import _history_digest, _integer, _prior_history
from src.core.rolling_zero_loss_policy import _predicate, _prior_run_arrays


def validate_frozen_policy(clauses, prior_rows, *, target_round, window=30, target_percent=95):
    """Evaluate the fixed clause OR on ``window`` draws preceding the target.

    Every clause must have been selected strictly before the first confirmation
    draw. The supplied history must contain every draw from 1 through target-1.
    Features and exact-run contexts use that entire causal history, including
    draws before the confirmation window. Inputs are never mutated.

    The declared training cutoffs establish the API boundary; the caller must
    additionally retain its issuance-time policy hashes to prove actual timing.
    """
    target = _integer(target_round, "target_round", 2)
    width = _integer(window, "window")
    retention = _integer(target_percent, "target_percent")
    if retention > 100:
        raise ValueError("target_percent must be between 1 and 100")
    if not isinstance(clauses, (list, tuple)):
        raise ValueError("Clauses must be a list or tuple")
    parsed, _ = _prior_history(prior_rows, target)
    rounds = [number for number, _ in parsed]
    if rounds != list(range(1, target)):
        raise ValueError("Confirmation requires complete prior history without gaps from draw 1")
    if width > len(parsed):
        raise ValueError("Confirmation window exceeds the available prior history")
    first = target - width
    for clause in clauses:
        if not isinstance(clause, dict):
            raise ValueError("Each clause must be a dictionary")
        if _integer(clause.get("train_until"), "clause train_until") >= first:
            raise ValueError("Frozen clauses must be selected before the first confirmation draw")

    joint = np.zeros(width, dtype=bool)
    details = []
    if clauses:
        observations, known, _, _ = catalog_api._history_features(parsed)
        # Reuse the catalogue's feature, operator, boundary, ID and context
        # validation. This frame validates arrays only; it is never scored.
        validation_frame = {
            "round": first,
            "values": observations,
            "availability": {name: True for name in observations},
            "current_runs": {name: [None, 0] for name in observations},
        }
        catalog_api._validate(validation_frame, clauses)
        run_features = {row["feature"] for row in clauses if row.get("context") is not None}
        runs = {name: _prior_run_arrays(observations[name], known[name], rounds) for name in run_features}
        for index, clause in enumerate(clauses):
            name = clause["feature"]
            opportunities = np.asarray(known[name], dtype=bool)
            context = clause.get("context")
            if context is not None:
                values, lengths = runs[name]
                opportunities = opportunities & (values == context["value"]) & (lengths == context["length"])
            events = opportunities & _predicate(np.asarray(observations[name]), clause["op"], clause["value"])
            selected = events[-width:]
            joint |= selected
            lost = int(np.count_nonzero(selected))
            denominator = int(np.count_nonzero(opportunities[-width:]))
            details.append(
                {
                    "condition_index": index,
                    "id": clause["id"],
                    "train_until": int(clause["train_until"]),
                    "lost": lost,
                    "opportunities": denominator,
                    "loss_rounds": [number for number, hit in zip(rounds[-width:], selected) if hit],
                    "window_loss_percent": 100 * lost / width,
                    "conditional_loss_percent": 100 * lost / denominator if denominator else None,
                }
            )
    lost = int(np.count_nonzero(joint))
    cap = width * (100 - retention) // 100
    return {
        "target_round": target,
        "target_percent": retention,
        "window": width,
        "validation_start": first,
        "validation_end": target - 1,
        "history_count": len(parsed),
        "history_sha256": _history_digest(parsed),
        "condition_ids": [clause["id"] for clause in clauses],
        "clauses": details,
        "zero_opportunity_condition_ids": [row["id"] for row in details if row["opportunities"] == 0],
        "joint_lost": lost,
        "joint_retained": width - lost,
        "joint_retained_percent": 100 * (width - lost) / width,
        "loss_cap": cap,
        "loss_rounds": [number for number, hit in zip(rounds[-width:], joint) if hit],
        "passed": lost <= cap,
        "all_or_nothing": True,
        "condition_selection_changed": False,
        "future_preservation_guaranteed": False,
        "interpretation": "Observed OR loss of the unchanged earlier policy; no target outcome used",
    }
