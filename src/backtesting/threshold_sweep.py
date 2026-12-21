"""Replay predeclared empirical thresholds on one shared causal reservoir.

This reproduces calibrated ticket selection without rebuilding the full lottery
universe for every threshold. Reservoir survival is not a full-space removal
count. Labels are accepted only by ``grade_frame``, after generation is frozen.
"""

import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import time

import numpy as np

from src.core import automatic_thresholds as auto


SCHEMA_VERSION = 1
MODES = auto.MODES
_DECISION_SETTINGS = (
    "auto-step-percent",
    "auto-max-percent",
    "auto-candidate-count",
    "auto-tickets",
    "auto-seed",
    "occurrence-pattern-source",
    "occurrence-include-repeats",
    "occurrence-max-repeat-length",
)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _positive_integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _percent_tick(value, config):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Policy cutoffs must be finite numbers")
    raw = value / config["auto-step-percent"]
    if not 0 <= value <= config["auto-max-percent"] or not math.isclose(raw, round(raw), abs_tol=1e-9):
        raise ValueError("Policy cutoff is outside the declared grid")
    return int(round(raw))


def build_policies(optimization, config):
    """Freeze all common grid/mode pairs and the four original family finalists.

    With the production grid this returns 2,008 policies. No final replay labels
    or scores are read, and even originally infeasible family finalists remain.
    """
    settings = auto.validate_settings(config)
    original = optimization.get("configuration", {})
    if any(original.get(key) != settings[key] for key in _DECISION_SETTINGS):
        raise ValueError("Sweep sampling, models and rule semantics must match the frozen optimization")
    families = optimization.get("family_names")
    if not isinstance(families, list) or not families or any(not isinstance(name, str) for name in families):
        raise ValueError("Optimization must declare ordered family names")
    if len(set(families)) != len(families):
        raise ValueError("Optimization contains duplicate family names")
    train_until = _positive_integer(optimization.get("train_until"), "calibration train_until")
    maximum = int(round(settings["auto-max-percent"] / settings["auto-step-percent"]))
    policies = []

    def add(identifier, mode, style, cutoff, overrides, thresholds):
        policies.append(
            {
                "id": identifier,
                "mode": mode,
                "style": style,
                "cutoff_percent": cutoff,
                "family_overrides": dict(overrides),
                "threshold_ticks": list(thresholds),
                "family_names": list(families),
                "calibration_train_until": train_until,
            }
        )

    for mode in MODES:
        for tick in range(maximum + 1):
            add(
                f"common:{mode}:{tick:03d}",
                mode,
                "common",
                round(tick * settings["auto-step-percent"], 10),
                {},
                [tick] * len(families),
            )
    for mode in MODES:
        finalists = [
            item
            for item in optimization.get("candidates", [])
            if item.get("selection_mode") == mode and item.get("selected_style") == "per_family"
        ]
        if len(finalists) != 1:
            raise ValueError(f"Expected exactly one original per-family finalist for {mode}")
        finalist = finalists[0]
        cutoff = finalist["cutoff_percent"]
        _percent_tick(cutoff, settings)
        overrides = finalist["family_overrides"]
        if not isinstance(overrides, dict) or set(overrides) - set(families):
            raise ValueError("Family finalist refers to unknown families")
        thresholds = [_percent_tick(overrides.get(name, cutoff), settings) for name in families]
        if finalist.get("threshold_ticks") != thresholds:
            raise ValueError("Frozen family finalist ticks disagree with its declared cutoffs")
        declared = finalist.get("all_family_thresholds")
        if not isinstance(declared, dict) or set(declared) != set(families):
            raise ValueError("Frozen family finalist is missing family thresholds")
        if [_percent_tick(declared[name], settings) for name in families] != thresholds:
            raise ValueError("Frozen family threshold representations disagree")
        add(f"family:{mode}", mode, "per_family", cutoff, overrides, thresholds)
    return policies


def _past_only(rows, round_num):
    round_num = _positive_integer(round_num, "round_num")
    rows = list(rows)
    rounds = []
    # Validate every ID before touching ANY number payload. Accidental future
    # data is rejected, not silently stripped or used in a provenance checksum.
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) not in (2, 3):
            raise ValueError("History must contain (round, numbers[, date]) rows")
        number = _positive_integer(row[0], "history round")
        if number >= round_num:
            raise ValueError("Generation history contains target or future labels")
        rounds.append(number)
    if len(rounds) != len(set(rounds)):
        raise ValueError("History contains duplicate rounds")
    parsed = auto._parsed(rows)
    if parsed[-1][0] != round_num - 1:
        raise ValueError("Generation supports only the next round after the supplied history")
    return parsed


def _policy_arrays(policies, families, config, round_num):
    if not policies:
        raise ValueError("No predeclared policies")
    identifiers, thresholds, mode_indices = [], [], []
    for policy in policies:
        identifier = policy.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise ValueError("Policy IDs must be distinct nonempty strings")
        if policy.get("mode") not in MODES or policy.get("style") not in {"common", "per_family"}:
            raise ValueError("Unknown policy mode or style")
        if list(policy.get("family_names", [])) != list(families):
            raise ValueError("Policy family order differs from the activation frame")
        calibration = _positive_integer(policy.get("calibration_train_until"), "calibration train_until")
        if calibration >= round_num:
            raise ValueError("Policy calibration contains the target or future rounds")
        cutoff, overrides = policy.get("cutoff_percent"), policy.get("family_overrides")
        _percent_tick(cutoff, config)
        if not isinstance(overrides, dict) or set(overrides) - set(families):
            raise ValueError("Invalid family overrides")
        vector = [_percent_tick(overrides.get(name, cutoff), config) for name in families]
        if policy.get("threshold_ticks") != vector:
            raise ValueError("Policy tick vector disagrees with its cutoffs")
        if policy["style"] == "common" and overrides:
            raise ValueError("Common policies cannot contain family overrides")
        identifiers.append(identifier)
        thresholds.append(vector)
        mode_indices.append(MODES.index(policy["mode"]))
    return np.asarray(thresholds, dtype=np.uint16), np.asarray(mode_indices, dtype=np.uint8)


def generate_frame(rows, round_num, policies, config):
    """Generate exact ranked selections using only strictly earlier draw rows.

    ``feasible_counts`` is the issued count; ``reservoir_survivors`` is the total
    surviving reservoir count. Insufficient portfolios keep their valid prefix
    with -1 padding and are never relaxed to meet the requested budget.
    """
    started = time.perf_counter()
    settings = auto.validate_settings(config)
    parsed = _past_only(rows, round_num)
    seed, budget = settings["auto-seed"], settings["auto-tickets"]
    candidates = auto.sample_candidates(seed, round_num, settings["auto-candidate-count"])
    families, ticks = auto.family_activation_ticks(candidates, parsed, settings)
    thresholds, mode_indices = _policy_arrays(policies, families, settings, round_num)
    models = auto._models(parsed, seed)
    auto._validate_models(models, parsed)
    orders = np.asarray(
        [auto._ranking_order(candidates, mode, seed, round_num, models)[0] for mode in MODES], dtype=np.int32
    )
    selected = np.full((len(policies), budget), -1, dtype=np.int32)
    survivor_counts = np.empty(len(policies), dtype=np.int32)
    counts = np.empty(len(policies), dtype=np.int32)
    common_activation = ticks.min(axis=0)
    cache = {}
    for index, (policy, vector, mode_index) in enumerate(zip(policies, thresholds, mode_indices)):
        key = (int(mode_index), vector.tobytes())
        if key in cache:
            previous = cache[key]
            selected[index] = selected[previous]
            survivor_counts[index] = survivor_counts[previous]
            counts[index] = counts[previous]
            continue
        allowed = (
            common_activation > vector[0] if policy["style"] == "common" else np.all(ticks > vector[:, None], axis=0)
        )
        order = orders[mode_index]
        indices = order[allowed[order]][:budget]
        selected[index, : len(indices)] = indices
        survivor_counts[index], counts[index] = int(allowed.sum()), len(indices)
        cache[key] = index
    arrays = {
        "candidates": candidates,
        "family_ticks": ticks,
        "ranking_orders": orders,
        "selected_indices": selected,
        "feasible_counts": counts,
        "reservoir_survivors": survivor_counts,
        "threshold_ticks": thresholds,
        "policy_mode_indices": mode_indices,
    }
    history = [(int(number), ticket.astype(int).tolist()) for number, ticket in parsed]
    probabilities = {name: np.asarray(models[name]).tolist() for name in ("bayesian_probabilities", "ml_probabilities")}
    model_metadata = auto._model_metadata(models)
    source_files = [Path(__file__), Path(auto.__file__)]
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "round": int(round_num),
        "train_until": int(parsed[-1][0]),
        "history_count": len(parsed),
        "history_sha256": hashlib.sha256(json.dumps(history, separators=(",", ":")).encode()).hexdigest(),
        "models": model_metadata,
        "model_sha256": _digest({"metadata": model_metadata, **probabilities}),
        "family_names": list(families),
        "mode_names": list(MODES),
        "policy_ids": [policy["id"] for policy in policies],
        "policies_sha256": _digest(policies),
        "policy_count": len(policies),
        "candidate_count": len(candidates),
        "tickets_per_policy": budget,
        "seed": int(seed),
        "step_percent": settings["auto-step-percent"],
        "max_percent": settings["auto-max-percent"],
        "full_budget_policy_count": int(np.count_nonzero(counts == budget)),
        "source_identity": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "scope": "Exact calibrated reservoir selections; reservoir counts are not full-space counts",
        "labels_used": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return arrays, metadata


def _validate_frame(arrays, metadata):
    if metadata.get("schema_version") != SCHEMA_VERSION or metadata.get("labels_used") is not False:
        raise ValueError("Unsupported or noncausal frame metadata")
    count = _positive_integer(metadata.get("candidate_count"), "candidate_count")
    budget = _positive_integer(metadata.get("tickets_per_policy"), "tickets_per_policy")
    policies = _positive_integer(metadata.get("policy_count"), "policy_count")
    families = len(metadata.get("family_names", []))
    if not families or metadata.get("mode_names") != list(MODES):
        raise ValueError("Invalid frame family/mode metadata")
    identifiers = metadata.get("policy_ids", [])
    if len(identifiers) != policies or len(set(identifiers)) != policies:
        raise ValueError("Invalid frame policy IDs")
    shapes = {
        "candidates": ((count, 6), np.uint8),
        "family_ticks": ((families, count), np.uint16),
        "ranking_orders": ((len(MODES), count), np.int32),
        "selected_indices": ((policies, budget), np.int32),
        "feasible_counts": ((policies,), np.int32),
        "reservoir_survivors": ((policies,), np.int32),
        "threshold_ticks": ((policies, families), np.uint16),
        "policy_mode_indices": ((policies,), np.uint8),
    }
    for name, (shape, dtype) in shapes.items():
        array = np.asarray(arrays.get(name))
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Invalid {name} shape or dtype")
    candidates = arrays["candidates"]
    if not np.array_equal(auto._tickets(candidates), candidates):
        raise ValueError("Frame candidates must be sorted")
    counts, survivors = arrays["feasible_counts"], arrays["reservoir_survivors"]
    if np.any((survivors < 0) | (survivors > count)) or not np.array_equal(counts, np.minimum(budget, survivors)):
        raise ValueError("Frame selected counts disagree with the reservoir budgets")
    selected = arrays["selected_indices"]
    expected_padding = np.arange(budget)[None, :] >= counts[:, None]
    if np.any(selected[expected_padding] != -1) or np.any(
        (selected[~expected_padding] < 0) | (selected[~expected_padding] >= count)
    ):
        raise ValueError("Frame contains invalid indices or padding")
    ordered = np.sort(selected, axis=1)
    if np.any((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)):
        raise ValueError("Frame contains duplicate issued tickets")
    if np.any(arrays["policy_mode_indices"] >= len(MODES)):
        raise ValueError("Invalid policy mode index")
    if not np.all(np.sort(arrays["ranking_orders"], axis=1) == np.arange(count)):
        raise ValueError("Ranking orders must be permutations")
    return candidates, selected, counts


def grade_frame(arrays, metadata, draw):
    """Grade a frozen frame; incomplete budgets have null comparison metrics.

    Actual partial issuance remains visible under ``partial_stats``. Callers
    must enforce experiment-wide generation completion before supplying labels.
    """
    candidates, selected, counts = _validate_frame(arrays, metadata)
    target = _positive_integer(draw.get("round"), "draw round")
    if target != metadata.get("round") or metadata.get("train_until") != target - 1:
        raise ValueError("Draw label differs from the frozen prediction round")
    numbers = auto._tickets([draw.get("numbers")])[0]
    bonus = _positive_integer(draw.get("bonus_number"), "bonus_number")
    if bonus > 45 or bonus in numbers:
        raise ValueError("Invalid bonus number")
    hits = np.isin(candidates, numbers).sum(axis=1)
    bonus_hits = np.any(candidates == bonus, axis=1)
    ranks = np.zeros(len(candidates), dtype=np.uint8)
    ranks[hits == 3], ranks[hits == 4], ranks[hits == 5] = 5, 4, 3
    ranks[(hits == 5) & bonus_hits], ranks[hits == 6] = 2, 1
    output = []
    for index, identifier in enumerate(metadata["policy_ids"]):
        tickets = int(counts[index])
        issued = selected[index, :tickets]
        rank_counts = {str(rank): int(np.count_nonzero(ranks[issued] == rank)) for rank in range(1, 6)}
        stats = {
            "any_prizes": int(np.count_nonzero(hits[issued] >= 3)),
            "four_plus_prizes": int(np.count_nonzero(hits[issued] >= 4)),
            "fifth_prizes": int(np.count_nonzero(hits[issued] == 3)),
            "rank_counts": rank_counts,
        }
        full = tickets == metadata["tickets_per_policy"]
        output.append(
            {
                "policy_id": identifier,
                "round": target,
                "tickets": tickets,
                "full_budget": full,
                "status": "complete" if full else "insufficient_candidates",
                "reservoir_survivors": int(arrays["reservoir_survivors"][index]),
                **(stats if full else {key: None for key in stats}),
                "partial_stats": None if full else stats,
            }
        )
    return output
