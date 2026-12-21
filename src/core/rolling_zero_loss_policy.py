"""Recount every catalogue condition over multiple recent calibration windows.

Features and pre-draw temporal context always use the complete supplied prior
history. A calibration window limits which observations are counted, not which
earlier draws are available for computing those observations.
"""

import copy
from numbers import Integral

import numpy as np

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.discrete_filter_conditions import _history_digest, _prior_history
from src.core.zero_loss_filter_policy import select_zero_loss


def _windows(windows, history_count):
    if not isinstance(windows, (tuple, list)) or not windows:
        raise ValueError("Windows must be a nonempty list or tuple of distinct positive integers")
    if any(
        isinstance(window, (bool, np.bool_)) or not isinstance(window, Integral) or not 1 <= window <= history_count
        for window in windows
    ):
        raise ValueError("Each window needs its full declared number of prior observations")
    normalized = [int(window) for window in windows]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Calibration windows must be unique")
    return normalized


def _prior_run_arrays(values, known, rounds):
    """Measure exact run state before each observation, never after seeing it."""
    preceding_values = np.full(len(rounds), np.nan, dtype=np.float64)
    preceding_lengths = np.zeros(len(rounds), dtype=np.int64)
    last, length, previous_round = None, 0, None
    for index, (raw, available, number) in enumerate(zip(values, known, rounds)):
        if not available or (previous_round is not None and number != previous_round + 1):
            last, length = None, 0
        previous_round = number
        if not available:
            continue
        if length:
            preceding_values[index] = last
            preceding_lengths[index] = length
        value = raw.item() if isinstance(raw, np.generic) else raw
        length = length + 1 if value == last else 1
        last = value
    return preceding_values, preceding_lengths


def _predicate(values, operation, boundary):
    if operation == "eq":
        return values == boundary
    if operation == "le":
        return values <= boundary
    if operation == "ge":
        return values >= boundary
    if operation == "lt":
        return values < boundary
    if operation == "gt":
        return values > boundary
    if operation == "not_in":
        return ~np.isin(values, boundary)
    raise ValueError("Unsupported catalogue predicate")


def calibrate_windows(catalog, prior_rows, windows=(30, 60, 90, 120, 200)):
    """Return one complete, independently recounted catalogue per recent window.

    The input must be the full-reference catalogue built strictly before its
    target round. Conditions observed before a window may qualify as zero-loss
    within that window. This is explicit recent-history calibration, not a claim
    of full-history or future preservation. No condition or family is discarded.
    """
    # Reuse strict evidence/inventory validation without any feature extraction.
    select_zero_loss(catalog)
    parsed, target = _prior_history(prior_rows, catalog["round_num"])
    digest = _history_digest(parsed)
    if (
        catalog["history_count"] != len(parsed)
        or catalog["history_sha256"] != digest
        or catalog["train_until"] != target - 1
        or "calibration_window" in catalog
    ):
        raise ValueError("Input catalogue must describe this complete reference history and cutoff")
    selected_windows = _windows(windows, len(parsed))
    # Expensive causal history extraction is shared across all requested windows.
    observations, known, _, _ = catalog_api._history_features(parsed)
    rounds = [number for number, _ in parsed]
    run_features = {row["feature"] for row in catalog["conditions"] if row.get("context") is not None}
    runs = {name: _prior_run_arrays(observations[name], known[name], rounds) for name in run_features}
    results = {}
    for window in selected_windows:
        result = copy.deepcopy(catalog)
        result.update(
            {
                "history_count": window,
                "reference_history_count": len(parsed),
                "reference_history_sha256": digest,
                "calibration_window": {"start": rounds[-window], "end": rounds[-1], "draws": window},
                "calibration_interpretation": (
                    "Counts use only the last W observed draws; features and exact prior run contexts use the full "
                    "reference history. A recently zero-loss condition may have occurred earlier."
                ),
            }
        )
        results[window] = result
    for index, condition in enumerate(catalog["conditions"]):
        name = condition["feature"]
        opportunities = np.asarray(known[name], dtype=bool)
        context = condition.get("context")
        if context is not None:
            prior_values, prior_lengths = runs[name]
            opportunities = opportunities & (prior_values == context["value"]) & (prior_lengths == context["length"])
        hits = opportunities & _predicate(np.asarray(observations[name]), condition["op"], condition["value"])
        for window in selected_windows:
            denominator = int(np.count_nonzero(opportunities[-window:]))
            numerator = int(np.count_nonzero(hits[-window:]))
            row = results[window]["conditions"][index]
            row.update(
                {
                    "history_count": window,
                    "historical_count": numerator,
                    "opportunities": denominator,
                    "percent": 100 * numerator / denominator if denominator else None,
                    "evidence": "observed_history" if denominator else "unknown_opportunity",
                    "reference_history_count": len(parsed),
                    "reference_historical_count": condition["historical_count"],
                    "reference_opportunities": condition["opportunities"],
                    "reference_percent": condition["percent"],
                    "rate_interpretation": "Recent calibration-window occurrence frequency, not future probability",
                    "calibration_window": dict(results[window]["calibration_window"]),
                }
            )
    return results
