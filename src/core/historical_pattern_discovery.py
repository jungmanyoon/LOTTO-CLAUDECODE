"""Discover two-feature rarity rules with a chronological, corrected screen.

Thresholds and the shortlist use the older training segment and an independent
uniform reference sample only. The newer historical segment then tests that
fixed shortlist. This is an exploratory historical screen, not a guarantee that
filtering improves future ticket probabilities or an untouched prospective test.
"""

import hashlib
from collections import Counter
from itertools import combinations
from numbers import Integral

import numpy as np
from scipy.stats import beta, binomtest


DYNAMIC_FEATURES = frozenset({"previous_overlap", "max_streak_extension"})


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, preserving the input order."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p_values must be a one-dimensional sequence in [0,1]")
    if not len(values):
        return []
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()


def _setting_number(config, name, default, minimum, maximum=None):
    value = config.get(name, default)
    if isinstance(value, bool):
        raise ValueError(f"Invalid {name}")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not np.isfinite(value) or value < minimum or (maximum is not None and value >= maximum):
        raise ValueError(f"Invalid {name}")
    return value


def _arrays(history, reference):
    names = sorted((set(history) | set(reference)) - DYNAMIC_FEATURES)
    historical, uniform = {}, {}
    history_count = reference_count = None
    for name in names:
        if name not in history or name not in reference:
            raise ValueError(f"Feature {name} must exist in both history and reference")
        old, random = np.asarray(history[name]), np.asarray(reference[name])
        if old.ndim != 1 or random.ndim != 1 or old.dtype.kind not in "iu" or random.dtype.kind not in "iu":
            raise ValueError("Feature arrays must be one-dimensional integer arrays")
        if history_count is not None and (len(old) != history_count or len(random) != reference_count):
            raise ValueError("Feature arrays must have consistent lengths")
        history_count, reference_count = len(old), len(random)
        historical[name], uniform[name] = old, random
    return names, historical, uniform, history_count or 0, reference_count or 0


def _mask(values, clause):
    return values <= clause["threshold"] if clause["side"] == "low" else values >= clause["threshold"]


def discover_interactions(history_features, reference_features, split, config):
    """Return candidate rules plus generation/shortlist counts, without any I/O.

    Every hypothesis is a conjunction of tails of two different static features.
    Reference masks and training masks deduplicate equivalent observed events.
    At most discovery-max-candidates hypotheses reach validation, chosen by
    training utility. Every shortlisted hypothesis is included in Holm before
    applying validation loss/utility gates; failed hypotheses remain reportable.

    Half the family alpha funds simultaneous exact Clopper-Pearson lower bounds
    for reference removal, Bonferroni-corrected over all generated pairs. The
    other half funds Holm tests on the held-out historical draws. Independent
    reference sampling and uniform independent draws are the null assumptions.
    """
    if isinstance(split, bool) or not isinstance(split, Integral) or split < 1:
        raise ValueError("split must be a positive integer")
    maximum = config.get("discovery-max-candidates", 64)
    if isinstance(maximum, bool) or not isinstance(maximum, Integral) or maximum < 1:
        raise ValueError("discovery-max-candidates must be a positive integer")
    grid = config.get("discovery-tail-grid", [0.05, 0.1, 0.2])
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError("discovery-tail-grid must contain tail rates")
    grid = sorted({_setting_number({"rate": rate}, "rate", 0.05, np.nextafter(0.0, 1.0), 0.5) for rate in grid})
    alpha = _setting_number(config, "discovery-family-alpha", 0.05, np.nextafter(0.0, 1.0), 1.0)
    loss_limit = _setting_number(config, "per-filter-max-loss", 0.01, 0, 1)
    min_removal = _setting_number(config, "minimum-reference-removal", 0.0001, 0, 1)
    ratio = _setting_number(config, "minimum-removal-to-loss-ratio", 1.05, 1)
    names, history, reference, total, reference_count = _arrays(history_features, reference_features)
    output = {
        "candidates": [],
        "generated_pairs": 0,
        "training_shortlist": 0,
        "atom_count": 0,
        "training_rejection_counts": {},
        "family_alpha": alpha,
        "validation_alpha": alpha / 2,
        "interpretation": (
            "Training-only threshold and shortlist selection, followed by corrected chronological historical "
            "screening. The independent uniform reference and held-out draw assumptions are required. "
            "Repeated policy discovery is exploratory, not proof of future per-ticket predictive improvement."
        ),
    }
    if len(names) < 2 or total <= split or not reference_count:
        output["status"] = "insufficient_data"
        return output

    atoms = []
    for name in names:
        training = history[name][:split]
        ordered = np.sort(training)
        for side in ("low", "high"):
            thresholds = {
                int(
                    ordered[
                        int(np.floor((len(ordered) - 1) * rate))
                        if side == "low"
                        else int(np.ceil((len(ordered) - 1) * (1 - rate)))
                    ]
                )
                for rate in grid
            }
            for threshold in sorted(thresholds):
                clause = {"feature": name, "side": side, "threshold": threshold}
                atoms.append((clause, _mask(training, clause), _mask(reference[name], clause)))
    output["atom_count"] = len(atoms)
    generated = sum(first[0]["feature"] != second[0]["feature"] for first, second in combinations(atoms, 2))
    output["generated_pairs"] = generated
    if not generated:
        output["status"] = "no_distinct_feature_pairs"
        return output

    rejected_counts, seen = Counter(), set()
    eligible = []
    for first_index, second_index in combinations(range(len(atoms)), 2):
        first, second = atoms[first_index], atoms[second_index]
        if first[0]["feature"] == second[0]["feature"]:
            continue
        training_mask = first[1] & second[1]
        training_count = int(np.count_nonzero(training_mask))
        training_loss = training_count / split
        if training_loss > loss_limit:
            rejected_counts["training_loss_budget"] += 1
            continue
        reference_mask = first[2] & second[2]
        removed_count = int(np.count_nonzero(reference_mask))
        removal = removed_count / reference_count
        if removal < min_removal:
            rejected_counts["too_little_reference_removal"] += 1
            continue
        if removal < ratio * training_loss:
            rejected_counts["training_removal_not_useful"] += 1
            continue
        identity = hashlib.sha256(np.packbits(training_mask).tobytes() + np.packbits(reference_mask).tobytes()).digest()
        if identity in seen:
            rejected_counts["duplicate_observed_masks"] += 1
            continue
        seen.add(identity)
        eligible.append((removal - training_loss, first_index, second_index, training_count, removed_count))
    eligible.sort(key=lambda item: (-item[0], item[1], item[2]))
    shortlisted = eligible[:maximum]
    rejected_counts["not_in_training_shortlist"] = max(0, len(eligible) - len(shortlisted))
    output["training_rejection_counts"] = dict(rejected_counts)
    output["training_shortlist"] = len(shortlisted)
    output["status"] = "screened"

    reference_alpha = alpha / (2 * generated)
    validation_count = total - split
    candidates = []
    for utility, first_index, second_index, training_count, removed_count in shortlisted:
        clauses = [dict(atoms[first_index][0]), dict(atoms[second_index][0])]
        validation_mask = np.ones(validation_count, dtype=bool)
        for clause in clauses:
            validation_mask &= _mask(history[clause["feature"]][split:], clause)
        validation_hits = int(np.count_nonzero(validation_mask))
        lower = (
            float(beta.ppf(reference_alpha, removed_count, reference_count - removed_count + 1))
            if removed_count
            else 0.0
        )
        p_value = float(binomtest(validation_hits, validation_count, lower, alternative="less").pvalue)
        candidates.append(
            {
                "feature": "interaction",
                "clauses": clauses,
                "training_loss": training_count / split,
                "validation_loss": validation_hits / validation_count,
                "training_exclusions": training_count,
                "training_draws": int(split),
                "validation_exclusions": validation_hits,
                "validation_draws": validation_count,
                "reference_removal_estimate": removed_count / reference_count,
                "reference_removed_count": removed_count,
                "reference_sample_size": reference_count,
                "reference_removal_lower_bound": lower,
                "reference_interval_alpha": reference_alpha,
                "training_utility": utility,
                "per_filter_loss_limit": loss_limit,
                "p_value": p_value,
                "validation_alpha": alpha / 2,
                "evidence_label": "chronological_holdout_holm_screen",
            }
        )
    for candidate, adjusted in zip(candidates, holm_adjust([candidate["p_value"] for candidate in candidates])):
        candidate["adjusted_p_value"] = adjusted
        if adjusted > alpha / 2:
            reason = "holm_validation_failed"
        elif candidate["validation_loss"] > loss_limit:
            reason = "validation_loss_budget"
        elif candidate["reference_removal_estimate"] < ratio * candidate["validation_loss"]:
            reason = "validation_removal_not_useful"
        else:
            reason = "corrected_chronological_screen_passed"
        candidate["status"] = "validated" if reason == "corrected_chronological_screen_passed" else "not_selected"
        candidate["reason"] = reason
    output["candidates"] = candidates
    return output
