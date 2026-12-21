"""Causal number and whole-ticket signals with fixed candidate-specific ties.

The four established orders are reproduced exactly. ``tree`` is a marginal
number model; ``pattern`` is a smoothed average of categorical log density
ratios, including a few explicit interactions. Neither is a six-number winning
probability. Filtering may precede or follow scoring without changing the order
of surviving tickets. The scoring models never train on filtered candidates.
"""

import hashlib
import json
from numbers import Integral
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from src.core import automatic_thresholds as auto
from src.ml import causal_number_model as number_model


MODES = (*auto.MODES, "tree", "pattern")
TREE_SETTINGS = {
    "learning_rate": 0.05,
    "max_iter": 30,
    "max_leaf_nodes": 8,
    "max_depth": 3,
    "min_samples_leaf": 100,
    "l2_regularization": 10.0,
    "max_bins": 64,
    "early_stopping": False,
}
PATTERN_REFERENCE_COUNT = 30000
PATTERN_PRIOR_DRAWS = 1000.0
PATTERN_REFERENCE_PSEUDOCOUNT = 1.0
PATTERN_FEATURES = (
    ("odd_count", 7, "Number of odd values, 0..6"),
    ("low_count", 7, "Number of values <=22, 0..6"),
    ("sum_bin", 16, "floor((six-number sum - 21)/15), 0..15"),
    ("span_bin", 9, "floor((maximum - minimum)/5), 1..8"),
    ("maximum_gap_bin", 14, "floor(maximum sorted adjacent gap/3), 0..13"),
    ("adjacent_pairs", 6, "Number of sorted adjacent gaps equal to one, 0..5"),
    ("longest_run", 6, "Longest consecutive run length minus one, 0..5"),
    ("prime_count", 7, "Number of primes, 0..6"),
    ("residue3_composition", 343, "Base-7 encoding of occupancies for n%3=0,1,2"),
    ("residue4_composition", 2401, "Base-7 encoding of occupancies for n%4=0,1,2,3"),
    ("decade_composition", 16807, "Base-7 occupancies in 1..10,11..20,21..30,31..40,41..45"),
    ("distinct_last_digits", 7, "Number of distinct values of n%10"),
    ("odd_by_sum", 112, "Joint category 16*odd_count + sum_bin"),
    ("span_by_run", 54, "Joint category 6*span_bin + longest_run"),
)


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _sha_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _prior_history(rows, round_num):
    round_num = _integer(round_num, "round_num")
    rows = list(rows)
    identifiers = []
    # Check all IDs before any number payload, including earlier payloads, is
    # parsed. A target/future record causes a clear failure instead of leakage.
    for row in rows:
        if not isinstance(row, (tuple, list, np.ndarray)) or len(row) < 2:
            raise ValueError("History rows require a round ID and six numbers")
        identifier = _integer(row[0], "history round")
        if identifier >= round_num:
            raise ValueError("Candidate ranking history contains target or future labels")
        identifiers.append(identifier)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("History contains duplicate round IDs")
    parsed = number_model._parse_history(rows, round_num - 1)
    if not parsed or parsed[-1][0] != round_num - 1:
        raise ValueError("Candidate ranking requires the immediately preceding round")
    return parsed


def _tree_probabilities(parsed, seed):
    count = len(parsed)
    training_start = max(number_model.ML_WARMUP_DRAWS, count - number_model.ML_MAX_TRAIN_DRAWS)
    if training_start >= count:
        raise ValueError("Tree ranking requires at least 61 earlier draws after its fixed warmup")
    membership = np.zeros((count, 45), dtype=np.uint8)
    tickets = np.asarray([numbers for _, numbers in parsed], dtype=np.int64)
    membership[np.arange(count)[:, None], tickets - 1] = 1
    features = number_model._causal_feature_rows(membership)
    training_x = features[training_start:count].reshape(-1, len(number_model.FEATURE_NAMES))
    training_y = membership[training_start:count].reshape(-1)
    classifier = HistGradientBoostingClassifier(**TREE_SETTINGS, random_state=seed)
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            classifier.fit(training_x, training_y)
            probabilities = classifier.predict_proba(features[count])[:, 1]
        normalized = number_model._normalize_marginals(probabilities)
    except Exception as error:
        raise RuntimeError(f"Causal tree training failed through round {parsed[-1][0]}: {error}") from error
    metadata = {
        "status": "fitted",
        "model": "HistGradientBoostingClassifier_pooled_number_model",
        "settings": {**TREE_SETTINGS, "random_state": seed},
        "warmup_draws": number_model.ML_WARMUP_DRAWS,
        "max_training_draws": number_model.ML_MAX_TRAIN_DRAWS,
        "training_draw_count": count - training_start,
        "training_sample_count": (count - training_start) * 45,
        "training_positive_count": (count - training_start) * 6,
        "train_first_round": parsed[training_start][0],
        "train_last_round": parsed[-1][0],
        "feature_history_first_round": parsed[0][0],
        "prediction_feature_last_round": parsed[-1][0],
        "feature_names": list(number_model.FEATURE_NAMES),
        "feature_window_unit": "observed_draws; missing round results are not invented",
        "causality": "Training features at observed position t use only membership[:t]",
        "normalization": "common_log_odds_shift_to_sum_six",
        "probabilities": normalized.tolist(),
        "iterations": int(classifier.n_iter_),
        "training_features_sha256": hashlib.sha256(training_x.tobytes()).hexdigest(),
        "training_labels_sha256": hashlib.sha256(training_y.tobytes()).hexdigest(),
        "prediction_features_sha256": hashlib.sha256(features[count].tobytes()).hexdigest(),
        "cpu_threads": 1,
        "sklearn_version": sklearn.__version__,
        "fit_elapsed_seconds": time.perf_counter() - started,
    }
    return normalized, metadata


def _pattern_values(tickets):
    tickets = np.asarray(tickets, dtype=np.int16)
    gaps = np.diff(tickets, axis=1)
    run = np.ones(len(tickets), dtype=np.int16)
    longest = run.copy()
    for index in range(5):
        run = np.where(gaps[:, index] == 1, run + 1, 1)
        longest = np.maximum(longest, run)
    odd = (tickets % 2).sum(axis=1)
    sum_bin = (tickets.sum(axis=1) - 21) // 15
    span = (tickets[:, -1] - tickets[:, 0]) // 5

    def composition(categories, category_count):
        encoded = np.zeros(len(tickets), dtype=np.int32)
        for category in range(category_count):
            encoded += (categories == category).sum(axis=1).astype(np.int32) * 7**category
        return encoded

    last_digits = np.sort(tickets % 10, axis=1)
    values = {
        "odd_count": odd,
        "low_count": (tickets <= 22).sum(axis=1),
        "sum_bin": sum_bin,
        "span_bin": span,
        "maximum_gap_bin": gaps.max(axis=1) // 3,
        "adjacent_pairs": (gaps == 1).sum(axis=1),
        "longest_run": longest - 1,
        "prime_count": np.isin(tickets, [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]).sum(axis=1),
        "residue3_composition": composition(tickets % 3, 3),
        "residue4_composition": composition(tickets % 4, 4),
        "decade_composition": composition((tickets - 1) // 10, 5),
        "distinct_last_digits": 1 + (np.diff(last_digits, axis=1) != 0).sum(axis=1),
        "odd_by_sum": 16 * odd + sum_bin,
        "span_by_run": 6 * span + longest - 1,
    }
    return {name: np.asarray(values[name], dtype=np.int32) for name, _, _ in PATTERN_FEATURES}


def _pattern_scores(candidates, parsed, round_num, seed):
    # A separate uniform reference is independent of the candidate reservoir and
    # any exclusion mask, preserving each ticket's score across filtered subsets.
    reference_seed = auto._seed(seed, round_num, "causal_pattern_reference")
    reference = auto.sample_candidates(reference_seed, round_num, PATTERN_REFERENCE_COUNT)
    historical = _pattern_values(np.asarray([numbers for _, numbers in parsed], dtype=np.uint8))
    reference_values, candidate_values = _pattern_values(reference), _pattern_values(candidates)
    scores = np.zeros(len(candidates), dtype=np.float64)
    tables = []
    for name, domain_size, semantics in PATTERN_FEATURES:
        observed = np.bincount(historical[name], minlength=domain_size)
        reference_counts = np.bincount(reference_values[name], minlength=domain_size)
        reference_probability = (reference_counts + PATTERN_REFERENCE_PSEUDOCOUNT) / (
            len(reference) + domain_size * PATTERN_REFERENCE_PSEUDOCOUNT
        )
        posterior = (observed + PATTERN_PRIOR_DRAWS * reference_probability) / (len(parsed) + PATTERN_PRIOR_DRAWS)
        log_ratio = np.log(posterior) - np.log(reference_probability)
        scores += log_ratio[candidate_values[name]] / len(PATTERN_FEATURES)
        tables.append(
            {
                "name": name,
                "domain_size": domain_size,
                "semantics": semantics,
                "historical_counts": {str(i): int(value) for i, value in enumerate(observed) if value},
                "reference_counts": {str(i): int(value) for i, value in enumerate(reference_counts) if value},
            }
        )
    metadata = {
        "status": "fitted",
        "model": "mean_smoothed_categorical_log_density_ratio",
        "historical_draw_count": len(parsed),
        "train_first_round": parsed[0][0],
        "train_last_round": parsed[-1][0],
        "feature_count": len(PATTERN_FEATURES),
        "reference_count": len(reference),
        "reference_seed": reference_seed,
        "reference_sha256": hashlib.sha256(reference.tobytes()).hexdigest(),
        "reference_distribution": "Distinct uniform six-number combinations; independent of filtered candidates",
        "prior_equivalent_draws": PATTERN_PRIOR_DRAWS,
        "reference_category_pseudocount": PATTERN_REFERENCE_PSEUDOCOUNT,
        "formula": "q=(reference_count+1)/(reference_size+domain_size); p=(history_count+1000*q)/(history_size+1000)",
        "aggregation": "Equal mean of log(p/q) over 14 overlapping features; not a joint likelihood",
        "zero_count_semantics": "Finite shrinkage toward reference; unseen historical categories are not prohibited",
        "tables": tables,
    }
    return scores, metadata


def _ordered_scores(scores, tie_order):
    if not np.isfinite(scores).all():
        raise RuntimeError("Candidate scoring produced nonfinite values")
    return tie_order[np.argsort(-scores[tie_order], kind="stable")].astype(np.int32)


def prepare_candidate_orders(candidates, prior_rows, *, round_num, seed):
    """Return six complete int32 rankings, without accepting target labels.

    All history IDs must precede ``round_num`` and the latest must equal
    ``round_num-1``. Every scorer requires at least 61 historical draws because
    the tree's first training label follows its fixed 60-draw feature warmup.
    """
    started = time.perf_counter()
    seed = _integer(seed, "seed", 0)
    if seed > 2**32 - 1:
        raise ValueError("seed must fit the existing number models' uint32 seed")
    parsed = _prior_history(prior_rows, round_num)
    tickets = auto._tickets(candidates)
    if not len(tickets):
        raise ValueError("Candidate ranking requires a nonempty candidate array")
    models = auto._models(parsed, seed)
    auto._validate_models(models, auto._parsed(parsed))
    orders, score_arrays = {}, {}
    for mode in auto.MODES:
        orders[mode], score_arrays[mode] = auto._ranking_order(tickets, mode, seed, round_num, models)
    tree, tree_metadata = _tree_probabilities(parsed, seed)
    orders["tree"], score_arrays["tree"] = auto._ranking_order(
        tickets, "ml", seed, round_num, {"ml_probabilities": tree}
    )
    score_arrays["pattern"], pattern_metadata = _pattern_scores(tickets, parsed, round_num, seed)
    orders["pattern"] = _ordered_scores(score_arrays["pattern"], orders["uniform"])
    history_sha256 = hashlib.sha256(json.dumps(parsed, separators=(",", ":")).encode()).hexdigest()
    old_metadata = auto._model_metadata(models)
    stable_tree = {key: value for key, value in tree_metadata.items() if key != "fit_elapsed_seconds"}
    source_files = [Path(__file__), Path(auto.__file__), Path(number_model.__file__)]
    metadata = {
        "schema_version": 1,
        "round": int(round_num),
        "train_until": int(parsed[-1][0]),
        "history_count": len(parsed),
        "history_sha256": history_sha256,
        "candidate_count": len(tickets),
        "candidate_sha256": hashlib.sha256(tickets.tobytes()).hexdigest(),
        "mode_names": list(MODES),
        "seed": seed,
        "labels_used": False,
        "missing_rounds_within_history": parsed[-1][0] - parsed[0][0] + 1 - len(parsed),
        "original_models": old_metadata,
        "original_probabilities": {name: models[name] for name in ("bayesian_probabilities", "ml_probabilities")},
        "tree": tree_metadata,
        "pattern": pattern_metadata,
        "models_sha256": _sha_json({"original": models, "tree": stable_tree, "pattern": pattern_metadata}),
        "score_sha256": {mode: hashlib.sha256(values.tobytes()).hexdigest() for mode, values in score_arrays.items()},
        "order_sha256": {mode: hashlib.sha256(order.tobytes()).hexdigest() for mode, order in orders.items()},
        "source_identity": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "score_semantics": {
            "number_models": "Sum of marginal number log-odds; not an independent six-number winning probability",
            "pattern": "Mean of 14 smoothed overlapping category log density ratios; not a winning probability",
            "ties": "Seeded ticket-specific priority followed by lexical tie break, identical to established ranking",
        },
        "fitting_scope": "Actual earlier draws only; excluded/surviving candidate tickets are never training labels",
        "elapsed_seconds": time.perf_counter() - started,
    }
    return orders, metadata


def rank_candidates(candidates, prior_rows, selection_mode, seed, num_sets=1000, *, round_num=None):
    """Select a fixed budget from already filtered candidates without relaxation."""
    if selection_mode not in MODES:
        raise ValueError("Unknown candidate ranking mode")
    budget = _integer(num_sets, "num_sets")
    tickets = auto._tickets(candidates)
    if len(tickets) < budget:
        raise ValueError("Insufficient surviving candidates; exclusions are not relaxed")
    rows = list(prior_rows)
    if round_num is None:
        if not rows:
            raise ValueError("Candidate ranking requires earlier history")
        round_num = max(_integer(row[0], "history round") for row in rows) + 1
    orders, metadata = prepare_candidate_orders(tickets, rows, round_num=round_num, seed=seed)
    metadata.update(selection_mode=selection_mode, tickets=budget)
    return tickets[orders[selection_mode][:budget]], metadata
