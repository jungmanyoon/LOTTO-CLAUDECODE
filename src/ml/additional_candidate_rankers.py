"""Two fixed causal number models for additional candidate-order comparisons.

Only actual earlier draws supply training labels. Both classifiers use the same
eight causal features and last-600-draw training window as the established
number model. Their outputs are marginal ranking scores, not independent
six-number winning probabilities. No target tuning or uniform fallback occurs.
"""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits

from src.core import automatic_thresholds as auto
from src.ml import causal_candidate_ranker as established
from src.ml import causal_number_model as number_model


MODES = ("extra_trees", "naive_bayes")
EXTRA_TREES_SETTINGS = {
    "n_estimators": 48,
    "criterion": "gini",
    "max_depth": 6,
    "min_samples_split": 2,
    "min_samples_leaf": 100,
    "max_features": 1.0,
    "bootstrap": False,
    "class_weight": None,
    "n_jobs": 1,
}
NAIVE_BAYES_SETTINGS = {"priors": None, "var_smoothing": 1e-9}


def _digest_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _training_arrays(parsed):
    count = len(parsed)
    start = max(number_model.ML_WARMUP_DRAWS, count - number_model.ML_MAX_TRAIN_DRAWS)
    if start >= count:
        raise ValueError("Additional classifiers require at least 61 earlier draws after the fixed warmup")
    membership = np.zeros((count, 45), dtype=np.uint8)
    tickets = np.asarray([numbers for _, numbers in parsed], dtype=np.int64)
    membership[np.arange(count)[:, None], tickets - 1] = 1
    features = number_model._causal_feature_rows(membership)
    training_x = features[start:count].reshape(-1, len(number_model.FEATURE_NAMES))
    training_y = membership[start:count].reshape(-1)
    next_x = features[count]
    metadata = {
        "warmup_draws": number_model.ML_WARMUP_DRAWS,
        "max_training_draws": number_model.ML_MAX_TRAIN_DRAWS,
        "training_draw_count": count - start,
        "training_sample_count": len(training_y),
        "training_positive_count": int(training_y.sum()),
        "train_first_round": parsed[start][0],
        "train_last_round": parsed[-1][0],
        "feature_history_first_round": parsed[0][0],
        "prediction_feature_last_round": parsed[-1][0],
        "feature_names": list(number_model.FEATURE_NAMES),
        "feature_window_unit": "observed_draws; missing draws are not invented",
        "feature_scaling": "Existing fixed frequency, capped-age and streak scales; no fitted scaler",
        "causality": "Features for label at observed position t use membership[:t] only",
        "training_features_sha256": _digest_array(training_x),
        "training_labels_sha256": _digest_array(training_y),
        "prediction_features_sha256": _digest_array(next_x),
    }
    return training_x, training_y, next_x, metadata


def _fit_classifier(mode, training_x, training_y, prediction_x, *, seed, train_until):
    if mode == "extra_trees":
        settings = {**EXTRA_TREES_SETTINGS, "random_state": seed}
        classifier = ExtraTreesClassifier(**settings)
        model_name = "ExtraTreesClassifier_pooled_number_model"
    elif mode == "naive_bayes":
        settings = dict(NAIVE_BAYES_SETTINGS)
        classifier = GaussianNB(**settings)
        model_name = "GaussianNB_pooled_number_model"
    else:
        raise ValueError("Unknown additional classifier")
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1), np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
            classifier.fit(training_x, training_y)
            classes = np.asarray(classifier.classes_)
            predicted = np.asarray(classifier.predict_proba(prediction_x), dtype=np.float64)
        if classes.shape != (2,) or set(classes.tolist()) != {0, 1} or predicted.shape != (45, 2):
            raise RuntimeError("Classifier returned an unexpected class order or probability shape")
        if not np.all(np.isfinite(predicted)) or np.any((predicted < 0) | (predicted > 1)):
            raise RuntimeError("Classifier returned invalid probabilities")
        if not np.allclose(predicted.sum(axis=1), 1.0, atol=1e-10, rtol=1e-10):
            raise RuntimeError("Classifier class probabilities do not sum to one")
        raw = predicted[:, int(np.flatnonzero(classes == 1)[0])]
        normalized = number_model._normalize_marginals(raw)
    except Exception as error:
        raise RuntimeError(f"Causal {mode} training failed through round {train_until}: {error}") from error
    metadata = {
        "status": "fitted",
        "model": model_name,
        "settings": settings,
        "class_labels": classes.astype(int).tolist(),
        "normalization": "common_log_odds_shift_to_sum_six",
        "raw_probabilities": raw.tolist(),
        "probabilities": normalized.tolist(),
        "cpu_threads": 1,
        "sklearn_version": sklearn.__version__,
        "fit_elapsed_seconds": time.perf_counter() - started,
    }
    return normalized, metadata


def prepare_additional_orders(candidates, prior_rows, *, round_num, seed):
    """Return complete ``extra_trees`` and ``naive_bayes`` int32 rankings.

    All supplied history IDs are checked before any number payload is parsed;
    target/future IDs, duplicate IDs and a missing immediate predecessor raise.
    Every tie uses the established ticket-specific seeded priority, so ranking
    before filtering agrees with ranking the surviving subset directly.
    """
    started = time.perf_counter()
    seed = established._integer(seed, "seed", 0)
    if seed > 2**32 - 1:
        raise ValueError("seed must fit the existing number models' uint32 seed")
    parsed = established._prior_history(prior_rows, round_num)
    tickets = auto._tickets(candidates)
    if not len(tickets):
        raise ValueError("Additional candidate ranking requires a nonempty candidate array")
    preparation_started = time.perf_counter()
    training_x, training_y, prediction_x, training_metadata = _training_arrays(parsed)
    preparation_seconds = time.perf_counter() - preparation_started
    orders, models, scores = {}, {}, {}
    for mode in MODES:
        probabilities, model = _fit_classifier(
            mode, training_x, training_y, prediction_x, seed=seed, train_until=parsed[-1][0]
        )
        orders[mode], scores[mode] = auto._ranking_order(
            tickets, "ml", seed, round_num, {"ml_probabilities": probabilities}
        )
        models[mode] = {**training_metadata, **model}
    stable_models = {
        mode: {key: value for key, value in metadata.items() if key != "fit_elapsed_seconds"}
        for mode, metadata in models.items()
    }
    source_files = (Path(__file__), Path(auto.__file__), Path(number_model.__file__), Path(established.__file__))
    metadata = {
        "schema_version": 1,
        "round": int(round_num),
        "train_until": int(parsed[-1][0]),
        "history_max_round": int(parsed[-1][0]),
        "history_first_round": int(parsed[0][0]),
        "history_count": len(parsed),
        "history_sha256": hashlib.sha256(json.dumps(parsed, separators=(",", ":")).encode()).hexdigest(),
        "candidate_count": len(tickets),
        "candidate_sha256": _digest_array(tickets),
        "mode_names": list(MODES),
        "seed": seed,
        "labels_used": False,
        "missing_rounds_within_history": parsed[-1][0] - parsed[0][0] + 1 - len(parsed),
        **models,
        "models_sha256": established._sha_json(stable_models),
        "score_sha256": {mode: _digest_array(values) for mode, values in scores.items()},
        "order_sha256": {mode: _digest_array(order) for mode, order in orders.items()},
        "source_identity": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "score_semantics": "Sum of marginal number log-odds, not independent six-number winning probabilities",
        "tie_semantics": "Established seeded ticket-specific priority and lexical tie break",
        "fitting_scope": "Actual prior draw labels only; no surviving/excluded candidate tickets are training examples",
        "parameter_selection": "Fixed in source; no target labels, hyperparameter search, or uniform fallback",
        "feature_preparation_seconds": preparation_seconds,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return orders, metadata
