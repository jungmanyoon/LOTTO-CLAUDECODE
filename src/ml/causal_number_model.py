"""Fit two fixed, chronological number signals without loading saved models.

Each output has 45 marginal number scores whose sum is six. They are not
independent probabilities of a six-number combination, and fitting these
models does not establish an advantage over uniform lottery selection.
"""

import hashlib
import json
from numbers import Integral
import re
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


UNIFORM_PROBABILITY = 6.0 / 45
BAYESIAN_PRIOR_DRAWS = 60
ML_WARMUP_DRAWS = 60
ML_MAX_TRAIN_DRAWS = 600
FEATURE_NAMES = (
    "frequency_last_5",
    "frequency_last_20",
    "frequency_last_60",
    "frequency_all_prior",
    "absence_age_capped_60",
    "previous_draw_presence",
    "presence_streak_capped_10",
    "never_seen_before",
)


def _positive_integer(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _parse_history(rows, train_until):
    """Validate IDs, then discard future payloads before reading their numbers."""
    parsed = []
    seen = set()
    for row in rows:
        if not isinstance(row, (tuple, list, np.ndarray)) or len(row) < 2:
            raise ValueError("Each history row must contain a round ID and six numbers")
        round_id = _positive_integer(row[0], "Round ID")
        if round_id in seen:
            raise ValueError(f"Duplicate round ID: {round_id}")
        seen.add(round_id)
        if round_id > train_until:
            continue
        numbers = row[1]
        if isinstance(numbers, str):
            fields = numbers.split(",")
            if len(fields) != 6 or any(re.fullmatch(r"[0-9]+", part.strip()) is None for part in fields):
                raise ValueError(f"Round {round_id}: expected six comma-separated integers")
            numbers = [int(part.strip()) for part in fields]
        else:
            try:
                numbers = list(numbers)
            except TypeError as error:
                raise ValueError(f"Round {round_id}: expected six integer numbers") from error
        if len(numbers) != 6 or any(
            isinstance(number, (bool, np.bool_)) or not isinstance(number, Integral) for number in numbers
        ):
            raise ValueError(f"Round {round_id}: expected six integer numbers")
        numbers = sorted(int(number) for number in numbers)
        if numbers[0] < 1 or numbers[-1] > 45 or len(set(numbers)) != 6:
            raise ValueError(f"Round {round_id}: numbers must be distinct and between 1 and 45")
        parsed.append((round_id, numbers))
    return sorted(parsed, key=lambda row: row[0])


def _causal_feature_rows(membership):
    """Rows[t] uses exactly membership[:t], including the final next-draw row.

    Windows and ages count observed draws, rather than inventing missing round
    results. An unseen number's age is the number of past draws plus one.
    """
    count = len(membership)
    cumulative = np.vstack((np.zeros((1, 45)), np.cumsum(membership, axis=0, dtype=np.float64)))
    features = np.zeros((count + 1, 45, len(FEATURE_NAMES)), dtype=np.float64)
    last_seen = np.full(45, -1, dtype=np.int64)
    streak = np.zeros(45, dtype=np.int64)
    for target in range(count + 1):
        if target:
            for column, window in enumerate((5, 20, 60)):
                start = max(0, target - window)
                features[target, :, column] = (cumulative[target] - cumulative[start]) / (target - start)
            features[target, :, 3] = cumulative[target] / target
            features[target, :, 5] = membership[target - 1]
        features[target, :, 4] = np.minimum(target - last_seen, 60) / 60.0
        features[target, :, 6] = np.minimum(streak, 10) / 10.0
        features[target, :, 7] = last_seen == -1
        # Update only after the current row was measured; no target-label leak.
        if target < count:
            present = membership[target].astype(bool)
            last_seen[present] = target
            streak = np.where(present, streak + 1, 0)
    return features


def _normalize_marginals(probabilities):
    """Shift all log odds equally so scores stay in (0, 1) and sum to six."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (45,) or not np.all(np.isfinite(probabilities)):
        raise RuntimeError("The fitted model returned invalid number probabilities")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise RuntimeError("The fitted model returned probabilities outside [0, 1]")
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    logits = np.log(clipped) - np.log1p(-clipped)
    lower, upper = -60.0, 60.0
    for _ in range(100):
        offset = (lower + upper) / 2
        normalized = 1 / (1 + np.exp(-(logits + offset)))
        if normalized.sum() < 6:
            lower = offset
        else:
            upper = offset
    return 1 / (1 + np.exp(-(logits + (lower + upper) / 2)))


def fit_number_models(rows, *, train_until, seed=20260905):
    """Return reproducible Bayesian and pooled logistic number signals.

    ``rows`` accepts database (round, comma-separated numbers, ...) or parsed
    (round, six integer numbers) records. The cutoff is inclusive. Future
    payloads are ignored; all supplied round IDs must still be valid and unique.
    Training failures and nonconvergence raise instead of silently succeeding.
    With no history, Bayes returns its uniform prior. With at most 60 historical
    draws, ML explicitly returns uniform scores because there are no labels
    after the fixed warmup. No hyperparameter or blending-weight search occurs.
    """
    train_until = _positive_integer(train_until, "train_until")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    seed = int(seed)
    parsed = _parse_history(rows, train_until)
    count = len(parsed)
    membership = np.zeros((count, 45), dtype=np.uint8)
    if count:
        tickets = np.asarray([numbers for _, numbers in parsed], dtype=np.int64)
        membership[np.arange(count)[:, None], tickets - 1] = 1
    history_sha256 = hashlib.sha256(json.dumps(parsed, separators=(",", ":")).encode("utf-8")).hexdigest()
    bayesian = (membership.sum(axis=0) + BAYESIAN_PRIOR_DRAWS * UNIFORM_PROBABILITY) / (count + BAYESIAN_PRIOR_DRAWS)
    train_start = max(ML_WARMUP_DRAWS, count - ML_MAX_TRAIN_DRAWS)
    train_count = max(0, count - train_start)
    ml_diagnostics = {
        "status": "uniform_insufficient_history",
        "model": "pooled_logistic_regression",
        "warmup_draws": ML_WARMUP_DRAWS,
        "max_training_draws": ML_MAX_TRAIN_DRAWS,
        "training_draw_count": train_count,
        "training_sample_count": train_count * 45,
        "training_positive_count": train_count * 6,
        "train_first_round": parsed[train_start][0] if train_count else None,
        "train_last_round": parsed[-1][0] if train_count else None,
        "feature_names": list(FEATURE_NAMES),
        "feature_history_first_round": parsed[0][0] if count else None,
        "prediction_feature_last_round": parsed[-1][0] if count else None,
        "feature_window_unit": "observed_draws",
        "normalization": "common_log_odds_shift_to_sum_six",
        "solver": "lbfgs",
        "regularization_c": 1.0,
        "max_iter": 300,
        "tol": 1e-7,
        "class_weight": None,
        "cpu_threads": 1,
        "seed": seed,
        "sklearn_version": sklearn.__version__,
        "iterations": 0,
        "coefficients": None,
        "intercept": None,
    }
    ml_probabilities = np.full(45, UNIFORM_PROBABILITY)
    if train_count:
        features = _causal_feature_rows(membership)
        training_x = features[train_start:count].reshape(-1, len(FEATURE_NAMES))
        training_y = membership[train_start:count].reshape(-1)
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, tol=1e-7, random_state=seed)
        try:
            with threadpool_limits(limits=1), warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(training_x, training_y)
                raw_probabilities = model.predict_proba(features[count])[:, 1]
        except Exception as error:
            raise RuntimeError(f"Causal logistic training failed through round {train_until}: {error}") from error
        ml_probabilities = _normalize_marginals(raw_probabilities)
        ml_diagnostics.update(
            status="fitted",
            iterations=int(model.n_iter_[0]),
            coefficients=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]),
        )
    return {
        "train_until": train_until,
        "history_sha256": history_sha256,
        "history_count": count,
        "bayesian_probabilities": bayesian.tolist(),
        "ml_probabilities": ml_probabilities.tolist(),
        "diagnostics": {
            "algorithm_version": 1,
            "prediction_for_round": train_until + 1,
            "history_first_round": parsed[0][0] if count else None,
            "history_last_round": parsed[-1][0] if count else None,
            "missing_rounds_within_history": parsed[-1][0] - parsed[0][0] + 1 - count if count else 0,
            "history_hash_format": "sha256_compact_json_sorted_rounds_and_sorted_six_numbers",
            "probability_semantics": "marginal_number_scores_sum_six_not_independent_combination_probabilities",
            "bayesian": {
                "status": "fitted" if count else "uniform_prior_no_history",
                "model": "beta_binomial_marginal_posterior_mean",
                "prior_equivalent_draws": BAYESIAN_PRIOR_DRAWS,
                "prior_mean": UNIFORM_PROBABILITY,
                "prior_alpha": BAYESIAN_PRIOR_DRAWS * UNIFORM_PROBABILITY,
                "prior_beta": BAYESIAN_PRIOR_DRAWS * (1 - UNIFORM_PROBABILITY),
                "training_draw_count": count,
            },
            "ml": ml_diagnostics,
        },
    }
