"""Fit fixed candidate classifiers on survivors of an explicitly frozen filter.

Only labelled tuning draws are accepted by fit. Selection/outer frames can be
ranked only after the model's last tuning draw. Features are the caller's
verified prior-only arrays; this module never recomputes them using outcomes.
"""

from dataclasses import dataclass
import hashlib
from numbers import Integral
from pathlib import Path
import pickle
import time

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from src.core.legacy_occurrence_patterns import LEGACY_NAMES
from src.core.occurrence_patterns import NAMES as EXTENDED_NAMES


ADDITIONAL_FEATURES = (
    "max_streak_extension",
    "number_age_min",
    "number_age_max",
    "number_age_sum",
    "recent5_occurrence_sum",
    "recent10_occurrence_sum",
    "recent20_occurrence_sum",
)
ALLOWED_FEATURES = frozenset((*LEGACY_NAMES, *EXTENDED_NAMES, *ADDITIONAL_FEATURES))
METRIC_HITS = {"any_prize": 3, "four_plus": 4}
SETTINGS = {
    "loss": "log_loss",
    "learning_rate": 0.05,
    "max_iter": 48,
    "max_leaf_nodes": 8,
    "max_depth": 3,
    "min_samples_leaf": 100,
    "l2_regularization": 10.0,
    "max_bins": 64,
    "early_stopping": False,
    "categorical_features": None,
}


@dataclass
class ConditionalPoolRanker:
    classifier: object
    feature_names: tuple
    train_until: int
    policy_id: str
    metric: str
    model_sha256: str


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _integer(value, name, minimum=0):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _frame_round(frame):
    number = _integer(frame["round"], "round", 1)
    train_until = _integer(frame["train_until"], "frame train_until", 0)
    if train_until != number - 1:
        raise ValueError(
            "Frame features must use history ending immediately before their own draw"
        )
    return number


def _feature_names(frame):
    names = tuple(sorted(frame["values"]))
    if not names or set(names) - ALLOWED_FEATURES:
        raise ValueError(
            "Feature arrays contain missing, unknown or outcome-derived feature names"
        )
    return names


def _arrays(frame, feature_names, *, labels=False):
    if set(frame["values"]) != set(feature_names):
        raise ValueError("Feature schema changed between candidate frames")
    arrays = []
    for name in feature_names:
        value = np.asarray(frame["values"][name])
        if (
            value.ndim != 1
            or value.dtype.kind not in "iuf"
            or not np.all(np.isfinite(value))
        ):
            raise ValueError(
                "Candidate feature arrays must be finite one-dimensional numeric arrays"
            )
        arrays.append(value)
    lengths = {len(value) for value in arrays}
    if len(lengths) != 1:
        raise ValueError("Candidate feature arrays have inconsistent lengths")
    count = lengths.pop()
    allowed = np.asarray(frame["allowed"])
    if allowed.dtype != np.bool_ or allowed.shape != (count,):
        raise ValueError("Allowed mask must be a boolean value for every candidate")
    if "availability" in frame:
        if any(
            not isinstance(frame["availability"].get(name), (bool, np.bool_))
            or not frame["availability"][name]
            for name in feature_names
        ):
            raise ValueError(
                "Conditional training/ranking requires available causal features"
            )
    hits = None
    if labels:
        hits = np.asarray(frame["hits"])
        if (
            hits.shape != (count,)
            or hits.dtype.kind not in "iu"
            or np.any((hits < 0) | (hits > 6))
        ):
            raise ValueError(
                "Tuning hit labels must be integers in 0..6 for every candidate"
            )
    return arrays, allowed, hits


def _sample_indices(allowed, hits, *, threshold, maximum, seed, round_num):
    positive = np.flatnonzero(allowed & (hits >= threshold))
    negative = np.flatnonzero(allowed & (hits < threshold))
    target = min(maximum, len(positive) + len(negative))
    if not target:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0),
            {
                "positive_survivors": 0,
                "negative_survivors": 0,
                "sampled_positive": 0,
                "sampled_negative": 0,
            },
        )
    positive_count = min(len(positive), max(1, maximum // 4))
    negative_count = min(len(negative), target - positive_count)
    positive_count = min(len(positive), target - negative_count)
    # Same random stream for the same draw/target in filtered and unfiltered
    # controls; policy identity alone must not change the sampling experiment.
    rng = np.random.default_rng(np.random.SeedSequence([seed, round_num, threshold]))
    chosen_positive = rng.choice(positive, positive_count, replace=False)
    chosen_negative = rng.choice(negative, negative_count, replace=False)
    indices = np.concatenate((chosen_positive, chosen_negative))
    weights = np.concatenate(
        (
            np.full(
                positive_count,
                len(positive) / positive_count if positive_count else 0,
                dtype=np.float64,
            ),
            np.full(
                negative_count,
                len(negative) / negative_count if negative_count else 0,
                dtype=np.float64,
            ),
        )
    )
    # Each draw has the same total weight, preserving its original survivor
    # class proportions rather than turning the rare outcome into a 50/50 task.
    weights *= maximum / weights.sum()
    permutation = rng.permutation(len(indices))
    info = {
        "positive_survivors": len(positive),
        "negative_survivors": len(negative),
        "sampled_positive": positive_count,
        "sampled_negative": negative_count,
        "positive_weight_sum": float(weights[:positive_count].sum()),
        "negative_weight_sum": float(weights[positive_count:].sum()),
    }
    return indices[permutation], weights[permutation], info


def _training_arrays(frames, *, metric, seed, maximum, train_until=None):
    names, first_round = None, None
    matrices, outcomes, weights, ledger = [], [], [], []
    for position, frame in enumerate(frames):
        # A streamed frame's identifiers are checked before its feature/label
        # payload. Full frames are discarded after compact sampling, and no
        # model is fitted until all sixty identifiers have passed validation.
        number = _frame_round(frame)
        if position == 0:
            first_round = number
        if position >= 60 or number != first_round + position:
            raise ValueError(
                "Conditional training requires exactly sixty consecutive chronological tuning draws"
            )
        if train_until is not None and number != train_until - 59 + position:
            raise ValueError(
                "Tuning draws must end at the explicitly declared train_until"
            )
        if names is None:
            names = _feature_names(frame)
        values, allowed, hits = _arrays(frame, names, labels=True)
        indices, sample_weights, counts = _sample_indices(
            allowed,
            hits,
            threshold=METRIC_HITS[metric],
            maximum=maximum,
            seed=seed,
            round_num=frame["round"],
        )
        ledger.append(
            {
                "round": int(frame["round"]),
                "train_until": int(frame["train_until"]),
                "candidate_count": len(allowed),
                "survivors": int(allowed.sum()),
                "sample_count": len(indices),
                **counts,
                "allowed_sha256": _digest(allowed),
                "sample_indices_sha256": _digest(indices),
            }
        )
        if len(indices):
            matrices.append(
                np.column_stack([value[indices] for value in values]).astype(np.float32)
            )
            outcomes.append((hits[indices] >= METRIC_HITS[metric]).astype(np.uint8))
            weights.append(sample_weights)
        del values, allowed, hits, frame
    if len(ledger) != 60:
        raise ValueError(
            "Conditional training requires exactly sixty consecutive chronological tuning draws"
        )
    x = (
        np.concatenate(matrices)
        if matrices
        else np.empty((0, len(names)), dtype=np.float32)
    )
    y = np.concatenate(outcomes) if outcomes else np.empty(0, dtype=np.uint8)
    sample_weights = np.concatenate(weights) if weights else np.empty(0)
    return x, y, sample_weights, names, ledger


def fit_conditional_ranker(
    train_frames,
    *,
    policy_id,
    metric,
    seed,
    max_samples_per_draw=1000,
    train_until=None,
):
    """Return ``(model_or_None, metadata)`` from exactly sixty tuning draws.

    ``values`` contains verified causal arrays, ``allowed`` the frozen policy's
    survivor mask and ``hits`` each historical candidate's actual match count.
    Iterables/generators are consumed once; only sampled matrices are retained.
    Optional ``train_until`` fixes the last labelled draw before reading input.
    The caller owns policy freezing; this API validates chronology and schemas
    but cannot independently certify arbitrary external feature provenance.
    """
    started = time.perf_counter()
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ValueError("A nonempty frozen filter policy_id is required")
    if metric not in METRIC_HITS:
        raise ValueError("Conditional ranking target must be any_prize or four_plus")
    seed = _integer(seed, "seed")
    maximum = _integer(max_samples_per_draw, "max_samples_per_draw", 4)
    if seed > 2**32 - 1 or maximum > 1000:
        raise ValueError(
            "Seed must fit uint32 and per-draw samples must not exceed 1000"
        )
    if train_until is not None:
        train_until = _integer(train_until, "train_until", 60)
    # Preflight a caller-owned materialized sequence without copying it. A
    # generator instead receives the same checks incrementally above.
    if isinstance(train_frames, (list, tuple)):
        numbers = [_frame_round(frame) for frame in train_frames]
        if len(numbers) != 60 or any(
            right != left + 1 for left, right in zip(numbers, numbers[1:])
        ):
            raise ValueError(
                "Conditional training requires exactly sixty consecutive chronological tuning draws"
            )
        if train_until is not None and numbers[-1] != train_until:
            raise ValueError(
                "Tuning draws must end at the explicitly declared train_until"
            )
    x, y, weights, names, ledger = _training_arrays(
        train_frames, metric=metric, seed=seed, maximum=maximum, train_until=train_until
    )
    numbers = [row["round"] for row in ledger]
    if not np.all(np.isfinite(x)):
        raise ValueError("Feature conversion to float32 produced non-finite values")
    metadata = {
        "status": "prepared",
        "model": "HistGradientBoostingClassifier_conditional_surviving_candidates",
        "policy_id": policy_id,
        "metric": metric,
        "positive_label": f"actual_matches >= {METRIC_HITS[metric]}",
        "train_first_round": numbers[0],
        "train_until": numbers[-1],
        "training_draws": numbers,
        "feature_names": list(names),
        "feature_count": len(names),
        "sample_count": len(y),
        "sampled_positive_count": int(y.sum()),
        "max_samples_per_draw": maximum,
        "declared_train_until": train_until,
        "input_consumption": "Single-pass streaming; retain sampled matrices, labels and weights only",
        "sampling_ledger": ledger,
        "sampling": "Quarter-budget positive target, random negatives, refill when one class is scarce; no replacement",
        "weighting": "Inverse within-class sampling probability; normalize equal total weight per draw",
        "weight_semantics": "Preserves each draw's original surviving-pool positive proportion, not class balancing",
        "training_features_sha256": _digest(x),
        "training_labels_sha256": _digest(y),
        "training_weights_sha256": _digest(weights),
        "settings": {**SETTINGS, "random_state": seed},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "cpu_threads": 1,
        "validation": "No row-level random split or internal early stopping; subsequent draws reserved for caller",
        "score_semantics": "Conditional candidate ranking score; no empirical future-probability calibration",
        "preparation_seconds": time.perf_counter() - started,
    }
    reason = None
    if any(row["survivors"] == 0 for row in ledger):
        reason = "At least one tuning draw has no survivors under the frozen filter"
    elif len(np.unique(y)) != 2:
        reason = "The tuning survivor samples do not contain both positive and negative target outcomes"
    if reason:
        return None, {
            **metadata,
            "status": "unavailable",
            "reason": reason,
            "elapsed_seconds": time.perf_counter() - started,
        }
    classifier = HistGradientBoostingClassifier(**SETTINGS, random_state=seed)
    fit_started = time.perf_counter()
    with threadpool_limits(limits=1):
        classifier.fit(x, y, sample_weight=weights)
    if np.asarray(classifier.classes_).tolist() != [0, 1]:
        raise RuntimeError("Conditional classifier returned unexpected target classes")
    model_hash = hashlib.sha256(pickle.dumps(classifier, protocol=4)).hexdigest()
    model = ConditionalPoolRanker(
        classifier, names, numbers[-1], policy_id, metric, model_hash
    )
    metadata.update(
        status="fitted",
        model_sha256=model_hash,
        fit_seconds=time.perf_counter() - fit_started,
        elapsed_seconds=time.perf_counter() - started,
    )
    return model, metadata


def rank_survivors(model, frame):
    """Rank only the caller's current survivors; outcome fields are never read."""
    if not isinstance(model, ConditionalPoolRanker):
        raise ValueError(
            "A fitted conditional ranker is required; no uniform fallback is performed"
        )
    number = _frame_round(frame)
    if number <= model.train_until:
        raise ValueError(
            "Ranking draw must be strictly after the model's final tuning draw"
        )
    values, allowed, _ = _arrays(frame, model.feature_names)
    uniform = np.asarray(frame["orders"]["uniform"])
    if (
        uniform.shape != (len(allowed),)
        or uniform.dtype.kind not in "iu"
        or not np.array_equal(np.sort(uniform), np.arange(len(allowed)))
    ):
        raise ValueError(
            "Uniform tie order must be a complete permutation of candidate indices"
        )
    indices = np.flatnonzero(allowed)
    if len(indices):
        matrix = np.column_stack([value[indices] for value in values]).astype(
            np.float32
        )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Prediction features overflowed float32")
        with threadpool_limits(limits=1):
            probabilities = np.asarray(
                model.classifier.predict_proba(matrix), dtype=np.float64
            )
        if (
            probabilities.shape != (len(indices), 2)
            or not np.all(np.isfinite(probabilities))
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise RuntimeError("Conditional classifier returned invalid ranking scores")
        scores = probabilities[:, 1]
        tie_priority = np.empty(len(allowed), dtype=np.int64)
        tie_priority[uniform] = np.arange(len(allowed))
        order = indices[np.lexsort((tie_priority[indices], -scores))].astype(np.int32)
    else:
        scores, order = np.empty(0), np.empty(0, dtype=np.int32)
    metadata = {
        "round": number,
        "train_until": model.train_until,
        "feature_train_until": number - 1,
        "policy_id": model.policy_id,
        "metric": model.metric,
        "candidate_count": len(allowed),
        "survivor_count": len(indices),
        "order_sha256": _digest(order),
        "score_sha256": _digest(scores),
        "model_sha256": model.model_sha256,
        "labels_used": False,
        "tie_break": "Previously frozen uniform permutation restricted to survivors",
        "score_semantics": "Ranking score from historical candidate outcomes, not a guaranteed prize probability",
    }
    return order, metadata
