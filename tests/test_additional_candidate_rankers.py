"""Additional classifier causality, fixed configuration, and ranking invariance."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from src.core import automatic_thresholds as auto
from src.ml import additional_candidate_rankers as ranker


pytestmark = pytest.mark.unit


def history(count=90):
    return [
        (index + 1, ticket.astype(int).tolist()) for index, ticket in enumerate(auto.sample_candidates(181, 1, count))
    ]


@pytest.fixture
def small():
    return history(), auto.sample_candidates(82, 91, 220)


def test_real_models_fit_both_rankings_with_normalized_marginals_and_provenance(small):
    rows, candidates = small
    orders, metadata = ranker.prepare_additional_orders(candidates, rows, round_num=91, seed=77)
    assert tuple(orders) == ranker.MODES
    assert metadata["labels_used"] is False
    assert metadata["train_until"] == metadata["history_max_round"] == 90
    assert metadata["candidate_sha256"] == hashlib.sha256(candidates.tobytes()).hexdigest()
    for mode, order in orders.items():
        model = metadata[mode]
        probabilities = np.asarray(model["probabilities"])
        assert model["status"] == "fitted"
        assert model["training_draw_count"] == 30
        assert model["training_sample_count"] == 30 * 45
        assert model["training_positive_count"] == 30 * 6
        assert len(model["feature_names"]) == 8
        assert np.isclose(probabilities.sum(), 6.0)
        assert np.all((probabilities > 0) & (probabilities < 1))
        assert order.dtype == np.int32
        assert np.array_equal(np.sort(order), np.arange(len(candidates)))
        expected, _ = auto._ranking_order(candidates, "ml", 77, 91, {"ml_probabilities": probabilities})
        assert np.array_equal(order, expected)
    assert metadata["extra_trees"]["settings"]["n_estimators"] == 48
    assert metadata["extra_trees"]["settings"]["max_depth"] == 6
    assert metadata["extra_trees"]["settings"]["min_samples_leaf"] == 100
    assert metadata["extra_trees"]["settings"]["n_jobs"] == 1
    assert metadata["naive_bayes"]["settings"] == {"priors": None, "var_smoothing": 1e-9}
    assert len(metadata["source_identity"]) == 4
    json.dumps(metadata, allow_nan=False)


def test_repeated_fit_and_reordered_history_are_deterministic_and_do_not_mutate_inputs(small):
    rows, candidates = small
    before_rows, before_candidates = deepcopy(rows), candidates.copy()
    first, first_meta = ranker.prepare_additional_orders(candidates, rows, round_num=91, seed=77)
    second, second_meta = ranker.prepare_additional_orders(candidates, rows[::-1], round_num=91, seed=77)
    assert all(np.array_equal(first[mode], second[mode]) for mode in ranker.MODES)
    assert first_meta["models_sha256"] == second_meta["models_sha256"]
    assert first_meta["history_sha256"] == second_meta["history_sha256"]
    assert first_meta["score_sha256"] == second_meta["score_sha256"]
    assert rows == before_rows and np.array_equal(candidates, before_candidates)


def test_filtering_and_reordering_preserve_surviving_ticket_order(small):
    rows, candidates = small
    full, full_meta = ranker.prepare_additional_orders(candidates, rows, round_num=91, seed=77)
    subset = candidates[::-3]
    partial, partial_meta = ranker.prepare_additional_orders(subset, rows, round_num=91, seed=77)
    retained = {tuple(ticket) for ticket in subset}
    for mode in ranker.MODES:
        expected = np.asarray([ticket for ticket in candidates[full[mode]] if tuple(ticket) in retained])
        assert np.array_equal(subset[partial[mode]], expected)
    assert full_meta["models_sha256"] == partial_meta["models_sha256"]


def test_all_history_ids_are_guarded_before_number_payloads(small):
    _, candidates = small

    class Poison:
        def __iter__(self):
            raise AssertionError("Number payload was inspected before future/duplicate ID guard")

    for bad_rows, message in (
        ([(90, Poison()), (91, Poison())], "target or future"),
        ([(90, Poison()), (200, Poison())], "target or future"),
        ([(90, Poison()), (90, Poison())], "duplicate"),
    ):
        with pytest.raises(ValueError, match=message):
            ranker.prepare_additional_orders(candidates, bad_rows, round_num=91, seed=77)


@pytest.mark.parametrize("seed", [-1, True, 2**32, 1.5])
def test_invalid_seed_rejected_before_training(small, seed):
    rows, candidates = small
    with pytest.raises(ValueError, match="seed"):
        ranker.prepare_additional_orders(candidates, rows, round_num=91, seed=seed)


def test_predecessor_and_warmup_are_required_and_never_replace_models_with_uniform(small):
    rows, candidates = small
    with pytest.raises(ValueError, match="immediately preceding"):
        ranker.prepare_additional_orders(candidates, rows, round_num=92, seed=77)
    with pytest.raises(ValueError, match="at least 61"):
        ranker.prepare_additional_orders(candidates, rows[:60], round_num=61, seed=77)


def test_empty_and_duplicate_candidates_rejected(small):
    rows, candidates = small
    with pytest.raises(ValueError, match="nonempty"):
        ranker.prepare_additional_orders(np.empty((0, 6), dtype=np.uint8), rows, round_num=91, seed=77)
    with pytest.raises(ValueError, match="duplicate"):
        ranker.prepare_additional_orders(candidates[[0, 0]], rows, round_num=91, seed=77)


def test_both_estimators_receive_last_600_causal_draw_labels_and_eight_features(monkeypatch):
    rows = history(680)
    captured = {}

    def factory(name):
        class Capture:
            classes_ = np.asarray([0, 1])

            def __init__(self, **kwargs):
                captured[name] = {"settings": kwargs}

            def fit(self, values, labels):
                captured[name]["x"] = values.copy()
                captured[name]["y"] = labels.copy()
                return self

            def predict_proba(self, values):
                captured[name]["next_x"] = values.copy()
                probabilities = np.linspace(0.1, 0.2, 45)
                return np.column_stack((1 - probabilities, probabilities))

        return Capture

    monkeypatch.setattr(ranker, "ExtraTreesClassifier", factory("extra_trees"))
    monkeypatch.setattr(ranker, "GaussianNB", factory("naive_bayes"))
    _, metadata = ranker.prepare_additional_orders(auto.sample_candidates(88, 681, 12), rows, round_num=681, seed=77)
    membership = np.zeros((680, 45), dtype=np.uint8)
    membership[np.arange(680)[:, None], np.asarray([ticket for _, ticket in rows]) - 1] = 1
    for mode in ranker.MODES:
        arrays = captured[mode]
        assert arrays["x"].shape == (600 * 45, 8)
        assert np.array_equal(arrays["x"][:45, 3], membership[:80].mean(axis=0))
        assert np.array_equal(arrays["x"][:45, 5], membership[79])
        assert np.array_equal(arrays["y"][:45], membership[80])
        assert np.array_equal(arrays["next_x"][:, 3], membership.mean(axis=0))
        assert np.array_equal(arrays["next_x"][:, 5], membership[-1])
        assert metadata[mode]["train_first_round"] == 81
        assert metadata[mode]["train_last_round"] == metadata[mode]["prediction_feature_last_round"] == 680
    assert np.array_equal(captured["extra_trees"]["x"], captured["naive_bayes"]["x"])
    assert captured["extra_trees"]["settings"]["random_state"] == 77


def test_last_target_membership_cannot_change_its_own_feature_row():
    original = history(90)
    changed = deepcopy(original)
    changed[-1] = (90, [1, 2, 3, 4, 5, 6])
    first_x, first_y, first_next, _ = ranker._training_arrays(original)
    second_x, second_y, second_next, _ = ranker._training_arrays(changed)
    assert np.array_equal(first_x, second_x)
    assert not np.array_equal(first_y[-45:], second_y[-45:])
    assert not np.array_equal(first_next, second_next)


@pytest.mark.parametrize("mode,class_name", [("extra_trees", "ExtraTreesClassifier"), ("naive_bayes", "GaussianNB")])
def test_classifier_failure_is_explicit_and_does_not_fall_back(monkeypatch, mode, class_name):
    class Broken:
        def __init__(self, **kwargs):
            pass

        def fit(self, *_):
            raise ArithmeticError("deliberate fit failure")

    monkeypatch.setattr(ranker, class_name, Broken)
    training_x, training_y, next_x, _ = ranker._training_arrays(history())
    with pytest.raises(RuntimeError, match=f"Causal {mode} training failed"):
        ranker._fit_classifier(mode, training_x, training_y, next_x, seed=77, train_until=90)


@pytest.mark.parametrize("fault", ["shape", "classes", "nonfinite", "range", "sum"])
def test_invalid_classifier_outputs_raise(monkeypatch, fault):
    class Invalid:
        classes_ = np.asarray([0, 2] if fault == "classes" else [0, 1])

        def __init__(self, **kwargs):
            pass

        def fit(self, *_):
            return self

        def predict_proba(self, values):
            if fault == "shape":
                return np.ones((45, 1))
            result = np.tile([0.8, 0.2], (45, 1))
            if fault == "nonfinite":
                result[0, 0] = np.nan
            if fault == "range":
                result[0, :] = [-0.1, 1.1]
            if fault == "sum":
                result[0, :] = [0.2, 0.2]
            return result

    monkeypatch.setattr(ranker, "GaussianNB", Invalid)
    training_x, training_y, next_x, _ = ranker._training_arrays(history())
    with pytest.raises(RuntimeError, match="Causal naive_bayes training failed"):
        ranker._fit_classifier("naive_bayes", training_x, training_y, next_x, seed=77, train_until=90)


def test_class_label_order_is_respected_and_unknown_classifier_rejected(monkeypatch):
    raw = np.linspace(0.1, 0.2, 45)

    class Reversed:
        classes_ = np.asarray([1, 0])

        def __init__(self, **kwargs):
            pass

        def fit(self, *_):
            return self

        def predict_proba(self, _):
            return np.column_stack((raw, 1 - raw))

    monkeypatch.setattr(ranker, "GaussianNB", Reversed)
    training_x, training_y, next_x, _ = ranker._training_arrays(history())
    _, metadata = ranker._fit_classifier("naive_bayes", training_x, training_y, next_x, seed=77, train_until=90)
    assert np.array_equal(np.asarray(metadata["raw_probabilities"]), raw)
    with pytest.raises(ValueError, match="Unknown"):
        ranker._fit_classifier("other", training_x, training_y, next_x, seed=77, train_until=90)
