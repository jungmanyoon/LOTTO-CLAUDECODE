"""Causal boundaries, sampling correction and ranking-only model contracts."""

import copy
import weakref

import numpy as np
import pytest

from src.ml import conditional_pool_ranker as ranker


class NeverRead:
    def __array__(self, *args, **kwargs):
        raise AssertionError("Outcome payload must not be inspected")


class ConstantClassifier:
    def predict_proba(self, matrix):
        return np.tile([0.75, 0.25], (len(matrix), 1))


class BadClassifier:
    def predict_proba(self, matrix):
        return np.full((len(matrix), 2), np.nan)


class CaptureClassifier:
    calls = []

    def __init__(self, **settings):
        self.settings = settings

    def fit(self, matrix, labels, sample_weight):
        self.classes_ = np.array([0, 1])
        self.__class__.calls.append(
            (matrix.copy(), labels.copy(), sample_weight.copy(), self.settings)
        )
        return self


def frame(number=161, count=32):
    index = np.arange(count)
    return {
        "round": number,
        "train_until": number - 1,
        "values": {
            "sum": (index + 60).astype(float),
            "odd_count": index % 7,
            "max_streak_extension": index % 3 + 1,
        },
        "availability": {
            "sum": True,
            "odd_count": True,
            "max_streak_extension": np.bool_(True),
        },
        "allowed": index % 5 != 0,
        "hits": np.where(index % 4 == 0, 4, np.where(index % 3 == 0, 3, 1)).astype(
            np.uint8
        ),
        "orders": {"uniform": index[::-1].copy()},
    }


def training():
    return [frame(number) for number in range(101, 161)]


def model(classifier=None):
    return ranker.ConditionalPoolRanker(
        classifier or ConstantClassifier(),
        ("max_streak_extension", "odd_count", "sum"),
        160,
        "fixed-filter",
        "any_prize",
        "hash",
    )


@pytest.mark.parametrize("threshold", [3, 4])
def test_inverse_sampling_weights_preserve_original_survivor_class_proportion(
    threshold,
):
    hits = np.where(np.arange(1000) < 500, threshold, 0)
    allowed = np.ones(1000, dtype=bool)
    selected, weights, info = ranker._sample_indices(
        allowed, hits, threshold=threshold, maximum=100, seed=123, round_num=900
    )
    assert len(selected) == len(set(selected.tolist())) == 100
    assert np.count_nonzero(hits[selected] >= threshold) == 25
    assert weights.sum() == pytest.approx(100)
    assert weights[hits[selected] >= threshold].sum() / weights.sum() == pytest.approx(
        0.5
    )
    assert info["positive_survivors"] == info["negative_survivors"] == 500
    repeated, repeated_weights, _ = ranker._sample_indices(
        allowed, hits, threshold=threshold, maximum=100, seed=123, round_num=900
    )
    np.testing.assert_array_equal(selected, repeated)
    np.testing.assert_array_equal(weights, repeated_weights)


def test_sampler_uses_only_survivors_and_rare_positive_weights_are_not_class_balanced():
    hits = np.where(np.arange(1000) < 20, 4, 0)
    allowed = (np.arange(1000) >= 10) & (np.arange(1000) < 900)
    selected, weights, info = ranker._sample_indices(
        allowed, hits, threshold=4, maximum=100, seed=1, round_num=901
    )
    assert np.all(allowed[selected])
    assert info["sampled_positive"] == 10 and info["sampled_negative"] == 90
    assert weights[hits[selected] >= 4].sum() / weights.sum() == pytest.approx(10 / 890)
    assert weights.sum() == pytest.approx(100)


def test_sampler_fills_budget_when_only_one_class_and_handles_empty_pool():
    for hits in (np.zeros(100, dtype=int), np.full(100, 4)):
        selected, weights, _ = ranker._sample_indices(
            np.ones(100, dtype=bool),
            hits,
            threshold=3,
            maximum=40,
            seed=2,
            round_num=10,
        )
        assert len(selected) == 40
        assert weights.sum() == pytest.approx(40)
    selected, weights, _ = ranker._sample_indices(
        np.zeros(100, dtype=bool),
        np.zeros(100, dtype=int),
        threshold=3,
        maximum=40,
        seed=2,
        round_num=10,
    )
    assert not len(selected) and not len(weights)


def test_fit_uses_actual_hits_labels_weighted_survivors_and_no_random_validation(
    monkeypatch,
):
    CaptureClassifier.calls.clear()
    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureClassifier)
    frames = training()
    fitted, metadata = ranker.fit_conditional_ranker(
        frames,
        policy_id="frozen",
        metric="four_plus",
        seed=123,
        max_samples_per_draw=20,
    )
    matrix, labels, weights, settings = CaptureClassifier.calls[-1]
    assert matrix.shape == (1200, 3) and matrix.dtype == np.float32
    assert set(labels.tolist()) == {0, 1}
    assert weights.sum() == pytest.approx(1200)
    assert fitted.train_until == 160 and fitted.metric == "four_plus"
    assert metadata["feature_names"] == ["max_streak_extension", "odd_count", "sum"]
    assert metadata["positive_label"] == "actual_matches >= 4"
    assert metadata["training_draws"] == list(range(101, 161))
    assert settings["early_stopping"] is False and settings["max_iter"] == 48
    assert settings["max_depth"] == 3 and settings["max_leaf_nodes"] == 8
    assert metadata["status"] == "fitted" and metadata["sample_count"] <= 60000
    for saved, original in zip(metadata["sampling_ledger"], frames):
        assert saved["positive_survivors"] == int(
            np.count_nonzero(original["allowed"] & (original["hits"] >= 4))
        )


def test_policy_identifier_alone_does_not_change_training_samples(monkeypatch):
    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureClassifier)
    first, a = ranker.fit_conditional_ranker(
        training(),
        policy_id="filtered",
        metric="any_prize",
        seed=123,
        max_samples_per_draw=20,
    )
    second, b = ranker.fit_conditional_ranker(
        training(),
        policy_id="unfiltered-control",
        metric="any_prize",
        seed=123,
        max_samples_per_draw=20,
    )
    for key in (
        "training_features_sha256",
        "training_labels_sha256",
        "training_weights_sha256",
    ):
        assert a[key] == b[key]
    assert first.model_sha256 == second.model_sha256


def test_streamed_frames_match_sequence_without_retaining_full_arrays(monkeypatch):
    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureClassifier)
    references, retained_counts = [], []

    def stream():
        for number in range(101, 161):
            current = frame(number)
            references.append(weakref.ref(current["values"]["sum"]))
            yield current
            retained_counts.append(
                sum(reference() is not None for reference in references)
            )

    streamed, actual = ranker.fit_conditional_ranker(
        stream(),
        policy_id="stream",
        metric="four_plus",
        seed=10,
        train_until=160,
        max_samples_per_draw=20,
    )
    sequence, expected = ranker.fit_conditional_ranker(
        training(),
        policy_id="sequence",
        metric="four_plus",
        seed=10,
        train_until=160,
        max_samples_per_draw=20,
    )
    assert max(retained_counts) == 1
    assert all(reference() is None for reference in references)
    for key in (
        "training_features_sha256",
        "training_labels_sha256",
        "training_weights_sha256",
        "sampling_ledger",
    ):
        assert actual[key] == expected[key]
    assert streamed.model_sha256 == sequence.model_sha256
    assert actual["declared_train_until"] == 160


def test_all_new_causal_catalog_features_are_permitted_in_fit_and_rank(monkeypatch):
    from src.core.comprehensive_filter_catalog import NEW_FEATURES, RAW_FEATURES

    assert set(ranker.ADDITIONAL_FEATURES) == set(NEW_FEATURES)
    assert ranker.ALLOWED_FEATURES == frozenset(RAW_FEATURES)
    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureClassifier)

    def full_frame(number):
        current = frame(number)
        current["values"] = {name: np.arange(32, dtype=float) for name in RAW_FEATURES}
        current["availability"] = {name: True for name in RAW_FEATURES}
        return current

    fitted, metadata = ranker.fit_conditional_ranker(
        (full_frame(number) for number in range(101, 161)),
        policy_id="full-catalog",
        metric="any_prize",
        seed=1,
        train_until=160,
    )
    fitted.classifier = ConstantClassifier()
    order, _ = ranker.rank_survivors(fitted, full_frame(161))
    assert metadata["feature_count"] == 125
    assert set(order.tolist()) == set(np.flatnonzero(frame()["allowed"]).tolist())


@pytest.mark.parametrize(
    "change", ["short", "extra", "gap", "future_features", "wrong_cutoff"]
)
def test_invalid_stream_never_fits_model_or_reads_invalid_frame_payload(
    monkeypatch, change
):
    CaptureClassifier.calls.clear()
    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureClassifier)

    def stream():
        if change == "wrong_cutoff":
            current = frame(102)
            current["values"] = NeverRead()
            current["hits"] = NeverRead()
            yield current
            return
        for number in range(101, 160 if change == "short" else 161):
            current = frame(number)
            if number == 160 and change in ("gap", "future_features"):
                if change == "gap":
                    current["round"], current["train_until"] = 161, 160
                else:
                    current["train_until"] = 160
                current["values"] = NeverRead()
                current["hits"] = NeverRead()
            yield current
        if change == "extra":
            current = frame(161)
            current["values"] = NeverRead()
            current["hits"] = NeverRead()
            yield current

    with pytest.raises(ValueError):
        ranker.fit_conditional_ranker(
            stream(), policy_id="frozen", metric="any_prize", seed=1, train_until=160
        )
    assert not CaptureClassifier.calls


def test_explicit_cutoff_rejects_wrong_materialized_history_before_payload():
    frames = training()
    for current in frames:
        current["hits"] = NeverRead()
    with pytest.raises(ValueError, match="declared train_until"):
        ranker.fit_conditional_ranker(
            frames, policy_id="frozen", metric="any_prize", seed=1, train_until=161
        )
    with pytest.raises(ValueError, match="train_until must be an integer"):
        ranker.fit_conditional_ranker(
            iter(()), policy_id="frozen", metric="any_prize", seed=1, train_until=True
        )


@pytest.mark.parametrize(
    "change", ["duplicate", "reverse", "gap", "feature_future", "short", "bool"]
)
def test_bad_chronology_rejected_before_any_label_payload(change):
    frames = training()
    for item in frames:
        item["hits"] = NeverRead()
    if change == "duplicate":
        frames[-1]["round"], frames[-1]["train_until"] = 159, 158
    elif change == "reverse":
        frames.reverse()
    elif change == "gap":
        frames[-1]["round"], frames[-1]["train_until"] = 162, 161
    elif change == "feature_future":
        frames[-1]["train_until"] = 160
    elif change == "short":
        frames.pop()
    else:
        frames[-1]["round"] = True
    with pytest.raises(ValueError):
        ranker.fit_conditional_ranker(
            frames, policy_id="fixed", metric="any_prize", seed=1
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("metric", "six_match"),
        ("policy_id", ""),
        ("seed", -1),
        ("seed", 2**32),
        ("max_samples_per_draw", 1001),
    ],
)
def test_invalid_model_contract_raises(field, value):
    options = {"policy_id": "frozen", "metric": "any_prize", "seed": 1}
    options[field] = value
    with pytest.raises(ValueError):
        ranker.fit_conditional_ranker(training(), **options)


@pytest.mark.parametrize(
    "change", ["label_feature", "nan", "shape", "mask_int", "unavailable", "bad_hits"]
)
def test_bad_feature_or_mask_payloads_raise(change):
    frames = training()
    item = frames[0]
    if change == "label_feature":
        item["values"]["target_hits"] = item["hits"]
    elif change == "nan":
        item["values"]["sum"][0] = np.nan
    elif change == "shape":
        item["values"]["sum"] = np.zeros((32, 1))
    elif change == "mask_int":
        item["allowed"] = item["allowed"].astype(int)
    elif change == "unavailable":
        item["availability"]["max_streak_extension"] = False
    else:
        item["hits"][0] = 7
    with pytest.raises(ValueError):
        ranker.fit_conditional_ranker(
            frames, policy_id="fixed", metric="any_prize", seed=1
        )


def test_no_positive_examples_or_no_survivors_is_unavailable_without_uniform_fallback():
    frames = training()
    for item in frames:
        item["hits"][:] = 2
    fitted, metadata = ranker.fit_conditional_ranker(
        frames, policy_id="none", metric="any_prize", seed=1
    )
    assert fitted is None and metadata["status"] == "unavailable"
    assert "both positive and negative" in metadata["reason"]
    frames = training()
    frames[0]["allowed"][:] = False
    fitted, metadata = ranker.fit_conditional_ranker(
        frames, policy_id="none", metric="any_prize", seed=1
    )
    assert fitted is None and "no survivors" in metadata["reason"]


def test_ranking_never_reads_outcomes_and_ties_follow_frozen_uniform_order():
    candidate = frame()
    candidate["hits"] = NeverRead()
    candidate["winner_values"] = NeverRead()
    original = copy.deepcopy(candidate["values"])
    order, metadata = ranker.rank_survivors(model(), candidate)
    expected = candidate["orders"]["uniform"]
    expected = expected[candidate["allowed"][expected]]
    np.testing.assert_array_equal(order, expected)
    assert metadata["labels_used"] is False and metadata["train_until"] == 160
    assert len(order) == np.count_nonzero(candidate["allowed"])
    for name, values in original.items():
        np.testing.assert_array_equal(candidate["values"][name], values)


@pytest.mark.parametrize("number", [101, 160])
def test_cannot_rank_training_or_earlier_rounds(number):
    candidate = frame(number)
    candidate["values"] = NeverRead()
    with pytest.raises(ValueError, match="strictly after"):
        ranker.rank_survivors(model(), candidate)


def test_ranking_rejects_wrong_schema_bad_ties_and_bad_classifier_outputs():
    candidate = frame()
    candidate["values"]["range"] = np.ones(32)
    with pytest.raises(ValueError, match="schema"):
        ranker.rank_survivors(model(), candidate)
    candidate = frame()
    candidate["orders"]["uniform"][0] = candidate["orders"]["uniform"][1]
    with pytest.raises(ValueError, match="permutation"):
        ranker.rank_survivors(model(), candidate)
    with pytest.raises(RuntimeError, match="invalid ranking scores"):
        ranker.rank_survivors(model(BadClassifier()), frame())
    with pytest.raises(ValueError, match="fitted"):
        ranker.rank_survivors(None, frame())


def test_empty_prediction_pool_is_explicitly_empty_not_replaced():
    candidate = frame()
    candidate["allowed"][:] = False
    order, metadata = ranker.rank_survivors(model(BadClassifier()), candidate)
    assert not len(order) and metadata["survivor_count"] == 0


def test_real_fixed_classifier_smoke_keeps_order_complete_and_finite():
    fitted, metadata = ranker.fit_conditional_ranker(
        training(),
        policy_id="real-smoke",
        metric="any_prize",
        seed=2,
        max_samples_per_draw=20,
    )
    order, ranking = ranker.rank_survivors(fitted, frame())
    assert metadata["status"] == "fitted"
    assert set(order.tolist()) == set(np.flatnonzero(frame()["allowed"]).tolist())
    assert ranking["model_sha256"] == metadata["model_sha256"]
