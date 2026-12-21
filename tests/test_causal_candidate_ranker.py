"""Causal training inputs, exact established orders and bounded pattern scores."""

from collections import Counter
import json

import numpy as np
import pytest

from src.core import automatic_thresholds as auto
from src.ml import causal_candidate_ranker as ranker


pytestmark = pytest.mark.unit


def history(count=90):
    return [(i + 1, ticket.astype(int).tolist()) for i, ticket in enumerate(auto.sample_candidates(181, 1, count))]


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(ranker, "PATTERN_REFERENCE_COUNT", 400)
    rows = history()
    return rows, auto.sample_candidates(82, 91, 220)


def test_established_four_rankings_match_exactly_and_metadata_is_serializable(small):
    rows, candidates = small
    orders, metadata = ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=77)
    models = auto._models(rows, 77)
    for mode in auto.MODES:
        expected, _ = auto.rank_candidates(candidates, rows, mode, 77, num_sets=len(candidates), models=models)
        assert np.array_equal(candidates[orders[mode]], expected)
    assert list(orders) == list(ranker.MODES)
    for order in orders.values():
        assert order.dtype == np.int32 and np.array_equal(np.sort(order), np.arange(len(candidates)))
    assert metadata["history_sha256"] == models["history_sha256"]
    assert metadata["labels_used"] is False and metadata["train_until"] == 90
    assert metadata["tree"]["training_draw_count"] == 30
    assert metadata["pattern"]["feature_count"] == 14
    assert np.isclose(sum(metadata["tree"]["probabilities"]), 6.0)
    json.dumps(metadata, allow_nan=False)


def test_all_orders_and_model_hashes_are_reproducible(small):
    rows, candidates = small
    first, first_meta = ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=77)
    second, second_meta = ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=77)
    assert all(np.array_equal(first[mode], second[mode]) for mode in ranker.MODES)
    assert first_meta["models_sha256"] == second_meta["models_sha256"]
    assert first_meta["score_sha256"] == second_meta["score_sha256"]


def test_filtering_and_candidate_reordering_preserve_every_remaining_ticket_order(small):
    rows, candidates = small
    full, _ = ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=77)
    subset = candidates[::-3]
    partial, _ = ranker.prepare_candidate_orders(subset, rows, round_num=91, seed=77)
    retained = {tuple(ticket) for ticket in subset}
    for mode in ranker.MODES:
        expected = np.asarray([ticket for ticket in candidates[full[mode]] if tuple(ticket) in retained])
        assert np.array_equal(subset[partial[mode]], expected), mode


def test_future_ids_are_checked_before_all_payloads(small):
    _, candidates = small

    class Poison:
        def __iter__(self):
            raise AssertionError("A number payload was read before all round IDs were validated")

    with pytest.raises(ValueError, match="target or future"):
        ranker.prepare_candidate_orders(candidates, [(90, Poison()), (91, Poison())], round_num=91, seed=77)
    with pytest.raises(ValueError, match="duplicate"):
        ranker.prepare_candidate_orders(candidates, [(90, Poison()), (90, Poison())], round_num=91, seed=77)


@pytest.mark.parametrize("seed", [-1, True, 2**32, 1.5])
def test_invalid_number_model_seed_is_rejected(small, seed):
    rows, candidates = small
    with pytest.raises(ValueError, match="seed"):
        ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=seed)


def test_target_and_tree_warmup_are_explicit(small):
    rows, candidates = small
    with pytest.raises(ValueError, match="immediately preceding"):
        ranker.prepare_candidate_orders(candidates, rows, round_num=92, seed=77)
    with pytest.raises(ValueError, match="at least 61"):
        ranker.prepare_candidate_orders(candidates, rows[:60], round_num=61, seed=77)


def test_tree_training_and_prediction_use_only_earlier_features(monkeypatch):
    rows = history(680)
    captured = {}

    class CaptureTree:
        n_iter_ = 30

        def __init__(self, **kwargs):
            captured["settings"] = kwargs

        def fit(self, x_values, y_values):
            captured["x"] = x_values.copy()
            captured["y"] = y_values.copy()

        def predict_proba(self, values):
            captured["prediction"] = values.copy()
            return np.tile([39 / 45, 6 / 45], (45, 1))

    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", CaptureTree)
    _, metadata = ranker._tree_probabilities(rows, 77)
    membership = np.zeros((680, 45), dtype=np.uint8)
    membership[np.arange(680)[:, None], np.asarray([ticket for _, ticket in rows]) - 1] = 1
    # First training target is observed position80 (round81), so its all-time
    # frequencies and previous presence must stop at round80, not round81.
    assert np.array_equal(captured["x"][:45, 3], membership[:80].mean(axis=0))
    assert np.array_equal(captured["x"][:45, 5], membership[79])
    assert np.array_equal(captured["y"][:45], membership[80])
    assert np.array_equal(captured["prediction"][:, 3], membership.mean(axis=0))
    assert np.array_equal(captured["prediction"][:, 5], membership[-1])
    assert captured["x"].shape == (600 * 45, 8)
    assert metadata["train_first_round"] == 81 and metadata["train_last_round"] == 680
    assert captured["settings"]["early_stopping"] is False
    assert captured["settings"]["max_depth"] == 3


def scalar_pattern(ticket):
    gaps = [right - left for left, right in zip(ticket, ticket[1:])]
    run = longest = 1
    for gap in gaps:
        run = run + 1 if gap == 1 else 1
        longest = max(longest, run)
    odd = sum(number % 2 for number in ticket)
    sum_bin = (sum(ticket) - 21) // 15
    span = (max(ticket) - min(ticket)) // 5

    def composition(values, count):
        counts = Counter(values)
        return sum(counts[index] * 7**index for index in range(count))

    return {
        "odd_count": odd,
        "low_count": sum(number <= 22 for number in ticket),
        "sum_bin": sum_bin,
        "span_bin": span,
        "maximum_gap_bin": max(gaps) // 3,
        "adjacent_pairs": gaps.count(1),
        "longest_run": longest - 1,
        "prime_count": sum(number in {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43} for number in ticket),
        "residue3_composition": composition([number % 3 for number in ticket], 3),
        "residue4_composition": composition([number % 4 for number in ticket], 4),
        "decade_composition": composition([(number - 1) // 10 for number in ticket], 5),
        "distinct_last_digits": len({number % 10 for number in ticket}),
        "odd_by_sum": 16 * odd + sum_bin,
        "span_by_run": 6 * span + longest - 1,
    }


def test_whole_ticket_features_match_independent_scalar_oracle_and_domains():
    random = auto.sample_candidates(919, 1, 100)
    boundaries = [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45], [1, 41, 42, 43, 44, 45], [1, 11, 21, 31, 41, 45]]
    tickets = np.vstack((random, boundaries))
    values = ranker._pattern_values(tickets)
    for index, ticket in enumerate(tickets):
        oracle = scalar_pattern(ticket.astype(int).tolist())
        for name, domain, _ in ranker.PATTERN_FEATURES:
            assert values[name][index] == oracle[name]
            assert 0 <= values[name][index] < domain


def test_pattern_formula_matches_saved_counts_and_never_assigns_infinite_absence(small):
    rows, _ = small
    # An extreme ticket can have absent historical/reference categories and
    # must still receive a finite, smoothed score, not a hard exclusion.
    candidates = np.array([[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45]], dtype=np.uint8)
    scores, metadata = ranker._pattern_scores(candidates, rows, 91, 77)
    assert np.isfinite(scores).all()
    for index, ticket in enumerate(candidates):
        values = scalar_pattern(ticket.astype(int).tolist())
        terms = []
        for table in metadata["tables"]:
            category = str(values[table["name"]])
            observed = table["historical_counts"].get(category, 0)
            reference = table["reference_counts"].get(category, 0)
            q_value = (reference + 1) / (metadata["reference_count"] + table["domain_size"])
            p_value = (observed + 1000 * q_value) / (len(rows) + 1000)
            terms.append(np.log(p_value / q_value))
        assert np.isclose(scores[index], np.mean(terms), atol=1e-14)


def test_model_failures_raise_instead_of_falling_back(monkeypatch):
    class BrokenTree:
        def __init__(self, **kwargs):
            pass

        def fit(self, *_):
            raise ArithmeticError("deliberate fit failure")

    monkeypatch.setattr(ranker, "HistGradientBoostingClassifier", BrokenTree)
    with pytest.raises(RuntimeError, match="Causal tree training failed"):
        ranker._tree_probabilities(history(), 77)


def test_public_selection_respects_budget_and_matches_prepared_order(small):
    rows, candidates = small
    orders, _ = ranker.prepare_candidate_orders(candidates, rows, round_num=91, seed=77)
    selected, metadata = ranker.rank_candidates(candidates, rows, "pattern", 77, num_sets=5)
    assert np.array_equal(selected, candidates[orders["pattern"][:5]])
    assert metadata["tickets"] == 5 and metadata["selection_mode"] == "pattern"
    with pytest.raises(ValueError, match="exclusions are not relaxed"):
        ranker.rank_candidates(candidates, rows, "tree", 77, num_sets=1000)


def test_missing_rounds_are_observed_history_not_fabricated(small):
    rows, candidates = small
    missing = [row for row in rows if row[0] not in {8, 9, 35}]
    _, metadata = ranker.prepare_candidate_orders(candidates, missing, round_num=91, seed=77)
    assert metadata["history_count"] == 87
    assert metadata["missing_rounds_within_history"] == 3
    assert metadata["tree"]["training_draw_count"] == 27
