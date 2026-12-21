"""Literal-mask equivalence and fixed-budget chronological optimization."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from src.core import automatic_thresholds as auto
from src.core.occurrence_exclusion_policy import SETTINGS, filter_occurrence_pool, learn_occurrence_exclusion


pytestmark = pytest.mark.unit


def history(count=80, seed=44):
    return [(i + 1, row.astype(int).tolist(), None) for i, row in enumerate(auto.sample_candidates(seed, 1, count))]


def config(**changes):
    return {
        **SETTINGS,
        **auto.SETTINGS,
        "auto-candidate-count": 120,
        "auto-tickets": 5,
        "auto-tuning-rounds": 3,
        "auto-selection-rounds": 2,
        "auto-coordinate-passes": 1,
        "auto-step-percent": 5.0,
        "auto-max-percent": 50.0,
        **changes,
    }


def model_stub(rows, seed):
    del seed
    counts = np.zeros(45)
    for row in rows:
        numbers = row[1]
        counts[np.asarray(numbers) - 1] += 1
    bayes = (counts + 8) / (len(rows) + 60)
    ml = (counts[::-1] + 8) / (len(rows) + 60)
    return {
        "bayesian_probabilities": bayes,
        "ml_probabilities": ml,
        "metadata": {
            "train_until": int(rows[-1][0]),
            "history_count": len(rows),
            "history_sha256": hashlib.sha256(
                json.dumps(
                    [(int(r[0]), np.asarray(r[1]).astype(int).tolist()) for r in rows], separators=(",", ":")
                ).encode()
            ).hexdigest(),
        },
    }


def test_reservoir_is_unique_stable_and_separated_by_round():
    first = auto.sample_candidates(77, 9, 1200)
    assert first.shape == (1200, 6) and first.dtype == np.uint8
    assert np.all(first[:, 1:] > first[:, :-1])
    assert len({tuple(row) for row in first}) == 1200
    assert np.array_equal(first, auto.sample_candidates(77, 9, 1200))
    assert not np.array_equal(first, auto.sample_candidates(77, 10, 1200))


@pytest.mark.parametrize("mode", auto.MODES)
def test_rank_is_identical_on_filtered_subsets_and_has_no_labels(mode):
    rows = history()
    combos = auto.sample_candidates(9, 81, 200)
    models = model_stub(rows, 9)
    full, _ = auto.rank_candidates(combos, rows, mode, 9, num_sets=200, models=models)
    subset = combos[::3]
    tickets, diagnostics = auto.rank_candidates(subset, rows, mode, 9, num_sets=10, models=models)
    allowed = {tuple(row) for row in subset}
    expected = np.asarray([row for row in full if tuple(row) in allowed][:10])
    assert np.array_equal(tickets, expected)
    assert diagnostics["train_until"] == 80
    assert diagnostics["prediction_round"] == 81


@pytest.mark.parametrize("source", ["legacy", "extended", "legacy_extended"])
def test_activation_ticks_equal_actual_saved_rule_masks_at_all_grid_boundaries(source):
    rows = history(90)
    # Historical values themselves exercise inclusive tail boundaries. The two
    # outside examples exercise observed-range and unseen-category predicates.
    extra = np.asarray([row[1] for row in rows[-8:]] + [[1, 2, 3, 4, 5, 6], [40, 41, 42, 43, 44, 45]], dtype=np.uint8)
    combos = np.unique(np.vstack((auto.sample_candidates(71, 91, 180), extra)), axis=0)
    settings = config(**{"occurrence-pattern-source": source})
    families, ticks = auto.family_activation_ticks(combos, rows, settings)
    for tick in range(11):
        cutoff = tick * 5.0
        policy = learn_occurrence_exclusion(rows, {**settings, "occurrence-cutoff-percent": cutoff})
        policy.update(fingerprint="equivalence", train_until=90)
        kept, _ = filter_occurrence_pool(combos, policy)
        expected = np.flatnonzero(np.all(ticks > tick, axis=0))
        assert np.array_equal(kept, expected), (source, tick)
    overrides = {family: (i % 8) * 5.0 for i, family in enumerate(families)}
    policy = learn_occurrence_exclusion(rows, {**settings, "occurrence-family-overrides": overrides})
    policy.update(fingerprint="overrides", train_until=90)
    kept, _ = filter_occurrence_pool(combos, policy)
    thresholds = np.asarray([overrides[f] / 5 for f in families])
    assert np.array_equal(kept, np.flatnonzero(np.all(ticks > thresholds[:, None], axis=0)))


def test_activation_tick_preserves_percent_inclusive_point_one_boundary():
    rows = history(20)
    combos = auto.sample_candidates(72, 21, 100)
    settings = config(**{"auto-step-percent": 0.1, "occurrence-include-repeats": False})
    families, ticks = auto.family_activation_ticks(combos, rows, settings)
    assert len(families) == 62
    for cutoff in (0, 0.1, 4.9, 5.0, 5.1, 49.9, 50.0):
        policy = learn_occurrence_exclusion(rows, {**settings, "occurrence-cutoff-percent": cutoff})
        policy.update(fingerprint="decimal", train_until=20)
        kept, _ = filter_occurrence_pool(combos, policy)
        assert np.array_equal(kept, np.flatnonzero(np.all(ticks > round(cutoff / 0.1), axis=0)))


def test_unknown_continuation_activates_at_zero_and_gap_resets_context():
    raw = [[1, 2, 3, 4, 5, 6]] * 4
    rows = [(i + 1, r, None) for i, r in enumerate(raw)]
    settings = config(**{"occurrence-pattern-source": "extended"})
    families, ticks = auto.family_activation_ticks(np.asarray([[1, 2, 3, 4, 5, 6]]), rows, settings)
    assert ticks[families.index("extended:odd_count"), 0] == 0
    gap_rows = [(1, raw[0], None), (2, raw[1], None), (5, raw[2], None), (6, raw[3], None)]
    policy = learn_occurrence_exclusion(gap_rows, settings)
    policy.update(fingerprint="gap", train_until=6)
    combos = auto.sample_candidates(19, 7, 100)
    _, gap_ticks = auto.family_activation_ticks(combos, gap_rows, settings)
    assert np.array_equal(filter_occurrence_pool(combos, policy)[0], np.flatnonzero(np.all(gap_ticks > 0, axis=0)))


@pytest.mark.parametrize("size,budget", [(0, 4), (2, 4), (1200, 1000), (2000, 17)])
def test_incremental_curve_is_exact_actual_top_ticket_selection(size, budget):
    rng = np.random.default_rng(12)
    activation = rng.integers(0, 502, size=size, dtype=np.uint16)
    hits = rng.integers(0, 7, size=size, dtype=np.uint8)
    order = rng.permutation(size).astype(np.int32)
    actual = auto._selection_curve(order, activation, hits, budget, 500)
    for tick in range(501):
        accepted = order[activation[order] > tick]
        chosen = hits[accepted[:budget]]
        expected = [
            int((chosen >= 3).sum()),
            int((chosen >= 4).sum()),
            int((chosen == 3).sum()),
            len(accepted),
            int(len(chosen) == budget),
        ]
        assert actual[tick].tolist() == expected


def test_curve_respects_all_other_family_masks_and_winner_preservation():
    rng = np.random.default_rng(10)
    frame = {
        "ticks": rng.integers(0, 12, (4, 150), dtype=np.uint16),
        "winner_ticks": np.asarray([2, 7, 5, 10]),
        "hits": rng.integers(0, 7, 150),
        "orders": {"uniform": rng.permutation(150)},
        "round": 100,
    }
    settings = config()
    current = np.asarray([0, 2, 1, 3], dtype=np.uint16)
    actual, _ = auto._curve([frame], "uniform", current, [1, 2], settings)
    for tick in range(11):
        candidate = current.copy()
        candidate[[1, 2]] = tick
        expected, _ = auto._evaluate([frame], "uniform", candidate, settings)
        assert actual[tick].tolist() == expected.tolist()


def test_curve_reused_state_equals_fresh_count_through_changing_thresholds():
    rng = np.random.default_rng(21)
    frames = [
        {
            "ticks": rng.integers(0, 12, (6, 200), dtype=np.uint16),
            "winner_ticks": rng.integers(0, 12, 6, dtype=np.uint16),
            "hits": rng.integers(0, 7, 200),
            "orders": {mode: rng.permutation(200) for mode in ("uniform", "ml")},
            "round": 100 + number,
        }
        for number in range(3)
    ]
    before = [frame["ticks"].copy() for frame in frames]
    settings, state = config(), {}
    current = np.zeros(6, dtype=np.uint16)
    for step in range(40):
        # 올리기, 내리기, 여러 계열 동시 변경, 초기화가 모두 섞인 순서
        changed = rng.choice(6, size=int(rng.integers(0, 4)), replace=False)
        current = np.zeros(6, dtype=np.uint16) if step % 13 == 12 else current.copy()
        current[changed] = rng.integers(0, 11, len(changed))
        group = sorted(rng.choice(6, size=int(rng.integers(1, 7)), replace=False).tolist())
        mode = ("uniform", "ml")[step % 2]
        reused, reused_ticks = auto._curve(frames, mode, current, group, settings, state)
        fresh, fresh_ticks = auto._curve(frames, mode, current, group, settings)
        assert np.array_equal(reused, fresh) and reused_ticks == fresh_ticks
        for tick in (0, 5, 10):
            candidate = current.copy()
            candidate[group] = tick
            assert reused[tick].tolist() == auto._evaluate(frames, mode, candidate, settings)[0].tolist()
    assert len(state) == 3
    assert all(np.array_equal(frame["ticks"], old) for frame, old in zip(frames, before))


def test_optimizer_separates_tuning_selection_and_never_changes_source_rows(monkeypatch):
    monkeypatch.setattr(auto, "_models", model_stub)
    rows = history(55)
    before = deepcopy(rows)
    settings = config(**{"auto-coordinate-passes": 0})
    result = auto.optimize_thresholds(rows, settings)
    assert rows == before
    assert result["tuning_rounds"] == [51, 52, 53]
    assert result["selection_rounds"] == [54, 55]
    assert result["train_until"] == 55
    assert result["prediction_round"] == 56
    assert len(result["common_grid"]) == 4 * 11
    assert len(result["candidates"]) == 12
    assert result["filter_off_candidate"] is False
    assert result["superiority_veto"] is False
    assert len(result["all_family_thresholds"]) == 62
    for item in result["tuning_frame_metadata"] + result["selection_frame_metadata"]:
        assert item["model_metadata"]["train_until"] == item["train_until"] == item["round"] - 1


def test_selection_label_changes_do_not_change_tuning_finalists(monkeypatch):
    monkeypatch.setattr(auto, "_models", model_stub)
    rows = history(55)
    settings = config(**{"auto-coordinate-passes": 0})
    original = auto.optimize_thresholds(rows, settings)
    modified = deepcopy(rows)
    modified[-1] = (55, [1, 2, 3, 4, 5, 6], None)
    changed = auto.optimize_thresholds(modified, settings)
    assert original["common_grid"] == changed["common_grid"]
    assert original["finalist_fingerprint_before_selection"] == changed["finalist_fingerprint_before_selection"]
    assert original["tuning_frame_metadata"] == changed["tuning_frame_metadata"]


def test_zero_budget_reservoir_is_rejected_and_no_relaxation_occurs():
    with pytest.raises(ValueError, match="Insufficient surviving"):
        auto.rank_candidates(auto.sample_candidates(1, 2, 2), history(1), "uniform", 1, num_sets=3)
    with pytest.raises(ValueError, match="integer multiple"):
        auto.validate_settings(config(**{"auto-step-percent": 0.3}))
    with pytest.raises(ValueError, match="reservoir"):
        auto.validate_settings(config(**{"auto-candidate-count": 2}))
    with pytest.raises(ValueError, match="Unknown"):
        auto.validate_settings(config(**{"auto-metric": "winner_preservation"}))


def test_duplicate_effect_families_are_grouped_using_only_tuning_frames():
    frame = {
        "ticks": np.asarray([[0, 2], [0, 2], [1, 2]], dtype=np.uint16),
        "winner_ticks": np.asarray([2, 2, 2], dtype=np.uint16),
    }
    assert auto._groups([frame], ("a", "b", "c")) == [[0, 1], [2]]


def test_coordinate_can_return_to_common_value_inside_same_effect_interval():
    assert auto._coordinate_ticks([0, 3, 8], 5) == [0, 3, 5, 8]
    raw = np.asarray([50, 5, 45, 100, 3, 3])
    assert auto._objective(raw, np.asarray([5, 5]), 5, config(), 3) > auto._objective(
        raw, np.asarray([3, 5]), 5, config(), 3
    )


@pytest.mark.parametrize("field,value", [("train_until", 99), ("history_count", 99), ("history_sha256", "wrong")])
def test_external_model_must_match_the_exact_prediction_history(field, value):
    rows = history(12)
    models = model_stub(rows, 9)
    models["metadata"][field] = value
    with pytest.raises(ValueError, match="model"):
        auto.rank_candidates(auto.sample_candidates(9, 13, 20), rows, "bayesian", 9, num_sets=5, models=models)


def test_small_coordinate_search_runs_and_keeps_twelve_predefined_finalists(monkeypatch):
    monkeypatch.setattr(auto, "_models", model_stub)
    result = auto.optimize_thresholds(
        history(200),
        config(
            **{
                "auto-tuning-rounds": 2,
                "auto-selection-rounds": 1,
                "auto-coordinate-passes": 1,
                "auto-step-percent": 10,
                "auto-candidate-count": 1000,
                "auto-tickets": 2,
            }
        ),
    )
    assert len(result["candidates"]) == 12
    assert result["coordinate_trace"]
    assert result["validation"]["full_budget"]
    assert all(len(row["tested_effective_ticks"]) <= 6 for row in result["coordinate_trace"])
