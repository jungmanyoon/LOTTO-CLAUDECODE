"""Shared reservoir sweep equivalence, causal inputs and incomplete budgets."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from src.backtesting import threshold_sweep as sweep
from src.core import automatic_thresholds as auto
from src.core.occurrence_exclusion_policy import filter_occurrence_pool, learn_occurrence_exclusion


pytestmark = pytest.mark.unit


def history(count=80):
    return [(i + 1, ticket.astype(int).tolist(), None) for i, ticket in enumerate(auto.sample_candidates(43, 1, count))]


def settings(**changes):
    return auto.validate_settings(
        {
            "auto-candidate-count": 180,
            "auto-tickets": 5,
            "auto-tuning-rounds": 2,
            "auto-selection-rounds": 1,
            "auto-step-percent": 5.0,
            "auto-max-percent": 50.0,
            **changes,
        }
    )


def models(rows, seed):
    del seed
    parsed = [(int(row[0]), np.asarray(row[1]).astype(int).tolist()) for row in rows]
    frequencies = np.bincount(np.asarray([row[1] for row in parsed]).ravel(), minlength=46)[1:]
    return {
        "bayesian_probabilities": (frequencies + 2) / (len(rows) + 15),
        "ml_probabilities": (frequencies[::-1] + 2) / (len(rows) + 15),
        "metadata": {
            "train_until": parsed[-1][0],
            "history_count": len(parsed),
            "history_sha256": hashlib.sha256(json.dumps(parsed, separators=(",", ":")).encode()).hexdigest(),
        },
    }


def optimization(config, families, train_until=70):
    candidates = []
    for mode in sweep.MODES:
        overrides = {families[0]: 0.0}
        thresholds = [0 if family == families[0] else 1 for family in families]
        candidates.append(
            {
                "selection_mode": mode,
                "selected_style": "per_family",
                "cutoff_percent": config["auto-step-percent"],
                "family_overrides": overrides,
                "threshold_ticks": thresholds,
                "all_family_thresholds": {
                    family: overrides.get(family, config["auto-step-percent"]) for family in families
                },
            }
        )
    return {
        "configuration": config,
        "train_until": train_until,
        "family_names": list(families),
        "candidates": candidates,
    }


@pytest.fixture
def setup(monkeypatch):
    rows, config = history(), settings()
    families, _ = auto.family_activation_ticks(auto.sample_candidates(1, 81, 2), rows, config)
    policies = sweep.build_policies(optimization(config, families), config)
    monkeypatch.setattr(auto, "_models", models)
    return rows, config, policies


def test_full_production_grid_has_2008_predeclared_policies():
    config = settings(**{"auto-step-percent": 0.1})
    policies = sweep.build_policies(optimization(config, ["one", "two"]), config)
    assert len(policies) == 2008
    assert len({policy["id"] for policy in policies}) == 2008
    for mode in sweep.MODES:
        common = [policy for policy in policies if policy["mode"] == mode and policy["style"] == "common"]
        assert [policy["cutoff_percent"] for policy in common] == [tick / 10 for tick in range(501)]
        assert [policy["threshold_ticks"] for policy in common] == [[tick, tick] for tick in range(501)]
    assert [policy["id"] for policy in policies[-4:]] == [f"family:{mode}" for mode in sweep.MODES]


def test_frozen_configuration_and_redundant_thresholds_cannot_drift():
    config = settings()
    original = optimization(config, ["one", "two"])
    with pytest.raises(ValueError, match="frozen optimization"):
        sweep.build_policies(original, {**config, "auto-seed": 99})
    corrupted = deepcopy(original)
    corrupted["candidates"][0]["threshold_ticks"][1] = 7
    with pytest.raises(ValueError, match="ticks disagree"):
        sweep.build_policies(corrupted, config)
    corrupted = deepcopy(original)
    corrupted["candidates"].pop()
    with pytest.raises(ValueError, match="exactly one"):
        sweep.build_policies(corrupted, config)


def test_sweep_equals_actual_learner_filter_and_shared_rank_for_all_modes(setup):
    rows, config, policies = setup
    arrays, metadata = sweep.generate_frame(rows, 81, policies, config)
    for policy_index in [0, 1, 11, 12, 22, 23, 33, 34, 44, 45, 46, 47]:
        policy = policies[policy_index]
        learned = learn_occurrence_exclusion(
            rows,
            {
                **config,
                "occurrence-cutoff-percent": policy["cutoff_percent"],
                "occurrence-family-overrides": policy["family_overrides"],
            },
        )
        learned.update(fingerprint="sweep_test", train_until=80)
        retained, _ = filter_occurrence_pool(arrays["candidates"], learned)
        assert arrays["reservoir_survivors"][policy_index] == len(retained)
        count = min(config["auto-tickets"], len(retained))
        assert arrays["feasible_counts"][policy_index] == count
        if count:
            ranked, _ = auto.rank_candidates(
                arrays["candidates"][retained],
                rows,
                policy["mode"],
                config["auto-seed"],
                num_sets=count,
                models=models(rows, 0),
            )
            assert np.array_equal(arrays["candidates"][arrays["selected_indices"][policy_index, :count]], ranked)
        assert np.all(arrays["selected_indices"][policy_index, count:] == -1)
    assert metadata["train_until"] == 80 and metadata["round"] == 81
    assert metadata["labels_used"] is False
    assert metadata["history_sha256"] == models(rows, 0)["metadata"]["history_sha256"]


def test_future_ids_are_rejected_before_any_number_payload(setup):
    rows, config, policies = setup

    class Poison:
        def __iter__(self):
            raise AssertionError("Number payload should never be touched")

        def __array__(self, *args, **kwargs):
            raise AssertionError("Number payload should never be touched")

    with pytest.raises(ValueError, match="target or future"):
        sweep.generate_frame([(80, Poison()), (81, Poison())], 81, policies, config)
    with pytest.raises(ValueError, match="next round"):
        sweep.generate_frame(rows, 82, policies, config)
    bad_policy = deepcopy(policies[0])
    bad_policy["calibration_train_until"] = 81
    with pytest.raises(ValueError, match="Policy calibration"):
        sweep.generate_frame(rows, 81, [bad_policy], config)


def test_shared_work_is_computed_once_and_frames_are_reproducible(setup, monkeypatch):
    rows, config, policies = setup
    calls = {"sample": 0, "activation": 0, "models": 0, "rank": 0}

    def track(name, function):
        def wrapped(*args, **kwargs):
            calls[name] += 1
            return function(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(auto, "sample_candidates", track("sample", auto.sample_candidates))
    monkeypatch.setattr(auto, "family_activation_ticks", track("activation", auto.family_activation_ticks))
    monkeypatch.setattr(auto, "_models", track("models", auto._models))
    monkeypatch.setattr(auto, "_ranking_order", track("rank", auto._ranking_order))
    first, _ = sweep.generate_frame(rows, 81, policies, config)
    assert calls == {"sample": 1, "activation": 1, "models": 1, "rank": 4}
    second, _ = sweep.generate_frame(rows, 81, policies, config)
    assert all(np.array_equal(first[name], second[name]) for name in first)


def grade_fixture(monkeypatch, surviving=7):
    rows = history()
    candidates = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [1, 2, 3, 4, 5, 7],
            [1, 2, 3, 4, 5, 8],
            [1, 2, 3, 4, 8, 9],
            [1, 2, 3, 8, 9, 10],
            [1, 2, 8, 9, 10, 11],
            [10, 11, 12, 13, 14, 15],
        ],
        dtype=np.uint8,
    )
    config = settings(**{"auto-candidate-count": 7, "auto-tickets": 7})
    ticks = np.zeros((1, 7), dtype=np.uint16)
    ticks[:, :surviving] = 11
    monkeypatch.setattr(auto, "sample_candidates", lambda *_: candidates)
    monkeypatch.setattr(auto, "family_activation_ticks", lambda *_: (["one"], ticks))
    monkeypatch.setattr(auto, "_models", models)
    policies = sweep.build_policies(optimization(config, ["one"]), config)[:1]
    return sweep.generate_frame(rows, 81, policies, config)


def test_phase_two_grader_distinguishes_all_five_ranks(monkeypatch):
    arrays, metadata = grade_fixture(monkeypatch)
    result = sweep.grade_frame(arrays, metadata, {"round": 81, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7})[0]
    assert result["rank_counts"] == {str(rank): 1 for rank in range(1, 6)}
    assert result["any_prizes"] == 5 and result["four_plus_prizes"] == 4 and result["fifth_prizes"] == 1
    assert result["tickets"] == 7 and result["full_budget"] is True and result["partial_stats"] is None


@pytest.mark.parametrize("surviving", [0, 3])
def test_insufficient_portfolios_stay_partial_and_are_never_zero_scored(monkeypatch, surviving):
    arrays, metadata = grade_fixture(monkeypatch, surviving=surviving)
    assert arrays["feasible_counts"].tolist() == [surviving]
    assert arrays["reservoir_survivors"].tolist() == [surviving]
    assert np.all(arrays["selected_indices"][0, surviving:] == -1)
    result = sweep.grade_frame(arrays, metadata, {"round": 81, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7})[0]
    assert result["any_prizes"] is None and result["rank_counts"] is None
    assert result["partial_stats"]["any_prizes"] == surviving
    assert result["tickets"] == surviving and result["full_budget"] is False


@pytest.mark.parametrize("tamper", ["duplicate", "padding", "count", "order", "dtype"])
def test_grader_rejects_corrupted_frame_arrays(monkeypatch, tamper):
    arrays, metadata = grade_fixture(monkeypatch)
    if tamper == "duplicate":
        arrays["selected_indices"][0, 0] = arrays["selected_indices"][0, 1]
    elif tamper == "padding":
        arrays["selected_indices"][0, 0] = -1
    elif tamper == "count":
        arrays["feasible_counts"][0] = 6
    elif tamper == "order":
        arrays["ranking_orders"][0, 0] = arrays["ranking_orders"][0, 1]
    else:
        arrays["selected_indices"] = arrays["selected_indices"].astype(np.int64)
    with pytest.raises(ValueError):
        sweep.grade_frame(arrays, metadata, {"round": 81, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7})


@pytest.mark.parametrize(
    "label",
    [
        {"round": 82, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7},
        {"round": 81, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 6},
        {"round": 81, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 46},
    ],
)
def test_grader_rejects_wrong_round_and_invalid_bonus(monkeypatch, label):
    arrays, metadata = grade_fixture(monkeypatch)
    with pytest.raises(ValueError):
        sweep.grade_frame(arrays, metadata, label)
