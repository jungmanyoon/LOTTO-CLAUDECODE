"""Joint exclusion limits, chronological isolation, and original baseline parity."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from src.core import automatic_thresholds as auto
from src.core import balanced_thresholds as balanced


pytestmark = pytest.mark.unit


def settings(count=20, **changes):
    return {
        "auto-tuning-rounds": count,
        "auto-selection-rounds": count,
        "auto-candidate-count": 8,
        "auto-tickets": 4,
        "auto-step-percent": 25.0,
        "auto-max-percent": 50.0,
        "auto-coordinate-passes": 2,
        "balanced-loss-budgets": [0.05, 0.10, 0.20],
        **changes,
    }


def frames(start=100, count=20):
    result = []
    for index in range(count):
        ticks = np.full((2, 8), 3, dtype=np.uint16)
        ticks[0, 0] = 1
        ticks[1, 1] = 1
        winner = np.asarray([1 if index == 0 else 3, 1 if index == 1 else 3], dtype=np.uint16)
        round_num = start + index
        result.append(
            {
                "round": round_num,
                "train_until": round_num - 1,
                "families": ("first", "second"),
                "ticks": ticks,
                "winner_ticks": winner,
                "hits": np.asarray([0, 0, 3, 3, 4, 4, 0, 0], dtype=np.uint8),
                "orders": {mode: np.arange(8, dtype=np.int32) for mode in balanced.MODES},
                "candidate_sha256": hashlib.sha256(str(round_num).encode()).hexdigest(),
            }
        )
    return result


def test_joint_loss_is_union_across_filters_in_both_windows():
    result = balanced.optimize_frames(frames(), frames(200), settings())
    common = next(row for row in result["common_grid"] if row["id"] == "common:uniform:001")
    assert common["tuning"]["winning_combinations_excluded"] == 2
    assert [row["eligible"] for row in common["tuning_risk"]] == [False, True, True]
    for metric in balanced.METRICS:
        selected = result["selected"][metric]
        assert selected["selected_loss_budget"] == 0.05
        assert selected["threshold_ticks"] in ([1, 0], [0, 1])
        assert selected["tuning"]["winning_combinations_retained"] == 19
        assert selected["validation"]["winning_combinations_retained"] == 19
        assert selected["tuning"]["full_budget"] and selected["validation"]["full_budget"]
    assert len(result["common_grid"]) == 6 * 3
    assert all(row["compared_modes"] == list(balanced.MODES) for row in result["mode_preselection"])
    balanced_trace = [row for row in result["coordinate_trace"] if row["scope"] == "balanced"]
    assert any(row["pass"] == 2 and row["group_index"] == 1 for row in balanced_trace)
    assert result["filter_off_candidate"] is False
    json.dumps(result)


def test_original_four_mode_baseline_reproduces_existing_search_exactly():
    tuning, validation, config = frames(), frames(200), balanced._settings(settings())
    result = balanced.optimize_frames(tuning, validation, config)
    originals = []
    zero = np.zeros(2, dtype=np.uint16)
    for mode in auto.MODES:
        curve, _ = auto._curve(tuning, mode, zero, [0, 1], config)
        common_tick = max(range(3), key=lambda tick: auto._objective(curve[tick], np.full(2, tick), tick, config, 20))
        current, raw = np.full(2, common_tick, dtype=np.uint16), curve[common_tick].copy()
        originals.extend(
            [
                auto._policy_record(mode, "literal0", 0, zero, tuning[0]["families"], curve[0], 20, config),
                auto._policy_record(mode, "common", common_tick, current, tuning[0]["families"], raw, 20, config),
            ]
        )
        for _ in range(2):
            changed = False
            for group in auto._groups(tuning, tuning[0]["families"]):
                choices, effective = auto._curve(tuning, mode, current, group, config)
                best, best_raw = current.copy(), raw.copy()
                objective = auto._objective(raw, current, common_tick, config, 20)
                for tick in auto._coordinate_ticks(effective, common_tick):
                    candidate = current.copy()
                    candidate[group] = tick
                    score = auto._objective(choices[tick], candidate, common_tick, config, 20)
                    if score > objective:
                        best, best_raw, objective = candidate, choices[tick].copy(), score
                changed |= not np.array_equal(best, current)
                current, raw = best, best_raw
            if not changed:
                break
        originals.append(
            auto._policy_record(mode, "per_family", common_tick, current, tuning[0]["families"], raw, 20, config)
        )

    def objective(record):
        raw, _ = auto._evaluate(validation, record["selection_mode"], np.asarray(record["threshold_ticks"]), config)
        return (
            *auto._objective(raw, np.asarray(record["threshold_ticks"]), record["common_tick"], config, 20),
            -len(record["family_overrides"]),
            -auto.MODES.index(record["selection_mode"]),
        )

    expected = max(originals, key=objective)
    actual = result["baseline_selected"]
    assert all(
        actual[key] == expected[key]
        for key in ("selection_mode", "threshold_ticks", "selected_style", "family_overrides")
    )


def test_zero_unseen_exclusions_are_preserved_and_no_feasible_band_is_explicit():
    tuning, validation = frames(), frames(200)
    for window in (tuning, validation):
        for frame in window:
            frame["winner_ticks"][:] = 0
    result = balanced.optimize_frames(tuning, validation, settings())
    assert result["selected"] == {"any_prize": None, "four_plus": None}
    assert all(row["status"] == "no_feasible_policy" for row in result["decisions"].values())
    assert all(row["mode"] is None for row in result["mode_preselection"])
    assert all(min(row["threshold_ticks"]) >= 0 for row in result["candidates"])
    assert result["baseline_selected"] is not None


def test_stricter_band_fallback_is_explicit_and_measured_on_selection():
    tuning, validation = frames(), frames(200)
    for index in (0, 1):
        validation[index]["winner_ticks"][:] = 0
    result = balanced.optimize_frames(tuning, validation, settings())
    for metric in balanced.METRICS:
        assert result["selected"][metric]["selected_loss_budget"] == 0.10
        assert result["decisions"][metric]["rejected_stricter_budgets"] == [0.05]
        assert result["decisions"][metric]["fallback"] == "strictest_feasible_preregistered_band"


def test_insufficient_sample_never_competes_as_full_budget():
    tuning, validation = frames(), frames(200)
    for frame in validation:
        frame["ticks"][:, :5] = 0
    result = balanced.optimize_frames(tuning, validation, settings())
    assert result["baseline_selected"] is None
    assert all(value is None for value in result["selected"].values())
    assert all(row["validation"]["comparable_any_prizes"] is None for row in result["candidates"])
    assert all(not row["validation"]["full_budget"] for row in result["candidates"])


def test_selection_labels_are_read_only_after_candidates_freeze(monkeypatch):
    state = {"frozen": False}
    original = balanced.LOGGER.info

    def info(message, *args, **kwargs):
        if "frozen" in message:
            state["frozen"] = True
        return original(message, *args, **kwargs)

    class Guard(dict):
        def get(self, key, default=None):
            if key in {"hits", "winner_ticks", "ticks", "orders"}:
                assert state["frozen"], "Selection data read before candidate freeze"
            return super().get(key, default)

    monkeypatch.setattr(balanced.LOGGER, "info", info)
    result = balanced.optimize_frames(frames(), [Guard(frame) for frame in frames(200)], settings())
    frozen = [(row["id"], row["selection_mode"], row["threshold_ticks"]) for row in result["candidates"]]
    expected = hashlib.sha256(json.dumps(frozen, separators=(",", ":")).encode()).hexdigest()
    assert expected == result["finalist_fingerprint_before_selection"]


def test_selection_outcomes_do_not_change_train_derived_candidates_or_mode_preselection():
    tuning, validation = frames(), frames(200)
    before = deepcopy(tuning)
    first = balanced.optimize_frames(tuning, validation, settings())
    for frame in validation:
        frame["hits"] = 6 - frame["hits"]
        frame["winner_ticks"][:] = 1
    second = balanced.optimize_frames(tuning, validation, settings())
    assert first["finalist_fingerprint_before_selection"] == second["finalist_fingerprint_before_selection"]
    assert first["mode_preselection"] == second["mode_preselection"]
    assert first["coordinate_trace"] == second["coordinate_trace"]
    for left, right in zip(tuning, before):
        assert np.array_equal(left["ticks"], right["ticks"])
        assert np.array_equal(left["hits"], right["hits"])


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda rows: rows[0].update(train_until=rows[0]["round"]), "strictly before"),
        (lambda rows: rows.reverse(), "chronological"),
        (lambda rows: rows[0].update(families=("duplicate", "duplicate")), "unique filter"),
        (lambda rows: rows[0].update(candidate_sha256="bad"), "SHA-256"),
        (lambda rows: rows[0]["orders"].pop("tree"), "all six"),
        (lambda rows: rows[0]["orders"].update(tree=np.zeros(8, dtype=int)), "permutation"),
        (lambda rows: rows[0].update(hits=np.full(8, 7, dtype=int)), "Invalid hits"),
        (lambda rows: rows[0].update(ticks=np.full((2, 8), -1, dtype=int)), "Invalid ticks"),
    ],
)
def test_bad_frame_provenance_and_array_contracts_rejected(change, error):
    tuning = frames()
    change(tuning)
    with pytest.raises(ValueError, match=error):
        balanced.optimize_frames(tuning, frames(200), settings())


def test_overlapping_windows_and_config_drift_rejected():
    with pytest.raises(ValueError, match="disjoint"):
        balanced.optimize_frames(frames(), frames(110), settings())
    with pytest.raises(ValueError, match="Frame counts"):
        balanced.optimize_frames(frames(), frames(200), settings(19))
    with pytest.raises(ValueError, match="family order"):
        bad = frames(200)
        bad[0]["families"] = ("second", "first")
        balanced.optimize_frames(frames(), bad, settings())


@pytest.mark.parametrize("budgets", [[], [0.1, 0.05], [0.05, 0.05], [float("nan")], [True], [-0.1], [1.0], "0.05"])
def test_invalid_loss_budgets_rejected(budgets):
    with pytest.raises(ValueError):
        balanced.optimize_frames(frames(), frames(200), settings(**{"balanced-loss-budgets": budgets}))


def test_bounded_passes_and_integer_loss_limits():
    with pytest.raises(ValueError, match="two coordinate"):
        balanced.optimize_frames(frames(), frames(200), settings(**{"auto-coordinate-passes": 3}))
    assert balanced._loss_limit(30, 0.05) == 1
    assert balanced._loss_limit(60, 0.05) == 3
    assert balanced._loss_limit(30, 0.10) == 3


def test_pareto_frontier_keeps_tradeoffs_and_rejects_dominated_points():
    def record(identifier, any_prizes, four_plus, retained, survivors, full=True):
        return {
            "id": identifier,
            "tuning": {
                "full_budget": full,
                "any_prizes": any_prizes,
                "four_plus_prizes": four_plus,
                "winning_combinations_retained": retained,
                "mean_sample_survivors": survivors,
            },
        }

    rows = [
        record("safe", 10, 1, 20, 100),
        record("prizes", 20, 2, 18, 50),
        record("dominated", 9, 1, 19, 101),
        record("partial", 100, 100, 20, 1, False),
    ]
    assert balanced._pareto_ids(rows, "tuning") == ["safe", "prizes"]
    assert balanced._pareto_ids([rows[-1]], "tuning") == []


def test_curve_cache_ignores_current_threshold_inside_the_varied_group():
    search = balanced._Search(frames(), balanced._settings(settings()), ("first", "second"))
    first = search.curve("uniform", np.asarray([0, 0]), [0])
    second = search.curve("uniform", np.asarray([2, 0]), [0])
    assert first is second
    assert search.cache_hits == 1 and search.curve_calls == 1
