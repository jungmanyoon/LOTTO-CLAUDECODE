"""Joint OR budgets, causal history and greedy maximality without optimality claims."""

import copy
import itertools
import operator

import numpy as np
import pytest

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.joint_preservation_policy import historical_masks, select_policy


DEFAULT_WINDOWS = (30, 60, 90, 120, 200)


def historical(winners, windows=DEFAULT_WINDOWS):
    winners = np.asarray(winners, dtype=bool)
    return {
        "winner_masks": winners,
        "opportunities": np.tile(windows, (len(winners), 1)).astype(np.int64),
        "window_rounds": list(range(1, max(windows) + 1)),
        "windows": list(windows),
        "condition_ids": [str(index) for index in range(len(winners))],
        "train_until": max(windows),
        "round_num": max(windows) + 1,
    }


def packed(rows):
    return np.packbits(np.asarray(rows, dtype=bool), axis=1, bitorder="little")


@pytest.fixture(scope="module")
def history_rows():
    odd, even = [1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 12]
    return [(index + 1, odd if value else even) for index, value in enumerate([1, 1, 1, 0, 0, 1, 1, 0])]


@pytest.fixture(scope="module")
def catalog(history_rows):
    return catalog_api.build_catalog(history_rows)


def scalar_events(row, values, known, rounds):
    operations = {"eq": operator.eq, "le": operator.le, "ge": operator.ge, "lt": operator.lt, "gt": operator.gt}
    opportunities, hits = [], []
    for index, value in enumerate(values):
        active = bool(known[index])
        if active and row["context"] is not None:
            context = row["context"]
            if index == 0 or not known[index - 1] or rounds[index] != rounds[index - 1] + 1:
                active = False
            else:
                previous, cursor, length = values[index - 1], index - 2, 1
                while cursor >= 0:
                    if not known[cursor] or values[cursor] != previous or rounds[cursor + 1] != rounds[cursor] + 1:
                        break
                    length += 1
                    cursor -= 1
                active = previous == context["value"] and length == context["length"]
        opportunities.append(bool(active))
        condition = value not in row["value"] if row["op"] == "not_in" else operations[row["op"]](value, row["value"])
        hits.append(bool(active and condition))
    return np.asarray(opportunities), np.asarray(hits)


def test_historical_all_conditions_match_scalar_context_and_shared_full_extraction(monkeypatch, history_rows, catalog):
    original = catalog_api._history_features
    calls = []

    def counted(rows):
        calls.append([number for number, _ in rows])
        return original(rows)

    monkeypatch.setattr(catalog_api, "_history_features", counted)
    before = copy.deepcopy(catalog)
    result = historical_masks(catalog, history_rows, (3, 5, 8))
    assert calls == [list(range(1, 9))]
    observations, known, _, _ = original([(number, np.asarray(ticket)) for number, ticket in history_rows])
    assert result["winner_masks"].shape == (len(catalog["conditions"]), 8)
    assert result["opportunities"].shape == (len(catalog["conditions"]), 3)
    assert result["window_rounds"] == list(range(1, 9))
    assert result["condition_ids"] == [row["id"] for row in catalog["conditions"]]
    assert result["train_until"] == 8 and result["round_num"] == 9
    for index, condition in enumerate(catalog["conditions"]):
        available, hits = scalar_events(
            condition, observations[condition["feature"]], known[condition["feature"]], list(range(1, 9))
        )
        assert np.array_equal(result["winner_masks"][index], hits), condition["id"]
        assert result["opportunities"][index].tolist() == [int(available[-window:].sum()) for window in (3, 5, 8)]
    assert catalog == before


def test_left_boundary_retains_prior_run_and_match_reference(history_rows, catalog):
    result = historical_masks(catalog, history_rows, (1, 5))
    context = {"kind": "exact_run", "value": 6, "length": 3}
    index = next(
        index
        for index, row in enumerate(catalog["conditions"])
        if (row["feature"], row["op"], row["value"], row["context"]) == ("odd_count", "eq", 6, context)
    )
    assert result["opportunities"][index].tolist() == [0, 1]
    assert not result["winner_masks"][index].any()
    matched = next(
        index
        for index, row in enumerate(catalog["conditions"])
        if (row["feature"], row["op"], row["value"], row["context"]) == ("history_max_match", "eq", 6, None)
    )
    assert result["winner_masks"][matched, -1]
    assert result["opportunities"][matched].tolist() == [1, 5]


def test_gap_resets_exact_run(history_rows):
    rows = [(number if number < 4 else number + 1, ticket) for number, ticket in history_rows]
    source = catalog_api.build_catalog(rows)
    result = historical_masks(source, rows, (8,))
    context = {"kind": "exact_run", "value": 6, "length": 3}
    index = next(
        index
        for index, row in enumerate(source["conditions"])
        if (row["feature"], row["op"], row["value"], row["context"]) == ("odd_count", "eq", 6, context)
    )
    assert result["opportunities"][index].tolist() == [0]
    assert result["window_rounds"] == [1, 2, 3, 5, 6, 7, 8, 9]


@pytest.mark.parametrize("change", ["different_numbers", "missing_row", "recalibrated", "future_clause"])
def test_history_identity_and_cutoff_reject_before_feature_extraction(monkeypatch, history_rows, catalog, change):
    source, rows = copy.deepcopy(catalog), copy.deepcopy(history_rows)
    if change == "different_numbers":
        rows[0] = (1, [13, 15, 17, 19, 21, 23])
    elif change == "missing_row":
        rows = rows[1:]
    elif change == "recalibrated":
        source["calibration_window"] = {"start": 1, "end": 8, "draws": 8}
    else:
        source["conditions"][0]["train_until"] = 9

    def forbidden(_rows):
        raise AssertionError("Invalid history must fail before feature extraction")

    monkeypatch.setattr(catalog_api, "_history_features", forbidden)
    with pytest.raises(ValueError):
        historical_masks(source, rows, (3,))


def test_future_identifier_rejected_before_number_payload(history_rows, catalog):
    class Poison:
        def __iter__(self):
            raise AssertionError("Future target payload accessed")

    with pytest.raises(ValueError, match="target or future"):
        historical_masks(catalog, [*history_rows, (9, Poison())], (3,))


def test_insufficient_declared_history_is_not_silently_shortened(history_rows, catalog):
    with pytest.raises(ValueError):
        historical_masks(catalog, history_rows)


@pytest.mark.parametrize("target,expected", [(95, [1, 3, 4, 6, 10]), (90, [3, 6, 9, 12, 20]), (100, [0] * 5)])
def test_integer_floor_caps_apply_to_joint_policy(target, expected):
    masks = np.zeros((1, 31), dtype=bool)
    masks[0, 0] = True
    result = select_policy(packed(masks), historical(np.zeros((1, 200))), target, n_candidates=31)
    assert result["window_loss_caps"] == expected
    assert result["removal_cap"] == 31 * (100 - target) // 100
    assert result["future_preservation_guaranteed"] is False
    if target == 100:
        assert result["selected_indices"] == [] and result["removed"] == 0


def test_candidate_cap_is_shared_across_every_filter_not_separate_allowances():
    masks = np.zeros((10, 100), dtype=bool)
    for index in range(10):
        start, end = 4 * index, 4 * index + 4
        masks[index, start:end] = True
    result = select_policy(packed(masks), historical(np.zeros((10, 200))), 95, n_candidates=100)
    assert result["eligible_indices"] == list(range(10))
    assert result["selected_indices"] == [0]
    assert result["removed"] == 4 and result["removal_cap"] == 5


def test_overlapping_winner_losses_are_charged_only_once_in_the_union():
    masks = np.zeros((3, 100), dtype=bool)
    for index in range(3):
        start, end = 2 * index, 2 * index + 2
        masks[index, start:end] = True
    winners = np.zeros((3, 200), dtype=bool)
    winners[:, -1] = True
    result = select_policy(packed(masks), historical(winners), 95, n_candidates=100)
    assert result["selected_indices"] == [0, 1]
    assert result["window_losses"] == [1] * 5
    assert result["removed"] == 4


def test_distinct_winner_losses_can_block_an_otherwise_feasible_candidate_union():
    masks = np.zeros((2, 100), dtype=bool)
    masks[0, :2], masks[1, 2:4] = True, True
    winners = np.zeros((2, 200), dtype=bool)
    winners[0, -1], winners[1, -2] = True, True
    result = select_policy(packed(masks), historical(winners), 95, n_candidates=100)
    assert result["eligible_indices"] == [0, 1]
    assert result["selected_indices"] == [0]
    assert result["removed"] == 2 and result["window_losses"] == [1] * 5


def test_all_history_windows_are_simultaneous_constraints():
    masks = np.zeros((4, 100), dtype=bool)
    winners = np.zeros((4, 60), dtype=bool)
    for index in range(4):
        masks[index, index] = True
        winners[index, index] = True
    result = select_policy(packed(masks), historical(winners, (30, 60)), 95, n_candidates=100)
    assert result["selected_indices"] == [0, 1, 2]
    assert result["window_losses"] == [0, 3]
    assert result["window_loss_caps"] == [1, 3]


def test_unknown_zero_removal_and_individually_infeasible_conditions_are_separate():
    masks = np.zeros((5, 100), dtype=bool)
    masks[0, 0], masks[2, :6], masks[3, 1], masks[4, 2] = True, True, True, True
    winners = np.zeros((5, 200), dtype=bool)
    winners[3, -2:] = True
    evidence = historical(winners)
    evidence["opportunities"][0, 0] = 0
    result = select_policy(packed(masks), evidence, 95, n_candidates=100)
    assert result["eligible_indices"] == [4]
    assert result["selected_indices"] == [4]
    assert list(result["rejection_counts"].values()) == [1, 1, 1, 1]


@pytest.mark.parametrize("seed", range(12))
def test_greedy_result_is_feasible_and_maximal_against_exhaustive_small_subset_oracle(seed):
    rng = np.random.default_rng(seed)
    masks = rng.random((6, 64)) < 0.045
    winners = rng.random((6, 20)) < 0.035
    evidence = historical(winners, (10, 20))
    result = select_policy(packed(masks), evidence, 90, n_candidates=64)
    cap, loss_caps = result["removal_cap"], result["window_loss_caps"]

    def feasibility(indices):
        union = masks[indices].any(axis=0)
        lost = winners[indices].any(axis=0)
        return int(union.sum()) <= cap and all(int(lost[-w:].sum()) <= c for w, c in zip((10, 20), loss_caps)), union

    selected = result["selected_indices"]
    valid, union = feasibility(selected)
    assert valid and int(union.sum()) == result["removed"]
    assert np.array_equal(np.unpackbits(result["union_mask"], bitorder="little")[:64], union)
    assert sum(step["additional_removed"] for step in result["steps"]) == result["removed"]
    optimum = 0
    for bits in itertools.product((False, True), repeat=6):
        indices = [index for index, present in enumerate(bits) if present]
        valid_subset, subset_union = feasibility(indices)
        if valid_subset:
            optimum = max(optimum, int(subset_union.sum()))
    assert result["removed"] <= optimum
    for index in set(range(6)) - set(selected):
        valid_extension, extended = feasibility([*selected, index])
        assert not valid_extension or int(extended.sum()) == result["removed"]


def test_greedy_can_be_maximal_while_a_different_subset_removes_more():
    masks = np.zeros((3, 100), dtype=bool)
    masks[0, :6], masks[1, 6:11], masks[2, 11:16] = True, True, True
    result = select_policy(packed(masks), historical(np.zeros((3, 30)), (30,)), 90, n_candidates=100)
    assert result["selected_indices"] == [0] and result["removed"] == 6
    assert int(masks[[1, 2]].any(axis=0).sum()) == result["removal_cap"] == 10
    assert result["optimality"] == "greedy maximal feasible; not global optimum"


def test_duplicate_masks_use_stable_original_index_ties_without_double_counting():
    masks = np.zeros((3, 100), dtype=bool)
    masks[:, :3] = True
    evidence = historical(np.zeros((3, 30)), (30,))
    first = select_policy(packed(masks), evidence, 95, n_candidates=100)
    second = select_policy(packed(masks), evidence, 95, n_candidates=100)
    assert first["selected_indices"] == second["selected_indices"] == [0]
    assert first["steps"] == second["steps"]


def test_empty_candidate_condition_set_is_valid():
    result = select_policy(
        np.zeros((0, 13), dtype=np.uint8), historical(np.zeros((0, 30)), (30,)), 95, n_candidates=100
    )
    assert result["selected_indices"] == [] and result["eligible_indices"] == []
    assert result["union_mask"].tolist() == [0] * 13
    assert result["window_losses"] == [0]


def test_explicit_candidate_cap_allows_more_removal_without_relaxing_historical_95_percent():
    masks = np.zeros((3, 100), dtype=bool)
    masks[0, :40], masks[1, 40:50], masks[2, 50:60] = True, True, True
    winners = np.zeros((3, 200), dtype=bool)
    winners[0, -1], winners[1, -2] = True, True
    winners[2, -2:] = True
    evidence = historical(winners)
    default = select_policy(packed(masks), evidence, 95, n_candidates=100)
    explicit = select_policy(packed(masks), evidence, 95, n_candidates=100, candidate_removal_cap=60)
    assert default["removal_cap"] == 5 and default["removal_cap_source"] == "target_regularizer"
    assert default["selected_indices"] == []
    assert explicit["removal_cap_source"] == "explicit" and explicit["removal_cap"] == 60
    assert explicit["removed"] == 40 and explicit["selected_indices"] == [0]
    assert explicit["eligible_indices"] == [0, 1]
    assert explicit["window_loss_caps"] == default["window_loss_caps"] == [1, 3, 4, 6, 10]
    assert explicit["window_losses"] == [1] * 5


def test_explicit_cap_can_reserve_exactly_1000_candidates():
    masks = np.zeros((2, 2000), dtype=bool)
    masks[0, :600], masks[1, 600:1000] = True, True
    result = select_policy(
        packed(masks), historical(np.zeros((2, 30)), (30,)), 95, n_candidates=2000, candidate_removal_cap=1000
    )
    assert result["removed"] == 1000 and result["remaining"] == 1000
    assert result["window_loss_caps"] == [1]


def test_explicit_zero_cap_retains_all_candidates():
    masks = np.zeros((1, 100), dtype=bool)
    masks[0, 0] = True
    result = select_policy(
        packed(masks), historical(np.zeros((1, 30)), (30,)), 90, n_candidates=100, candidate_removal_cap=0
    )
    assert result["selected_indices"] == [] and result["removed"] == 0
    assert result["remaining"] == 100 and result["removal_cap_source"] == "explicit"
    assert result["window_loss_caps"] == [3]


def test_explicit_cap_requires_valid_integer_and_at_least_one_survivor():
    for cap in (-1, True, 5.0, 100, 101):
        with pytest.raises(ValueError):
            select_policy(
                np.zeros((1, 13), dtype=np.uint8),
                historical(np.zeros((1, 30)), (30,)),
                95,
                n_candidates=100,
                candidate_removal_cap=cap,
            )


@pytest.mark.parametrize("target", [0, 101, True, 95.0, -1])
def test_invalid_targets_are_rejected(target):
    with pytest.raises(ValueError):
        select_policy(np.zeros((1, 13), dtype=np.uint8), historical(np.zeros((1, 30)), (30,)), target, n_candidates=100)


@pytest.mark.parametrize("count", [0, -1, True, 100.0])
def test_invalid_candidate_counts_are_rejected(count):
    with pytest.raises(ValueError):
        select_policy(np.zeros((1, 13), dtype=np.uint8), historical(np.zeros((1, 30)), (30,)), n_candidates=count)


@pytest.mark.parametrize("case", ["padding", "dtype", "width", "dimension"])
def test_invalid_candidate_packed_masks_are_rejected(case):
    masks = np.zeros((1, 13), dtype=np.uint8)
    if case == "padding":
        masks[0, -1] = 128
    elif case == "dtype":
        masks = masks.astype(np.int64)
    elif case == "width":
        masks = masks[:, :-1]
    else:
        masks = masks.ravel()
    with pytest.raises(ValueError):
        select_policy(masks, historical(np.zeros((1, 30)), (30,)), n_candidates=100)


@pytest.mark.parametrize(
    "case",
    [
        "not_dict",
        "rounds_missing",
        "duplicate_round",
        "invalid_round",
        "wrong_maximum",
        "wrong_cutoff",
        "future_target",
        "winner_dtype",
        "winner_width",
        "opportunity_dtype",
        "opportunity_shape",
        "negative_opportunity",
        "excess_opportunity",
        "loss_exceeds_opportunity",
        "condition_count",
        "duplicate_id",
    ],
)
def test_invalid_historical_evidence_is_rejected(case):
    evidence = historical(np.zeros((2, 30)), (30,))
    if case == "not_dict":
        evidence = None
    elif case == "rounds_missing":
        evidence["window_rounds"] = []
    elif case == "duplicate_round":
        evidence["window_rounds"][1] = 1
    elif case == "invalid_round":
        evidence["window_rounds"][0] = True
    elif case == "wrong_maximum":
        evidence["windows"] = [20]
    elif case == "wrong_cutoff":
        evidence["train_until"] = 29
    elif case == "future_target":
        evidence["round_num"] = 30
    elif case == "winner_dtype":
        evidence["winner_masks"] = evidence["winner_masks"].astype(np.uint8)
    elif case == "winner_width":
        evidence["winner_masks"] = evidence["winner_masks"][:, :-1]
    elif case == "opportunity_dtype":
        evidence["opportunities"] = evidence["opportunities"].astype(bool)
    elif case == "opportunity_shape":
        evidence["opportunities"] = np.ones((2, 2), dtype=np.int64)
    elif case == "negative_opportunity":
        evidence["opportunities"][0, 0] = -1
    elif case == "excess_opportunity":
        evidence["opportunities"][0, 0] = 31
    elif case == "loss_exceeds_opportunity":
        evidence["opportunities"][0, 0] = 0
        evidence["winner_masks"][0, 0] = True
    elif case == "condition_count":
        evidence["condition_ids"] = ["only one"]
    else:
        evidence["condition_ids"] = ["same", "same"]
    with pytest.raises(ValueError):
        select_policy(np.zeros((2, 13), dtype=np.uint8), evidence, n_candidates=100)
