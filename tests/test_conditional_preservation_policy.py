"""Context denominators, limited support and combined preservation constraints."""

import copy
import itertools
import math
from statistics import NormalDist

import numpy as np
import pytest

from src.core.conditional_preservation_policy import select_policy
from src.core.joint_preservation_policy import select_policy as select_joint_policy


def historical(winners, windows=(30, 60, 90, 120, 200)):
    winners = np.asarray(winners, dtype=bool)
    return {
        "winner_masks": winners,
        "opportunities": np.tile(windows, (len(winners), 1)).astype(np.int64),
        "window_rounds": list(range(1, max(windows) + 1)),
        "windows": list(windows),
        "condition_ids": [f"condition_{index}" for index in range(len(winners))],
        "train_until": max(windows),
        "round_num": max(windows) + 1,
    }


def packed(rows):
    return np.packbits(np.asarray(rows, dtype=bool), axis=1, bitorder="little")


def select(rows, evidence, target=95, **kwargs):
    return select_policy(packed(rows), evidence, target, n_candidates=rows.shape[1], min_tickets=1, **kwargs)


def test_rare_over_all_draws_but_certain_when_active_is_rejected():
    candidates = np.zeros((2, 100), dtype=bool)
    candidates[0, :90], candidates[1, 90:95] = True, True
    winners = np.zeros((2, 200), dtype=bool)
    winners[0, -1] = True
    evidence = historical(winners)
    evidence["opportunities"][0] = 1
    old = select_joint_policy(packed(candidates), evidence, 95, n_candidates=100, candidate_removal_cap=99)
    result = select(candidates, evidence)
    assert old["selected_indices"] == [0, 1] and old["removed"] == 95
    assert result["selected_indices"] == [1] and result["removed"] == 5
    decision = result["condition_decisions"][0]
    assert decision["window_losses"] == [1] * 5
    assert decision["window_conditional_loss_percent"] == [100.0] * 5
    assert decision["rejection_reasons"] == ["conditional_loss_rate_above_limit"]
    assert result["condition_decisions"][1]["condition_id"] == "condition_1"


@pytest.mark.parametrize("target,support", [(95, 20), (90, 10)])
def test_exact_conditional_threshold_is_inclusive_without_float_rounding(target, support):
    candidates = np.zeros((2, 100), dtype=bool)
    candidates[0, :3], candidates[1, 3:6] = True, True
    winners = np.zeros((2, 200), dtype=bool)
    winners[:, -1] = True
    evidence = historical(winners)
    evidence["opportunities"][0] = support
    evidence["opportunities"][1] = support - 1
    result = select(candidates, evidence, target)
    assert result["selected_indices"] == [0]
    assert result["condition_decisions"][0]["window_conditional_loss_percent"] == [100 - target] * 5
    assert "conditional_loss_rate_above_limit" in result["condition_decisions"][1]["rejection_reasons"]


def test_conditional_guard_checks_every_window_including_unsorted_windows():
    rows = np.zeros((1, 100), dtype=bool)
    rows[0, :3] = True
    winners = np.zeros((1, 200), dtype=bool)
    winners[0, -1] = True
    evidence = historical(winners, (200, 30, 90))
    evidence["opportunities"][0] = [200, 1, 90]
    result = select(rows, evidence)
    assert result["selected_indices"] == []
    assert result["condition_decisions"][0]["window_conditional_loss_percent"] == [0.5, 100.0, 100 / 90]


def test_zero_opportunity_is_unknown_even_when_no_winner_was_lost():
    rows = np.zeros((1, 100), dtype=bool)
    rows[0, :3] = True
    evidence = historical(np.zeros((1, 200)))
    evidence["opportunities"][0] = 0
    result = select(rows, evidence, confidence_level=0.95)
    decision = result["condition_decisions"][0]
    assert result["selected_indices"] == []
    assert decision["conditional_upper_bound"] is None
    assert decision["window_conditional_loss_percent"] == [None] * 5
    assert "unknown_opportunity_in_window" in decision["rejection_reasons"]
    assert "conditional_upper_bound_above_limit_or_unknown" in decision["rejection_reasons"]


def test_support_control_is_independent_from_zero_empirical_loss():
    rows = np.zeros((2, 100), dtype=bool)
    rows[0, :30], rows[1, 30:60] = True, True
    evidence = historical(np.zeros((2, 200)))
    evidence["opportunities"][0] = [1, 5, 8, 8, 10]
    empirical = select(rows, evidence)
    supported = select(rows, evidence, min_opportunities=5)
    assert empirical["selected_indices"] == [0, 1]
    assert supported["selected_indices"] == [1]
    assert supported["condition_decisions"][0]["rejection_reasons"] == ["insufficient_opportunities_in_window"]


def test_wilson_distinguishes_zero_of_one_from_zero_of_two_hundred():
    rows = np.zeros((2, 100), dtype=bool)
    rows[0, :40], rows[1, 40:80] = True, True
    evidence = historical(np.zeros((2, 200)))
    evidence["opportunities"][0] = 1
    empirical = select(rows, evidence)
    bound = select(rows, evidence, confidence_level=0.95)
    assert empirical["selected_indices"] == [0, 1]
    assert bound["selected_indices"] == [1]
    z_squared = NormalDist().inv_cdf(0.95) ** 2
    first, second = bound["condition_decisions"]
    assert first["conditional_upper_bound"] == pytest.approx(z_squared / (1 + z_squared))
    assert second["conditional_upper_bound"] == pytest.approx(z_squared / (200 + z_squared))
    assert first["conditional_upper_bound"] > 0.05 > second["conditional_upper_bound"]
    assert bound["conditional_guard"]["confidence_window"] == 200
    assert bound["future_preservation_guaranteed"] is False


def test_wilson_uses_largest_window_not_first_last_or_all_windows():
    rows = np.zeros((1, 100), dtype=bool)
    rows[0, :80] = True
    evidence = historical(np.zeros((1, 200)), (30, 200, 60))
    evidence["opportunities"][0] = [1, 200, 1]
    result = select(rows, evidence, confidence_level=0.95)
    assert result["selected_indices"] == [0]
    assert result["conditional_guard"]["confidence_window"] == 200
    assert result["conditional_guard"]["empirical_windows"] == [30, 200, 60]


def test_wilson_nonzero_upper_is_score_equation_root():
    rows = np.zeros((1, 100), dtype=bool)
    rows[0, :80] = True
    winners = np.zeros((1, 200), dtype=bool)
    winners[0, :3] = True
    evidence = historical(winners)
    result = select(rows, evidence, 90, confidence_level=0.95)
    bound = result["condition_decisions"][0]["conditional_upper_bound"]
    # Independent score inversion identity for the reported bound.
    score = (bound - 3 / 200) / math.sqrt(bound * (1 - bound) / 200)
    assert score == pytest.approx(NormalDist().inv_cdf(0.95))
    assert bound >= 3 / 200 and result["selected_indices"] == [0]


def test_overlapping_winner_losses_count_once_and_candidate_cap_only_reserves_tickets():
    rows = np.zeros((3, 2000), dtype=bool)
    rows[0, :400], rows[1, 400:800], rows[2, 800:1000] = True, True, True
    winners = np.zeros((3, 200), dtype=bool)
    winners[:, -1] = True
    result = select_policy(packed(rows), historical(winners), 95, n_candidates=2000)
    assert result["selected_indices"] == [0, 1, 2]
    assert result["window_losses"] == [1] * 5
    assert result["removed"] == 1000 and result["remaining"] == result["min_tickets"] == 1000
    assert result["removal_cap_source"] == "explicit"
    assert result["window_loss_caps"] == [1, 3, 4, 6, 10]


def test_joint_loss_budget_blocks_distinct_losses_even_if_each_guard_passes():
    rows = np.zeros((2, 100), dtype=bool)
    rows[0, :40], rows[1, 40:80] = True, True
    winners = np.zeros((2, 200), dtype=bool)
    winners[0, -1], winners[1, -2] = True, True
    result = select(rows, historical(winners))
    assert result["eligible_indices"] == [0, 1]
    assert result["selected_indices"] == [0]
    assert result["condition_decisions"][1]["rejection_reasons"] == ["joint_history_budget"]


def test_issuance_budget_and_existing_exclusions_have_distinct_decisions():
    rows = np.zeros((4, 100), dtype=bool)
    rows[0, :60], rows[1, :60], rows[2, 60:], rows[3, :] = True, True, True, True
    result = select(rows, historical(np.zeros((4, 200))))
    assert result["selected_indices"] == [0]
    assert result["condition_decisions"][1]["rejection_reasons"] == ["already_removed_by_selected_conditions"]
    assert result["condition_decisions"][2]["rejection_reasons"] == ["joint_candidate_budget"]
    assert result["condition_decisions"][3]["rejection_reasons"] == ["single_candidate_budget"]


def test_no_current_candidate_removal_is_ineligible_even_with_supported_past_context():
    rows = np.zeros((2, 100), dtype=bool)
    rows[1, :2] = True
    evidence = historical(np.zeros((2, 200)))
    result = select(rows, evidence)
    assert result["selected_indices"] == [1]
    assert result["condition_decisions"][0]["conditional_guard_passed"]
    assert result["condition_decisions"][0]["rejection_reasons"] == ["no_current_candidate_removal"]


def test_inputs_stay_unchanged_and_duplicate_mask_ties_are_deterministic():
    rows = np.zeros((3, 100), dtype=bool)
    rows[:, :50] = True
    evidence = historical(np.zeros((3, 200)))
    evidence["opportunities"][0] = 0
    original, candidates = copy.deepcopy(evidence), packed(rows)
    before = candidates.copy()
    first = select_policy(candidates, evidence, n_candidates=100, min_tickets=1)
    second = select_policy(candidates, evidence, n_candidates=100, min_tickets=1)
    assert first["selected_indices"] == second["selected_indices"] == [1]
    assert first["condition_decisions"] == second["condition_decisions"]
    assert first["steps"] == second["steps"]
    assert np.array_equal(candidates, before)
    for key, expected in original.items():
        if isinstance(expected, np.ndarray):
            assert np.array_equal(evidence[key], expected)
        else:
            assert evidence[key] == expected


@pytest.mark.parametrize("seed", range(8))
def test_small_exhaustive_oracle_confirms_guards_feasibility_and_maximality(seed):
    rng = np.random.default_rng(seed)
    rows = rng.random((6, 64)) < 0.15
    winners = rng.random((6, 60)) < 0.025
    evidence = historical(winners, (30, 60))
    evidence["opportunities"][0] = [max(1, int(winners[0, -30:].sum())), max(1, int(winners[0].sum()))]
    result = select(rows, evidence, 90)
    eligible = set(result["eligible_indices"])
    selected = result["selected_indices"]

    def feasible(indices):
        lost = winners[indices].any(axis=0)
        union = rows[indices].any(axis=0)
        return (
            set(indices).issubset(eligible)
            and int(union.sum()) <= 63
            and int(lost[-30:].sum()) <= 3
            and int(lost.sum()) <= 6
        ), int(union.sum())

    valid, removed = feasible(selected)
    assert valid and removed == result["removed"]
    optimum = 0
    for bits in itertools.product((False, True), repeat=len(rows)):
        indices = [index for index, included in enumerate(bits) if included]
        valid_subset, size = feasible(indices)
        if valid_subset:
            optimum = max(optimum, size)
    assert removed <= optimum
    for index in eligible - set(selected):
        valid_extension, size = feasible([*selected, index])
        assert not valid_extension or size == removed


def test_no_conditions_and_optional_ids_are_supported_without_changing_alignment():
    evidence = historical(np.zeros((0, 200)))
    result = select(np.zeros((0, 100), dtype=bool), evidence, confidence_level=0.95)
    assert result["selected_indices"] == [] and result["condition_decisions"] == []
    evidence = historical(np.zeros((1, 200)))
    evidence.pop("condition_ids")
    result = select(np.zeros((1, 100), dtype=bool), evidence)
    assert result["condition_decisions"][0]["condition_id"] is None


@pytest.mark.parametrize("level", [0.5, 0.0, 1.0, 1.1, True, "0.95", float("nan"), float("inf")])
def test_invalid_confidence_levels_fail(level):
    with pytest.raises(ValueError, match="confidence_level"):
        select(np.zeros((1, 100), dtype=bool), historical(np.zeros((1, 200))), confidence_level=level)


@pytest.mark.parametrize("field", ["min_tickets", "min_opportunities"])
@pytest.mark.parametrize("value", [0, -1, True, 1.0])
def test_integer_support_and_ticket_controls_fail_closed(field, value):
    with pytest.raises(ValueError, match=field):
        select_policy(
            packed(np.zeros((1, 100), dtype=bool)),
            historical(np.zeros((1, 200))),
            n_candidates=100,
            **{field: value},
        )


def test_ticket_budget_cannot_silently_shrink_below_request():
    with pytest.raises(ValueError, match="min_tickets"):
        select_policy(packed(np.zeros((1, 100), dtype=bool)), historical(np.zeros((1, 200))), n_candidates=100)
    result = select_policy(
        packed(np.ones((1, 100), dtype=bool)), historical(np.zeros((1, 200))), n_candidates=100, min_tickets=100
    )
    assert result["remaining"] == 100 and result["selected_indices"] == []


@pytest.mark.parametrize("target", [0, 101, True, 95.0])
def test_existing_target_validation_is_preserved(target):
    with pytest.raises(ValueError):
        select(np.zeros((1, 100), dtype=bool), historical(np.zeros((1, 200))), target)


@pytest.mark.parametrize("case", ["padding", "duplicate_id", "future", "loss_exceeds_opportunity"])
def test_invalid_source_evidence_and_candidate_padding_reject_before_screening(case):
    candidates = packed(np.zeros((2, 100), dtype=bool))
    evidence = historical(np.zeros((2, 200)))
    if case == "padding":
        candidates[0, -1] = 128
    elif case == "duplicate_id":
        evidence["condition_ids"][1] = evidence["condition_ids"][0]
    elif case == "future":
        evidence["round_num"] = 200
    else:
        evidence["opportunities"][0] = 0
        evidence["winner_masks"][0, -1] = True
    with pytest.raises(ValueError):
        select_policy(candidates, evidence, n_candidates=100, min_tickets=1)
