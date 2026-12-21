"""Independent scalar oracles for literal state and clause-subset search."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from src.core import discrete_condition_search as search


pytestmark = pytest.mark.unit


def scalar_allowed(frame, state, clauses=()):
    limit = (7, 6, 5, 4)[state // 128]
    odd_excluded = {value for value in range(7) if state % 128 & 2**value}
    return np.asarray(
        [
            bool(frame["base_allowed"][index])
            and int(frame["matches"][index]) < limit
            and int(frame["odd"][index]) not in odd_excluded
            and not any(bool(frame["masks"][clause, index]) for clause in clauses)
            for index in range(len(frame["base_allowed"]))
        ],
        dtype=bool,
    )


def scalar_winner(frame, state, clauses=()):
    limit = (7, 6, 5, 4)[state // 128]
    return (
        bool(frame["winner_base_allowed"])
        and int(frame["winner_match"]) < limit
        and not (state % 128 & 2 ** int(frame["winner_odd"]))
        and not any(bool(frame["winner_masks"][clause]) for clause in clauses)
    )


def scalar_score(frame, policy, budget):
    allowed = scalar_allowed(frame, policy["state"], policy.get("clauses", ()))
    indices = [int(index) for index in frame["orders"][policy["mode"]] if allowed[index]][:budget]
    hits = [int(frame["hits"][index]) for index in indices]
    return np.asarray(
        [
            len(indices),
            sum(value >= 3 for value in hits),
            sum(value >= 4 for value in hits),
            sum(allowed),
            int(len(indices) != budget),
            int(scalar_winner(frame, policy["state"], policy.get("clauses", ()))),
        ],
        dtype=np.int64,
    ), np.asarray(indices, dtype=np.int64)


def frame(seed=48):
    rng = np.random.default_rng(seed)
    pairs = list(product(range(7), range(7))) * 3
    count = len(pairs)
    masks = rng.random((4, count)) < 0.2
    masks[0, :3] = True
    masks[1, :3] = True
    return {
        "base_allowed": rng.random(count) > 0.15,
        "matches": np.asarray([match for match, _ in pairs], dtype=np.uint8),
        "odd": np.asarray([odd for _, odd in pairs], dtype=np.uint8),
        "hits": rng.integers(0, 7, count, dtype=np.uint8),
        "orders": {"test": rng.permutation(count).astype(np.int32)},
        "masks": masks,
        "winner_base_allowed": True,
        "winner_match": 4,
        "winner_odd": 3,
        "winner_masks": np.asarray([False, True, False, False]),
    }


@pytest.mark.parametrize("budget", [1, 17, 300])
def test_every_512_core_state_matches_scalar_unique_first_budget_selection(budget):
    current = frame()
    actual = search.core_grid(
        current["orders"]["test"], current["base_allowed"], current["matches"], current["odd"], current["hits"], budget
    )
    assert actual.shape == (512, 4) and actual.dtype == np.int64
    for state in range(512):
        expected, indices = scalar_score(current, {"state": state, "mode": "test"}, budget)
        assert np.array_equal(actual[state], expected[:4]), (budget, state)
        selected, available = search.issue(current, {"state": state, "mode": "test"}, budget)
        assert np.array_equal(selected, indices)
        assert len(np.unique(selected)) == len(selected)
        assert available == expected[3]
        assert np.array_equal(search.policy_mask(current, state), scalar_allowed(current, state))
    assert np.array_equal(actual[[127, 255, 383, 511]], np.zeros((4, 4)))


def test_match_6_5_4_and_no_match_exclusion_have_inclusive_literal_boundaries():
    current = frame()
    current["base_allowed"][:] = True
    for group, cutoff in enumerate((None, 6, 5, 4)):
        state = group * 128
        decoded = search.decode_state(state)
        assert decoded == {"match_ge": cutoff, "odd_reject_values": []}
        accepted = search.allowed_core(current["base_allowed"], current["matches"], current["odd"], state)
        expected = np.ones(len(accepted), dtype=bool) if cutoff is None else current["matches"] < cutoff
        assert np.array_equal(accepted, expected)
    assert search.decode_state(127)["odd_reject_values"] == list(range(7))
    assert search.decode_state(1 | 64)["odd_reject_values"] == [0, 6]


def test_partial_histogram_path_issues_all_available_and_is_order_invariant():
    current = frame()
    size = len(current["hits"])
    arguments = (current["base_allowed"], current["matches"], current["odd"], current["hits"], size + 1)
    first = search.core_grid(current["orders"]["test"], *arguments)
    second = search.core_grid(current["orders"]["test"][::-1], *arguments)
    assert np.array_equal(first, second)
    assert np.array_equal(first[:, 0], first[:, 3])
    current["base_allowed"][:] = False
    empty = search.core_grid(current["orders"]["test"], *arguments)
    assert np.array_equal(empty, np.zeros((512, 4)))


def test_numba_dispatchers_match_python_functions_for_full_partial_and_invalid_budgets():
    # Native JIT execution is not visible to Python coverage. Exercise the same
    # Python functions too, and compare them with native results rather than
    # mistaking an untraced compiled branch for an untested branch.
    current = frame()
    core_python = getattr(search.core_grid, "py_func", search.core_grid)
    toggle_python = getattr(search.toggle_grid, "py_func", search.toggle_grid)
    core_arguments = (
        current["orders"]["test"],
        current["base_allowed"],
        current["matches"],
        current["odd"],
        current["hits"],
    )
    for budget in (7, 200):
        assert np.array_equal(core_python(*core_arguments, budget), search.core_grid(*core_arguments, budget))
        for active in (np.zeros(4, dtype=bool), np.ones(4, dtype=bool)):
            toggle_arguments = (
                current["orders"]["test"],
                current["base_allowed"],
                current["masks"],
                active,
                current["hits"],
                budget,
            )
            assert np.array_equal(toggle_python(*toggle_arguments), search.toggle_grid(*toggle_arguments))
    with pytest.raises(ValueError):
        core_python(*core_arguments, 0)
    with pytest.raises(ValueError):
        toggle_python(
            current["orders"]["test"],
            current["base_allowed"],
            current["masks"],
            np.ones(4, dtype=bool),
            current["hits"],
            0,
        )


@pytest.mark.parametrize("active_bits", range(16))
def test_every_add_remove_clause_toggle_matches_scalar_union_with_overlaps(active_bits):
    current = frame()
    state = 256 + 1 + 64
    core_allowed = scalar_allowed(current, state)
    active = np.asarray([bool(active_bits & 2**index) for index in range(4)])
    expected_sets = [set(np.flatnonzero(active))] + [set(np.flatnonzero(active)) ^ {index} for index in range(4)]
    for budget in (11, 200):
        actual = search.toggle_grid(
            current["orders"]["test"], core_allowed, current["masks"], active, current["hits"], budget
        )
        assert actual.shape == (5, 4)
        for index, clauses in enumerate(expected_sets):
            expected, _ = scalar_score(current, {"state": state, "clauses": sorted(clauses), "mode": "test"}, budget)
            assert np.array_equal(actual[index], expected[:4]), (active_bits, budget, index)


def test_removing_one_overlapping_clause_does_not_restore_a_still_excluded_ticket():
    order = np.arange(4, dtype=np.int32)
    masks = np.asarray([[True, True, False, False], [True, False, True, False]])
    result = search.toggle_grid(order, np.ones(4, dtype=bool), masks, np.ones(2, dtype=bool), np.full(4, 4), 4)
    # Both on admits only index3. Removing one admits index1 or2; index0 remains
    # rejected by the other active clause, so available never becomes three.
    assert result[:, 3].tolist() == [1, 2, 2]
    assert result[:, 1].tolist() == [1, 2, 2]


def test_toggle_grid_without_clauses_scores_only_current_core():
    current = frame()
    current["masks"] = np.empty((0, len(current["hits"])), dtype=bool)
    actual = search.toggle_grid(
        current["orders"]["test"],
        current["base_allowed"],
        current["masks"],
        np.empty(0, dtype=bool),
        current["hits"],
        7,
    )
    expected, _ = scalar_score(current, {"state": 0, "mode": "test"}, 7)
    assert actual.shape == (1, 4) and np.array_equal(actual[0], expected[:4])


def test_aggregate_grid_and_explicit_policy_scores_match_every_state():
    windows = [frame(48), frame(49), frame(50)]
    windows[1]["winner_base_allowed"] = False
    windows[2]["winner_match"] = 6
    windows[2]["winner_odd"] = 6
    actual = search.aggregate_grid(windows, "test", 17)
    for state in range(512):
        policy = {"state": state, "mode": "test"}
        expected = sum((scalar_score(current, policy, 17)[0] for current in windows), np.zeros(6, dtype=np.int64))
        assert np.array_equal(actual[state], expected)
        assert np.array_equal(search.score_policy(windows, policy, 17), expected)
        for current in windows:
            assert search.winner_retained(current, state) == scalar_winner(current, state)
    for clauses in ([0], [1], [0, 1], [2, 3]):
        policy = {"state": 0, "mode": "test", "clauses": clauses}
        expected = sum((scalar_score(current, policy, 17)[0] for current in windows), np.zeros(6, dtype=np.int64))
        assert np.array_equal(search.score_policy(windows, policy, 17), expected)


def constrained_frames():
    result = []
    for index in range(20):
        result.append(
            {
                "base_allowed": np.ones(6, dtype=bool),
                "matches": np.zeros(6, dtype=np.uint8),
                "odd": np.full(6, 3, dtype=np.uint8),
                "orders": {"test": np.arange(6, dtype=np.int32)},
                "hits": np.asarray([0, 0, 3, 3, 4, 4], dtype=np.uint8),
                "masks": np.asarray(
                    [
                        [True, False, False, False, False, False],
                        [False, True, False, False, False, False],
                        [True, True, True, True, True, False],
                    ]
                ),
                "winner_base_allowed": True,
                "winner_match": 0,
                "winner_odd": 3,
                "winner_masks": np.asarray([index == 0, index == 1, False]),
            }
        )
    return result


@pytest.mark.parametrize("metric", ["any_prize", "four_plus"])
def test_refine_measures_joint_loss_and_never_adopts_insufficient_budget(metric):
    windows = constrained_frames()
    initial = {"state": 0, "mode": "test", "clauses": []}
    before = deepcopy(initial)
    policy, score, trace = search.refine(windows, initial, metric, 0.05, budget=4, steps=2)
    assert initial == before
    assert policy["clauses"] in ([0], [1])
    expected = sum((scalar_score(current, policy, 4)[0] for current in windows), np.zeros(6, dtype=np.int64))
    assert np.array_equal(score, expected)
    assert score[0] == 20 * 4 and score[4] == 0 and score[5] == 19
    assert search.eligible(score, 20, 0.05)
    assert len(trace) == 2
    # Both single clauses each lose one distinct winner; their union loses two.
    joint = search.score_policy(windows, {**initial, "clauses": [0, 1]}, 4)
    assert joint[5] == 18 and not search.eligible(joint, 20, 0.05)
    assert search.eligible(joint, 20, 0.10)
    too_small = search.score_policy(windows, {**initial, "clauses": [2]}, 4)
    assert too_small[4] == 20 and not search.eligible(too_small, 20, 0.20)
    relaxed, relaxed_score, _ = search.refine(windows, initial, metric, 0.10, budget=4, steps=2)
    assert relaxed["clauses"] == [0, 1]
    assert relaxed_score[1] == 20 * 4 and relaxed_score[2] == 20 * 2


def test_refine_can_remove_an_existing_clause_to_restore_joint_feasibility():
    windows = constrained_frames()
    initial = {"state": 0, "mode": "test", "clauses": [0, 1]}
    policy, score, trace = search.refine(windows, initial, "any_prize", 0.05, budget=4, steps=2)
    assert policy["clauses"] in ([0], [1])
    assert search.eligible(score, 20, 0.05)
    assert trace[0]["chosen_variant"] in (1, 2)


def test_refine_exposes_infeasibility_without_turning_base_filters_off():
    windows = constrained_frames()
    for current in windows:
        current["winner_base_allowed"] = False
    initial = {"state": 0, "mode": "test", "clauses": []}
    policy, score, trace = search.refine(windows, initial, "any_prize", 0.20, budget=4)
    assert policy == initial and trace == []
    assert score[5] == 0 and not search.eligible(score, 20, 0.20)


@pytest.mark.parametrize("state", [-1, 512, 9999, 1.0, "1", None, float("nan"), True, False])
def test_invalid_core_state_is_rejected(state):
    with pytest.raises(ValueError, match="Invalid discrete core state"):
        search.decode_state(state)


def test_numpy_integer_core_states_are_accepted():
    assert search.decode_state(np.int32(128))["match_ge"] == 6
    assert search.decode_state(np.int64(384))["match_ge"] == 4


@pytest.mark.parametrize("budget", [0, -1])
def test_nonpositive_grid_budget_is_rejected(budget):
    current = frame()
    with pytest.raises(ValueError):
        search.core_grid(
            current["orders"]["test"],
            current["base_allowed"],
            current["matches"],
            current["odd"],
            current["hits"],
            budget,
        )
    with pytest.raises(ValueError):
        search.toggle_grid(
            current["orders"]["test"],
            current["base_allowed"],
            current["masks"],
            np.ones(4, dtype=bool),
            current["hits"],
            budget,
        )


def test_score_objectives_and_integer_round_loss_limits():
    raw = np.asarray([100, 12, 2, 1000, 0, 29])
    assert search.eligible(raw, 30, 0.05)
    assert not search.eligible(np.asarray([100, 12, 2, 1000, 0, 28]), 30, 0.05)
    assert search.score_key(raw, "any_prize", 2) == (12, 2, 29, -2, -1000)
    assert search.score_key(raw, "four_plus", 2) == (2, 12, 29, -2, -1000)
