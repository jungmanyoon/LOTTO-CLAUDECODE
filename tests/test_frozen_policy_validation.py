"""Frozen selection, causal confirmation, joint losses and strict input boundaries."""

import copy

import numpy as np
import pytest

from src.core import comprehensive_filter_catalog as catalog_api
from src.core.frozen_policy_validation import validate_frozen_policy


EVEN = [2, 4, 6, 8, 10, 12]
ODD = [1, 3, 5, 7, 9, 11]
FIVE_ODD = [1, 3, 5, 7, 9, 12]


def clause(identifier="odd6", *, feature="odd_count", operation="eq", value=6, cutoff=20, context=None):
    return {
        "id": identifier,
        "feature": feature,
        "op": operation,
        "value": value,
        "context": context,
        "train_until": cutoff,
    }


def history(count=40):
    return [(number, list(EVEN)) for number in range(1, count + 1)]


def test_individually_passing_clauses_fail_as_a_joint_or_without_changing_selection():
    rows = history()
    rows[20], rows[21] = (21, ODD), (22, FIVE_ODD)
    first, second = clause(), clause("odd5", value=5)
    selected = [first, second]
    before = copy.deepcopy((selected, rows))
    for single in selected:
        outcome = validate_frozen_policy([single], rows, target_round=41, window=20)
        assert outcome["passed"] and outcome["joint_lost"] == 1
    outcome = validate_frozen_policy(selected, rows, target_round=41, window=20)
    assert not outcome["passed"]
    assert outcome["loss_cap"] == 1
    assert outcome["joint_retained"] == 18
    assert outcome["loss_rounds"] == [21, 22]
    assert outcome["condition_ids"] == ["odd6", "odd5"]
    assert outcome["all_or_nothing"] and not outcome["condition_selection_changed"]
    assert not outcome["future_preservation_guaranteed"]
    assert (selected, rows) == before


def test_overlapping_predicates_count_a_draw_only_once():
    rows = history()
    rows[20] = (21, ODD)
    selected = [clause(), clause("same-mask", operation="ge")]
    result = validate_frozen_policy(selected, rows, target_round=41, window=20)
    assert [row["lost"] for row in result["clauses"]] == [1, 1]
    assert result["joint_lost"] == 1 and result["loss_rounds"] == [21]
    assert result["passed"]


def test_exact_run_at_left_edge_uses_context_before_the_confirmation_window():
    rows = [(number, ODD if number in {1, 2, 3, 4, 6, 7} else EVEN) for number in range(1, 9)]
    selected = clause(cutoff=3, context={"kind": "exact_run", "value": 6, "length": 3})
    result = validate_frozen_policy([selected], rows, target_round=9, window=5, target_percent=80)
    detail = result["clauses"][0]
    assert (result["validation_start"], result["validation_end"]) == (4, 8)
    assert detail["opportunities"] == 1 and detail["lost"] == 1
    assert detail["conditional_loss_percent"] == 100
    assert detail["window_loss_percent"] == 20
    assert detail["loss_rounds"] == [4]
    assert result["passed"]


def test_match_uses_reference_draws_earlier_than_confirmation_window():
    rows = [(1, ODD), (2, EVEN), (3, ODD)]
    selected = clause(feature="history_max_match", cutoff=2)
    result = validate_frozen_policy([selected], rows, target_round=4, window=1)
    assert result["loss_rounds"] == [3]
    assert result["clauses"][0]["opportunities"] == 1


def test_unknown_context_is_reported_without_turning_zero_opportunities_into_zero_percent():
    selected = clause(context={"kind": "exact_run", "value": 6, "length": 3})
    result = validate_frozen_policy([selected], history(), target_round=41, window=20)
    assert result["clauses"][0]["opportunities"] == 0
    assert result["clauses"][0]["conditional_loss_percent"] is None
    assert result["zero_opportunity_condition_ids"] == ["odd6"]
    assert result["joint_retained"] == 20


@pytest.mark.parametrize(
    "operation,boundary,expected",
    [("eq", 6, [21]), ("ge", 5, [21, 22]), ("le", 0, [23]), ("lt", 5, [23]), ("gt", 5, [21]), ("not_in", [0, 6], [22])],
)
def test_supported_predicates_against_explicit_draws(operation, boundary, expected):
    rows = history(23)
    rows[20:23] = [(21, ODD), (22, FIVE_ODD), (23, EVEN)]
    result = validate_frozen_policy([clause(operation=operation, value=boundary)], rows, target_round=24, window=3)
    assert result["loss_rounds"] == expected


def test_empty_policy_skips_feature_work_and_preserves_every_draw(monkeypatch):
    def forbidden(_):
        raise AssertionError("No features are necessary for an empty policy")

    monkeypatch.setattr(catalog_api, "_history_features", forbidden)
    result = validate_frozen_policy([], history(), target_round=41)
    assert result["joint_retained"] == 30 and result["joint_lost"] == 0
    assert result["loss_cap"] == 1 and result["passed"]
    assert result["clauses"] == [] and result["condition_ids"] == []


@pytest.mark.parametrize("cutoff", [21, 39, 40, 41, True, 0, None])
def test_validation_or_future_trained_policy_rejects_before_feature_extraction(monkeypatch, cutoff):
    def forbidden(_):
        raise AssertionError("Invalid frozen cutoff must fail before feature extraction")

    monkeypatch.setattr(catalog_api, "_history_features", forbidden)
    with pytest.raises(ValueError):
        validate_frozen_policy([clause(cutoff=cutoff)], history(), target_round=41, window=20)


@pytest.mark.parametrize("problem", ["gap", "first_missing", "latest_missing", "duplicate", "future", "target"])
def test_incomplete_or_future_history_rejected(problem):
    rows = history()
    if problem == "gap":
        del rows[8]
    elif problem == "first_missing":
        del rows[0]
    elif problem == "latest_missing":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    else:
        # Identifier validation must reject target/future evidence before even
        # attempting to normalize this deliberately unreadable number payload.
        rows.append((41 if problem == "target" else 42, object()))
    with pytest.raises(ValueError):
        validate_frozen_policy([], rows, target_round=41)


@pytest.mark.parametrize(
    "numbers",
    [
        [1, 1, 2, 3, 4, 5],
        [0, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 46],
        [1, 2, 3, 4, 5],
        [1.1, 2, 3, 4, 5, 6],
        [True, 2, 3, 4, 5, 6],
    ],
)
def test_malformed_ticket_rejected_even_for_empty_policy(numbers):
    rows = history()
    rows[0] = (1, numbers)
    with pytest.raises(ValueError):
        validate_frozen_policy([], rows, target_round=41)


@pytest.mark.parametrize("change", ["feature", "operator", "nan", "boolean", "context", "not_in", "duplicate_id"])
def test_invalid_clause_rejected(change):
    selected = [clause()]
    if change == "feature":
        selected[0]["feature"] = "unimplemented_feature"
    elif change == "operator":
        selected[0]["op"] = "approximately"
    elif change == "nan":
        selected[0]["value"] = np.nan
    elif change == "boolean":
        selected[0]["value"] = True
    elif change == "context":
        selected[0]["context"] = {"kind": "exact_run", "value": 6, "length": 0}
    elif change == "not_in":
        selected[0]["op"] = "not_in"
    else:
        selected.append(clause())
    with pytest.raises(ValueError):
        validate_frozen_policy(selected, history(), target_round=41, window=20)


@pytest.mark.parametrize(
    "arguments",
    [
        {"window": 41},
        {"window": 0},
        {"window": True},
        {"target_percent": 101},
        {"target_percent": 0},
        {"target_percent": 95.0},
        {"target_round": True},
    ],
)
def test_invalid_parameters(arguments):
    parameters = {"target_round": 41, **arguments}
    with pytest.raises(ValueError):
        validate_frozen_policy([], history(), **parameters)


@pytest.mark.parametrize("selected", [None, {}, [None]])
def test_invalid_clause_container(selected):
    with pytest.raises(ValueError):
        validate_frozen_policy(selected, history(), target_round=41)


def test_unsorted_complete_history_is_normalized_without_mutation_and_hash_is_stable():
    rows = history()
    shuffled = rows[::2] + rows[1::2]
    before = copy.deepcopy(shuffled)
    first = validate_frozen_policy([], rows, target_round=41)
    second = validate_frozen_policy((), shuffled, target_round=41)
    assert first == second and shuffled == before


def test_feature_extraction_shared_for_all_clauses(monkeypatch):
    calls = []
    original = catalog_api._history_features

    def counted(parsed):
        calls.append(len(parsed))
        return original(parsed)

    monkeypatch.setattr(catalog_api, "_history_features", counted)
    selected = [clause(), clause("five", value=5), clause("low", feature="sum", operation="lt", value=50)]
    validate_frozen_policy(selected, history(), target_round=41, window=20)
    assert calls == [40]
