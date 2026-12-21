"""Independent scalar checks of complete-universe policy and overlap counts."""

import copy
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from src.scripts import count_conditional_preservation as counter


PROFILES = ("empirical_95", "empirical_90", "wilson_95", "wilson_90", "confirmed_95", "confirmed_90")
RANGES = {"a": (0, 400), "b": (200, 600), "c": (500, 800), "old": (800, 900), "d": (900, 1000)}


def save_json(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def save_policy(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(value).encode("utf-8"), mtime=0))


def refresh_selection(output, policy_path):
    save_json(
        output / "current_selection.json",
        {"round": 1237, "policy_sha256": counter.audit.digest(policy_path), "target_outcome_used": False},
    )


def scalar_excluded(clause, size):
    if clause["id"] == "d":
        return set()
    start, end = RANGES[clause["id"]]
    present = set(range(start, min(end, size)))
    return present if clause["value"] == 1 else set(range(size)) - present


def scalar_contributions(sets):
    result, seen = [], set()
    for index, selected in enumerate(sets):
        others = set().union(*(row for cursor, row in enumerate(sets) if cursor != index))
        result.append(
            {
                "standalone_removed": len(selected),
                "sequential_added_removed": len(selected - seen),
                "exclusive_removed": len(selected - others),
            }
        )
        seen |= selected
    return result


@pytest.fixture
def case(tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    marker = tmp_path / "original.txt"
    marker.write_text("original", encoding="utf-8")
    universe = np.asarray(list(itertools.islice(itertools.combinations(range(1, 46), 6), 2007)), dtype=np.int8)
    indices = {tuple(map(int, ticket)): index for index, ticket in enumerate(universe)}
    families = {"a": ["family_a", "alias_a"], "b": ["family_a", "family_b"]}
    clauses = {
        feature: {
            "id": feature,
            "name": feature,
            "feature": feature,
            "op": "eq",
            "value": 1,
            "context": {"kind": "exact_run", "value": 1, "length": 3} if feature == "d" else None,
            "train_until": 1200 if feature == "old" else 1236,
            "source_families": families.get(feature, ["family_b"]),
        }
        for feature in RANGES
    }
    chosen = [("a", "b"), ("b", "c"), ("a",), ("a", "b", "c"), (), ("old", "d")]
    policy = {
        "round": 1237,
        "train_until": 1236,
        "family_ledger": [{"source_family": name} for name in ("family_a", "alias_a", "family_b", "unused")],
        "profiles": {
            key: {
                "target_percent": int(key.rsplit("_", 1)[1]),
                "source_round": 1201 if key == "confirmed_90" else 1237,
                "fallback_reason": "No verified policy" if key == "confirmed_95" else None,
                "clauses": [copy.deepcopy(clauses[feature]) for feature in selection],
            }
            for key, selection in zip(PROFILES, chosen)
        },
    }
    policy_path = output / "policies/1237.json.gz"
    save_policy(policy_path, policy)
    refresh_selection(output, policy_path)
    snapshot = tmp_path / "snapshot.json"
    records = [{"round": number, "numbers": universe[0].tolist()} for number in range(1, 1240)]
    save_json(snapshot, records)
    reference = tmp_path / "reference.json"
    reference_data = {
        "target_round": 1237,
        "total_combinations": len(universe),
        "rows": [
            {**clause, "whole_universe_raw_excluded": len(scalar_excluded(clause, len(universe)))}
            for feature, clause in clauses.items()
            if feature != "old"
        ],
    }
    save_json(reference, reference_data)
    watched = {str(path): counter.audit.digest(path) for path in (marker, snapshot, reference)}
    save_json(output / "plan.json", {"watched_sha256": watched})
    prepared = []

    def prepare(candidates, history):
        assert [number for number, _ in history] == list(range(1, 1237))
        selected = np.asarray([indices[tuple(map(int, ticket))] for ticket in candidates])
        prepared.append(selected.tolist())
        return {
            "round": 1237,
            "train_until": 1236,
            "candidates": candidates,
            "values": {
                feature: ((selected >= start) & (selected < end)).astype(np.int8)
                for feature, (start, end) in RANGES.items()
            },
            "availability": {feature: True for feature in RANGES},
            "current_runs": {feature: [1, 2] for feature in RANGES},
        }

    monkeypatch.setattr(counter.audit, "SNAPSHOT", snapshot)
    monkeypatch.setattr(counter.audit, "CURRENT_COUNTS", reference)
    monkeypatch.setattr(counter.audit, "TOTAL", len(universe))
    monkeypatch.setattr(counter.audit.ExtremenessScorer, "all_combinations", lambda: universe)
    monkeypatch.setattr(counter.audit, "prepare", prepare)
    return {
        "output": output,
        "marker": marker,
        "universe": universe,
        "policy": policy,
        "policy_path": policy_path,
        "reference": reference,
        "reference_data": reference_data,
        "prepared": prepared,
        "prepare": prepare,
        "watched": watched,
    }


def test_all_six_profiles_match_scalar_or_marginals_exclusive_counts_and_family_aliases(case):
    result = counter.exact(case["output"])
    assert result["complete"] and result["target_round"] == 1237
    assert result["policy_sha256"] == counter.audit.digest(case["policy_path"])
    assert result["total_combinations"] == 2007
    assert set(result["policies"]) == set(PROFILES)
    assert result["older_conditions_not_in_current_reference"] == ["old"]
    assert result["standalone_reference_checks"] == 9
    assert case["prepared"] == [list(range(2007))]
    for key, profile in result["policies"].items():
        expected_clauses = case["policy"]["profiles"][key]["clauses"]
        expected_sets = [scalar_excluded(clause, 2007) for clause in expected_clauses]
        combined = set().union(*expected_sets)
        assert profile["removed"] == len(combined)
        assert profile["remaining"] == 2007 - len(combined) >= 1000
        assert profile["removed_percent"] == pytest.approx(100 * len(combined) / 2007)
        for row, expected in zip(profile["conditions"], scalar_contributions(expected_sets)):
            assert all(row[field] == value for field, value in expected.items())
            assert row["current_active"] == (row["id"] != "d")
        family_sets = [
            set().union(
                *(
                    mask
                    for clause, mask in zip(expected_clauses, expected_sets)
                    if family["source_family"] in clause["source_families"]
                )
            )
            for family in profile["families"]
        ]
        for row, expected in zip(profile["families"], scalar_contributions(family_sets)):
            assert all(row[field] == value for field, value in expected.items())
        assert sum(row["sequential_added_removed"] for row in profile["families"]) == len(combined)
    empty = result["policies"]["confirmed_95"]
    assert empty["conditions"] == [] and empty["remaining"] == 2007
    assert empty["fallback_reason"] == "No verified policy"
    observed = counter.audit.read(case["output"] / "exact_counts.json")
    assert observed == result
    frozen = counter.audit.read(case["output"] / "exact_plan.json")["watched_sha256"]
    assert frozen[str(case["policy_path"].resolve())] == result["policy_sha256"]
    assert frozen[str((case["output"] / "current_selection.json").resolve())] == counter.audit.digest(
        case["output"] / "current_selection.json"
    )
    assert frozen[str(Path(counter.__file__).resolve())] == counter.audit.digest(counter.__file__)
    counter.audit.check_frozen(frozen)


@pytest.mark.parametrize("field,value", [("round", 1236), ("train_until", 1235)])
def test_target_scope_cannot_be_relabelled(case, field, value):
    case["policy"][field] = value
    save_policy(case["policy_path"], case["policy"])
    refresh_selection(case["output"], case["policy_path"])
    with pytest.raises(ValueError, match="frozen current"):
        counter.exact(case["output"])
    assert not (case["output"] / "exact_counts.json").exists()


def test_same_identifier_different_predicate_across_profiles_rejected(case):
    case["policy"]["profiles"]["wilson_95"]["clauses"][0]["value"] = 0
    save_policy(case["policy_path"], case["policy"])
    refresh_selection(case["output"], case["policy_path"])
    with pytest.raises(ValueError, match="different predicates"):
        counter.exact(case["output"])


def test_current_reference_same_id_different_predicate_rejected_even_if_count_matches(case):
    case["reference_data"]["rows"][0]["value"] = 0
    save_json(case["reference"], case["reference_data"])
    case["watched"][str(case["reference"])] = counter.audit.digest(case["reference"])
    save_json(case["output"] / "plan.json", {"watched_sha256": case["watched"]})
    with pytest.raises(RuntimeError, match="predicate|semantic"):
        counter.exact(case["output"])


@pytest.mark.parametrize(
    "case_name", ["dimensions", "duplicate", "unsorted", "zero", "high", "within_ticket", "fractional"]
)
def test_invalid_combination_universe_rejected(case, monkeypatch, case_name):
    universe = case["universe"].copy()
    if case_name == "dimensions":
        universe = universe[:-1]
    elif case_name == "duplicate":
        universe[1] = universe[0]
    elif case_name == "unsorted":
        universe[[0, 1]] = universe[[1, 0]]
    elif case_name == "zero":
        universe[0, 0] = 0
    elif case_name == "high":
        universe[-1, -1] = 46
    elif case_name == "within_ticket":
        universe[0, 1] = universe[0, 0]
    else:
        universe = universe.astype(float) + 0.25
    monkeypatch.setattr(counter.audit.ExtremenessScorer, "all_combinations", lambda: universe)
    with pytest.raises(ValueError, match="universe|dimensions"):
        counter.exact(case["output"])
    assert not (case["output"] / "exact_counts.json").exists()


def test_actual_population_must_leave_full_1000_ticket_budget(case):
    # Removing the complement of a leaves only its 400 combinations.
    case["policy"]["profiles"] = {
        key: {**value, "clauses": [copy.deepcopy(case["policy"]["profiles"]["wilson_95"]["clauses"][0])]}
        for key, value in case["policy"]["profiles"].items()
    }
    for profile in case["policy"]["profiles"].values():
        profile["clauses"][0]["value"] = 0
    save_policy(case["policy_path"], case["policy"])
    refresh_selection(case["output"], case["policy_path"])
    with pytest.raises(RuntimeError, match="ticket budget"):
        counter.exact(case["output"])


def test_marginal_count_corruption_cannot_be_published(case, monkeypatch):
    original = counter.contributions

    def corrupt(packed_masks):
        result = original(packed_masks)
        if result:
            result[0]["sequential_added_removed"] += 1
        return result

    monkeypatch.setattr(counter, "contributions", corrupt)
    with pytest.raises(RuntimeError, match="Marginal contributions"):
        counter.exact(case["output"])
    assert not (case["output"] / "exact_counts.json").exists()


def test_reference_count_mismatch_cannot_be_published(case):
    case["reference_data"]["rows"][0]["whole_universe_raw_excluded"] += 1
    save_json(case["reference"], case["reference_data"])
    case["watched"][str(case["reference"])] = counter.audit.digest(case["reference"])
    save_json(case["output"] / "plan.json", {"watched_sha256": case["watched"]})
    with pytest.raises(RuntimeError, match="independent complete counter"):
        counter.exact(case["output"])


def test_input_changed_before_count_is_rejected(case):
    case["marker"].write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed during audit"):
        counter.exact(case["output"])
    assert not case["prepared"]


def test_input_changed_during_count_is_rejected_before_complete_artifact(case, monkeypatch):
    def prepare(candidates, history):
        frame = case["prepare"](candidates, history)
        case["marker"].write_text("changed", encoding="utf-8")
        return frame

    monkeypatch.setattr(counter.audit, "prepare", prepare)
    with pytest.raises(RuntimeError, match="changed during audit"):
        counter.exact(case["output"])
    assert not (case["output"] / "exact_counts.json").exists()


def test_existing_reference_hash_cannot_be_overwritten_by_counter_setup(case):
    case["reference_data"]["unexpected_change"] = True
    save_json(case["reference"], case["reference_data"])
    with pytest.raises(RuntimeError, match="changed during audit"):
        counter.exact(case["output"])


def test_policy_changed_since_current_selection_is_rejected_before_counting(case):
    case["policy"]["changed_after_issuance"] = True
    save_policy(case["policy_path"], case["policy"])
    with pytest.raises(RuntimeError, match="policy|Policy|issuance|selection"):
        counter.exact(case["output"])
    assert not case["prepared"]
    assert not (case["output"] / "exact_counts.json").exists()


@pytest.mark.parametrize("field,value", [("round", 1236), ("target_outcome_used", True)])
def test_current_issuance_scope_and_outcome_free_marker_are_required(case, field, value):
    path = case["output"] / "current_selection.json"
    freeze = counter.audit.read(path)
    freeze[field] = value
    save_json(path, freeze)
    with pytest.raises(RuntimeError, match="outcome-free issuance"):
        counter.exact(case["output"])
    assert not case["prepared"]


def test_existing_output_is_preserved_on_repeat(case):
    counter.exact(case["output"])
    before = (case["output"] / "exact_counts.json").read_bytes()
    with pytest.raises(FileExistsError):
        counter.exact(case["output"])
    assert (case["output"] / "exact_counts.json").read_bytes() == before


@pytest.mark.parametrize("duplicate_boundary", [False, True])
def test_multiple_chunks_accumulate_counts_and_reject_duplicate_at_boundary(case, monkeypatch, duplicate_boundary):
    universe = np.asarray(list(itertools.islice(itertools.combinations(range(1, 46), 6), 51007)), dtype=np.int8)
    if duplicate_boundary:
        universe[50000] = universe[49999]
    seen = []

    def prepare(candidates, history):
        assert len(history) == 1236
        offset = sum(seen)
        selected = np.arange(offset, offset + len(candidates))
        seen.append(len(candidates))
        return {
            "round": 1237,
            "train_until": 1236,
            "values": {
                feature: ((selected >= start) & (selected < end)).astype(np.int8)
                for feature, (start, end) in RANGES.items()
            },
            "availability": {feature: True for feature in RANGES},
            "current_runs": {feature: [1, 2] for feature in RANGES},
        }

    monkeypatch.setattr(counter.audit.ExtremenessScorer, "all_combinations", lambda: universe)
    monkeypatch.setattr(counter.audit, "TOTAL", len(universe))
    monkeypatch.setattr(counter.audit, "prepare", prepare)
    if duplicate_boundary:
        with pytest.raises(ValueError, match="duplicate combination universe"):
            counter.exact(case["output"])
        assert seen == [50000]
    else:
        result = counter.exact(case["output"])
        assert seen == [50000, 1007]
        assert result["policies"]["wilson_90"]["removed"] == 800
        assert result["policies"]["wilson_90"]["remaining"] == 50207
        assert result["policies"]["confirmed_95"]["remaining"] == 51007


def test_cli_supplies_explicit_output(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(counter, "exact", lambda path: captured.append(path))
    monkeypatch.setattr("sys.argv", ["count_conditional_preservation", "--output", str(tmp_path)])
    counter.main()
    assert captured == [tmp_path]
