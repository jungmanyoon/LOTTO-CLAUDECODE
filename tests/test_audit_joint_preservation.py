"""Joint-cap replay, causal labels and current exact fallback integration."""

import copy
import itertools
from pathlib import Path

import numpy as np
import pytest

from src.core.discrete_filter_conditions import _history_digest, _prior_history
from src.scripts import audit_joint_preservation as joint


UNIVERSE = np.asarray(list(itertools.islice(itertools.combinations(range(1, 46), 6), 40000)), dtype=np.int8)
TICKET_INDEX = {tuple(map(int, ticket)): index for index, ticket in enumerate(UNIVERSE)}
FEATURES = ("a", "b", "c", "w", "u")
SETS = {
    "a": set(range(3200)),
    "b": set(range(3200, 4800)),
    "c": set(range(4800, 9600)),
    "w": set(range(9600, 40000)),
    "u": set(),
}


def observed(indices):
    return {feature: np.isin(indices, list(SETS[feature])).astype(np.int8) for feature in FEATURES}


def reference_catalog(history, round_num):
    parsed, _ = _prior_history(history, round_num)
    digest = _history_digest(parsed)
    indices = [TICKET_INDEX[tuple(map(int, ticket))] for _, ticket in history]
    values = observed(indices)
    clauses = []
    for feature in FEATURES:
        opportunities = 0 if feature == "u" else len(history)
        losses = int(values[feature].sum())
        clauses.append(
            {
                "id": feature,
                "name": feature,
                "feature": feature,
                "op": "eq",
                "value": 1,
                "context": None,
                "train_until": round_num - 1,
                "history_count": len(history),
                "history_sha256": digest,
                "historical_count": losses,
                "opportunities": opportunities,
                "percent": 100 * losses / opportunities if opportunities else None,
                "evidence": "observed_history" if opportunities else "unknown_opportunity",
                "aliases": [feature],
                "source_families": [f"family_{feature}"],
            }
        )
    return {
        "round_num": round_num,
        "train_until": round_num - 1,
        "history_count": len(history),
        "history_sha256": digest,
        "conditions": clauses,
        "counts": {"conditions": len(clauses), "source_families": len(FEATURES)},
        "aliases": {feature: [feature] for feature in FEATURES},
        "family_ledger": [
            {
                "source_family": f"family_{feature}",
                "raw_features": [feature],
                "canonical_features": [feature],
                "condition_count": 1,
            }
            for feature in FEATURES
        ],
    }


def simple_history():
    winners = np.zeros((5, 200), dtype=bool)
    winners[0, -2:] = True
    winners[2, -3] = True
    opportunities = np.tile(np.asarray(joint.WINDOWS), (5, 1))
    opportunities[4] = 0
    return {"winner_masks": winners, "opportunities": opportunities}


def test_exact_single_alternative_uses_full_universe_cap_and_individual_history_feasibility(monkeypatch):
    monkeypatch.setattr(joint.audit, "TOTAL", 100)
    catalogue = {"conditions": [{"id": feature} for feature in FEATURES]}
    references = {
        feature: {"whole_universe_raw_excluded": count} for feature, count in zip(FEATURES, (8, 4, 12, 76, 0))
    }
    history = simple_history()
    safe_95 = joint.exact_single_alternative(catalogue, history, 95, references)
    safe_90 = joint.exact_single_alternative(catalogue, history, 90, references)
    assert safe_95["clauses"] == [{"id": "b"}]
    assert safe_95["exact_standalone_removed"] == 4
    assert safe_95["window_loss_caps"] == [1, 3, 4, 6, 10]
    assert safe_90["clauses"] == [{"id": "a"}]
    assert safe_90["exact_standalone_removed"] == 8
    assert safe_90["window_losses"] == [2, 2, 2, 2, 2]
    assert safe_90["window_loss_caps"] == [3, 6, 9, 12, 20]
    assert "single condition" in safe_90["candidate_scope"]
    assert "distinct from replayed" in safe_90["candidate_scope"]


def test_exact_single_alternative_returns_explicit_empty_policy_if_none_is_safe(monkeypatch):
    monkeypatch.setattr(joint.audit, "TOTAL", 10)
    catalogue = {"conditions": [{"id": feature} for feature in FEATURES]}
    references = {
        feature: {"whole_universe_raw_excluded": count} for feature, count in zip(FEATURES, (8, 4, 12, 76, 0))
    }
    result = joint.exact_single_alternative(catalogue, simple_history(), 95, references)
    assert result == {"clauses": [], "exact_standalone_removed": 0, "candidate_scope": "Exact empty backup"}


@pytest.fixture
def replay_case(tmp_path, monkeypatch):
    output = tmp_path / "joint"
    marker = tmp_path / "original.txt"
    marker.write_text("original", encoding="utf-8")
    synthetic_root = tmp_path / "workspace"
    for name in ("joint_preservation_policy.py", "rolling_zero_loss_policy.py"):
        path = synthetic_root / "src/core" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen synthetic source", encoding="utf-8")
    target_indices = {1208: 0, 1210: 1, 1212: 4800}
    records = [
        {"round": number, "numbers": UNIVERSE[target_indices.get(number, 9600)].tolist(), "bonus_number": 45}
        for number in range(1, 1237)
    ]
    sample_indices = np.concatenate(
        (
            np.arange(1000),
            np.arange(3200, 3700),
            np.arange(4800, 7300),
            np.arange(9600, 35600),
        )
    )
    assert len(sample_indices) == 30000
    candidates = UNIVERSE[sample_indices]
    snapshot = tmp_path / "snapshot.json"
    joint.audit.write(snapshot, records)
    reference = tmp_path / "reference.json"
    full_history = [(row["round"], row["numbers"]) for row in records]
    catalogue = reference_catalog(full_history, 1237)
    joint.audit.write(
        reference,
        {
            "train_until": 1236,
            "total_combinations": len(UNIVERSE),
            "rows": [
                {**row, "condition_name_ko": row["id"], "whole_universe_raw_excluded": len(SETS[row["id"]])}
                for row in catalogue["conditions"]
            ],
        },
    )
    events = []

    def inputs(stage, parent):
        directory = Path(parent).resolve() / stage
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Preserve previous results")
        return directory, copy.deepcopy(records), {str(marker): joint.audit.digest(marker)}

    def extract(parsed):
        indices = [TICKET_INDEX[tuple(map(int, ticket))] for _, ticket in parsed]
        values = observed(indices)
        known = {feature: np.full(len(parsed), feature != "u", dtype=bool) for feature in FEATURES}
        return values, known, {}, {}

    def build(history, round_num):
        assert history[-1][0] == round_num - 1
        assert all(number < round_num for number, _ in history)
        events.append(("catalogue", round_num))
        return reference_catalog(history, round_num)

    def frame_for(number, array, indices):
        return {
            "round": number,
            "train_until": number - 1,
            "candidates": array,
            "values": observed(indices),
            "availability": {feature: feature != "u" for feature in FEATURES},
            "current_runs": {feature: [0, 1] for feature in FEATURES},
            "orders": {
                mode: np.roll(np.arange(len(array), dtype=np.int32), index * 37)
                for index, mode in enumerate(joint.source.MODES)
            },
        }

    def require_frozen(number):
        assert number <= 1236
        assert ("catalogue", number + 1) not in events
        ledger = joint.audit.read(output / "issued" / f"{number}.json")
        assert ledger["target_graded"] is False
        assert ledger["policy_sha256"] == joint.audit.digest(output / "policies" / f"{number}.json.gz")
        assert ledger["issued_sha256"] == joint.audit.digest(output / "issued" / f"{number}.npz")

    class FakeFrames:
        def __init__(self, source_run, original_records):
            assert len(original_records) == 1236

        def prior(self, number):
            return [(row["round"], row["numbers"]) for row in records if row["round"] < number]

        def frame(self, number):
            assert number <= 1236
            return frame_for(number, candidates, sample_indices)

        def winner(self, number):
            require_frozen(number)
            events.append(("winner", number))
            index = target_indices.get(number, 9600)
            return frame_for(number, UNIVERSE[[index]], [index])

        def label(self, frame):
            number = frame["round"]
            require_frozen(number)
            events.append(("label", number))
            target = records[number - 1]
            frame["hits"] = np.isin(frame["candidates"], target["numbers"]).sum(axis=1).astype(np.uint8)
            frame["bonus_hits"] = np.any(frame["candidates"] == target["bonus_number"], axis=1)
            return target

    def prepare(array, history):
        assert len(history) == 1236 and history[-1][0] == 1236
        indices = [TICKET_INDEX[tuple(map(int, ticket))] for ticket in array]
        events.append(("prepare_next", 1237))
        return frame_for(1237, array, indices)

    monkeypatch.setattr(joint.audit, "ROOT", synthetic_root)
    monkeypatch.setattr(joint.audit, "inputs", inputs)
    monkeypatch.setattr(joint.audit, "SNAPSHOT", snapshot)
    monkeypatch.setattr(joint.audit, "CURRENT_COUNTS", reference)
    monkeypatch.setattr(joint.audit, "TOTAL", len(UNIVERSE))
    monkeypatch.setattr(joint.audit, "prepare", prepare)
    monkeypatch.setattr(joint.audit.ExtremenessScorer, "all_combinations", lambda: UNIVERSE.copy())
    monkeypatch.setattr(joint.catalog_api, "build_catalog", build)
    monkeypatch.setattr(joint.catalog_api, "_history_features", extract)
    monkeypatch.setattr(joint.source, "Frames", FakeFrames)
    return {
        "output": output,
        "marker": marker,
        "events": events,
        "records": records,
        "reference": reference,
        "candidates": candidates,
        "sample_indices": sample_indices,
    }


def test_actual_joint_selection_replay_and_full_universe_gate_end_to_end(replay_case):
    result = joint.run(replay_case["output"])
    assert result["complete"] is True
    assert len(result["summary"]) == 33
    assert len(result["draws"]) == 30 * 33
    for measured in result["summary"].values():
        assert measured["tickets"] == 30000
        assert measured["round_count"] == 30
        assert measured["full_budget"] is True
        assert measured["fair_equal_budget_comparison"] is True
    assert result["summary"]["target_95_uniform"]["loss_rounds"] == [1208, 1210]
    assert result["summary"]["target_90_uniform"]["loss_rounds"] == [1212]
    assert result["summary"]["target_joint_only_95_uniform"]["loss_rounds"] == [1208, 1210, 1212]
    assert result["summary"]["target_joint_only_90_uniform"]["loss_rounds"] == [1208, 1210, 1212]
    assert result["summary"]["target_95_uniform"]["observed_retention_target_met"] is False
    assert result["summary"]["target_90_uniform"]["observed_retention_target_met"] is True
    output = replay_case["output"]
    for number in range(1207, 1237):
        policy = joint.rolling.read_gzip(output / "policies" / f"{number}.json.gz")
        assert policy["train_until"] == number - 1
        with np.load(output / "issued" / f"{number}.npz") as arrays:
            assert len(arrays.files) == 33
            for key, (target, explicit_cap) in joint.PROFILES.items():
                profile = policy["profiles"][key]
                expected_cap = explicit_cap if explicit_cap is not None else 30000 * (100 - target) // 100
                assert profile["removal_cap"] == expected_cap
                assert profile["removal_cap_source"] == (
                    "explicit" if explicit_cap is not None else "target_regularizer"
                )
                assert profile["removed"] <= profile["removal_cap"]
                assert profile["window_loss_caps"] == [window * (100 - target) // 100 for window in joint.WINDOWS]
                for loss, cap, rounds in zip(
                    profile["window_losses"], profile["window_loss_caps"], profile["window_loss_rounds"]
                ):
                    assert loss == len(rounds) <= cap
                    assert all(value < number for value in rounds)
                removed = np.zeros(30000, dtype=bool)
                for clause in profile["clauses"]:
                    removed |= np.isin(replay_case["sample_indices"], list(SETS[clause["id"]]))
                assert profile["removed"] == int(removed.sum())
                for mode in joint.source.MODES:
                    issued = arrays[f"target_{key}_{mode}"]
                    assert len(np.unique(issued)) == len(issued) == 1000
                    assert len({tuple(ticket) for ticket in replay_case["candidates"][issued]}) == 1000
                    assert not removed[issued].any()
    assert ("prepare_next", 1237) in replay_case["events"]
    assert ("winner", 1237) not in replay_case["events"]
    assert ("label", 1237) not in replay_case["events"]
    assert not (output / "issued/1237.npz").exists()
    assert joint.audit.read(output / "current_selection.json")["target_outcome_used"] is False
    all_conditions = joint.rolling.read_gzip(output / "all_conditions_1237.json.gz")
    assert len(all_conditions) == 5
    assert all_conditions[-1]["id"] == "u"
    assert not all_conditions[-1]["eligible_95"]
    exact = joint.exact(output)
    assert exact["complete"] is True
    assert len(exact["policies"]) == 6
    assert exact["current_gate_selected"] == {
        "95": "target_95_greedy",
        "90": "target_90_exact_single",
        "joint_only_95": "target_joint_only_95_greedy",
        "joint_only_90": "target_joint_only_90_greedy",
    }
    assert "current adjustment not the replayed" in exact["interpretation"]
    for policy in exact["policies"].values():
        removed = set()
        for clause in policy["clauses"]:
            removed.update(SETS[clause["id"]])
        assert policy["removed"] == len(removed)
        assert policy["remaining"] == len(UNIVERSE) - len(removed)
        assert policy["removal_cap"] == (
            len(UNIVERSE) * (100 - policy["target_percent"]) // 100
            if policy["candidate_regularizer"]
            else len(UNIVERSE) - 1000
        )
        assert sum(row["sequential_added_removed"] for row in policy["conditions"]) == len(removed)
        assert sum(row["sequential_added_removed"] for row in policy["families"]) == len(removed)
    assert exact["policies"]["target_90_greedy"]["removed"] == 6400
    assert exact["policies"]["target_90_greedy"]["exact_candidate_cap_passed"] is False
    assert exact["policies"]["target_90_exact_single"]["removed"] == 3200
    assert exact["policies"]["target_90_exact_single"]["exact_candidate_cap_passed"] is True
    assert exact["policies"]["target_joint_only_95_greedy"]["removed"] == 6400
    assert exact["policies"]["target_joint_only_90_greedy"]["removed"] == 9600
    assert replay_case["marker"].read_text(encoding="utf-8") == "original"


def test_replay_refuses_changed_issued_predictions(replay_case, monkeypatch):
    original = joint.source.Frames.label

    def mutate(self, frame):
        result = original(self, frame)
        path = replay_case["output"] / "issued" / f"{frame['round']}.npz"
        with path.open("ab") as stream:
            stream.write(b"changed")
        return result

    monkeypatch.setattr(joint.source.Frames, "label", mutate)
    with pytest.raises(RuntimeError, match="Frozen prediction changed"):
        joint.run(replay_case["output"])
    assert not (replay_case["output"] / "evaluation.json").exists()


def test_replay_refuses_original_input_mutation(replay_case, monkeypatch):
    original = joint.source.Frames.label

    def mutate(self, frame):
        result = original(self, frame)
        replay_case["marker"].write_text("changed", encoding="utf-8")
        return result

    monkeypatch.setattr(joint.source.Frames, "label", mutate)
    with pytest.raises(RuntimeError, match="Input or source changed"):
        joint.run(replay_case["output"])
    assert not (replay_case["output"] / "evaluation.json").exists()
