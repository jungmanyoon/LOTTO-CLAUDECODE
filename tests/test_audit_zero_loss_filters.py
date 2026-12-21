"""Small end-to-end experiments for causal issuance and exact OR attribution."""

import copy
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from src.scripts import audit_zero_loss_filters as audit


DIGEST = "c" * 64
UNIVERSE = np.asarray(list(itertools.combinations(range(1, 9), 6)), dtype=np.int8)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def make_catalog(cutoff=1236, x_losses=0, y_losses=0):
    specifications = [
        ("x_zero", "x", "eq", 5, x_losses, cutoff, ["alias_x", "family_x"]),
        ("y_zero", "y", "ge", 8, y_losses, cutoff, ["family_y"]),
        ("x_observed", "x", "eq", 6, 1, cutoff, ["alias_x", "family_x"]),
        ("y_unknown", "y", "eq", 7, 0, 0, ["family_y"]),
    ]
    clauses = []
    for identifier, feature, operator, value, observed, opportunities, families in specifications:
        clauses.append(
            {
                "id": identifier,
                "name": identifier,
                "feature": feature,
                "op": operator,
                "value": value,
                "context": None,
                "train_until": cutoff,
                "history_count": cutoff,
                "history_sha256": DIGEST,
                "historical_count": observed,
                "opportunities": opportunities,
                "percent": 100 * observed / opportunities if opportunities else None,
                "evidence": "observed_history" if opportunities else "unknown_opportunity",
                "source_families": families,
                "aliases": [feature],
            }
        )
    return {
        "train_until": cutoff,
        "round_num": cutoff + 1,
        "history_count": cutoff,
        "history_sha256": DIGEST,
        "conditions": clauses,
        "counts": {"conditions": 4, "source_families": 4},
        "aliases": {"x": ["x"], "y": ["y"], "unused": ["unused"]},
        "family_ledger": [
            {
                "source_family": family,
                "raw_features": [feature],
                "canonical_features": [feature],
                "condition_count": sum(family in row["source_families"] for row in clauses),
            }
            for family, feature in (
                ("alias_x", "x"),
                ("family_x", "x"),
                ("family_y", "y"),
                ("unused", "unused"),
            )
        ],
    }


def make_frame(candidates, number=1237):
    return {
        "round": number,
        "train_until": number - 1,
        "history_sha256": DIGEST,
        "candidates": np.asarray(candidates, dtype=np.int8),
        "values": {"x": candidates[:, 4].copy(), "y": candidates[:, 5].copy()},
        "availability": {"x": True, "y": True},
        "current_runs": {"x": [6, 1], "y": [7, 1]},
    }


def direct_mask(identifier, candidates=UNIVERSE):
    if identifier == "x_zero":
        return candidates[:, 4] == 5
    if identifier == "y_zero":
        return candidates[:, 5] >= 8
    if identifier == "x_observed":
        return candidates[:, 4] == 6
    if identifier == "y_unknown":
        return candidates[:, 5] == 7
    raise AssertionError(identifier)


@pytest.fixture
def sandbox_inputs(tmp_path, monkeypatch):
    watched_file = tmp_path / "original.txt"
    watched_file.write_text("original", encoding="utf-8")
    watched = {str(watched_file): audit.digest(watched_file)}
    records = [{"round": number, "numbers": [1, 2, 3, 4, 6, 7]} for number in range(1, 1237)]

    def fake_inputs(stage, output):
        directory = Path(output) / stage
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Choose a new output")
        return directory, copy.deepcopy(records), watched.copy()

    monkeypatch.setattr(audit, "inputs", fake_inputs)
    return {"output": tmp_path / "report", "watched": watched_file, "records": records}


@pytest.fixture
def exact_case(sandbox_inputs, monkeypatch):
    output = sandbox_inputs["output"]
    catalogue = make_catalog()
    monkeypatch.setattr(audit.catalog_api, "build_catalog", lambda history, round_num: copy.deepcopy(catalogue))
    monkeypatch.setattr(audit.ExtremenessScorer, "all_combinations", lambda: UNIVERSE.copy())
    monkeypatch.setattr(audit, "TOTAL", len(UNIVERSE))
    monkeypatch.setattr(audit, "prepare", lambda candidates, history: make_frame(candidates))
    selections = {
        30: ["x_zero", "y_zero", "x_observed"],
        90: ["x_zero", "y_zero"],
        200: ["x_zero"],
    }
    for window, selected in selections.items():
        dump(
            output / "windows" / f"policy_last_{window}.json",
            {
                "train_until": 1236,
                "round_num": 1237,
                "clauses": [row for row in catalogue["conditions"] if row["id"] in selected],
                "condition_ids": selected,
                "window": {"start": 1237 - window, "end": 1236, "draws": window},
                "retrospective_selection": True,
            },
        )
    reference = output / "standalone.json"
    dump(
        reference,
        {
            "train_until": 1236,
            "total_combinations": len(UNIVERSE),
            "rows": [
                {
                    **row,
                    "condition_name_ko": row["name"],
                    "whole_universe_raw_excluded": int(direct_mask(row["id"]).sum()),
                }
                for row in catalogue["conditions"]
            ],
        },
    )
    monkeypatch.setattr(audit, "CURRENT_COUNTS", reference)
    return {**sandbox_inputs, "catalogue": catalogue, "reference": reference, "selections": selections}


def test_exact_enumeration_matches_direct_or_condition_and_family_attribution(exact_case):
    result = audit.exact(exact_case["output"], chunk_size=9)
    assert result["complete"] is True
    assert result["total_combinations"] == 28
    assert result["universe_sha256"] == hashlib.sha256(UNIVERSE.astype(np.uint8).tobytes()).hexdigest()
    policies = result["policies"]
    assert len(policies) == 4
    assert policies["all_history"]["selected_conditions"] == 2
    for policy in policies.values():
        conditions = policy["conditions"]
        masks = [direct_mask(row["id"]) for row in conditions]
        expected_union = np.logical_or.reduce(masks)
        assert policy["removed"] == int(expected_union.sum())
        assert policy["remaining"] + policy["removed"] == len(UNIVERSE)
        cumulative = np.zeros(len(UNIVERSE), dtype=bool)
        for index, row in enumerate(conditions):
            other = np.logical_or.reduce([mask for offset, mask in enumerate(masks) if offset != index], initial=False)
            assert row["standalone_removed"] == int(masks[index].sum())
            assert row["sequential_added_removed"] == int((masks[index] & ~cumulative).sum())
            assert row["exclusive_removed"] == int((masks[index] & ~other).sum())
            cumulative |= masks[index]
        assert sum(row["sequential_added_removed"] for row in policy["families"]) == policy["removed"]
        family_rows = {row["source_family"]: row for row in policy["families"]}
        assert family_rows["unused"]["standalone_removed"] == 0
        assert family_rows["alias_x"]["standalone_removed"] == family_rows["family_x"]["standalone_removed"]
        assert family_rows["alias_x"]["exclusive_removed"] == 0
        assert family_rows["family_x"]["exclusive_removed"] == 0
    decisions = {row["id"]: row for row in audit.read(exact_case["output"] / "exact/all_condition_decisions.json")}
    assert decisions["y_unknown"]["selected"] is False
    assert decisions["y_unknown"]["selection_reason"] == "unknown_opportunity"
    assert decisions["x_observed"]["selection_reason"] == "historical_winner_loss"
    assert exact_case["watched"].read_text(encoding="utf-8") == "original"
    assert (exact_case["output"] / "exact/all_history_families.csv").exists()


@pytest.mark.parametrize("invalid", [0, True, 100001, 0.5])
def test_exact_rejects_invalid_chunk_sizes_before_writing_artifacts(exact_case, invalid):
    with pytest.raises(ValueError, match="Chunk size"):
        audit.exact(exact_case["output"], chunk_size=invalid)
    assert not (exact_case["output"] / "exact").exists()


@pytest.mark.parametrize("corruption", ["duplicate", "descending", "invalid_number", "wrong_shape"])
def test_exact_rejects_invalid_signed_int8_universe(exact_case, monkeypatch, corruption):
    invalid = UNIVERSE.copy()
    if corruption == "duplicate":
        invalid[1] = invalid[0]
    elif corruption == "descending":
        invalid[0, 1:3] = invalid[0, 1:3][::-1]
    elif corruption == "invalid_number":
        invalid[0, 0] = 0
    else:
        invalid = invalid[:-1]
    monkeypatch.setattr(audit.ExtremenessScorer, "all_combinations", lambda: invalid)
    with pytest.raises(RuntimeError, match="Universe"):
        audit.exact(exact_case["output"], chunk_size=9)
    assert not (exact_case["output"] / "exact/counts.json").exists()


def test_exact_refuses_mismatched_reference_evidence(exact_case):
    reference = audit.read(exact_case["reference"])
    reference["rows"][0]["opportunities"] -= 1
    dump(exact_case["reference"], reference)
    with pytest.raises(ValueError, match="evidence differs"):
        audit.exact(exact_case["output"], chunk_size=9)
    assert not (exact_case["output"] / "exact/plan.json").exists()


def test_exact_refuses_mismatched_independent_full_universe_counts(exact_case):
    reference = audit.read(exact_case["reference"])
    reference["rows"][0]["whole_universe_raw_excluded"] += 1
    dump(exact_case["reference"], reference)
    with pytest.raises(RuntimeError, match="Standalone count differs"):
        audit.exact(exact_case["output"], chunk_size=9)
    assert not (exact_case["output"] / "exact/counts.json").exists()


def test_exact_refuses_input_mutation_before_publishing(exact_case, monkeypatch):
    def prepare_and_mutate(candidates, history):
        exact_case["watched"].write_text("changed externally", encoding="utf-8")
        return make_frame(candidates)

    monkeypatch.setattr(audit, "prepare", prepare_and_mutate)
    with pytest.raises(RuntimeError, match="Input or source changed"):
        audit.exact(exact_case["output"], chunk_size=9)
    assert not (exact_case["output"] / "exact/counts.json").exists()


@pytest.fixture
def causal_case(sandbox_inputs, monkeypatch):
    output = sandbox_inputs["output"]
    events = []
    candidates = np.tile(UNIVERSE, (36, 1))
    state = {"label_hook": None}

    def assert_all_issuances_frozen():
        assert len([event for event in events if event[0] == "catalogue"]) == 90
        frozen = audit.read(output / "causal/issuance.json")
        assert frozen["complete"] is True
        assert frozen["grading_started"] is False
        assert len(frozen["draws"]) == 90
        assert frozen["issued_sha256"] == audit.digest(output / "causal/issued.npz")

    def build_catalog(history, round_num):
        assert history[-1][0] == round_num - 1
        assert all(number < round_num for number, _ in history)
        events.append(("catalogue", round_num))
        return make_catalog(round_num - 1, x_losses=int(round_num > 1150), y_losses=int(round_num > 1200))

    def target(number):
        if number == 1150:
            return [1, 2, 3, 4, 5, 6]
        if number == 1200:
            return [1, 2, 3, 4, 6, 8]
        return [1, 2, 3, 4, 6, 7]

    class FakeFrames:
        def __init__(self, source_run, records):
            self.records = records

        def prior(self, number):
            return [(row["round"], row["numbers"]) for row in self.records if row["round"] < number]

        def frame(self, number):
            events.append(("frame", number))
            frame = make_frame(candidates, number)
            frame["orders"] = {
                "uniform": np.arange(len(candidates), dtype=np.int32),
                "bayesian": np.arange(len(candidates) - 1, -1, -1, dtype=np.int32),
            }
            return frame

        def winner(self, number):
            assert_all_issuances_frozen()
            events.append(("winner", number))
            return make_frame(np.asarray([target(number)], dtype=np.int8), number)

        def label(self, frame):
            assert_all_issuances_frozen()
            number = frame["round"]
            events.append(("label", number))
            frame["hits"] = np.isin(frame["candidates"], target(number)).sum(axis=1).astype(np.uint8)
            frame["bonus_hits"] = np.any(frame["candidates"] == 45, axis=1)
            if state["label_hook"] is not None:
                state["label_hook"](number)
            return {"numbers": target(number), "bonus_number": 45}

    monkeypatch.setattr(audit.catalog_api, "build_catalog", build_catalog)
    monkeypatch.setattr(audit.source, "Frames", FakeFrames)
    monkeypatch.setattr(audit.source, "MODES", ("uniform", "bayesian"))
    return {**sandbox_inputs, "events": events, "state": state, "candidates": candidates, "target": target}


def test_causal_refreshes_each_filter_and_freezes_every_ticket_before_target_grading(causal_case):
    result = audit.causal(causal_case["output"])
    assert result["complete"] is True
    assert result["loss_rounds"] == [1150, 1200]
    assert result["winning_combinations_retained"] == 88
    assert result["family_loss_rounds"] == {"alias_x": [1150], "family_x": [1150], "family_y": [1200]}
    root = causal_case["output"] / "causal"
    assert audit.read(root / "policies/1147.json")["condition_ids"] == ["x_zero", "y_zero"]
    assert audit.read(root / "policies/1151.json")["condition_ids"] == ["y_zero"]
    assert audit.read(root / "policies/1201.json")["condition_ids"] == []
    frozen = audit.read(root / "issuance.json")
    with np.load(root / "issued.npz") as issued:
        for item in frozen["draws"]:
            number = item["round"]
            policy = audit.read(root / "policies" / f"{number}.json")
            forbidden = np.zeros(len(causal_case["candidates"]), dtype=bool)
            for identifier in policy["condition_ids"]:
                forbidden |= direct_mask(identifier, causal_case["candidates"])
            actual = np.unpackbits(issued[f"{number}_rejected"], bitorder="little")[: len(forbidden)].astype(bool)
            assert np.array_equal(actual, forbidden)
            assert item["sample_removed"] == int(forbidden.sum())
            for mode in ("uniform", "bayesian"):
                indices = issued[f"{number}_{mode}"]
                assert not forbidden[indices].any()
                expected_order = np.arange(len(forbidden))
                if mode == "bayesian":
                    expected_order = expected_order[::-1]
                assert np.array_equal(indices, expected_order[~forbidden[expected_order]][:1000])
        for row in result["draws"]:
            indices = issued[f"{row['round']}_{row['arm']}"]
            wanted = set(causal_case["target"](row["round"]))
            matches = [len(wanted.intersection(map(int, ticket))) for ticket in causal_case["candidates"][indices]]
            expected = {
                "1": matches.count(6),
                "2": 0,
                "3": matches.count(5),
                "4": matches.count(4),
                "5": matches.count(3),
            }
            assert row["rank_counts"] == expected
    assert result["summary"]["uniform_full"]["winning_combinations_excluded"] == 0
    assert result["summary"]["uniform"]["winning_combinations_excluded"] == 2
    assert causal_case["watched"].read_text(encoding="utf-8") == "original"


def test_causal_refuses_original_input_mutation_during_grading(causal_case):
    causal_case["state"]["label_hook"] = lambda number: causal_case["watched"].write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Input or source changed"):
        audit.causal(causal_case["output"])
    assert not (causal_case["output"] / "causal/evaluation.json").exists()


def test_causal_refuses_policy_mutation_after_issuance(causal_case):
    def mutate_next_policy(number):
        if number == 1147:
            path = causal_case["output"] / "causal/policies/1148.json"
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    causal_case["state"]["label_hook"] = mutate_next_policy
    with pytest.raises(RuntimeError, match="Policy changed after issuance"):
        audit.causal(causal_case["output"])
    assert not (causal_case["output"] / "causal/evaluation.json").exists()


def test_write_and_inputs_preserve_existing_results(tmp_path, monkeypatch):
    artifact = tmp_path / "causal" / "saved.json"
    audit.write(artifact, {"original": True})
    with pytest.raises(FileExistsError):
        audit.write(artifact, {"original": False})
    with pytest.raises(FileExistsError, match="Choose a new output"):
        audit.inputs("causal", tmp_path)
    assert audit.read(artifact) == {"original": True}
    monkeypatch.setattr(audit.source, "verify_inputs", lambda manifest: pytest.fail("must reject before input work"))
    with pytest.raises(FileExistsError, match="Choose a new output"):
        audit.inputs("causal", tmp_path)


def test_inputs_validates_frozen_reference_and_retains_exact_historical_scope(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot.json"
    records = [{"round": number, "numbers": [1, 2, 3, 4, 5, 6]} for number in range(1, 1240)]
    dump(snapshot, records)
    dump(tmp_path / "source/generation.json", {"frozen": True})
    (tmp_path / "data").mkdir()
    (tmp_path / "data/lotto_numbers.db").write_bytes(b"original database")
    (tmp_path / "src/core").mkdir(parents=True)
    (tmp_path / "src/core/zero_loss_filter_policy.py").write_text("frozen source", encoding="utf-8")
    dump(tmp_path / "reports/all_filter_joint_20260906/run/manifest.json", {"source_sha256": {}, "input_sha256": {}})
    calls = []
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "SNAPSHOT", snapshot)
    monkeypatch.setattr(audit, "SOURCE_RUN", tmp_path / "source")
    monkeypatch.setattr(audit.source, "verify_inputs", lambda manifest: calls.append(manifest))
    directory, measured, watched = audit.inputs("causal", tmp_path / "new_output")
    assert directory == (tmp_path / "new_output/causal").resolve()
    assert len(calls) == 1
    assert len(measured) == 1236
    assert measured[-1]["round"] == 1236
    assert str((tmp_path / "data/lotto_numbers.db").resolve()) in watched
    audit.check_frozen(watched)
    dump(snapshot, records[1:])
    with pytest.raises(ValueError, match="exactly rounds 1..1236"):
        audit.inputs("causal", tmp_path / "another_output")


def test_inputs_propagates_existing_study_integrity_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    dump(tmp_path / "reports/all_filter_joint_20260906/run/manifest.json", {"frozen": True})

    def reject(manifest):
        assert manifest == {"frozen": True}
        raise RuntimeError("Frozen source differs")

    monkeypatch.setattr(audit.source, "verify_inputs", reject)
    with pytest.raises(RuntimeError, match="Frozen source differs"):
        audit.inputs("exact", tmp_path / "new_output")
    assert not (tmp_path / "new_output").exists()
