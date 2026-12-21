"""Chronological rolling selection, overlap, feasibility and target-label ordering."""

import copy
import hashlib
import itertools

import numpy as np
import pytest

from src.core.discrete_filter_conditions import _history_digest, _prior_history
from src.scripts import audit_rolling_filters as rolling


def option(family, positions, size=1024, window=30, ids=None):
    mask = np.zeros(size, dtype=bool)
    mask[list(positions)] = True
    return {
        "window": window,
        "family": family,
        "condition_ids": ids if ids is not None else [family],
        "mask": np.packbits(mask, bitorder="little"),
    }


def previous(options):
    return [
        {"round": number, "family_lost": {f"{row['window']}:{row['family']}": False for row in options}}
        for number in range(1117, 1147)
    ]


def test_select_combines_overlapping_individually_validated_options_exactly_once():
    options = [option("a", range(10)), option("b", range(5, 20)), option("a", range(10), window=60)]
    selected = rolling.select_individual(options, previous(options), 1024)
    assert selected["condition_ids"] == ["a", "b"]
    assert selected["budget_constraint_active"] is False
    assert rolling.audit.count(selected["mask"]) == 20
    assert all(row["chosen"] for row in selected["decisions"])
    assert all(row["validation_draws"] == 30 for row in selected["decisions"])
    assert selected["optimality"].startswith("Exact maximal OR")


def test_a_single_prior_winner_loss_excludes_only_that_family_window_option():
    options = [option("a", range(10)), option("a", range(10), window=60), option("b", range(10, 20))]
    history = previous(options)
    history[7]["family_lost"]["30:a"] = True
    selected = rolling.select_individual(options, history, 1024)
    assert selected["decisions"][0]["validation_loss_rounds"] == [1124]
    assert selected["decisions"][0]["chosen"] is False
    assert selected["decisions"][1]["chosen"] is True
    assert selected["decisions"][2]["chosen"] is True
    assert selected["condition_ids"] == ["a", "b"]


def test_budget_guard_is_explicit_greedy_feasibility_not_global_optimality():
    options = [option("large", range(20)), option("small", range(20, 30)), option("overlap", range(10, 24))]
    selected = rolling.select_individual(options, previous(options), 1024)
    assert selected["budget_constraint_active"] is True
    assert selected["optimality"] == "Greedy feasible additions; not a global optimum"
    assert selected["condition_ids"] == ["large", "overlap"]
    assert rolling.audit.count(selected["mask"]) == 24
    assert 1024 - rolling.audit.count(selected["mask"]) == 1000
    assert [row["chosen"] for row in selected["decisions"]] == [True, False, True]


def test_budget_guard_drops_individually_infeasible_option_and_unknown_empty_option():
    options = [option("too_large", range(25)), option("valid", range(10)), option("empty", (), ids=[])]
    selected = rolling.select_individual(options, previous(options), 1024)
    assert selected["condition_ids"] == ["valid"]
    assert selected["decisions"][2]["eligible"] is False
    assert rolling.audit.count(selected["mask"]) == 10


@pytest.mark.parametrize("length", [0, 29, 31])
def test_selector_requires_thirty_validation_records(length):
    options = [option("a", range(3))]
    history = previous(options)
    if length == 31:
        history.append(copy.deepcopy(history[-1]))
    else:
        history = history[:length]
    with pytest.raises(ValueError, match="Exactly 30"):
        rolling.select_individual(options, history, 1024)


def make_catalog(history, round_num):
    parsed, _ = _prior_history(history, round_num)
    digest = _history_digest(parsed)
    conditions = []
    for identifier, feature, op, value in (("x_5", "x", "eq", 5), ("y_8", "y", "ge", 8)):
        values = np.asarray([ticket[4 if feature == "x" else 5] for _, ticket in history])
        count = int((values == value if op == "eq" else values >= value).sum())
        conditions.append(
            {
                "id": identifier,
                "name": identifier,
                "feature": feature,
                "op": op,
                "value": value,
                "context": None,
                "train_until": round_num - 1,
                "history_count": len(history),
                "history_sha256": digest,
                "historical_count": count,
                "opportunities": len(history),
                "percent": 100 * count / len(history),
                "evidence": "observed_history",
                "aliases": [feature],
                "source_families": [f"family_{feature}"],
            }
        )
    return {
        "train_until": round_num - 1,
        "round_num": round_num,
        "history_count": len(history),
        "history_sha256": digest,
        "conditions": conditions,
        "counts": {"conditions": 2, "source_families": 2},
        "aliases": {"x": ["x"], "y": ["y"]},
        "family_ledger": [
            {
                "source_family": f"family_{feature}",
                "raw_features": [feature],
                "canonical_features": [feature],
                "condition_count": 1,
            }
            for feature in ("x", "y")
        ],
    }


@pytest.fixture
def replay_case(tmp_path, monkeypatch):
    output = tmp_path / "rolling"
    marker = tmp_path / "original.txt"
    marker.write_text("original", encoding="utf-8")
    target = (
        lambda number: [1, 2, 3, 4, 5, 6]
        if number == 1150
        else [1, 2, 3, 4, 6, 8]
        if number == 1200
        else [1, 2, 3, 4, 6, 7]
    )
    records = [{"round": number, "numbers": target(number), "bonus_number": 45} for number in range(1, 1237)]
    candidates = np.asarray(list(itertools.combinations(range(1, 10), 6)), dtype=np.int8)
    candidates = np.resize(candidates, (30000, 6))
    events = []
    prior_catalogue_calls = []

    def frozen():
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Preserve existing output")
        return output, records, {str(marker): rolling.audit.digest(marker)}

    def feature_history(parsed):
        values = {
            "x": np.asarray([ticket[4] for _, ticket in parsed]),
            "y": np.asarray([ticket[5] for _, ticket in parsed]),
        }
        return values, {name: np.ones(len(parsed), dtype=bool) for name in values}, {}, {}

    def build(history, round_num):
        assert history[-1][0] == round_num - 1
        assert all(number < round_num for number, _ in history)
        prior_catalogue_calls.append(round_num)
        return make_catalog(history, round_num)

    def make_frame(number, array):
        return {
            "round": number,
            "train_until": number - 1,
            "candidates": array,
            "values": {"x": array[:, 4], "y": array[:, 5]},
            "availability": {"x": True, "y": True},
            "current_runs": {"x": [6, 1], "y": [7, 1]},
            "orders": {"uniform": np.arange(len(array), dtype=np.int32)},
        }

    def check_issuance_before_outcome(number):
        assert number <= 1236
        assert len(prior_catalogue_calls) == number - 1116
        assert prior_catalogue_calls[-1] == number
        ledger = rolling.audit.read(output / "issued" / f"{number}.json")
        assert ledger["target_graded"] is False
        assert ledger["policy_sha256"] == rolling.audit.digest(output / "policies" / f"{number}.json.gz")
        assert ledger["issued_sha256"] == rolling.audit.digest(output / "issued" / f"{number}.npz")

    class FakeFrames:
        def __init__(self, source_run, original_records):
            assert len(original_records) == 1236

        def prior(self, number):
            return [(row["round"], row["numbers"]) for row in records if row["round"] < number]

        def frame(self, number):
            assert number <= 1236
            events.append(("frame", number))
            return make_frame(number, candidates)

        def winner(self, number):
            check_issuance_before_outcome(number)
            events.append(("winner", number))
            return make_frame(number, np.asarray([target(number)], dtype=np.int8))

        def label(self, frame):
            number = frame["round"]
            check_issuance_before_outcome(number)
            events.append(("label", number))
            frame["hits"] = np.isin(frame["candidates"], target(number)).sum(axis=1).astype(np.uint8)
            frame["bonus_hits"] = np.any(frame["candidates"] == 45, axis=1)
            return records[number - 1]

    def prepare_next(array, history):
        assert history[-1][0] == 1236
        assert len(history) == 1236
        events.append(("prepare_next", 1237))
        return make_frame(1237, array)

    monkeypatch.setattr(rolling, "source_freeze", lambda directory: frozen())
    monkeypatch.setattr(rolling.catalog_api, "build_catalog", build)
    monkeypatch.setattr(rolling.catalog_api, "_history_features", feature_history)
    monkeypatch.setattr(rolling.source, "Frames", FakeFrames)
    monkeypatch.setattr(rolling.source, "MODES", ("uniform",))
    monkeypatch.setattr(rolling.audit, "prepare", prepare_next)
    return {"output": output, "events": events, "marker": marker, "records": records, "candidates": candidates}


def test_replay_uses_actual_window_calibration_and_freezes_each_target_before_outcome(replay_case, monkeypatch):
    result = rolling.run(replay_case["output"])
    assert result["complete"] is True
    assert result["summary"]["adaptive_uniform"]["round_count"] == 90
    assert result["summary"]["adaptive_uniform"]["loss_rounds"] == [1150, 1200]
    assert result["summary"]["uniform_full"]["loss_rounds"] == []
    output = replay_case["output"]
    current = rolling.audit.read(output / "current_selection.json")
    assert current["target_outcome_used"] is False
    assert current["round"] == 1237
    assert current["adaptive"]["validation_rounds"] == [1207, 1236]
    assert ("prepare_next", 1237) in replay_case["events"]
    assert ("winner", 1237) not in replay_case["events"]
    assert ("label", 1237) not in replay_case["events"]
    assert not (output / "issued/1237.npz").exists()
    for number in (1147, 1151, 1181, 1237):
        saved = rolling.read_gzip(output / "policies" / f"{number}.json.gz")
        assert saved["adaptive"]["validation_rounds"] == [number - 30, number - 1]
        for window, policy in saved["window_policies"].items():
            assert policy["reference_history_count"] == number - 1
            assert policy["history_count"] == int(window)
            assert policy["calibration_window"] == {
                "start": number - int(window),
                "end": number - 1,
                "draws": int(window),
            }
    failed = rolling.read_gzip(output / "policies/1151.json.gz")
    assert all(
        row["validation_loss_rounds"] == [1150]
        for row in failed["adaptive"]["decisions"]
        if row["family"] == "family_x"
    )
    assert all(not row["chosen"] for row in failed["adaptive"]["decisions"] if row["family"] == "family_x")
    assert replay_case["marker"].read_text(encoding="utf-8") == "original"
    # Count the actually emitted current policies in a complete tiny universe.
    # This covers empty fixed-window policies as well as shared adaptive clauses.
    snapshot = output / "fake_snapshot.json"
    rolling.audit.write(snapshot, replay_case["records"])
    universe = np.asarray(list(itertools.combinations(range(1, 10), 6)), dtype=np.int8)
    monkeypatch.setattr(rolling.audit, "SNAPSHOT", snapshot)
    monkeypatch.setattr(rolling.audit, "TOTAL", len(universe))
    monkeypatch.setattr(rolling.audit.ExtremenessScorer, "all_combinations", lambda: universe)
    exact = rolling.exact(output, chunk_size=13)
    assert exact["complete"] is True
    assert len(exact["policies"]) == 6
    assert exact["total_combinations"] == 84
    for policy in exact["policies"].values():
        mask = np.zeros(len(universe), dtype=bool)
        for clause in policy["conditions"]:
            single = universe[:, 4] == 5 if clause["id"] == "x_5" else universe[:, 5] >= 8
            assert clause["standalone_removed"] == int(single.sum())
            mask |= single
        assert policy["removed"] == int(mask.sum())
        assert policy["remaining"] == len(universe) - int(mask.sum())
        assert sum(row["sequential_added_removed"] for row in policy["families"]) == int(mask.sum())
        assert sum(row["sequential_added_removed"] for row in policy["conditions"]) == int(mask.sum())
    for clause in exact["policies"]["adaptive"]["conditions"]:
        assert clause["selected_window_evidence"]
        assert all(row["calibration"]["historical_count"] == 0 for row in clause["selected_window_evidence"])


def test_gzip_policy_is_reproducible_and_preserves_existing_artifact(tmp_path):
    value = {"정책": [1, 2, 3]}
    first, second = tmp_path / "first/policy.json.gz", tmp_path / "second/policy.json.gz"
    rolling.write_gzip(first, value)
    rolling.write_gzip(second, value)
    assert rolling.read_gzip(first) == value
    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    with pytest.raises(FileExistsError):
        rolling.write_gzip(first, {"modified": True})


def test_run_rejects_a_gap_in_the_shared_preceding_thirty_rounds(replay_case, monkeypatch):
    original = rolling.select_individual

    def corrupt_previous_after_first_selection(options, history, sample_size):
        result = original(options, history, sample_size)
        history[-1]["round"] = 999
        return result

    monkeypatch.setattr(rolling, "select_individual", corrupt_previous_after_first_selection)
    with pytest.raises(RuntimeError, match="missing or target/future draw"):
        rolling.run(replay_case["output"])
    assert (replay_case["output"] / "issued/1147.npz").exists()
    assert not (replay_case["output"] / "issued/1148.npz").exists()
    assert not (replay_case["output"] / "evaluation.json").exists()


def test_run_rejects_current_issued_ticket_mutation_during_grading(replay_case, monkeypatch):
    original = rolling.source.Frames.label

    def mutate_issued(self, frame):
        result = original(self, frame)
        path = replay_case["output"] / "issued" / f"{frame['round']}.npz"
        with path.open("ab") as stream:
            stream.write(b"changed after issuance")
        return result

    monkeypatch.setattr(rolling.source.Frames, "label", mutate_issued)
    with pytest.raises(RuntimeError, match="Issued policy or tickets changed"):
        rolling.run(replay_case["output"])
    assert not (replay_case["output"] / "evaluation.json").exists()


def test_run_refuses_changed_original_input_before_final_result(replay_case, monkeypatch):
    original = rolling.source.Frames.label

    def mutate_original(self, frame):
        result = original(self, frame)
        replay_case["marker"].write_text("changed by another process", encoding="utf-8")
        return result

    monkeypatch.setattr(rolling.source.Frames, "label", mutate_original)
    with pytest.raises(RuntimeError, match="Input or source changed"):
        rolling.run(replay_case["output"])
    assert not (replay_case["output"] / "evaluation.json").exists()
