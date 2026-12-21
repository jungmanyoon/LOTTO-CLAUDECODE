"""Phase, artifact, selector and bonus-grade contracts for the discrete runner."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from src.scripts import compare_discrete_conditions as runner


pytestmark = pytest.mark.unit


def policy(mode="ml", state=0, clauses=()):
    return {"mode": mode, "state": state, "clauses": list(clauses)}


def candidate(identifier, *, mode="ml", train_lost=0, select_lost=0, any_count=10, four_count=2, partial=False):
    return {
        "id": identifier,
        "policy": policy(mode),
        "training_score": [60000, 20, 4, 120000, 0, 60 - train_lost],
        "selection_score": [30000 - int(partial), any_count, four_count, 60000, int(partial), 30 - select_lost],
    }


def test_grade_distinguishes_bonus_second_prize_and_all_prize_ranks(monkeypatch):
    monkeypatch.setattr(runner, "BUDGET", 7)
    frame = {
        "round": 99,
        "hits": np.asarray([6, 5, 5, 4, 3, 2, 0], dtype=np.uint8),
        "bonus_hits": np.asarray([False, True, False, True, True, False, True]),
    }
    actual = runner.grade(frame, np.arange(7), False)
    assert actual["rank_counts"] == {str(rank): 1 for rank in range(1, 6)}
    assert actual["any_prizes"] == 5 and actual["four_plus_prizes"] == 4
    assert actual["full_budget"] and actual["winning_combination_retained"] is False
    partial = runner.grade(frame, np.arange(3), True)
    assert not partial["full_budget"] and partial["tickets"] == 3


def test_selection_prefers_strictest_joint_loss_band_in_both_windows_and_exact_budget():
    safe = candidate("safe", train_lost=3, select_lost=1, any_count=10)
    loose = candidate("loose", train_lost=6, select_lost=3, any_count=99)
    training_violation = candidate("training_bad", train_lost=4, select_lost=0, any_count=100)
    selection_violation = candidate("selection_bad", train_lost=0, select_lost=2, any_count=101)
    partial = candidate("partial", any_count=1000, partial=True)
    actual = runner.select_policy([loose, training_violation, selection_violation, partial, safe], "any_prize")
    assert actual["candidate_id"] == "safe" and actual["loss_band"] == 0.05
    assert runner.select_policy([loose], "any_prize")["loss_band"] == 0.10
    too_lossy = candidate("too_lossy", train_lost=13, select_lost=7)
    with pytest.raises(RuntimeError, match="No complete-budget"):
        runner.select_policy([too_lossy, partial], "any_prize")


def test_select_policy_respects_fixed_mode_and_four_plus_objective():
    rows = [
        candidate("ml_any", any_count=20, four_count=1),
        candidate("ml_four", any_count=10, four_count=3),
        candidate("tree", mode="tree", any_count=100, four_count=10),
    ]
    assert runner.select_policy(rows, "any_prize", "ml")["candidate_id"] == "ml_any"
    assert runner.select_policy(rows, "four_plus", "ml")["candidate_id"] == "ml_four"
    assert runner.select_policy(rows, "any_prize")["candidate_id"] == "tree"
    with pytest.raises(RuntimeError, match="naive_bayes"):
        runner.select_policy(rows, "any_prize", "naive_bayes")


def test_policy_id_is_clause_order_invariant_and_complexity_counts_literals():
    first = policy(state=65, clauses=[2, 1])
    second = policy(state=65, clauses=[1, 2])
    assert runner.policy_id(first) == runner.policy_id(second)
    assert runner.complexity(first) == 4
    assert runner.policy_id(first) != runner.policy_id(policy(state=64, clauses=[1, 2]))


def test_catalog_screen_reports_core_no_extra_loss_duplicates_and_context(monkeypatch):
    catalog = [
        {"id": "match_core", "family": "match", "context": None},
        {"id": "parity_core", "family": "parity", "context": None},
        {"id": "no_extra", "family": "x", "context": None},
        {"id": "too_lossy", "family": "y", "context": None},
        {"id": "first", "family": "z", "context": None},
        {"id": "duplicate", "family": "other", "context": None},
        {"id": "conditional_parity", "family": "parity", "context": {"minimum_run": 2}},
        {"id": "same_candidates_other_winners", "family": "other", "context": None},
    ]
    masks = np.asarray(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 1],
            [0, 0, 1, 0, 0],
        ],
        dtype=bool,
    )
    frames = [
        {"index": index, "base_allowed": np.asarray([False, True, True, True, True]), "winner_base_allowed": index != 4}
        for index in range(5)
    ]
    monkeypatch.setattr(runner, "compile_for", lambda frame, clauses: masks.copy())

    def winners(frame, clauses):
        del clauses
        return np.asarray([False, False, False, frame["index"] in (0, 1, 4), False, False, False, frame["index"] == 0])

    monkeypatch.setattr(runner, "winner_masks", winners)
    selected, diagnostics = runner.screen_catalog(frames, catalog)
    by_id = {row["id"]: row for row in diagnostics}
    assert by_id["match_core"]["screen_reason"] == by_id["parity_core"]["screen_reason"] == "core_exhaustive"
    assert by_id["no_extra"]["training_raw_removed"] == 5
    assert by_id["no_extra"]["training_extra_removed"] == 0
    assert by_id["no_extra"]["screen_reason"] == "no_additional_training_removal"
    assert by_id["too_lossy"]["training_added_winner_losses"] == 2
    assert by_id["too_lossy"]["screen_reason"] == "training_added_loss_over_20_percent"
    assert by_id["duplicate"]["screen_reason"] == "same_training_masks_as:first"
    assert by_id["conditional_parity"]["screen_reason"] == "shortlisted_for_ticket_scoring"
    assert by_id["same_candidates_other_winners"]["screen_reason"] == "shortlisted_for_ticket_scoring"
    assert {row["id"] for row in selected} == {"first", "conditional_parity", "same_candidates_other_winners"}


def test_catalog_screen_keeps_two_distinct_family_tradeoffs(monkeypatch):
    catalog = [{"id": f"clause{index}", "family": "one", "context": None} for index in range(3)]
    masks = np.asarray([[1, 0, 0, 0], [0, 1, 1, 1], [1, 1, 0, 0]], dtype=bool)
    frames = [
        {"index": index, "base_allowed": np.ones(4, dtype=bool), "winner_base_allowed": True} for index in range(10)
    ]
    monkeypatch.setattr(runner, "compile_for", lambda frame, clauses: masks)
    monkeypatch.setattr(
        runner, "winner_masks", lambda frame, clauses: np.asarray([False, frame["index"] == 0, frame["index"] == 1])
    )
    selected, _ = runner.screen_catalog(frames, catalog)
    assert {row["id"] for row in selected} == {"clause0", "clause1"}


def saved_frame(output, *, changes=None):
    path = output / "frames" / "100.npz"
    path.parent.mkdir(parents=True)
    candidates = np.asarray([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=np.uint8)
    np.savez_compressed(
        path,
        candidates=candidates,
        base_allowed=np.ones(2, dtype=bool),
        feature_history_max_match=np.asarray([3, 4]),
        feature_odd_count=np.asarray([3, 3]),
        **{f"order_{mode}": np.arange(2, dtype=np.int32) for mode in runner.MODES},
    )
    metadata = {
        "round": 100,
        "train_until": 99,
        "labels_used": False,
        "manifest_sha256": "manifest",
        "array_sha256": runner.previous.digest_file(path),
        "candidate_sha256": hashlib.sha256(candidates.tobytes()).hexdigest(),
        "availability": {},
        "current_runs": {},
    }
    metadata.update(changes or {})
    metadata["metadata_sha256"] = runner.previous.digest_json(metadata)
    runner.write_json(path.with_suffix(".json"), metadata)
    return {
        "complete": True,
        "manifest_sha256": "manifest",
        "frames": [
            {"round": 100, "array_sha256": metadata["array_sha256"], "metadata_sha256": metadata["metadata_sha256"]}
        ],
    }


def test_load_frame_matches_frozen_ledger_and_rejects_metadata_and_array_tamper(tmp_path):
    generation = saved_frame(tmp_path)
    actual = runner.load_frame(tmp_path, 100, generation)
    assert set(actual["orders"]) == set(runner.MODES)
    assert actual["matches"].tolist() == [3, 4]
    metadata_path = tmp_path / "frames/100.json"
    original = metadata_path.read_bytes()
    metadata = json.loads(original)
    metadata["current_runs"] = {"altered": 1}
    runner.write_json(metadata_path, metadata)
    with pytest.raises(RuntimeError, match="metadata changed"):
        runner.load_frame(tmp_path, 100, generation)
    metadata["metadata_sha256"] = runner.previous.digest_json(
        {key: value for key, value in metadata.items() if key != "metadata_sha256"}
    )
    runner.write_json(metadata_path, metadata)
    with pytest.raises(RuntimeError, match="metadata changed"):
        runner.load_frame(tmp_path, 100, generation)
    metadata_path.write_bytes(original)
    array_path = tmp_path / "frames/100.npz"
    array_path.write_bytes(array_path.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="arrays changed"):
        runner.load_frame(tmp_path, 100, generation)


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"labels_used": True}, "Noncausal"),
        ({"train_until": 100}, "Noncausal"),
        ({"manifest_sha256": "other"}, "Wrong discrete"),
        ({"candidate_sha256": "0" * 64}, "Candidate identity"),
    ],
)
def test_loaded_frame_rejects_self_consistent_but_invalid_provenance(tmp_path, changes, error):
    generation = saved_frame(tmp_path, changes=changes)
    with pytest.raises(RuntimeError, match=error):
        runner.load_frame(tmp_path, 100, generation)


def simple_frame(number, count=1000):
    return {
        "round": number,
        "candidates": np.tile(np.arange(1, 7, dtype=np.uint8), (count, 1)),
        "base_allowed": np.ones(count, dtype=bool),
        "matches": np.zeros(count, dtype=np.uint8),
        "odd": np.full(count, 3, dtype=np.uint8),
        "orders": {mode: np.arange(count, dtype=np.int32) for mode in runner.MODES},
        "values": {"history_max_match": np.zeros(count), "odd_count": np.full(count, 3)},
        "availability": {},
        "current_runs": {"frame_number": number},
    }


def add_labels(frame, records):
    del records
    count = len(frame["candidates"])
    frame.update(
        hits=np.full(count, 3, dtype=np.uint8),
        bonus_hits=np.zeros(count, dtype=bool),
        winner_base_allowed=True,
        winner_match=0,
        winner_odd=3,
        winner_values={"history_max_match": np.asarray([0]), "odd_count": np.asarray([3])},
    )
    return frame


def test_optimizer_freezes_tuning_finalists_before_reading_selection_labels(tmp_path, monkeypatch):
    tuning = [add_labels(simple_frame(number), []) for number in range(100, 160)]
    selection = [simple_frame(number) for number in range(160, 190)]
    label_calls = []

    def label(frame, records):
        assert (tmp_path / "training_finalists.json").exists(), "Selection labels read before candidate freeze"
        assert frame["round"] in range(160, 190)
        assert frame["current_runs"]["frame_number"] == frame["round"]
        label_calls.append(frame["round"])
        return add_labels(frame, records)

    def aggregate(frames, mode, budget):
        del mode
        return np.tile([len(frames) * budget, len(frames) * budget, 0, len(frames) * budget, 0, len(frames)], (512, 1))

    monkeypatch.setattr(runner, "label_frame", label)
    monkeypatch.setattr(runner, "screen_catalog", lambda frames, catalog: ([], []))
    monkeypatch.setattr(
        runner, "compile_for", lambda frame, catalog: np.empty((0, len(frame["candidates"])), dtype=bool)
    )
    monkeypatch.setattr(runner, "winner_masks", lambda frame, catalog: np.empty(0, dtype=bool))
    monkeypatch.setattr(runner.search, "aggregate_grid", aggregate)
    monkeypatch.setattr(
        runner.search,
        "refine",
        lambda frames, initial, metric, loss, **kwargs: (
            deepcopy(initial),
            aggregate(frames, initial["mode"], kwargs["budget"])[0],
            [],
        ),
    )
    result, shortlist = runner.optimize_block(tuning, selection, [], tmp_path, [])
    assert label_calls == list(range(160, 190))
    assert set(result["per_mode"]) == set(runner.MODES)
    assert shortlist == []
    frozen = json.loads((tmp_path / "training_finalists.json").read_text(encoding="utf-8"))
    assert all("selection_score" not in row for row in frozen)
    assert all("selection_score" in row for row in result["finalists"])


def test_mocked_full_run_preserves_old_ticket_keys_freezes_all_outer_before_grade_and_runs_real_promotion(
    tmp_path, monkeypatch
):
    old, output = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data/lotto_numbers.db").write_bytes(b"unchanged database")
    runner.write_json(old / "manifest.json", {})
    runner.write_json(old / "generation.json", {"complete": True})
    records = [{"round": number, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7} for number in range(1, 1237)]
    runner.write_json(old / "draws.snapshot.json", records)
    old_rows = [{"round": number, "winning_combination_retained": True} for number in range(1147, 1237)]
    runner.write_json(old / "evaluation.json", {"rows": {"baseline": old_rows}})
    for cutoff in runner.CUTOFFS:
        directory = old / "blocks" / str(cutoff)
        directory.mkdir(parents=True)
        np.savez_compressed(
            directory / "issued.npz",
            **{f"{number}_baseline": np.arange(1000, dtype=np.int32) for number in range(cutoff + 1, cutoff + 31)},
        )
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.previous, "assert_frozen", lambda output, manifest: None)
    monkeypatch.setattr(runner, "sources", lambda: {"test": "fixed"})
    monkeypatch.setattr(
        runner,
        "generate_frames",
        lambda old, output, records, previous, manifest_hash: {
            "complete": True,
            "manifest_sha256": manifest_hash,
            "frames": [],
        },
    )
    monkeypatch.setattr(runner, "load_frame", lambda output, number, ledger: simple_frame(number))
    monkeypatch.setattr(runner.conditions, "build_catalog", lambda rows, round_num: [])
    monkeypatch.setattr(
        runner, "compile_for", lambda frame, catalog: np.empty((0, len(frame["candidates"])), dtype=bool)
    )
    monkeypatch.setattr(runner, "winner_masks", lambda frame, catalog: np.empty(0, dtype=bool))
    labeled = []

    def label(frame, records):
        if (output / "outer_generation.json").exists():
            ledger = json.loads((output / "outer_generation.json").read_text(encoding="utf-8"))
            assert ledger["complete"] and len(ledger["blocks"]) == 3
            labeled.append(frame["round"])
        return add_labels(frame, records)

    def optimize(*args, **kwargs):
        del kwargs
        # The new public signature separates already labeled tuning frames from
        # not-yet-labeled selection frames and passes records only as an explicit
        # phase-scoped input; the stub avoids locking old positional layout.
        directory = next(value for value in args if isinstance(value, type(tmp_path)))
        chosen = {"policy": policy(), "loss_band": 0.05, "candidate_id": "fixed"}
        result = {
            "selected": {metric: deepcopy(chosen) for metric in runner.METRICS},
            "per_mode": {mode: {**chosen, "policy": policy(mode)} for mode in runner.MODES},
        }
        runner.write_json(directory / "optimization.json", result)
        runner.write_json(directory / "shortlist.json", [])
        return result, []

    monkeypatch.setattr(runner, "label_frame", label)
    monkeypatch.setattr(runner, "optimize_block", optimize)
    real_grade = runner.grade

    def grade(frame, indices, retained):
        assert (output / "outer_generation.json").exists(), "Outer grading started before every block was issued"
        return real_grade(frame, indices, retained)

    monkeypatch.setattr(runner, "grade", grade)
    result = runner.run(old, output)
    assert result["complete"] and result["integrity_verified"] and result["production_changed"] is False
    assert labeled == list(range(1147, 1237))
    assert set(result["totals"]) == (
        set(runner.PLAN["outer_arms"])
        | {f"model_{mode}" for mode in runner.MODES}
        | {f"same_filter_{mode}" for mode in runner.MODES}
    )
    assert all(row["tickets"] == 90000 and row["full_budget"] for row in result["totals"].values())
    assert "checks" in result["promotion"]
    assert result["promotion"]["checks"]["complete_equal_budget"]
    assert result["promotion"]["promoted"] is False
    for cutoff in runner.CUTOFFS:
        selected = json.loads((output / "blocks" / str(cutoff) / "selected.json").read_text(encoding="utf-8"))
        shared = selected["policies"]["direct_any"]
        for mode in runner.MODES:
            same_filter = selected["policies"][f"same_filter_{mode}"]
            assert same_filter == {**shared, "mode": mode}
        with np.load(output / "blocks" / str(cutoff) / "issued.npz", allow_pickle=False) as archive:
            assert f"old_baseline_{cutoff + 1}" in archive.files
            assert f"direct_any_{cutoff + 1}" in archive.files
