"""Independent objective, budget and phase checks for compression-only audit."""

import copy
import json

import numpy as np
import pytest

from src.scripts import compare_compression_finalists as audit


def finalist(
    identifier="a",
    *,
    state=0,
    clauses=(),
    mode="uniform",
    train_survivors=900000,
    select_survivors=450000,
    train_retained=60,
    select_retained=30,
):
    return {
        "id": identifier,
        "policy": {"mode": mode, "state": state, "clauses": list(clauses)},
        "training_score": [60000, 200, 20, train_survivors, 0, train_retained],
        "selection_score": [30000, 100, 10, select_survivors, 0, select_retained],
    }


def test_compression_precedes_prizes_retention_and_total_removal():
    # A has more total removal and prizes, but worse worst-window removal.
    a = finalist("a", state=0, train_survivors=180000, select_survivors=540000)
    b = finalist("b", state=128, train_survivors=900000, select_survivors=450000, train_retained=54, select_retained=27)
    a["selection_score"][1:3] = [999, 99]
    result = audit.select_compression_filter([a, b], 0.10)
    assert result["chosen_filter"]["policy"]["state"] == 128
    assert result["chosen_filter"]["training"]["removed_fraction"] == 0.5
    assert result["chosen_filter"]["selection"]["removed_fraction"] == 0.5


def test_each_cap_is_independent_instead_of_strictest_first():
    conservative = finalist("a", state=0, train_survivors=1500000, select_survivors=750000)
    compressed = finalist(
        "b", state=128, train_survivors=600000, select_survivors=300000, train_retained=51, select_retained=26
    )
    assert audit.select_compression_filter([conservative, compressed], 0.10)["chosen_filter"]["policy"]["state"] == 0
    assert audit.select_compression_filter([conservative, compressed], 0.15)["chosen_filter"]["policy"]["state"] == 128


@pytest.mark.parametrize(
    "training,selection,cap,expected",
    [
        (54, 27, 0.10, True),
        (54, 26, 0.10, False),
        (53, 27, 0.10, False),
        (51, 26, 0.15, True),
        (51, 25, 0.15, False),
        (50, 26, 0.15, False),
        (48, 24, 0.20, True),
        (47, 24, 0.20, False),
        (48, 23, 0.20, False),
    ],
)
def test_loss_caps_are_integer_counts_in_both_windows(training, selection, cap, expected):
    result = audit.select_compression_filter([finalist(train_retained=training, select_retained=selection)], cap)
    assert (result["chosen_filter"] is not None) == expected
    assert result["allowed_selection_losses"] == int(30 * cap + 1e-9)


def test_canonical_dedup_ignores_mode_and_score_but_cross_checks_filter_measurements():
    a = finalist("a", state=128, clauses=(2, 1))
    b = finalist("b", state=128, clauses=(1, 2, 1), mode="ml")
    b["training_score"][1:3] = [99, 9]
    b["selection_score"][1:3] = [98, 8]
    result = audit.select_compression_filter([a, b], 0.20)
    assert result["unique_filter_count"] == 1
    assert result["chosen_filter"]["policy"] == {"state": 128, "clauses": [1, 2]}
    assert result["chosen_filter"]["source_modes"] == ["ml", "uniform"]
    for window, column in (
        ("training_score", 0),
        ("training_score", 3),
        ("selection_score", 4),
        ("selection_score", 5),
    ):
        changed = copy.deepcopy(b)
        changed[window][column] += -1 if column != 4 else 1
        with pytest.raises(ValueError, match="duplicates disagree"):
            audit.deduplicate_filters([a, changed])


def test_insufficient_budget_rejected_even_when_retention_and_compression_are_best():
    partial = finalist("partial", state=128, train_survivors=30000, select_survivors=10000)
    partial["selection_score"][0] = 29999
    complete = finalist("complete")
    result = audit.select_compression_filter([partial, complete], 0.20)
    assert result["chosen_filter"]["policy"]["state"] == 0
    rejected = next(row for row in result["candidates"] if row["policy"]["state"] == 128)
    assert rejected["rejection_reasons"] == ["selection_insufficient_budget"]


def test_exact_integer_tie_break_prefers_retention_then_fewer_clauses_and_stable_id():
    first = finalist("first", clauses=(0,), train_retained=54, select_retained=27)
    second = finalist("second", state=128, train_retained=60, select_retained=30)
    assert audit.select_compression_filter([first, second], 0.20)["chosen_filter"]["policy"]["state"] == 128
    first["training_score"][5], first["selection_score"][5] = 60, 30
    assert audit.select_compression_filter([first, second], 0.20)["chosen_filter"]["policy"]["state"] == 128
    third = finalist("third", state=256)
    forward = audit.select_compression_filter([second, third], 0.20)
    backward = audit.select_compression_filter([third, second], 0.20)
    assert forward["chosen_filter"]["id"] == backward["chosen_filter"]["id"]


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_caps_are_not_silently_relaxed(cap):
    with pytest.raises(ValueError):
        audit.select_compression_filter([finalist()], cap)


def test_invalid_states_clauses_and_saved_scores_raise():
    for policy in ({"state": True}, {"state": 512}, {"state": 0, "clauses": [-1]}, {"state": 0, "clauses": [True]}):
        with pytest.raises(ValueError):
            audit.canonical_filter(policy)
    for score in ([1, 2], [60000, 1, 2, 900000, 0, 60], [60000, 2, 1, 1800001, 0, 60]):
        with pytest.raises(ValueError):
            audit.pool_metrics(score, 60)


def test_all_eight_rankers_scored_after_filter_fixed_with_separate_prize_objectives(monkeypatch):
    chosen = audit.select_compression_filter([finalist()], 0.20)["chosen_filter"]
    frames = [{"round": number, "orders": {mode: None for mode in audit.MODES}} for number in range(1117, 1147)]
    seen = []

    def score_policy(passed, policy, budget):
        assert passed is frames and budget == 1000
        assert {key: policy[key] for key in ("state", "clauses")} == chosen["policy"]
        seen.append(policy["mode"])
        any_prize, four = {"extra_trees": (140, 12), "naive_bayes": (120, 20)}.get(policy["mode"], (100, 10))
        return np.array([30000, any_prize, four, 450000, 0, 30], dtype=np.int64)

    monkeypatch.setattr(audit.search, "score_policy", score_policy)
    result = audit.select_rankers(frames, chosen)
    assert seen == list(audit.MODES)
    assert result["policies"]["any_prize"]["mode"] == "extra_trees"
    assert result["policies"]["four_plus"]["mode"] == "naive_bayes"
    with pytest.raises(ValueError, match="thirty"):
        audit.select_rankers(frames[:-1], chosen)
    del frames[0]["orders"]["tree"]
    with pytest.raises(ValueError, match="Missing required"):
        audit.select_rankers(frames, chosen)


def test_ranker_recomputed_pool_must_match_frozen_filter_score(monkeypatch):
    chosen = audit.select_compression_filter([finalist()], 0.20)["chosen_filter"]
    frames = [{"round": i, "orders": {mode: None for mode in audit.MODES}} for i in range(30)]
    monkeypatch.setattr(audit.search, "score_policy", lambda *args: np.array([30000, 100, 10, 450001, 0, 30]))
    with pytest.raises(RuntimeError, match="disagrees"):
        audit.select_rankers(frames, chosen)


def test_unavailable_is_not_confused_with_an_excluded_winner_or_equal_budget():
    missing = audit.unavailable_grade(1147, "No feasible filter")
    assert missing["winning_combination_retained"] is None
    result = audit.summarize([missing])
    assert result["partial_only"] and not result["fair_equal_budget_comparison"]
    assert result["winning_combinations_excluded"] == result["retention_evaluable_rounds"] == 0
    assert result["unavailable_rounds"] == [1147]


def test_literal_conditions_preserve_numeric_and_context_definitions():
    catalog = [
        {"feature": "history_max_match", "op": "ge", "value": 5},
        {"feature": "odd_count", "op": "eq", "value": 0},
        {"feature": "odd_count", "op": "eq", "value": 3},
    ]
    extra = {"feature": "sum", "op": "ge", "value": 170, "context": {"length": 2, "value": 170}}
    result = audit.literal_conditions({"state": 257, "clauses": [0]}, [extra], catalog)
    assert result["match_ge"] == 5 and result["odd_reject_values"] == [0]
    assert result["selected_conditions"] == [catalog[0], catalog[1], extra]


def test_run_freezes_every_block_before_grading_and_preserves_infeasible_caps(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "new"
    snapshot = tmp_path / "snapshot.json"
    records = [{"round": number} for number in range(1, 1237)]
    audit.discrete.write_json(snapshot, records)
    database = tmp_path / "data/lotto_numbers.db"
    database.parent.mkdir()
    database.write_bytes(b"unchanged")
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "source_hashes", lambda: {"test_source": "frozen"})
    original = {"snapshot_sha256": audit.discrete.previous.digest_file(snapshot), "source_sha256": {}}
    audit.discrete.write_json(source / "manifest.json", original)
    audit.discrete.write_json(
        source / "generation.json",
        {
            "complete": True,
            "manifest_sha256": audit.discrete.previous.digest_file(source / "manifest.json"),
            "frames": [],
        },
    )
    audit.discrete.write_json(source / "outer_generation.json", {"complete": True})
    names = ("old_baseline", "direct_any", "uniform_full", "uniform_same_pool")
    audit.discrete.write_json(
        source / "evaluation.json",
        {"complete": True, "totals": {name: {} for name in names}, "rows": {name: [] for name in names}},
    )
    for cutoff in audit.CUTOFFS:
        folder = source / "blocks" / str(cutoff)
        row = finalist(train_survivors=1800000, select_survivors=900000, select_retained=26 if cutoff == 1176 else 30)
        audit.discrete.write_json(folder / "optimization.json", {"finalists": [row]})
        for name in ("shortlist", "catalog"):
            audit.discrete.write_json(folder / f"{name}.json", [])
        audit.discrete.write_json(
            folder / "selected.json",
            {
                f"{name}_sha256": audit.discrete.previous.digest_file(folder / f"{name}.json")
                for name in ("optimization", "shortlist", "catalog")
            },
        )
    order = np.arange(30000, dtype=np.int64)
    candidates = np.zeros((30000, 6), dtype=np.uint8)
    phases = []

    def load_frame(source_run, number, generation):
        assert source_run == source
        return {
            "round": number,
            "candidates": candidates,
            "orders": {mode: order for mode in audit.MODES},
            "base_allowed": np.ones(30000, dtype=bool),
            "matches": np.zeros(30000, dtype=np.uint8),
            "odd": np.full(30000, 3, dtype=np.uint8),
        }

    def label_frame(frame, permitted_records):
        assert (output / "manifest.json").exists()
        if max(row["round"] for row in permitted_records) == 1236:
            frozen = audit.read(output / "outer_generation.json")
            assert frozen["complete"] and len(frozen["blocks"]) == 3
            assert all((output / "blocks" / str(cutoff) / "issued.npz").exists() for cutoff in audit.CUTOFFS)
            phases.append("outer_grade")
        else:
            assert "outer_grade" not in phases
            assert frame["round"] <= max(row["round"] for row in permitted_records)
            phases.append("inner_selection")
        frame.update(
            hits=np.zeros(30000, dtype=np.uint8),
            bonus_hits=np.zeros(30000, dtype=bool),
            winner_base_allowed=frame["round"] not in range(1147, 1151),
            winner_match=0,
            winner_odd=3,
        )
        return frame

    monkeypatch.setattr(audit.discrete, "load_frame", load_frame)
    monkeypatch.setattr(audit.discrete, "label_frame", label_frame)
    monkeypatch.setattr(audit.discrete, "compile_for", lambda frame, catalog: np.zeros((0, 30000), dtype=bool))
    monkeypatch.setattr(audit.discrete, "winner_masks", lambda frame, catalog: np.zeros(0, dtype=bool))
    result = audit.run(source, snapshot, output)
    assert result["complete"] and result["source_unchanged"]
    assert result["promotion"]["promoted"] is False
    assert phases == ["inner_selection"] * 90 + ["outer_grade"] * 90
    for suffix in ("any", "four", "uniform"):
        partial, complete = result["totals"][f"cap_10_{suffix}"], result["totals"][f"cap_15_{suffix}"]
        assert partial["tickets"] == 60000 and partial["partial_only"]
        assert partial["retention_evaluable_rounds"] == 60
        assert partial["unavailable_rounds"] == list(range(1177, 1207))
        assert complete["tickets"] == 90000 and complete["fair_equal_budget_comparison"]
    with np.load(output / "blocks/1176/issued.npz", allow_pickle=False) as issued:
        assert issued["cap_10_any_1177"].size == 0
    selected = audit.read(output / "blocks/1206/selected.json")
    assert all(len(result["mode_scores"]) == 8 for result in selected["caps"].values())
    assert database.read_bytes() == b"unchanged"
    with pytest.raises(ValueError, match="must not exist"):
        audit.run(source, snapshot, output)
    with pytest.raises(ValueError, match="outside"):
        audit.run(source, snapshot, source / "nested")


def test_input_hash_tampering_is_detected(tmp_path, monkeypatch):
    database = tmp_path / "data/lotto_numbers.db"
    database.parent.mkdir()
    database.write_bytes(b"db")
    watched = tmp_path / "source.json"
    watched.write_text(json.dumps({"a": 1}))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "source_hashes", lambda: {"source": "same"})
    manifest = {
        "source_sha256": {"source": "same"},
        "input_sha256": {str(watched): audit.discrete.previous.digest_file(watched)},
        "database_before_sha256": audit.discrete.previous.digest_file(database),
    }
    audit.verify_inputs(manifest)
    watched.write_text("tampered")
    with pytest.raises(RuntimeError, match="input changed"):
        audit.verify_inputs(manifest)
