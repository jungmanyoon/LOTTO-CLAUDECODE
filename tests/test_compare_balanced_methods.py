"""Integrity, filter order and causal phase boundaries for the comparison CLI."""

import json

import numpy as np
import pytest
import yaml

from src.scripts import compare_balanced_methods as runner


@pytest.fixture
def frame():
    candidates = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [1, 9, 17, 25, 33, 41]], dtype=np.uint8)
    return {
        "round": 101,
        "train_until": 100,
        "families": ["a", "b"],
        "candidates": candidates,
        "ticks": np.array([[0, 1, 4], [4, 4, 2]], dtype=np.uint16),
        "orders": {mode: np.arange(3, dtype=np.int32) for mode in runner.MODES},
        "hits": np.array([6, 5, 3], dtype=np.uint8),
        "bonus_hits": np.array([False, True, False]),
        "winner_ticks": np.array([0, 4], dtype=np.uint16),
    }


def policy(ticks=(0, 0)):
    return {"threshold_ticks": list(ticks), "selection_mode": "ml"}


def test_filter_union_precedes_selection_and_is_order_invariant(frame):
    selected, meta = runner.issue(frame, policy(), {"auto-tickets": 2})
    assert selected.tolist() == [1, 2] and meta["survivors"] == 2
    reversed_frame = {**frame, "ticks": frame["ticks"][::-1], "families": frame["families"][::-1]}
    other, _ = runner.issue(reversed_frame, policy(), {"auto-tickets": 2})
    np.testing.assert_array_equal(selected, other)
    chosen, meta = runner.issue(frame, policy((2, 0)), {"auto-tickets": 2})
    assert chosen.tolist() == [2] and not meta["full_budget"]


def test_portfolio_receives_only_survivors(frame, monkeypatch):
    import src.core.coverage_portfolio as portfolio

    def select(candidates, base_order, *, budget):
        np.testing.assert_array_equal(candidates, frame["candidates"][[1, 2]])
        assert budget == 2 and base_order.tolist() == [0, 1]
        return np.array([1, 0]), {"test": True}

    monkeypatch.setattr(portfolio, "select_portfolio", select)
    selected, meta = runner.issue(frame, policy(), {"auto-tickets": 2}, "coverage")
    assert selected.tolist() == [2, 1] and meta["test"]
    with pytest.raises(ValueError, match="Unknown portfolio"):
        runner.issue(frame, policy(), {"auto-tickets": 2}, "other")
    with pytest.raises(ValueError, match="wrong family"):
        runner.issue(frame, policy((0,)), {"auto-tickets": 2})


def test_grading_distinguishes_bonus_and_winner_exclusion(frame):
    grade = runner.grade_indices(frame, np.array([1, 2]), policy(), {"auto-tickets": 2})
    assert grade["rank_counts"] == {"1": 0, "2": 1, "3": 0, "4": 0, "5": 1}
    assert grade["any_prizes"] == 2 and grade["four_plus_prizes"] == 1
    assert not grade["winning_combination_retained"]
    partial = runner.grade_indices(frame, np.array([1]), policy(), {"auto-tickets": 2})
    summary = runner.summarize([partial], 2)
    assert summary["partial_only"] and summary["any_prize_percent"] is None
    assert summary["tickets"] == 1


def test_saved_frame_rejects_coordinated_metadata_tampering(frame, tmp_path):
    (tmp_path / "frames").mkdir()
    arrays = {
        "candidates": frame["candidates"],
        "ticks": frame["ticks"],
        **{f"order_{mode}": frame["orders"][mode] for mode in runner.MODES},
    }
    metadata = {
        "round": 101,
        "train_until": 100,
        "family_names": ["a", "b"],
        "candidate_sha256": "candidate",
        "models": {},
        "labels_used": False,
    }
    row = runner.save_frame(tmp_path, 101, arrays, metadata, "manifest")
    generation = {"frames": [row], "manifest_sha256": "manifest"}
    loaded = runner.load_frame(tmp_path, 101, generation)
    np.testing.assert_array_equal(loaded["ticks"], frame["ticks"])
    path = tmp_path / "frames/101.json"
    changed = json.loads(path.read_text())
    changed["train_until"] = 101
    changed.pop("metadata_sha256")
    changed["metadata_sha256"] = runner.digest_json(changed)
    path.write_text(json.dumps(changed))
    with pytest.raises(RuntimeError, match="metadata changed"):
        runner.load_frame(tmp_path, 101, generation)


def test_generation_excludes_future_and_rejects_missing_previous(monkeypatch):
    import src.ml.causal_candidate_ranker as ranker

    def fail(*args, **kwargs):
        pytest.fail("Ranking should not see invalid history")

    monkeypatch.setattr(ranker, "prepare_candidate_orders", fail)
    row = {"round": 3, "numbers": [1, 2, 3, 4, 5, 6], "draw_date": "2020-01-01"}
    with pytest.raises(ValueError, match="strictly earlier"):
        runner.generate_frame([row], 3, {})
    with pytest.raises(ValueError, match="preceding"):
        runner.generate_frame([row], 5, {})


def _grade(number, any_count, four, kept=True):
    return {
        "round": number,
        "tickets": 1000,
        "full_budget": True,
        "any_prizes": any_count,
        "four_plus_prizes": four,
        "winning_combination_retained": kept,
        "rank_counts": {"1": 0, "2": 0, "3": 0, "4": four, "5": any_count - four},
    }


def test_promotion_checks_paired_draws_and_each_block():
    base = [_grade(number, 20, 1) for number in range(1147, 1237)]
    better = [_grade(number, 21, 1) for number in range(1147, 1237)]
    blocks = [
        {
            "cutoff": runner.BLOCK_CUTOFFS[i // 30],
            "summary": {
                "baseline": runner.summarize(base[i : i + 30], 1000),
                "balanced_any": runner.summarize(better[i : i + 30], 1000),
            },
        }
        for i in (0, 30, 60)
    ]
    rows = {"baseline": base, "balanced_any": better}
    decision = runner.promotion_decision(blocks, rows, 123)
    assert decision["eligible"] and not decision["promoted"]
    assert decision["paired_round_bootstrap_total_difference_95_interval"] == [90.0, 90.0]
    shortened = {"baseline": base[:60], "balanced_any": better[:60]}
    assert not runner.promotion_decision(blocks[:2], shortened, 123)["eligible"]
    blocks[0]["summary"]["balanced_any"]["winning_combinations_retained"] = 26
    assert not runner.promotion_decision(blocks, rows, 123)["eligible"]
    assert not runner.promotion_decision(blocks, {"baseline": base, "balanced_any": []}, 123)["eligible"]
    rows["balanced_any"] = better[::-1]
    with pytest.raises(ValueError, match="matching target"):
        runner.promotion_decision(blocks, rows, 123)


def test_full_runner_generates_before_optimization_and_freezes_before_grading(tmp_path, monkeypatch):
    import src.core.balanced_thresholds as balanced

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/lotto_numbers.db").write_bytes(b"unchanged")
    records = [
        {"round": n, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7, "draw_date": "2020-01-01"}
        for n in range(1, 1237)
    ]
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text(json.dumps(records))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"auto-candidate-count": 30000, "auto-tickets": 1000}))
    plan = tmp_path / "PLAN.md"
    plan.write_text("frozen plan")
    output = tmp_path / "run"
    generated = []
    monkeypatch.setattr(runner, "source_hashes", lambda: {})

    def generate(prior, number, config):
        assert max(row["round"] for row in prior) == number - 1
        generated.append(number)
        # Synthetic producer tests orchestration rather than rerunning model training.
        candidates = np.tile(np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8), (1000, 1))
        arrays = {
            "candidates": candidates,
            "ticks": np.ones((2, 1000), dtype=np.uint16),
            **{f"order_{mode}": np.arange(1000, dtype=np.int32) for mode in runner.MODES},
        }
        return arrays, {
            "round": number,
            "train_until": number - 1,
            "family_names": ["a", "b"],
            "candidate_sha256": "synthetic",
            "models": {},
            "labels_used": False,
        }

    def label(frame, records, config):
        assert len(generated) == 180
        return {
            **frame,
            "hits": np.full(1000, 3, dtype=np.uint8),
            "winner_ticks": np.ones(2, dtype=np.uint16),
            "bonus_hits": np.zeros(1000, dtype=bool),
        }

    def optimize(tune, selection, config):
        assert len(generated) == 180
        assert len(tune) == 60 and len(selection) == 30
        assert tune[-1]["round"] < selection[0]["round"]
        return {"baseline_selected": policy(), "selected": {"any_prize": policy(), "four_plus": policy()}}

    original_grade = runner.grade_indices

    def grade(frame, selected, policy, config):
        # Outer grading must follow issued artifact creation for its block.
        for cutoff in runner.BLOCK_CUTOFFS:
            if cutoff < frame["round"] <= cutoff + 30:
                assert (output / "blocks" / str(cutoff) / "issued.npz").is_file()
        return original_grade(frame, selected, policy, config)

    monkeypatch.setattr(runner, "generate_frame", generate)
    monkeypatch.setattr(runner, "label_frame", label)
    monkeypatch.setattr(balanced, "optimize_frames", optimize)
    monkeypatch.setattr(runner, "choose_variant", lambda *args: {"variant": "rank"})
    monkeypatch.setattr(runner, "grade_indices", grade)
    result = runner.run(snapshot, output, config, plan)
    assert result["complete"] and not result["promotion"]["eligible"]
    assert result["summary"]["baseline"]["tickets"] == 90000
    assert result["database_before_sha256"] == result["database_after_sha256"]
    with pytest.raises(FileExistsError):
        runner.run(snapshot, output, config, plan)
