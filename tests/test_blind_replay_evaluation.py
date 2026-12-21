"""Frozen blind predictions are scored with real prize rules and matched budgets."""

from copy import deepcopy

import pytest

from src.backtesting.blind_replay_evaluation import evaluate_frozen_records, write_evaluation_report


pytestmark = pytest.mark.unit


def example():
    tickets = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7], [1, 2, 3, 4, 5, 8], [1, 2, 3, 4, 8, 9], [1, 2, 3, 8, 9, 10]]
    random_tickets = [
        [11, 12, 13, 14, 15, 16],
        [17, 18, 19, 20, 21, 22],
        [23, 24, 25, 26, 27, 28],
        [29, 30, 31, 32, 33, 34],
        [35, 36, 37, 38, 39, 40],
    ]
    record = {
        "round": 501,
        "train_until": 500,
        "complete": True,
        "pool_count": 8145060,
        "predictions": tickets,
        "policy": {"train_until": 500, "rules": [], "context": {}, "fingerprint": "fixture", "combined": {}},
        "baselines": {
            "same_pool_uniform": random_tickets,
            "whole_space_uniform": random_tickets,
            "same_pool_uniform_replicates": [random_tickets, tickets],
            "whole_space_uniform_replicates": [random_tickets, tickets],
        },
    }
    draw = {"round": 501, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7, "draw_date": "2026-01-01"}
    return record, draw


def test_all_five_ranks_and_random_benchmark_are_scored_without_mutation(tmp_path):
    record, draw = example()
    before = deepcopy(record)
    result = evaluate_frozen_records([record], [draw], simulations=20)
    assert record == before
    selected = result["strategies"]["prediction"]
    assert selected["rank_counts"] == {str(rank): 1 for rank in range(1, 6)}
    assert selected["any_prizes"] == 5 and selected["winning_rounds"] == 1
    assert result["strategies"]["whole_space_uniform"]["any_prizes"] == 0
    assert result["random_selection_reference"]["same_pool_uniform"]["any_prizes"]["mean"] == 2.5
    assert result["filter_preservation"]["retained"] == 1
    write_evaluation_report(result, tmp_path)
    assert (tmp_path / "REPORT.md").is_file() and (tmp_path / "ticket_results.csv").is_file()


@pytest.mark.parametrize("key,value", [("complete", False), ("train_until", 501)])
def test_incomplete_or_leaking_record_is_rejected(key, value):
    record, draw = example()
    record[key] = value
    with pytest.raises(ValueError):
        evaluate_frozen_records([record], [draw], simulations=2)


def test_mismatched_policy_cutoff_is_rejected():
    record, draw = example()
    record["policy"]["train_until"] = 501
    with pytest.raises(ValueError, match="Policy cutoff"):
        evaluate_frozen_records([record], [draw], simulations=2)


@pytest.mark.parametrize("artifact", [None, {}, "invalid"])
def test_large_schema_cannot_silently_fall_back_to_inline_comparison(artifact):
    record, draw = example()
    record["schema_version"] = 2
    record["baseline_artifact"] = artifact
    with pytest.raises(ValueError, match="external baseline artifact"):
        evaluate_frozen_records([record], [draw], simulations=2)


@pytest.mark.parametrize("kind", ["unequal_budget", "duplicate_ticket", "duplicate_monte_carlo", "invalid_bonus"])
def test_invalid_comparison_is_rejected(kind):
    record, draw = example()
    if kind == "unequal_budget":
        record["baselines"]["whole_space_uniform"] = record["predictions"][:4]
    elif kind == "duplicate_ticket":
        record["predictions"][1] = record["predictions"][0]
    elif kind == "duplicate_monte_carlo":
        record["baselines"]["whole_space_uniform_replicates"][0][1] = record["baselines"][
            "whole_space_uniform_replicates"
        ][0][0]
    else:
        draw["bonus_number"] = 6
    with pytest.raises(ValueError):
        evaluate_frozen_records([record], [draw], simulations=2)


def test_nonconsecutive_or_duplicate_rounds_are_not_silently_skipped():
    record, draw = example()
    with pytest.raises(ValueError, match="distinct and consecutive"):
        evaluate_frozen_records([record, record], [draw], simulations=2)


def test_filter_lost_target_is_reported_separately_from_ticket_performance():
    record, draw = example()
    record["policy"]["rules"] = [{"feature": "sum", "side": "low", "threshold": 21}]
    result = evaluate_frozen_records([record], [draw], simulations=2)
    assert result["filter_preservation"]["excluded_rounds"] == [501]
    assert result["strategies"]["prediction"]["any_prizes"] == 5


def test_tied_best_match_means_are_counted_in_random_reference_tail():
    record, draw = example()
    batch = [
        [1, 2, 11, 12, 13, 14],
        [3, 4, 15, 16, 17, 18],
        [5, 6, 19, 20, 21, 22],
        [7, 8, 23, 24, 25, 26],
        [9, 10, 27, 28, 29, 30],
    ]
    record["predictions"] = batch
    for arm in ("same_pool_uniform", "whole_space_uniform"):
        record["baselines"][arm] = batch
        record["baselines"][arm + "_replicates"] = [batch, batch]
    records, draws = [], []
    for round_num in range(501, 531):
        entry, label = deepcopy(record), deepcopy(draw)
        entry["round"] = label["round"] = round_num
        entry["train_until"] = entry["policy"]["train_until"] = round_num - 1
        records.append(entry)
        draws.append(label)
    result = evaluate_frozen_records(records, draws, simulations=2)
    for arm in ("same_pool_uniform", "whole_space_uniform"):
        metric = result["random_selection_reference"][arm]["mean_best_match"]
        assert metric["mean"] == metric["prediction_observed"] == 2.0
        assert metric["upper_tail_fraction"] == 1.0
