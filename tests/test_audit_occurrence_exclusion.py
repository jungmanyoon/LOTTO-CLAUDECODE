"""The snapshot audit preserves its cutoff and reports exact overlapping exclusions."""

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import src.scripts.audit_occurrence_exclusion as audit_module


pytestmark = pytest.mark.unit


@pytest.fixture
def isolated_audit(tmp_path, monkeypatch):
    records = [
        {"round": number, "numbers": list(range(number, number + 6)), "draw_date": f"2026-01-{number:02d}"}
        for number in range(1, 4)
    ]
    snapshot = tmp_path / "draws.json"
    snapshot.write_text(json.dumps(records), encoding="utf-8")
    config = tmp_path / "settings.yaml"
    config.write_text("strategy: occurrence_exclusion\n", encoding="utf-8")
    output = tmp_path / "audit"
    rules = [
        {
            "id": str(number),
            "source": "legacy" if number == 1 else "extended",
            "family": "홀수 개수",
            "kind": "atom",
            "clauses": [{"feature": "odd_count", "op": "eq", "threshold": number}],
            "training_occurrences": 0,
            "training_opportunities": 2,
            "occurrence_rate": 0.0,
        }
        for number in (1, 2)
    ]
    policy = {
        "strategy": "occurrence_exclusion",
        "status": "no_validated_advantage",
        "train_until": 2,
        "prediction_round": 3,
        "fingerprint": "frozen-test-policy",
        "rules": rules,
        "validation": [{"passed": False, "draws_rejected": 1}],
    }
    diagnostics = {
        "input_combinations": 6,
        "retained_combinations": 2,
        "pattern_rejected": 4,
        "rules": [
            {**rules[0], "raw_removed_count": 3, "marginal_removed_count": 3},
            {**rules[1], "raw_removed_count": 3, "marginal_removed_count": 1},
        ],
    }
    calls = []
    combos = np.asarray([range(number, number + 6) for number in range(1, 7)], dtype=np.int8)

    class Engine:
        def __init__(self, history, config_path, cache_dir):
            assert history.get_last_round() == history.get_latest_round() == 2
            assert [row[0] for row in history.get_all_numbers()] == [1, 2]
            assert Path(config_path) == output / "config.snapshot.yaml"
            assert Path(config_path).read_bytes() == config.read_bytes()
            assert Path(cache_dir) == output / "policy_cache"
            calls.append("init")

        def ensure(self, train_until):
            assert train_until == 2
            calls.append("ensure")
            return deepcopy(policy)

        def filter_pool(self, supplied, supplied_policy):
            assert supplied is combos
            assert supplied_policy == policy
            calls.append("filter")
            return np.arange(6 - diagnostics["retained_combinations"], 6, dtype=np.int32), deepcopy(diagnostics)

    monkeypatch.setattr(audit_module, "HistoricalFilterPolicy", Engine)
    monkeypatch.setattr(audit_module, "TOTAL_COMBINATIONS", 6)
    monkeypatch.setattr(audit_module.ExtremenessScorer, "all_combinations", lambda: combos)
    return {
        "snapshot": snapshot,
        "config": config,
        "output": output,
        "policy": policy,
        "diagnostics": diagnostics,
        "calls": calls,
        "run": lambda **kwargs: audit_module.audit(snapshot, output, config, kwargs.get("train_until", 2)),
    }


def test_strict_history_input_and_exact_union_without_validation_veto(isolated_audit):
    fixture = isolated_audit
    before = fixture["snapshot"].read_bytes()
    result = fixture["run"]()
    assert fixture["calls"] == ["init", "ensure", "filter"]
    assert result["complete"] and result["train_until"] == 2
    assert result["raw_removed_count_sum"] == 6
    assert result["marginal_removed_count_sum"] == result["joint_removed_count"] == 4
    assert result["retained_combinations"] == 2 and result["active_rule_count"] == 2
    assert result["status"] == "no_validated_advantage" and not result["validation"][0]["passed"]
    assert result["snapshot_sha256"] == hashlib.sha256(before).hexdigest()
    assert fixture["snapshot"].read_bytes() == before
    output = fixture["output"]
    history = json.loads((output / "history.snapshot.json").read_text(encoding="utf-8"))
    assert [row["round"] for row in history] == [1, 2]
    assert json.loads((output / "policy.json").read_text(encoding="utf-8")) == fixture["policy"]
    with (output / "rules.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["cumulative_joint_removed_count"] for row in rows] == ["3", "4"]
    assert [row["remaining_count"] for row in rows] == ["3", "2"]
    assert [row["overlap_with_previous_count"] for row in rows] == ["0", "2"]
    assert rows[0]["historical_occurrences"] == "0" and rows[0]["family"] == "홀수 개수"
    assert json.loads(rows[1]["rule_json"]) == fixture["diagnostics"]["rules"][1]


@pytest.mark.parametrize("cutoff", [0, -1, True, 1.5, 4])
def test_invalid_or_unavailable_cutoff_fails_before_engine_initialization(isolated_audit, cutoff):
    with pytest.raises(ValueError):
        isolated_audit["run"](train_until=cutoff)
    assert not isolated_audit["calls"]


@pytest.mark.parametrize("key,value", [("strategy", "joint_occurrence"), ("train_until", 3), ("prediction_round", 4)])
def test_wrong_strategy_or_policy_cutoff_does_not_generate_full_space(isolated_audit, key, value):
    isolated_audit["policy"][key] = value
    with pytest.raises(ValueError):
        isolated_audit["run"]()
    assert isolated_audit["calls"] == ["init", "ensure"]
    result = json.loads((isolated_audit["output"] / "summary.json").read_text(encoding="utf-8"))
    assert not result["complete"]


@pytest.mark.parametrize("error", ["wrong_total", "negative_raw", "too_large_marginal", "wrong_union", "missing_rule"])
def test_inconsistent_counts_cannot_publish_a_complete_audit(isolated_audit, error):
    diag = isolated_audit["diagnostics"]
    if error == "wrong_total":
        diag["input_combinations"] = 7
    elif error == "negative_raw":
        diag["rules"][0]["raw_removed_count"] = -1
    elif error == "too_large_marginal":
        diag["rules"][0]["marginal_removed_count"] = 4
    elif error == "wrong_union":
        diag["rules"][0]["marginal_removed_count"] = 2
    else:
        diag["rules"].pop()
    with pytest.raises(ValueError):
        isolated_audit["run"]()
    result = json.loads((isolated_audit["output"] / "summary.json").read_text(encoding="utf-8"))
    assert not result["complete"]
    assert not (isolated_audit["output"] / "rules.csv").exists()


def test_existing_artifacts_are_not_overwritten(isolated_audit):
    isolated_audit["run"]()
    summary = isolated_audit["output"] / "summary.json"
    before = summary.read_bytes()
    with pytest.raises(FileExistsError):
        isolated_audit["run"]()
    assert summary.read_bytes() == before
    assert isolated_audit["calls"] == ["init", "ensure", "filter"]


def test_empty_active_rules_are_a_valid_full_pool_result():
    diagnostics = {"input_combinations": 6, "retained_combinations": 6, "pattern_rejected": 0, "rules": []}
    assert audit_module._rule_rows(diagnostics, 6, 6) == []


@pytest.mark.parametrize(
    "clause",
    [
        {"feature": "legacy_odd_count", "op": "not_in", "values": [1, 2, 3, 4, 5]},
        {"feature": "legacy_sum", "op": "lt", "threshold": 21},
        {"feature": "legacy_sum", "op": "gt", "threshold": 255},
    ],
)
def test_new_operators_are_preserved_without_threshold_assumptions(isolated_audit, clause):
    rule = isolated_audit["diagnostics"]["rules"][0]
    rule["clauses"] = [clause]
    rule["family"] = "legacy:odd_count"
    rule.pop("source")
    rule["cutoff_percent"] = 1.5
    row = audit_module._rule_rows(isolated_audit["diagnostics"], 6, 2)[0]
    assert json.loads(row["condition"]) == [clause]
    assert json.loads(row["rule_json"])["clauses"] == [clause]
    assert row["cutoff_percent"] == 1.5 and row["source"] == "legacy"


def test_unknown_conditional_rate_is_distinct_from_observed_zero_occurrences(isolated_audit):
    known_zero, unknown = isolated_audit["diagnostics"]["rules"]
    known_zero.update(training_occurrences=0, training_opportunities=2, occurrence_rate=0.0)
    unknown.update(
        training_occurrences=0,
        training_opportunities=0,
        occurrence_rate=None,
        kind="repeat",
        length=3,
        active_for_prediction=False,
        evidence="unobserved_opportunity",
    )
    rows = audit_module._rule_rows(isolated_audit["diagnostics"], 6, 2)
    assert rows[0]["occurrence_percent"] == 0.0
    assert rows[1]["occurrence_percent"] == "unknown"
    assert rows[1]["historical_occurrences"] == 0 and rows[1]["opportunities"] == 0
    assert rows[1]["length"] == 3 and rows[1]["active_for_prediction"] is False
    assert rows[1]["evidence"] == "unobserved_opportunity"
    assert json.loads(rows[1]["rule_json"])["occurrence_rate"] is None


def test_inactive_repeat_is_counted_as_selected_but_not_currently_active(isolated_audit):
    inactive = isolated_audit["policy"]["rules"][1]
    inactive.update(kind="repeat", active_for_prediction=False, length=3)
    diagnostics = isolated_audit["diagnostics"]
    diagnostics["rules"][1].update(inactive, raw_removed_count=0, marginal_removed_count=0)
    diagnostics.update(retained_combinations=3, pattern_rejected=3)
    result = isolated_audit["run"]()
    assert result["selected_rule_count"] == 2
    assert result["active_rule_count"] == 1
    assert result["joint_removed_count"] == 3
