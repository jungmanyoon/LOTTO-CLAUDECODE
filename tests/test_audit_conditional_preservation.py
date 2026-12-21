"""Verify split independence, unchanged confirmation, issuance and causal replay."""

import itertools
import json

import numpy as np
import pytest

from src.scripts import audit_conditional_preservation as runner


UNIVERSE = np.asarray(list(itertools.islice(itertools.combinations(range(1, 46), 6), 30000)), dtype=np.int8)
INDICES = {tuple(map(int, ticket)): index for index, ticket in enumerate(UNIVERSE)}


def frame(number, candidates=UNIVERSE):
    indices = np.asarray([INDICES[tuple(map(int, ticket))] for ticket in candidates])
    return {
        "round": number,
        "train_until": number - 1,
        "candidates": candidates,
        "values": {"a": (indices < 3000).astype(np.int8), "b": ((indices >= 3000) & (indices < 9000)).astype(np.int8)},
        "availability": {"a": True, "b": True},
        "current_runs": {},
        "orders": {
            "uniform": np.random.default_rng(number).permutation(len(candidates)),
            "ml": np.arange(len(candidates) - 1, -1, -1),
        },
    }


def clause(feature, cutoff=1204):
    return {"id": feature, "feature": feature, "op": "eq", "value": 1, "context": None, "train_until": cutoff}


def fake_masks(candidate_frame, clauses, packed=True):
    if isinstance(clauses, dict):
        clauses = clauses["conditions"]
    values = np.asarray([candidate_frame["values"][item["feature"]] == item["value"] for item in clauses], dtype=bool)
    if not clauses:
        values = np.zeros((0, len(candidate_frame["candidates"])), dtype=bool)
    return np.packbits(values, axis=1, bitorder="little") if packed else values


def earlier_policy(directory, clauses):
    policy = {
        "round": 1205,
        "train_until": 1204,
        "profiles": {"wilson_95": {"clauses": clauses, "selected_indices": [0]}},
    }
    path = directory / "policies/1205.json.gz"
    runner.rolling.write_gzip(path, policy)
    runner.audit.write(
        directory / "policy_freezes/1205.json", {"round": 1205, "policy_sha256": runner.audit.digest(path)}
    )
    return path


def test_split_is_complete_disjoint_deterministic_and_independent_of_rank():
    source = frame(1235)
    search, holdout, info = runner.split_sample(source)
    assert len(search) == 20000 and len(holdout) == 10000
    assert set(search).isdisjoint(holdout)
    assert set(np.concatenate((search, holdout))) == set(range(30000))
    source["orders"] = {"uniform": np.arange(30000)}
    other_search, other_holdout, other_info = runner.split_sample(source)
    assert np.array_equal(search, other_search) and np.array_equal(holdout, other_holdout)
    assert info == other_info and info["holdout_used_for_policy_selection"] is False
    with pytest.raises(ValueError, match="30000"):
        runner.split_sample(frame(1235, UNIVERSE[:10]))


@pytest.mark.parametrize(
    ("passed", "unknown", "expected"),
    [
        (True, [], None),
        (False, [], "unchanged_policy_confirmation_loss_exceeded"),
        (True, ["a"], "unobserved_condition_in_confirmation"),
    ],
)
def test_confirmation_is_all_or_nothing_and_preserves_original_cutoff(tmp_path, monkeypatch, passed, unknown, expected):
    original = clause("a")
    path = earlier_policy(tmp_path, [original])
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    validation = {"passed": passed, "zero_opportunity_condition_ids": unknown}
    monkeypatch.setattr(runner, "validate_frozen_policy", lambda *args, **kwargs: validation)
    source = frame(1235)
    search, holdout, _ = runner.split_sample(source)
    result, removed = runner.confirmed_profile(tmp_path, 1235, 95, [], source, search, holdout)
    assert result["fallback_reason"] == expected
    assert result["clauses"] == ([original] if expected is None else [])
    assert result["source_policy_sha256"] == runner.audit.digest(path)
    assert int(removed.sum()) == (3000 if expected is None else 0)
    assert result["validation"] == validation


def test_confirmation_budget_gate_never_uses_holdout_and_rejects_changed_source(tmp_path, monkeypatch):
    path = earlier_policy(tmp_path, [clause("a")])
    source = frame(1235)
    search, holdout, _ = runner.split_sample(source)
    # Leave999 optimization candidates but all10000 heldout candidates. The
    # full sample could issue1000, yet the independent optimization gate fails.
    source["values"]["a"][:] = 0
    source["values"]["a"][search[:19001]] = 1
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    monkeypatch.setattr(
        runner, "validate_frozen_policy", lambda *args, **kwargs: {"passed": True, "zero_opportunity_condition_ids": []}
    )
    result, removed = runner.confirmed_profile(tmp_path, 1235, 95, [], source, search, holdout)
    assert result["fallback_reason"] == "confirmed_policy_has_fewer_than_1000_optimization_sample_survivors"
    assert result["proposed_full_sample_removed"] == 19001 and not removed.any()
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="issuance freeze"):
        runner.confirmed_profile(tmp_path, 1235, 95, [], source, search, holdout)


def test_empty_confirmed_policy_is_valid(tmp_path, monkeypatch):
    earlier_policy(tmp_path, [])
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    monkeypatch.setattr(
        runner, "validate_frozen_policy", lambda *args, **kwargs: {"passed": True, "zero_opportunity_condition_ids": []}
    )
    source = frame(1235)
    search, holdout, _ = runner.split_sample(source)
    result, removed = runner.confirmed_profile(tmp_path, 1235, 95, [], source, search, holdout)
    assert result["fallback_reason"] is None and result["clauses"] == [] and not removed.any()


def test_replay_freezes_every_policy_and_all_tickets_before_each_target_outcome(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr(runner, "WARMUP_START", 1205)
    monkeypatch.setattr(runner, "EVALUATION_START", 1235)
    marker = tmp_path / "marker.txt"
    marker.write_text("unchanged", encoding="utf-8")
    records = [{"round": number, "numbers": UNIVERSE[10000].tolist(), "bonus_number": 45} for number in range(1, 1237)]
    monkeypatch.setattr(
        runner.audit, "inputs", lambda *args: (output, records, {str(marker): runner.audit.digest(marker)})
    )
    # Exercise the real reader and provenance hash on the same local input.
    # A saved production report may be absent or refer to a different catalog.
    reference = tmp_path / "current_condition_counts.json"
    reference.write_text(json.dumps({"rows": [
        {"id": feature, "condition_name_ko": feature, "whole_universe_raw_excluded": count}
        for feature, count in (("a", 3000), ("b", 6000))
    ]}), encoding="utf-8")
    monkeypatch.setattr(runner.audit, "CURRENT_COUNTS", reference)
    original_read = runner.audit.read

    def catalog(prior, round_num):
        return {
            "round_num": round_num,
            "history_sha256": f"strictprior-{round_num - 1}",
            "counts": {"conditions": 2, "source_families": 2},
            "family_ledger": [{"source_family": feature, "condition_count": 1} for feature in ("a", "b")],
            "conditions": [clause(feature, round_num - 1) for feature in ("a", "b")],
        }

    def history(catalogue, prior, windows):
        number = catalogue["round_num"]
        return {
            "winner_masks": np.zeros((2, 200), dtype=bool),
            "opportunities": np.tile(np.asarray(windows), (2, 1)),
            "window_rounds": list(range(number - 200, number)),
            "windows": list(windows),
            "condition_ids": ["a", "b"],
            "train_until": number - 1,
            "round_num": number,
        }

    label_calls = []

    class Frames:
        def __init__(self, *_args):
            pass

        def prior(self, number):
            return [(row["round"], row["numbers"]) for row in records if row["round"] < number]

        def frame(self, number):
            return frame(number)

        def winner(self, number):
            frozen = original_read(output / "issued" / f"{number}.json")
            assert frozen["target_graded"] is False
            assert runner.audit.digest(output / "issued" / f"{number}.npz") == frozen["issued_sha256"]
            return frame(number, UNIVERSE[[10000]])

        def label(self, source_frame):
            number = source_frame["round"]
            assert (output / "issued" / f"{number}.json").exists()
            label_calls.append(number)
            source_frame["hits"] = np.isin(source_frame["candidates"], UNIVERSE[10000]).sum(axis=1).astype(np.uint8)
            source_frame["bonus_hits"] = np.any(source_frame["candidates"] == 45, axis=1)

    monkeypatch.setattr(runner.catalog_api, "build_catalog", catalog)
    monkeypatch.setattr(runner.catalog_api, "masks", fake_masks)
    monkeypatch.setattr(runner, "historical_masks", history)
    monkeypatch.setattr(runner.source, "Frames", Frames)
    monkeypatch.setattr(runner.audit, "prepare", lambda candidates, prior: frame(1237, candidates))
    monkeypatch.setattr(
        runner, "validate_frozen_policy", lambda *args, **kwargs: {"passed": True, "zero_opportunity_condition_ids": []}
    )
    result = runner.run(output)
    assert result["complete"] and label_calls == [1235, 1236]
    assert len(result["draws"]) == 28 and len(result["summary"]) == 14
    assert all(row["full_budget"] for row in result["summary"].values())
    assert all(row["winning_combinations_retained"] == 2 for row in result["summary"].values())
    ledger = original_read(output / "policy_issuance.json")
    assert len(ledger["draws"]) == 33
    assert result["policy_issuance_sha256"] == runner.audit.digest(output / "policy_issuance.json")
    current = runner.rolling.read_gzip(output / "policies/1237.json.gz")
    assert set(current["profiles"]) == set(runner.PROFILES)
    assert current["profiles"]["confirmed_95"]["source_train_until"] == 1206
    assert all(row["train_until"] == 1206 for row in current["profiles"]["confirmed_95"]["clauses"])
    with np.load(output / "issued/1235.npz") as issued:
        for indices in issued.values():
            assert len(indices) == len(np.unique(indices)) == 1000
    all_conditions = runner.rolling.read_gzip(output / "all_conditions_1237.json.gz")
    assert len(all_conditions) == 2 and set(all_conditions[0]["profiles"]) == set(runner.PROFILES)
    assert original_read(output / "current_selection.json")["target_outcome_used"] is False
    assert original_read(output / "plan.json")["candidate_removal_percentage_cap"] is None
    with pytest.raises(FileExistsError):
        runner.run(output)
