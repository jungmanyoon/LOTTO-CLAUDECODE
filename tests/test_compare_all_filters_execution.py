"""Run all three frozen issuance blocks with small deterministic dependencies."""

import copy
from pathlib import Path

import numpy as np
import pytest

from src.scripts import compare_all_filters as runner


def candidate_frame(number, count=1100):
    return {
        "round": number,
        "train_until": number - 1,
        "candidates": np.tile(np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8), (count, 1)),
        "values": {"feature": np.arange(count)},
        "orders": {mode: np.arange(count, dtype=np.int32) for mode in runner.MODES},
        "base_allowed": np.zeros(count, dtype=bool),
    }


def catalog_fixture():
    return {
        "conditions": [
            {"id": "first100", "family": "first", "source_families": ["first", "alias"], "value": 100},
            {"id": "first101", "family": "unused", "source_families": ["unused"], "value": 101},
        ],
        "family_ledger": [{"source_family": family} for family in ("first", "alias", "unused")],
        "counts": {"conditions": 2, "source_families": 3},
    }


def masks(frame, conditions):
    if isinstance(conditions, dict):
        conditions = conditions["conditions"]
    values = frame["values"]["feature"]
    return np.packbits(np.asarray([values < clause["value"] for clause in conditions]), axis=1, bitorder="little")


def choices():
    return {
        "risk_curve": {
            str(capacity): {"filter_index": 0 if capacity == 0 else 1, "any_mode": "uniform", "four_mode": "ml"}
            for capacity in range(61)
        },
        "primary": {
            role: {"filter_index": 1, "mode": "uniform"} for role in ("prize_any", "prize_four", "compression_balance")
        },
    }


def refinement():
    return {
        "chosen": {
            "improved_any": {"filter_index": 1, "mode": "uniform"},
            "improved_four": {"filter_index": 1, "mode": "ml"},
        }
    }


def policies_fixture():
    return [{"id": "empty", "clauses": []}, {"id": "first", "clauses": [0]}]


class OnlyFeatures:
    def frame(self, number):
        return candidate_frame(number)

    def label(self, frame):
        raise AssertionError("Outer issuance must not inspect outcome labels")

    def winner(self, number):
        raise AssertionError("Outer issuance must not inspect winning features")


@pytest.fixture
def source_fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "source_hashes", lambda: {"frozen.py": "original-source"})
    database = tmp_path / "data/lotto_numbers.db"
    database.parent.mkdir()
    database.write_bytes(b"original data")
    snapshot, source_run = tmp_path / "draws.json", tmp_path / "source"
    runner.write(
        snapshot,
        [{"round": number, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 45} for number in range(1, 1237)],
    )
    original = {"source_sha256": runner.source_hashes(), "snapshot_sha256": runner.digest(snapshot)}
    runner.write(source_run / "manifest.json", original)
    ledger = {"complete": True, "manifest_sha256": runner.digest(source_run / "manifest.json")}
    runner.write(source_run / "generation.json", ledger)
    runner.write(source_run / "outer_generation.json", ledger)
    comparator = {"complete": True, "totals": {}, "rows": {}}
    for name in ("old_baseline", "direct_any", "uniform_full"):
        comparator["totals"][name] = {"tickets": 90000, "any_prizes": 90}
        comparator["rows"][name] = [{"round": number} for number in range(1147, 1237)]
    runner.write(source_run / "evaluation.json", comparator)
    return source_run, snapshot, tmp_path / "result"


def test_arm_names_stay_stable_and_ablation_removes_shared_alias_only():
    arms, ablations = runner.build_arms(policies_fixture(), choices(), refinement(), catalog_fixture(), {})
    assert len(arms) == 61 * 3 + 6 + 3 * 12 + 3
    assert arms["ablate_first"]["clauses"] == arms["ablate_alias"]["clauses"] == []
    assert arms["ablate_unused"]["clauses"] == [0]
    assert ablations["ablate_unused"]["removed_clause_indices"] == []
    assert all(arms[name]["mode"] == arms["improved_any"]["mode"] for name in ablations)
    assert arms["same_prize_any_filtered_any_prize"]["mode"] == "filter_1_any_prize"
    assert arms["same_prize_any_filtered_any_prize"]["status"] == "unavailable"
    ready, _ = runner.build_arms(
        policies_fixture(), choices(), refinement(), catalog_fixture(), {"filter_1_any_prize": object()}
    )
    assert ready["same_prize_any_filtered_any_prize"]["status"] == "available"
    assert set(ready) == set(arms)


def test_issue_outer_filters_first_preserves_budget_shortfall_and_never_reads_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.catalog_api, "masks", masks)
    arms = {
        "full": {"clauses": [], "mode": "uniform", "status": "available"},
        "filtered": {"clauses": [0], "mode": "ml", "status": "available"},
        "short": {"clauses": [1], "mode": "uniform", "status": "available"},
        "missing": {"clauses": [0], "mode": "missing-model", "status": "unavailable"},
    }
    ledger = runner.issue_outer(OnlyFeatures(), [1207], catalog_fixture(), arms, {}, tmp_path)
    with np.load(tmp_path / "issued.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["full_1207"], np.arange(1000))
        np.testing.assert_array_equal(archive["filtered_1207"], np.arange(100, 1100))
        assert len(archive["short_1207"]) == 999
        assert not len(archive["missing_1207"])
    issuance = {row["arm"]: row for row in runner.read(tmp_path / "issuance.json")}
    assert not issuance["short"]["full_budget"]
    assert issuance["missing"]["status"] == "unavailable"
    assert all(row["labels_used"] is False for row in issuance.values())
    assert ledger["issued_sha256"] == runner.digest(tmp_path / "issued.npz")


def test_issue_rejects_corrupt_order_before_saving_ticket_archive(monkeypatch, tmp_path):
    class BadFeatures(OnlyFeatures):
        def frame(self, number):
            frame = super().frame(number)
            frame["orders"]["uniform"][0] = 1
            return frame

    with pytest.raises(RuntimeError, match="complete candidate permutation"):
        runner.issue_outer(
            BadFeatures(), [1207], catalog_fixture(), {"all": {"clauses": [], "mode": "uniform"}}, {}, tmp_path
        )
    assert not (tmp_path / "issued.npz").exists()


@pytest.mark.integration
def test_three_block_run_freezes_all_issuance_before_grading_and_checks_artifacts(monkeypatch, source_fixture):
    source_run, snapshot, output = source_fixture
    phase = {"issuing": False, "evaluating": False}
    events, prefixes, trained = [], [], []

    class FakeFrames(OnlyFeatures):
        def __init__(self, path, records):
            self.records = records

        def prior(self, number):
            return [(row["round"], row["numbers"]) for row in self.records if row["round"] < number]

        def label(self, frame):
            assert not phase["issuing"]
            count = len(frame["candidates"])
            frame["hits"] = np.where(np.arange(count) % 50 == 0, 4, np.where(np.arange(count) % 10 == 0, 3, 1))
            frame["bonus_hits"] = np.zeros(count, dtype=bool)

        def winner(self, number):
            assert not phase["issuing"]
            frame = candidate_frame(number, 1)
            frame["values"]["feature"][:] = 500
            return frame

    def make_catalog(prior, round_num):
        assert prior[-1][0] == round_num - 1
        prefixes.append(round_num - 1)
        return catalog_fixture()

    def probe(frames, rounds, catalog, directory):
        assert len(rounds) == 60 and rounds[-1] - rounds[0] == 59
        values = np.zeros((2, 60 * runner.PROBE // 64), dtype=np.uint64)
        winners = np.zeros(2, dtype=np.uint64)
        np.savez_compressed(directory / "training_probe.npz", candidate_masks=values, winner_bits=winners)
        return values, winners

    def search(*args, **kwargs):
        assert kwargs["draws"] == 60 and kwargs["beam_per_loss"] == 2
        assert kwargs["max_steps"] == 64 and kwargs["minimum_survivors"] == 69
        kwargs["progress"]({"step": 1, "expanded_nodes": 1, "beam_nodes": 2})
        return {"finalists": [{"clauses": []}, {"clauses": [0]}], "steps": 1}

    def fit(frames, rounds, catalog, policies, selected, directory):
        trained.append((rounds[0], rounds[-1]))
        runner.write(directory / "conditional_training.json", {"status": "mocked unavailable models"})
        return {}, [1]

    def refine(frames, rounds, catalog, policies, selected, models, indices, directory):
        assert rounds[0] == trained[-1][1] + 1 and len(rounds) == 30
        result = refinement()
        runner.write(directory / "conditional_selection.json", result)
        return result

    original_issue, original_evaluate = runner.issue_outer, runner.evaluate

    def issue(*args):
        events.append("issue")
        phase["issuing"] = True
        try:
            return original_issue(*args)
        finally:
            phase["issuing"] = False

    def evaluate(*args, **kwargs):
        events.append("evaluate")
        assert events == ["issue", "issue", "issue", "evaluate"]
        assert all((output / "blocks" / str(cutoff) / "issued.npz").exists() for cutoff in runner.CUTOFFS)
        phase["evaluating"] = True
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(runner, "Frames", FakeFrames)
    monkeypatch.setattr(runner.catalog_api, "build_catalog", make_catalog)
    monkeypatch.setattr(runner.catalog_api, "masks", masks)
    monkeypatch.setattr(runner, "build_probe", probe)
    monkeypatch.setattr(runner.search, "search", search)
    monkeypatch.setattr(runner, "choose_policies", lambda *args: choices())
    monkeypatch.setattr(runner, "fit_models", fit)
    monkeypatch.setattr(runner, "refine_models", refine)
    monkeypatch.setattr(runner, "issue_outer", issue)
    monkeypatch.setattr(runner, "evaluate", evaluate)
    result = runner.run(source_run, snapshot, output)
    assert result["complete"] and result["source_unchanged"] and not result["production_changed"]
    assert prefixes == [1056, 1086, 1116]
    assert trained == [(1057, 1116), (1087, 1146), (1117, 1176)]
    assert result["totals"]["improved_any"]["tickets"] == 90000
    assert result["totals"]["improved_any"]["fair_equal_budget_comparison"]
    missing = result["totals"]["same_prize_any_filtered_any_prize"]
    assert missing["tickets"] == 0 and missing["retention_evaluable_rounds"] == 0
    assert missing["partial_only"] and len(missing["unavailable_rounds"]) == 90
    assert result["totals"]["ablate_unused"] == result["totals"]["improved_any"]
    assert set(result["comparators"]) == {"old_baseline", "direct_any", "uniform_full"}
    for block in result["blocks"]:
        audit_path = output / "blocks" / str(block["cutoff"]) / "condition_outer_metrics.json"
        audit = runner.read(audit_path)
        assert block["condition_outer_metrics_sha256"] == runner.digest(audit_path)
        assert audit["complete"] and audit["denominators"]["draws"] == 30
        assert audit["conditions"][0]["raw_single_removed"] == 3000
        assert audit["conditions"][0]["additional_removed_on_selected"] == 0
        assert audit["conditions"][1]["additional_removed_on_selected"] == 30
    manifest = runner.read(output / "manifest.json")
    outer = runner.read(output / "outer_generation.json")
    block = outer["blocks"][0]
    directory = output / "blocks" / str(block["cutoff"])
    frozen = runner._verify_block(directory, block)
    assert frozen["inner_sha256"]["training_finalists.json"] == runner.digest(directory / "training_finalists.json")
    for path in (directory / "selected.json", directory / "catalog.json", directory / "outer_ranks/1147.npz"):
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(RuntimeError, match="changed"):
            runner._verify_block(directory, block)
        path.write_bytes(original)
    incomplete = copy.deepcopy(outer)
    incomplete["complete"] = False
    runner.write(output / "outer_generation.json", incomplete)
    with pytest.raises(RuntimeError, match="must be complete"):
        original_evaluate(output, FakeFrames(source_run, []), manifest)
    incomplete["complete"] = True
    incomplete["blocks"].pop()
    runner.write(output / "outer_generation.json", incomplete)
    with pytest.raises(RuntimeError, match="three-block"):
        original_evaluate(output, FakeFrames(source_run, []), manifest)
    runner.write(output / "outer_generation.json", outer)


@pytest.mark.parametrize("change", ["output", "nested", "incomplete", "generation", "snapshot", "source", "rounds"])
def test_run_rejects_invalid_provenance_before_search(monkeypatch, source_fixture, change):
    source_run, snapshot, output = source_fixture
    if change == "output":
        output.mkdir()
        (output / "prior.txt").write_text("existing", encoding="utf-8")
    elif change == "nested":
        output = source_run / "child"
    elif change in ("incomplete", "generation"):
        ledger = runner.read(source_run / "generation.json")
        ledger["complete" if change == "incomplete" else "manifest_sha256"] = False
        runner.write(source_run / "generation.json", ledger)
    elif change == "snapshot":
        snapshot.write_bytes(snapshot.read_bytes() + b" ")
    elif change == "source":
        monkeypatch.setattr(runner, "source_hashes", lambda: {"frozen.py": "changed"})
    else:
        rows = runner.read(snapshot)
        rows.pop(0)
        runner.write(snapshot, rows)
        original = runner.read(source_run / "manifest.json")
        original["snapshot_sha256"] = runner.digest(snapshot)
        runner.write(source_run / "manifest.json", original)
        for filename in ("generation.json", "outer_generation.json"):
            ledger = runner.read(source_run / filename)
            ledger["manifest_sha256"] = runner.digest(source_run / "manifest.json")
            runner.write(source_run / filename, ledger)
    with pytest.raises((ValueError, RuntimeError)):
        runner.run(source_run, snapshot, output)


@pytest.mark.parametrize("change", ["source", "input", "database"])
def test_verify_inputs_detects_changes(monkeypatch, source_fixture, change):
    source_run, snapshot, output = source_fixture
    manifest = {
        "source_sha256": runner.source_hashes(),
        "input_sha256": {str(snapshot): runner.digest(snapshot)},
        "database_before_sha256": runner.digest(runner.ROOT / "data/lotto_numbers.db"),
    }
    runner.verify_inputs(manifest)
    if change == "source":
        monkeypatch.setattr(runner, "source_hashes", lambda: {})
    else:
        path = snapshot if change == "input" else runner.ROOT / "data/lotto_numbers.db"
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        runner.verify_inputs(manifest)


def test_main_uses_declared_paths(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("sys.argv", ["compare_all_filters", "--source-run", "a", "--snapshot", "b", "--output", "c"])
    monkeypatch.setattr(runner, "run", lambda *args: calls.append(args))
    runner.main()
    assert calls == [(Path("a"), Path("b"), Path("c"))]


def test_all_condition_outer_audit_matches_independent_numpy_oracle(monkeypatch):
    from src.scripts.all_filter_condition_audit import ConditionAudit

    monkeypatch.setattr(runner.catalog_api, "masks", masks)
    catalog = {"conditions": [{"id": str(index), "value": index % 68} for index in range(600)]}
    audit = ConditionAudit(catalog)
    allowed = np.arange(67) % 3 != 0
    for number, winner_value in ((1001, 3), (1002, 10)):
        frame = candidate_frame(number, 67)
        frame["hits"] = object()
        winner = candidate_frame(number, 1)
        winner["values"]["feature"][:] = winner_value
        audit.update(frame, winner, allowed, bool(allowed[winner_value]))
    result = audit.result(expected_draws=2)
    assert result["denominators"]["sample_candidates"] == 134
    assert result["denominators"]["primary_sample_survivors"] == 2 * int(allowed.sum())
    assert result["denominators"]["primary_winners_retained"] == 1
    for condition, observed in zip(catalog["conditions"], result["conditions"]):
        expected = np.arange(67) < condition["value"]
        assert observed["raw_single_removed"] == 2 * int(expected.sum())
        assert observed["additional_removed_on_selected"] == 2 * int((expected & allowed).sum())
        assert observed["raw_winner_lost_rounds"] == [
            number for number, value in ((1001, 3), (1002, 10)) if value < condition["value"]
        ]
        assert observed["additional_winner_lost_rounds"] == ([1002] if 10 < condition["value"] else [])
    with pytest.raises(ValueError, match="complete declared"):
        audit.result()
    with pytest.raises(ValueError, match="nonduplicate"):
        audit.update(frame, winner, allowed, True)
    fresh = ConditionAudit(catalog)
    with pytest.raises(ValueError, match="boolean per candidate"):
        fresh.update(frame, winner, allowed.astype(int), True)
    with pytest.raises(ValueError, match="single outer draw"):
        fresh.update(frame, candidate_frame(999, 1), allowed, True)
    with pytest.raises(ValueError, match="must be a boolean"):
        fresh.update(frame, winner, allowed, 1)
