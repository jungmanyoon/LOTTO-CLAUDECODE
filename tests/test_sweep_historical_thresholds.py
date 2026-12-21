"""Isolated orchestration, immutable artifacts, and literal exact-count oracles."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml


pytestmark = pytest.mark.unit


@pytest.fixture
def isolated_sweep(tmp_path, monkeypatch):
    from src.scripts import sweep_historical_thresholds as cli

    project = tmp_path / "project"
    (project / "data").mkdir(parents=True)
    (project / "data/lotto_numbers.db").write_bytes(b"isolated file fingerprint only; no live database")
    reference, output = tmp_path / "reference", tmp_path / "output"
    (reference / "replay").mkdir(parents=True)
    (reference / "calibration").mkdir()
    records = [{"round": number, "numbers": [1, 2, 3, 4, 5, 6], "bonus_number": 7, "draw_date": "2020-01-01"}
               for number in range(1206, 1237)]
    (reference / "replay/draws.snapshot.json").write_text(json.dumps(records), encoding="utf-8")
    (reference / "calibration/optimization.json").write_text(json.dumps({"train_until": 1206}), encoding="utf-8")
    config = {"calibration-train-until": 1206, "auto-seed": 20260905, "auto-tickets": 2,
              "auto-candidate-count": 6}
    (reference / "calibration/selected.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    policies = [{"id": "common_0", "style": "common", "mode": "uniform", "cutoff_percent": 0.0,
                 "family_overrides": {}, "threshold_ticks": [0]}]
    source = {"test_source.py": "frozen-source"}
    generated, graded = [], []

    def generate(rows, number, actual_policies, actual_config):
        assert all(row[0] < number for row in rows)
        assert rows[-1][0] == number - 1
        assert actual_policies == policies and actual_config == config
        assert not graded
        generated.append(number)
        return {"threshold_ticks": np.asarray([[0]], dtype=np.uint16),
                "reservoir_survivors": np.asarray([6], dtype=np.int32),
                "test_payload": np.asarray([number], dtype=np.int16)}, {
                    "round": number, "train_until": number - 1, "test_metadata": "unchanged"}

    def grade(arrays, metadata, winning):
        assert generated == list(range(1207, 1237))
        assert len(list((output / "folds").glob("*.json"))) == 30
        assert len(list((output / "folds").glob("*.npz"))) == 30
        assert (output / "generation_summary.json").is_file()
        assert winning["round"] == metadata["round"] == int(arrays["test_payload"][0])
        graded.append(winning["round"])
        return [{"tickets": 2, "any_prizes": 1, "four_plus_prizes": 0, "fifth_prizes": 1,
                 "rank_counts": {str(i): int(i == 5) for i in range(1, 6)}, "full_budget": True}]

    monkeypatch.setattr(cli, "ROOT", project)
    monkeypatch.setattr(cli, "source_checksums", lambda: source.copy())
    monkeypatch.setattr(cli, "build_policies", lambda *_: policies)
    monkeypatch.setattr(cli, "generate_frame", generate)
    monkeypatch.setattr(cli, "grade_frame", grade)
    monkeypatch.setattr(cli, "family_activation_ticks", lambda *_: (("a",), np.asarray([[501]], dtype=np.uint16)))
    return SimpleNamespace(cli=cli, reference=reference, output=output, source=source, generated=generated,
                           graded=graded, generate=generate, config=config, policies=policies, project=project)


def test_all_thirty_frames_are_serialized_before_any_grade_call(isolated_sweep):
    ctx = isolated_sweep
    result = ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    assert ctx.graded == list(range(1207, 1237))
    assert result["summary"][0]["tickets"] == 60
    assert result["summary"][0]["any_prizes"] == 30
    assert result["operational_configuration_changed"] is False
    summary = json.loads((ctx.output / "generation_summary.json").read_text(encoding="utf-8"))
    assert summary["database_before_sha256"] == summary["database_after_sha256"]
    metadata = json.loads((ctx.output / "folds/1207.json").read_text(encoding="utf-8"))
    saved = metadata.pop("metadata_sha256")
    assert saved == ctx.cli.checksum(metadata)
    assert metadata["array_sha256"] == ctx.cli.file_checksum(ctx.output / "folds/1207.npz")


def test_generation_failure_never_enters_grading(isolated_sweep, monkeypatch):
    ctx = isolated_sweep

    def fail_middle(rows, number, policies, config):
        if number == 1209:
            raise RuntimeError("injected generation failure")
        return ctx.generate(rows, number, policies, config)

    monkeypatch.setattr(ctx.cli, "generate_frame", fail_middle)
    with pytest.raises(RuntimeError, match="injected generation"):
        ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    assert ctx.generated == [1207, 1208]
    assert not ctx.graded
    assert not (ctx.output / "generation_summary.json").exists()
    assert not (ctx.output / "evaluation.json").exists()


@pytest.mark.parametrize("change", ["source", "frozen_input"])
def test_generation_hash_guard_rejects_changed_sources_or_inputs(isolated_sweep, monkeypatch, change):
    ctx = isolated_sweep

    def mutate(rows, number, policies, config):
        frame = ctx.generate(rows, number, policies, config)
        if change == "source":
            ctx.source["test_source.py"] = "changed-source"
        else:
            (ctx.output / "config.snapshot.yaml").write_text("changed: true\n", encoding="utf-8")
        return frame

    monkeypatch.setattr(ctx.cli, "generate_frame", mutate)
    with pytest.raises(RuntimeError, match="changed"):
        ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    assert not ctx.graded
    assert not (ctx.output / "evaluation.json").exists()


@pytest.mark.parametrize("change", ["metadata", "array_and_forged_metadata", "source_before_grade"])
def test_pregrading_integrity_rejects_rewritten_artifacts(isolated_sweep, monkeypatch, change):
    ctx = isolated_sweep
    original_write = ctx.cli._write_json

    def write_then_tamper(path, value):
        original_write(path, value)
        if Path(path).name != "generation_summary.json":
            return
        if change == "source_before_grade":
            ctx.source["test_source.py"] = "changed-after-generation"
            return
        metadata_path = ctx.output / "folds/1207.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["test_metadata"] = "tampered"
        if change == "array_and_forged_metadata":
            array_path = ctx.output / "folds/1207.npz"
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays["reservoir_survivors"][0] = 99
            np.savez_compressed(array_path, **arrays)
            metadata["array_sha256"] = ctx.cli.file_checksum(array_path)
            metadata.pop("metadata_sha256")
            metadata["metadata_sha256"] = ctx.cli.checksum(metadata)
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    monkeypatch.setattr(ctx.cli, "_write_json", write_then_tamper)
    with pytest.raises(RuntimeError, match="changed|integrity|checksum|manifest|artifact|metadata"):
        ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    assert not ctx.graded
    assert not (ctx.output / "evaluation.json").exists()


def test_existing_sweep_cannot_be_overwritten_or_resumed_as_new(isolated_sweep, monkeypatch):
    ctx = isolated_sweep
    ctx.output.mkdir()
    (ctx.output / "manifest.json").write_text("{}", encoding="utf-8")
    generate = Mock(side_effect=AssertionError("Cannot generate into an existing run"))
    monkeypatch.setattr(ctx.cli, "generate_frame", generate)
    with pytest.raises(FileExistsError):
        ctx.cli.run(ctx.reference, ctx.output)
    generate.assert_not_called()


def test_incomplete_budget_is_reported_as_partial_without_comparable_prize_rate(isolated_sweep, monkeypatch):
    ctx = isolated_sweep
    original_grade = ctx.cli.grade_frame

    def partial_grade(arrays, metadata, winning):
        complete = original_grade(arrays, metadata, winning)[0]
        if winning["round"] != 1207:
            return [complete]
        stats = {key: complete[key] for key in ("any_prizes", "four_plus_prizes", "fifth_prizes", "rank_counts")}
        return [{**complete, **dict.fromkeys(stats), "tickets": 1, "full_budget": False, "partial_stats": stats}]

    monkeypatch.setattr(ctx.cli, "grade_frame", partial_grade)
    result = ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    summary = result["summary"][0]
    assert summary["tickets"] == 59 and summary["any_prizes"] == 30
    assert summary["insufficient_rounds"] == [1207]
    assert summary["full_budget_rounds"] == 29 and summary["partial_only"]
    assert summary["any_prize_percent"] is None and summary["four_plus_percent"] is None
    assert result["rounds"][0]["policies"][0]["any_prizes"] is None


def test_changed_draw_database_fingerprint_stops_before_grading(isolated_sweep, monkeypatch):
    ctx = isolated_sweep

    def mutate(rows, number, policies, config):
        frame = ctx.generate(rows, number, policies, config)
        if number == 1236:
            (ctx.project / "data/lotto_numbers.db").write_bytes(b"changed isolated fake database")
        return frame

    monkeypatch.setattr(ctx.cli, "generate_frame", mutate)
    with pytest.raises(RuntimeError, match="database changed"):
        ctx.cli.run(ctx.reference, ctx.output, include_full_space=False)
    assert not ctx.graded
    assert not (ctx.output / "generation_summary.json").exists()


def test_shared_exact_counts_match_actual_literal_filter_for_common_and_family_policies(tmp_path, monkeypatch):
    from src.scripts import sweep_historical_thresholds as cli
    from src.core import automatic_thresholds as auto
    from src.core.extremeness_scorer import ExtremenessScorer
    from src.core.occurrence_exclusion_policy import learn_occurrence_exclusion, filter_occurrence_pool

    history_tickets = auto.sample_candidates(44, 1, 85)
    rows = [(i + 1, row.astype(int).tolist(), None) for i, row in enumerate(history_tickets)]
    universe = auto.sample_candidates(72, 86, 350)
    settings = auto.validate_settings({"auto-step-percent": 0.1, "auto-max-percent": 50.0,
                                       "occurrence-pattern-source": "legacy_extended"})
    families, _ = auto.family_activation_ticks(universe[:1], rows, settings)
    vectors = [np.asarray([(i % 7) * 5 for i in range(len(families))], dtype=np.uint16),
               np.asarray([0 if i % 2 else 500 for i in range(len(families))], dtype=np.uint16)]
    policies = [{"id": f"family_{i}", "style": "per_family", "threshold_ticks": vector.tolist()}
                for i, vector in enumerate(vectors)]
    all_combinations = Mock(return_value=universe)
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", staticmethod(all_combinations))
    result = cli.exact_pool_counts(rows, settings, policies, tmp_path)
    all_combinations.assert_called_once_with()
    assert len(result["common"]) == 501 and result["total_combinations"] == len(universe)
    assert result["target_round"] == 86 and result["train_until"] == 85
    retained = [row["retained"] for row in result["common"]]
    assert all(a >= b for a, b in zip(retained, retained[1:]))
    for tick in (0, 1, 5, 10, 50, 500):
        config = {**settings, "occurrence-cutoff-percent": tick / 10, "occurrence-family-overrides": {}}
        policy = learn_occurrence_exclusion(rows, config)
        policy.update(fingerprint="independent-literal-oracle", train_until=85)
        expected, _ = filter_occurrence_pool(universe, policy)
        assert result["common"][tick] == {"cutoff_percent": tick / 10, "retained": len(expected)}
    for i, vector in enumerate(vectors):
        config = {**settings, "occurrence-family-overrides": {name: int(tick) / 10
                                                              for name, tick in zip(families, vector)}}
        policy = learn_occurrence_exclusion(rows, config)
        policy.update(fingerprint="independent-family-oracle", train_until=85)
        expected, _ = filter_occurrence_pool(universe, policy)
        assert result["per_family"][f"family_{i}"] == len(expected)
