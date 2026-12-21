"""Blind replay freezes evidence and exposes only prior rounds to each predictor."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import src.backtesting.historical_blind_replay as replay


pytestmark = pytest.mark.unit


@pytest.fixture
def experiment(tmp_path):
    snapshot = tmp_path / "draws.json"
    rows = [
        {
            "round": number,
            "numbers": list(range(number, number + 6)),
            "bonus_number": 40,
            "draw_date": f"2026-01-{number:02d}",
        }
        for number in range(1, 7)
    ]
    snapshot.write_text(json.dumps(rows), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("minimum-training-rounds: 1\nvalidation-rounds: 1\n", encoding="utf-8")
    output = tmp_path / "run"
    calls = []
    pool = np.array([list(range(start, start + 6)) for start in range(1, 7)], dtype=np.int8)

    class Predictor:
        def __init__(self, history, **kwargs):
            root = Path(kwargs["weights_path"]).parent
            assert (root / "manifest.json").is_file()
            assert json.loads(Path(kwargs["weights_path"]).read_text(encoding="utf-8")) == {}
            assert Path(kwargs["policy_config_path"]).read_bytes() == config.read_bytes()
            assert kwargs["target_K"] == 8145060 and kwargs["spread"] == 0.5
            assert kwargs["scoring_method"] == "hybrid"
            cache = Path(kwargs["cache_dir"])
            cache.relative_to(root / "temporary")
            cache.mkdir(parents=True)
            (cache / "temporary-test-artifact").write_text("cleanup", encoding="utf-8")
            self.history = history
            self._pool_combos = pool
            calls.append({"history": history.get_all_numbers(), "kwargs": kwargs})

        def build_pool(self, train_until=None):
            assert self.history.get_last_round() == self.history.get_latest_round() == train_until
            assert max(row[0] for row in self.history.get_all_numbers()) < train_until + 1
            self._historical_policy = {
                "fingerprint": f"policy-through-{train_until}",
                "train_until": train_until,
                "rules": [{"feature": "sum", "side": "low", "threshold": 20}],
                "context": {"last_round": train_until},
                "configuration": {"fake": True},
                "combined": {"validation_loss": 0.0},
            }

        def predict(self, num_sets, seed, ml_predictions, ml_signal, prior_tickets):
            assert seed == 20260905
            assert ml_predictions is None and ml_signal is None and prior_tickets is None
            return [{"numbers": ticket.tolist(), "source": "test-predictor"} for ticket in pool[:num_sets]]

    def run(**overrides):
        options = {"rounds": 2, "baseline_repetitions": 8, "predictor_factory": Predictor}
        options.update(overrides)
        return replay.generate_blind_replay(snapshot, output, config, **options)

    return {
        "snapshot": snapshot,
        "config": config,
        "output": output,
        "rows": rows,
        "calls": calls,
        "pool": pool,
        "predictor": Predictor,
        "run": run,
    }


def test_generation_freezes_manifest_before_models_and_never_scores_holdouts(experiment):
    before = experiment["snapshot"].read_bytes()
    summary = experiment["run"]()
    records, draws = replay.load_completed_replay(experiment["output"])
    assert summary["complete"] and summary["target_rounds"] == [5, 6]
    assert [len(call["history"]) for call in experiment["calls"]] == [4, 5]
    assert [record["train_until"] for record in records] == [4, 5]
    assert all("winning_numbers" not in record and "matches" not in record for record in records)
    assert len(draws) == 6 and experiment["snapshot"].read_bytes() == before
    manifest = json.loads((experiment["output"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frozen_files"]["draws.snapshot.json"] == hashlib.sha256(before).hexdigest()
    assert manifest["weights"] == {} and manifest["operational_prior_tickets"] is None
    assert records[0]["policy"]["rules"][0]["threshold"] == 20
    assert records[0]["policy"]["configuration"] == {"fake": True}
    assert list((experiment["output"] / "temporary").iterdir()) == []


def test_each_monte_carlo_replicate_has_its_own_distinct_ticket_budget(experiment):
    experiment["run"]()
    records, _ = replay.load_completed_replay(experiment["output"])
    allowed = {tuple(ticket) for ticket in experiment["pool"].tolist()}
    for record in records:
        for arm in ("same_pool_uniform_replicates", "whole_space_uniform_replicates"):
            batches = record["baselines"][arm]
            assert len(batches) == 8  # 8 * 5 exceeds the six-row pool: sampling is not globally without replacement.
            for batch in batches:
                assert len(batch) == len({tuple(ticket) for ticket in batch}) == 5
                assert all(len(set(ticket)) == 6 and min(ticket) >= 1 and max(ticket) <= 45 for ticket in batch)
                if arm == "same_pool_uniform_replicates":
                    assert {tuple(ticket) for ticket in batch}.issubset(allowed)


def test_valid_resume_does_not_repredict_or_modify_fold_records(experiment):
    experiment["run"]()
    fold = experiment["output"] / "folds" / "5.json"
    previous = fold.read_bytes()
    experiment["run"]()
    assert len(experiment["calls"]) == 2
    assert fold.read_bytes() == previous


def test_corrupt_completed_fold_cannot_be_silently_resumed_or_graded(experiment):
    experiment["run"]()
    fold = experiment["output"] / "folds" / "5.json"
    record = json.loads(fold.read_text(encoding="utf-8"))
    record["predictions"][0] = [1, 1, 2, 3, 4, 5]
    fold.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid fold"):
        experiment["run"]()
    with pytest.raises(ValueError, match="checksum"):
        replay.load_completed_replay(experiment["output"])


def test_changed_config_or_code_cannot_resume_a_frozen_experiment(experiment, monkeypatch):
    experiment["run"]()
    previous = experiment["config"].read_bytes()
    experiment["config"].write_bytes(previous + b"# changed configuration snapshot\n")
    with pytest.raises(RuntimeError, match="manifest"):
        experiment["run"]()
    experiment["config"].write_bytes(previous)
    monkeypatch.setattr(replay, "_code_hashes", lambda: {"changed": "digest"})
    with pytest.raises(RuntimeError, match="manifest"):
        experiment["run"]()
    with pytest.raises(RuntimeError, match="code changed"):
        replay.load_completed_replay(experiment["output"])


def test_missing_fold_prevents_releasing_labels_to_grader(experiment):
    experiment["run"]()
    (experiment["output"] / "folds" / "6.json").unlink()
    with pytest.raises(RuntimeError, match="fold files"):
        replay.load_completed_replay(experiment["output"])


def test_heldout_label_change_cannot_change_predictions_or_baseline_randomness(experiment, tmp_path):
    experiment["run"]()
    original, _ = replay.load_completed_replay(experiment["output"])
    changed = deepcopy(experiment["rows"])
    changed[-1]["numbers"] = [20, 21, 22, 23, 24, 25]
    experiment["snapshot"].write_text(json.dumps(changed), encoding="utf-8")
    other = tmp_path / "second-run"
    replay.generate_blind_replay(
        experiment["snapshot"],
        other,
        experiment["config"],
        rounds=2,
        baseline_repetitions=8,
        predictor_factory=experiment["predictor"],
    )
    regenerated, _ = replay.load_completed_replay(other)
    for before, after in zip(original, regenerated):
        assert before["predictions"] == after["predictions"]
        assert before["baselines"] == after["baselines"]
        assert before["history_sha256"] == after["history_sha256"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_history": 5},
        {"start_round": 5, "end_round": 7},
        {"tickets": 1001},
        {"workers": 2},
        {"baseline_repetitions": 0},
    ],
)
def test_invalid_or_incomplete_experiment_requests_fail_before_prediction(experiment, kwargs):
    with pytest.raises(ValueError):
        experiment["run"](**kwargs)
    assert experiment["calls"] == []


def test_noncontiguous_draw_snapshot_is_rejected(experiment):
    rows = experiment["rows"][:2] + experiment["rows"][3:]
    experiment["snapshot"].write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        experiment["run"]()
    assert not experiment["output"].exists()


def test_prediction_failure_is_not_skipped_and_does_not_emit_completion(experiment):
    parent = experiment["predictor"]

    class FailingPredictor(parent):
        def predict(self, **kwargs):
            if self.history.get_last_round() == 5:
                raise RuntimeError("deliberate second-fold failure")
            return super().predict(**kwargs)

    with pytest.raises(RuntimeError, match="second-fold failure"):
        experiment["run"](predictor_factory=FailingPredictor)
    assert (experiment["output"] / "folds" / "5.json").is_file()
    assert not (experiment["output"] / "generation_summary.json").exists()
    assert list((experiment["output"] / "temporary").iterdir()) == []
    experiment["run"]()
    assert replay.load_completed_replay(experiment["output"])[0][-1]["round"] == 6


def test_thousand_ticket_replay_freezes_external_baselines_and_resumes(experiment):
    from itertools import combinations, islice
    from src.backtesting.blind_replay_evaluation import evaluate_frozen_records, write_evaluation_report

    parent = experiment["predictor"]
    large_pool = np.asarray(list(islice(combinations(range(1, 30), 6), 1200)), dtype=np.uint8)

    class LargePredictor(parent):
        def __init__(self, history, **kwargs):
            super().__init__(history, **kwargs)
            self._pool_combos = large_pool

        def predict(self, num_sets, seed, ml_predictions, ml_signal, prior_tickets):
            assert num_sets == 1000 and seed == 20260905
            assert ml_predictions is None and ml_signal is None and prior_tickets is None
            return [{"numbers": row.tolist(), "pool_filtering": {"shared": True}} for row in large_pool[:num_sets]]

    options = {"tickets": 1000, "baseline_repetitions": 3, "predictor_factory": LargePredictor}
    experiment["run"](**options)
    records, labels = replay.load_completed_replay(experiment["output"])
    assert all(record["schema_version"] == 2 and len(record["predictions"]) == 1000 for record in records)
    assert all("same_pool_uniform_replicates" not in record["baselines"] for record in records)
    assert all("pool_filtering" not in record["prediction_metadata"][0] for record in records)
    paths = [experiment["output"] / record["baseline_artifact"]["relative_path"] for record in records]
    before = [path.read_bytes() for path in paths]
    experiment["run"](**options)
    assert [path.read_bytes() for path in paths] == before
    assert len(experiment["calls"]) == 2
    with pytest.raises(ValueError, match="frozen replay directory"):
        evaluate_frozen_records(records, labels, simulations=2)
    result = evaluate_frozen_records(records, labels, simulations=2, baseline_root=experiment["output"])
    assert result["strategies"]["prediction"]["ticket_count"] == 2000
    report_root = experiment["output"] / "evaluation"
    write_evaluation_report(result, report_root)
    report = (report_root / "REPORT.md").read_text(encoding="utf-8")
    assert "1000게임" in report and "예측 5게임" not in report
    paths[-1].write_bytes(b"corrupt compressed references")
    with pytest.raises((ValueError, RuntimeError)):
        replay.load_completed_replay(experiment["output"])
    with pytest.raises((ValueError, RuntimeError)):
        experiment["run"](**options)


def _calibrated_predictor(experiment, mode="blend", mutate=None):
    """Use actual causal model metadata with a tiny injected candidate pool."""
    from src.ml.causal_number_model import fit_number_models

    parent = experiment["predictor"]
    experiment["config"].write_text(
        "strategy: occurrence_exclusion\nminimum-training-rounds: 1\n"
        "automatic-thresholds: false\ncandidate-selection: calibrated\n"
        f"calibrated-selection-mode: {mode}\nauto-candidate-count: 30000\n"
        "calibration-train-until: 4\noccurrence-cutoff-percent: 0.5\n"
        "occurrence-family-overrides: {legacy_odd_even: 1.0}\n",
        encoding="utf-8",
    )

    class CalibratedPredictor(parent):
        def build_pool(self, train_until=None):
            super().build_pool(train_until=train_until)
            self._historical_policy["candidate_selection"] = {
                "method": "calibrated",
                "mode": mode,
                "candidate_count": 30000,
            }

        def predict(self, **kwargs):
            predictions = super().predict(**kwargs)
            cutoff = self.history.get_last_round()
            models = None
            if mode != "uniform":
                fitted = fit_number_models(self.history.get_all_numbers(), train_until=cutoff, seed=kwargs["seed"])
                models = {key: value for key, value in fitted.items() if not key.endswith("_probabilities")}
            selection = {
                "selection_mode": mode,
                "train_until": cutoff,
                "prediction_round": cutoff + 1,
                "candidate_count": len(self._pool_combos),
                "reservoir_count": 30000,
                "tickets": kwargs["num_sets"],
                "seed": kwargs["seed"],
                "models": models,
            }
            for prediction in predictions:
                prediction["source"] = f"HistoricalFilter-Calibrated-{mode}"
                prediction["characteristics"] = {"calibrated_selection": selection}
            if mutate:
                mutate(predictions)
            return predictions

    return CalibratedPredictor


@pytest.mark.parametrize("mode", ["uniform", "bayesian", "ml", "blend"])
def test_calibrated_replay_preserves_internal_models_separately_from_external_weights(experiment, mode):
    predictor = _calibrated_predictor(experiment, mode=mode)
    experiment["run"](predictor_factory=predictor)
    records, _ = replay.load_completed_replay(experiment["output"])
    manifest = json.loads((experiment["output"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["ml_signal"] is None and manifest["weights"] == {}
    assert manifest["neutral_weights_scope"] == "legacy_external_weights_only"
    assert manifest["selection_configuration"] == {
        "candidate_selection": "calibrated",
        "calibrated_selection_mode": mode,
        "automatic_thresholds": False,
        "calibration_train_until": 4,
        "occurrence_cutoff_percent": 0.5,
        "occurrence_family_overrides": {"legacy_odd_even": 1.0},
        "auto_candidate_count": 30000,
        "threshold_selection": "frozen_config_for_all_folds",
    }
    for record in records:
        selection = record["internal_candidate_selection"]
        assert selection["selection_mode"] == mode
        assert selection["train_until"] == record["round"] - 1
        assert selection["reservoir_count"] == 30000
        assert record["external_model_inputs"] == {
            "ml_predictions": None,
            "ml_signal": None,
            "weights": {},
            "neutral_weights_scope": "legacy_external_weights_only",
        }
        for prediction in record["prediction_metadata"]:
            assert prediction["source"] == f"HistoricalFilter-Calibrated-{mode}"
            assert prediction["characteristics"]["calibrated_selection"] == selection
        if mode == "uniform":
            assert selection["models"] is None
        else:
            assert selection["models"]["history_count"] == record["history_count"]
            assert selection["models"]["diagnostics"]["bayesian"]["status"] == "fitted"
            assert selection["models"]["diagnostics"]["ml"]["status"] == "uniform_insufficient_history"


def test_new_optimizer_and_causal_model_code_are_in_frozen_manifest(experiment):
    experiment["run"]()
    manifest = json.loads((experiment["output"] / "manifest.json").read_text(encoding="utf-8"))
    for name in ("src/core/automatic_thresholds.py", "src/ml/causal_number_model.py", "src/ml/__init__.py"):
        assert manifest["code_sha256"][name] == hashlib.sha256((replay.PROJECT_ROOT / name).read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "failure", ["future_cutoff", "future_ml_label", "wrong_history", "missing_models", "missing_one"]
)
def test_internal_model_leakage_or_missing_provenance_stops_serialization(experiment, failure):
    def mutate(predictions):
        selection = predictions[0]["characteristics"]["calibrated_selection"]
        if failure == "future_cutoff":
            selection["models"]["train_until"] += 1
        elif failure == "future_ml_label":
            selection["models"]["diagnostics"]["ml"]["train_last_round"] = selection["prediction_round"]
        elif failure == "wrong_history":
            selection["models"]["history_sha256"] = "not-the-fold-history"
        elif failure == "missing_models":
            selection["models"] = None
        else:
            del predictions[-1]["characteristics"]["calibrated_selection"]

    predictor = _calibrated_predictor(experiment, mutate=mutate)
    with pytest.raises(ValueError, match="model|ML training|metadata"):
        experiment["run"](predictor_factory=predictor)
    assert not (experiment["output"] / "generation_summary.json").exists()
    assert not (experiment["output"] / "folds" / "5.json").exists()


@pytest.mark.parametrize(
    "before,after,error",
    [
        ("automatic-thresholds: false", "automatic-thresholds: true", "automatic-thresholds"),
        ("calibration-train-until: 4", "calibration-train-until: 5", "Calibration cutoff"),
        ("calibrated-selection-mode: blend", "calibrated-selection-mode: unknown", "selection-mode"),
        ("auto-candidate-count: 30000", "auto-candidate-count: 4", "candidate count"),
    ],
)
def test_calibrated_replay_requires_fixed_prior_only_selection_config(experiment, before, after, error):
    predictor = _calibrated_predictor(experiment)
    path = experiment["config"]
    path.write_text(path.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        experiment["run"](predictor_factory=predictor)
    assert not experiment["calls"]
    assert not experiment["output"].exists()


def test_internal_metadata_tampering_rejected_even_after_recomputing_record_checksum(experiment):
    predictor = _calibrated_predictor(experiment)
    experiment["run"](predictor_factory=predictor)
    path = experiment["output"] / "folds" / "5.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["internal_candidate_selection"]["models"]["history_count"] += 1
    record["record_sha256"] = replay._digest(
        replay._json_bytes({key: value for key, value in record.items() if key != "record_sha256"})
    )
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="summary differs"):
        replay.load_completed_replay(experiment["output"])
