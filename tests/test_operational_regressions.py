"""Production entry points, with no network or persistent project data."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_singleton_reset_only_touches_project_definitions(monkeypatch):
    import importlib.util
    import sys
    from types import ModuleType
    from conftest import _reset_order_sensitive_module_state

    def stale_module(name, filename):
        path = Path(__file__).resolve().parents[1] / filename
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        monkeypatch.delitem(sys.modules, name)
        return module

    external = ModuleType("external_alias.improved_auto_improvement_manager")
    external.__file__ = __file__
    sentinel = object()
    external.SingletonMeta = type("SingletonMeta", (type,), {"_instances": {"old": sentinel}})
    external.ThresholdManager = type("ThresholdManager", (), {"_initialized": True, "_instance": sentinel})
    external._manager_instance = sentinel
    monkeypatch.setitem(sys.modules, external.__name__, external)

    old_meta = stale_module("old_singleton", "src/utils/singleton.py").SingletonMeta
    old_threshold = stale_module("old_threshold", "src/core/threshold_manager.py").ThresholdManager
    external.old_engine = old_meta("OldEngine", (), {})
    external.old_threshold = old_threshold
    old_meta._instances[external.old_engine] = sentinel
    old_threshold._initialized = True
    old_threshold._instance = sentinel
    _reset_order_sensitive_module_state()

    assert not type(external.old_engine)._instances
    assert not external.old_threshold._initialized and external.old_threshold._instance is None
    assert external.SingletonMeta._instances == {"old": sentinel}
    assert external.ThresholdManager._initialized and external.ThresholdManager._instance is sentinel
    assert external._manager_instance is sentinel


def test_bulk_dependencies_cover_default_policy():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/bulk-predict.yml").read_text(encoding="utf-8")
    install = next(line for line in workflow.splitlines() if "pip install numpy" in line)
    assert "scikit-learn" in install and "threadpoolctl" in install
    assert (root / "configs/historical_filter_policy.yaml").is_file()
    from src.ml.causal_number_model import fit_number_models

    assert callable(fit_number_models)


@pytest.mark.skipif(os.name != "nt", reason="Windows provides no-replace rename")
def test_windows_publish_with_hardlinks_denied(tmp_path, monkeypatch):
    from src.backtesting.replay_baselines import write_baseline_artifact

    monkeypatch.setattr(os, "link", Mock(side_effect=PermissionError(13, "access denied", None, 5)))
    args = (tmp_path, 42, np.array([[1, 2, 3, 4, 5, 6]]), 1, 2, 9)
    first = write_baseline_artifact(*args)
    assert write_baseline_artifact(*args) == first
    path = tmp_path / first["relative_path"]
    path.write_bytes(b"preexisting")
    with pytest.raises(ValueError, match="inconsistent"):
        write_baseline_artifact(*args)
    assert path.read_bytes() == b"preexisting"


@pytest.mark.parametrize("intensive", [False, True])
def test_fetch_zero_exit_is_not_a_saved_draw(monkeypatch, intensive):
    from src.automation.auto_scheduler import AutoScheduler

    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler._pending_update_round = None
    scheduler._fetch_latest_round_from_web = Mock(return_value=1001)
    scheduler.db_manager = Mock()
    scheduler.db_manager.get_last_round.return_value = 1000
    scheduler.db_manager.get_numbers_by_round.return_value = None
    scheduler.callbacks = {"new_round_detected": Mock(), "refilter_required": Mock(), "optimization_complete": Mock()}
    scheduler._update_job_status = Mock()
    scheduler._trigger_update_chain = Mock(return_value=True)
    scheduler._run_prediction_for_new_round = Mock()
    monkeypatch.setattr("src.automation.auto_scheduler.subprocess.run", Mock(return_value=Mock(returncode=0)))
    poll = scheduler._check_new_round_intensive if intensive else scheduler._check_new_round
    assert poll() is False
    assert scheduler._pending_update_round is None
    scheduler.callbacks["new_round_detected"].assert_not_called()
    scheduler._trigger_update_chain.assert_not_called()
    assert scheduler._update_job_status.call_args.args[1] is False
    scheduler.db_manager.get_numbers_by_round.return_value = (1001, "1,2,3,4,5,6", "2020-01-01")
    scheduler.db_manager.get_last_round.side_effect = [1000, 1001, 1001]
    assert poll() is True
    scheduler._trigger_update_chain.assert_called_once_with(1001)
    assert scheduler._fetch_latest_round_from_web.call_count == 2


@pytest.mark.parametrize("failure", ["save", "empty", "draw_changed", "wrong_policy"])
def test_bulk_fails_closed(monkeypatch, tmp_path, failure):
    from src.scripts import bulk_predict_once

    db = Mock()
    db.get_last_round.side_effect = [1000, 1001 if failure == "draw_changed" else 1000]
    db.get_numbers_by_round.return_value = (1000, "1,2,3,4,5,6", "2099-01-03")
    tracker = Mock()
    tracker.get_issued_combos.return_value = []
    tracker.save_predictions.return_value = failure != "save"
    rows = [{"numbers": [1, 2, 3, 4, 5, n]} for n in range(6, 11)]
    predictor = SimpleNamespace(
        build_pool=Mock(),
        predict=Mock(return_value=[] if failure == "empty" else rows),
        _historical_policy={"train_until": 999 if failure == "wrong_policy" else 1000},
    )
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: db)
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", lambda _: predictor)
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", lambda: tracker)
    monkeypatch.setattr(bulk_predict_once, "ROOT", str(tmp_path))
    with pytest.raises(RuntimeError):
        bulk_predict_once.main()
    assert tracker.save_predictions.call_count == int(failure == "save")


def test_stale_batch_metadata_is_rejected_even_when_database_has_not_moved():
    from src.core.prediction_guard import verify_prediction_round

    db = SimpleNamespace(get_last_round=lambda: 92)
    row = {"characteristics": {"calibrated_selection": {"train_until": 92, "prediction_round": 94}}}
    with pytest.raises(RuntimeError):
        verify_prediction_round(db, 92, [row])


def test_adaptive_caps_stop_before_exceeding_cumulative_budget():
    from src.core.adaptive_probability_filter import _upper_tail_cap

    assert _upper_tail_cap({6: 0, 5: 0, 4: 0.7, 3: 0.4, 2: 98.9}, 1, 2) == 3
    assert _upper_tail_cap({6: 0, 5: 0, 4: 0, 3: 0, 2: 2}, 1, 0) == 2
    assert _upper_tail_cap({}, 1, 0) == 6


def test_count_failed_draw_only_once():
    from src.core.filter_validator import FilterValidator

    validator = FilterValidator.__new__(FilterValidator)
    validator.logger = Mock()
    rows = [
        {"passed_all_filters": True},
        {"passed_all_filters": False, "failed_filters": [{"name": "a"}, {"name": "b"}]},
    ]
    validator.suggest_optimized_criteria(rows, target_pass_rate=40)
    assert any("50.0%" in str(call) for call in validator.logger.info.call_args_list)


def test_pattern_analysis_uses_ordered_rows_at_or_before_cutoff():
    from src.core.pattern_manager import PatternManager

    manager = object.__new__(PatternManager)
    manager.winning_numbers = ["future"]
    manager.db_manager = Mock()
    manager.db_manager.get_all_numbers.return_value = [(9, "future", ""), (5, "second", ""), (2, "first", "")]
    manager._get_data_hash = Mock(return_value="prior")
    manager._last_data_hash = "prior"
    manager._get_cached_patterns = Mock(return_value={"cached": True})
    assert manager.analyze_patterns(5)
    manager._get_data_hash.assert_called_once_with(["first", "second"])


def test_tuned_weights_require_an_eligible_cutoff(tmp_path):
    import json
    from src.core.extremeness_threshold_selector import _load_curve_weights
    from src.core.pool_optimizer import _lift_lower_bound

    path = tmp_path / "weights.json"
    for cutoff, expected in [(None, "unweighted"), (101, "unweighted"), (100, "weighted")]:
        path.write_text(json.dumps({"best_params": {"alpha": 0.5}, "train_until": cutoff}), encoding="utf-8")
        assert _load_curve_weights(str(path), cutoff=100)[1] == expected
    assert 0 < _lift_lower_bound([1.5] * 3, 45, 150, 0.2) < 1.5
    assert _lift_lower_bound([1.0, 0.0, 1.0], 20, 150, 0.2) == 0


def test_match_denominator_excludes_first_non_comparable_draw():
    from src.core.occurrence_exclusion_policy import SETTINGS, learn_occurrence_exclusion

    rows = [(1, "1,2,3,4,5,6", ""), (2, "7,8,9,10,11,12", ""), (3, "1,3,5,13,14,15", "")]
    policy = learn_occurrence_exclusion(rows, {**SETTINGS, "occurrence-pattern-source": "legacy_extended"})
    match = [rule for rule in policy["rules"] if rule["feature"] in {"history_max_match", "legacy_match_max"}]
    assert {rule["feature"] for rule in match} == {"history_max_match", "legacy_match_max"}
    assert {rule["training_opportunities"] for rule in match} == {2}


class _FoldModel:
    def __init__(self, **kwargs):
        self.path = next(iter(kwargs.values()))
        self.is_trained = False

    def train(self, history, **kwargs):
        self.first = int(history[0].split(",")[0])
        self.is_trained = True

    def predict_next_numbers(self, history, **kwargs):
        return [{"numbers": [self.first, 3, 4, 5, 6, 7]}]


def test_parallel_fold_models_never_reuse_other_windows(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from src.backtesting import optimized_backtesting_framework as module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "LSTMPredictor", _FoldModel)
    monkeypatch.setattr(module, "EnsemblePredictor", _FoldModel)
    engine = object.__new__(module.OptimizedBacktestingFramework)
    engine._lstm_training_lock = threading.Lock()
    engine._ensemble_training_lock = threading.Lock()
    engine.model_cache = module.ModelCache()
    a = [[1, 3, 4, 5, 6, 7]] * 30 + [[2, 3, 4, 5, 6, 7]] * 30
    b = a[::-1]
    assert engine.model_cache.get_data_hash(a) != engine.model_cache.get_data_hash(b)

    def predict(history):
        key = engine.model_cache.get_data_hash(history)
        lstm = engine._get_lstm_predictions_cached(history, key)
        ensemble = engine._get_ensemble_predictions_cached(history, 60, key)
        return lstm[0][0], ensemble[0][0]

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(predict, [b, a, b, a])) == [(2, 2), (1, 1)] * 2
    assert not (tmp_path / "models").exists()
