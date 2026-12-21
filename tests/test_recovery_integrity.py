"""Recovered review cases for scheduler, model diagnostics and failure handling."""
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("method", ["_check_new_round", "_check_new_round_intensive"])
def test_equal_maximum_does_not_hide_missing_history(method, monkeypatch):
    from src.automation.auto_scheduler import AutoScheduler
    from src.core.db_manager import DatabaseManager
    from src.core.prediction_guard import check_sales_window

    db = object.__new__(DatabaseManager)
    db.lotto_db = Mock()
    db.lotto_db.get_last_round.return_value = 3
    db.lotto_db.get_all_numbers.return_value = [(1,), (3,)]
    db.lotto_db.get_numbers_by_round.return_value = (3, "1,2,3,4,5,6", "2099-01-01")
    scheduler = AutoScheduler(db)
    monkeypatch.setattr(scheduler, "_fetch_latest_round_from_web", lambda: 3)
    fetch = Mock(return_value=False)
    monkeypatch.setattr(scheduler, "_fetch_and_save_new_round", fetch)
    monkeypatch.setattr(scheduler, "_trigger_update_chain", Mock(return_value=True))
    monkeypatch.setattr(scheduler, "_run_prediction_for_new_round", Mock(return_value=True))
    assert not getattr(scheduler, method)()
    fetch.assert_called_once_with(3)
    scheduler._trigger_update_chain.assert_not_called()
    with pytest.raises(RuntimeError, match="누락"):
        check_sales_window(db, 3)

    def repair(round_num):
        db.lotto_db.get_all_numbers.return_value = [(1,), (2,), (3,)]
        return True

    fetch.side_effect = repair
    assert getattr(scheduler, method)()
    scheduler._trigger_update_chain.assert_called_once_with(3)
    check_sales_window(db, 3)


def test_odd_even_internal_error_is_not_a_completed_pattern(monkeypatch):
    from src.core import pattern_manager

    cls = pattern_manager.PatternManager
    manager = object.__new__(cls)
    manager.db_manager = Mock()
    manager.db_manager.get_all_numbers.return_value = [(1, "1,2,3,4,5,6", "2025-01-04")]
    manager._get_cached_patterns = Mock(return_value=None)
    manager._last_data_hash = None
    manager._set_cached_patterns = Mock()
    manager._log_pattern_analysis = Mock()
    manager.get_cache_stats = Mock(return_value={"total_entries": 0, "max_entries": 50})
    for attr in dir(cls):
        if attr.startswith("_analyze_") and attr != "_analyze_odd_even_patterns":
            setattr(manager, attr, Mock(return_value={"ok": 1}))
    failing = Mock(side_effect=ValueError("invalid odd/even input"))
    monkeypatch.setattr(pattern_manager, "sum", failing, raising=False)
    assert manager.analyze_patterns(1) is False
    failing.assert_called()
    manager._set_cached_patterns.assert_not_called()
    manager.db_manager.save_pattern_analysis.assert_not_called()
    monkeypatch.setattr(pattern_manager, "sum", sum)
    assert manager.analyze_patterns(1)
    assert manager.db_manager.save_pattern_analysis.call_args.args[1]["odd_even"]["odd"] == {3: 100.0}


def test_ml_candidate_validation_never_writes_fake_draw_one():
    from src.core.ml_filter_integration_manager import MLFilterIntegrationManager

    manager = object.__new__(MLFilterIntegrationManager)
    manager.performance_stats = {}
    manager.filter_validator = Mock()
    manager.filter_validator.validate_winning_numbers.return_value = {"passed_all_filters": True}
    manager._calculate_quality_score = Mock(return_value=1)
    numbers = [1, 2, 3, 4, 5, 6]
    result = manager._validate_and_rank_predictions([{"numbers": numbers, "weighted_confidence": 1}])
    assert result[0]["filter_passed"]
    manager.filter_validator.validate_winning_numbers.assert_called_once_with(1, numbers, persist=False)


def test_empty_candidates_reset_pass_rate():
    from src.core.ml_filter_integration_manager import MLFilterIntegrationManager

    manager = object.__new__(MLFilterIntegrationManager)
    manager.performance_stats = {"filter_pass_rate": 80.0}
    assert manager._validate_and_rank_predictions([]) == []
    assert manager.performance_stats["filter_pass_rate"] == 0.0


@pytest.mark.parametrize("stop", [False, True])
def test_aborted_fold_not_eligible_for_checkpoint(stop, monkeypatch):
    from src.backtesting import optimized_backtesting_framework as module

    engine = object.__new__(module.OptimizedBacktestingFramework)
    engine._shutdown_flag = {"stop": stop}
    engine.processed_rounds = set()
    engine.model_cache = module.ModelCache()
    engine.prediction_cache = {}
    monkeypatch.setattr(module.ThreadPoolExecutor, "submit", Mock(side_effect=RuntimeError("shutting down")))
    data = {i: [1, 2, 3, 4, 5, 6] for i in range(1, 62)}
    result = engine._predict_for_round_optimized(61, 1, 60, data, {})
    assert result.get("error") or result.get("incomplete_models")
    assert not engine.processed_rounds
    assert not engine.prediction_cache
