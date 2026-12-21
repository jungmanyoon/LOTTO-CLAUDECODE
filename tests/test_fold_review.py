"""Keep failed folds retryable and live validation read-only."""
from types import SimpleNamespace
from unittest.mock import Mock


def test_failed_model_is_not_a_reusable_completed_fold(tmp_path, monkeypatch):
    from src.backtesting.optimized_backtesting_framework import ModelCache, OptimizedBacktestingFramework

    monkeypatch.chdir(tmp_path)
    engine = object.__new__(OptimizedBacktestingFramework)
    engine._shutdown_flag = None
    engine.processed_rounds = set()
    engine.model_cache = ModelCache()
    engine.prediction_cache = {}
    engine._validate_predictions_with_filter = Mock()
    predictions = [[1, 2, 3, 4, 5, 6]]
    engine._get_lstm_predictions_cached = Mock(side_effect=[MemoryError("transient"), predictions])
    engine._get_ensemble_predictions_cached = Mock(return_value=predictions)
    engine._get_monte_carlo_predictions_optimized = Mock(return_value=predictions)
    engine._combine_predictions = Mock(return_value=predictions)
    data = {i: predictions[0] for i in range(1, 62)}
    first = engine._predict_for_round_optimized(61, 1, 60, data, {})
    assert first["predictions"]["lstm"] == []
    second = engine._predict_for_round_optimized(61, 1, 60, data, {})
    assert second["predictions"]["lstm"] == predictions
    assert engine._get_lstm_predictions_cached.call_count == 2


def test_legacy_filter_diagnostics_do_not_write_or_open_global_database(monkeypatch):
    from src.backtesting import optimized_backtesting_framework as module
    from src.core.filter_validator import FilterValidator

    manager = Mock()
    manager.evaluate_combination.return_value = {"passed": True, "total_score": 100}
    engine = object.__new__(module.OptimizedBacktestingFramework)
    engine._db_pool_cache = {}
    engine.db_manager = SimpleNamespace(combinations_db=Mock())
    engine.db_manager.combinations_db._create_connection.side_effect = RuntimeError("no pool")
    engine.filter_validator = FilterValidator(manager, engine.db_manager)
    save = Mock()
    engine.filter_validator._save_validation_result = save
    constructor = Mock(side_effect=AssertionError("global db"))
    monkeypatch.setattr(module, "DatabaseManager", constructor)
    result = {"predictions": {"test": [[1, 2, 3, 4, 5, 6]]}}
    engine._validate_predictions_with_filter(result, 100)
    assert result["filter_validation"]["test"]["passed"] == 1
    constructor.assert_not_called()
    save.assert_not_called()
    assert not engine.filter_validator.validation_results
