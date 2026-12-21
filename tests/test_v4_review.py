"""Reproduce interrupted score-mode saves, changing model availability and outer scheduling failures."""
import json
import pickle
import sys
from threading import Lock
from unittest.mock import Mock

import pytest


class InterruptedModel:
    def __reduce__(self):
        raise OSError("interrupted model")


def test_score_mode_publish_preserves_mapping_models_and_stamp(tmp_path, monkeypatch):
    from src.ml import filtered_pool_ensemble_predictor as mod

    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", False)
    cls = mod.FilteredPoolEnsemblePredictor
    model = cls(str(tmp_path))
    model.set_filtered_pool([[1, 2, 3, 4, 5, 6]])
    model.models = {"rf": "old", "nn": "old"}
    model.feature_columns = ["x"]
    model.is_trained = True
    model.trained_round = 111
    model.save_models()
    model.models = {"rf": "new", "nn": InterruptedModel()}
    model.set_filtered_pool([[7, 8, 9, 10, 11, 12]])
    with pytest.raises(OSError, match="interrupted model"):
        model.save_models()
    restored = cls(str(tmp_path))
    restored.load_models()
    assert restored.is_trained and restored.trained_round == 111
    assert restored.models == {"rf": "old", "nn": "old"}
    assert restored.filtered_pool == [(1, 2, 3, 4, 5, 6)]
    assert restored._similar_sample_pool.tolist() == [[1, 2, 3, 4, 5, 6]]
    model.models["nn"] = "new"
    model.save_models()
    restored.load_models()
    assert restored.models == {"rf": "new", "nn": "new"}
    assert restored.filtered_pool == model.filtered_pool
    assert restored._similar_sample_pool.tolist() == [[7, 8, 9, 10, 11, 12]]


@pytest.mark.parametrize("broken", [False, True])
def test_legacy_score_model_requires_complete_generation(tmp_path, monkeypatch, broken):
    from src.ml import filtered_pool_ensemble_predictor as mod

    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", False)
    cfg = {"is_trained": True, "trained_round": 111, "feature_columns": ["x"], "pool_size": 1}
    (tmp_path / "ensemble_config_filtered.json").write_text(json.dumps(cfg), encoding="utf8")
    combo = (1, 2, 3, 4, 5, 6)
    pool = {"combination_to_label": {combo: 0}, "label_to_combination": {0: combo}, "filtered_pool": [combo]}
    (tmp_path / "pool_mapping.pkl").write_bytes(pickle.dumps(pool))
    (tmp_path / "scalers_filtered.pkl").write_bytes(pickle.dumps({"features": "scaler"}))
    (tmp_path / "nn_filtered.pkl").write_bytes(pickle.dumps("legacy-nn"))
    (tmp_path / "rf_filtered.pkl").write_bytes(b"broken" if broken else pickle.dumps("legacy-rf"))
    model = mod.FilteredPoolEnsemblePredictor(str(tmp_path))
    model.load_models()
    assert model.is_trained == (not broken)
    assert model.trained_round == (None if broken else 111)
    if not broken:
        assert model.models["rf"] == "legacy-rf" and model.filtered_pool == [combo]
    assert set(model.models) == {"rf", "nn"}


@pytest.mark.parametrize("filtered", [False, True])
def test_enabling_optional_model_rebuilds_trainable_cache(tmp_path, monkeypatch, filtered):
    from src.ml import ensemble_predictor as ordinary
    from src.ml import filtered_pool_ensemble_predictor as score

    mod = score if filtered else ordinary
    cls = score.FilteredPoolEnsemblePredictor if filtered else ordinary.EnsemblePredictor
    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", False)
    before = cls(str(tmp_path))
    if filtered:
        before.feature_columns = ["x"]
        before.set_filtered_pool([[1, 2, 3, 4, 5, 6]])
    before.is_trained = True
    before.trained_round = 113
    before.save_models()
    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", True)
    if not hasattr(mod, "xgb"):
        monkeypatch.setattr(mod, "xgb", Mock(), raising=False)
    after = cls(str(tmp_path))
    after.load_models()
    assert not after.is_trained and after.trained_round is None
    assert "xgb" in after.models and callable(after.models["xgb"].fit)


def test_outer_submit_failure_never_marks_missing_draw_completed(tmp_path, monkeypatch):
    from src.backtesting import optimized_backtesting_framework as mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    engine = object.__new__(mod.OptimizedBacktestingFramework)
    engine.db_manager = Mock()
    engine.db_manager.get_numbers_with_bonus.return_value = [(i, list(range(1, 8))) for i in range(1, 13)]
    engine._shutdown_flag = None
    engine.config = {}
    engine.n_jobs = 1
    engine._stats_lock = Lock()
    engine.counter_manager = Mock()
    engine.model_cache = mod.ModelCache()
    engine.load_state = Mock(return_value=None)
    engine.save_state = Mock()
    engine._predict_for_round_optimized = Mock(side_effect=lambda n, *args: {"round": n, "predictions": {}})
    for name in ("_calculate_matches", "_calculate_performance_metrics", "_save_backtest_results",
                 "_save_to_database", "_print_backtest_summary"):
        setattr(engine, name, Mock(return_value={}))
    submit = mod.ThreadPoolExecutor.submit

    def fail_second(self, fn, n, *args):
        if n == 12:
            raise RuntimeError("outer submit failed")
        return submit(self, fn, n, *args)

    monkeypatch.setattr(mod.ThreadPoolExecutor, "submit", fail_second)
    with pytest.raises(RuntimeError, match="outer submit failed"):
        engine.run_backtest(11, 12, 10)
    assert all(call.args[0]["last_processed_round"] < 12 for call in engine.save_state.call_args_list)
    engine._save_to_database.assert_not_called()
    monkeypatch.setattr(mod.ThreadPoolExecutor, "submit", submit)
    result = engine.run_backtest(11, 12, 10)
    assert [item["round"] for item in result["predictions"]] == [11, 12]
    assert engine.save_state.call_args.args[0]["last_processed_round"] == 12
