"""Do not consume interrupted ensemble saves or mix unrelated Optuna studies."""
import sqlite3
from types import SimpleNamespace

import pytest


class InterruptedScaler:
    def __reduce__(self):
        raise OSError("interrupted write")


def test_same_round_retrain_does_not_mix_scalers_and_models(tmp_path, monkeypatch):
    from src.ml import ensemble_predictor as mod

    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", False)
    model = mod.EnsemblePredictor(str(tmp_path))
    model.models = {"rf": "old-rf", "nn": "old-nn"}
    model.scalers = {"features": SimpleNamespace(mean_=[1])}
    model.trained_round = 100
    model.is_trained = True
    model.save_models()
    model.models = {"rf": "new-rf", "nn": "new-nn"}
    model.scalers = {"features": InterruptedScaler()}
    with pytest.raises(OSError, match="interrupted write"):
        model.save_models()
    restored = mod.EnsemblePredictor(str(tmp_path))
    assert restored.trained_round == 100 and restored.is_trained
    assert restored.models == {"rf": "old-rf", "nn": "old-nn"}
    assert restored.scalers["features"].mean_ == [1]
    model.scalers = {"features": SimpleNamespace(mean_=[2])}
    model.save_models()
    latest = mod.EnsemblePredictor(str(tmp_path))
    assert latest.models == model.models and latest.scalers["features"].mean_ == [2]


def test_legacy_ensemble_can_still_load_before_first_snapshot(tmp_path, monkeypatch):
    import pickle
    from src.ml import ensemble_predictor as mod

    monkeypatch.setattr(mod, "XGBOOST_AVAILABLE", False)
    (tmp_path / "ensemble_config.json").write_text('{"trained_round": 111, "is_trained": true}', encoding="utf8")
    for key in ("rf", "nn", "scalers"):
        obj = {"features": SimpleNamespace(mean_=[0])} if key == "scalers" else "original"
        (tmp_path / f"{key}.pkl").write_bytes(pickle.dumps(obj))
    model = mod.EnsemblePredictor(str(tmp_path))
    assert model.is_trained and model.trained_round == 111 and model.models["rf"] == "original"


def test_dashboard_scores_only_the_last_pool_study(tmp_path, monkeypatch):
    from src.scripts import enhanced_dashboard_v2 as dash

    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")  # 가중치 최적화는 예전 점수 방식에서만 돈다
    monkeypatch.setattr(dash, "__file__", str(tmp_path / "src/scripts/enhanced_dashboard_v2.py"))
    (tmp_path / "data").mkdir()
    with sqlite3.connect(tmp_path / "data/pool_optimization.db") as conn:
        conn.executescript("""
            CREATE TABLE studies(study_id INTEGER, study_name TEXT);
            CREATE TABLE trials(trial_id INTEGER, study_id INTEGER, number INTEGER, state TEXT,
                                datetime_start TEXT, datetime_complete TEXT);
            CREATE TABLE trial_values(trial_id INTEGER, value REAL);
            INSERT INTO studies VALUES (1,'pool_optimization_v6'),(2,'pool_optimization_v6_validation_v2_new'),
                (3,'unrelated');
            INSERT INTO trials VALUES
                (1,1,0,'COMPLETE','2026-09-01','2026-09-02'),
                (2,1,1,'RUNNING','2026-10-31',NULL),
                (3,2,0,'COMPLETE','2026-10-01','2026-10-02'),
                (4,2,1,'FAIL','2026-10-03',NULL),
                (5,3,0,'COMPLETE','2026-10-04','2026-10-05');
            INSERT INTO trial_values VALUES (1,0.9),(3,0.5),(4,0.95),(5,0.99);
        """)
    with dash.app.test_client() as client:
        status = client.get("/api/optimizer-status")
        history = client.get("/api/optimizer-history")
    assert status.status_code == history.status_code == 200
    data = status.get_json()
    assert data["total_trials"] == 2 and data["total_runs"] == 1
    assert data["running"] is False and data["best_score"] == 0.5
    assert data["study_name"] == "pool_optimization_v6_validation_v2_new"
    assert [row["score"] for row in history.get_json()] == [0.5]
