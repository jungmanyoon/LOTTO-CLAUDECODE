"""Boundary cases from independent reviewers."""
import ast
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import numpy as np


@pytest.mark.parametrize("causal,skip,expected", [(True, False, 0), (False, True, 0), (False, False, 1)])
def test_legacy_monitor_control_flow(causal, skip, expected):
    tree = ast.parse(Path("main.py").read_text(encoding="utf-8-sig"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    branch = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.If)
        and "args.monitoring" in ast.unparse(n.test)
        and n.col_offset == 8
        and "generate_comprehensive_report" in ast.unparse(n)
    )
    dash = Mock()
    report = dash.return_value.generate_comprehensive_report
    report.return_value = {}
    args = SimpleNamespace(monitoring=True, auto_improve=True, skip_backtest=skip, ml_only=False)
    scope = dict(args=args, _causal_pool_mode=causal, _fast_extreme=False, PerformanceDashboard=dash,
                 db_manager=Mock(), logging=logging)
    exec(compile(ast.Module(body=[branch], type_ignores=[]), "<monitoring>", "exec"), scope)
    assert report.call_count == expected
    if expected:
        report.assert_called_once_with(auto_improve=True)


def test_real_empty_refill(monkeypatch):
    from src.core.historical_pool_predictor import HistoricalPoolPredictor
    from src.core import automatic_thresholds as a

    p = object.__new__(HistoricalPoolPredictor)
    p._train_until = 19
    p._requested_train_until = None
    p.logger = logging.getLogger("test")
    p._historical_policy = {
        "candidate_selection": {"candidate_count": 10, "mode": "uniform"},
        "effective_configuration": {},
    }
    p.db = SimpleNamespace(get_all_numbers=lambda: [])
    p._pool_combos = np.array([[1, 2, 3, 4, 5, n] for n in range(6, 17)])
    p.policy_engine = SimpleNamespace(filter_pool=lambda *args: (np.array([], dtype=int), {}))
    monkeypatch.setattr(a, "sample_candidates", lambda *args: p._pool_combos[:2])
    monkeypatch.setattr(a, "rank_candidates", lambda values, *a, **kw: (values[:5], {}))
    assert len(p._predict_calibrated(5, 1, [[1, 2, 3, 4, 5, 6]])) == 5


def test_resume_restores_match_keys(tmp_path):
    from src.backtesting.optimized_backtesting_framework import OptimizedBacktestingFramework

    a = object.__new__(OptimizedBacktestingFramework)
    a.state_file = str(tmp_path / "state.json")
    a._state_save_lock = threading.Lock()
    expected = {"performance_metrics": {"lstm": {"match_counts": {0: 4, 1: 3}}}}
    a.save_state(expected)
    assert a.load_state() == expected


def test_bad_archive_rebuilds(tmp_path, monkeypatch):
    from src.core.historical_pool_predictor import HistoricalPoolPredictor
    from src.core.extremeness_scorer import ExtremenessScorer

    predictor = object.__new__(HistoricalPoolPredictor)
    predictor._loaded_pool_fingerprint = None
    predictor.logger = logging.getLogger("probe")
    predictor.cache_dir = str(tmp_path)
    predictor.policy_engine = Mock()
    predictor.policy_engine.ensure.return_value = {"train_until": 20}
    predictor._pool_fingerprint = lambda policy: "abc"
    (tmp_path / "historical_pool_20_abc.npz").write_bytes(b"PK\x03\x04damaged")
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", Mock(side_effect=RuntimeError("rebuilding")))
    with pytest.raises(RuntimeError, match="rebuilding"):
        predictor.build_pool()
