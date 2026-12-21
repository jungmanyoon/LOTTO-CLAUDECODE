"""Regressions reproduced against the independently reviewed 8b8a650c tree."""
import ast
import logging
import sqlite3
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_real_nested_backtest_state_preserves_match_counts(tmp_path):
    from src.backtesting.optimized_backtesting_framework import OptimizedBacktestingFramework

    engine = object.__new__(OptimizedBacktestingFramework)
    engine.state_file = str(tmp_path / "fold.json")
    engine._state_save_lock = threading.Lock()
    engine.counter_manager = Mock()
    rows = [{"round": 101, "matches": {"lstm": [{"match_count": 0}, {"match_count": 4}]}}]
    metrics = engine._calculate_performance_metrics(rows)
    engine.save_state({"performance_metrics": metrics})
    loaded = engine.load_state()["performance_metrics"]
    assert loaded["model_performance"]["lstm"]["match_counts"][0] == 1
    assert loaded["model_performance"]["lstm"]["match_counts"][4] == 1
    assert loaded == metrics
    assert loaded["match_distribution"] == {i: int(i in (0, 4)) for i in range(7)}


def test_pool_query_exception_is_also_read_only():
    from src.backtesting.optimized_backtesting_framework import OptimizedBacktestingFramework
    from src.core.filter_validator import FilterValidator

    engine = object.__new__(OptimizedBacktestingFramework)
    engine._round_has_db_pool = Mock(return_value=True)
    engine.db_manager = SimpleNamespace(combinations_db=Mock())
    engine.db_manager.combinations_db._create_connection.side_effect = sqlite3.OperationalError("locked")
    manager = Mock()
    manager.evaluate_combination.return_value = {"passed": True, "total_score": 100}
    engine.filter_validator = FilterValidator(manager, engine.db_manager)
    engine.filter_validator._save_validation_result = Mock()
    assert engine._check_prediction_in_filtered_pool([1, 2, 3, 4, 5, 6], 100)
    engine.filter_validator._save_validation_result.assert_not_called()
    assert engine.filter_validator.validation_results == []


@pytest.mark.parametrize("source", ["fetch", "deadline", "other"])
@pytest.mark.parametrize("resident,alive", [(False, True), (True, False), (True, True)])
def test_only_recoverable_resident_cycle_stays_alive(source, resident, alive):
    from src.core.prediction_guard import check_sales_window
    from src.data_collector import DataCollector

    def fail():
        if source == "fetch":
            collector = DataCollector()
            collector.fetch_lotto_data = Mock(return_value=False)
            collector.last_fetch_status = "failed"
            collector.fetch_lotto_data_or_raise()
        elif source == "deadline":
            check_sales_window(SimpleNamespace(get_numbers_by_round=lambda r: (r, "", "2025-01-04")), 101)
        else:
            raise RuntimeError("unrelated")

    tree = ast.parse(Path("main.py").read_text(encoding="utf-8-sig"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    outer = next(n for n in main.body if isinstance(n, ast.Try) and n.finalbody)
    outer.body = ast.parse("fail()").body
    outer.finalbody = []
    wrapper = ast.parse("def run(): pass")
    wrapper.body[0].body = [outer]
    scheduler = Mock(running=alive)
    scheduler.thread.is_alive.return_value = alive
    stop = {"stop": False}
    clock = Mock()
    clock.sleep.side_effect = lambda seconds: stop.update(stop=True)
    env = dict(
        fail=fail,
        logging=logging,
        traceback=traceback,
        _resident_mode=resident,
        auto_scheduler_global=scheduler,
        optimization_stop_flag=stop,
        time=clock,
    )
    exec(compile(ast.fix_missing_locations(wrapper), "<main exception handler>", "exec"), env)
    if resident and alive and source != "other":
        env["run"]()
        clock.sleep.assert_called_once()
    else:
        with pytest.raises(RuntimeError):
            env["run"]()
        clock.sleep.assert_not_called()


def test_pattern_partial_failure_cannot_publish_complete_analysis():
    from src.core.pattern_manager import PatternManager

    manager = object.__new__(PatternManager)
    manager.db_manager = Mock()
    manager.db_manager.get_all_numbers.return_value = [(19, "1,2,3,4,5,6", "2025-01-04")]
    manager._get_cached_patterns = Mock(return_value=None)
    manager._last_data_hash = None
    manager._set_cached_patterns = Mock()
    manager._log_pattern_analysis = Mock()
    manager.get_cache_stats = Mock(return_value={"total_entries": 0, "max_entries": 50})
    for attr in dir(PatternManager):
        if attr.startswith("_analyze_"):
            setattr(manager, attr, Mock(return_value={"ok": 1}))
    manager._analyze_sum_patterns.side_effect = RuntimeError("missing data")
    assert not manager.analyze_patterns(19)
    manager._analyze_sum_patterns.assert_called_once()
    manager._set_cached_patterns.assert_not_called()
    manager.db_manager.save_pattern_analysis.assert_not_called()
    manager._analyze_sum_patterns.side_effect = None
    assert manager.analyze_patterns(19)
    manager.db_manager.save_pattern_analysis.assert_called_once()


def test_one_failed_round_does_not_hide_or_block_later_results():
    from src.core.result_checker import ResultChecker

    checker = ResultChecker(Mock(), Mock())
    checker.prediction_tracker.get_unchecked_rounds.return_value = [19, 20]
    checker.check_all_predictions_for_round = Mock(
        side_effect=[{"status": "error", "round": 19}, {"status": "checked", "round": 20}]
    )
    assert checker.check_new_results()["status"] == "error"
    assert [call.args[0] for call in checker.check_all_predictions_for_round.call_args_list] == [19, 20]
