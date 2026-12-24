"""Reproductions for the independent operational and isolation reviews."""
import ast
import json
import logging
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


@pytest.fixture
def issued(tmp_path):
    from src.core.prediction_tracker import PredictionTracker
    from src.core.result_checker import ResultChecker

    tracker = PredictionTracker(tmp_path / "predictions.db")
    tracker._save_json_backup = Mock()
    tickets = [{"numbers": [1, 2, 3, 4, 5, n]} for n in (7, 8)]
    assert tracker.save_predictions(20, tickets)
    with sqlite3.connect(tracker.db_path) as conn:
        conn.execute("UPDATE predictions SET prediction_date='2024-12-31T19:00:00+09:00'")
    db = Mock()
    db.get_numbers_by_round.return_value = (20, "1,2,3,4,5,6", "2025-01-04")
    db.get_numbers_with_bonus.return_value = [(20, (1, 2, 3, 4, 5, 6, 7))]
    return tracker, ResultChecker(db, tracker), tickets


@pytest.mark.parametrize(
    "operation", ["INSERT ON prediction_results WHEN NEW.prediction_id=2", "UPDATE ON weekly_performance"]
)
def test_failed_grading_rolls_back_and_retries(issued, operation):
    tracker, checker, _ = issued
    with sqlite3.connect(tracker.db_path) as conn:
        conn.execute(f"CREATE TRIGGER fail BEFORE {operation} BEGIN SELECT RAISE(ABORT, 'blocked'); END")
    assert checker.check_new_results()["status"] == "error"
    assert tracker.get_unchecked_rounds() == [20]
    with sqlite3.connect(tracker.db_path) as conn:
        assert conn.execute("SELECT count(*) FROM prediction_results").fetchone()[0] == 0
        conn.execute("DROP TRIGGER fail")
    assert checker.check_new_results()["status"] == "checked"
    assert checker.check_all_predictions_for_round(20)["status"] == "checked"
    with sqlite3.connect(tracker.db_path) as conn:
        assert conn.execute("SELECT rank FROM prediction_results ORDER BY prediction_id").fetchall() == [(2,), (3,)]
    assert tracker.get_unchecked_rounds() == []


def test_a_slower_check_without_prizes_does_not_erase_the_official_amounts(issued):
    """두 실행이 같은 회차를 대조할 때, 금액 없이 계산한 쪽이 나중에 저장해도 공식 금액이 남는다."""
    tracker, checker, _ = issued
    published = {"second_prize": 53000000, "third_prize": 1300000}
    commit = checker._commit_results

    def overtaken(*args):
        checker._commit_results = commit
        checker.db_manager.lotto_db.get_statistics.return_value = published
        assert checker.check_all_predictions_for_round(20)["status"] == "checked"
        return commit(*args)

    checker.db_manager.lotto_db.get_statistics.return_value = None
    checker._commit_results = overtaken
    assert checker.check_all_predictions_for_round(20)["status"] == "checked"
    with sqlite3.connect(tracker.db_path) as conn:
        assert conn.execute("SELECT prize_amount FROM prediction_results ORDER BY prediction_id").fetchall() == [
            (53000000,), (1300000,)]
        assert conn.execute("SELECT total_prize FROM weekly_performance").fetchall() == [(54300000,)]


def test_wait_for_missing_bonus_then_grade(issued):
    tracker, checker, _ = issued
    checker.db_manager.get_numbers_with_bonus.return_value = []
    assert checker.check_new_results()["status"] == "waiting"
    assert tracker.get_unchecked_rounds() == [20]
    checker.db_manager.get_numbers_with_bonus.return_value = [(20, (1, 2, 3, 4, 5, 6, 7))]
    assert checker.check_new_results()["rank_distribution"][2] == 1


def test_grading_updates_original_year(issued):
    tracker, checker, _ = issued
    previous = tracker.db_path.parent / "2024" / "week_20.json"
    previous.parent.mkdir()
    previous.write_text('{"round":20,"result":{"checked":false}}', encoding="utf8")
    assert checker.check_new_results()["status"] == "checked"
    assert json.loads(previous.read_text(encoding="utf8"))["result"]["checked"]


def test_issuance_requires_new_batch_but_import_is_idempotent(issued):
    tracker, _, tickets = issued
    assert tracker.save_predictions(20, tickets)
    assert tracker.save_predictions(20, tickets, require_new=True) is False
    other = {"numbers": [10, 11, 12, 13, 14, 15]}
    assert tracker.save_predictions(20, [tickets[0], other], require_new=True) is False
    assert len(tracker.get_issued_combos(20)) == 2


def test_unreadable_prior_tickets_are_not_an_empty_list(issued):
    tracker, _, _ = issued
    with patch("sqlite3.connect", side_effect=sqlite3.OperationalError("database is locked")):
        with pytest.raises(sqlite3.OperationalError):
            tracker.get_issued_combos(20)


def test_stale_draw_must_not_issue_after_close():
    from src.core.prediction_guard import verify_prediction_round

    db = SimpleNamespace(get_last_round=lambda: 19, get_numbers_by_round=lambda r: (19, "1,2,3,4,5,6", "2024-12-28"))
    with pytest.raises(RuntimeError, match="마감"):
        verify_prediction_round(db, 19, [{"numbers": [1, 2, 3, 4, 5, 6]}])


def test_separate_lottery_databases_do_not_share_class_cache(tmp_path):
    from src.core.specialized_databases import LottoNumbersDB

    first, second = [LottoNumbersDB(str(tmp_path / name)) for name in ("first.db", "second.db")]
    assert first.insert_numbers_with_bonus(1, [1, 2, 3, 4, 5, 6], 7, "2024-12-28")
    assert second.insert_numbers_with_bonus(2, [2, 3, 4, 5, 6, 7], 8, "2025-01-04")
    assert first.get_numbers_with_bonus() == [(1, (1, 2, 3, 4, 5, 6, 7))]
    assert first.get_all_winning_numbers() == ["1,2,3,4,5,6"]
    assert second.get_numbers_with_bonus() == [(2, (2, 3, 4, 5, 6, 7, 8))]
    assert second.get_all_winning_numbers() == ["2,3,4,5,6,7"]


@pytest.mark.parametrize("failure", ["evaluate", "persist", "rare"])
def test_score_refresh_failure_never_advances_state(monkeypatch, failure, tmp_path):
    from src.automation.auto_scheduler import AutoScheduler
    from src.core import extremeness_threshold_selector as sel, rare_patterns

    monkeypatch.setenv("LOTTO_POOL_MODE", "score")
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "rare" if failure == "rare" else "hybrid")
    monkeypatch.setattr(rare_patterns, "refresh", Mock(side_effect=RuntimeError("no history")))
    monkeypatch.setattr(sel, "_project_root", lambda: str(tmp_path))
    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler.db_manager = SimpleNamespace(get_last_round=lambda: 20, get_latest_round=lambda: 20)
    scheduler._pending_update_round = 20
    scheduler._trigger_pattern_reanalysis = Mock()
    scheduler._trigger_filter_update = Mock()
    scheduler._invalidate_ml_cache = Mock()
    scheduler._update_system_state = Mock()
    policy = dict(
        round=20, effective_target_K=12345, evidence="weak", hysteresis="none", holdout_n=2, selected_metrics={}
    )
    monkeypatch.setattr(sel, "load_policy", lambda *args: dict(policy, round=19))
    curve = Mock(
        return_value={"latest_round": 20}, side_effect=RuntimeError("no curve") if failure == "evaluate" else None
    )
    monkeypatch.setattr(sel, "evaluate_threshold_curve", curve)
    monkeypatch.setattr(sel, "select_target_k", Mock(return_value=policy))
    monkeypatch.setattr(sel, "save_policy", Mock(return_value=False))
    assert scheduler._trigger_update_chain(20) is False
    scheduler._update_system_state.assert_not_called()
    assert scheduler._pending_update_round == 20
    if failure == "persist":
        sel.save_policy.assert_called_once()
    assert rare_patterns.refresh.called is (failure == "rare")


def test_failed_pattern_cache_save_is_not_success():
    from src.core.pattern_manager import PatternManager

    manager = object.__new__(PatternManager)
    manager.db_manager = Mock()
    manager.db_manager.get_all_numbers.return_value = [(1, "1,2,3,4,5,6", "2025-01-04")]
    manager.db_manager.save_pattern_analysis.return_value = False
    manager._get_data_hash = Mock(return_value="prior")
    manager._last_data_hash = "prior"
    manager._get_cached_patterns = Mock(return_value={"cached": True})
    assert manager.analyze_patterns(1) is False
    manager.db_manager.save_pattern_analysis.assert_called_once()


def test_scheduler_uses_same_python_and_once_for_daily_prediction():
    from src.automation.auto_scheduler import AutoScheduler

    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler._is_main_py_running = Mock(return_value=False)
    scheduler._notify_prediction_complete = Mock()
    scheduler._update_job_status = Mock()
    with patch("src.automation.auto_scheduler.subprocess.run", return_value=Mock(returncode=0)) as run:
        scheduler._run_daily_prediction()
    assert run.call_args.args[0][0] == sys.executable
    assert "--once" in run.call_args.args[0]
    assert (Path(run.call_args.kwargs["cwd"]) / "main.py").is_file()


def test_after_midnight_policy_retry_retains_prediction_request():
    from datetime import datetime
    from src.automation.auto_scheduler import AutoScheduler

    scheduler = AutoScheduler.__new__(AutoScheduler)
    scheduler._pending_update_round = None
    scheduler.db_manager = Mock()
    scheduler.db_manager.get_last_round.side_effect = [19, 20]
    scheduler._fetch_latest_round_from_web = Mock(return_value=20)
    scheduler._fetch_and_save_new_round = Mock(return_value=True)
    scheduler._trigger_update_chain = Mock(side_effect=[False, True])
    scheduler.callbacks = {k: Mock() for k in ("new_round_detected", "refilter_required", "optimization_complete")}
    scheduler._update_job_status = Mock()
    scheduler._run_prediction_for_new_round = Mock(return_value=True)
    with patch("src.automation.auto_scheduler.datetime") as clock:
        clock.now.return_value = datetime(2026, 9, 5, 21)
        assert scheduler._check_new_round_intensive() is False
        scheduler._run_prediction_for_new_round.assert_not_called()
        clock.now.return_value = datetime(2026, 9, 6, 1)
        assert scheduler._check_new_round() is True
    scheduler._run_prediction_for_new_round.assert_called_once_with(21)
    scheduler.callbacks["optimization_complete"].assert_called_once()
    assert scheduler._pending_update_round is None


def test_cli_flags_and_monitoring_do_not_restore_legacy_backtests():
    tree = ast.parse(Path("main.py").read_text(encoding="utf-8-sig"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    defaults = next(
        n
        for n in main.body
        if isinstance(n, ast.If) and ast.unparse(n.test).startswith("not args.no_realtime_learning")
    )
    args = SimpleNamespace(
        no_realtime_learning=False,
        realtime_learning=False,
        skip_ml=False,
        predict_only=False,
        skip_backtest=True,
        ml_only=True,
        monitoring=True,
    )
    scope = {"args": args, "logging": logging, "_causal_pool_mode": True}
    exec(compile(ast.Module(body=[defaults], type_ignores=[]), "<cli defaults>", "exec"), scope)
    assert args.ml_only and args.skip_backtest
    monitoring = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.If)
        and "args.monitoring" in ast.unparse(n.test)
        and "generate_comprehensive_report" in ast.unparse(n)
        and n.lineno > defaults.lineno
        and n.col_offset == 8
    )
    assert not eval(compile(ast.Expression(monitoring.test), "<monitor guard>", "eval"), scope)
    args.ml_only = args.skip_backtest = False
    assert not eval(compile(ast.Expression(monitoring.test), "<monitor guard>", "eval"), scope)
    scope["_causal_pool_mode"] = False
    scope["_fast_extreme"] = False
    assert eval(compile(ast.Expression(monitoring.test), "<monitor guard>", "eval"), scope)
    scope["_fast_extreme"] = True  # 채점하지 않은 보조 모델의 성적표를 그리지 않는다
    assert not eval(compile(ast.Expression(monitoring.test), "<monitor guard>", "eval"), scope)


@pytest.mark.parametrize("hour,minute,blocked", [(19, 59, False), (20, 0, True), (20, 17, True)])
def test_sale_closing_boundary(hour, minute, blocked):
    from datetime import datetime
    from src.core.prediction_guard import check_sales_window, KST

    db = SimpleNamespace(get_numbers_by_round=lambda r: (r, "", "2026-08-29"))
    now = datetime(2026, 9, 5, hour, minute, tzinfo=KST)
    if blocked:
        with pytest.raises(RuntimeError, match="마감"):
            check_sales_window(db, 1238, now=now)
    else:
        check_sales_window(db, 1238, now=now)


@pytest.mark.parametrize("iteration", [0, 1])
def test_database_fixture_is_fresh_for_each_test(db_manager, iteration):
    assert db_manager.get_numbers_by_round(55) is None
    assert db_manager.insert_lotto_numbers(55, [1, 2, 3, 4, 5, 6], "2025-01-04")
    assert db_manager.get_numbers_by_round(55)[0] == 55
