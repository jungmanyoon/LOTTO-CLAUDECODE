"""Forecast evaluation must exclude tickets that could not have been purchased."""

from datetime import datetime, timedelta
import logging
import sqlite3
from unittest.mock import Mock

import pytest

from src.core.prediction_eligibility import classify_prediction_timestamp, load_eligible_predictions
from src.core.prediction_tracker import PredictionTracker
from src.core.result_checker import ResultChecker


@pytest.mark.unit
@pytest.mark.parametrize(
    "timestamp, naive_timezone, expected",
    [
        ("2026-08-08 10:59:59", "UTC", "eligible"),
        ("2026-08-08 11:00:00", "UTC", "after_cutoff"),
        ("2026-08-08T19:59:59+09:00", None, "eligible"),
        ("2026-08-08T20:00:00+09:00", None, "after_cutoff"),
        ("2026-08-08T10:59:59+00:00", None, "eligible"),
        ("2026-08-08 10:59:59", None, "ambiguous_timezone"),
        ("2026-08-08", "UTC", "invalid_timestamp"),
        ("not a timestamp", "UTC", "invalid_timestamp"),
        (None, "UTC", "invalid_timestamp"),
    ],
)
def test_sales_cutoff_uses_offset_and_rejects_ambiguous_dates(timestamp, naive_timezone, expected):
    assert classify_prediction_timestamp(timestamp, "2026-08-08", naive_timezone) == expected


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "data" / "predictions" / "predictions.db"
    path.parent.mkdir(parents=True)
    # Reproduce the actual historical schema rather than the new class default.
    with sqlite3.connect(path) as conn:
        conn.execute(
            """CREATE TABLE predictions (
            id INTEGER PRIMARY KEY, round INTEGER, prediction_date TEXT DEFAULT CURRENT_TIMESTAMP,
            set_number INTEGER, numbers TEXT, confidence REAL, source TEXT, characteristics TEXT
        )"""
        )
    tracker = PredictionTracker(path)
    with sqlite3.connect(path) as conn:
        for idx, timestamp, numbers in [
            (1, "2026-08-08 10:59:59", "1,2,3,10,11,12"),
            (2, "2026-08-08 11:00:00", "1,2,3,4,5,6"),
            (3, "2026-08-08T19:59:59+09:00", "20,21,22,23,24,25"),
        ]:
            conn.execute(
                """INSERT INTO predictions
                (id, round, prediction_date, set_number, numbers, confidence, source, characteristics)
                VALUES (?, 1236, ?, ?, ?, 0.9, 'fixture', '{}')""",
                (idx, timestamp, idx, numbers),
            )
        conn.execute("INSERT INTO weekly_performance(round,prediction_count) VALUES (1236,3)")
    lotto_path = path.parent.parent / "lotto_numbers.db"
    with sqlite3.connect(lotto_path) as conn:
        conn.execute("CREATE TABLE lotto_numbers(round INTEGER PRIMARY KEY, numbers TEXT, draw_date TEXT)")
        conn.execute("INSERT INTO lotto_numbers VALUES (1236, '1,2,3,4,5,6', '2026-08-08')")
        conn.execute(
            """CREATE TABLE lotto_statistics (
            round INTEGER, total_sales INTEGER, first_winners INTEGER, second_winners INTEGER,
            third_winners INTEGER, fourth_winners INTEGER, fifth_winners INTEGER
        )"""
        )
        conn.execute("INSERT INTO lotto_statistics VALUES (1236, 1000000, 0, 0, 0, 1, 23)")
    return tracker, lotto_path


def _record_old_results(tracker):
    with sqlite3.connect(tracker.db_path) as conn:
        for pid, matches, rank in [(1, 3, 5), (2, 6, 1), (3, 0, 0), (1, 3, 5)]:
            conn.execute(
                """INSERT INTO prediction_results
                (round, prediction_id, actual_numbers, bonus_number, match_count, rank, prize_amount)
                VALUES (1236, ?, '1,2,3,4,5,6', 7, ?, ?, 0)""",
                (pid, matches, rank),
            )


@pytest.mark.unit
def test_loader_is_read_only_and_counts_duplicate_results_once(archive):
    tracker, _ = archive
    _record_old_results(tracker)
    before = tracker.db_path.read_bytes()
    loaded = load_eligible_predictions(tracker.db_path, {1236: "2026-08-08"}, evaluated_only=True)
    assert loaded["legacy_timezone"] == "UTC"
    assert [r["id"] for r in loaded["eligible"]] == [1, 3]
    assert [r["id"] for r in loaded["excluded"]] == [2]
    assert loaded["excluded"][0]["eligibility"] == "after_cutoff"
    assert tracker.db_path.read_bytes() == before
    assert len(load_eligible_predictions(tracker.db_path, {})["pending"]) == 3


@pytest.mark.unit
def test_writer_stores_offset_even_with_historical_utc_default(archive):
    tracker, _ = archive
    tracker._save_json_backup = Mock()
    assert tracker.save_predictions(1237, [{"numbers": [1, 3, 5, 7, 9, 11]}])
    with sqlite3.connect(tracker.db_path) as conn:
        value = conn.execute("SELECT prediction_date FROM predictions WHERE round=1237").fetchone()[0]
    assert datetime.fromisoformat(value).utcoffset() == timedelta(hours=9)


@pytest.mark.unit
def test_excluded_only_round_is_checked_and_new_tickets_reopen_it(archive):
    tracker, _ = archive
    manager = Mock()
    manager.get_numbers_by_round.return_value = (1236, "1,2,3,4,5,6", "2026-08-08")
    with sqlite3.connect(tracker.db_path) as conn:
        conn.execute("UPDATE predictions SET prediction_date='2026-08-09T00:00:00+09:00' WHERE round=1236")
        conn.execute("INSERT OR IGNORE INTO weekly_performance (round, prediction_count) VALUES (1236, 3)")
    assert ResultChecker(manager, tracker).check_all_predictions_for_round(1236)["status"] == "no_eligible_predictions"
    assert 1236 not in tracker.get_unchecked_rounds()
    tracker._save_json_backup = Mock()
    assert tracker.save_predictions(1236, [{"numbers": [2, 4, 6, 8, 10, 12]}])
    assert 1236 in tracker.get_unchecked_rounds()


@pytest.mark.unit
def test_checker_excludes_after_cutoff_jackpot_without_deleting_predictions(archive):
    tracker, _ = archive
    manager = Mock()
    manager.get_numbers_by_round.return_value = (1236, "1,2,3,4,5,6", "2026-08-08")
    manager.get_numbers_with_bonus.return_value = [(1236, (1, 2, 3, 4, 5, 6, 7))]
    checker = ResultChecker(manager, tracker)
    result = checker.check_all_predictions_for_round(1236)
    assert result["status"] == "checked"
    assert result["total_predictions"] == 2
    assert result["excluded_predictions"] == 1
    assert result["rank_distribution"][1] == 0
    assert result["rank_distribution"][5] == 1
    with sqlite3.connect(tracker.db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM prediction_results").fetchone()[0] == 2


@pytest.mark.unit
def test_tracker_and_dashboard_use_same_eligible_denominator(archive):
    tracker, lotto_path = archive
    _record_old_results(tracker)
    summary = tracker.get_performance_summary()
    assert summary["total_predictions"] == 2
    assert summary["total_wins"] == 1
    assert summary["rank_distribution"]["1등"] == 0
    assert tracker.get_recent_trend()["per_round"][0]["sets"] == 2

    # Construct no application services or production DB managers.
    from src.scripts.enhanced_dashboard_v2 import EnhancedLottoDashboard

    dashboard = EnhancedLottoDashboard.__new__(EnhancedLottoDashboard)
    dashboard.predictions_db_path = str(tracker.db_path)
    dashboard.lotto_db_path = str(lotto_path)
    dashboard.logger = logging.getLogger(__name__)
    scorecard = dashboard.get_honest_scorecard()
    buyers = dashboard.get_real_buyer_comparison()
    stats = dashboard.get_statistics()
    assert scorecard["cumulative"]["checked"] == buyers["summary"]["our_tickets"] == 2
    assert scorecard["cumulative"]["hits3"] == buyers["summary"]["our_hits"] == 1
    assert scorecard["excluded_predictions"] == buyers["excluded_predictions"] == 1
    assert stats["checked_predictions"] == 2
    assert stats["rank_distribution"]["1등"] == 0
    assert dashboard._convert_to_kst("2026-08-08T19:59:59+09:00") == "2026-08-08 19:59:59"


@pytest.mark.unit
def test_ambiguous_legacy_localtime_is_not_included(tmp_path):
    path = tmp_path / "predictions.db"
    PredictionTracker(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """INSERT INTO predictions (round,set_number,numbers,prediction_date)
            VALUES (1236,1,'1,2,3,4,5,6','2026-08-08 10:00:00')"""
        )
    loaded = load_eligible_predictions(path, {1236: "2026-08-08"})
    assert loaded["legacy_timezone"] is None
    assert loaded["eligible"] == []
    assert loaded["excluded"][0]["eligibility"] == "ambiguous_timezone"
