# -*- coding: utf-8 -*-
"""당첨번호 조회와 저장: 읽기 실패를 '이력 없음'으로 바꾸지 않고, 보너스와 공식 당첨금을 그대로 쓴다."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.result_checker import ResultChecker
from src.core.specialized_databases import LottoNumbersDB

READS = [
    ("get_last_round", ()), ("get_latest_round", ()), ("get_all_numbers", ()), ("get_numbers_by_round", (1,)),
    ("get_all_winning_numbers", ()), ("get_recent_numbers", (5,)), ("get_numbers_since_round", (0,)),
    ("get_winning_numbers_range", (1, 5)), ("get_winning_numbers_before", (5,)), ("get_missing_bonus_rounds", ()),
    ("count_rounds_with_bonus", ()), ("get_numbers_with_bonus", ()),
]


@pytest.fixture
def database(tmp_path):
    return LottoNumbersDB(str(tmp_path / "lotto_numbers.db"))


def test_an_empty_history_is_still_an_empty_value(database):
    assert database.get_last_round() == 0
    assert database.get_all_numbers() == [] and database.get_numbers_by_round(1) is None


@pytest.mark.parametrize("name,args", READS)
def test_a_failed_read_is_never_reported_as_an_empty_history(database, name, args):
    with sqlite3.connect(database.db_path) as conn:
        conn.execute("DROP TABLE lotto_numbers")
    with pytest.raises(sqlite3.OperationalError):
        getattr(database, name)(*args)


def test_rewriting_the_same_numbers_keeps_the_bonus_and_a_correction_clears_it(database):
    assert database.insert_numbers_with_bonus(1, [1, 2, 3, 4, 5, 6], 7, "2026-01-02")
    assert database.insert_numbers(1, [1, 2, 3, 4, 5, 6], "2026-01-03")
    assert database.get_numbers_with_bonus() == [(1, (1, 2, 3, 4, 5, 6, 7))]
    assert database.insert_numbers(1, [1, 2, 3, 4, 5, 7], "2026-01-03")
    assert database.get_all_numbers() == [(1, "1,2,3,4,5,7", "2026-01-03")]
    assert database.get_missing_bonus_rounds() == [1]


def test_a_transient_read_failure_never_tears_down_the_shared_database(monkeypatch):
    import main

    monkeypatch.setattr(main.time, "sleep", lambda _: None)
    reads = Mock(side_effect=[sqlite3.OperationalError("database is locked")] * 2 + [1255])
    shared = SimpleNamespace(get_last_round=reads, get_latest_round=reads, lotto_db=object(),
                             close_all_connections=Mock())
    repair = main.AutoRepairSystem(shared)
    assert repair._check_database_health() is False
    assert repair._repair_database_connection() is True
    assert repair.db_manager is shared and shared.close_all_connections.call_count == 0


def test_official_prizes_replace_estimates_and_unpublished_ranks_stay_unknown(database):
    checker = ResultChecker(SimpleNamespace(lotto_db=database), None)
    assert checker.official_prizes(1) == {4: 50000, 5: 5000}
    database.insert_statistics(1, {"first_prize": 0, "second_prize": 53295860, "third_prize": 1328049,
                                   "fourth_prize": 50000, "fifth_prize": 5000})
    assert checker.official_prizes(1) == {2: 53295860, 3: 1328049, 4: 50000, 5: 5000}


def test_a_prize_published_after_the_check_is_filled_in_later(database, tmp_path):
    path = tmp_path / "predictions.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE prediction_results (id INTEGER PRIMARY KEY, round, prediction_id, rank, prize_amount)")
        conn.execute("CREATE TABLE weekly_performance (round, total_prize)")
        conn.executemany("INSERT INTO prediction_results (round, prediction_id, rank, prize_amount) VALUES (?,?,?,?)",
                         [(1, 10, 3, 0), (1, 11, 5, 5000), (1, 12, 0, 0), (2, 13, 3, 1500000)])
        conn.executemany("INSERT INTO weekly_performance VALUES (?,?)", [(1, 5000), (2, 1500000)])
    checker = ResultChecker(SimpleNamespace(lotto_db=database), SimpleNamespace(db_path=path))
    assert checker.fill_missing_prizes() == 0  # 아직 게시 전
    database.insert_statistics(1, {"third_prize": 1328049})
    database.insert_statistics(2, {"third_prize": 1400000})
    assert checker.fill_missing_prizes() == 1 and checker.fill_missing_prizes() == 0
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT prize_amount FROM prediction_results ORDER BY id").fetchall() == [
            (1328049,), (5000,), (0,), (1500000,)]
        assert conn.execute("SELECT * FROM weekly_performance ORDER BY round").fetchall() == [(1, 1333049), (2, 1500000)]


def test_statistics_without_prizes_are_collected_again(database, monkeypatch):
    """판매액이 먼저 게시되고 당첨금이 비어 있으면 끝난 것으로 보지 않는다."""
    from src.scripts import backfill_winning_statistics as backfill
    from src.scripts.poll_and_fetch_result import ensure_statistics

    monkeypatch.setattr(backfill, "DB", database.db_path)
    database.insert_numbers_with_bonus(1, [1, 2, 3, 4, 5, 6], 7, "2026-01-03")
    partial = {"total_sales": 1000, "third_prize": 0}
    database.insert_statistics(1, partial)
    monkeypatch.setattr(backfill, "fetch_all_stats", lambda: {1: partial})
    assert backfill.missing_rounds() == [1] and ensure_statistics(1) is False
    monkeypatch.setattr(backfill, "fetch_all_stats", lambda: {1: {"total_sales": 1000, "third_prize": 1328049}})
    assert ensure_statistics(1) is True and backfill.missing_rounds() == []
    assert database.get_statistics(1)["third_prize"] == 1328049


def test_first_prize_types_are_saved_and_filled_in_for_older_rounds(database, monkeypatch):
    """1등 게임이 자동인지 수동인지. 몰림 추정이 우연을 배웠는지 볼 때 자동 1등과 견준다."""
    from src.data_collector import DataCollector, first_prize_types
    from src.scripts import backfill_winning_statistics as backfill

    item = {"rnk1WnNope": 14, "winType1": 10, "winType2": 4, "winType3": 0, "wholEpsdSumNtslAmt": 1000, "rnk3WnAmt": 1}
    assert first_prize_types(item) == {"first_auto": 10, "first_manual": 4, "first_semi": 0}
    unknown = {"first_auto": None, "first_manual": None, "first_semi": None}
    assert first_prize_types({"rnk1WnNope": 3, "winType1": 0, "winType2": 0, "winType3": 0}) == unknown
    assert first_prize_types({"rnk1WnNope": 14}) == unknown
    parsed = DataCollector()._parse_statistics_from_api(item)
    assert database.insert_statistics(300, parsed)
    with sqlite3.connect(database.db_path) as conn:
        assert conn.execute("SELECT first_auto, first_manual, first_semi FROM lotto_statistics").fetchall() == [(10, 4, 0)]
        conn.execute("DELETE FROM lotto_statistics")

    monkeypatch.setattr(backfill, "DB", database.db_path)
    for number in (261, 262, 263):
        database.insert_numbers_with_bonus(number, [1, 2, 3, 4, 5, 6], 7, "2026-01-03")
        database.insert_statistics(number, {"first_winners": 14, "total_sales": 1000, "third_prize": 1})
    asked = []
    full = {n: {"first_winners": 14, "total_sales": 1000, "third_prize": 1, **first_prize_types(item)} for n in (262, 263)}
    monkeypatch.setattr(backfill, "fetch_all_stats", lambda: asked.append(1) or {261: unknown, **full})
    assert backfill.types_missing() and backfill.backfill_missing(quiet=True) == 0
    with sqlite3.connect(database.db_path) as conn:
        assert conn.execute("SELECT round, first_auto, first_manual, first_semi FROM lotto_statistics "
                            "ORDER BY round").fetchall() == [(261, None, None, None), (262, 10, 4, 0), (263, 10, 4, 0)]
    assert not backfill.types_missing() and backfill.backfill_missing(quiet=True) == 0 and asked == [1]
    # 집계 전 응답은 1등 수까지 모두 0이다. 이미 14게임으로 저장된 회차에는 채우지 않고 다음에 다시 받는다.
    with sqlite3.connect(database.db_path) as conn:
        conn.execute("UPDATE lotto_statistics SET first_auto = NULL WHERE round = 263")
    assert database.fill_first_types({263: {"first_auto": 0, "first_manual": 0, "first_semi": 0}}) == 0
    assert backfill.types_missing() and database.fill_first_types({263: full[263]}) == 1


def test_opening_the_database_does_not_change_its_tables(database):
    """매시 발행은 읽기만 한다. 여는 것만으로 표가 바뀌면 커밋하지 않은 DB가 작업 폴더에 남는다."""
    with sqlite3.connect(database.db_path) as conn:
        before = conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall()
    type(database)(database.db_path).get_statistics(1)
    with sqlite3.connect(database.db_path) as conn:
        assert conn.execute("SELECT sql FROM sqlite_master ORDER BY name").fetchall() == before


def test_two_writers_can_add_the_first_prize_columns_at_the_same_time(database):
    class Late:
        """다른 작업이 칸을 만든 직후, 그 전에 읽은 칸 목록으로 이어서 만드는 쪽."""

        def __init__(self, cursor):
            self.cursor = cursor

        def execute(self, sql):
            if sql.startswith("PRAGMA"):
                return SimpleNamespace(fetchall=lambda: [(0, "round")])
            return self.cursor.execute(sql)

    with sqlite3.connect(database.db_path) as conn:
        database._add_type_columns(conn.cursor())
        database._add_type_columns(Late(conn.cursor()))
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            conn.execute("ALTER TABLE lotto_statistics RENAME TO moved")
            database._add_type_columns(Late(conn.cursor()))
