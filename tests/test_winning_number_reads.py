# -*- coding: utf-8 -*-
"""당첨번호 조회와 저장: 읽기 실패를 '이력 없음'으로 바꾸지 않고, 보너스와 공식 당첨금을 그대로 쓴다."""

import sqlite3
from types import SimpleNamespace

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


def test_rewriting_numbers_keeps_the_bonus(database):
    assert database.insert_numbers_with_bonus(1, [1, 2, 3, 4, 5, 6], 7, "2026-01-03")
    assert database.insert_numbers(1, [1, 2, 3, 4, 5, 8], "2026-01-03")
    assert database.get_numbers_with_bonus() == [(1, (1, 2, 3, 4, 5, 8, 7))]


def test_official_prizes_replace_estimates_and_unpublished_ranks_stay_unknown(database):
    checker = ResultChecker(SimpleNamespace(lotto_db=database), None)
    assert checker.official_prizes(1) == {4: 50000, 5: 5000}
    database.insert_statistics(1, {"first_prize": 0, "second_prize": 53295860, "third_prize": 1328049,
                                   "fourth_prize": 50000, "fifth_prize": 5000})
    assert checker.official_prizes(1) == {2: 53295860, 3: 1328049, 4: 50000, 5: 5000}
