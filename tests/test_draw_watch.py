# -*- coding: utf-8 -*-
"""추첨 감시 · 이번 주 결과 보고 · 판매 마감 보호 테스트 (2026-09-27).

네트워크와 운영 DB를 쓰지 않는다. 동행복권 조회와 GitHub 호출은 가짜로 바꾼다.
"""
import ast
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.automation import draw_clock
from src.automation.draw_clock import KST, draw_at, parse_draw_date, sales_close_at, sales_closed_for
from src.automation.draw_watcher import DrawWatcher, dispatch_reanalysis, parse_draw_item
from src.automation.weekly_report import inclusion_summary, load_inclusion, round_summary, save_inclusion

pytestmark = pytest.mark.unit


def _lotto_db(path, rows):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE lotto_numbers (round INTEGER PRIMARY KEY, numbers TEXT, draw_date TEXT, "
                     "created_at TEXT, bonus_number INTEGER)")
        for r, nums, date, bonus in rows:
            conn.execute("INSERT INTO lotto_numbers (round, numbers, draw_date, bonus_number) VALUES (?,?,?,?)",
                         (r, nums, date, bonus))
    return str(path)


ITEM_1243 = {"ltEpsd": 1243, "ltRflYmd": "20260926", "tm1WnNo": 9, "tm2WnNo": 18, "tm3WnNo": 24,
             "tm4WnNo": 38, "tm5WnNo": 43, "tm6WnNo": 44, "bnsWnNo": 35}


# ---------------------------------------------------------------- 시각 계산
def test_parse_draw_date_accepts_common_formats():
    for text in ("2026-09-26", "2026.09.26", "20260926", "2026-09-26 00:00:00"):
        assert str(parse_draw_date(text)) == "2026-09-26"


def test_next_draw_and_sales_close_are_one_week_after_last_draw():
    assert draw_at(1244, 1243, "2026-09-26") == datetime(2026, 10, 3, 20, 35, tzinfo=KST)
    assert sales_close_at(1244, 1243, "2026-09-26") == datetime(2026, 10, 3, 20, 0, tzinfo=KST)


def test_sales_closed_for_uses_db_last_round(tmp_path):
    db = _lotto_db(tmp_path / "l.db", [(1243, "9,18,24,38,43,44", "2026-09-26", 35)])
    before = datetime(2026, 10, 3, 19, 59, tzinfo=KST)
    after = datetime(2026, 10, 3, 20, 0, tzinfo=KST)
    assert sales_closed_for(1244, db, now=before)[0] is False
    assert sales_closed_for(1244, db, now=after)[0] is True
    # DB에 당첨번호가 들어오면 다음 회차는 일주일 뒤라 다시 열린다
    assert sales_closed_for(1243, db, now=datetime(2026, 9, 26, 21, 0, tzinfo=KST))[0] is True


def test_sales_closed_for_never_blocks_when_unknown(tmp_path):
    assert sales_closed_for(10, str(tmp_path / "missing.db")) == (False, None)


# ---------------------------------------------------------------- 응답 검증
def test_parse_draw_item_valid():
    out = parse_draw_item(ITEM_1243, 1243)
    assert out == {"round": 1243, "numbers": [9, 18, 24, 38, 43, 44], "bonus": 35, "draw_date": "2026-09-26"}


@pytest.mark.parametrize("patch, message", [
    ({"ltEpsd": 1242}, "회차"),
    ({"tm6WnNo": 43}, "당첨번호"),
    ({"bnsWnNo": 44}, "보너스"),
    ({"tm1WnNo": None}, "비어"),
    ({"tm1WnNo": 46}, "당첨번호"),
])
def test_parse_draw_item_rejects_bad_responses(patch, message):
    with pytest.raises(ValueError, match=message):
        parse_draw_item({**ITEM_1243, **patch}, 1243)


# ---------------------------------------------------------------- 감시기 판단
class _Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def _watcher(tmp_path, clock, probe, process=None):
    db = _lotto_db(tmp_path / "l.db", [(1243, "9,18,24,38,43,44", "2026-09-26", 35)])
    calls = []

    def _process(target, item, draw_time):
        calls.append((target, item, draw_time))
        return {"round": target}

    watcher = DrawWatcher(db_path=db, probe=probe, process=process or _process, clock=clock,
                          bulk_dispatch=lambda since: {"status": "test"})
    return watcher, calls


def test_watcher_waits_until_five_minutes_after_draw(tmp_path):
    probed = []
    clock = _Clock(datetime(2026, 10, 3, 20, 30, tzinfo=KST))
    watcher, _ = _watcher(tmp_path, clock, lambda r: probed.append(r))
    delay = watcher.step()
    assert probed == [] and watcher.status()["phase"] == "waiting"
    assert 0 < delay <= 300
    assert watcher.status()["target_round"] == 1244


def test_watcher_polls_fast_then_slow(tmp_path):
    clock = _Clock(datetime(2026, 10, 3, 20, 41, tzinfo=KST))
    watcher, _ = _watcher(tmp_path, clock, lambda r: None)
    assert watcher.step() == DrawWatcher.FAST_SECONDS
    assert watcher.status()["phase"] == "polling"
    clock.now = datetime(2026, 10, 4, 1, 0, tzinfo=KST)  # 추첨 뒤 4시간 넘음
    assert watcher.step() == DrawWatcher.SLOW_SECONDS


def test_watcher_keeps_polling_after_errors(tmp_path):
    def broken(_):
        raise ConnectionError("timeout")

    watcher, _ = _watcher(tmp_path, _Clock(datetime(2026, 10, 3, 20, 41, tzinfo=KST)), broken)
    assert watcher.step() == DrawWatcher.FAST_SECONDS
    assert watcher.step() == DrawWatcher.FAST_SECONDS
    status = watcher.status()
    assert status["consecutive_errors"] == 2 and "ConnectionError" in status["last_error"]


def test_watcher_processes_published_round(tmp_path):
    item = {**ITEM_1243, "ltEpsd": 1244}
    watcher, calls = _watcher(tmp_path, _Clock(datetime(2026, 10, 3, 20, 47, tzinfo=KST)), lambda r: item)
    assert watcher.step() == 5.0
    assert calls and calls[0][0] == 1244 and calls[0][2] == datetime(2026, 10, 3, 20, 35, tzinfo=KST)
    assert watcher.status()["phase"] == "done"


def test_watcher_backs_off_when_processing_fails(tmp_path):
    item = {**ITEM_1243, "ltEpsd": 1244}
    watcher, _ = _watcher(tmp_path, _Clock(datetime(2026, 10, 3, 20, 47, tzinfo=KST)), lambda r: item,
                          process=lambda target, it, dt: {"round": target, "error": "응답 검증 실패"})
    assert watcher.step() == DrawWatcher.FAST_SECONDS
    assert watcher.status()["phase"] == "error"


def test_watcher_polls_immediately_when_db_is_behind(tmp_path):
    probed = []
    clock = _Clock(datetime(2026, 10, 20, 9, 0, tzinfo=KST))  # 몇 주 밀린 상태
    watcher, _ = _watcher(tmp_path, clock, lambda r: probed.append(r))
    watcher.step()
    assert probed == [1244]


# ---------------------------------------------------------------- 매시 발행 호출
def _bulk_watcher(tmp_path, clock, monkeypatch, token="t"):
    if token:
        monkeypatch.setenv("GH_DISPATCH_TOKEN", token)
    else:
        monkeypatch.delenv("GH_DISPATCH_TOKEN", raising=False)
    db = _lotto_db(tmp_path / "l.db", [(1243, "9,18,24,38,43,44", "2026-09-26", 35)])
    calls = []

    def fake_bulk(since):
        calls.append(since)
        return {"status": "dispatched"}

    watcher = DrawWatcher(db_path=db, probe=lambda r: None, clock=clock, bulk_dispatch=fake_bulk)
    return watcher, calls


def test_bulk_dispatch_runs_once_per_hour(tmp_path, monkeypatch):
    clock = _Clock(datetime(2026, 9, 28, 10, 0, tzinfo=KST))
    watcher, calls = _bulk_watcher(tmp_path, clock, monkeypatch)
    watcher.step()
    watcher.step()
    assert len(calls) == 1
    clock.now += timedelta(minutes=61)
    watcher.step()
    assert len(calls) == 2 and watcher.status()["bulk_dispatched"] == 2


def test_bulk_dispatch_skips_after_sales_close(tmp_path, monkeypatch):
    clock = _Clock(datetime(2026, 10, 3, 20, 10, tzinfo=KST))  # 1244회 판매 마감 뒤, 당첨번호 반영 전
    watcher, calls = _bulk_watcher(tmp_path, clock, monkeypatch)
    watcher.step()
    assert calls == [] and watcher.status()["bulk_last"]["status"] == "skipped_sales_closed"


def test_bulk_dispatch_needs_token(tmp_path, monkeypatch):
    watcher, calls = _bulk_watcher(tmp_path, _Clock(datetime(2026, 9, 28, 10, 0, tzinfo=KST)), monkeypatch, token="")
    watcher.step()
    assert calls == []


# ---------------------------------------------------------------- GitHub 즉시 호출
class _Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


class _Session:
    def __init__(self, runs=None, post_status=204):
        self.runs = runs or []
        self.post_status = post_status
        self.posts = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.get_headers = headers
        return _Resp(200, {"workflow_runs": self.runs})

    def post(self, url, headers=None, json=None, timeout=None):
        self.posts.append((url, headers, json))
        return _Resp(self.post_status, text="bad")


DRAW = {"round": 1244, "numbers": [1, 2, 3, 4, 5, 6], "bonus": 7, "draw_date": "2026-10-03"}
DRAW_TIME = datetime(2026, 10, 3, 20, 35, tzinfo=KST)


def test_dispatch_without_token_does_nothing(monkeypatch):
    monkeypatch.delenv("GH_DISPATCH_TOKEN", raising=False)
    assert dispatch_reanalysis(DRAW, DRAW_TIME, session=_Session())["status"] == "no_token"


def test_dispatch_sends_numbers_to_weekly_workflow():
    session = _Session()
    out = dispatch_reanalysis(DRAW, DRAW_TIME, token="t", repo="o/r", session=session)
    assert out["status"] == "dispatched"
    url, headers, payload = session.posts[0]
    assert url.endswith("/repos/o/r/actions/workflows/weekly-predict.yml/dispatches")
    assert headers["Authorization"] == "Bearer t"
    assert payload == {"ref": "main", "inputs": {"round": "1244", "numbers": "1,2,3,4,5,6",
                                                 "bonus": "7", "draw_date": "2026-10-03"}}


def test_dispatch_skips_when_a_run_is_already_active():
    session = _Session(runs=[{"id": 9, "status": "in_progress"}])
    out = dispatch_reanalysis(DRAW, DRAW_TIME, token="t", repo="o/r", session=session)
    assert out["status"] == "already_running" and session.posts == []


def test_self_check_reports_reachability_and_token(tmp_path):
    watcher, _ = _watcher(tmp_path, _Clock(datetime(2026, 9, 27, 10, 0, tzinfo=KST)), lambda r: ITEM_1243)
    watcher._access_check = lambda: {"status": "ok"}
    watcher.self_check()
    status = watcher.status()
    assert status["dhlottery_reachable"] is True and status["github_dispatch"] == "ok"

    def broken(_):
        raise ConnectionError("blocked")

    other = tmp_path / "blocked"
    other.mkdir()
    watcher2, _ = _watcher(other, _Clock(datetime(2026, 9, 27, 10, 0, tzinfo=KST)), broken)
    watcher2._access_check = lambda: {"status": "no_token"}
    watcher2.self_check()
    assert watcher2.status()["dhlottery_reachable"] is False
    assert "ConnectionError" in watcher2.status()["dhlottery_error"]


def test_check_dispatch_access_is_read_only():
    from src.automation.draw_watcher import check_dispatch_access

    session = _Session()
    assert check_dispatch_access(token="t", repo="o/r", session=session) == {"status": "ok"}
    assert session.posts == []
    assert check_dispatch_access(token="", repo="o/r", session=session) == {"status": "no_token"}


def test_retry_does_not_repeat_a_reanalysis_that_already_succeeded():
    session = _Session(runs=[{"id": 9, "status": "completed", "conclusion": "success"}])
    assert dispatch_reanalysis(DRAW, DRAW_TIME, token="t", repo="o/r", session=session)["status"] == "dispatched"
    session.posts.clear()
    out = dispatch_reanalysis(DRAW, DRAW_TIME, token="t", repo="o/r", session=session, skip_if_done=True)
    assert out == {"status": "already_done", "run_id": 9} and session.posts == []


def test_failed_reanalysis_call_is_retried_until_it_goes_through(tmp_path, monkeypatch):
    answers = [{"status": "failed", "http": 502}, {"status": "dispatched"}, {"status": "already_running"},
               {"status": "dispatched"}, {"status": "already_done"}]
    calls = []

    def fake(draw, draw_time, **kwargs):
        calls.append((draw["round"], draw_time, kwargs))
        return answers.pop(0)

    monkeypatch.setattr("src.automation.draw_watcher.dispatch_reanalysis", fake)
    clock = _Clock(datetime(2026, 10, 3, 20, 50, tzinfo=KST))
    watcher, _ = _watcher(tmp_path, clock, lambda r: None)
    watcher._dispatch_pending = (DRAW, DRAW_TIME, clock.now, clock.now)
    watcher.step()
    assert calls == []  # 5분이 지나기 전에는 다시 부르지 않는다
    for expected in (1244, None):
        clock.now += timedelta(minutes=5)
        watcher.step()
        assert watcher.status()["dispatch_pending"] == expected
    # 부르기에 성공한 뒤에도 20분마다 묻는다. 돌고 있으면 기다리고, 실패로 끝났으면 다시 부르고, 성공했으면 그만둔다.
    for minutes, asked in ((19, 2), (1, 3), (20, 4), (20, 5), (60, 5)):
        clock.now += timedelta(minutes=minutes)
        watcher.step()
        assert len(calls) == asked and watcher.status()["dispatch_pending"] is None
    assert calls == [(1244, DRAW_TIME, {"skip_if_done": True})] * 5


@pytest.mark.parametrize("hours, bonus, asked", [(1, 7, True), (7, 7, False), (1, None, False)])
def test_a_restarted_server_asks_whether_the_weekly_job_succeeded(tmp_path, monkeypatch, hours, bonus, asked):
    calls = []
    monkeypatch.setattr("src.automation.draw_watcher.dispatch_reanalysis",
                        lambda draw, draw_time, **kwargs: calls.append((draw, kwargs)) or {"status": "already_done"})
    clock = _Clock(datetime(2026, 10, 3, 20, 35, tzinfo=KST) + timedelta(hours=hours))
    watcher, _ = _watcher(tmp_path, clock, lambda r: None)
    with sqlite3.connect(watcher.db_path) as conn:
        conn.execute("INSERT INTO lotto_numbers (round, numbers, draw_date, bonus_number) VALUES (1244, '1,2,3,4,5,6', '2026-10-03', ?)",
                     (bonus,))
    watcher.step()
    watcher.step()
    saved = {"round": 1244, "numbers": [1, 2, 3, 4, 5, 6], "bonus": 7, "draw_date": "2026-10-03"}
    assert calls == ([(saved, {"skip_if_done": True})] if asked else [])


def test_reanalysis_retry_gives_up_after_the_window_and_says_so(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("src.automation.draw_watcher.dispatch_reanalysis",
                        lambda *a, **k: pytest.fail("시간이 지난 뒤에는 부르지 않는다"))
    clock = _Clock(datetime(2026, 10, 4, 3, 0, tzinfo=KST))
    watcher, _ = _watcher(tmp_path, clock, lambda r: None)
    watcher._dispatch_pending = (DRAW, DRAW_TIME, DRAW_TIME, DRAW_TIME)
    with caplog.at_level("ERROR"):
        watcher.step()
    assert watcher._dispatch_pending is None and "1244회" in caplog.text


def test_dispatch_reports_http_failure():
    out = dispatch_reanalysis(DRAW, DRAW_TIME, token="t", repo="o/r", session=_Session(post_status=422))
    assert out["status"] == "failed" and out["http"] == 422


# ---------------------------------------------------------------- 선반영 스크립트
class _FakeDB:
    def __init__(self, last, rows=None):
        self.last = last
        self.rows = rows if rows is not None else {last: "9,18,24,38,43,44"}
        self.dates = {}
        self.inserted = []
        self.bonus = {}

    def get_last_round(self):
        return self.last

    def get_numbers_by_round(self, r):
        return (r, self.rows[r], self.dates.get(r, "2026-09-26")) if r in self.rows else None

    def get_numbers_with_bonus(self):
        return [(r, (*map(int, self.rows[r].split(",")), b)) for r, b in self.bonus.items()]

    def insert_lotto_numbers_with_bonus(self, r, numbers, bonus, date):
        self.inserted.append((r, numbers, bonus, date))
        return True


@pytest.fixture
def apply_mod(monkeypatch):
    from src.scripts import apply_dispatched_result as mod
    return mod


def _run_apply(monkeypatch, mod, fake, argv):
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: fake)
    return mod.main(argv)


def test_apply_inserts_next_round(monkeypatch, apply_mod):
    fake = _FakeDB(1243)
    code = _run_apply(monkeypatch, apply_mod, fake,
                      ["--round", "1244", "--numbers", "6,5,4,3,2,1", "--bonus", "7", "--draw-date", "2026.10.03"])
    assert code == 0 and fake.inserted == [(1244, [1, 2, 3, 4, 5, 6], 7, "2026-10-03")]


ARGS_1244 = ["--round", "1244", "--numbers", "1,2,3,4,5,6", "--bonus", "7"]


def test_apply_checks_existing_round_without_overwriting(monkeypatch, apply_mod):
    for numbers, bonus, code in (("1,2,3,4,5,6", 7, 0), ("1,2,3,4,5,6", 8, 1), ("1,2,3,4,5,9", 7, 1)):
        saved = _FakeDB(1244, {1244: numbers})
        saved.bonus = {1244: bonus}
        assert _run_apply(monkeypatch, apply_mod, saved, ARGS_1244) == code and saved.inserted == []
    empty = _FakeDB(1244, {1244: "1,2,3,4,5,6"})  # 보너스만 비어 있으면 채운다.
    assert _run_apply(monkeypatch, apply_mod, empty, ARGS_1244) == 0
    assert empty.inserted == [(1244, [1, 2, 3, 4, 5, 6], 7, "2026-09-26")]


def test_apply_ignores_gaps_and_empty_input(monkeypatch, apply_mod):
    fake = _FakeDB(1240)
    assert _run_apply(monkeypatch, apply_mod, fake, ARGS_1244) == 0
    assert _run_apply(monkeypatch, apply_mod, fake, ["--round", ""]) == 0
    assert fake.inserted == []


@pytest.mark.parametrize("numbers, bonus", [("1,2,3,4,5", "7"), ("1,1,3,4,5,6", "7"), ("1,2,3,4,5,6", "6")])
def test_apply_rejects_invalid_numbers(monkeypatch, apply_mod, numbers, bonus):
    fake = _FakeDB(1243)
    assert _run_apply(monkeypatch, apply_mod, fake, ["--round", "1244", "--numbers", numbers, "--bonus", bonus]) == 1
    assert fake.inserted == []


@pytest.mark.parametrize("draw_date", ["2026-10-10", "2026-09-26", "2026-10-02", ""])
def test_apply_rejects_a_draw_date_that_is_not_one_week_later(monkeypatch, apply_mod, draw_date):
    fake = _FakeDB(1243)
    assert _run_apply(monkeypatch, apply_mod, fake, ARGS_1244 + ["--draw-date", draw_date]) == 1
    assert fake.inserted == []


def test_apply_rejects_when_the_previous_draw_date_is_unreadable(monkeypatch, apply_mod):
    fake = _FakeDB(1243)
    fake.dates[1243] = None
    assert _run_apply(monkeypatch, apply_mod, fake, ARGS_1244 + ["--draw-date", "2026-10-03"]) == 1
    assert fake.inserted == []


# ---------------------------------------------------------------- 결과 보고
@pytest.mark.parametrize("status, after, raises", [
    ({"status": "error", "message": "database is locked"}, [1244], True),
    ({"status": "waiting"}, [1244], False),  # 보너스 미확정: 다음 실행에서 다시 대조한다
    ({"status": "checked"}, [], False),
])
def test_weekly_report_raises_only_when_the_check_itself_failed(monkeypatch, tmp_path, status, after, raises):
    from types import SimpleNamespace

    from src.automation import weekly_report as report

    pending = iter([[1243, 1244], after])
    tracker = SimpleNamespace(db_path=tmp_path / "p.db", get_unchecked_rounds=lambda: next(pending))
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", lambda: tracker)
    monkeypatch.setattr("src.core.result_checker.ResultChecker",
                        lambda *a: SimpleNamespace(check_new_results=lambda: status))
    summarized = []
    monkeypatch.setattr(report, "_reopen_corrected", lambda *_: [])
    monkeypatch.setattr(report, "round_summary", lambda p, d, r: summarized.append(r) or {"tickets": 0})
    db = SimpleNamespace(get_last_round=lambda: 1244, lotto_db=SimpleNamespace(db_path="unused.db"))
    if raises:
        with pytest.raises(report.ResultCheckError, match="1244.*locked"):
            report.run_weekly_report(db, check_pool=False)
    else:
        assert report.run_weekly_report(db, check_pool=False)["status"] == "reported"
    assert summarized == ([1243] if after else [1243, 1244])  # 끝난 회차는 오류가 있어도 보고한다


def _tracker_db(tmp_path, characteristics="{}"):
    from src.core.prediction_tracker import PredictionTracker

    tracker = PredictionTracker(str(tmp_path / "p.db"))
    with sqlite3.connect(tracker.db_path) as conn:
        conn.execute("INSERT INTO predictions (round, set_number, numbers, confidence, source, characteristics) "
                     "VALUES (1244, 1, '1,2,3,4,5,6', 0.5, 't', ?)", (characteristics,))
    return tracker


@pytest.mark.parametrize("stage", ["tracker", "last_round", "unchecked", "checker", "recheck"])
def test_any_failure_while_checking_is_a_check_error(monkeypatch, tmp_path, stage):
    """대조 단계의 어느 지점에서 잠기더라도 성공으로 보이지 않는다."""
    from src.automation import weekly_report as report

    locked = sqlite3.OperationalError("database is locked")
    unchecked = {"unchecked": Mock(side_effect=locked), "recheck": Mock(side_effect=[[1244], locked])}
    tracker = SimpleNamespace(db_path=tmp_path / "p.db",
                              get_unchecked_rounds=unchecked.get(stage, Mock(return_value=[1244])))
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker",
                        Mock(side_effect=locked if stage == "tracker" else None, return_value=tracker))
    monkeypatch.setattr("src.core.result_checker.ResultChecker",
                        Mock(side_effect=locked if stage == "checker" else None))
    monkeypatch.setattr(report, "_reopen_corrected", lambda *_: [])
    db = SimpleNamespace(get_last_round=Mock(side_effect=locked if stage == "last_round" else None, return_value=1244),
                         lotto_db=SimpleNamespace(db_path="unused.db"))
    with pytest.raises(report.ResultCheckError, match="locked"):
        report.run_weekly_report(db, check_pool=False)


@pytest.mark.parametrize("broken", ["table", "json"])
def test_weekly_report_does_not_hide_unreadable_predictions(monkeypatch, tmp_path, broken):
    """예측을 읽지 못한 것을 '대조할 것 없음'으로 넘기지 않는다."""
    from src.automation import weekly_report as report

    tracker = _tracker_db(tmp_path, "{깨진 값" if broken == "json" else "{}")
    if broken == "table":
        with sqlite3.connect(tracker.db_path) as conn:
            conn.execute("DROP TABLE weekly_performance")
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", lambda: tracker)
    db = SimpleNamespace(get_last_round=lambda: 1244, get_numbers_with_bonus=lambda: [], lotto_db=SimpleNamespace(db_path="unused.db"))
    with pytest.raises(report.ResultCheckError):
        report.run_weekly_report(db, check_pool=False)


@pytest.mark.parametrize("broken", ["round_summary", "inclusion_summary", "_log_report"])
@pytest.mark.parametrize("check_failed", [True, False])
def test_report_failure_never_masks_a_check_error(monkeypatch, tmp_path, broken, check_failed):
    from src.automation import weekly_report as report

    pending = iter([[1243, 1244], [1244]])
    tracker = SimpleNamespace(db_path=tmp_path / "p.db", get_unchecked_rounds=lambda: next(pending))
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", lambda: tracker)
    monkeypatch.setattr("src.core.result_checker.ResultChecker", lambda *a: SimpleNamespace(
        check_new_results=lambda: {"status": "error", "message": "locked"} if check_failed else {"status": "checked"}))
    monkeypatch.setattr(report, "_reopen_corrected", lambda *_: [])
    monkeypatch.setattr(report, "round_summary", lambda *a: {"tickets": 5})
    monkeypatch.setattr(report, "load_inclusion", lambda path: {})
    monkeypatch.setattr(report, "inclusion_summary", lambda records: {})
    monkeypatch.setattr(report, "_log_report", lambda *a: None)
    monkeypatch.setattr(report, broken, Mock(side_effect=TypeError("보고 실패")))
    db = SimpleNamespace(get_last_round=lambda: 1244, lotto_db=SimpleNamespace(db_path="unused.db"))
    with pytest.raises(report.ResultCheckError if check_failed else TypeError,
                       match="locked" if check_failed else "보고 실패"):
        report.run_weekly_report(db, check_pool=False)


def test_a_round_whose_numbers_were_corrected_is_scored_again(tmp_path):
    from src.automation.weekly_report import _reopen_corrected

    path = tmp_path / "p.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE prediction_results (round, prediction_id, actual_numbers, bonus_number)")
        conn.execute("CREATE TABLE weekly_performance (round, checked)")
        conn.executemany("INSERT INTO prediction_results VALUES (?, ?, '6,5,4,3,2,1', 7)", [(r, i) for r in (1243, 1244, 1245) for i in (1, 2)])
        conn.executemany("INSERT INTO weekly_performance VALUES (?, 1)", [(1243,), (1244,), (1245,)])
    db = SimpleNamespace(get_numbers_with_bonus=lambda: [(1243, (1, 2, 3, 4, 5, 6, 7)), (1244, (1, 2, 3, 4, 5, 9, 7)), (1245, (1, 2, 3, 4, 5, 6, 8))])
    assert _reopen_corrected(db, path) == [1244, 1245]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT DISTINCT round FROM prediction_results").fetchall() == [(1243,)]
        assert conn.execute("SELECT checked FROM weekly_performance ORDER BY round").fetchall() == [(1,), (0,), (0,)]


@pytest.mark.parametrize("sources, method", [
    (["ExtremePool-Diversity(K=1500K, cover=30/45)"] * 3 + ["ExtremePool-Diversity(K=1630K, cover=30/45, rare)"], "hybrid"),
    (["ExtremePool-Diversity(K=1630K, cover=30/45, rare)"] * 2 + ["HistoricalFilter-Calibrated-bayesian"], "rare"),
    (["HistoricalFilter-Calibrated-bayesian"], None), ([], None)])
def test_a_round_is_judged_with_the_method_that_issued_its_tickets(monkeypatch, tmp_path, sources, method):
    from src.automation import weekly_report

    path = tmp_path / "p.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE predictions (round, source)")
        conn.executemany("INSERT INTO predictions VALUES (1243, ?)", [(source,) for source in sources])
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", lambda: SimpleNamespace(db_path=path))
    monkeypatch.delenv("LOTTO_POOL_MODE", raising=False)
    assert weekly_report.issued_method(1243) == method
    asked = []

    def pool(db, scoring_method="rare"):
        asked.append(scoring_method)
        return SimpleNamespace(target_K=1, scoring_method=scoring_method, _pool_combos=np.array([[1, 2, 3, 4, 5, 6]]), build_pool=lambda train_until: 1)

    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", pool)
    assert weekly_report.pool_inclusion(_FakeDB(1243, {1243: "1,2,3,4,5,6"}), 1243)["scoring_method"] == (method or "rare") == asked[-1]


def test_recording_one_round_keeps_what_another_run_wrote_meanwhile(monkeypatch, tmp_path):
    from src.automation import weekly_report

    path = str(tmp_path / "pool_inclusion.json")

    def slow(db, round_num):
        save_inclusion({"rounds": {"1243": {"in_pool": True}}}, path)  # 후보를 만드는 사이에 다른 실행이 적었다.
        return {"in_pool": False}

    monkeypatch.setattr(weekly_report, "pool_inclusion", slow)
    weekly_report.record_pool_inclusion(None, 1244, path)
    assert load_inclusion(path)["rounds"] == {"1243": {"in_pool": True}, "1244": {"in_pool": False}}


def test_inclusion_roundtrip_and_summary(tmp_path):
    path = str(tmp_path / "pool_inclusion.json")
    data = load_inclusion(path)
    data["rounds"]["1242"] = {"in_pool": False, "pool_fraction": 0.184}
    data["rounds"]["1243"] = {"in_pool": True, "pool_fraction": 0.184}
    save_inclusion(data, path)
    summary = inclusion_summary(load_inclusion(path))
    assert summary["weeks"] == 2 and summary["in_pool"] == 1
    assert summary["expected_if_random"] == pytest.approx(0.368)


def test_round_summary_counts_ranks(tmp_path):
    pred = tmp_path / "p.db"
    with sqlite3.connect(pred) as conn:
        conn.execute("CREATE TABLE prediction_results (round INTEGER, match_count INTEGER, bonus_match INTEGER)")
        conn.executemany("INSERT INTO prediction_results VALUES (1243, ?, ?)",
                         [(3, 0), (3, 0), (4, 0), (5, 1), (2, 0), (0, 0)])
    lotto = _lotto_db(tmp_path / "l.db", [(1243, "9,18,24,38,43,44", "2026-09-26", 35)])
    s = round_summary(str(pred), lotto, 1243)
    assert s["tickets"] == 6 and s["hits3"] == 4 and s["best"] == 5
    assert s["ranks"] == {1: 0, 2: 1, 3: 0, 4: 1, 5: 2}
    assert s["winning"] == [9, 18, 24, 38, 43, 44] and s["bonus"] == 35


# ---------------------------------------------------------------- 발행 보호
def test_bulk_predict_skips_after_sales_close(monkeypatch, capsys):
    from src.scripts import bulk_predict_once

    # 1243회(2026-09-26)가 마지막이면 1244회 판매는 2026-10-03 20:00에 끝났다.
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: _FakeDB(1243, {1243: "9,18,24,38,43,44"}))

    def must_not_build(*args, **kwargs):
        raise AssertionError("판매 마감 뒤에는 풀을 만들지 않아야 합니다")

    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", must_not_build)
    bulk_predict_once.main()
    assert "판매 마감" in capsys.readouterr().out


def test_draw_watch_status_api_reports_next_draw(monkeypatch):
    from src.scripts import enhanced_dashboard_v2 as dash

    monkeypatch.setattr("src.automation.draw_clock.latest_round_info", lambda *a, **k: (1243, "2026-09-26"))
    client = dash.app.test_client()
    data = client.get("/api/draw-watch-status").get_json()
    assert data["target_round"] == 1244 and data["draw_at"].startswith("2026-10-03T20:35")
    assert "token" not in "".join(k for k in data if k != "token_configured")


def test_generate_predictions_refuses_after_sales_close(monkeypatch):
    from src.scripts import enhanced_dashboard_v2 as dash

    def must_not_build(*args, **kwargs):
        raise AssertionError("판매 마감 뒤에는 풀을 만들지 않아야 합니다")

    monkeypatch.setattr("src.core.db_manager.DatabaseManager", lambda: _FakeDB(1243, {1243: "9,18,24,38,43,44"}))
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", must_not_build)
    monkeypatch.setitem(dash.app.config, "WTF_CSRF_ENABLED", False)
    resp = dash.app.test_client().post("/api/generate-predictions", json={})
    assert resp.status_code in (409, 401, 403)
    if resp.status_code == 409:
        assert "마감" in resp.get_json()["error"]


# ---------------------------------------------------------------- 넘겨받은 당첨번호로 이어서 진행
BEFORE_CLOSE = datetime(2026, 10, 3, 19, 59, tzinfo=KST)
AFTER_CLOSE = datetime(2026, 10, 3, 20, 0, tzinfo=KST)


@pytest.mark.parametrize("last, dispatched, now, expected", [
    (1243, "1243", BEFORE_CLOSE, True),
    (1243, "1243", AFTER_CLOSE, False),   # 다음 회차 판매도 끝났으면 낡은 이력이다
    (1242, "1243", BEFORE_CLOSE, False),  # 선반영이 안 됐다
    (1243, "", BEFORE_CLOSE, False),      # 예약 실행
    (1243, None, BEFORE_CLOSE, False),
])
def test_dispatched_round_is_current(last, dispatched, now, expected):
    from src.core.prediction_guard import dispatched_round_is_current

    db = _FakeDB(last, {last: "9,18,24,38,43,44"})
    assert dispatched_round_is_current(db, dispatched, now=now) is expected


def test_dispatched_round_with_missing_history_is_rejected():
    from src.core.prediction_guard import dispatched_round_is_current

    db = _FakeDB(1243, {1243: "9,18,24,38,43,44"})
    db.has_complete_draw_history = lambda cutoff: False
    assert dispatched_round_is_current(db, "1243", now=BEFORE_CLOSE) is False


@pytest.mark.parametrize("fetch_only, current, continues", [
    (False, True, True), (False, False, False), (True, True, False),
])
def test_main_continues_only_with_a_verified_dispatched_round(monkeypatch, fetch_only, current, continues):
    """main.py의 수집 구간만 떼어 실행한다. 수집 실패는 넘겨받은 최신 회차가 있을 때만 넘어간다."""
    from src.data_collector import DrawSyncError

    tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8-sig"))
    block = next(n for n in ast.walk(tree) if isinstance(n, ast.Try)
                 and ast.unparse(n.body[0]) == "collector.fetch_lotto_data_or_raise()")
    monkeypatch.setattr("src.core.prediction_guard.dispatched_round_is_current", lambda db, value: current)
    env = {
        "collector": Mock(fetch_lotto_data_or_raise=Mock(side_effect=DrawSyncError("접속 실패"))),
        "DrawSyncError": DrawSyncError, "args": SimpleNamespace(fetch_only=fetch_only),
        "db_manager": object(), "os": SimpleNamespace(environ={}), "logging": Mock(),
    }
    code = compile(ast.Module(body=[block], type_ignores=[]), "main.py", "exec")
    if continues:
        exec(code, env)
        env["logging"].warning.assert_called_once()
    else:
        with pytest.raises(DrawSyncError):
            exec(code, env)


@pytest.mark.parametrize("once", [True, False])
def test_main_once_fails_when_results_could_not_be_checked(once):
    """1회 실행(서버)은 대조 오류를 종료 코드로 드러내고, 상주 실행은 기록하고 이어 간다."""
    from src.automation.weekly_report import ResultCheckError

    tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8-sig"))
    block = next(n for n in ast.walk(tree) if isinstance(n, ast.Try)
                 and ast.unparse(n.body[0]) == "run_weekly_report(db_manager)")
    env = {
        "run_weekly_report": Mock(side_effect=ResultCheckError("1256회 대조 오류")), "db_manager": object(),
        "ResultCheckError": ResultCheckError, "args": SimpleNamespace(once=once), "logging": Mock(),
    }
    code = compile(ast.Module(body=[block], type_ignores=[]), "main.py", "exec")
    if once:
        with pytest.raises(ResultCheckError):
            exec(code, env)
    else:
        exec(code, env)
    env["logging"].error.assert_called_once()


def test_names_used_by_the_collection_block_are_bound_first():
    """main() 안에서 나중에 import 하는 이름은 함수 전체에서 지역 변수가 되어, 먼저 쓰면 터진다."""
    tree = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8-sig"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    block = next(n for n in ast.walk(main) if isinstance(n, ast.Try)
                 and ast.unparse(n.body[0]) == "collector.fetch_lotto_data_or_raise()")
    first_bound = {}
    for node in ast.walk(main):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [(a.asname or a.name).split(".")[0] for a in node.names]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names = [node.id]
        else:
            continue
        for name in names:
            first_bound[name] = min(node.lineno, first_bound.get(name, node.lineno))
    for node in ast.walk(block):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in first_bound:
            assert first_bound[node.id] <= node.lineno, node.id


def test_weekly_checkout_takes_main_after_waiting_for_bulk():
    import yaml

    text = (Path(__file__).resolve().parents[1] / ".github/workflows/weekly-predict.yml").read_text(encoding="utf-8")
    steps = next(iter(yaml.safe_load(text)["jobs"].values()))["steps"]
    names = [step["name"] for step in steps]
    checkout = next(i for i, step in enumerate(steps) if step.get("uses", "").startswith("actions/checkout"))
    assert any("대기" in name for name in names[:checkout])
    assert steps[checkout]["with"]["ref"] == "main"


def test_weekly_workflow_passes_the_dispatched_round_to_main():
    text = (Path(__file__).resolve().parents[1] / ".github/workflows/weekly-predict.yml").read_text("utf-8")
    step = text[text.index("- name: 예측 사이클 1회 실행"):text.index("python main.py --once")]
    assert "LOTTO_DISPATCHED_ROUND: ${{ github.event.inputs.round }}" in step


@pytest.mark.parametrize("mode", ["historical_filters", "score"])
def test_pool_inclusion_uses_the_production_pool(monkeypatch, mode):
    from src.automation import weekly_report

    seen = []
    pool = np.array([[1, 2, 3, 4, 5, 6], [9, 18, 24, 38, 43, 44]], dtype=np.uint8)

    class _Pool:
        target_K, scoring_method, _pool_combos = 2, "hybrid", pool

        def build_pool(self, train_until):
            seen.append(train_until)
            return len(pool)

    monkeypatch.setenv("LOTTO_POOL_MODE", mode)
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", lambda db: _Pool())
    entry = weekly_report.pool_inclusion(_FakeDB(1243, {1243: "9,18,24,38,43,44", 1242: "1,2,3,4,5,7"}), 1243)
    assert entry["in_pool"] is True and entry["pool_mode"] == mode and seen == [1242]
    assert weekly_report.pool_inclusion(_FakeDB(1243, {1242: "1,2,3,4,5,7"}), 1242)["in_pool"] is False


def test_status_timestamps_are_kst():
    now = draw_clock.now_kst()
    assert now.utcoffset() == timedelta(hours=9)


# ---------------------------------------------------------------- 가벼운 의존성 환경
LIGHT_ENV_PROBE = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'schedule', 'watchdog'}:
            raise ModuleNotFoundError('blocked: ' + name)
        return None
sys.meta_path.insert(0, Block())
import src.automation.draw_clock, src.automation.draw_watcher, src.automation.weekly_report
print('auto_scheduler' in ' '.join(sys.modules))
"""


def test_automation_modules_import_without_heavy_packages():
    """매시 발행 작업은 가벼운 패키지만 설치한다. 새 모듈이 schedule/watchdog 없이 불러와져야 한다."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", LIGHT_ENV_PROBE], capture_output=True, text=True,
                            encoding="utf-8", timeout=120)
    assert result.returncode == 0, result.stderr[-800:]
    assert result.stdout.strip() == "False"


def test_package_level_names_still_import_lazily():
    import src.automation as automation

    assert automation.AutomationCoordinator.__name__ == "AutomationCoordinator"
    assert "AutoScheduler" in dir(automation)
    with pytest.raises(AttributeError):
        automation.NotAThing  # noqa: B018
