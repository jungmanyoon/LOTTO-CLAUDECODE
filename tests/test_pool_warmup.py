"""공개 서버의 풀 미리 계산과 예측 버튼 순차 처리 시험."""

import threading
import time

import pytest

from src.core.pool_warmup import PoolWarmer


def test_warmer_builds_once_per_round_and_reports_ready():
    gate, calls = threading.Event(), []

    def build():
        calls.append(1)
        gate.wait(5)

    warmer = PoolWarmer(build)
    assert [warmer.ensure(1255) for _ in range(3)] == [False] * 3
    gate.set()
    warmer.join(5)
    assert warmer.ensure(1255) is True and len(calls) == 1
    assert warmer.ensure(1256) is False  # 새 회차가 들어오면 다시 계산한다
    warmer.join(5)
    assert warmer.ensure(1256) is True and len(calls) == 2


def test_warmer_keeps_the_error_and_retries():
    results = iter([RuntimeError("디스크 오류"), None])

    def build():
        outcome = next(results)
        if outcome:
            raise outcome

    warmer = PoolWarmer(build)
    assert warmer.ensure(1255) is False
    warmer.join(5)
    assert "디스크 오류" in warmer.last_error
    assert warmer.ensure(1255) is False
    warmer.join(5)
    assert warmer.ensure(1255) is True and warmer.last_error is None


class _DB:
    def get_last_round(self):
        return 1255

    def get_numbers_by_round(self, round_num):
        return round_num, "1,2,3,4,5,6", "2099-01-03"


class _Tracker:
    """발행 목록을 읽은 뒤 저장까지 시간이 걸리는 상황을 만든다. 이미 발행한 조합이면 저장을 거절한다."""

    issued = []

    def get_issued_combos(self, round_num):
        return list(self.issued)

    def save_predictions(self, round_num, predictions, replace, require_new):
        combos = [tuple(p["numbers"]) for p in predictions]
        if set(combos) & set(self.issued):
            return False
        type(self).issued = self.issued + combos
        return True


class _Predictor:
    target_K = 1000
    _historical_policy = {"train_until": 1255, "effective_configuration": {"candidate-selection": "calibrated"}}

    def build_pool(self):
        return self.target_K

    def predict(self, num_sets, seed, prior_tickets, ml_signal=None):
        type(self).seen_signal = ml_signal
        time.sleep(0.2)
        start = len(prior_tickets) + 1
        return [{"numbers": list(range(start + i, start + i + 6)), "source": "t"} for i in range(num_sets)]


@pytest.fixture
def dashboard(monkeypatch):
    from src.scripts import enhanced_dashboard_v2 as dash

    _Tracker.issued = []
    monkeypatch.setattr("src.core.db_manager.DatabaseManager", _DB)
    monkeypatch.setattr("src.core.prediction_tracker.PredictionTracker", _Tracker)
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_predictor", lambda *a, **k: _Predictor())
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_mode", lambda: "historical_filters")
    monkeypatch.setitem(dash.app.config, "WTF_CSRF_ENABLED", False)
    monkeypatch.setattr(dash.limiter, "enabled", False)
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("LOTTO_DASHBOARD_PUBLIC", raising=False)
    return dash


def _press(dash):
    response = dash.app.test_client().post("/api/generate-predictions", json={})
    return response.status_code, response.get_json()


def test_simultaneous_presses_each_get_their_own_five(dashboard):
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(_press(dashboard))) for _ in range(3)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert [code for code, _ in answers] == [200] * 3
    combos = [tuple(p["numbers"]) for _, body in answers for p in body["predictions"]]
    assert len(combos) == len(set(combos)) == 15


def test_waiting_too_long_is_reported_and_the_lock_is_released(dashboard, monkeypatch):
    monkeypatch.setattr(dashboard, "GENERATION_WAIT_SECONDS", 0.01)
    with dashboard._generation_lock:
        code, body = _press(dashboard)
    assert code == 409 and body["success"] is False
    assert _press(dashboard)[0] == 200


def test_public_server_answers_at_once_while_the_pool_is_being_prepared(dashboard, monkeypatch):
    gate = threading.Event()
    warmer = PoolWarmer(lambda: gate.wait(10))
    monkeypatch.setattr(dashboard, "_pool_warmer", warmer)
    monkeypatch.setenv("SPACE_ID", "test/space")
    started = time.perf_counter()
    code, body = _press(dashboard)
    assert code == 409 and body["preparing"] is True and "준비" in body["error"]
    assert time.perf_counter() - started < 5 and _Tracker.issued == []
    gate.set()
    warmer.join(5)
    assert _press(dashboard)[0] == 200


def test_local_dashboard_does_not_need_the_warmer(dashboard, monkeypatch):
    monkeypatch.setattr(dashboard, "_pool_warmer", None)
    assert _press(dashboard)[0] == 200


def test_button_uses_the_same_weekly_signal_as_the_hourly_job(dashboard, monkeypatch):
    signal = object()
    asked = []
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_mode", lambda: "score")
    monkeypatch.setattr("src.core.weekly_signal.load_weekly_signal", lambda rnd: asked.append(rnd) or signal)
    assert _press(dashboard)[0] == 200
    assert _Predictor.seen_signal is signal and asked == [1256]


@pytest.mark.parametrize("broken", ["pool", "short"])
def test_pool_failure_is_reported_instead_of_filled_with_other_numbers(dashboard, monkeypatch, broken):
    def build_pool(self):
        raise RuntimeError("pool broken")

    if broken == "pool":
        monkeypatch.setattr(_Predictor, "build_pool", build_pool)
    else:
        monkeypatch.setattr(_Predictor, "predict", lambda self, **kwargs: [])
    monkeypatch.setattr("src.core.pool_prediction_factory.get_pool_mode", lambda: "score")
    engine = "src.core.quick_prediction_engine.QuickPredictionEngine"
    monkeypatch.setattr(engine, lambda *a, **k: pytest.fail("다른 방식의 번호로 대체하면 안 된다"))
    code, body = _press(dashboard)
    assert code == 500 and body["success"] is False and "풀" in body["error"]
    assert _Tracker.issued == []
