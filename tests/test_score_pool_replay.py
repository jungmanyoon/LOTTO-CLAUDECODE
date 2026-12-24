"""Small chronological fixtures for the score-based pool backtest."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def blind_folds(monkeypatch):
    from src.core import extremeness_threshold_selector as selector
    from src.scripts import backtest_extremeness_prediction as replay

    for name in ("EXTREMENESS_TARGET_K", "LOTTO_TARGET_POOL_K"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "hybrid")
    db = SimpleNamespace(get_numbers_with_bonus=lambda: [(i, [1, 2, 3, 4, 5, 6, 7]) for i in range(1, 11)])
    policy = {"round": 10, "effective_target_K": 987654}
    monkeypatch.setattr(selector, "load_policy", lambda: policy)
    seen = []

    def build(self, train_until):
        seen.append((train_until, self.target_K))
        self._pool_combos = np.array([[1, 2, 3, 4, 5, n] for n in range(6, 11)])

        self.weights_applied = train_until >= 7

    def predict(self, **kwargs):
        return [{"numbers": list(row)} for row in self._pool_combos]

    monkeypatch.setattr(replay.ExtremenessPoolPredictor, "build_pool", build)
    monkeypatch.setattr(replay.ExtremenessPoolPredictor, "predict", predict)

    def run(**kwargs):
        return replay.run_pool_selection_backtest(db, folds=2, window=3, **kwargs)

    return replay, run, policy, seen


@pytest.mark.parametrize("round_num,expected", [(10, 1_500_000), (None, 1_500_000), (4, 987654)])
def test_blind_pool_uses_only_policy_available_before_first_holdout(blind_folds, round_num, expected):
    replay, run, policy, seen = blind_folds
    policy["round"] = round_num
    assert replay.ExtremenessPoolPredictor(None).target_K == 987654
    result = run()
    assert seen == [(4, expected), (7, expected)]
    assert result["K"] == 5 and result["n"] == 6 and result["folds"] == 2  # K 는 실제로 남은 후보 수의 평균이다
    assert result["weighted_folds"] == 1  # 가중치를 쓸 수 있었던 구간만 센다
    run(K=123456)
    assert seen[2:] == [(4, 123456), (7, 123456)]


def test_blind_pool_uses_the_way_production_removes_tickets(blind_folds, monkeypatch):
    replay, run, _, seen = blind_folds
    monkeypatch.delenv("LOTTO_SCORING_METHOD")
    methods = []
    build = replay.ExtremenessPoolPredictor.build_pool

    def spy(self, train_until):
        methods.append(self.scoring_method)
        build(self, train_until)

    monkeypatch.setattr(replay.ExtremenessPoolPredictor, "build_pool", spy)
    assert run()["K"] == 5 and methods == ["rare", "rare"] and seen == [(4, None), (7, None)]


def test_blind_pool_rejects_unversioned_external_signal(blind_folds):
    _, run, _, seen = blind_folds
    with pytest.raises(ValueError, match="ml_predictions"):
        run(ml_predictions=[[1, 2, 3, 4, 5, 6]])
    assert seen == []


def test_blind_pool_does_not_report_partial_folds_as_complete(blind_folds, monkeypatch):
    replay, run, _, seen = blind_folds
    build = replay.ExtremenessPoolPredictor.build_pool

    def broken(self, train_until):
        if train_until == 7:
            raise RuntimeError("second fold unavailable")
        build(self, train_until)

    monkeypatch.setattr(replay.ExtremenessPoolPredictor, "build_pool", broken)
    assert run() is None
    assert seen == [(4, 1_500_000)]
