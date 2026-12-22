"""출고 설정으로 만든 기본 예측 풀이 '극단 최대 제거' 방식인지 지킨다."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.extremeness_pool_predictor import TOTAL_COMBINATIONS, ExtremenessPoolPredictor
from src.core.extremeness_threshold_selector import weights_available_at
from src.core.pool_prediction_factory import get_pool_predictor

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


def _shipped(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_default_predictor_removes_most_of_the_combinations(monkeypatch):
    for name in ("LOTTO_POOL_MODE", "LOTTO_SCORING_METHOD"):
        monkeypatch.delenv(name, raising=False)
    predictor = get_pool_predictor(SimpleNamespace())
    assert type(predictor) is ExtremenessPoolPredictor
    assert 1 - predictor.target_K / TOTAL_COMBINATIONS > 0.8


def test_shipped_weights_are_really_used_for_the_next_draw():
    """학습 회차가 빠지면 가중치가 버려져 풀의 약 25%가 달라진다(2026-12-22 확인)."""
    weights = _shipped("extremeness_weights.json")
    policy_round = _shipped("extremeness_pool_policy.json")["round"]
    assert weights_available_at(weights, policy_round)
    predictor = ExtremenessPoolPredictor(SimpleNamespace(), target_K=1)
    predictor._train_until = policy_round
    assert predictor._load_weight_params()["best_params"] == weights["best_params"]


def test_weights_stay_out_of_replays_of_draws_they_were_tuned_on():
    weights = _shipped("extremeness_weights.json")
    assert not weights_available_at(weights, weights["train_until"] - 1)
