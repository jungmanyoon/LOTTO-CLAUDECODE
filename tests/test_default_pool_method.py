"""출고 설정으로 만든 기본 예측 풀이 '드문 모습을 최대한 지우는' 방식인지 지킨다."""

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.extremeness_pool_predictor import TOTAL_COMBINATIONS, ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer
from src.core.extremeness_threshold_selector import weights_available_at
from src.core.pool_prediction_factory import get_pool_predictor, removes_rare_patterns
from src.core.rare_patterns import NAMES, NEVER, Lines, rarest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[1]


def _shipped(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_default_predictor_removes_only_what_no_winner_ever_was(monkeypatch):
    """실제 당첨 기록으로 모습마다 선을 그으면 1등이 한 번도 안 나온 값만 지워진다. 선을 세게 하면 열에 여덟쯤 빠진다."""
    for name in ("LOTTO_POOL_MODE", "LOTTO_SCORING_METHOD"):
        monkeypatch.delenv(name, raising=False)
    predictor = get_pool_predictor(SimpleNamespace())
    assert type(predictor) is ExtremenessPoolPredictor and predictor.scoring_method == "rare" and removes_rare_patterns()
    with sqlite3.connect((ROOT / "data" / "lotto_numbers.db").as_uri() + "?mode=ro", uri=True) as conn:
        rows = [(*map(int, n.split(",")), b) for n, b in conn.execute("SELECT numbers, bonus_number FROM lotto_numbers ORDER BY round")]
    history = np.array(rows)
    lines = Lines(history[:, :6], history[:, 6])
    tickets = ExtremenessScorer.all_combinations()[np.random.default_rng(0).choice(TOTAL_COMBINATIONS, 200_000, replace=False)]
    share = rarest(tickets, lines)
    assert 0.01 < np.mean(share == 0) < 0.04 and lines.limit == NEVER

    def missed(lines):
        return {name: round(sum(wins[(values <= lines.low[name]) | (values >= lines.high[name])]) / rounds, 4)
                for name, (values, wins, _, _, rounds) in lines.records.items()}

    assert set(missed(lines).values()) == {0} and len(NAMES) == 124
    # 지난 1등과 6개 같음은 0번, 5개 같음은 여러 번이다. 홀수는 0개부터 6개까지 모두 나왔다.
    assert (lines.high["match_all"], lines.low["odd_count"], lines.high["odd_count"]) == (6, -1, 7)
    # 세게 그은 선은 모습마다 다르다: 놓친 1등의 비율이 0% 인 것부터 5% 를 넘는 것까지 있다.
    strong = Lines(history[:, :6], history[:, 6], 10)
    share, lost = rarest(tickets, strong), set(missed(strong).values())
    assert 0.77 < np.mean(share == 0) < 0.83 and share[share > 0].min() >= 1 / 20
    assert len(lost) > 40 and min(lost) == 0 and max(lost) > 0.05
    assert (strong.high["match_all"], strong.low["odd_count"], strong.high["odd_count"]) == (5, 0, 6)


@pytest.mark.parametrize("asked,target,method", [(None, None, "rare"), (None, 1000, "hybrid"), ("없는 방식", None, "rare"),
                                                 ("없는 방식", 1000, "hybrid"), ("mahalanobis", None, "mahalanobis")])
def test_method_follows_the_caller_then_the_default(monkeypatch, asked, target, method):
    monkeypatch.delenv("LOTTO_SCORING_METHOD", raising=False)
    assert ExtremenessPoolPredictor(SimpleNamespace(), target_K=target, scoring_method=asked).scoring_method == method
    monkeypatch.setenv("LOTTO_SCORING_METHOD", "tail_group_max")
    assert ExtremenessPoolPredictor(SimpleNamespace()).scoring_method == "tail_group_max" and not removes_rare_patterns()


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
