"""추첨기 버릇 감시(src/core/ball_bias.py): 고르게 뽑으면 조용하고, 흠을 심으면 울려 그 번호를 더 남기는지."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from src.core import ball_bias
from src.core.extremeness_pool_predictor import ExtremenessPoolPredictor
from src.core.extremeness_scorer import ExtremenessScorer


def draws(count, seed, weights=None):
    """번호마다 나올 힘이 weights 인 추첨. 앞 여섯이 본번호, 일곱째가 보너스다."""
    generator = np.random.default_rng(seed)
    force = np.zeros(45) if weights is None else np.log(weights)
    return np.argsort(-(force + generator.gumbel(size=(count, 45))), axis=1)[:, :7] + 1


HEAVY = np.where(np.arange(45) >= 36, 1.51, 1.0)  # 37~45번이 1.37배 나오는 흠. 대락투에서 실제로 있었던 크기다.


@pytest.mark.unit
@pytest.mark.parametrize("size", [1, 2, 3])
def test_gain_averages_to_one_when_every_ticket_is_equally_likely(size):
    """이 성질이 깨지면 문턱이 뜻하는 '10년에 헛경보 1%'도 깨진다."""
    learned = np.random.default_rng(1).normal(0, 0.5, (4, 45))
    gains = [ball_bias._gain(learned, np.array(numbers)) for numbers in combinations(range(1, 46), size)]
    assert np.exp(gains).mean(0) == pytest.approx(np.ones(4), rel=1e-9)


@pytest.mark.unit
def test_fair_draws_stay_quiet():
    for seed in range(8):
        found = ball_bias.measure(draws(1000, seed))
        assert not found["on"] and found["peak"] < found["limit"]
    assert not ball_bias.measure([])["on"]


@pytest.mark.unit
def test_flawed_draws_ring_and_point_at_the_heavy_numbers():
    fair = draws(500, 3)
    found = ball_bias.measure(np.vstack([fair, draws(400, 4, HEAVY)]))
    assert found["on"] and set(np.argsort(-found["weights"])[:7] + 1) <= set(range(35, 46))
    assert found["weights"][36:].mean() - found["weights"][:36].mean() > 0.15
    six_only = [(*row[:6], 0) for row in draws(700, 5, HEAVY).tolist()]  # 보너스를 모르는 기록도 잰다.
    assert ball_bias.measure(six_only)["on"]


@pytest.mark.unit
def test_the_watch_goes_quiet_after_the_flaw_is_gone():
    history = np.vstack([draws(400, 13, HEAVY), draws(700, 14)])
    during, after = ball_bias.measure(history[:400]), ball_bias.measure(history)
    assert during["on"] and during["width"] > 0.15
    assert not after["on"] and after["value"] < after["limit"]  # 값에 천장이 있어 몇 번 틀리면 내려온다.
    fading = ball_bias.measure(history[:500])  # 값이 아직 높아도 배운 무게가 줄어들면 먼저 꺼진다.
    assert not fading["on"] and fading["value"] > fading["limit"] and fading["width"] < ball_bias.LEAST


@pytest.mark.unit
def test_less_extreme_tickets_stay_when_the_numbers_weigh_the_same(monkeypatch):
    monkeypatch.setattr(ball_bias, "KEEP", 50)
    scores = np.random.default_rng(3).random(400).astype(np.float32)
    chosen = np.arange(100, 400)
    kept = ball_bias.narrow(chosen, scores, draws(400, 2)[:, :6], np.zeros(45))
    assert kept.tolist() == sorted(100 + np.argsort(scores[100:])[:50])
    assert ball_bias.narrow(chosen[:50], scores, draws(400, 2)[:, :6], np.zeros(45)).tolist() == chosen[:50].tolist()


@pytest.mark.unit
def test_colors_follow_the_real_balls():
    for number in range(1, 46):  # 노랑 1~10, 파랑 11~20, 빨강 21~30, 검정 31~40, 초록 41~45
        assert ball_bias._PAINT[:, number - 1].tolist() == [float(color == (number - 1) // 10) for color in range(5)]


@pytest.fixture
def pool_of(monkeypatch, tmp_path):
    """당첨 기록으로 후보를 만든다. 조합은 6천 개뿐이고, 평소에는 1,000개, 울리면 300개를 남긴다."""
    tickets = np.unique(np.sort(draws(6000, 9)[:, :6], axis=1), axis=0).astype(np.int8)
    monkeypatch.setattr(ExtremenessScorer, "all_combinations", classmethod(lambda cls: tickets))
    monkeypatch.setattr(ball_bias, "FIRST", 1)
    monkeypatch.setattr(ball_bias, "KEEP", 300)

    def build(history, until=None, force=False, bonus=True, **options):
        rows = [(i + 1, tuple(sorted(row[:6])), row[6]) for i, row in enumerate(history.tolist())]
        db = SimpleNamespace(
            get_all_numbers=lambda: [(r, ",".join(map(str, six)), None) for r, six, _ in rows],
            get_numbers_with_bonus=lambda: [(r, (*six, extra)) for r, six, extra in rows if bonus],
        )
        predictor = ExtremenessPoolPredictor(db, target_K=1000, cache_dir=str(tmp_path / "cache"), **options)
        predictor.build_pool(train_until=until or len(rows), force=force)
        return predictor

    return build


FAIR = draws(700, 6)
FLAWED = np.vstack([draws(300, 7), draws(400, 8, HEAVY)])


@pytest.mark.unit
def test_ringing_narrows_the_usual_pool_toward_the_heavy_numbers(pool_of, monkeypatch):
    real = ball_bias.measure
    quiet, ringing = pool_of(FAIR), pool_of(FLAWED)
    monkeypatch.setattr(ball_bias, "measure", lambda rows: {**real(rows), "on": False})
    usual = pool_of(FLAWED)  # 바로 앞에서 울린 채 만들어 저장한 후보를 다시 쓰면 안 된다.
    kept = {tuple(t): q for t, q in zip(usual._pool_combos.tolist(), usual._pool_quality.tolist())}
    narrowed = dict(zip(map(tuple, ringing._pool_combos.tolist()), ringing._pool_quality.tolist()))
    assert (len(kept), len(narrowed)) == (1000, 300)
    assert narrowed.items() <= kept.items()  # 극단이라 지운 조합은 울려도 돌아오지 않고, 전형성의 뜻도 그대로다.
    assert (ringing._pool_combos >= 37).sum(1).mean() > (usual._pool_combos >= 37).sum(1).mean() + 0.5
    assert np.array_equal(quiet._pool_combos, pool_of(FAIR, force=True)._pool_combos)


@pytest.mark.unit
def test_two_watches_on_the_same_flaw_count_it_once(pool_of, monkeypatch):
    """번호 기록과 방송이 같은 흠으로 함께 울리면 무게를 더하지 않는다. 더하면 흠이 두 배로 보인다."""
    one = pool_of(FLAWED)
    monkeypatch.setattr("src.core.broadcast_watch.measure", lambda until=None: {"on": True, "value": None, "weights": one._lean})
    both = pool_of(FLAWED)
    assert np.allclose(both._lean, one._lean) and np.array_equal(both._pool_combos, one._pool_combos)
    monkeypatch.setattr("src.core.broadcast_watch.measure", lambda until=None: {"on": True, "value": None, "weights": one._lean * 0})
    assert np.allclose(pool_of(FLAWED)._lean, one._lean / 2) and pool_of(FAIR)._lean is not None


@pytest.mark.unit
def test_only_known_draws_of_the_present_machine_are_used(pool_of, monkeypatch):
    size = lambda *args, **options: len(pool_of(*args, force=True, **options)._pool_combos)  # noqa: E731
    assert size(np.vstack([FAIR, draws(400, 8, HEAVY)]), until=700) == 1000  # 뒤 회차가 DB 에 있어도 보지 않는다.
    assert size(FLAWED, bonus=False) == 300  # 보너스를 모르는 회차는 여섯 개로 잰다.
    assert size(FLAWED, scoring_method="tail_group_max") == 300
    monkeypatch.setattr(ball_bias, "FIRST", 701)
    assert size(np.vstack([FLAWED, FAIR[:30]])) == 1000  # 예전 기계에만 있던 흠은 무시한다.
